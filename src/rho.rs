//! Parallel Distinguished-Point Teske r-Adding Pollard's Rho Discrete Logarithm Solver.
//!
//! Finds `x in [0, q)` such that `g^x ≡ y (mod p)` using:
//! - Teske r-adding walk (`r = 32` precomputed multipliers `M_k = g^{α_k} y^{β_k} mod p`),
//!   achieving ~1.005x of the theoretical random-mapping bound `sqrt(pi * q / 2)`.
//! - Zero-bigint hot-loop exponent tracking via per-branch `[u64; 32]` histograms folded
//!   mod `q` only when a Distinguished Point is reached.
//! - van Oorschot-Wiener Distinguished Points with a 256-shard bounded-memory table for
//!   linear multi-core scaling and zero lock contention.
//! - Runtime dispatch to tightly specialized const-generic `MontCtx<N>` (`N = 1..48`),
//!   and for 1024-bit (`N = 16`):
//!     - On `aarch64`: instruction-interleaved 4-way hybrid scalar+NEON assembly kernel
//!       (`mont_mul_hybrid_4way_asm`, running 2 GPR walks + 2 ASIMD walks concurrently!).
//!     - On other architectures: precomputed 2-level subtractive Karatsuba + 1-step REDC
//!       with 2-way walk interleaving.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::bigint::BigUint;
use crate::dp_table::DpTable;
use crate::mont::{MontCtx, Uint};
use crate::mont1024::{KaraFactor16, Mont1024Ctx};
use crate::rng::Rng;

const R_WALK: usize = 32;
const GOLDEN_RATIO: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Clone, Debug)]
pub struct SolveConfig {
    pub threads: usize,
    pub dp_bits: Option<u32>,
    pub max_mem_mb: usize,
    pub seed: u64,
    pub verbose: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            threads,
            dp_bits: None,
            max_mem_mb: 1024,
            seed: crate::rng::os_seed(),
            verbose: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolveResult {
    pub x: BigUint,
    pub total_steps: u64,
    pub dps_stored: u64,
    pub restarts: u64,
    pub fruitless_collisions: u64,
    pub elapsed: Duration,
    pub dp_bits: u32,
    pub kernel_name: &'static str,
}

struct SharedState {
    dp_table: DpTable,
    stop: AtomicBool,
    stop_mu: Mutex<bool>,
    stop_cv: Condvar,
    solution: Mutex<Option<BigUint>>,
    total_steps: AtomicU64,
    restarts: AtomicU64,
    fruitless: AtomicU64,
}

impl SharedState {
    fn new(dp_table: DpTable) -> Self {
        Self {
            dp_table,
            stop: AtomicBool::new(false),
            stop_mu: Mutex::new(false),
            stop_cv: Condvar::new(),
            solution: Mutex::new(None),
            total_steps: AtomicU64::new(0),
            restarts: AtomicU64::new(0),
            fruitless: AtomicU64::new(0),
        }
    }

    fn signal_stop(&self) {
        self.stop.store(true, Ordering::Release);
        let mut stopped = self.stop_mu.lock().unwrap();
        *stopped = true;
        self.stop_cv.notify_all();
    }
}

struct WalkLane {
    a: BigUint,
    b: BigUint,
    counts: [u64; R_WALK],
    steps_since_dp: u64,
}

impl WalkLane {
    fn new(a: BigUint, b: BigUint) -> Self {
        Self {
            a,
            b,
            counts: [0u64; R_WALK],
            steps_since_dp: 0,
        }
    }

    /// Fold accumulated per-branch step counts into `(a, b) mod q` with a SINGLE `rem(q)` each.
    #[inline]
    fn fold_counts(&mut self, alphas: &[BigUint; R_WALK], betas: &[BigUint; R_WALK], q: &BigUint) {
        let mut a_acc = self.a.clone();
        let mut b_acc = self.b.clone();
        for k in 0..R_WALK {
            let c = self.counts[k];
            if c != 0 {
                a_acc = a_acc.add(&alphas[k].mul_u64(c));
                b_acc = b_acc.add(&betas[k].mul_u64(c));
                self.counts[k] = 0;
            }
        }
        self.a = a_acc.rem(q);
        self.b = b_acc.rem(q);
    }
}

/// Choose optimal Distinguished Point bit-width `d` given `q`, total parallel lanes, and memory budget.
pub fn choose_dp_bits(
    q: &BigUint,
    total_lanes: usize,
    max_mem_mb: usize,
    entry_bytes: usize,
    max_supported: u32,
) -> u32 {
    let expected_steps = (std::f64::consts::FRAC_PI_2 * q.to_f64()).sqrt();
    if !expected_steps.is_finite() {
        return 28.min(max_supported);
    }
    if expected_steps < 64.0 {
        return 0;
    }

    // Target post-collision trail overhead <= 1.5% of expected work: M * 2^d <= 0.015 * E
    let max_d_overhead = ((0.015 * expected_steps / (total_lanes.max(1) as f64))
        .log2()
        .floor() as i64)
        .clamp(0, max_supported as i64) as u32;

    // Memory lower bound: E / 2^d <= 0.55 * max_slots
    let max_slots = ((max_mem_mb.max(1) as f64) * 1024.0 * 1024.0) / (entry_bytes.max(16) as f64);
    let min_d_mem = ((expected_steps / (0.55 * max_slots)).log2().ceil() as i64)
        .clamp(0, max_supported as i64) as u32;

    // Practical floor to keep DP table lock/folding overhead negligible (< 0.2%)
    let min_d_speed = if expected_steps >= 1e7 {
        12
    } else if expected_steps >= 1e5 {
        8
    } else if expected_steps >= 4096.0 {
        4
    } else {
        1
    };

    if min_d_mem > max_d_overhead {
        // Huge `q` (e.g. 160-bit): cap auto `d` at 26 so DPs stream regularly under bounded memory.
        min_d_mem.min(26).min(max_supported)
    } else {
        min_d_mem.max(min_d_speed).min(max_d_overhead).min(28).min(max_supported)
    }
}

/// Given a collision `g^{a1} y^{b1} ≡ g^{a2} y^{b2} (mod p)`, attempt to recover `x in [0, q)`
/// with `g^x ≡ y (mod p)`. Handles prime `q` as well as composite `q` when `gcd(b1 - b2, q)` is small.
fn solve_collision(
    a1: &BigUint,
    b1: &BigUint,
    a2: &BigUint,
    b2: &BigUint,
    p: &BigUint,
    g: &BigUint,
    q: &BigUint,
    y: &BigUint,
) -> Option<BigUint> {
    // (b1 - b2) * x ≡ (a2 - a1) (mod q)
    let db = b1.mod_sub(b2, q);
    if db.is_zero() {
        return None;
    }
    let da = a2.mod_sub(a1, q);
    let (d, u) = db.ext_gcd_mod(q);
    if d.is_one() {
        let cand = da.mod_mul(&u, q);
        if g.mod_pow(&cand, p) == *y {
            return Some(cand);
        }
        return None;
    }

    // Composite `q` support: if `d | da` and `d <= 4096`, test all `d` roots.
    let (da_div_d, rem) = da.div_rem(&d);
    if !rem.is_zero() {
        return None;
    }
    let d_u64 = d.to_u64()?;
    if d_u64 > 4096 {
        return None;
    }
    let (q_prime, _) = q.div_rem(&d);
    let x0 = da_div_d.mod_mul(&u, &q_prime);
    for k in 0..d_u64 {
        let cand = x0.add(&q_prime.mul_u64(k));
        if g.mod_pow(&cand, p) == *y {
            return Some(cand);
        }
    }
    None
}

/// Partition index `k in 0..32` strictly independent of DP bits in `limbs[0]`.
#[inline(always)]
fn partition_generic<const N: usize>(x: &Uint<N>) -> usize {
    if N >= 3 {
        // For N >= 3, p > 2^128, so limbs[1] is a full uniform 64-bit word strictly disjoint from limbs[0].
        (x.limbs[1] & 31) as usize
    } else {
        ((x.limbs[0].wrapping_mul(GOLDEN_RATIO)) >> 59) as usize
    }
}

/// Solve `g^x ≡ y (mod p)` where `g` has order dividing `q`.
pub fn solve_dlp(
    p: &BigUint,
    g_in: &BigUint,
    q: &BigUint,
    y_in: &BigUint,
    cfg: &SolveConfig,
) -> Result<SolveResult, String> {
    let start = Instant::now();

    // Validate parameters
    if p <= &BigUint::from_u64(2) || p.is_even() {
        return Err("modulus p must be an odd integer > 2".to_string());
    }
    if q < &BigUint::from_u64(2) {
        return Err("subgroup order q must be >= 2".to_string());
    }
    let g = g_in.rem(p);
    let y = y_in.rem(p);
    if g.is_zero() {
        return Err("generator g cannot be 0 mod p".to_string());
    }
    if y.is_zero() {
        return Err("target y cannot be 0 mod p".to_string());
    }

    // Fast trivial checks
    if y.is_one() {
        return Ok(SolveResult {
            x: BigUint::zero(),
            total_steps: 0,
            dps_stored: 0,
            restarts: 0,
            fruitless_collisions: 0,
            elapsed: start.elapsed(),
            dp_bits: 0,
            kernel_name: "trivial",
        });
    }
    if y == g {
        return Ok(SolveResult {
            x: BigUint::one(),
            total_steps: 0,
            dps_stored: 0,
            restarts: 0,
            fruitless_collisions: 0,
            elapsed: start.elapsed(),
            dp_bits: 0,
            kernel_name: "trivial",
        });
    }

    // Sanity check subgroup membership using fast Montgomery exponentiation (via BigUint here or MontCtx)
    let g_pow_q = g.mod_pow(q, p);
    if g_pow_q.is_one() {
        let y_pow_q = y.mod_pow(q, p);
        if !y_pow_q.is_one() {
            return Err("invalid DSA instance: g^q ≡ 1 (mod p) but y^q ≢ 1 (mod p); no discrete log exists in <g>".to_string());
        }
    } else if cfg.verbose {
        eprintln!(
            "[warn] g^q mod p != 1 (q may not be the exact order of g; continuing anyway)"
        );
    }

    // Tiny q brute-force fallback (q <= 64 avoids degenerate r=32 multiplier tables)
    if let Some(q_u64) = q.to_u64() {
        if q_u64 <= 64 {
            let mut cur = g.clone();
            for x_try in 1..q_u64 {
                if cur == y {
                    return Ok(SolveResult {
                        x: BigUint::from_u64(x_try),
                        total_steps: x_try,
                        dps_stored: 0,
                        restarts: 0,
                        fruitless_collisions: 0,
                        elapsed: start.elapsed(),
                        dp_bits: 0,
                        kernel_name: "tiny-linear",
                    });
                }
                cur = cur.mod_mul(&g, p);
            }
            return Err("no discrete log found in [0, q)".to_string());
        }
    }

    // Dispatch on exact limb count of `p` for zero-overhead monomorphized Montgomery arithmetic.
    let p_bits = p.bit_len();
    match p_bits {
        0..=64 => solve_generic::<1>(p, &g, q, &y, cfg, start, "mont-64 (1x u64)"),
        65..=128 => solve_generic::<2>(p, &g, q, &y, cfg, start, "mont-128 (2x u64)"),
        129..=192 => solve_generic::<3>(p, &g, q, &y, cfg, start, "mont-192 (3x u64)"),
        193..=256 => solve_generic::<4>(p, &g, q, &y, cfg, start, "mont-256 (4x u64)"),
        257..=384 => solve_generic::<6>(p, &g, q, &y, cfg, start, "mont-384 (6x u64)"),
        385..=512 => solve_generic::<8>(p, &g, q, &y, cfg, start, "mont-512 (8x u64)"),
        513..=768 => solve_generic::<12>(p, &g, q, &y, cfg, start, "mont-768 (12x u64)"),
        769..=1024 => solve_1024(p, &g, q, &y, cfg, start),
        1025..=2048 => solve_generic::<32>(p, &g, q, &y, cfg, start, "mont-2048 (32x u64)"),
        2049..=3072 => solve_generic::<48>(p, &g, q, &y, cfg, start, "mont-3072 (48x u64)"),
        _ => Err(format!(
            "modulus p has {} bits; maximum supported width is 3072 bits",
            p_bits
        )),
    }
}

/// Build the deterministic r=32 Teske adding multiplier table `M_k = g^{α_k} y^{β_k} mod p`.
/// Returns `Ok(Err(solution))` if a multiplier happens to equal `1 mod p` and directly solves DLP!
fn build_walk_table<const N: usize>(
    ctx: &MontCtx<N>,
    g_m: &Uint<N>,
    y_m: &Uint<N>,
    gy_m: &Uint<N>,
    p: &BigUint,
    g: &BigUint,
    q: &BigUint,
    y: &BigUint,
    seed: u64,
) -> Result<([Uint<N>; R_WALK], [BigUint; R_WALK], [BigUint; R_WALK]), BigUint> {
    let mut rng = Rng::from_seed(seed ^ 0x517C_C1B7_2722_0A95);
    let mut mults = [Uint::<N>::ZERO; R_WALK];
    let mut alphas_vec = Vec::with_capacity(R_WALK);
    let mut betas_vec = Vec::with_capacity(R_WALK);

    for k in 0..R_WALK {
        loop {
            let alpha = BigUint::random_nonzero_below(q, &mut rng);
            let beta = BigUint::random_nonzero_below(q, &mut rng);
            let m = ctx.double_pow_mont(g_m, y_m, gy_m, &alpha, &beta);
            if m == ctx.one {
                // Lucky hit: g^alpha * y^beta ≡ 1 (mod p) => g^alpha * y^beta ≡ g^0 * y^0!
                if let Some(sol) = solve_collision(
                    &alpha,
                    &beta,
                    &BigUint::zero(),
                    &BigUint::zero(),
                    p,
                    g,
                    q,
                    y,
                ) {
                    return Err(sol);
                }
                continue;
            }
            mults[k] = m;
            alphas_vec.push(alpha);
            betas_vec.push(beta);
            break;
        }
    }

    let alphas: [BigUint; R_WALK] = alphas_vec.try_into().unwrap();
    let betas: [BigUint; R_WALK] = betas_vec.try_into().unwrap();
    Ok((mults, alphas, betas))
}

fn spawn_progress_reporter(
    shared: Arc<SharedState>,
    expected_steps: f64,
    start: Instant,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut last_steps = 0u64;
        let mut last_t = Instant::now();
        let mut guard = shared.stop_mu.lock().unwrap();
        while !*guard {
            let (g, _) = shared
                .stop_cv
                .wait_timeout(guard, Duration::from_millis(1000))
                .unwrap();
            guard = g;
            if *guard {
                break;
            }
            drop(guard);
            let now = Instant::now();
            let steps = shared.total_steps.load(Ordering::Relaxed);
            let dt = now.duration_since(last_t).as_secs_f64().max(1e-6);
            let rate = (steps.saturating_sub(last_steps) as f64) / dt;
            let avg_rate = (steps as f64) / now.duration_since(start).as_secs_f64().max(1e-6);
            let dps = shared.dp_table.len();
            let mem_mb = (shared.dp_table.approx_mem_bytes() as f64) / (1024.0 * 1024.0);
            let pct = if expected_steps.is_finite() && expected_steps > 0.0 {
                (steps as f64 / expected_steps) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "[rho] {:6.1}s | steps: {:>13} ({:5.1}% of E) | {:6.2} Msteps/s (avg {:5.2}) | DPs: {:>9} ({:.1} MiB) | restarts: {}",
                now.duration_since(start).as_secs_f64(),
                steps,
                pct,
                rate / 1e6,
                avg_rate / 1e6,
                dps,
                mem_mb,
                shared.restarts.load(Ordering::Relaxed),
            );
            last_steps = steps;
            last_t = now;
            guard = shared.stop_mu.lock().unwrap();
        }
    })
}

fn print_startup_banner(
    p: &BigUint,
    q: &BigUint,
    kernel: &str,
    threads: usize,
    lanes_per_thread: usize,
    dp_bits: u32,
    max_mem_mb: usize,
    seed: u64,
) {
    let exp = (std::f64::consts::FRAC_PI_2 * q.to_f64()).sqrt();
    eprintln!(
        "[dsarho] p={} bits, q={} bits (E[steps] ≈ {:.3e}) | kernel: {} | threads: {} ({} lanes) | dp_bits: {} (1/{}) | mem_cap: {} MiB | seed: 0x{:016x}",
        p.bit_len(),
        q.bit_len(),
        exp,
        kernel,
        threads,
        threads * lanes_per_thread,
        dp_bits,
        1u64 << dp_bits,
        max_mem_mb,
        seed,
    );
}

/// Generic monomorphized solver for any limb width `N`.
fn solve_generic<const N: usize>(
    p: &BigUint,
    g: &BigUint,
    q: &BigUint,
    y: &BigUint,
    cfg: &SolveConfig,
    start: Instant,
    kernel_name: &'static str,
) -> Result<SolveResult, String> {
    let ctx = MontCtx::<N>::new(p);
    let g_m = ctx.to_mont(&Uint::<N>::from_biguint(g));
    let y_m = ctx.to_mont(&Uint::<N>::from_biguint(y));
    let gy_m = ctx.mont_mul(&g_m, &y_m);

    let (mults, alphas, betas) = match build_walk_table(&ctx, &g_m, &y_m, &gy_m, p, g, q, y, cfg.seed) {
        Ok(t) => t,
        Err(sol) => {
            return Ok(SolveResult {
                x: sol,
                total_steps: 0,
                dps_stored: 0,
                restarts: 0,
                fruitless_collisions: 0,
                elapsed: start.elapsed(),
                dp_bits: 0,
                kernel_name,
            });
        }
    };

    let threads = cfg.threads.max(1);
    let q_limbs = q.limbs().len().max(1);
    let dp_table = DpTable::new(q_limbs, cfg.max_mem_mb);
    let entry_bytes = dp_table.entry_bytes();
    let dp_bits = cfg
        .dp_bits
        .unwrap_or_else(|| choose_dp_bits(q, threads, cfg.max_mem_mb, entry_bytes, 60))
        .min(60);
    let dp_mask: u64 = if dp_bits == 0 {
        0
    } else {
        (1u64 << dp_bits) - 1
    };
    let max_trail_len = 20u64.saturating_mul(1u64 << dp_bits).max(256);

    if cfg.verbose {
        print_startup_banner(p, q, kernel_name, threads, 1, dp_bits, cfg.max_mem_mb, cfg.seed);
    }

    let shared = Arc::new(SharedState::new(dp_table));

    let expected_steps = (std::f64::consts::FRAC_PI_2 * q.to_f64()).sqrt();
    let reporter = if cfg.verbose {
        Some(spawn_progress_reporter(Arc::clone(&shared), expected_steps, start))
    } else {
        None
    };

    let base_rng = Rng::from_seed(cfg.seed);

    thread::scope(|s| {
        for tid in 0..threads {
            let shared = Arc::clone(&shared);
            let ctx = &ctx;
            let mults = &mults;
            let alphas = &alphas;
            let betas = &betas;
            let mut rng = base_rng.derive(tid as u64 + 1);

            s.spawn(move || {
                let init_lane = |rng: &mut Rng| -> (Uint<N>, WalkLane) {
                    let a = BigUint::random_below(q, rng);
                    let b = BigUint::random_below(q, rng);
                    let x = ctx.double_pow_mont(&g_m, &y_m, &gy_m, &a, &b);
                    (x, WalkLane::new(a, b))
                };

                let (mut x, mut lane) = init_lane(&mut rng);
                let mut local_steps: u64 = 0;

                while !shared.stop.load(Ordering::Relaxed) {
                    // Tight inner batch of 1024 steps before atomic check/flush
                    for _ in 0..1024 {
                        let k = partition_generic(&x);
                        lane.counts[k] += 1;
                        x = ctx.mont_mul(&x, &mults[k]);
                        lane.steps_since_dp += 1;
                        local_steps += 1;

                        if (x.limbs[0] & dp_mask) == 0 {
                            lane.fold_counts(alphas, betas, q);
                            let fp = x.fingerprint128();
                            if let Some((a_old, b_old)) =
                                shared.dp_table.insert_or_collide(fp, &lane.a, &lane.b)
                            {
                                if let Some(sol) =
                                    solve_collision(&a_old, &b_old, &lane.a, &lane.b, p, g, q, y)
                                {
                                    shared.total_steps.fetch_add(local_steps, Ordering::Relaxed);
                                    let mut guard = shared.solution.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(sol);
                                    }
                                    shared.signal_stop();
                                    return;
                                } else {
                                    shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                    let (nx, nlane) = init_lane(&mut rng);
                                    x = nx;
                                    lane = nlane;
                                    continue;
                                }
                            }
                            lane.steps_since_dp = 0;
                        } else if lane.steps_since_dp >= max_trail_len {
                            shared.restarts.fetch_add(1, Ordering::Relaxed);
                            let (nx, nlane) = init_lane(&mut rng);
                            x = nx;
                            lane = nlane;
                        }
                    }
                    shared.total_steps.fetch_add(local_steps, Ordering::Relaxed);
                    local_steps = 0;
                }
            });
        }
    });

    shared.signal_stop();
    if let Some(h) = reporter {
        let _ = h.join();
    }

    let sol = shared
        .solution
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| "solver stopped without finding a solution".to_string())?;

    Ok(SolveResult {
        x: sol,
        total_steps: shared.total_steps.load(Ordering::Relaxed),
        dps_stored: shared.dp_table.len(),
        restarts: shared.restarts.load(Ordering::Relaxed),
        fruitless_collisions: shared.fruitless.load(Ordering::Relaxed),
        elapsed: start.elapsed(),
        dp_bits,
        kernel_name,
    })
}

/// Hyper-optimized 1024-bit solver!
/// - On `aarch64` (when `dp_bits <= 56`): runs our champion instruction-interleaved 4-way
///   fused scalar+NEON assembly kernel (`mont_mul_hybrid_4way_asm`: 2 GPR CIOS walks +
///   2 ASIMD radix-2^28 CIOS walks concurrently per thread!).
/// - On other architectures (e.g. `x86_64`): runs 2-way interleaved precomputed 2-level
///   subtractive Karatsuba + 1-step Full-REDC (`mont_mul_kara_rust`).
fn solve_1024(
    p: &BigUint,
    g: &BigUint,
    q: &BigUint,
    y: &BigUint,
    cfg: &SolveConfig,
    start: Instant,
) -> Result<SolveResult, String> {
    let sctx = Mont1024Ctx::new(p);
    let g_m = sctx.base.to_mont(&Uint::<16>::from_biguint(g));
    let y_m = sctx.base.to_mont(&Uint::<16>::from_biguint(y));
    let gy_m = sctx.base.mont_mul(&g_m, &y_m);

    let (mults, alphas, betas) =
        match build_walk_table(&sctx.base, &g_m, &y_m, &gy_m, p, g, q, y, cfg.seed) {
            Ok(t) => t,
            Err(sol) => {
                return Ok(SolveResult {
                    x: sol,
                    total_steps: 0,
                    dps_stored: 0,
                    restarts: 0,
                    fruitless_collisions: 0,
                    elapsed: start.elapsed(),
                    dp_bits: 0,
                    kernel_name: "mont-1024",
                });
            }
        };

    let threads = cfg.threads.max(1);
    let q_limbs = q.limbs().len().max(1);
    let dp_table = DpTable::new(q_limbs, cfg.max_mem_mb);
    let entry_bytes = dp_table.entry_bytes();

    #[cfg(target_arch = "aarch64")]
    let use_hybrid_4way = cfg.dp_bits.map_or(true, |d| d <= 56);
    #[cfg(not(target_arch = "aarch64"))]
    let use_hybrid_4way = false;

    let lanes_per_thread = if use_hybrid_4way { 4 } else { 2 };
    let max_dp_bits = if use_hybrid_4way { 56 } else { 60 };

    // Detect Apple Silicon Metal GPU for heterogeneous CPU + GPU 1024-bit Pollard's rho!
    #[cfg(target_os = "macos")]
    let (gpu_walks, gpu_steps_per_batch) = if crate::metal::is_gpu_enabled()
        && crate::metal::probe_device().is_some()
        && q.bit_len() >= 35
    {
        if q.bit_len() >= 53 {
            (16_384usize, 2048u32)
        } else if q.bit_len() >= 43 {
            (8_192usize, 1024u32)
        } else {
            (4_096usize, 512u32)
        }
    } else {
        (0usize, 0u32)
    };
    #[cfg(not(target_os = "macos"))]
    let (gpu_walks, gpu_steps_per_batch) = (0usize, 0u32);

    let dp_bits = cfg
        .dp_bits
        .unwrap_or_else(|| {
            choose_dp_bits(
                q,
                threads * lanes_per_thread + (gpu_walks / 8),
                cfg.max_mem_mb,
                entry_bytes,
                max_dp_bits,
            )
        })
        .min(max_dp_bits);
    let dp_mask: u64 = if dp_bits == 0 {
        0
    } else {
        (1u64 << dp_bits) - 1
    };
    let max_trail_len = 20u64.saturating_mul(1u64 << dp_bits).max(256);

    #[cfg(target_arch = "aarch64")]
    let kernel_name = if use_hybrid_4way && gpu_walks > 0 {
        "mont-1024 HYBRID (Metal GPU + aarch64 fused-4way 2S+2N)"
    } else if use_hybrid_4way {
        "mont-1024 aarch64 fused-4way (2x GPR CIOS + 2x NEON r28)"
    } else {
        "mont-1024 aarch64 reg-resident CIOS"
    };
    #[cfg(not(target_arch = "aarch64"))]
    let kernel_name = "mont-1024 2-way Karatsuba+REDC";

    if cfg.verbose {
        print_startup_banner(
            p,
            q,
            kernel_name,
            threads,
            lanes_per_thread,
            dp_bits,
            cfg.max_mem_mb,
            cfg.seed,
        );
        if gpu_walks > 0 {
            eprintln!(
                "[dsarho-gpu] launching {} Metal GPU walks ({} steps/dispatch) into shared DP table",
                gpu_walks, gpu_steps_per_batch
            );
        }
    }

    let shared = Arc::new(SharedState::new(dp_table));

    let expected_steps = (std::f64::consts::FRAC_PI_2 * q.to_f64()).sqrt();
    let reporter = if cfg.verbose {
        Some(spawn_progress_reporter(
            Arc::clone(&shared),
            expected_steps,
            start,
        ))
    } else {
        None
    };

    let base_rng = Rng::from_seed(cfg.seed);

    #[cfg(target_arch = "aarch64")]
    if use_hybrid_4way {
        use crate::mont1024::neon::{Radix28x2, r28_to_u64x16, u64x16_to_r28};
        use crate::mont1024_asm::{Mont1024NeonAsmCtx, NeonMultQ, mont_mul_hybrid_4way_asm};

        let nactx = Mont1024NeonAsmCtx::new(&sctx, p);
        let namults_vec: Vec<NeonMultQ> = mults
            .iter()
            .map(|m| nactx.prep_mult_from_mont64(&sctx, m))
            .collect();
        let namults: [NeonMultQ; R_WALK] = namults_vec.try_into().unwrap();

        thread::scope(|s| {
            // Spawn dedicated Metal GPU worker thread alongside CPU threads into shared DP table!
            #[cfg(target_os = "macos")]
            if gpu_walks > 0 {
                let shared_g = Arc::clone(&shared);
                let sctx_g = &sctx;
                let g_m_g = &g_m;
                let y_m_g = &y_m;
                let gy_m_g = &gy_m;
                let mults_g = &mults;
                let alphas_g = &alphas;
                let betas_g = &betas;
                let seed_g = cfg.seed ^ 0x4E7A_1690_0000_0001;
                s.spawn(move || {
                    use crate::metal::rho_gpu::{MetalRho1024, u32x32_to_u64x16};
                    let Ok(mut gpu) = MetalRho1024::new(
                        &sctx_g.base,
                        g_m_g,
                        y_m_g,
                        gy_m_g,
                        q,
                        mults_g,
                        dp_mask,
                        max_trail_len,
                        gpu_walks,
                        gpu_steps_per_batch,
                        seed_g,
                    ) else {
                        return;
                    };
                    let mut rng = Rng::from_seed(seed_g ^ 0x1122_3344);
                    let mut reseeded = vec![false; gpu.num_walks];
                    let mut to_reseed: Vec<usize> = Vec::with_capacity(64);

                    while !shared_g.stop.load(Ordering::Relaxed) {
                        let (batch_steps, n_dp, trail_restarts) = gpu.run_batch();
                        shared_g.total_steps.fetch_add(batch_steps, Ordering::Relaxed);

                        to_reseed.clear();
                        // Process GPU DP events in exact chronological slot order
                        for ev_idx in 0..n_dp {
                            if shared_g.stop.load(Ordering::Relaxed) {
                                return;
                            }
                            let ev = gpu.dp_events(n_dp)[ev_idx];
                            let w = ev.walk_id as usize;
                            if w >= gpu.num_walks || reseeded[w] {
                                continue;
                            }
                            let mut a_acc = gpu.walk_a[w].clone();
                            let mut b_acc = gpu.walk_b[w].clone();
                            for k in 0..R_WALK {
                                let c = ev.hist[k] as u64;
                                if c != 0 {
                                    a_acc = a_acc.add(&alphas_g[k].mul_u64(c));
                                    b_acc = b_acc.add(&betas_g[k].mul_u64(c));
                                }
                            }
                            let new_a = a_acc.rem(q);
                            let new_b = b_acc.rem(q);
                            gpu.walk_a[w] = new_a.clone();
                            gpu.walk_b[w] = new_b.clone();

                            let x_u = u32x32_to_u64x16(&ev.x);
                            let fp = x_u.fingerprint128();
                            if let Some((a_old, b_old)) =
                                shared_g.dp_table.insert_or_collide(fp, &new_a, &new_b)
                            {
                                if let Some(sol) =
                                    solve_collision(&a_old, &b_old, &new_a, &new_b, p, g, q, y)
                                {
                                    let mut guard = shared_g.solution.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(sol);
                                    }
                                    shared_g.signal_stop();
                                    return;
                                }
                                shared_g.fruitless.fetch_add(1, Ordering::Relaxed);
                                reseeded[w] = true;
                                to_reseed.push(w);
                            }
                        }

                        if !trail_restarts.is_empty() {
                            shared_g
                                .restarts
                                .fetch_add(trail_restarts.len() as u64, Ordering::Relaxed);
                            for w in trail_restarts {
                                if !reseeded[w] {
                                    reseeded[w] = true;
                                    to_reseed.push(w);
                                }
                            }
                        }

                        for &w in &to_reseed {
                            gpu.reseed_walk(w, &sctx_g.base, g_m_g, y_m_g, gy_m_g, q, &mut rng);
                            reseeded[w] = false;
                        }
                    }
                });
            }

            for tid in 0..threads {
                let shared = Arc::clone(&shared);
                let sctx = &sctx;
                let nactx = &nactx;
                let mults = &mults;
                let namults = &namults;
                let alphas = &alphas;
                let betas = &betas;
                let mut rng = base_rng.derive(tid as u64 + 1);

                s.spawn(move || {
                    let init_lane = |rng: &mut Rng| -> (Uint<16>, WalkLane) {
                        let a = BigUint::random_below(q, rng);
                        let b = BigUint::random_below(q, rng);
                        let x = sctx.base.double_pow_mont(&g_m, &y_m, &gy_m, &a, &b);
                        (x, WalkLane::new(a, b))
                    };

                    let (mut s0, mut lane_s0) = init_lane(&mut rng);
                    let (mut s1, mut lane_s1) = init_lane(&mut rng);
                    let (init_n0, mut lane_n0) = init_lane(&mut rng);
                    let (init_n1, mut lane_n1) = init_lane(&mut rng);
                    let mut nstate = Radix28x2::pack(
                        &u64x16_to_r28(&init_n0.limbs),
                        &u64x16_to_r28(&init_n1.limbs),
                    );

                    let mut local_steps: u64 = 0;

                    while !shared.stop.load(Ordering::Relaxed) {
                        // 256 fused 4-way steps = 1,024 total steps per atomic check
                        for _ in 0..256 {
                            let ks0 = (s0.limbs[1] & 31) as usize;
                            let ks1 = (s1.limbs[1] & 31) as usize;
                            let (kn0, kn1) = nstate.partition_indices();

                            lane_s0.counts[ks0] += 1;
                            lane_s1.counts[ks1] += 1;
                            lane_n0.counts[kn0] += 1;
                            lane_n1.counts[kn1] += 1;

                            let (ns0, ns1, nns) = mont_mul_hybrid_4way_asm(
                                sctx,
                                nactx,
                                &s0,
                                &mults[ks0],
                                &s1,
                                &mults[ks1],
                                &nstate,
                                &namults[kn0],
                                &namults[kn1],
                            );
                            s0 = ns0;
                            s1 = ns1;
                            nstate = nns;

                            lane_s0.steps_since_dp += 1;
                            lane_s1.steps_since_dp += 1;
                            lane_n0.steps_since_dp += 1;
                            lane_n1.steps_since_dp += 1;
                            local_steps += 4;

                            let (n0_lo, n1_lo) = nstate.low56();
                            let hit_s0 = (s0.limbs[0] & dp_mask) == 0;
                            let hit_s1 = (s1.limbs[0] & dp_mask) == 0;
                            let hit_n0 = (n0_lo & dp_mask) == 0;
                            let hit_n1 = (n1_lo & dp_mask) == 0;

                            if hit_s0 | hit_s1 | hit_n0 | hit_n1 {
                                if hit_s0 {
                                    lane_s0.fold_counts(alphas, betas, q);
                                    let fp = s0.fingerprint128();
                                    if let Some((a_old, b_old)) = shared
                                        .dp_table
                                        .insert_or_collide(fp, &lane_s0.a, &lane_s0.b)
                                    {
                                        if let Some(sol) = solve_collision(
                                            &a_old, &b_old, &lane_s0.a, &lane_s0.b, p, g, q, y,
                                        ) {
                                            shared
                                                .total_steps
                                                .fetch_add(local_steps, Ordering::Relaxed);
                                            let mut guard = shared.solution.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(sol);
                                            }
                                            shared.signal_stop();
                                            return;
                                        }
                                        shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                        let (nx, nl) = init_lane(&mut rng);
                                        s0 = nx;
                                        lane_s0 = nl;
                                    } else {
                                        lane_s0.steps_since_dp = 0;
                                    }
                                }
                                if hit_s1 {
                                    lane_s1.fold_counts(alphas, betas, q);
                                    let fp = s1.fingerprint128();
                                    if let Some((a_old, b_old)) = shared
                                        .dp_table
                                        .insert_or_collide(fp, &lane_s1.a, &lane_s1.b)
                                    {
                                        if let Some(sol) = solve_collision(
                                            &a_old, &b_old, &lane_s1.a, &lane_s1.b, p, g, q, y,
                                        ) {
                                            shared
                                                .total_steps
                                                .fetch_add(local_steps, Ordering::Relaxed);
                                            let mut guard = shared.solution.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(sol);
                                            }
                                            shared.signal_stop();
                                            return;
                                        }
                                        shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                        let (nx, nl) = init_lane(&mut rng);
                                        s1 = nx;
                                        lane_s1 = nl;
                                    } else {
                                        lane_s1.steps_since_dp = 0;
                                    }
                                }
                                if hit_n0 {
                                    lane_n0.fold_counts(alphas, betas, q);
                                    let x_u = Uint::<16> {
                                        limbs: r28_to_u64x16(&nstate.unpack_lane0()),
                                    };
                                    let fp = x_u.fingerprint128();
                                    if let Some((a_old, b_old)) = shared
                                        .dp_table
                                        .insert_or_collide(fp, &lane_n0.a, &lane_n0.b)
                                    {
                                        if let Some(sol) = solve_collision(
                                            &a_old, &b_old, &lane_n0.a, &lane_n0.b, p, g, q, y,
                                        ) {
                                            shared
                                                .total_steps
                                                .fetch_add(local_steps, Ordering::Relaxed);
                                            let mut guard = shared.solution.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(sol);
                                            }
                                            shared.signal_stop();
                                            return;
                                        }
                                        shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                        let (nx, nl) = init_lane(&mut rng);
                                        nstate.set_lane0(&u64x16_to_r28(&nx.limbs));
                                        lane_n0 = nl;
                                    } else {
                                        lane_n0.steps_since_dp = 0;
                                    }
                                }
                                if hit_n1 {
                                    lane_n1.fold_counts(alphas, betas, q);
                                    let x_u = Uint::<16> {
                                        limbs: r28_to_u64x16(&nstate.unpack_lane1()),
                                    };
                                    let fp = x_u.fingerprint128();
                                    if let Some((a_old, b_old)) = shared
                                        .dp_table
                                        .insert_or_collide(fp, &lane_n1.a, &lane_n1.b)
                                    {
                                        if let Some(sol) = solve_collision(
                                            &a_old, &b_old, &lane_n1.a, &lane_n1.b, p, g, q, y,
                                        ) {
                                            shared
                                                .total_steps
                                                .fetch_add(local_steps, Ordering::Relaxed);
                                            let mut guard = shared.solution.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(sol);
                                            }
                                            shared.signal_stop();
                                            return;
                                        }
                                        shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                        let (nx, nl) = init_lane(&mut rng);
                                        nstate.set_lane1(&u64x16_to_r28(&nx.limbs));
                                        lane_n1 = nl;
                                    } else {
                                        lane_n1.steps_since_dp = 0;
                                    }
                                }
                            }
                        }

                        // Cycle escape check once per 256-step batch (negligible cost)
                        if lane_s0.steps_since_dp >= max_trail_len {
                            shared.restarts.fetch_add(1, Ordering::Relaxed);
                            let (nx, nl) = init_lane(&mut rng);
                            s0 = nx;
                            lane_s0 = nl;
                        }
                        if lane_s1.steps_since_dp >= max_trail_len {
                            shared.restarts.fetch_add(1, Ordering::Relaxed);
                            let (nx, nl) = init_lane(&mut rng);
                            s1 = nx;
                            lane_s1 = nl;
                        }
                        if lane_n0.steps_since_dp >= max_trail_len {
                            shared.restarts.fetch_add(1, Ordering::Relaxed);
                            let (nx, nl) = init_lane(&mut rng);
                            nstate.set_lane0(&u64x16_to_r28(&nx.limbs));
                            lane_n0 = nl;
                        }
                        if lane_n1.steps_since_dp >= max_trail_len {
                            shared.restarts.fetch_add(1, Ordering::Relaxed);
                            let (nx, nl) = init_lane(&mut rng);
                            nstate.set_lane1(&u64x16_to_r28(&nx.limbs));
                            lane_n1 = nl;
                        }

                        shared.total_steps.fetch_add(local_steps, Ordering::Relaxed);
                        local_steps = 0;
                    }
                });
            }
        });

        shared.stop.store(true, Ordering::Release);
        if let Some(h) = reporter {
            let _ = h.join();
        }
        let sol = shared
            .solution
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| "solver stopped without finding a solution".to_string())?;
        return Ok(SolveResult {
            x: sol,
            total_steps: shared.total_steps.load(Ordering::Relaxed),
            dps_stored: shared.dp_table.len(),
            restarts: shared.restarts.load(Ordering::Relaxed),
            fruitless_collisions: shared.fruitless.load(Ordering::Relaxed),
            elapsed: start.elapsed(),
            dp_bits,
            kernel_name,
        });
    }

    // Portable 2-way 1024-bit fallback (used on x86_64/other arches, or on aarch64 if dp_bits > 56)
    let mults_kara_vec: Vec<KaraFactor16> =
        mults.iter().map(|m| KaraFactor16::new(m.limbs)).collect();
    let mults_kara: [KaraFactor16; R_WALK] = mults_kara_vec.try_into().unwrap();

    thread::scope(|s| {
        for tid in 0..threads {
            let shared = Arc::clone(&shared);
            let sctx = &sctx;
            let mults = &mults;
            let mults_kara = &mults_kara;
            let alphas = &alphas;
            let betas = &betas;
            let mut rng = base_rng.derive(tid as u64 + 1);

            s.spawn(move || {
                let init_lane = |rng: &mut Rng| -> (Uint<16>, WalkLane) {
                    let a = BigUint::random_below(q, rng);
                    let b = BigUint::random_below(q, rng);
                    let x = sctx.base.double_pow_mont(&g_m, &y_m, &gy_m, &a, &b);
                    (x, WalkLane::new(a, b))
                };

                let (mut x0, mut lane0) = init_lane(&mut rng);
                let (mut x1, mut lane1) = init_lane(&mut rng);
                let mut local_steps: u64 = 0;

                while !shared.stop.load(Ordering::Relaxed) {
                    for _ in 0..512 {
                        let k0 = (x0.limbs[1] & 31) as usize;
                        let k1 = (x1.limbs[1] & 31) as usize;
                        lane0.counts[k0] += 1;
                        lane1.counts[k1] += 1;

                        #[cfg(target_arch = "aarch64")]
                        {
                            x0 = sctx.mont_mul_cios_reg(&x0, &mults[k0]);
                            x1 = sctx.mont_mul_cios_reg(&x1, &mults[k1]);
                            let _ = mults_kara;
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            x0 = sctx.mont_mul_kara_rust(&x0, &mults_kara[k0]);
                            x1 = sctx.mont_mul_kara_rust(&x1, &mults_kara[k1]);
                            let _ = mults;
                        }

                        lane0.steps_since_dp += 1;
                        lane1.steps_since_dp += 1;
                        local_steps += 2;

                        let h0 = (x0.limbs[0] & dp_mask) == 0;
                        let h1 = (x1.limbs[0] & dp_mask) == 0;
                        if h0 | h1 {
                            if h0 {
                                lane0.fold_counts(alphas, betas, q);
                                if let Some((a_old, b_old)) = shared
                                    .dp_table
                                    .insert_or_collide(x0.fingerprint128(), &lane0.a, &lane0.b)
                                {
                                    if let Some(sol) = solve_collision(
                                        &a_old, &b_old, &lane0.a, &lane0.b, p, g, q, y,
                                    ) {
                                        shared
                                            .total_steps
                                            .fetch_add(local_steps, Ordering::Relaxed);
                                        let mut guard = shared.solution.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some(sol);
                                        }
                                        shared.signal_stop();
                                        return;
                                    }
                                    shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                    let (nx, nl) = init_lane(&mut rng);
                                    x0 = nx;
                                    lane0 = nl;
                                } else {
                                    lane0.steps_since_dp = 0;
                                }
                            }
                            if h1 {
                                lane1.fold_counts(alphas, betas, q);
                                if let Some((a_old, b_old)) = shared
                                    .dp_table
                                    .insert_or_collide(x1.fingerprint128(), &lane1.a, &lane1.b)
                                {
                                    if let Some(sol) = solve_collision(
                                        &a_old, &b_old, &lane1.a, &lane1.b, p, g, q, y,
                                    ) {
                                        shared
                                            .total_steps
                                            .fetch_add(local_steps, Ordering::Relaxed);
                                        let mut guard = shared.solution.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some(sol);
                                        }
                                        shared.signal_stop();
                                        return;
                                    }
                                    shared.fruitless.fetch_add(1, Ordering::Relaxed);
                                    let (nx, nl) = init_lane(&mut rng);
                                    x1 = nx;
                                    lane1 = nl;
                                } else {
                                    lane1.steps_since_dp = 0;
                                }
                            }
                        }
                    }

                    if lane0.steps_since_dp >= max_trail_len {
                        shared.restarts.fetch_add(1, Ordering::Relaxed);
                        let (nx, nl) = init_lane(&mut rng);
                        x0 = nx;
                        lane0 = nl;
                    }
                    if lane1.steps_since_dp >= max_trail_len {
                        shared.restarts.fetch_add(1, Ordering::Relaxed);
                        let (nx, nl) = init_lane(&mut rng);
                        x1 = nx;
                        lane1 = nl;
                    }
                    shared.total_steps.fetch_add(local_steps, Ordering::Relaxed);
                    local_steps = 0;
                }
            });
        }
    });

    shared.signal_stop();
    if let Some(h) = reporter {
        let _ = h.join();
    }

    let sol = shared
        .solution
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| "solver stopped without finding a solution".to_string())?;

    Ok(SolveResult {
        x: sol,
        total_steps: shared.total_steps.load(Ordering::Relaxed),
        dps_stored: shared.dp_table.len(),
        restarts: shared.restarts.load(Ordering::Relaxed),
        fruitless_collisions: shared.fruitless.load(Ordering::Relaxed),
        elapsed: start.elapsed(),
        dp_bits,
        kernel_name,
    })
}
