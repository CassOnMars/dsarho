//! End-to-end NFS-DL Driver orchestrating all 6 stages:
//! 1. Polynomial Selection (`polyselect`)
//! 2. Schirokauer Map Setup (`schirokauer`)
//! 3. Parallel NEON Line / Special-q Lattice Sieving (`sieve`)
//! 4. Right-Kernel Filtering & Structured Gaussian Elimination (`filter`)
//! 5. Parallel Sparse Linear Algebra mod q (`linalg`)
//! 6. Individual Logarithm via Rational Reconstruction + Special-q Descent (`descent`)

use std::thread;
use std::time::{Duration, Instant};

use crate::bigint::BigUint;
use crate::nfs::descent::solve_individual_dlp;
use crate::nfs::filter::{filter_and_merge, reconstruct_vlogs};
use crate::nfs::linalg::{BwShardMode, find_right_kernel_with_mode};
use crate::nfs::polyselect::select_polynomial;
use crate::nfs::schirokauer::SchirokauerCtx;
use crate::nfs::sieve::{
    FactorBase, SieveParams, collect_relations, load_relations_files, save_relations_file,
};

#[derive(Clone, Debug)]
pub struct NfsConfig {
    pub threads: usize,
    pub seed: u64,
    pub verbose: bool,
    pub degree: Option<usize>,
    pub fb_bound: Option<u64>,
    pub lp_bound: Option<u64>,
    pub force_lattice: Option<bool>,
    pub special_q_min: Option<u64>,
    pub special_q_max: Option<u64>,
    /// Multi-node strided special-q shard `(shard_idx, num_shards)` (default `(0, 1)`).
    pub q_shard: (usize, usize),
    /// Optional relation file to write collected relations to.
    pub save_rels: Option<String>,
    /// If true, stop after sieving and saving relations (multi-node sieve worker mode).
    pub sieve_only: bool,
    /// Optional shard relation files to load & merge instead of sieving from scratch.
    pub load_rels: Vec<String>,
    /// Optional raw relation target cap (useful for `--sieve-only` shards).
    pub target_rels: Option<usize>,
    /// Zero-sync distributed 2-machine Block-8 Wiedemann shard/merge mode.
    pub bw_mode: BwShardMode,
    /// Use full Two-Number-Field Joux-Lercier `JL(d_f, d_g)` NFS-DL engine (`--jl`).
    pub use_jl: bool,
    /// Use Single-Side f-Sieve + 2-Stage Subtree-Checkpointed Bernstein (`S1-Bern2St`) on Side g (`--s1-bern`).
    pub use_s1_bernstein: bool,
    /// Use full Multi-Field Barbulescu-Pierrot `MNFS-JL(d_f, d_g; V)` NFS-DL engine (`--mnfs`).
    pub use_mnfs: bool,
    /// Number of Side-1 algebraic fields `V` for `--mnfs` (default `3`, clamped to `2..=d_g+1`).
    pub mnfs_v: usize,
    /// Deep offline 10-core polyselect time budget in seconds (`0.0` = fast default ~1.2s; `> 0.0` = CRT mod 2310 + multi-root + wider root-sieve).
    pub poly_secs: f64,
}

impl Default for NfsConfig {
    fn default() -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            threads,
            seed: crate::rng::os_seed(),
            verbose: true,
            degree: None,
            fb_bound: None,
            lp_bound: None,
            force_lattice: None,
            special_q_min: None,
            special_q_max: None,
            q_shard: (0, 1),
            save_rels: None,
            sieve_only: false,
            load_rels: Vec::new(),
            target_rels: None,
            bw_mode: BwShardMode::Local,
            use_jl: false,
            use_s1_bernstein: false,
            use_mnfs: false,
            mnfs_v: 3,
            poly_secs: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NfsResult {
    pub x: BigUint,
    pub elapsed: Duration,
    pub poly_degree: usize,
    pub raw_relations: usize,
    pub core_rows: usize,
    pub core_cols: usize,
    pub vlogs_recovered: usize,
    pub sieve_time: Duration,
    pub filter_time: Duration,
    pub linalg_time: Duration,
    pub descent_time: Duration,
}

/// Solve `g^x ≡ y (mod p)` in prime-order subgroup `<g>` of order `q` using NFS-DL!
pub fn solve_dlp_nfs(
    p: &BigUint,
    g_in: &BigUint,
    q: &BigUint,
    y_in: &BigUint,
    cfg: &NfsConfig,
) -> Result<NfsResult, String> {
    let total_start = Instant::now();

    if p <= &BigUint::from_u64(3) || p.is_even() {
        return Err("modulus p must be an odd prime > 3".to_string());
    }
    if q < &BigUint::from_u64(3) || q.is_even() {
        return Err("NFS-DL requires an odd prime subgroup order q >= 3".to_string());
    }

    let g = g_in.rem(p);
    let y = y_in.rem(p);
    if g.is_zero() || y.is_zero() {
        return Err("g and y must be non-zero mod p".to_string());
    }
    if y.is_one() {
        return Ok(NfsResult {
            x: BigUint::zero(),
            elapsed: total_start.elapsed(),
            poly_degree: 0,
            raw_relations: 0,
            core_rows: 0,
            core_cols: 0,
            vlogs_recovered: 0,
            sieve_time: Duration::ZERO,
            filter_time: Duration::ZERO,
            linalg_time: Duration::ZERO,
            descent_time: Duration::ZERO,
        });
    }
    if y == g {
        return Ok(NfsResult {
            x: BigUint::one(),
            elapsed: total_start.elapsed(),
            poly_degree: 0,
            raw_relations: 0,
            core_rows: 0,
            core_cols: 0,
            vlogs_recovered: 0,
            sieve_time: Duration::ZERO,
            filter_time: Duration::ZERO,
            linalg_time: Duration::ZERO,
            descent_time: Duration::ZERO,
        });
    }

    if g.mod_pow(q, p).is_one() && !y.mod_pow(q, p).is_one() {
        return Err("invalid DSA instance: g^q ≡ 1 (mod p) but y^q ≢ 1 (mod p)".to_string());
    }
    if cfg.use_mnfs {
        return crate::nfs::mnfs::solve_dlp_nfs_mnfs(p, g_in, q, y_in, cfg);
    }
    if cfg.use_jl {
        return crate::nfs::jl::solve_dlp_nfs_jl(p, g_in, q, y_in, cfg);
    }

    // Stage 1: Polynomial selection
    let t_poly = Instant::now();
    let poly = select_polynomial(p, q, cfg.degree)?;
    if cfg.verbose {
        eprintln!(
            "[nfs-poly]  selected deg-{} poly (a_d={}, c_1={}) in {:.3}s | m={} bits | alpha={:.2} | E={:.2e} | skew={:.1}",
            poly.degree,
            poly.leading_coeff,
            poly.rat_c1,
            t_poly.elapsed().as_secs_f64(),
            poly.m.bit_len(),
            poly.alpha,
            poly.murphy_e,
            poly.skewness
        );
    }

    // Stage 2: Schirokauer context
    let schir = SchirokauerCtx::new(&poly.f, q)?;
    if cfg.verbose {
        eprintln!(
            "[nfs-schir] {} independent Schirokauer maps (eps={} bits, q^2={} bits)",
            schir.num_maps,
            schir.eps.bit_len(),
            schir.q2.bit_len()
        );
    }

    // Build sieving parameters & factor bases
    let mut params = SieveParams::for_bits(p.bit_len());
    if let Some(b) = cfg.fb_bound {
        params.b_rat = b;
        params.b_alg = b;
    }
    if let Some(lp) = cfg.lp_bound {
        params.lp_bound = lp;
    }
    if let Some(lat) = cfg.force_lattice {
        params.use_lattice = lat;
        if lat {
            if params.lattice_j == 0 {
                params.lattice_j = 128;
            }
            if params.special_q_min == 0 {
                params.special_q_min = params.b_alg + 1;
                params.special_q_max = params.b_alg * 25;
            }
            if p.bit_len() <= 130 {
                params.half_width = params.half_width.min(8_192);
            }
        }
    }
    if let Some(qmin) = cfg.special_q_min {
        params.special_q_min = qmin;
        params.use_lattice = true;
    }
    if let Some(qmax) = cfg.special_q_max {
        params.special_q_max = qmax;
        params.use_lattice = true;
    }
    params.q_shard = cfg.q_shard;
    params.target_rels_cap = cfg.target_rels;

    let fb = FactorBase::build(
        &poly,
        q,
        params.b_rat,
        params.b_alg,
        params.lp_bound,
        params.max_lps,
        params.log_scale,
    );
    if cfg.verbose {
        eprintln!(
            "[nfs-fb]    B_R={}, B_A={}, LP_bound={} ({}-LP) | FB size: {} rat + {} alg = {} ideals (mode: {})",
            fb.b_rat,
            fb.b_alg,
            fb.lp_bound,
            fb.max_lps,
            fb.rat_primes.len(),
            fb.alg_ideals.len(),
            fb.total_fb_size(),
            if params.use_lattice {
                "special-q lattice sieve"
            } else {
                "NEON segmented line sieve"
            }
        );
    }

    // Compile Metal GPU lattice sieve engine ONCE (shared between Stage 3 Sieving & Stage 6 Descent!)
    #[cfg(target_os = "macos")]
    let gpu_sieve = if params.use_lattice && fb.total_fb_size() >= 600 && crate::metal::is_gpu_enabled()
    {
        crate::metal::sieve_gpu::MetalSieveEngine::new(&poly, &fb).ok()
    } else {
        None
    };

    // Stage 3: Parallel Sieving (or merge pre-sieved multi-machine shard files!)
    let t_sieve = Instant::now();
    let rels = if !cfg.load_rels.is_empty() {
        let loaded = load_relations_files(&cfg.load_rels)?;
        if cfg.verbose {
            eprintln!(
                "[nfs-sieve] loaded & deduplicated {} relations from {} shard file(s) in {:.3}s",
                loaded.len(),
                cfg.load_rels.len(),
                t_sieve.elapsed().as_secs_f64()
            );
        }
        loaded
    } else {
        #[cfg(target_os = "macos")]
        let r = if let Some(ref engine) = gpu_sieve {
            match engine.collect_relations(&poly, &fb, q, &params, cfg.threads, cfg.verbose) {
                Ok(r) => r,
                Err(_) => collect_relations(&poly, &fb, q, &params, cfg.threads, cfg.verbose),
            }
        } else {
            collect_relations(&poly, &fb, q, &params, cfg.threads, cfg.verbose)
        };
        #[cfg(not(target_os = "macos"))]
        let r = collect_relations(&poly, &fb, q, &params, cfg.threads, cfg.verbose);
        r
    };
    let sieve_time = t_sieve.elapsed();
    let raw_relations = rels.len();

    if let Some(ref out_path) = cfg.save_rels {
        save_relations_file(out_path, &rels)?;
        if cfg.verbose {
            eprintln!(
                "[nfs-sieve] saved {} relations to '{}'",
                rels.len(),
                out_path
            );
        }
    }
    if cfg.sieve_only {
        return Ok(NfsResult {
            x: BigUint::zero(),
            elapsed: total_start.elapsed(),
            poly_degree: poly.degree,
            raw_relations,
            core_rows: 0,
            core_cols: 0,
            vlogs_recovered: 0,
            sieve_time,
            filter_time: Duration::ZERO,
            linalg_time: Duration::ZERO,
            descent_time: Duration::ZERO,
        });
    }

    // Stage 4: Filtering + Schirokauer + Structured Gaussian Elimination
    let t_filter = Instant::now();
    let sys = filter_and_merge(&rels, &schir, cfg.threads, cfg.verbose)?;
    let filter_time = t_filter.elapsed();
    let core_rows = sys.core_rows.len();
    let core_cols = sys.num_core_cols;

    // Stage 5: Parallel Sparse Linear Algebra mod q (or zero-sync 2-node BW shard / merge)
    let t_linalg = Instant::now();
    let core_kernel = find_right_kernel_with_mode(
        &sys.core_rows,
        sys.num_core_cols,
        q,
        cfg.threads,
        cfg.seed,
        &cfg.bw_mode,
        cfg.verbose,
    )?;
    if matches!(cfg.bw_mode, BwShardMode::ComputeShard { .. }) {
        return Ok(NfsResult {
            x: BigUint::zero(),
            elapsed: total_start.elapsed(),
            poly_degree: poly.degree,
            raw_relations,
            core_rows,
            core_cols,
            vlogs_recovered: 0,
            sieve_time,
            filter_time,
            linalg_time: t_linalg.elapsed(),
            descent_time: Duration::ZERO,
        });
    }
    let mut vlogs = reconstruct_vlogs(&sys, &core_kernel, q)?;
    let linalg_time = t_linalg.elapsed();
    let vlogs_recovered = vlogs.ideal_logs.len();
    if cfg.verbose {
        eprintln!(
            "[nfs-vlogs] reconstructed & verified {} virtual logs (incl. large primes) in {:.3}s",
            vlogs_recovered,
            linalg_time.as_secs_f64()
        );
    }

    // Stage 6: Individual Logarithm (Rational Reconstruction + Special-q Descent)
    let t_descent = Instant::now();
    #[cfg(target_os = "macos")]
    let x = solve_individual_dlp(
        p,
        &g,
        q,
        &y,
        &poly,
        &fb,
        &schir,
        &mut vlogs,
        gpu_sieve.as_ref(),
        cfg.threads,
        cfg.seed,
        cfg.verbose,
    )?;
    #[cfg(not(target_os = "macos"))]
    let x = solve_individual_dlp(
        p,
        &g,
        q,
        &y,
        &poly,
        &fb,
        &schir,
        &mut vlogs,
        cfg.threads,
        cfg.seed,
        cfg.verbose,
    )?;
    let descent_time = t_descent.elapsed();

    Ok(NfsResult {
        x,
        elapsed: total_start.elapsed(),
        poly_degree: poly.degree,
        raw_relations,
        core_rows,
        core_cols,
        vlogs_recovered,
        sieve_time,
        filter_time,
        linalg_time,
        descent_time,
    })
}
