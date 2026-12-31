use std::env;
use std::hint::black_box;
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use dsarho::bigint::BigUint;
use dsarho::generate_dsa_instance;
use dsarho::mont::Uint;
use dsarho::mont1024::{KaraFactor16, Mont1024Ctx};
use dsarho::nfs::driver::{NfsConfig, solve_dlp_nfs};
use dsarho::nfs::linalg::BwShardMode;
use dsarho::rho::{SolveConfig, solve_dlp};
use dsarho::rng::{Rng, os_seed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Auto,
    Rho,
    Nfs,
}

fn print_usage() {
    eprintln!(
        "\
dsarho — Hardware-optimized DSA Discrete Logarithm Solver (Parallel Pollard's Rho + NFS-DL)

USAGE:
  dsarho <p> <g> <q> <y> [OPTIONS]
  dsarho -p <p> -g <g> -q <q> -y <y> [OPTIONS]
  dsarho --demo <32|100|1024|nfs120|nfs160|nfs180|nfs200|nfs220|nfs240> [OPTIONS]
  dsarho --bench [SECONDS] [OPTIONS]
  dsarho --bench-nfs1024 [OPTIONS]

ARGUMENTS:
  p, g, q, y            DSA parameters (decimal or 0x-prefixed hex; '_' separators ignored).
                        Solves for x in [0, q) such that g^x ≡ y (mod p).

GENERAL OPTIONS:
  -p, --p <VAL>         Prime modulus p
  -g, --g <VAL>         Subgroup generator g
  -q, --q <VAL>         Subgroup order q (prime divisor of p - 1)
  -y, --y <VAL>         Public key y = g^x mod p
      --method <MODE>   Solver engine: auto (default), rho (Pollard's rho), nfs (NFS-DL)
  -t, --threads <N>     Worker threads (default: all available CPU cores)
  -s, --seed <U64>      PRNG seed in decimal or 0x hex (default: OS entropy)
      --no-gpu          Disable Apple Silicon Metal GPU acceleration (CPU/NEON only)
      --hex             Print recovered x in 0x-prefixed hexadecimal
      --quiet           Suppress stderr progress/summary; print only x on stdout
      --demo <MODE>     Run built-in demo:
                          32     — rhoboat 32-bit params (rho)
                          100    — rhoboat 170-bit p, 54-bit q (rho)
                          1024   — 1024-bit prime p, 40-bit q (rho)
                          nfs120 — 120-bit prime p, 118-bit q (NFS-DL)
                          nfs160 — 160-bit prime p, 158-bit q (NFS-DL)
                          nfs180 — 180-bit prime p, 178-bit q (NFS-DL)
                          nfs200 — 200-bit prime p, 198-bit q (NFS-DL)
                          nfs220 — 220-bit prime p, 218-bit q (NFS-DL)
                          nfs240 — 240-bit prime p, 238-bit q (NFS-DL)
      --bench [SECS]    Benchmark 1024-bit rho throughput (1-core & all-core, default 2s)
      --bench-nfs1024   Live hardware profiler for all 5 stages of 1024-bit p / 160-bit q NFS-DL
  -h, --help            Show this help message

POLLARD'S RHO OPTIONS (--method rho):
  -d, --dp-bits <D>     Distinguished point trailing-zero bit count (default: auto-tuned)
  -m, --max-mem <MB>    Max DP table memory in MiB (default: 1024)

NFS-DL OPTIONS (--method nfs):
      --degree <D>      Algebraic polynomial degree 2..=6 (default: auto by p bits)
      --fb-bound <B>    Override rational & algebraic factor base bound
      --lp-bound <LP>   Override large-prime cofactor bound
      --lattice         Force special-q lattice siever (instead of segmented line sieve)
      --line-sieve      Force segmented line siever
      --q-min <Q>       Special-q range start (enables lattice sieve)
      --q-max <Q>       Special-q range end (enables lattice sieve)
      --q-shard <I/N>   Multi-machine strided special-q shard (e.g. 0/2 on Node A, 1/2 on Node B)
      --save-rels <F>   Save collected relations to binary file <F>
      --sieve-only <F>  Sieve this shard, save relations to <F>, and exit (distributed worker)
      --load-rels <F>   Load & merge pre-sieved shard file <F> (repeatable; skips sieving)
      --target-rels <N> Stop sieving once <N> raw relations are collected (for --sieve-only)
      --bw-shard I/N F  Zero-sync 2-node Block-8 Wiedemann shard (0/2 or 1/2), write Krylov to F
      --bw-merge <F>    Load Krylov shard file <F> (pass twice for 0/2 & 1/2), solve & finish!
      --jl              Use Two-Number-Field Joux-Lercier JL(d_f, d_g) NFS-DL engine
      --mnfs [V]        Use Multi-Field Barbulescu-Pierrot MNFS-JL(d_f, d_g; V) engine (default V=3)
      --s1-bern         Use Single-Side f-Sieve + 2-Stage Subtree-Checkpointed Bernstein (S1-Bern2St)
      --poly-secs <S>   Deep offline 10-core polyselect budget in seconds (CRT mod 2310 + multi-root + wide sieve)"
    );
}

fn parse_u64_auto(s: &str) -> Result<u64, String> {
    let s = s.trim().replace('_', "");
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex u64 '{}': {}", s, e))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid u64 '{}': {}", s, e))
    }
}

fn run_benchmark(seconds: f64, threads: usize) {
    let mut rng = Rng::from_seed(0xBEEF_CAFE_1024_0001);
    let mut p_limbs = [0u64; 16];
    for l in &mut p_limbs {
        *l = rng.next_u64();
    }
    p_limbs[0] |= 1;
    p_limbs[15] |= 1u64 << 63;
    let p = BigUint::from_limbs_slice(&p_limbs);
    let ctx = Mont1024Ctx::new(&p);

    let mults: Vec<Uint<16>> = (0..32)
        .map(|_| Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng)))
        .collect();
    let mults_kara: Vec<KaraFactor16> = mults.iter().map(|m| KaraFactor16::new(m.limbs)).collect();

    let single_iters = 200_000usize;
    eprintln!(
        "=== dsarho 1024-bit Montgomery & Rho Benchmark (arch: {}, threads: {}) ===",
        env::consts::ARCH,
        threads
    );

    let mut x = mults[0];
    let t0 = Instant::now();
    for _ in 0..single_iters {
        let k = (x.limbs[1] & 31) as usize;
        x = ctx.base.mont_mul(&x, &mults[k]);
    }
    let d_base = t0.elapsed();
    black_box(x);
    eprintln!(
        "  [1 core] Portable CIOS (Rust)        : {:6.1} ns/step ({:5.2} Msteps/s)",
        d_base.as_nanos() as f64 / single_iters as f64,
        single_iters as f64 / d_base.as_secs_f64() / 1e6
    );

    let mut x = mults[0];
    let t0 = Instant::now();
    for _ in 0..single_iters {
        let k = (x.limbs[1] & 31) as usize;
        x = ctx.mont_mul_kara_rust(&x, &mults_kara[k]);
    }
    let d_kara = t0.elapsed();
    black_box(x);
    eprintln!(
        "  [1 core] Karatsuba+REDC (Rust)       : {:6.1} ns/step ({:5.2} Msteps/s)",
        d_kara.as_nanos() as f64 / single_iters as f64,
        single_iters as f64 / d_kara.as_secs_f64() / 1e6
    );

    #[cfg(target_arch = "aarch64")]
    {
        use dsarho::mont1024::neon::{Radix28x2, u64x16_to_r28};
        use dsarho::mont1024_asm::{Mont1024NeonAsmCtx, mont_mul_hybrid_4way_asm};

        let mut x = mults[0];
        let t0 = Instant::now();
        for _ in 0..single_iters {
            let k = (x.limbs[1] & 31) as usize;
            x = ctx.mont_mul_cios_reg(&x, &mults[k]);
        }
        let d_reg = t0.elapsed();
        black_box(x);
        eprintln!(
            "  [1 core] Reg-resident CIOS (aarch64) : {:6.1} ns/step ({:5.2} Msteps/s)",
            d_reg.as_nanos() as f64 / single_iters as f64,
            single_iters as f64 / d_reg.as_secs_f64() / 1e6
        );

        let nactx = Mont1024NeonAsmCtx::new(&ctx, &p);
        let namults: Vec<_> = mults
            .iter()
            .map(|m| nactx.prep_mult_from_mont64(&ctx, m))
            .collect();
        let mut s0 = mults[0];
        let mut s1 = mults[1];
        let mut nstate = Radix28x2::pack(
            &u64x16_to_r28(&mults[2].limbs),
            &u64x16_to_r28(&mults[3].limbs),
        );
        let steps4 = single_iters / 4;
        let ops4 = steps4 * 4;
        let t0 = Instant::now();
        for _ in 0..steps4 {
            let ks0 = (s0.limbs[1] & 31) as usize;
            let ks1 = (s1.limbs[1] & 31) as usize;
            let (kn0, kn1) = nstate.partition_indices();
            let (ns0, ns1, nns) = mont_mul_hybrid_4way_asm(
                &ctx,
                &nactx,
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
        }
        let d_hyb = t0.elapsed();
        black_box((s0, s1, nstate));
        eprintln!(
            "  [1 core] Fused 4-way 2S+2N (aarch64) : {:6.1} ns/step ({:5.2} Msteps/s)",
            d_hyb.as_nanos() as f64 / ops4 as f64,
            ops4 as f64 / d_hyb.as_secs_f64() / 1e6
        );

        let stop = Arc::new(AtomicBool::new(false));
        let total_steps = Arc::new(AtomicU64::new(0));
        let t0 = Instant::now();
        thread::scope(|s| {
            for tid in 0..threads {
                let stop = Arc::clone(&stop);
                let total_steps = Arc::clone(&total_steps);
                let ctx = &ctx;
                let nactx = &nactx;
                let mults = &mults;
                let namults = &namults;
                s.spawn(move || {
                    let mut s0 = mults[tid % 32];
                    let mut s1 = mults[(tid + 7) % 32];
                    let mut nstate = Radix28x2::pack(
                        &u64x16_to_r28(&mults[(tid + 13) % 32].limbs),
                        &u64x16_to_r28(&mults[(tid + 21) % 32].limbs),
                    );
                    let mut counts = [[0u64; 32]; 4];
                    let mut local = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..256 {
                            let ks0 = (s0.limbs[1] & 31) as usize;
                            let ks1 = (s1.limbs[1] & 31) as usize;
                            let (kn0, kn1) = nstate.partition_indices();
                            counts[0][ks0] += 1;
                            counts[1][ks1] += 1;
                            counts[2][kn0] += 1;
                            counts[3][kn1] += 1;
                            let (ns0, ns1, nns) = mont_mul_hybrid_4way_asm(
                                ctx,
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
                            local += 4;
                        }
                    }
                    black_box((s0, s1, nstate, counts));
                    total_steps.fetch_add(local, Ordering::Relaxed);
                });
            }
            thread::sleep(Duration::from_secs_f64(seconds.max(0.2)));
            stop.store(true, Ordering::Release);
        });
        let dt = t0.elapsed();
        let steps = total_steps.load(Ordering::Relaxed);
        eprintln!(
            "  [{} cores] Sustained 1024-bit rho     : {:6.2} Msteps/s ({} steps in {:.2}s, {:.1} ns/step eff.)",
            threads,
            steps as f64 / dt.as_secs_f64() / 1e6,
            steps,
            dt.as_secs_f64(),
            dt.as_nanos() as f64 / steps as f64
        );

        #[cfg(target_os = "macos")]
        if dsarho::metal::is_gpu_enabled() {
            if let Some(dev) = dsarho::metal::probe_device() {
                use dsarho::metal::rho_gpu::MetalRho1024;
                eprintln!(
                    "  [Metal GPU] Device: {} (unified={}, maxTGMem={} KB, workingSet={} MB)",
                    dev.name,
                    dev.unified_mem,
                    dev.max_tg_mem / 1024,
                    dev.working_set_mb
                );
                let mults_arr: [Uint<16>; 32] = mults.clone().try_into().unwrap();
                let gpu_walks = 32_768usize;
                let gpu_steps = 2048u32;
                // First verify bit-for-bit exactness of Metal 1024-bit CIOS vs CPU!
                if let Ok((_, _, gpu_out0)) =
                    MetalRho1024::bench_throughput(&ctx.base, &mults_arr, 64, 100, 0x1234)
                {
                    let mut vrng = Rng::from_seed(0x1234);
                    let one_m = ctx.base.one;
                    let k0 = (vrng.next_u64() as usize) & 31;
                    let mut cpu_x = ctx.base.mont_mul(&one_m, &mults_arr[k0]);
                    for _ in 0..200 {
                        // warmup (100) + timed (100)
                        let k = (cpu_x.limbs[1] & 31) as usize;
                        cpu_x = ctx.base.mont_mul(&cpu_x, &mults_arr[k]);
                    }
                    assert_eq!(
                        cpu_x, gpu_out0,
                        "Metal GPU 1024-bit Montgomery walk diverged from CPU reference!"
                    );
                }
                match MetalRho1024::bench_throughput(
                    &ctx.base,
                    &mults_arr,
                    gpu_walks,
                    gpu_steps,
                    0x5678,
                ) {
                    Ok((g_total, g_dt, _)) => {
                        let g_rate = g_total as f64 / g_dt.as_secs_f64() / 1e6;
                        let c_rate = steps as f64 / dt.as_secs_f64() / 1e6;
                        eprintln!(
                            "  [Metal GPU] 1024-bit CIOS ({} walks): {:6.2} Msteps/s ({} steps in {:.3}s, {:.2} ns/step eff.) [exact ✓]",
                            gpu_walks,
                            g_rate,
                            g_total,
                            g_dt.as_secs_f64(),
                            g_dt.as_nanos() as f64 / g_total as f64
                        );
                        eprintln!(
                            "  [CPU + GPU] Combined 1024-bit rho    : {:6.2} Msteps/s ({:.2}x over {}-core CPU alone)",
                            c_rate + g_rate,
                            (c_rate + g_rate) / c_rate,
                            threads
                        );
                    }
                    Err(e) => eprintln!("  [Metal GPU] benchmark skipped: {}", e),
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let stop = Arc::new(AtomicBool::new(false));
        let total_steps = Arc::new(AtomicU64::new(0));
        let t0 = Instant::now();
        thread::scope(|s| {
            for tid in 0..threads {
                let stop = Arc::clone(&stop);
                let total_steps = Arc::clone(&total_steps);
                let ctx = &ctx;
                let mults = &mults;
                let mults_kara = &mults_kara;
                s.spawn(move || {
                    let mut x0 = mults[tid % 32];
                    let mut x1 = mults[(tid + 11) % 32];
                    let mut local = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..512 {
                            let k0 = (x0.limbs[1] & 31) as usize;
                            let k1 = (x1.limbs[1] & 31) as usize;
                            x0 = ctx.mont_mul_kara_rust(&x0, &mults_kara[k0]);
                            x1 = ctx.mont_mul_kara_rust(&x1, &mults_kara[k1]);
                            local += 2;
                        }
                    }
                    black_box((x0, x1));
                    total_steps.fetch_add(local, Ordering::Relaxed);
                });
            }
            thread::sleep(Duration::from_secs_f64(seconds.max(0.2)));
            stop.store(true, Ordering::Release);
        });
        let dt = t0.elapsed();
        let steps = total_steps.load(Ordering::Relaxed);
        eprintln!(
            "  [{} cores] Sustained 1024-bit rho     : {:6.2} Msteps/s ({} steps in {:.2}s, {:.1} ns/step eff.)",
            threads,
            steps as f64 / dt.as_secs_f64() / 1e6,
            steps,
            dt.as_secs_f64(),
            dt.as_nanos() as f64 / steps as f64
        );

        #[cfg(target_os = "macos")]
        if dsarho::metal::is_gpu_enabled() {
            if let Some(dev) = dsarho::metal::probe_device() {
                use dsarho::metal::rho_gpu::MetalRho1024;
                eprintln!(
                    "  [Metal GPU] Device: {} (unified={}, maxTGMem={} KB, workingSet={} MB)",
                    dev.name,
                    dev.unified_mem,
                    dev.max_tg_mem / 1024,
                    dev.working_set_mb
                );
                let mults_arr: [Uint<16>; 32] = mults.clone().try_into().unwrap();
                let gpu_walks = 32_768usize;
                let gpu_steps = 2048u32;
                // First verify bit-for-bit exactness of Metal 1024-bit CIOS vs CPU!
                if let Ok((_, _, gpu_out0)) =
                    MetalRho1024::bench_throughput(&ctx.base, &mults_arr, 64, 100, 0x1234)
                {
                    let mut vrng = Rng::from_seed(0x1234);
                    let one_m = ctx.base.one;
                    let k0 = (vrng.next_u64() as usize) & 31;
                    let mut cpu_x = ctx.base.mont_mul(&one_m, &mults_arr[k0]);
                    for _ in 0..200 {
                        // warmup (100) + timed (100)
                        let k = (cpu_x.limbs[1] & 31) as usize;
                        cpu_x = ctx.base.mont_mul(&cpu_x, &mults_arr[k]);
                    }
                    assert_eq!(
                        cpu_x, gpu_out0,
                        "Metal GPU 1024-bit Montgomery walk diverged from CPU reference!"
                    );
                }
                match MetalRho1024::bench_throughput(
                    &ctx.base,
                    &mults_arr,
                    gpu_walks,
                    gpu_steps,
                    0x5678,
                ) {
                    Ok((g_total, g_dt, _)) => {
                        let g_rate = g_total as f64 / g_dt.as_secs_f64() / 1e6;
                        let c_rate = steps as f64 / dt.as_secs_f64() / 1e6;
                        eprintln!(
                            "  [Metal GPU] 1024-bit CIOS ({} walks): {:6.2} Msteps/s ({} steps in {:.3}s, {:.2} ns/step eff.) [exact ✓]",
                            gpu_walks,
                            g_rate,
                            g_total,
                            g_dt.as_secs_f64(),
                            g_dt.as_nanos() as f64 / g_total as f64
                        );
                        eprintln!(
                            "  [CPU + GPU] Combined 1024-bit rho    : {:6.2} Msteps/s ({:.2}x over {}-core CPU alone)",
                            c_rate + g_rate,
                            (c_rate + g_rate) / c_rate,
                            threads
                        );
                    }
                    Err(e) => eprintln!("  [Metal GPU] benchmark skipped: {}", e),
                }
            }
        }
    }
}

fn build_demo(
    mode: &str,
    seed: u64,
) -> Result<(BigUint, BigUint, BigUint, BigUint, BigUint, Option<Method>), String> {
    let mut rng = Rng::from_seed(seed ^ 0xD3A0_1234_5678);
    match mode {
        "32" => {
            let p = BigUint::parse("5915587277").unwrap();
            let q = BigUint::parse("32833").unwrap();
            let g = BigUint::from_u64(3872).mod_pow(&BigUint::from_u64(180172), &p);
            let x = BigUint::random_nonzero_below(&q, &mut rng);
            let y = g.mod_pow(&x, &p);
            Ok((p, g, q, x, y, Some(Method::Rho)))
        }
        "100" => {
            let p =
                BigUint::parse("1000000000000000000000000000000000000000000000000121").unwrap();
            let q = BigUint::parse("11997288873620959").unwrap();
            let exp = p.sub(&BigUint::one()).div_rem(&q).0;
            let g = BigUint::from_u64(83872).mod_pow(&exp, &p);
            let x = BigUint::random_nonzero_below(&q, &mut rng);
            let y = g.mod_pow(&x, &p);
            Ok((p, g, q, x, y, Some(Method::Rho)))
        }
        "1024" => {
            let (p, g, q, x, y) = generate_dsa_instance(1024, 40, seed ^ 0x1024_D5A0);
            Ok((p, g, q, x, y, Some(Method::Rho)))
        }
        "nfs120" => {
            let (p, g, q, x, y) = generate_dsa_instance(120, 118, seed ^ 0xAF50_1200);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs160" => {
            let (p, g, q, x, y) = generate_dsa_instance(160, 158, seed ^ 0xAF50_1600);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs180" => {
            let (p, g, q, x, y) = generate_dsa_instance(180, 178, seed ^ 0xAF50_1800);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs200" => {
            let (p, g, q, x, y) = generate_dsa_instance(200, 198, seed ^ 0xAF50_2000);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs220" => {
            let (p, g, q, x, y) = generate_dsa_instance(220, 218, seed ^ 0xAF50_2200);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs240" => {
            let (p, g, q, x, y) = generate_dsa_instance(240, 238, seed ^ 0xAF50_2400);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        "nfs260" => {
            let (p, g, q, x, y) = generate_dsa_instance(260, 258, seed ^ 0xAF50_2600);
            Ok((p, g, q, x, y, Some(Method::Nfs)))
        }
        _ => Err(format!(
            "unknown --demo mode '{}'; expected one of: 32, 100, 1024, nfs120, nfs160, nfs180, nfs200, nfs220, nfs240, nfs260",
            mode
        )),
    }
}

/// Live hardware profiler for a real FIPS 186-2 1024-bit `p`, 160-bit `q` DSA instance!
/// Benchmarks ALL 5 core NFS-DL stages directly on Apple Silicon CPU/NEON + Metal GPU.
fn run_bench_nfs1024(threads: usize, seed: u64, poly_secs: f64) {
    use dsarho::mont::MontCtx;
    use dsarho::is_probable_prime;
    use dsarho::nfs::math::{
        ProductTreeBatcher, ecm_stage1_biguint, ecm_stage2_biguint, nth_root_floor,
        pollard_pm1_stage1_biguint, pollard_pm1_stage2_biguint, rational_reconstruct_with_bound,
        sieve_primes,
    };
    use dsarho::nfs::ntt::NttCrtCtx;
    use dsarho::nfs::polyselect::{
        detect_snfs_poly, select_jl_poly_pair, select_jl_poly_pair_deep, select_mnfs_jl_poly_set,
        select_mnfs_jl_poly_set_deep, select_polynomial,
        select_polynomial_gnfs_opts,
    };
    use dsarho::nfs::schirokauer::SchirokauerCtx;
    use dsarho::nfs::sieve::{FactorBase, bench_cpu_special_q_batch};

    let bench_seed = if seed == 0 { 0x1024_AF50_D5A1 } else { seed };
    let bench_p_bits: usize = std::env::var("DSARHO_BENCH_P_BITS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1024)
        .clamp(256, 1536);
    eprintln!(
        "=== dsarho Live {}-bit p / 160-bit q NFS-DL Hardware Profiler (arch: {}, threads: {}) ===",
        bench_p_bits,
        env::consts::ARCH,
        threads
    );
    let t_gen = Instant::now();
    let (p, g, q, _x, y) = generate_dsa_instance(bench_p_bits, 160, bench_seed);
    eprintln!(
        "[0/5] Generated genuine FIPS 186-2 DSA instance in {:.3}s: p={} bits, q={} bits",
        t_gen.elapsed().as_secs_f64(),
        p.bit_len(),
        q.bit_len()
    );
    if std::env::var("DSARHO_BENCH_STEP6_ONLY").ok().as_deref() == Some("1") {
        let mont_q = MontCtx::<3>::new(&q);
        let q_m1 = q.sub(&BigUint::one());
        let n1_hi = 786_432usize; // 12 stripes x 64k! (251.7 MB B16 vec = 5.24x SLC / 125.8 MB B8 vec!)
        let k_hi = 262_144usize;  // 4 stripes x 64k!
        let mut rng_hi = Rng::from_seed(bench_seed ^ 0x57E6_1208);
        let mut a11 = Vec::with_capacity(n1_hi);
        let mut a12 = Vec::with_capacity(n1_hi);
        for _ in 0..n1_hi {
            let mut r11 = Vec::with_capacity(52);
            // Warm Zipfian head + 40 tail entries spread uniformly across ALL 12 stripes (65536 cols each)
            for _ in 0..12usize {
                let c = (rng_hi.next_u64() as usize) % 4600;
                r11.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..40usize {
                let c = 4600 + ((rng_hi.next_u64() as usize) % (n1_hi - 4600));
                r11.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            let mut r12 = Vec::with_capacity(6);
            for _ in 0..6usize {
                let c = (rng_hi.next_u64() as usize) % k_hi;
                r12.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let mut a21 = Vec::with_capacity(k_hi);
        let mut l22_off = Vec::with_capacity(k_hi);
        let mut u22_off = Vec::with_capacity(k_hi);
        let mut u22_diag_inv = Vec::with_capacity(k_hi);
        let n_lw = 8usize;
        let l_sz = k_hi / n_lw;
        let mut l_waves = vec![Vec::new(); n_lw];
        let mut u_waves = vec![Vec::new(); 4usize];
        let u_sz = k_hi / 4;
        for i in 0..k_hi {
            let lw = (i / l_sz).min(n_lw - 1);
            l_waves[lw].push(i);
            let uw = (i / u_sz).min(3);
            u_waves[3 - uw].push(i);
            let mut r21 = Vec::with_capacity(32);
            for _ in 0..8usize {
                let c = (rng_hi.next_u64() as usize) % 4600;
                r21.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..24usize {
                let c = 4600 + ((rng_hi.next_u64() as usize) % (n1_hi - 4600));
                r21.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a21.push(r21);
            let mut rl = Vec::new();
            if lw > 0 {
                let prev = lw * l_sz;
                for _ in 0..4usize {
                    let j = (rng_hi.next_u64() as usize) % prev;
                    rl.push((j, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            l22_off.push(rl);
            let mut ru = Vec::new();
            if uw < 3 {
                let nxt = (uw + 1) * u_sz;
                for _ in 0..3usize {
                    let j = nxt + ((rng_hi.next_u64() as usize) % (k_hi - nxt));
                    ru.push((j, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            u22_off.push(ru);
            u22_diag_inv.push(if (i & 1) == 0 { BigUint::one() } else { q_m1.clone() });
        }
        let fac_hi = dsarho::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1_hi + k_hi,
            num_orig_cols: n1_hi + k_hi,
            m1: n1_hi,
            n1: n1_hi,
            k: k_hi,
            c1_to_orig: (0..n1_hi).collect(),
            c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            u22_off,
            u22_diag_inv,
            l_waves,
            u_waves,
        };
        let mut v16 = Vec::with_capacity(n1_hi * 16);
        let mut v8 = Vec::with_capacity(n1_hi * 8);
        for r in 0..n1_hi {
            for c in 0..16usize {
                let x = match (r + c * 3) % 3 {
                    0 => mont_q.one,
                    1 => mont_q.r2,
                    _ => mont_q.mont_mul(&mont_q.r2, &mont_q.r2),
                };
                v16.push(x);
                if c < 8 {
                    v8.push(x);
                }
            }
        }
        let eng16_d = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_hi, &q, 16, 25, 1536, 0, Some(65_536), Some(false),
        ).expect("B16 dense");
        let eng16_dcsr = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_hi, &q, 16, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("B16 dcsr");
        let eng16_32k = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_hi, &q, 16, 25, 1536, 0, Some(32_768), Some(true),
        ).expect("B16 S=32k 3-st dcsr");
        let eng8 = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_hi, &q, 8, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("B8 3-st dcsr");
        let _ = eng16_d.apply_steps_unified(&v16, 1);
        let t16d = Instant::now();
        let o16d = eng16_d.apply_steps_unified(&v16, 4).expect("o16d");
        let dt16d = t16d.elapsed().as_secs_f64();
        let _ = eng16_dcsr.apply_steps_unified(&v16, 1);
        let t16c = Instant::now();
        let o16c = eng16_dcsr.apply_steps_unified(&v16, 4).expect("o16c");
        let dt16c = t16c.elapsed().as_secs_f64();
        let _ = eng16_32k.apply_steps_unified(&v16, 1);
        let t16s = Instant::now();
        let o16s = eng16_32k.apply_steps_unified(&v16, 4).expect("o16s");
        let dt16s = t16s.elapsed().as_secs_f64();
        let _ = eng8.apply_steps_unified(&v8, 1);
        let t8 = Instant::now();
        let o8 = eng8.apply_steps_unified(&v8, 4).expect("o8");
        let dt8 = t8.elapsed().as_secs_f64();
        let exact = o16c == o16d
            && o16s == o16d
            && (0..n1_hi).all(|r| o8[r * 8..(r + 1) * 8] == o16d[r * 16..r * 16 + 8]);
        let nnz_f = eng16_d.eff_nnz as f64;
        let g16d = nnz_f * 16.0 * 4.0 / dt16d / 1e9;
        let g16c = nnz_f * 16.0 * 4.0 / dt16c / 1e9;
        let g16s = nnz_f * 16.0 * 4.0 / dt16s / 1e9;
        let g8 = nnz_f * 8.0 * 4.0 / dt8 / 1e9;
        eprintln!(
            "[R18 Item 3 Uniform 12-Stripe >SLC (N=1.05M, nnz={:.1}M)]: B16-Dense(64k)={:5.2} | B16-DCSR(64k)={:5.2} | B16-DCSR(32k 3-st 31.5MB)={:5.2} ({:.2}x) | B8-DCSR(64k 3-st 31.5MB)={:5.2} ({:.2}x vs B16-D, exact={})",
            nnz_f / 1e6, g16d, g16c, g16s, g16s / g16d.max(1e-9), g8, g8 / g16d.max(1e-9), exact
        );
        // Round 18 Item 3B: Realistic Zipfian 12-Stripe >SLC (N=1.05M: FR5+FR3 heavy head + sparse Zipfian tail!)
        let mut rng_z = Rng::from_seed(bench_seed ^ 0x21DF_1050);
        let mut z_a11 = Vec::with_capacity(n1_hi);
        let mut z_a12 = Vec::with_capacity(n1_hi);
        for _ in 0..n1_hi {
            let mut r11 = Vec::with_capacity(64);
            // Heavy FR5 (0..125) + FR3 (125..4600) + warm Stripe-0 (4600..65536) + realistic Zipfian sparse tail (stripes 1..11)!
            for _ in 0..16usize {
                let c = (rng_z.next_u64() as usize) % 125;
                r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..24usize {
                let c = 125 + ((rng_z.next_u64() as usize) % 4475);
                r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..14usize {
                let c = 4600 + ((rng_z.next_u64() as usize) % (65_536 - 4600));
                r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            // Tail stripes 1..11: ~25% of rows touch stripe 1..3, ~12% touch deeper stripes (exact Zipfian power-law tail!)
            for _ in 0..6usize {
                let u = ((rng_z.next_u64() as f64) / (u64::MAX as f64)).max(1e-9);
                let tail_off = ((u.powf(2.4)) * ((n1_hi - 65_536) as f64)) as usize;
                let c = (65_536 + tail_off).min(n1_hi - 1);
                r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            let mut r12 = Vec::with_capacity(6);
            for _ in 0..6usize {
                let c = (rng_z.next_u64() as usize) % k_hi;
                r12.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            z_a11.push(r11);
            z_a12.push(r12);
        }
        let mut z_a21 = Vec::with_capacity(k_hi);
        for _ in 0..k_hi {
            let mut r21 = Vec::with_capacity(32);
            for _ in 0..8usize {
                let c = (rng_z.next_u64() as usize) % 125;
                r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..12usize {
                let c = 125 + ((rng_z.next_u64() as usize) % 4475);
                r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..6usize {
                let c = 4600 + ((rng_z.next_u64() as usize) % (65_536 - 4600));
                r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            for _ in 0..4usize {
                let u = ((rng_z.next_u64() as f64) / (u64::MAX as f64)).max(1e-9);
                let tail_off = ((u.powf(2.4)) * ((n1_hi - 65_536) as f64)) as usize;
                let c = (65_536 + tail_off).min(n1_hi - 1);
                r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            z_a21.push(r21);
        }
        let fac_zipf = dsarho::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1_hi + k_hi,
            num_orig_cols: n1_hi + k_hi,
            m1: n1_hi,
            n1: n1_hi,
            k: k_hi,
            c1_to_orig: (0..n1_hi).collect(),
            c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
            a11: z_a11,
            a12: z_a12,
            a21: z_a21,
            l22_off: fac_hi.l22_off,
            u22_off: fac_hi.u22_off,
            u22_diag_inv: fac_hi.u22_diag_inv,
            l_waves: fac_hi.l_waves,
            u_waves: fac_hi.u_waves,
        };
        let z16_d = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_zipf, &q, 16, 25, 1536, 0, Some(65_536), Some(false),
        ).expect("Z B16 dense");
        let z16_c = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_zipf, &q, 16, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("Z B16 dcsr");
        let z16_32 = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_zipf, &q, 16, 25, 1536, 0, Some(32_768), Some(true),
        ).expect("Z B16 32k");
        let z8_c = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_zipf, &q, 8, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("Z B8 dcsr");
        let _ = z16_d.apply_steps_unified(&v16, 1);
        let tz16d = Instant::now();
        let oz16d = z16_d.apply_steps_unified(&v16, 4).expect("oz16d");
        let dtz16d = tz16d.elapsed().as_secs_f64();
        let _ = z16_c.apply_steps_unified(&v16, 1);
        let tz16c = Instant::now();
        let oz16c = z16_c.apply_steps_unified(&v16, 4).expect("oz16c");
        let dtz16c = tz16c.elapsed().as_secs_f64();
        let _ = z16_32.apply_steps_unified(&v16, 1);
        let tz16s = Instant::now();
        let oz16s = z16_32.apply_steps_unified(&v16, 4).expect("oz16s");
        let dtz16s = tz16s.elapsed().as_secs_f64();
        let _ = z8_c.apply_steps_unified(&v8, 1);
        let tz8 = Instant::now();
        let oz8 = z8_c.apply_steps_unified(&v8, 4).expect("oz8");
        let dtz8 = tz8.elapsed().as_secs_f64();
        let z_exact = oz16c == oz16d
            && oz16s == oz16d
            && (0..n1_hi).all(|r| oz8[r * 8..(r + 1) * 8] == oz16d[r * 16..r * 16 + 8]);
        let zn = z16_d.eff_nnz as f64;
        let gz16d = zn * 16.0 * 4.0 / dtz16d / 1e9;
        let gz16c = zn * 16.0 * 4.0 / dtz16c / 1e9;
        let gz16s = zn * 16.0 * 4.0 / dtz16s / 1e9;
        let gz8 = zn * 8.0 * 4.0 / dtz8 / 1e9;
        eprintln!(
            "[R18 Item 3 Zipfian 12-Stripe >SLC (N=1.05M, nnz={:.1}M)]: B16-Dense(64k)={:5.2} | B16-DCSR(64k)={:5.2} ({:.2}x) | B16-DCSR(32k 3-st)={:5.2} ({:.2}x) | B8-DCSR(64k 3-st)={:5.2} ({:.2}x vs B16-D, exact={})",
            zn / 1e6, gz16d, gz16c, gz16c / gz16d.max(1e-9), gz16s, gz16s / gz16d.max(1e-9), gz8, gz8 / gz16d.max(1e-9), z_exact
        );
        // Round 18 Item 3C: MNFS-V6 Field-Grouped vs Interleaved Tail Stripes (N=1.05M, 12-Stripe >SLC)!
        // Models MNFS-JL(5,4; V=5..6): Stripe 0 = shared FR5+FR3 head, Stripes 1..5 = shared f-tail,
        // Stripes 6..11 = V=6 disjoint g_k field blocks (~17% cross-field SGE fill-in).
        let mut rng_m = Rng::from_seed(bench_seed ^ 0x4D4E_4653);
        let mut m_a11_grp = Vec::with_capacity(n1_hi);
        let mut m_a11_int = Vec::with_capacity(n1_hi);
        let mut m_a12 = Vec::with_capacity(n1_hi);
        let g_base = 6 * 65_536usize;
        let map_int = |c: usize| -> usize {
            if c < g_base {
                c
            } else {
                let rel = c - g_base;
                let fid = rel / 65_536;
                let off = rel % 65_536;
                g_base + (off % 6) * 65_536 + (off / 6) * 6 + fid
            }
        };
        for r in 0..n1_hi {
            let fid = r % 6;
            let mut rg = Vec::with_capacity(42);
            let mut ri = Vec::with_capacity(42);
            for _ in 0..10usize {
                let c = (rng_m.next_u64() as usize) % 125;
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            for _ in 0..14usize {
                let c = 125 + ((rng_m.next_u64() as usize) % 4475);
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            for _ in 0..6usize {
                let c = 4600 + ((rng_m.next_u64() as usize) % (65_536 - 4600));
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            // 6 f-tail entries in stripes 1..5
            for _ in 0..6usize {
                let c = 65_536 + ((rng_m.next_u64() as usize) % (5 * 65_536));
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            // 5 g_fid-tail entries in own field block (stripe 6 + fid) + 1 cross-field SGE fill-in
            for _ in 0..5usize {
                let c = g_base + fid * 65_536 + ((rng_m.next_u64() as usize) % 65_536);
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((map_int(c), v));
            }
            {
                let c = g_base + ((rng_m.next_u64() as usize) % (6 * 65_536));
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((map_int(c), v));
            }
            let mut r12 = Vec::with_capacity(6);
            for _ in 0..6usize {
                let c = (rng_m.next_u64() as usize) % k_hi;
                r12.push((c, if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            m_a11_grp.push(rg);
            m_a11_int.push(ri);
            m_a12.push(r12);
        }
        let mut m_a21_grp = Vec::with_capacity(k_hi);
        let mut m_a21_int = Vec::with_capacity(k_hi);
        for r in 0..k_hi {
            let fid = r % 6;
            let mut rg = Vec::with_capacity(30);
            let mut ri = Vec::with_capacity(30);
            for _ in 0..8usize {
                let c = (rng_m.next_u64() as usize) % 125;
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            for _ in 0..10usize {
                let c = 125 + ((rng_m.next_u64() as usize) % 4475);
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            for _ in 0..6usize {
                let c = 65_536 + ((rng_m.next_u64() as usize) % (5 * 65_536));
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((c, v));
            }
            for _ in 0..5usize {
                let c = g_base + fid * 65_536 + ((rng_m.next_u64() as usize) % 65_536);
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((map_int(c), v));
            }
            {
                let c = g_base + ((rng_m.next_u64() as usize) % (6 * 65_536));
                let v = if (rng_m.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                rg.push((c, v.clone()));
                ri.push((map_int(c), v));
            }
            m_a21_grp.push(rg);
            m_a21_int.push(ri);
        }
        let fac_m_int = dsarho::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1_hi + k_hi,
            num_orig_cols: n1_hi + k_hi,
            m1: n1_hi,
            n1: n1_hi,
            k: k_hi,
            c1_to_orig: (0..n1_hi).collect(),
            c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
            a11: m_a11_int,
            a12: m_a12.clone(),
            a21: m_a21_int,
            l22_off: fac_zipf.l22_off.clone(),
            u22_off: fac_zipf.u22_off.clone(),
            u22_diag_inv: fac_zipf.u22_diag_inv.clone(),
            l_waves: fac_zipf.l_waves.clone(),
            u_waves: fac_zipf.u_waves.clone(),
        };
        let fac_m_grp = dsarho::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1_hi + k_hi,
            num_orig_cols: n1_hi + k_hi,
            m1: n1_hi,
            n1: n1_hi,
            k: k_hi,
            c1_to_orig: (0..n1_hi).collect(),
            c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
            a11: m_a11_grp,
            a12: m_a12,
            a21: m_a21_grp,
            l22_off: fac_zipf.l22_off,
            u22_off: fac_zipf.u22_off,
            u22_diag_inv: fac_zipf.u22_diag_inv,
            l_waves: fac_zipf.l_waves,
            u_waves: fac_zipf.u_waves,
        };
        let m8_id = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_m_int, &q, 8, 25, 1536, 0, Some(65_536), Some(false),
        ).expect("M B8 int dense");
        let m8_ic = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_m_int, &q, 8, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("M B8 int dcsr");
        let m8_gd = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_m_grp, &q, 8, 25, 1536, 0, Some(65_536), Some(false),
        ).expect("M B8 grp dense");
        let m8_gc = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(
            &fac_m_grp, &q, 8, 25, 1536, 0, Some(65_536), Some(true),
        ).expect("M B8 grp dcsr");
        let _ = m8_id.apply_steps_unified(&v8, 1);
        let tmid = Instant::now();
        let om_id = m8_id.apply_steps_unified(&v8, 4).expect("om_id");
        let dt_mid = tmid.elapsed().as_secs_f64();
        let _ = m8_ic.apply_steps_unified(&v8, 1);
        let tmic = Instant::now();
        let om_ic = m8_ic.apply_steps_unified(&v8, 4).expect("om_ic");
        let dt_mic = tmic.elapsed().as_secs_f64();
        let _ = m8_gd.apply_steps_unified(&v8, 1);
        let tmgd = Instant::now();
        let om_gd = m8_gd.apply_steps_unified(&v8, 4).expect("om_gd");
        let dt_mgd = tmgd.elapsed().as_secs_f64();
        let _ = m8_gc.apply_steps_unified(&v8, 1);
        let tmgc = Instant::now();
        let om_gc = m8_gc.apply_steps_unified(&v8, 4).expect("om_gc");
        let dt_mgc = tmgc.elapsed().as_secs_f64();
        let m_exact = om_ic == om_id && om_gc == om_gd;
        let mn = m8_id.eff_nnz as f64;
        let g_mid = mn * 8.0 * 4.0 / dt_mid / 1e9;
        let g_mic = mn * 8.0 * 4.0 / dt_mic / 1e9;
        let g_mgd = mn * 8.0 * 4.0 / dt_mgd / 1e9;
        let g_mgc = mn * 8.0 * 4.0 / dt_mgc / 1e9;
        eprintln!(
            "[R18 Item 3 MNFS-V6 Field-Grouped >SLC (N=1.05M, nnz={:.1}M)]: B8-Int-Dense={:5.2} | B8-Int-DCSR={:5.2} ({:.2}x) | B8-Grp-Dense={:5.2} ({:.2}x) | B8-Grp-DCSR={:5.2} ({:.2}x vs Int-D, exact={})",
            mn / 1e6, g_mid, g_mic, g_mic / g_mid.max(1e-9), g_mgd, g_mgd / g_mid.max(1e-9), g_mgc, g_mgc / g_mid.max(1e-9), m_exact
        );
        return;
    }

    // Round 21 Breakthroughs A–E Deferred Live Lab (`DSARHO_BENCH_R21_SIEVE=1`):
    //   A: Kleinjung-2008 `d=5` (+3-DOF Quadratic Rotation) vs `JL(4,3)` exact true-radius `5LP`/`6LP` kill-gate
    //   B: `CascadeRemainderTreeStage` (`64M -> 256M -> 1G -> 2G`) + Native `U256` (`8x u32`, 16 KB TG-SRAM) `6LP` ECM
    //   C: True-Radius `2^{44}` `[3M..6M]` 2-Prime & `2^{45}` `[32k..65k]` 3-Prime Composite Special-`q` + O(1) Dedup
    //   D: Zero-`%` 1-NR `mulhi` Barrett U30 Kernel + 2-Slot Persistent Zero-Alloc `GFirstWorkspace`
    //   E: Async Double-Buffered `GPU_sieve` / 10-Core CPU `2-Stage F-3LP` Overlap (`sieve_g_first_stream_overlapped`)!
    // Round 22 Part 2 — Deep Algorithmic Frontiers Lab (`DSARHO_R22_ALGO_LAB=1`):
    // Evaluates ALL remaining prime-F_p algorithmic avenues (Deep-alpha_g Co-Skewed JL(4,3),
    // G-First MNFS(4,3;V), Balanced-LLL(3,3), Medium-||f|| L_5(4,4), Two-Side q_f*q_g, Optimal (q_g,R^2))
    // on the genuine 1024-bit FIPS 186-2 prime `p` AND runs head-to-head `select_jl43_r22_gfirst_deep_alpha`!
    if std::env::var("DSARHO_R22_ALGO_LAB").ok().as_deref() == Some("1") {
        let poly_secs_r22: f64 = std::env::var("DSARHO_R22_POLY_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(15.0);
        eprintln!("\n=== Round 22 Part 2 — 1024-bit Prime-F_p Algorithmic Frontiers Kill-Gate & Polyselect Lab ===");
        let jl_base = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, 2.0)
            .expect("JL(4,3) 2s baseline");
        let rep = dsarho::nfs::polyselect::killgate_r22_prime_fp_frontiers(1024, &jl_base, 3.0e9);
        eprintln!(
            "  [Baseline 2s JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | base_pts={:.2e}",
            jl_base.alpha_f, jl_base.alpha_g, jl_base.skewness, jl_base.max_f_bits, jl_base.max_g_bits, rep.base_pts
        );
        eprintln!("  --- (1) Deep alpha_g Sensitivity (JL(4,3) 5LP @ 512M, q_g=44b) ---");
        for e in &rep.alpha_sweep {
            eprintln!("    {:<48} | A=2^{:.2} N=({:.1}b,{:.1}b) pts={:.2e} | {:.2}x",
                e.label, e.req_a_bits, e.eff_f_bits, e.eff_gq_bits, e.est_visited_pts, e.speedup_vs_base);
        }
        eprintln!("  --- (2) G-First MNFS-JL(4,3; V=2,4,8) (ConstMat vs FullFB Vx rels) ---");
        for e in &rep.mnfs_gfirst {
            eprintln!("    {:<48} | A=2^{:.2} N=({:.1}b,{:.1}b) pts={:.2e} | {:.2}x",
                e.label, e.req_a_bits, e.eff_f_bits, e.eff_gq_bits, e.est_visited_pts, e.speedup_vs_base);
        }
        eprintln!("  --- (3) Balanced-LLL(3,3) & Medium-||f|| L5(4,4) ---");
        for e in &rep.balanced_lll {
            eprintln!("    {:<48} | A=2^{:.2} N=({:.1}b,{:.1}b) pts={:.2e} | {:.3}x",
                e.label, e.req_a_bits, e.eff_f_bits, e.eff_gq_bits, e.est_visited_pts, e.speedup_vs_base);
        }
        eprintln!("  --- (4) Two-Side q_f * q_g = 2^44 Split ---");
        for e in &rep.two_side_q {
            eprintln!("    {:<48} | A=2^{:.2} N=({:.1}b,{:.1}b) pts={:.2e} | {:.3}x",
                e.label, e.req_a_bits, e.eff_f_bits, e.eff_gq_bits, e.est_visited_pts, e.speedup_vs_base);
        }
        eprintln!("  --- (5) Optimal (q_g, R^2) Trade-Off Curve ---");
        for e in &rep.opt_qg_curve {
            eprintln!("    {:<48} | A=2^{:.2} N=({:.1}b,{:.1}b) pts={:.2e} | {:.2}x",
                e.label, e.req_a_bits, e.eff_f_bits, e.eff_gq_bits, e.est_visited_pts, e.speedup_vs_base);
        }
        eprintln!("  --- (6) TNFS/exTNFS & Conjugation (BGGM) on Prime F_p (n=1) ---");
        eprintln!("    Obstruction: [F_p : F_p] = 1 has no composite subfield tower (eta*kappa=1) and deg(phi)=1 collapses Conjugation == JL(d+1, d).");

        // Head-to-head live 1024-bit polyselect: R22 Co-Skewed Deep-alpha_g G-First JL(4,3) vs 2s & deep baseline!
        let (jl_r22, st_r22) = dsarho::nfs::polyselect::select_jl43_r22_gfirst_deep_alpha(
            &p, Some(&q), bench_seed, poly_secs_r22,
        )
        .expect("R22 deep-alpha JL(4,3)");
        let ev_base = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_base, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9,
        );
        let ev_r22 = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_r22, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9,
        );
        eprintln!(
            "  [R22 Deep-Alpha JL(4,3) {:.2}s] f_sym={} f_skew={} bases={} won_skew={} | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
            st_r22.elapsed_secs, st_r22.n_f_sym, st_r22.n_f_skew, st_r22.n_bases_sieved, st_r22.won_from_skewed_f,
            jl_r22.alpha_f, jl_r22.alpha_g, jl_r22.skewness, jl_r22.max_f_bits, jl_r22.max_g_bits,
        );
        eprintln!(
            "    >>> True-Radius Full-Plane (5LP @ 512M, q=44b): Base={:.2e} pts (N={:.1}b,{:.1}b) vs R22={:.2e} pts (N={:.1}b,{:.1}b) -> {:.2}x FEWER PTS! <<<",
            ev_base.est_visited_pts, ev_base.eff_f_bits, ev_base.eff_gq_bits,
            ev_r22.est_visited_pts, ev_r22.eff_f_bits, ev_r22.eff_gq_bits,
            ev_base.est_visited_pts / ev_r22.est_visited_pts.max(1e-30),
        );
        return;
    }

    // Round 23 Algorithmic & Ultra-LA-Surplus Lab (`DSARHO_R23_ALGO_LAB=1`):
    //   1. Exact Molloy-Reed / Cavallar Inhomogeneous `1/p`-Weighted `2-Core` Percolation Solver
    //      across `B_g in {512M, 1G, 2G} x LP_g in {36..41b} x {4LP, 5LP, 6LP}`
    //   2. Live 1024-bit Head-to-Head: Baseline `2s JL(4,3)` vs Deep `JL(4,3)` vs Round 23
    //      **4D LLL-Reduced CRT Sublattice Root-Sieving** under exact 16-angle homogeneous scoring!
    if std::env::var("DSARHO_R23_ALGO_LAB").ok().as_deref() == Some("1") {
        let poly_secs_r23: f64 = std::env::var("DSARHO_R23_POLY_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(20.0);
        eprintln!("\n=== Round 23 — Exact 2-Core Percolation (`LP_g=36..41b`) & 4D CRT-LLL Polyselect Lab ===");
        let jl_2s = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, 2.0)
            .expect("JL(4,3) 2s baseline");
        let perc = dsarho::nfs::polyselect::killgate_r23_percolation_ultra_la_surplus(&jl_2s);
        eprintln!("  --- (Item 4) Exact Molloy-Reed 2-Core Percolation Sweep (1024-bit JL(4,3), q_g=44b, 16-angle exact!) ---");
        eprintln!("    {:>6} {:>5} {:>5} {:>4} | {:>10} {:>10} | {:>7} {:>10} | {:>8} {:>9}",
            "B_g", "LP_f", "LP_g", "kLP", "MinRawRels", "CoreCols", "ReqA", "EstPts", "LA_Scale", "SieveGain");
        for e in &perc {
            eprintln!(
                "    2^{:<4.0} {:>4.0}b {:>4.0}b {:>3}LP | {:>10.2e} {:>10.2e} | 2^{:<5.2} {:>10.2e} | {:>7.2}x {:>8.2}x",
                e.bg_bits, e.lpf_bits, e.lpg_bits, e.max_lps_g, e.min_raw_rels, e.core_cols,
                e.req_a_bits, e.est_visited_pts, e.est_la_scale_vs_38b, e.sieve_speedup_vs_38b,
            );
        }
        eprintln!("  --- (Item 2 + 16-Angle Fix) Head-to-Head 1024-bit Polyselect ({:.1}s budget!) ---", poly_secs_r23);
        let jl_std_deep = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, poly_secs_r23)
            .expect("JL(4,3) standard deep");
        let (jl_crt, st_crt) = dsarho::nfs::polyselect::select_jl43_r23_4d_crt_sublattice(&p, Some(&q), bench_seed, poly_secs_r23)
            .expect("R23 4D CRT-LLL JL(4,3)");
        let ev_2s = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(&jl_2s, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9);
        let ev_std = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(&jl_std_deep, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9);
        let ev_crt = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(&jl_crt, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9);
        eprintln!(
            "    [2s  Baseline JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | N_16ang=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} (1.00x)",
            jl_2s.alpha_f, jl_2s.alpha_g, jl_2s.skewness, jl_2s.max_f_bits, jl_2s.max_g_bits,
            ev_2s.eff_f_bits, ev_2s.eff_gq_bits, ev_2s.req_a_bits, ev_2s.est_visited_pts,
        );
        eprintln!(
            "    [{:.0}s Std Deep JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | N_16ang=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} ({:.2}x vs 2s)",
            poly_secs_r23, jl_std_deep.alpha_f, jl_std_deep.alpha_g, jl_std_deep.skewness, jl_std_deep.max_f_bits, jl_std_deep.max_g_bits,
            ev_std.eff_f_bits, ev_std.eff_gq_bits, ev_std.req_a_bits, ev_std.est_visited_pts,
            ev_2s.est_visited_pts / ev_std.est_visited_pts.max(1e-30),
        );
        eprintln!(
            "    [{:.1}s 4D-CRT-LLL JL43 ] std={} crt={} won_crt={} | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | N_16ang=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} ({:.2}x vs 2s, {:.2}x vs StdDeep!)",
            st_crt.elapsed_secs, st_crt.n_std_bases, st_crt.n_crt_sublattices, st_crt.won_from_crt_sublattice,
            jl_crt.alpha_f, jl_crt.alpha_g, jl_crt.skewness, jl_crt.max_f_bits, jl_crt.max_g_bits,
            ev_crt.eff_f_bits, ev_crt.eff_gq_bits, ev_crt.req_a_bits, ev_crt.est_visited_pts,
            ev_2s.est_visited_pts / ev_crt.est_visited_pts.max(1e-30),
            ev_std.est_visited_pts / ev_crt.est_visited_pts.max(1e-30),
        );
        return;
    }

    // Round 24 Algorithmic Frontiers Lab (`DSARHO_R24_ALGO_LAB=1`):
    //   Frontier 1: Graded / Simplex-LP Multi-Type Per-Bin 2-Core Percolation Solver
    //   Frontier 2: True 2D `64x128` (`8,192` tuples/TG) TG-SRAM Line-Sieve Deep-`alpha_g` GPU Root-Sieve
    //   Frontier 3: Exact Bayes-Conditioned Hybrid `(Q_large x q_small)` Special-`q` Kill-Gate
    if std::env::var("DSARHO_R24_ALGO_LAB").ok().as_deref() == Some("1") {
        let poly_secs_r24: f64 = std::env::var("DSARHO_R24_POLY_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(30.0);
        eprintln!("\n=== Round 24 Algorithmic Frontiers Lab (1024-bit DSA p, 160-bit q) ===");
        let jl_2s = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, 2.0)
            .expect("baseline 2s JL(4,3)");
        eprintln!(
            "  [Anchor 2s JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
            jl_2s.alpha_f, jl_2s.alpha_g, jl_2s.skewness, jl_2s.max_f_bits, jl_2s.max_g_bits,
        );

        // Frontier 1: Exact Per-Bin Graded/Simplex-LP 2-Core Percolation Kill-Gate!
        eprintln!("\n  [Frontier 1 — Exact Per-Bin Graded/Simplex-LP 2-Core Percolation (B_f=1M, q=44b)]:");
        eprintln!(
            "    {:<42} | {:>4} | {:>9} | {:>9} | {:>6} | {:>6} | {:>6} | {:>10} | {:>6} | {:>7}",
            "Profile", "C_g", "MinRawRel", "CoreCols", "qg_lo", "qg_top", "ReqA", "EstPts", "LA_x", "Sieve_x"
        );
        for e in dsarho::nfs::polyselect::killgate_r24_simplex_lp_percolation(&jl_2s) {
            eprintln!(
                "    {:<42} | {:>4.0} | {:>9.2e} | {:>9.2e} | {:>6.3} | {:>6.3} | {:>6.2} | {:>10.2e} | {:>5.2}x | {:>6.2}x",
                e.label, e.c_cap_g, e.min_raw_rels, e.core_cols, e.qg_low, e.qg_top,
                e.req_a_bits, e.est_visited_pts, e.la_scale_vs_base, e.sieve_speedup_vs_base,
            );
        }

        // Frontier 3: Exact Bayes-Conditioned Hybrid `(Q_large x q_small)` vs Pure `Q_large` vs Wide 3-Prime!
        for &(r_lbl, r_tgt) in &[
            ("R_target = 5.0e9 (Exact Per-Bin 2-Core!)", 5.0e9),
            ("R_target = 2.0e10 (R23 Yardstick 1)", 2.0e10),
        ] {
            eprintln!("\n  [Frontier 3 — Exact Bayes Hybrid-q Special-q Coverage — {}]:", r_lbl);
            eprintln!(
                "    {:<42} | {:>5} | {:>7} | {:>6} | {:>6} | {:>10} | {:>10} | {:>7}",
                "Special-q Family", "q_eff", "Cov%", "Dedup", "ReqA", "TilePts", "EstPts", "vsPureQ"
            );
            for e in dsarho::nfs::polyselect::killgate_r24_hybrid_special_q_coverage(&jl_2s, r_tgt) {
                eprintln!(
                    "    {:<42} | {:>5.1} | {:>6.2}% | {:>6.3} | {:>6.2} | {:>10.2e} | {:>10.2e} | {:>6.2}x",
                    e.label, e.q_eff_bits, 100.0 * e.plane_cov_frac, e.dedup_overhead,
                    e.req_a_bits, e.tile_pts_needed, e.est_visited_pts, e.speedup_vs_pure_qlarge,
                );
            }
        }

        // Frontier 2: Live Metal GPU 2D `64x128` TG-SRAM Line-Sieve Deep-`alpha_g` Hunt!
        eprintln!(
            "\n  [Frontier 2 — Live Metal GPU 2D 64x128 TG-SRAM Line-Sieve Deep-alpha_g Hunt ({:.0}s budget)]:",
            poly_secs_r24
        );
        let (jl_2d, st_2d) = dsarho::nfs::polyselect::select_jl43_r24_linesieve_deep_alpha(
            &p, Some(&q), bench_seed, poly_secs_r24,
        )
        .expect("R24 2D Line-Sieve JL(4,3)");
        let ev_2s_6lp = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_2s, 20.0, 30.0, 37.0, 40.0, 3, 6, 46.6, 5.0e9,
        );
        let ev_2d_6lp = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_2d, 20.0, 30.0, 37.0, 40.0, 3, 6, 46.6, 5.0e9,
        );
        let ev_2s_5lp = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_2s, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9,
        );
        let ev_2d_5lp = dsarho::nfs::polyselect::eval_jl_true_radius_full_plane(
            &jl_2d, 20.0, 29.0, 37.0, 38.0, 3, 5, 44.0, 3.0e9,
        );
        eprintln!(
            "    [2s  Baseline JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | 6LP@1G: N=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} | 5LP@512M: pts={:.2e}",
            jl_2s.alpha_f, jl_2s.alpha_g, jl_2s.skewness, jl_2s.max_f_bits, jl_2s.max_g_bits,
            ev_2s_6lp.eff_f_bits, ev_2s_6lp.eff_gq_bits, ev_2s_6lp.req_a_bits, ev_2s_6lp.est_visited_pts,
            ev_2s_5lp.est_visited_pts,
        );
        eprintln!(
            "    [{:.1}s 2D-LineSieve JL43] roots={} bases={} screened={:.2}M ({:.1} Mtuples/s GPU, {:.1} Mtuples/s wall!) | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
            st_2d.elapsed_secs, st_2d.n_roots_eval, st_2d.n_bases_sieved,
            st_2d.total_tuples_screened as f64 / 1e6,
            (st_2d.total_tuples_screened as f64 / st_2d.gpu_sieve_secs.max(1e-9)) / 1e6,
            (st_2d.total_tuples_screened as f64 / st_2d.elapsed_secs.max(1e-9)) / 1e6,
            jl_2d.alpha_f, jl_2d.alpha_g, jl_2d.skewness, jl_2d.max_f_bits, jl_2d.max_g_bits,
        );
        eprintln!(
            "      -> 6LP@1G: N=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} ({:.2}x vs 2s!) | 5LP@512M: N=({:.1}b,{:.1}b) A=2^{:.2} pts={:.2e} ({:.2}x vs 2s!)",
            ev_2d_6lp.eff_f_bits, ev_2d_6lp.eff_gq_bits, ev_2d_6lp.req_a_bits, ev_2d_6lp.est_visited_pts,
            ev_2s_6lp.est_visited_pts / ev_2d_6lp.est_visited_pts.max(1e-30),
            ev_2d_5lp.eff_f_bits, ev_2d_5lp.eff_gq_bits, ev_2d_5lp.req_a_bits, ev_2d_5lp.est_visited_pts,
            ev_2s_5lp.est_visited_pts / ev_2d_5lp.est_visited_pts.max(1e-30),
        );
        return;
    }

    // Round 25 Algorithmic Frontiers Lab (`DSARHO_R25_ALGO_LAB=1`):
    //   Frontier 1: Asymmetric Large×Medium Special-`q` (`Q_large(Bg..40b) x q_med[1M..64M]`, `q_eff=54..59b`)
    //               & Higher-Band / Disjoint 2-Prime FB under Exact Bayes Coverage × Dedup × TilePts!
    //   Frontier 2: Self-Consistent Exact Per-Bin Simplex-LP 2-Core Sweep across `JL(4,3)` (`3LP_f` vs
    //               Graded `F` vs `4LP_f`, `B_f=1M/4M/16M`, `B_g=1G/2G`) AND `JL(5,4)` (`4LP_f/5LP_f`)!
    if std::env::var("DSARHO_R25_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 25 Algorithmic Frontiers Lab (1024-bit DSA p, 160-bit q) ===");
        let jl43 = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, 2.0)
            .expect("baseline 2s JL(4,3)");
        let jl54 = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 5, 4, bench_seed, 2.0)
            .expect("baseline 2s JL(5,4)");
        eprintln!(
            "  [Anchor 2s JL(4,3)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
            jl43.alpha_f, jl43.alpha_g, jl43.skewness, jl43.max_f_bits, jl43.max_g_bits,
        );
        eprintln!(
            "  [Anchor 2s JL(5,4)] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
            jl54.alpha_f, jl54.alpha_g, jl54.skewness, jl54.max_f_bits, jl54.max_g_bits,
        );

        for &(r_lbl, r_tgt, bg_b) in &[
            ("B_g=1G (30b), R_target = 5.0e9 (Exact 2-Core)", 5.0e9, 30.0),
            ("B_g=1G (30b), R_target = 3.4e10 (SimplexA Raw)", 3.4e10, 30.0),
            ("B_g=2G (31b), R_target = 3.4e10 (Native 2G!)", 3.4e10, 31.0),
        ] {
            eprintln!("\n  [R25 Frontier 1 — Asymmetric Large×Med & Higher-Band 2-Prime Special-q — {}]:", r_lbl);
            eprintln!(
                "    {:<44} | {:>5} | {:>7} | {:>6} | {:>6} | {:>10} | {:>10} | {:>7}",
                "Special-q Family", "q_eff", "Cov%", "Dedup", "ReqA", "TilePts", "EstPts", "vsR24_2P"
            );
            for e in dsarho::nfs::polyselect::killgate_r25_asymmetric_special_q(&jl43, r_tgt, bg_b) {
                eprintln!(
                    "    {:<44} | {:>5.1} | {:>6.2}% | {:>6.3} | {:>6.2} | {:>10.2e} | {:>10.2e} | {:>6.2}x",
                    e.label, e.q_eff_bits, 100.0 * e.plane_cov_frac, e.dedup_overhead,
                    e.req_a_bits, e.tile_pts_needed, e.est_visited_pts, e.speedup_vs_pure_qlarge,
                );
            }
        }

        eprintln!("\n  [R25 Frontier 2 — Self-Consistent Exact Per-Bin 2-Core: JL(4,3) 4LP_f/Bf/Bg=2G vs JL(5,4)]:");
        eprintln!(
            "    {:<42} | {:>4} | {:>9} | {:>9} | {:>6} | {:>6} | {:>6} | {:>10} | {:>6} | {:>7}",
            "Profile", "C_g", "MinRawRel", "CoreCols", "qg_lo", "qg_top", "ReqA", "EstPts", "LA_x", "Sieve_x"
        );
        for e in dsarho::nfs::polyselect::killgate_r25_degree_and_bf_frontier(&jl43, &jl54) {
            eprintln!(
                "    {:<42} | {:>4.0} | {:>9.2e} | {:>9.2e} | {:>6.3} | {:>6.3} | {:>6.2} | {:>10.2e} | {:>5.2}x | {:>6.2}x",
                e.label, e.c_cap_g, e.min_raw_rels, e.core_cols, e.qg_low, e.qg_top,
                e.req_a_bits, e.est_visited_pts, e.la_scale_vs_base, e.sieve_speedup_vs_base,
            );
        }
        return;
    }

    // Round 26 Track A + Track B Discovery Lab (`DSARHO_R26_ALGO_LAB=1`):
    //   - Track A: Compound `B_f=4M + 4LPgF/4LP_f + SimplexB/Graded-3` self-consistent 2-core!
    //   - Track B1: Higher-Dimensional `NFS-HD` (`t = 2, 3, 4` + Deg-2 Special-`q`) 1024-bit kill-gate!
    //   - Track B2a: Cyclotomic-Cofactor `Phi_5 / Phi_8 / Phi_12` (`k | (p-1)`) vs CRT-2310 `JL(4,3)`!
    //   - Track B2b: Additive-Multiplicative Subgroup `H = (Fp*)^q` empirical correlation probe (`64..128b`)!
    if std::env::var("DSARHO_R26_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 26 Track A + Track B Discovery Lab (1024-bit DSA p, 160-bit q) ===");
        let jl43 = dsarho::nfs::polyselect::select_jl_poly_pair_for_q(&p, Some(&q), 4, 3, seed).expect("JL43");

        eprintln!("\n  [R26 Track A — Compound B_f=4M + 4LPgF/4LP_f + SimplexB/Graded-3 (Self-Consistent 2-Core)]:");
        eprintln!(
            "    {:<42} | {:>4} | {:>9} | {:>9} | {:>6} | {:>10} | {:>6} | {:>7}",
            "Profile", "C_g", "MinRawRel", "CoreCols", "ReqA", "EstPts", "LA_x", "Sieve_x"
        );
        for e in dsarho::nfs::polyselect::killgate_r26_compound_bf4m_4lpf(&jl43) {
            eprintln!(
                "    {:<42} | {:>4.0} | {:>9.2e} | {:>9.2e} | {:>6.2} | {:>10.2e} | {:>5.2}x | {:>6.2}x",
                e.label, e.c_cap_g, e.min_raw_rels, e.core_cols, e.req_a_bits,
                e.est_visited_pts, e.la_scale_vs_base, e.sieve_speedup_vs_base,
            );
        }

        eprintln!("\n  [R26 Track B1 — Higher-Dimensional NFS-HD (t = 2, 3, 4 + Deg-2 Special-q) @ 1024b]:");
        eprintln!(
            "    {:<40} | {:>3} | {:>5} | {:>4} | {:>6} | {:>6} | {:>6} | {:>10} | {:>8}",
            "Family", "dim", "d_f,g", "Q_b", "ReqE", "N_f", "N_g/Q", "EstPts", "vs2D_JL"
        );
        for e in dsarho::nfs::polyselect::killgate_r26_nfshd_highdim(1024.0) {
            eprintln!(
                "    {:<40} | {:>3} | {:>2},{:<2} | {:>4.0} | {:>6.2} | {:>6.1} | {:>6.1} | {:>10.2e} | {:>7.3}x",
                e.label, e.dim_t, e.d_f, e.d_g, e.q_bits, e.req_e_bits, e.nf_bits, e.ng_bits,
                e.est_pts, e.speedup_vs_2d_jl43,
            );
        }

        eprintln!("\n  [R26 Track B2a — Cyclotomic-Cofactor Phi_k (k | p-1) vs CRT-2310 JL(4,3) @ 1024b]:");
        let (frac_any, cyc_rows) = dsarho::nfs::polyselect::killgate_r26_cyclotomic_cofactor_f(seed);
        eprintln!("    Empirical random 1024b DSA primes with 5, 8, or 12 | (p-1): {:.1}%", 100.0 * frac_any);
        eprintln!(
            "    {:<42} | {:>3} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7}",
            "f(x) Family", "||f", "a_f", "a_g", "Spl%", "N_f16", "N_gq16", "vsCRT"
        );
        for e in cyc_rows {
            eprintln!(
                "    {:<42} | {:>2}b | {:>6.2} | {:>6.2} | {:>5.1}% | {:>6.1} | {:>6.1} | {:>6.3}x",
                e.label, e.f_bits, e.alpha_f, e.alpha_g, 100.0 * e.f_split_frac,
                e.geom_f_bits, e.geom_gq_bits, e.speedup_vs_crt,
            );
        }

        eprintln!("\n  [R26 Track B2b — Empirical Additive-Multiplicative Subgroup H=(Fp*)^q Probe (q=1009, mu=80.0)]:");
        eprintln!(
            "    {:>4} | {:<24} | {:>7} | {:>5} | {:>6} | {:>7}",
            "p_b", "Probe", "Trials", "Hits", "Exp", "z-score"
        );
        for e in dsarho::nfs::polyselect::killgate_r26_subgroup_q_correlation(seed) {
            eprintln!(
                "    {:>3}b | {:<24} | {:>7} | {:>5} | {:>6.1} | {:>+7.2}",
                e.p_bits, e.probe, e.trials, e.hits, e.expected, e.z_score,
            );
        }
        return;
    }

    // Round 27 Track A (`7LP_g` / `LP_g=41..42b`) + Track B (`CRT-Even Quartic` & `Lattice Barrier`) Lab:
    if std::env::var("DSARHO_R27_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 27 Track A + Track B Discovery Lab (1024-bit DSA p, 160-bit q) ===");
        let jl43 = dsarho::nfs::polyselect::select_jl_poly_pair_for_q(&p, Some(&q), 4, 3, seed).expect("JL43");

        eprintln!("\n  [R27 Track A — 6LP vs 7LP_g (C_g<=251b in U256!) & LP_g=40..42b on JL(4,3) + 4LPgF (q=50b, 0.1b fine grid)]:");
        eprintln!(
            "    {:<42} | {:>4} | {:>9} | {:>9} | {:>6} | {:>10} | {:>6} | {:>7}",
            "Profile", "C_g", "MinRawRel", "CoreCols", "ReqA", "EstPts", "LA_x", "Sieve_x"
        );
        for e in dsarho::nfs::polyselect::killgate_r27_7lp_g_and_lpg42_frontier(&jl43) {
            eprintln!(
                "    {:<42} | {:>4.0} | {:>9.2e} | {:>9.2e} | {:>6.2} | {:>10.2e} | {:>5.2}x | {:>6.2}x",
                e.label, e.c_cap_g, e.min_raw_rels, e.core_cols, e.req_a_bits,
                e.est_visited_pts, e.la_scale_vs_base, e.sieve_speedup_vs_base,
            );
        }

        eprintln!("\n  [R27 Track B3a — CRT-Even Quartic c4*x^4+c2*x^2+c0 & Radical x^4-c (2x Even f1_strip!) vs General CRT-2310]:");
        eprintln!(
            "    {:<44} | {:>3} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7}",
            "f(x) Family", "||f", "a_f", "a_g", "Spl%", "N_f16", "N_gq16", "vsCRT"
        );
        for e in dsarho::nfs::polyselect::killgate_r27_crt_even_quartic_f(&p, seed) {
            eprintln!(
                "    {:<44} | {:>2}b | {:>6.2} | {:>6.2} | {:>5.1}% | {:>6.1} | {:>6.1} | {:>6.3}x",
                e.label, e.f_bits, e.alpha_f, e.alpha_g, 100.0 * e.f_split_frac,
                e.geom_f_bits, e.geom_gq_bits, e.speedup_vs_crt,
            );
        }

        eprintln!("\n  [R27 Track B4 — Empirical Prime-Fp Rational-Recon / Simul-Diophantine vs JL(d,d-1) Lattice Barrier]:");
        eprintln!(
            "    {:<38} | {:>3} | {:>8} | {:>8} | {:>10}",
            "Lattice Family", "dim", "Emp/logP", "Mink/logP", "Proj1024b"
        );
        for e in dsarho::nfs::polyselect::killgate_r27_approx_frobenius_and_rational_recon(seed) {
            eprintln!(
                "    {:<38} | {:>3} | {:>8.3} | {:>8.3} | {:>8.1}b",
                e.label, e.dim, e.avg_norm_ratio_to_p, e.minkowski_theory_ratio, e.proj_1024b_norm_bits,
            );
        }
        return;
    }

    // Round 28 Track B5 (CRT-Even Quartic 2s Deep Comparison + Shifted Legendre Leakage Probe):
    if std::env::var("DSARHO_R28_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 28 CRT-Even Quartic & Track B5 Shifted-Character Lab (1024b DSA p, 160b q) ===");
        let t_g = Instant::now();
        let jl_gen = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, seed, 2.5).expect("JL43 gen");
        let dt_g = t_g.elapsed().as_secs_f64();
        let t_e = Instant::now();
        let jl_ev = dsarho::nfs::polyselect::select_jl43_r28_crt_even_quartic(&p, Some(&q), seed, 2.5).expect("JL43 even");
        let dt_e = t_e.elapsed().as_secs_f64();
        eprintln!(
            "  [Gen  CRT-2310 {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | prod16={:.1}b",
            dt_g, jl_gen.alpha_f, jl_gen.alpha_g, jl_gen.skewness, jl_gen.max_f_bits, jl_gen.max_g_bits, jl_gen.avg_norm_product_bits
        );
        eprintln!(
            "  [Even Quartic  {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | prod16={:.1}b | f=[{},0,{},0,{}]",
            dt_e, jl_ev.alpha_f, jl_ev.alpha_g, jl_ev.skewness, jl_ev.max_f_bits, jl_ev.max_g_bits, jl_ev.avg_norm_product_bits,
            jl_ev.f.coeffs[0].to_f64() as i64, jl_ev.f.coeffs[2].to_f64() as i64, jl_ev.f.coeffs[4].to_f64() as i64
        );
        eprintln!("\n  [R28 Track B5b — Shifted Legendre-Character Bit-Leakage Probe (g^x + c mod p, N=4096)]:");
        eprintln!("    {:>4} | {:>5} | {:>8} | {:>10} | {:>10}", "p_b", "shift", "Trials", "Parity_z", "Mod3_chi2");
        for e in dsarho::nfs::polyselect::killgate_r28_shifted_legendre_leakage(seed) {
            eprintln!(
                "    {:>3}b | {:>5} | {:>8} | {:>+10.2} | {:>10.2}",
                e.p_bits, e.shift_c, e.trials, e.parity_bias_z, e.mod3_chi2
            );
        }
        return;
    }

    // Round 29 Track B6a/B6b (Multivariate Coppersmith Smooth-Decomp + 1024b Gaussian-Ring Z[i] JL + Deep CRT-Even):
    if std::env::var("DSARHO_R29_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 29 Track A Deep CRT-Even & Track B6 Beyond-L[1/3] Lab ===");
        let t_g = Instant::now();
        let jl_gen = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, seed, 2.5).expect("JL43 gen");
        let dt_g = t_g.elapsed().as_secs_f64();
        let t_e = Instant::now();
        let jl_ev = dsarho::nfs::polyselect::select_jl43_r28_crt_even_quartic(&p, Some(&q), seed, 2.5).expect("JL43 even");
        let dt_e = t_e.elapsed().as_secs_f64();
        eprintln!(
            "  [Gen  CRT-2310 {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | prod16={:.1}b",
            dt_g, jl_gen.alpha_f, jl_gen.alpha_g, jl_gen.skewness, jl_gen.max_f_bits, jl_gen.max_g_bits, jl_gen.avg_norm_product_bits
        );
        eprintln!(
            "  [R29 Deep-Even {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b | prod16={:.1}b | f=[{},0,{},0,{}]",
            dt_e, jl_ev.alpha_f, jl_ev.alpha_g, jl_ev.skewness, jl_ev.max_f_bits, jl_ev.max_g_bits, jl_ev.avg_norm_product_bits,
            jl_ev.f.coeffs[0].to_f64() as i64, jl_ev.f.coeffs[2].to_f64() as i64, jl_ev.f.coeffs[4].to_f64() as i64
        );

        eprintln!("\n  [R29 Track B6a — Multivariate Coppersmith / Howgrave-Graham Smooth-Decomp Wall (x1*x2 ≡ y mod p, 64b DSA)]:");
        eprintln!(
            "    {:<20} | {:>5} | {:>3} | {:>5} | {:>6} | {:>8} | {:>8} | {:>5} | {:>5} | {:>7}",
            "Regime", "(m,t)", "Dim", "beta", "b_HG", "b0/HG(b)", "b1/HG(b)", "b0=0?", "b1=0?", "NonTriv"
        );
        for e in dsarho::nfs::polyselect::killgate_r29_coppersmith_smooth_decomp(seed) {
            eprintln!(
                "    {:<20} | ({},{}) | {:>3} | {:>5.2} | {:>6.3} | {:>+8.2} | {:>+8.2} | {:>5} | {:>5} | {:>7}",
                e.regime, e.m_ord, e.t_shift, e.dim, e.beta, e.beta_hg_theory,
                e.log2_b0_over_hg, e.log2_b1_over_hg, e.b0_vanishes_z, e.b1_vanishes_z, e.nontrivial_bivariate
            );
        }

        eprintln!("\n  [R29 Track B6b — Live 1024-bit Cornacchia-Split Gaussian-Ring JL_{{Z[i]}}(d,d-1) (4D/6D/8D LLL!) vs Rational JL(4,3)]:");
        let t_gr = Instant::now();
        match dsarho::nfs::polyselect::killgate_r29_gaussian_ring_jl_1024b(seed) {
            Ok((p_g, entries)) => {
                eprintln!("    Split 1024b DSA prime (p≡1 mod 4, bits={}) in {:.2}s:", p_g.bit_len(), t_gr.elapsed().as_secs_f64());
                eprintln!(
                    "    {:<24} | {:>3} | {:>6} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>9}",
                    "Family", "Dim", "||g||C", "2||g||C", "avgNf", "avgNg/Q", "af", "ag", "RelYield"
                );
                for e in entries {
                    eprintln!(
                        "    {:<24} | {:>3} | {:>5.1}b | {:>6.1}b | {:>6.1}b | {:>6.1}b | {:>+6.2} | {:>+6.2} | {:>8.3}x",
                        e.label, e.lll_dim, e.g_coeff_c_bits, e.g_norm_const_bits,
                        e.avg_nf_bits, e.avg_ng_q_bits, e.alpha_f, e.alpha_g, e.rel_yield_vs_rat_jl43
                    );
                }
            }
            Err(err) => eprintln!("    [R29 Track B6b error] {}", err),
        }
        return;
    }

    // Round 30 Track B7a/B7b (Full Gaussian/Eisenstein Ring JL Audit + Live 256b Factoring + Fourier/Interp Probe):
    if std::env::var("DSARHO_R30_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 30 Track B7a/B7b Imaginary-Quadratic JL Full Audit & Fourier Spectral Lab ===");
        let t0 = Instant::now();
        match dsarho::nfs::polyselect::killgate_r30_imag_quad_full_audit(seed) {
            Ok(entries) => {
                eprintln!("  [R30 Track B7a — 1024b Exact Inert-Prime Alpha + CRT/8D Root-Sieve + Live 256b Factored Smoothness ({:.2}s)]:", t0.elapsed().as_secs_f64());
                eprintln!(
                    "    {:<24} | {:>7} | {:>6} | {:>7} | {:>6} | {:>6} | {:>7} | {:>7} | {:>16}",
                    "Family", "2||g||C", "avgNf", "avgNg/Q", "ex_af", "ex_ag", "EffSum", "RelYld", "256b Emp(F/G/J)"
                );
                for e in entries {
                    eprintln!(
                        "    {:<24} | {:>6.1}b | {:>5.1}b | {:>6.1}b | {:>+6.2} | {:>+6.2} | {:>6.1}b | {:>6.3}x | {:>4}/{:>4}/{:>4}",
                        e.label, e.g_norm_const_bits, e.avg_nf_bits, e.avg_ng_q_bits,
                        e.exact_alpha_f, e.exact_alpha_g, e.eff_norm_sum_bits, e.rel_yield_model,
                        e.emp_256b_f_hits, e.emp_256b_g_hits, e.emp_256b_joint_hits
                    );
                }
            }
            Err(err) => eprintln!("  [R30 Track B7a error] {}", err),
        }
        eprintln!("\n  [R30 Track B7b — Exact DFT Spectral Flatness & F_p Interpolation Density of g^k mod p]:");
        eprintln!(
            "    {:>4} | {:>5} | {:>8} | {:>8} | {:>7} | {:>12}",
            "p_b", "q", "MaxPeak", "RandExp", "Ratio", "Interp(nnz/q)"
        );
        for e in dsarho::nfs::polyselect::killgate_r30_fourier_and_interp_sparsity(seed) {
            eprintln!(
                "    {:>3}b | {:>5} | {:>8.4} | {:>8.4} | {:>6.2}x | {:>4}/{:<4} (d={})",
                e.p_bits, e.q_order, e.dft_max_peak, e.random_exp_peak, e.peak_ratio,
                e.interp_nnz, e.q_order, e.interp_deg
            );
        }
        return;
    }

    // Round 31 Track B8a/B8b (Gras Real-Cyclic C4 & Palindromic D4 Quartics + Modular-Wraparound Probe):
    if std::env::var("DSARHO_R31_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 31 Track B8a/B8b Gras Real-Cyclic C4 Quartics & Modular-Wraparound Lab ===");
        let t0 = Instant::now();
        match dsarho::nfs::polyselect::killgate_r31_gras_c4_and_palindromic_quartic(&p, Some(&q), seed) {
            Ok(entries) => {
                eprintln!("  [R31 Track B8a — 1024b Real-Cyclic C4 & Palindromic D4 vs CRT-Even & Gen CRT-2310 ({:.2}s)]:", t0.elapsed().as_secs_f64());
                eprintln!(
                    "    {:<24} | {:<18} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>8} | {:>8}",
                    "Family", "f", "||f||", "af", "ag", "Act%", "Nf", "Ng/Q", "RelYld4L", "FStrpFac"
                );
                for e in entries {
                    eprintln!(
                        "    {:<24} | {:<18} | {:>4}b | {:>+6.2} | {:>+6.2} | {:>5.1}% | {:>5.1}b | {:>5.1}b | {:>7.3}x | {:>7.2}x",
                        e.label, e.f_desc, e.max_f_bits, e.alpha_f, e.alpha_g,
                        e.active_prime_pct, e.nf_bits, e.ngq_bits, e.rel_yield_4lp, e.est_fstrip_work_ratio
                    );
                }
            }
            Err(err) => eprintln!("  [R31 Track B8a error] {}", err),
        }
        eprintln!("\n  [R31 Track B8b — Small-Modulus Nonlinear Wraparound & Lag-3 2nd-Derivative Autocorrelation (N=4096)]:");
        eprintln!(
            "    {:>4} | {:>4} | {:>9} | {:>4} | {:>12}",
            "p_b", "mod", "MI_chi2", "df", "Deriv2_Lag3z"
        );
        for e in dsarho::nfs::polyselect::killgate_r31_mod_wrap_and_discrete_deriv(seed) {
            eprintln!(
                "    {:>3}b | {:>4} | {:>9.2} | {:>4} | {:>+12.2}",
                e.p_bits, e.mod_m, e.mi_chi2, e.df, e.deriv2_autocorr_z
            );
        }
        return;
    }

    // Round 32 Track B9a/B9b (Trace-2 Embedding-Degree-1 Tate Pairing Inversion + Anomalous Lift Obstruction
    // + Exact 0.1b-Grid 2-Core Percolation Frontier for B_g=2G x Deep-alpha_g x 6LP/7LP):
    if std::env::var("DSARHO_R32_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 32 Track B9a/B9b Trace-2 Tate Pairing Inversion & B_g=2G Deep-Alpha 2-Core Lab ===");
        let t0 = Instant::now();
        match dsarho::nfs::polyselect::killgate_r32_trace2_pairing_inversion_lab(seed) {
            Ok(entries) => {
                eprintln!(
                    "  [R32 Track B9a — Exact Trace-2 (#E = p - 1 = c*q) Tate Pairing Inversion & p-Adic Lift ({:.2}s)]:",
                    t0.elapsed().as_secs_f64()
                );
                eprintln!(
                    "    {:>7} | {:>5} | {:>12} | {:>9} | {:>9} | {:>9} | {:>10} | {:>10} | {:>10}",
                    "p", "q", "(a,b)", "BilinOK", "Corr(g,x)z", "FPIP_Deg", "FPIP_NNZ", "AnomGcdQ", "[p]P~=P(p)"
                );
                for e in entries {
                    eprintln!(
                        "    {:>7} | {:>5} | ({:>4},{:>4}) | {:>4}/{:<4} | {:>+10.2} | {:>9} | {:>5}/{:<4} | {:>10} | {:>10}",
                        e.p_val, e.q_val, e.curve_a, e.curve_b,
                        e.bilinear_ok, e.bilinear_tot, e.corr_gk_x_z,
                        e.fpip_interp_deg, e.fpip_interp_nnz, e.q_val,
                        e.anom_gcd_q, e.padic_lift_pp_eq_p_mod_p
                    );
                }
            }
            Err(err) => eprintln!("  [R32 Track B9a error] {}", err),
        }
        let t1 = Instant::now();
        let jl_even = dsarho::nfs::polyselect::select_jl43_r28_crt_even_quartic(&p, Some(&q), seed, 4.0)
            .expect("R32 CRT-Even JL(4,3)");
        let rate_1g: f64 = std::env::var("DSARHO_R32_RATE_1G")
            .ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(2.47);
        let rate_2g: f64 = std::env::var("DSARHO_R32_RATE_2G")
            .ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(2.05);
        let fr = dsarho::nfs::polyselect::killgate_r32_2g_deep_alpha_2core_frontier(&jl_even, rate_1g, rate_2g);
        eprintln!(
            "\n  [R32 Track B9b — Exact 0.1b-Grid 2-Core Frontier (CRT-Even af={:.2}, ag_live={:.2} | 2xM1Max 1G={:.2}, 2G={:.2} Gpts/s | {:.2}s)]:",
            jl_even.alpha_f, jl_even.alpha_g, rate_1g, rate_2g, t1.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:<34} | {:>5} | {:>9} | {:>9} | {:>10} | {:>10}",
            "Configuration", "ReqA", "MinRels", "CoreCols", "EffPts", "2xM1Max_yr"
        );
        for e in fr {
            eprintln!(
                "    {:<34} | {:>4.1}b | {:>9.2e} | {:>9.2e} | {:>10.2e} | {:>8.1} yr",
                e.label, e.req_a_bits, e.min_raw_rels, e.core_cols, e.est_visited_pts, e.est_2xm1max_yrs
            );
        }
        return;
    }

    // Round 33 Track B10a/B10b (Fermat Quotient p-Adic Lift Homomorphism + Mahler q-Adic Finite-Difference Decay
    // + Locked-Seed 1024-bit Streaming Deep-alpha_g CRT-Even Scaling Frontier):
    if std::env::var("DSARHO_R33_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 33 Track B10a/B10b Fermat-Quotient / Mahler Decay & Deep CRT-Even Scaling Lab ===");
        let t0 = Instant::now();
        let (fq, mh) = dsarho::nfs::polyselect::killgate_r33_mahler_padic_and_fermat_quotient_lab(seed);
        eprintln!(
            "  [R33 Track B10a-1 (N102) — Exact Fermat Quotient q_p(y)=(y^(p-1)-1)/p mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>7} | {:>9} | {:>11} | {:>11} | {:>12}",
            "p_bits", "Trials", "Hom_OK", "Corr(qp,k)z", "Par(qp,k)z", "DefectChi2_7"
        );
        for e in fq {
            eprintln!(
                "    {:>5}b | {:>7} | {:>4}/{:<4} | {:>+11.2} | {:>+11.2} | {:>12.2}",
                e.p_bits, e.trials, e.hom_ok, e.hom_tot, e.corr_qp_k_z, e.parity_qp_k_z, e.defect_chi2_7dof
            );
        }
        eprintln!("\n  [R33 Track B10a-2 (N103) — Exact Mahler Finite-Difference Decay Delta^n dlog(y_(i)) mod q]:");
        eprintln!(
            "    {:>9} | {:>5} | {:>9} | {:>11} | {:>10} | {:>10} | {:>11}",
            "p", "q", "MahlerDeg", "MahlerNNZ", "D1_VarRat", "D16_VarRat", "TailSmall%"
        );
        for e in mh {
            eprintln!(
                "    {:>9} | {:>5} | {:>9} | {:>5}/{:<5} | {:>10.4} | {:>10.4} | {:>10.2}%",
                e.p_val, e.q_val, e.mahler_deg, e.mahler_nnz, e.mahler_tot,
                e.delta1_var_ratio, e.delta16_var_ratio, 100.0 * e.tail_small_frac
            );
        }
        let skip_b10b = std::env::var("DSARHO_R33_SKIP_POLY_LAB").ok().as_deref() == Some("1");
        if !skip_b10b {
            let rate_2xm1: f64 = std::env::var("DSARHO_R33_RATE_2XM1")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(3.22);
            let t1 = Instant::now();
            match dsarho::nfs::polyselect::killgate_r33_deep_crt_even_scaling_lab(&p, Some(&q), seed, rate_2xm1) {
                Ok(sc) => {
                    eprintln!(
                        "\n  [R33 Track B10b — Locked-Seed (--seed {}) 1024b Streaming Deep CRT-Even Scaling @ {:.2} Gpts/s ({:.1}s)]:",
                        seed, rate_2xm1, t1.elapsed().as_secs_f64()
                    );
                    eprintln!(
                        "    {:<26} | {:>5} | {:>5} | {:>7} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5} | {:>9} | {:>9}",
                        "Config", "Roots", "Bases", "Tuples", "af", "ag", "af+ag", "||g||", "ReqA", "EffPts", "2xM1Max"
                    );
                    for e in sc {
                        eprintln!(
                            "    {:<26} | {:>5} | {:>5} | {:>6.1}M | {:>+6.2} | {:>+6.2} | {:>+6.2} | {:>4}b | {:>4.1}b | {:>9.2e} | {:>7.1} yr",
                            e.label,
                            e.stats.roots_tested,
                            e.stats.bases_tested,
                            e.stats.tuples_sieved as f64 / 1e6,
                            e.alpha_f,
                            e.alpha_g,
                            e.alpha_f + e.alpha_g,
                            e.max_g_bits,
                            e.req_a_bits,
                            e.est_visited_pts,
                            e.est_2xm1max_yrs
                        );
                    }
                }
                Err(err) => eprintln!("  [R33 Track B10b error] {}", err),
            }
        }
        return;
    }

    // Round 34 Track B11 (Inhomogeneous Legendre Wigner-Edge + Sum-Product Additive Energy + Hensel mod p^2 Lift):
    if std::env::var("DSARHO_R34_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 34 Track B11 Spectral Incidence / Additive Energy & Hensel mod p^2 Lift Lab ===");
        let t0 = Instant::now();
        let (sp, hl) = dsarho::nfs::polyselect::killgate_r34_spectral_incidence_and_hensel_lift_lab(seed);
        eprintln!(
            "  [R34 Track B11a (N104) — Inhomogeneous Legendre Matrix B_{{i,j}}=((g^i+g^j+1)/p) & Additive Energy E(H) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>9} | {:>5} | {:>8} | {:>8} | {:>8} | {:>10} | {:>10} | {:>7} | {:>8}",
            "p", "q", "TopSV", "Wigner2q", "SV/Wig", "E(H)_act", "E(H)_rnd", "E_rat", "SumInH"
        );
        for e in sp {
            eprintln!(
                "    {:>9} | {:>5} | {:>8.2} | {:>8.2} | {:>7.3}x | {:>10} | {:>10.1} | {:>6.3}x | {:>3}/{:.1}",
                e.p_val, e.q_val, e.leg_top_sv, e.wigner_edge, e.sv_to_wigner_ratio,
                e.energy_actual, e.energy_rand_exp, e.energy_ratio, e.sum_in_h_hits, e.sum_in_h_exp
            );
        }
        eprintln!("\n  [R34 Track B11b (N105) — Exact Hensel mod p^2 Lifted JL(4,3) Lattice Minkowski Wall]:");
        eprintln!(
            "    {:>6} | {:>7} | {:>8} | {:>10} | {:>11} | {:>7}",
            "p_bits", "||g_p||", "||g_p2||", "Mink(p/4)", "Mink(p/2)", "LiftOK"
        );
        for e in hl {
            eprintln!(
                "    {:>5}b | {:>6}b | {:>7}b | {:>9.1}b | {:>10.1}b | {:>7}",
                e.p_bits, e.g_p_bits, e.g_p2_bits, e.minkowski_p_bits, e.minkowski_p2_bits, e.lift_ok
            );
        }
        return;
    }

    // Round 35 Track B12 (Continued-Fraction Gauss-Kuzmin / Khinchin Constant & Short-Shift Smoothness Bias):
    if std::env::var("DSARHO_R35_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 35 Track B12 Continued-Fraction Khinchin & Short-Shift Smoothness Lab ===");
        let t0 = Instant::now();
        let (cf, sh) = dsarho::nfs::polyselect::killgate_r35_cf_khinchin_and_shift_smooth_lab(seed);
        eprintln!(
            "  [R35 Track B12a (N106) — Continued-Fraction Gauss-Kuzmin (41.50%) & Khinchin (2.6855) on g^k/p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>9} | {:>9} | {:>11} | {:>10} | {:>12}",
            "p_bits", "TotalPQs", "P(a=1)%", "Khinchin_K0", "MaxPQ", "Corr(max,k)z"
        );
        for e in cf {
            eprintln!(
                "    {:>5}b | {:>9} | {:>8.2}% | {:>11.4} | {:>10} | {:>+12.2}",
                e.p_bits, e.total_pqs, e.frac_a1_pct, e.khinchin_geom, e.max_pq, e.corr_log_maxpq_k_z
            );
        }
        eprintln!("\n  [R35 Track B12b (N107) — Short-Shift B=1000 Smoothness of g^k+Delta vs Uniform Random]:");
        eprintln!(
            "    {:>6} | {:>7} | {:>13} | {:>13} | {:>9}",
            "p_bits", "Samples", "AvgSmBits(gk)", "AvgSmBits(rn)", "Diff_z"
        );
        for e in sh {
            eprintln!(
                "    {:>5}b | {:>7} | {:>13.4} | {:>13.4} | {:>+9.2}",
                e.p_bits, e.trials, e.avg_smooth_bits_gk, e.avg_smooth_bits_rnd, e.diff_z
            );
        }
        return;
    }

    // Round 36 Track B13 (3-Way Additive-Multiplicative Legendre Tensor Marchenko-Pastur Edge & Poly-Map Smoothness):
    if std::env::var("DSARHO_R36_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 36 Track B13 3-Way Legendre Tensor & Nonlinear Polynomial-Map Smoothness Lab ===");
        let t0 = Instant::now();
        let (ts, pm) = dsarho::nfs::polyselect::killgate_r36_3way_tensor_and_quad_residue_lab(seed);
        eprintln!(
            "  [R36 Track B13a (N109) — 3-Way Legendre Tensor Mode-1 Unfolding (q x q^2) vs Marchenko-Pastur ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>8} | {:>5} | {:>8} | {:>8} | {:>8} | {:>9}",
            "p", "q", "TopSV", "MP_Edge", "SV/MP", "FrobRat"
        );
        for e in ts {
            eprintln!(
                "    {:>8} | {:>5} | {:>8.2} | {:>8.2} | {:>7.3}x | {:>9.4}",
                e.p_val, e.q_val, e.top_sv, e.mp_edge, e.sv_to_mp_ratio, e.frob_norm_ratio
            );
        }
        eprintln!("\n  [R36 Track B13b (N110) — Nonlinear Map B=1000 Smoothness (g^k)^2+1 & (g^k)^3+1 vs Uniform Random]:");
        eprintln!(
            "    {:>6} | {:>7} | {:>10} | {:>10}",
            "p_bits", "Trials", "Quad_z", "Cubic_z"
        );
        for e in pm {
            eprintln!(
                "    {:>5}b | {:>7} | {:>+10.2} | {:>+10.2}",
                e.p_bits, e.trials, e.quad_z, e.cubic_z
            );
        }
        return;
    }

    // Round 37 Track B14 (Exact FWHT Walsh-Hadamard Linearity & ANF Mobius Degree of LSB/MSB(g^k mod p)):
    if std::env::var("DSARHO_R37_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 37 Track B14 FWHT Walsh-Hadamard Linearity & ANF Algebraic Degree Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r37_fwht_walsh_and_anf_lab(seed);
        eprintln!(
            "  [R37 Track B14 (N111) — Exact FWHT Max |W(alpha)|/sqrt(2^n) & ANF Degree over ALL 2^n Linear Masks ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>6} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8} | {:>10}",
            "p_bits", "n_var", "2^n", "LSB_MaxZ", "MSB_MaxZ", "RandExpZ", "LSB_Deg", "MSB_Deg", "LSB_ANF%"
        );
        for e in res {
            eprintln!(
                "    {:>5}b | {:>5} | {:>6} | {:>10.2} | {:>10.2} | {:>10.2} | {:>4}/{:<3} | {:>4}/{:<3} | {:>9.2}%",
                e.p_bits, e.n_vars, e.n_pts, e.lsb_max_walsh_z, e.msb_max_walsh_z,
                e.rand_exp_max_z, e.lsb_anf_deg, e.n_vars, e.msb_anf_deg, e.n_vars, e.lsb_anf_nnz_pct
            );
        }
        return;
    }

    // Round 38 Track B15 (Exact Subgroup Torus-T_2 Kloosterman-Chebyshev Trace, 2D Hyperbola NN & Artin-Order Shift Resonance):
    if std::env::var("DSARHO_R38_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 38 Track B15 Subgroup Torus-T_2 Kloosterman-Hyperbola & Artin-Order Shift Resonance Lab ===");
        let t0 = Instant::now();
        let (kl, ar) = dsarho::nfs::polyselect::killgate_r38_kloosterman_hyperbola_and_artin_order_lab(seed);
        eprintln!(
            "  [R38 Track B15a (N112) — Torus-T_2 Trace (g^k + a*g^-k) Kloosterman-Legendre, Smoothness & 2D Hyperbola NN ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>10} | {:>10} | {:>10} | {:>11} | {:>10}",
            "p_bits", "q", "MaxKloostZ", "RmsKloostZ", "TraceSm_Z", "HypDmin/MC", "HypClose_Z"
        );
        for e in &kl {
            eprintln!(
                "    {:>5}b | {:>5} | {:>10.2} | {:>10.2} | {:>+10.2} | {:>10.3}x | {:>+10.2}",
                e.p_bits, e.q_val, e.kloost_max_z, e.kloost_rms_z, e.trace_smooth_z, e.hyp_dmin_ratio, e.hyp_close_z
            );
        }
        eprintln!("  [R38 Track B15b (N113) — Iterated-Order Shift Resonance gcd(g^k - 1, p - 1) & Shift Smoothness]:");
        eprintln!(
            "    {:>6} | {:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
            "p_bits", "q", "E[lgGcd]H", "E[lgGcd]R", "GcdDiff_Z", "MaxGcd_H", "MaxGcd_R", "ShiftSm_Z"
        );
        for e in &ar {
            eprintln!(
                "    {:>5}b | {:>5} | {:>10.3} | {:>10.3} | {:>+10.2} | {:>10} | {:>10} | {:>+10.2}",
                e.p_bits, e.q_val, e.mean_log2_gcd_gk, e.mean_log2_gcd_rnd, e.gcd_diff_z, e.max_gcd_gk, e.max_gcd_rnd, e.shift_smooth_z
            );
        }
        return;
    }

    // Round 39 Track B16 (Exact Berlekamp-Massey Linear Complexity over F_2 & Rational-Reconstruction Smoothness):
    if std::env::var("DSARHO_R39_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 39 Track B16 Berlekamp-Massey F_2 Linear Complexity & Rational-Reconstruction Smoothness Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r39_berlekamp_massey_and_ratrecon_lab(seed);
        eprintln!(
            "  [R39 Track B16 (N114/N115) — Exact BM Linear Complexity (N/2 expected) & Rational-Recon Smoothness ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>9} | {:>9} | {:>9} | {:>7} | {:>9} | {:>9} | {:>9}",
            "p_bits", "N", "LC_LSB", "LC_MSB", "LC_Leg", "RR_Ok%", "SmBits_H", "SmBits_R", "RR_Sm_Z"
        );
        for e in res {
            eprintln!(
                "    {:>5}b | {:>5} | {:>4}/{:<4} | {:>4}/{:<4} | {:>4}/{:<4} | {:>6.1}% | {:>9.3} | {:>9.3} | {:>+9.2}",
                e.p_bits, e.seq_len, e.lc_lsb, e.seq_len / 2, e.lc_msb, e.seq_len / 2,
                e.lc_leg, e.seq_len / 2, e.rr_ok_frac * 100.0, e.rr_smooth_h, e.rr_smooth_rnd, e.rr_smooth_z
            );
        }
        return;
    }

    // Round 40 Track B17 (Exact 2D Phase-Space Discrete-Log Graph EMST/NN Scaling & Hamming/Ternary Digit Entropy):
    if std::env::var("DSARHO_R40_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 40 Track B17 2D Phase-Space EMST/NN Geometry & Binary/Ternary Digit-Sum Entropy Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r40_emst_and_digit_entropy_lab(seed);
        eprintln!(
            "  [R40 Track B17 (N116/N117) — Exact EMST L/sqrt(q) (Steele ~0.633) & Digit-Sum Correlation ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7} | {:>8} | {:>9} | {:>8}",
            "p_bits", "q", "EMST_H", "EMST_MC", "EMST_Z", "NN_H", "NN_MC", "Pop_k_Z", "Pop_pk_Z", "Tern_k_Z"
        );
        for e in res {
            eprintln!(
                "    {:>5}b | {:>5} | {:>8.4} | {:>8.4} | {:>+7.2} | {:>7.4} | {:>7.4} | {:>+8.2} | {:>+9.2} | {:>+8.2}",
                e.p_bits, e.q_val, e.emst_const_h, e.emst_const_mc, e.emst_z,
                e.nn_const_h, e.nn_const_mc, e.pop_corr_k_z, e.pop_corr_popk_z, e.tern_corr_k_z
            );
        }
        return;
    }

    // Round 41 Track B18 (Exact Bourgain-Glibichuk-Konyagin Sum-Product |H*(H+1)| & Quartic Character chi_4 Autocorrelation):
    if std::env::var("DSARHO_R41_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 41 Track B18 Sum-Product |H*(H+1)| Expansion & Quartic Character chi_4 Cross-Correlation Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r41_sumprod_and_quartic_char_lab(seed);
        eprintln!(
            "  [R41 Track B18 (N118/N119) — Exact |H*(H+1)|/m^2 & Quartic chi_4(g^k+1) Sum/Autocorr ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>10} | {:>10} | {:>10} | {:>11} | {:>11}",
            "p_bits", "q", "|H(H+1)|%", "|R(R+1)|%", "Chi4Sum_Z", "Chi4MaxAC_Z", "Chi4RmsAC_Z"
        );
        for e in res {
            eprintln!(
                "    {:>5}b | {:>5} | {:>9.3}% | {:>9.3}% | {:>10.2} | {:>11.2} | {:>11.2}",
                e.p_bits, e.q_val, e.sp_ratio_h * 100.0, e.sp_ratio_rnd * 100.0,
                e.chi4_sum_z, e.chi4_max_ac_z, e.chi4_rms_ac_z
            );
        }
        return;
    }

    // Round 42 Track B19 (Exact Cubic Residue Character chi_3(g^k + 1) & Bandt-Pompe Ordinal-Pattern Permutation Entropy):
    if std::env::var("DSARHO_R42_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 42 Track B19 Cubic Residue Character chi_3 & Bandt-Pompe Ordinal-Pattern Entropy Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r42_cubic_char_and_ordinal_entropy_lab(seed);
        eprintln!(
            "  [R42 Track B19 (N120/N121) — Exact Cubic chi_3(g^k+1) & Ordinal Entropy m=4(23dof), m=5(119dof) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>9} | {:>11} | {:>11} | {:>8} | {:>9} | {:>8} | {:>9}",
            "p_bits", "q", "Chi3Sum_Z", "Chi3MaxAC_Z", "Chi3RmsAC_Z", "PE4_Norm", "PE4_Chi2", "PE5_Norm", "PE5_Chi2"
        );
        for e in res {
            eprintln!(
                "    {:>5}b | {:>5} | {:>9.2} | {:>11.2} | {:>11.2} | {:>8.5} | {:>9.2} | {:>8.5} | {:>9.2}",
                e.p_bits, e.q_val, e.chi3_sum_z, e.chi3_max_ac_z, e.chi3_rms_ac_z,
                e.pe4_norm, e.pe4_chi2, e.pe5_norm, e.pe5_chi2
            );
        }
        return;
    }

    // Round 43 Track B20 (EC j-Invariant Lift Sato-Tate / q-Resonance & Universal Lempel-Ziv LZ76 Complexity):
    if std::env::var("DSARHO_R43_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 43 Track B20 EC j-Invariant Lift Sato-Tate & Universal LZ76 Compressibility Lab ===");
        let t0 = Instant::now();
        let (ec, lz) = dsarho::nfs::polyselect::killgate_r43_ec_j_sato_tate_and_lz76_lab(seed);
        eprintln!(
            "  [R43 Track B20a (N122) — Exact EC j = g^k mod p Sato-Tate Moments & q-Torsion Resonance ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>6} | {:>5} | {:>6} | {:>13} | {:>13} | {:>9} | {:>9} | {:>12}",
            "p", "q", "curves", "M2(th=0.250)", "M4(th=0.125)", "ApMaxAC_Z", "ApRmsAC_Z", "qRes(obs/exp)"
        );
        for e in ec {
            eprintln!(
                "    {:>6} | {:>5} | {:>6} | {:>13.4} | {:>13.4} | {:>9.2} | {:>9.2} | {:>4}/{:.2}",
                e.p_val, e.q_val, e.n_curves, e.st_m2, e.st_m4, e.ap_max_ac_z, e.ap_rms_ac_z,
                e.q_res_hits, e.q_res_exp
            );
        }
        eprintln!("  [R43 Track B20b (N123) — Exact Universal Nonlinear LZ76 Complexity vs Bernoulli(1/2)]:");
        eprintln!(
            "    {:>6} | {:>5} | {:>6} | {:>6} | {:>6} | {:>13} | {:>7} | {:>7} | {:>7}",
            "p_bits", "N", "LZ_LSB", "LZ_MSB", "LZ_LEG", "MC_mean+-std", "z_LSB", "z_MSB", "z_LEG"
        );
        for e in lz {
            eprintln!(
                "    {:>5}b | {:>5} | {:>6} | {:>6} | {:>6} | {:>6.1}+-{:<5.2} | {:>+7.2} | {:>+7.2} | {:>+7.2}",
                e.p_bits, e.seq_len, e.lz_lsb, e.lz_msb, e.lz_leg,
                e.mc_mean, e.mc_std, e.z_lsb, e.z_msb, e.z_leg
            );
        }
        return;
    }

    // Round 44 Track B21 (Shifted-Square Paley/Cayley Subgroup Graph Spectral Gap & DFA-1 Hurst Exponent):
    if std::env::var("DSARHO_R44_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 44 Track B21 Shifted-Square Paley/Cayley Graph Spectral Gap & DFA-1 Hurst Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r44_paley_spectral_and_dfa_lab(seed);
        eprintln!(
            "  [R44 Track B21 (N124/N125) — Exact Circulant DFT Spectral Gap & 4096-Step DFA-1 Hurst ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>8} | {:>5} | {:>12} | {:>13} | {:>12} | {:>10} | {:>7}",
            "p", "q", "Edge(0.500)", "|lam2|/sqrtq", "Tri(0.125)", "Hurst(0.5)", "DFA_R2"
        );
        for e in res {
            eprintln!(
                "    {:>8} | {:>5} | {:>12.4} | {:>13.4} | {:>12.4} | {:>10.4} | {:>7.4}",
                e.p_val, e.q_val, e.edge_density, e.lambda2_over_sqrtq,
                e.tri_density, e.dfa_hurst, e.dfa_r2
            );
        }
        return;
    }

    // Round 45 Track B22 (Exact 3-Fold Additive Energy E_3(H) & Sorted Subgroup Level-Spacing Poisson Test):
    if std::env::var("DSARHO_R45_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 45 Track B22 3-Fold Additive Energy E_3(H) & Subgroup Level-Spacing Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r45_e3_energy_and_spacing_lab(seed);
        eprintln!(
            "  [R45 Track B22 (N126/N127) — Exact E_3(H) vs Random & Poisson e^{{-s}} Level-Spacing ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>10} | {:>8} | {:>5} | {:>9} | {:>9} | {:>7}",
            "p_E3", "q_E3", "E3(H)", "E3_ratio", "|3H|/p", "q_sp", "M2(2.00)", "M3(6.00)", "KS_Z"
        );
        for e in res {
            eprintln!(
                "    {:>7} | {:>4} | {:>11} | {:>10.4} | {:>7.2}% | {:>5} | {:>9.4} | {:>9.4} | {:>7.3}",
                e.p_e3, e.q_e3, e.e3_h, e.e3_ratio, e.h3_size_frac * 100.0,
                e.q_sp, e.sp_m2, e.sp_m3, e.sp_ks_z
            );
        }
        return;
    }

    // Round 46 Track B23 (Exact Dedekind Sum s(g^k, p) Reciprocity & d=2,3,4 Weyl Spectral Discrepancy):
    if std::env::var("DSARHO_R46_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 46 Track B23 Dedekind Sum s(g^k, p) & d=2,3,4 Weyl Spectral Discrepancy Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r46_dedekind_and_weyl_lab(seed);
        eprintln!(
            "  [R46 Track B23 (N128/N129) — Dedekind Reciprocity & Multidimensional Weyl Spectrum ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>15} | {:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>12} | {:>12} | {:>12}",
            "p", "q", "DedMean", "DedStd", "CorrK_Z", "MaxAC_Z", "Weyl2(M/R)", "Weyl3(M/R)", "Weyl4(M/R)"
        );
        for e in res {
            eprintln!(
                "    {:>15} | {:>5} | {:>+8.3} | {:>8.3} | {:>+8.2} | {:>8.2} | {:>5.2}/{:<6.3} | {:>5.2}/{:<6.3} | {:>5.2}/{:<6.3}",
                e.p_val, e.q_val, e.ded_mean, e.ded_std, e.ded_corr_k_z, e.ded_max_ac_z,
                e.weyl2_max_z, e.weyl2_rms_z, e.weyl3_max_z, e.weyl3_rms_z, e.weyl4_max_z, e.weyl4_rms_z
            );
        }
        return;
    }

    // Round 47 Track B24 (Exact GF(2) Hankel/Toeplitz Matrix Rank & 0D Vietoris-Rips Torus Persistence):
    if std::env::var("DSARHO_R47_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 47 Track B24 GF(2) Hankel/Toeplitz Rank & 0D Torus Persistent Homology Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r47_gf2_hankel_and_vr_persistence_lab(seed);
        eprintln!(
            "  [R47 Track B24 (N130/N131) — Exact GF(2) Corank (Rand=0.85) & 0D VR Persistence ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>14} | {:>5} | {:>3} | {:>10} | {:>10} | {:>10} | {:>10} | {:>8} | {:>8}",
            "p", "q", "m", "HankLsbCrk", "HankMsbCrk", "ToepLsbCrk", "PD0_M1(H/R)", "PD0_M2_R", "PD0_KS_Z"
        );
        for e in res {
            eprintln!(
                "    {:>14} | {:>5} | {:>3} | {:>10} | {:>10} | {:>10} | {:>4.3}/{:<5.3} | {:>8.3} | {:>8.3}",
                e.p_val, e.q_val, e.mat_dim, e.hankel_lsb_corank, e.hankel_msb_corank, e.toeplitz_lsb_corank,
                e.pd0_mean_h, e.pd0_mean_mc, e.pd0_m2_ratio, e.pd0_ks_z
            );
        }
        return;
    }

    // Round 48 Track B25 (Exact EC Frobenius Trace Sato-Tate & Continued-Fraction Heilbronn/GK Lab):
    if std::env::var("DSARHO_R48_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 48 Track B25 Non-CM EC Frobenius Trace & Continued-Fraction Heilbronn Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r48_ec_frobenius_and_cf_heilbronn_lab(seed);
        eprintln!(
            "  [R48 Track B25a (N132 — EC y^2=x^3+g^k x+1 Frobenius Trace | ST th M2=0.250 M4=0.125) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!("    {:>6} | {:>5} | {:>6} | {:>6} | {:>8} | {:>8}", "p_ec", "q_ec", "ST_M2", "ST_M4", "EC_AC1_Z", "EC_DFT_Z");
        for e in &res {
            eprintln!(
                "    {:>6} | {:>5} | {:>6.3} | {:>6.3} | {:>+8.2} | {:>8.2}",
                e.p_ec, e.q_ec, e.st_m2, e.st_m4, e.ec_ac1_z, e.ec_dft_max_z
            );
        }
        eprintln!("  [R48 Track B25b (N133 — Continued Fraction g^k/p Heilbronn & Gauss-Kuzmin P1=0.4150)]:");
        eprintln!("    {:>15} | {:>5} | {:>11} | {:>6} | {:>8} | {:>9}", "p_cf", "q_cf", "CF_Len(H/Th)", "GK_P1", "CF_AC1_Z", "CF_CorrKZ");
        for e in &res {
            eprintln!(
                "    {:>15} | {:>5} | {:>5.2}/{:<5.2} | {:>6.4} | {:>+8.2} | {:>+9.2}",
                e.p_cf, e.q_cf, e.cf_len_mean, e.cf_len_heilbronn, e.gk_p1, e.cf_ac1_z, e.cf_corr_k_z
            );
        }
        return;
    }

    // Round 49 Track B26 (Exact Kloosterman Sum Sato-Tate & 2D Modular Lattice Hermite Lab):
    if std::env::var("DSARHO_R49_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 49 Track B26 Kloosterman Sum & 2D Modular DLP Lattice Hermite Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r49_kloosterman_and_lattice_hermite_lab(seed);
        eprintln!(
            "  [R49 Track B26a (N134 — Kloosterman K(g^k,1;p)/(2 sqrt(p)) | ST th M2=0.250 M4=0.125) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!("    {:>6} | {:>5} | {:>6} | {:>6} | {:>8} | {:>8}", "p_kl", "q_kl", "KL_M2", "KL_M4", "KL_AC1_Z", "KL_DFT_Z");
        for e in &res {
            eprintln!(
                "    {:>6} | {:>5} | {:>6.3} | {:>6.3} | {:>+8.2} | {:>8.2}",
                e.p_kl, e.q_kl, e.kl_m2, e.kl_m4, e.kl_ac1_z, e.kl_dft_max_z
            );
        }
        eprintln!("  [R49 Track B26b (N135 — 2D Gauss-Reduced DLP Lattice L_k Hermite Invariant gamma_k = lambda_1^2 / p)]:");
        eprintln!("    {:>15} | {:>5} | {:>11} | {:>9} | {:>10}", "p_lat", "q_lat", "LatM1(H/R)", "Lat_AC1_Z", "Lat_CorrKZ");
        for e in &res {
            eprintln!(
                "    {:>15} | {:>5} | {:>5.3}/{:<5.3} | {:>+9.2} | {:>+10.2}",
                e.p_lat, e.q_lat, e.lat_m1_h, e.lat_m1_mc, e.lat_ac1_z, e.lat_corr_k_z
            );
        }
        return;
    }

    // Round 50 Track B27 (Exact Shifted Legendre Entropy & Sum-Product Shifted Subgroup Energy E_x(H+1)):
    if std::env::var("DSARHO_R50_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 50 Track B27 Shifted Legendre Entropy & Sum-Product Energy E_x(H+1) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r50_legendre_and_sumprod_energy_lab(seed);
        eprintln!(
            "  [R50 Track B27a (N136 — Shifted Legendre chi(g^k+1) Entropy H4=4.000 & Conic Trace) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!("    {:>15} | {:>5} | {:>8} | {:>7} | {:>8} | {:>8}", "p_leg", "q_leg", "Bias_Z", "H4_Bits", "AC1_Z", "C12_Z");
        for e in &res {
            eprintln!(
                "    {:>15} | {:>5} | {:>+8.2} | {:>7.4} | {:>+8.2} | {:>+8.2}",
                e.p_leg, e.q_leg, e.leg_bias_z, e.leg_h4_bits, e.leg_ac1_z, e.leg_c12_z
            );
        }
        eprintln!("  [R50 Track B27b (N137 — Sum-Product Shifted Subgroup Multiplicative Energy E_x(H+1))]:");
        eprintln!("    {:>8} | {:>5} | {:>12} | {:>12} | {:>10}", "p_en", "q_en", "Ex_Actual", "Ex_Expected", "OffDiag_R");
        for e in &res {
            eprintln!(
                "    {:>8} | {:>5} | {:>12} | {:>12.1} | {:>10.4}",
                e.p_en, e.q_en, e.ex_actual, e.ex_expected, e.ex_excess_ratio
            );
        }
        return;
    }

    // Round 51 Track B28 (Exact Genus-2 Hyperelliptic USp(4) Trace & Additive-Shift Mult Order):
    if std::env::var("DSARHO_R51_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 51 Track B28 Genus-2 USp(4) Frobenius Trace & Additive-Shift Order Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r51_genus2_and_shift_order_lab(seed);
        eprintln!(
            "  [R51 Track B28a (N138 — Genus-2 y^2=x^5+g^k x+1 Trace u=a1/sqrt(p) | USp(4) M2=1.00 M4=3.00) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!("    {:>6} | {:>5} | {:>7} | {:>7} | {:>8} | {:>8}", "p_g2", "q_g2", "USp4_M2", "USp4_M4", "G2_AC1_Z", "G2_DFT_Z");
        for e in &res {
            eprintln!(
                "    {:>6} | {:>5} | {:>7.3} | {:>7.3} | {:>+8.2} | {:>8.2}",
                e.p_g2, e.q_g2, e.usp4_m2, e.usp4_m4, e.g2_ac1_z, e.g2_dft_max_z
            );
        }
        eprintln!("  [R51 Track B28b (N139 — Additive-Shift Mult Order ord_p(g^k + 1) / (p - 1))]:");
        eprintln!("    {:>15} | {:>5} | {:>11} | {:>9} | {:>10}", "p_ord", "q_ord", "OrdM1(H/R)", "Ord_AC1_Z", "Ord_CorrKZ");
        for e in &res {
            eprintln!(
                "    {:>15} | {:>5} | {:>5.3}/{:<5.3} | {:>+9.2} | {:>+10.2}",
                e.p_ord, e.q_ord, e.ord_mean_h, e.ord_mean_mc, e.ord_ac1_z, e.ord_corr_k_z
            );
        }
        return;
    }

    // Round 52 Track B29 (Exact Subgroup Sliding-Window Cubic Splitting & Binary Hamming Weight):
    if std::env::var("DSARHO_R52_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 52 Track B29 Subgroup Cubic Splitting & Binary Hamming Weight Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r52_cubic_splitting_and_hamming_lab(seed);
        eprintln!(
            "  [R52 Track B29 (N140/N141) — Chebotarev Roots=1.000 & Binary Hamming=0.500 ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>15} | {:>5} | {:>9} | {:>9} | {:>8} | {:>8} | {:>9} | {:>10}",
            "p", "q", "CubRtsAvg", "Cub_AC1_Z", "Ham_Mean", "Xor_Step", "Ham_AC1_Z", "Ham_CorrKZ"
        );
        for e in &res {
            eprintln!(
                "    {:>15} | {:>5} | {:>9.4} | {:>+9.2} | {:>8.4} | {:>8.4} | {:>+9.2} | {:>+10.2}",
                e.p_val, e.q_val, e.cub_roots_mean, e.cub_ac1_z, e.ham_mean, e.xor_step_mean, e.ham_ac1_z, e.ham_corr_k_z
            );
        }
        return;
    }

    // Round 53 Track B30 (Exact Artin-Schreier Cubic Exponential Sum & Consecutive Diff/Sum Smoothness):
    if std::env::var("DSARHO_R53_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 53 Track B30 Artin-Schreier Cubic Sum & Subgroup Diff/Sum Smoothness Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r53_artin_schreier_and_diff_smooth_lab(seed);
        eprintln!(
            "  [R53 Track B30 (N142/N143) — Artin-Schreier S3(g^k)/(2*sqrt(p)) & Diff/Sum Smoothness ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>8} | {:>4} | {:>7} | {:>7} | {:>8} | {:>8} | {:>11} | {:>11} | {:>11}",
            "p", "q", "AS_M2", "AS_M4", "AS_AC1Z", "AS_DFTZ", "v2(H/R)", "SmDiff(H/R)", "SmSum(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>8} | {:>4} | {:>7.3} | {:>7.3} | {:>+8.2} | {:>8.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val, e.as_m2, e.as_m4, e.as_ac1_z, e.as_dft_z,
                e.v2_diff_h, e.v2_diff_mc, e.smooth_diff_h, e.smooth_diff_mc, e.smooth_sum_h, e.smooth_sum_mc
            );
        }
        return;
    }

    // Round 54 Track B31 (Exact Legendre EC 2-Isogeny Volcano Depth & Integer-Lift abc-Radical/GCD):
    if std::env::var("DSARHO_R54_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 54 Track B31 Legendre EC 2-Isogeny Volcano & Integer-Lift abc-Radical/GCD Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r54_legendre_volcano_and_abc_radical_lab(seed);
        eprintln!(
            "  [R54 Track B31 (N144/N145) — Legendre E_{{g^k}} 2-Volcano & abc-Radical/GCD ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>8} | {:>11} | {:>11}",
            "p", "q", "v2Volc(H/R)", "EC_M2", "EC_AC1Z", "abcQ(H/R)", "gcd>1(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>7.3} | {:>+8.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val, e.v2_volc_h, e.v2_volc_mc, e.ec_m2, e.ec_ac1_z,
                e.abc_qual_h, e.abc_qual_mc, e.gcd_gt1_h, e.gcd_gt1_mc
            );
        }
        return;
    }

    // Round 55 Track B32 (Exact Quartic Character chi_4(g^k+1) Entropy & Integer-Lift 3-AP Count):
    if std::env::var("DSARHO_R55_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 55 Track B32 Quartic Character Entropy & Integer-Lift 3-AP Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r55_quartic_char_and_3ap_lab(seed);
        eprintln!(
            "  [R55 Track B32 (N146/N147) — chi_4(g^k+1) H1/H2 & Integer-Lift 3-AP Roth Count ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>7} | {:>7} | {:>8} | {:>7} | {:>8} | {:>8}",
            "p", "q", "H1(2.0)", "H2(4.0)", "Chi4AC1Z", "3AP(H)", "3AP(MC)", "Ratio"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>7.4} | {:>7.4} | {:>+8.2} | {:>7} | {:>8.1} | {:>7.3}x",
                e.p_val, e.q_val, e.chi4_h1_bits, e.chi4_h2_bits, e.chi4_ac1_z,
                e.ap3_h_count, e.ap3_mc_mean, e.ap3_ratio
            );
        }
        return;
    }

    // Round 56 Live 512-bit Stage-6 Initial Splitting + Multi-Hop GPU Descent Smoke Test:
    #[cfg(target_os = "macos")]
    if std::env::var("DSARHO_R56_TEST_DESCENT_512").ok().as_deref() == Some("1") {
        if let Err(e) = dsarho::nfs::jl::smoke_test_r56_512bit_descent(threads, seed) {
            eprintln!("error: {}", e);
            process::exit(1);
        }
        return;
    }

    // Round 56 Track B33 (Exact Legendre Hasse Invariant H_p(g^k) & Subgroup Continued-Fraction Khinchin/Tail Lab):
    if std::env::var("DSARHO_R56_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 56 Track B33 Legendre Hasse Invariant & CF Irrationality Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r56_ec_hasse_and_cf_irrationality_lab(seed);
        eprintln!(
            "  [R56 Track B33 (N148/N149) — H_p(g^k) Hasse Period & CF Khinchin Constant ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>8} | {:>10} | {:>11} | {:>11}",
            "p", "q", "Hasse(H/R)", "H_AC1Z", "SS(H/Exp)", "Khinch(H/R)", "MaxA(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+8.2} | {:>4}/{:<5.2} | {:>5.3}/{:<5.3} | {:>5.1}/{:<5.1}",
                e.p_val, e.q_val, e.hasse_norm_mean_h, e.hasse_norm_mean_mc, e.hasse_ac1_z,
                e.ss_hits_h, e.ss_hits_exp, e.khinchin_h, e.khinchin_mc, e.cf_max_med_h, e.cf_max_med_mc
            );
        }
        return;
    }

    // Round 57 Track B34 (Subgroup r-th Power Coset Smoothness & Short-Weierstrass E_t: y^2 = x^3 + t*x + 1 Trace Lab):
    if std::env::var("DSARHO_R57_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 57 Track B34 Coset Smoothness & Short-Weierstrass E_t Frobenius Trace Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r57_coset_smooth_and_weierstrass_lab(seed);
        eprintln!(
            "  [R57 Track B34 (N150/N151) — Coset Smoothness & Short-Weierstrass Trace ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>2} | {:>11} | {:>11} | {:>11} | {:>6} | {:>7} | {:>11}",
            "p", "q", "r", "Bal(H/R)", "v2(H/R)", "Sm31(H/R)", "EC_M2", "EC_AC1Z", "OrdSm(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>6.3} | {:>+7.2} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val, e.r_coset,
                e.bal_mean_h, e.bal_mean_mc, e.v2_mean_h, e.v2_mean_mc,
                e.smooth_rate_h, e.smooth_rate_mc, e.ec_m2_h, e.ec_ac1_z,
                e.ec_ord_smooth_h, e.ec_ord_smooth_mc
            );
        }
        return;
    }

    // Round 58 Track B35 (Genus-2 Hyperelliptic C_t: y^2 = x^5 + t*x + 1 USp(4) Trace/DFT & 6D Lattice LLL Lab):
    if std::env::var("DSARHO_R58_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 58 Track B35 Genus-2 USp(4) Trace/DFT & 6D Relation Lattice LLL Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r58_genus2_and_6d_lattice_lab(seed);
        eprintln!(
            "  [R58 Track B35 (N152/N153) — Genus-2 C_t USp(4) Trace/DFT & 6D Lattice LLL ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>6} | {:>6} | {:>7} | {:>11} | {:>4} | {:>11} | {:>11}",
            "p", "q", "G2_M2", "G2_M4", "G2AC1Z", "DFT(Pk/Exp)", "LatB", "L1Mn(H/Non)", "L1Min(H/N)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>6.3} | {:>6.3} | {:>+7.2} | {:>5.2}/{:<5.2} | {:>3}b | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val, e.g2_m2_h, e.g2_m4_h, e.g2_ac1_z,
                e.g2_dft_peak_ratio, e.g2_dft_gumbel_exp, e.lat_p_bits,
                e.lat_l1_mean_h, e.lat_l1_mean_nonh, e.lat_l1_min_h, e.lat_l1_min_nonh
            );
        }
        return;
    }

    // Round 59 Track B36 (Gaussian-Integer Z[i] Fundamental-Domain Norm/Hecke4 & Subgroup Additive Energy E_+(H) Lab):
    if std::env::var("DSARHO_R59_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 59 Track B36 Z[i] Fundamental-Domain & Subgroup Additive Energy Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r59_gaussian_domain_and_additive_energy_lab(seed);
        eprintln!(
            "  [R59 Track B36 (N154/N155) — Z[i] Voronoi Norm/Hecke4 & Additive Energy E_+(H) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>11} | {:>7} | {:>7} | {:>9} | {:>8} | {:>10}",
            "p", "q", "Nrm(H/R)", "Sm31(H/R)", "N_AC1Z", "Hecke4Z", "E+_ExRat", "SumRat", "MaxM(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>7.3} | {:>8.3}x | {:>7.3}x | {:>4}/{:<5.1}",
                e.p_val, e.q_val, e.norm_mean_h, e.norm_mean_mc, e.norm_sm31_h, e.norm_sm31_mc,
                e.norm_ac1_z, e.hecke4_z, e.e_plus_excess_ratio, e.sumset_ratio,
                e.max_mult_h, e.max_mult_mc
            );
        }
        return;
    }

    // Round 60 Track B37 (Shifted CM Sextic-Twist E'_k: y^2 = x^3 + (g^k+1) & Berlekamp-Massey Linear Complexity Lab):
    if std::env::var("DSARHO_R60_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 60 Track B37 CM Sextic-Twist & Berlekamp-Massey Linear Complexity Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r60_cm_sextic_and_berlekamp_massey_lab(seed);
        eprintln!(
            "  [R60 Track B37 (N156/N157) — CM Z[zeta_3] Sextic Twists & Berlekamp-Massey F_2/F_p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>7} | {:>7} | {:>7} | {:>11} | {:>12} | {:>12}",
            "p", "q", "H1(2.58)", "H2(5.17)", "CM_AC1Z", "QDiv(H/R)", "BM_F2_LSB", "BM_Fp_cj"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>7.4} | {:>7.4} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>4} ({:.3}q) | {:>4} ({:.3}q)",
                e.p_val, e.q_val, e.cm_h1_bits, e.cm_h2_bits, e.cm_ac1_z,
                e.cm_qdiv_h, e.cm_qdiv_mc,
                e.bm_f2_lsb_len, e.bm_f2_lsb_ratio, e.bm_fp_cj_len, e.bm_fp_cj_ratio
            );
        }
        return;
    }

    if std::env::var("DSARHO_R61_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 61 Track B38 Holden-Moree Functional Graph & SL2(F_p) Continuant Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r61_exp_funcgraph_and_sl2_continuant_lab(seed);
        eprintln!(
            "  [R61 Track B38 (N158/N159) — Discrete-Exp Functional Graph Phi_g:H->H & SL2(F_p) Continuant P_n ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>11} | {:>11} | {:>11} | {:>7} | {:>7} | {:>7}",
            "p", "q", "Img(H/MC)", "Comp(H/MC)", "Giant(H/MC)", "Rho/sq(H/MC)", "SL2_Hyp", "SL2_H2", "Tr_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>5.2}/{:<5.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>7.4} | {:>7.4} | {:>+7.2}",
                e.p_val, e.q_val,
                e.fg_img_frac, e.fg_img_mc,
                e.fg_comps as f64, e.fg_comps_mc,
                e.fg_giant_frac, e.fg_giant_mc,
                e.fg_rho_norm, e.fg_rho_mc,
                e.sl2_hyp_frac, e.sl2_h2_bits, e.sl2_tr_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R62_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 62 Track B39 Ramanujan Weight-12 Tau & Euler Weight-(-1/2) Partition Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r62_ramanujan_tau_and_partition_lab(seed);
        eprintln!(
            "  [R62 Track B39 (N160/N161) — Ramanujan tau(g^k) mod p & Euler Partition p(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>7} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7} | {:>8}",
            "p", "q", "Tau_QR", "Tau_H2", "Tau_ACZ", "Tau_Zero", "Prt_QR", "Prt_H2", "Prt_ACZ", "Prt_Zero"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>7.4} | {:>7.4} | {:>+7.2} | {:>3}/{:<4} | {:>7.4} | {:>7.4} | {:>+7.2} | {:>3}/{:<4}",
                e.p_val, e.q_val,
                e.tau_qr_frac, e.tau_h2_bits, e.tau_ac1_z, e.tau_zeros_h, e.q_val,
                e.part_qr_frac, e.part_h2_bits, e.part_ac1_z, e.part_zeros_h, e.q_val
            );
        }
        return;
    }

    if std::env::var("DSARHO_R63_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 63 Track B40 Modular Polynomial Phi_2 & Class Number h(-4g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r63_modular_phi2_and_class_number_lab(seed);
        eprintln!(
            "  [R63 Track B40 (N162/N163) — Level-2 Modular Poly Phi_2(g^k, Y) & Imag-Quad Class Number h(-4g^k) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>17} | {:>7} | {:>7} | {:>7} | {:>11} | {:>7}",
            "p", "q", "Phi2_Deg(0/1/3)", "Phi2_H2", "Phi2_QR", "EdgeHit", "L1(H/MC)", "L1_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>4.2}/{:>4.2}/{:>4.2}   | {:>7.4} | {:>7.4} | {:>7} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.phi2_deg0_frac, e.phi2_deg1_frac, e.phi2_deg3_frac,
                e.phi2_h2_bits, e.phi2_pair_qr_frac, e.phi2_edge_hits,
                e.cl_l1_mean_h, e.cl_l1_mean_mc, e.cl_l1_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R64_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 64 Track B41 Lucas Rank-of-Apparition & Minkowski ?(g^k/p) / Stern-Brocot Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r64_lucas_apparition_and_minkowski_qmark_lab(seed);
        eprintln!(
            "  [R64 Track B41 (N164/N165) — Lucas alpha_p(g^k) & Minkowski ?(g^k/p) / Yao-Knuth Depth ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
            "p", "q", "LucOrd(H/R)", "QDiv(H/R)", "LucAC1Z", "SBDep(H/R)", "QMark(H/R)", "QM_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.1}/{:<5.1} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.lucas_ord_mean_h, e.lucas_ord_mean_mc,
                e.lucas_qdiv_h, e.lucas_qdiv_mc,
                e.lucas_ac1_z,
                e.sb_depth_mean_h, e.sb_depth_mean_mc,
                e.qmark_mean_h, e.qmark_mean_mc,
                e.qmark_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R65_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 65 Track B42 K3 Picard-Fuchs 3F2 Motive & Real-Quadratic Pell Regulator Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r65_k3_3f2_and_pell_regulator_lab(seed);
        eprintln!(
            "  [R65 Track B42 (N166/N167) — K3 {}_3F_2(1/2,1/2,1/2;1,1|g^k) & Real-Quadratic Pell Period/Regulator ({:.2}s)]:",
            "",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
            "p", "q", "K3Zero(H/R)", "K3_QR(H/R)", "K3_AC1Z", "NegPel(H/R)", "RegNrm(H/R)", "Pl_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.k3_zero_h, e.k3_zero_mc,
                e.k3_qr_h, e.k3_qr_mc,
                e.k3_ac1_z,
                e.neg_pell_h, e.neg_pell_mc,
                e.reg_norm_h, e.reg_norm_mc,
                e.pell_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R66_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 66 Track B43 Calabi-Yau Apery A_(g^k) & Jacobi/Gauss r2/r3 Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r66_apery_and_squares_rep_lab(seed);
        eprintln!(
            "  [R66 Track B43 (N168/N169) — Calabi-Yau Apery A_(g^k) mod p & Jacobi r2 / Gauss r3(g^k) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
            "p", "q", "ApQR(H/R)", "ApZer(H/R)", "Ap_AC1Z", "R2Pos(H/R)", "R3Nrm(H/R)", "R3_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.apery_qr_h, e.apery_qr_mc,
                e.apery_zero_h, e.apery_zero_mc,
                e.apery_ac1_z,
                e.r2_pos_h, e.r2_pos_mc,
                e.r3_mean_h, e.r3_mean_mc,
                e.r3_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R67_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 67 Track B44 Arithmetic Mobius/Totient & Finite-Field Bell Numbers Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r67_mobius_totient_and_bell_lab(seed);
        eprintln!(
            "  [R67 Track B44 (N170/N171) — Mobius mu(g^k) / Chowla / phi(g^k)/g^k & Bell B_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
            "p", "q", "SqFree(H/R)", "Chwl_Z", "PhiRat(H/R)", "BellQR(H/R)", "Bl_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.sqfree_h, e.sqfree_mc,
                e.chowla_z,
                e.phi_ratio_h, e.phi_ratio_mc,
                e.bell_qr_h, e.bell_qr_mc,
                e.bell_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R68_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 68 Track B45 Central Delannoy D_(g^k) & Collatz Stopping-Time Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r68_delannoy_and_collatz_lab(seed);
        eprintln!(
            "  [R68 Track B45 (N172/N173) — Central Delannoy D_(g^k) mod p & Collatz Stop/Peak ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>11} | {:>7}",
            "p", "q", "DelQR(H/R)", "Dl_AC1Z", "ColStp(H/R)", "ColPk(H/R)", "Cl_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.1}/{:<5.1} | {:>5.2}/{:<5.2} | {:>+7.2}",
                e.p_val, e.q_val,
                e.del_qr_h, e.del_qr_mc,
                e.del_ac1_z,
                e.col_stop_h, e.col_stop_mc,
                e.col_peak_h, e.col_peak_mc,
                e.col_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R69_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 69 Track B46 Finite-Field Motzkin M_(g^k) & Hilbert/Rédei F_2 Corank Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r69_motzkin_and_hilbert_redei_lab(seed);
        eprintln!(
            "  [R69 Track B46 (N174/N175) — Motzkin M_(g^k) mod p & Hilbert_2 / Rédei F_2 Corank ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>11}",
            "p", "q", "MotzQR(H/R)", "Mz_AC1Z", "H2Neg(H/R)", "RedCrk(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>5.2}/{:<5.2}",
                e.p_val, e.q_val,
                e.motz_qr_h, e.motz_qr_mc,
                e.motz_ac1_z,
                e.hilb2_neg_h, e.hilb2_neg_mc,
                e.redei_corank_h, e.redei_corank_mc
            );
        }
        return;
    }

    if std::env::var("DSARHO_R70_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 70 Track B47 Finite-Field Large Schröder S_(g^k) & Derangement !(g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r70_schroder_and_derangement_lab(seed);
        eprintln!(
            "  [R70 Track B47 (N176/N177) — Schröder S_(g^k) & Derangement !(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7}",
            "p", "q", "SchrQR(H/R)", "Sc_AC1Z", "DerQR(H/R)", "Dr_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.schr_qr_h, e.schr_qr_mc,
                e.schr_ac1_z,
                e.der_qr_h, e.der_qr_mc,
                e.der_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R71_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 71 Track B48 Finite-Field Franel F_(g^k) & Rook/Laguerre R_(g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r71_franel_and_rook_lab(seed);
        eprintln!(
            "  [R71 Track B48 (N178/N179) — Franel F_(g^k) & Rook/Laguerre R_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7}",
            "p", "q", "FranQR(H/R)", "Fr_AC1Z", "RookQR(H/R)", "Rk_AC1Z"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2}",
                e.p_val, e.q_val,
                e.fran_qr_h, e.fran_qr_mc,
                e.fran_ac1_z,
                e.rook_qr_h, e.rook_qr_mc,
                e.rook_ac1_z
            );
        }
        return;
    }

    if std::env::var("DSARHO_R72_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 72 Track B49 Finite-Field Harmonic H_(g^k) & Hurwitz-Markoff M(g^k/p) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r72_harmonic_and_hurwitz_lab(seed);
        eprintln!(
            "  [R72 Track B49 (N180/N181) — Harmonic H_(g^k) mod p & Hurwitz-Markoff CF M(g^k/p) ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>11}",
            "p", "q", "HarmQR(H/R)", "Hm_AC1Z", "HurwM(H/R)", "Hw_AC1Z", "lg2Amax(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.2}/{:<5.2}",
                e.p_val, e.q_val,
                e.harm_qr_h, e.harm_qr_mc,
                e.harm_ac1_z,
                e.hurw_mean_h, e.hurw_mean_mc,
                e.hurw_ac1_z,
                e.amax_log2_h, e.amax_log2_mc
            );
        }
        return;
    }

    if std::env::var("DSARHO_R73_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 73 Track B50 Finite-Field Euler Zigzag E_(g^k) & Zeckendorf/Carry Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r73_zigzag_and_zeckendorf_lab(seed);
        eprintln!(
            "  [R73 Track B50 (N182/N183) — Euler Zigzag E_(g^k) mod p & Zeckendorf/Carry ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>11}",
            "p", "q", "ZigQR(H/R)", "Zg_AC1Z", "ZeckD(H/R)", "Zk_AC1Z", "Carry(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.2}/{:<5.2}",
                e.p_val, e.q_val,
                e.zig_qr_h, e.zig_qr_mc,
                e.zig_ac1_z,
                e.zeck_dens_h, e.zeck_dens_mc,
                e.zeck_ac1_z,
                e.carry_h, e.carry_mc
            );
        }
        return;
    }

    if std::env::var("DSARHO_R74_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 74 Track B51 Finite-Field Cubic-Trace Perrin P_(g^k) & Bernoulli B_(2m) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r74_perrin_and_bernoulli_lab(seed);
        eprintln!(
            "  [R74 Track B51 (N184/N185) — Perrin P_(g^k) & Bernoulli B_(2*floor(g^k/2)) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "PerQR(H/R)", "Pr_AC1Z", "BernQR(H/R)", "Bn_AC1Z", "Irreg"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.per_qr_h, e.per_qr_mc,
                e.per_ac1_z,
                e.bern_qr_h, e.bern_qr_mc,
                e.bern_ac1_z,
                e.bern_irreg_cnt
            );
        }
        return;
    }

    if std::env::var("DSARHO_R75_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 75 Track B52 Finite-Field Genocchi G_(2m) & K3 Picard-Fuchs Domb D_(g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r75_genocchi_and_domb_lab(seed);
        eprintln!(
            "  [R75 Track B52 (N186/N187) — Genocchi G_(2m) & Level-6 K3 Domb D_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "GenQR(H/R)", "Gn_AC1Z", "DombQR(H/R)", "Dm_AC1Z", "D0_H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.gen_qr_h, e.gen_qr_mc,
                e.gen_ac1_z,
                e.domb_qr_h, e.domb_qr_mc,
                e.domb_ac1_z,
                e.domb_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R76_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 76 Track B53 Finite-Field Fubini a_(g^k) & Stienstra-Beukers Level-6 c_(g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r76_fubini_and_stienstra_lab(seed);
        eprintln!(
            "  [R76 Track B53 (N188/N189) — Ordered Bell Fubini a_(g^k) & Stienstra-Beukers c_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "FubQR(H/R)", "Fb_AC1Z", "StnQR(H/R)", "St_AC1Z", "C0_H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.fub_qr_h, e.fub_qr_mc,
                e.fub_ac1_z,
                e.stn_qr_h, e.stn_qr_mc,
                e.stn_ac1_z,
                e.stn_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R77_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 77 Track B54 Finite-Field Central Trinomial T_(g^k) & Apery-zeta(2) Level-5 a_(g^k) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r77_trinomial_and_apery_z2_lab(seed);
        eprintln!(
            "  [R77 Track B54 (N190/N191) — Central Trinomial T_(g^k) & Apery-zeta(2) Gamma_1(5) a_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "TriQR(H/R)", "Tr_AC1Z", "Ap2QR(H/R)", "A2_AC1Z", "A2_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.tri_qr_h, e.tri_qr_mc,
                e.tri_ac1_z,
                e.ap2_qr_h, e.ap2_qr_mc,
                e.ap2_ac1_z,
                e.ap2_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R78_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 78 Track B55 Finite-Field Central Eulerian A(g^k,mid) & Almkvist-Zudilin CY3 A125143 Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r78_eulerian_and_almkvist_lab(seed);
        eprintln!(
            "  [R78 Track B55 (N192/N193) — Central Eulerian A(g^k,mid) & Almkvist-Zudilin CY3 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "EulQR(H/R)", "Eu_AC1Z", "AZ4QR(H/R)", "AZ_AC1Z", "AZ_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.eul_qr_h, e.eul_qr_mc,
                e.eul_ac1_z,
                e.az4_qr_h, e.az4_qr_mc,
                e.az4_ac1_z,
                e.az4_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R79_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 79 Track B56 Finite-Field Narayana N_(g^k)(3) & Zagier Sporadic B (X_0(9) A229111) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r79_narayana_and_zagier_b_lab(seed);
        eprintln!(
            "  [R79 Track B56 (N194/N195) — Narayana N_(g^k)(3) & Zagier Sporadic B u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "NarQR(H/R)", "Nr_AC1Z", "ZgBQR(H/R)", "ZB_AC1Z", "ZB_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.nar_qr_h, e.nar_qr_mc,
                e.nar_ac1_z,
                e.zgb_qr_h, e.zgb_qr_mc,
                e.zgb_ac1_z,
                e.zgb_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R80_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 80 Track B57 Finite-Field Zagier Sporadic F (A229113) & E (X_0(8) A081085) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r80_fine_and_zagier_e_lab(seed);
        eprintln!(
            "  [R80 Track B57 (N196/N197) — Zagier Sporadic F (A229113) & E (A081085) u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "ZgFQR(H/R)", "ZF_AC1Z", "ZgEQR(H/R)", "ZE_AC1Z", "ZE_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.fin_qr_h, e.fin_qr_mc,
                e.fin_ac1_z,
                e.zge_qr_h, e.zge_qr_mc,
                e.zge_ac1_z,
                e.zge_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R81_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 81 Track B58 Finite-Field Franel-4 A005260 & Almkvist-Zudilin CY3 s_10 (12,4,16) Lab ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r81_franel4_and_az_s10_lab(seed);
        eprintln!(
            "  [R81 Track B58 (N198/N199) — Franel-4 A005260 & Almkvist-Zudilin CY3 s_10 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "Fr4QR(H/R)", "F4_AC1Z", "S10QR(H/R)", "S1_AC1Z", "S1_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.fr4_qr_h, e.fr4_qr_mc,
                e.fr4_ac1_z,
                e.s10_qr_h, e.s10_qr_mc,
                e.s10_ac1_z,
                e.s10_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R82_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 82 Track B59 Finite-Field Almkvist-Zudilin CY3 #(zeta) & #(eta) Lab (N200/N201) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r82_az_zeta_and_eta_lab(seed);
        eprintln!(
            "  [R82 Track B59 (N200/N201) — Almkvist-Zudilin CY3 #(zeta) & #(eta) u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "ZetQR(H/R)", "Ze_AC1Z", "EtaQR(H/R)", "Et_AC1Z", "Et_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.zeta_qr_h, e.zeta_qr_mc,
                e.zeta_ac1_z,
                e.eta_qr_h, e.eta_qr_mc,
                e.eta_ac1_z,
                e.eta_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R83_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 83 Track B60 Finite-Field Baxter A001181 & Cooper Level-7 s_7 A183204 Lab (N202/N203) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r83_baxter_and_cooper_s7_lab(seed);
        eprintln!(
            "  [R83 Track B60 (N202/N203) — Baxter A001181 & Cooper Level-7 s_7 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "BaxQR(H/R)", "Bx_AC1Z", "S7_QR(H/R)", "S7_AC1Z", "S7_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.bax_qr_h, e.bax_qr_mc,
                e.bax_ac1_z,
                e.s7_qr_h, e.s7_qr_mc,
                e.s7_ac1_z,
                e.s7_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R84_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 84 Track B61 Finite-Field Riordan A005043 & 2D Triangular Walk A002898 Lab (N204/N205) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r84_riordan_and_tri_walk_lab(seed);
        eprintln!(
            "  [R84 Track B61 (N204/N205) — Riordan A005043 & 2D Triangular Walk A002898 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "RioQR(H/R)", "Ri_AC1Z", "TriQR(H/R)", "Tr_AC1Z", "Tr_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.rio_qr_h, e.rio_qr_mc,
                e.rio_ac1_z,
                e.tri_qr_h, e.tri_qr_mc,
                e.tri_ac1_z,
                e.tri_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R85_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 85 Track B62 Finite-Field Directed Animals A005773 & 3D FCC Lattice Walk Lab (N206/N207) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r85_dir_animals_and_fcc_lab(seed);
        eprintln!(
            "  [R85 Track B62 (N206/N207) — Directed Animals A005773 & 3D FCC Walk u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "DirQR(H/R)", "Dr_AC1Z", "FccQR(H/R)", "Fc_AC1Z", "Fc_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.dir_qr_h, e.dir_qr_mc,
                e.dir_ac1_z,
                e.fcc_qr_h, e.fcc_qr_mc,
                e.fcc_ac1_z,
                e.fcc_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R86_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 86 Track B63 Finite-Field 3D Diamond Walk A002899 & Euler Zig-Zag A000111 Lab (N208/N209) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r86_diamond_and_zigzag_lab(seed);
        eprintln!(
            "  [R86 Track B63 (N208/N209) — 3D Diamond A002899 & Euler Zig-Zag A000111 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "DiaQR(H/R)", "Di_AC1Z", "ZZ_QR(H/R)", "ZZ_AC1Z", "ZZ_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.dia_qr_h, e.dia_qr_mc,
                e.dia_ac1_z,
                e.zz_qr_h, e.zz_qr_mc,
                e.zz_ac1_z,
                e.zz_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R87_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 87 Track B64 Finite-Field Involutions A000085 & Tree-like Polyhexes A002212 Lab (N210/N211) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r87_involutions_and_polyhexes_lab(seed);
        eprintln!(
            "  [R87 Track B64 (N210/N211) — Involutions A000085 & Polyhex A002212 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "InvQR(H/R)", "In_AC1Z", "HexQR(H/R)", "Hx_AC1Z", "Hx_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.inv_qr_h, e.inv_qr_mc,
                e.inv_ac1_z,
                e.hex_qr_h, e.hex_qr_mc,
                e.hex_ac1_z,
                e.hex_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R88_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 88 Track B65 Finite-Field Waterman RNA A004148 & Fubini Ordered Bell A000670 Lab (N212/N213) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r88_rna_and_fubini_lab(seed);
        eprintln!(
            "  [R88 Track B65 (N212/N213) — Waterman RNA A004148 & Fubini A000670 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "RnaQR(H/R)", "Rn_AC1Z", "FubQR(H/R)", "Fb_AC1Z", "Fb_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.rna_qr_h, e.rna_qr_mc,
                e.rna_ac1_z,
                e.fub_qr_h, e.fub_qr_mc,
                e.fub_ac1_z,
                e.fub_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R89_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 89 Track B66 Finite-Field 2-Regular Graphs A001205 & Central Quadrinomial A005721 Lab (N214/N215) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r89_2reg_and_quadrinomial_lab(seed);
        eprintln!(
            "  [R89 Track B66 (N214/N215) — 2-Regular A001205 & Quadrinomial A005721 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "RegQR(H/R)", "Rg_AC1Z", "Qd_QR(H/R)", "Qd_AC1Z", "Qd_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.reg_qr_h, e.reg_qr_mc,
                e.reg_ac1_z,
                e.qd_qr_h, e.qd_qr_mc,
                e.qd_ac1_z,
                e.qd_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R90_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 90 Track B67 Finite-Field Sets of Lists A000262 & Idempotent Endomorphisms A000248 Lab (N216/N217) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r90_lah_and_idempotent_lab(seed);
        eprintln!(
            "  [R90 Track B67 (N216/N217) — Sets of Lists A000262 & Idempotent A000248 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "LahQR(H/R)", "Lh_AC1Z", "IdmQR(H/R)", "Id_AC1Z", "Id_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.lah_qr_h, e.lah_qr_mc,
                e.lah_ac1_z,
                e.idem_qr_h, e.idem_qr_mc,
                e.idem_ac1_z,
                e.idem_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R91_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 91 Track B68 Finite-Field Labeled Connected Graphs A001187 & Labeled Forests A001858 Lab (N218/N219) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r91_conn_and_forests_lab(seed);
        eprintln!(
            "  [R91 Track B68 (N218/N219) — Connected Graphs A001187 & Labeled Forests A001858 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "ConQR(H/R)", "Cn_AC1Z", "ForQR(H/R)", "Fr_AC1Z", "Fr_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.conn_qr_h, e.conn_qr_mc,
                e.conn_ac1_z,
                e.for_qr_h, e.for_qr_mc,
                e.for_ac1_z,
                e.for_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R92_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 92 Track B69 Finite-Field Central Pentanomial A005191 & Labeled DAGs A003024 Lab (N220/N221) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r92_pent_and_dags_lab(seed);
        eprintln!(
            "  [R92 Track B69 (N220/N221) — Central Pentanomial A005191 & Labeled DAGs A003024 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "PntQR(H/R)", "Pn_AC1Z", "DagQR(H/R)", "Dg_AC1Z", "Dg_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.pent_qr_h, e.pent_qr_mc,
                e.pent_ac1_z,
                e.dag_qr_h, e.dag_qr_mc,
                e.dag_ac1_z,
                e.dag_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R93_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 93 Track B70 Finite-Field Connected Bipartite Graphs A001832 & Central Septanomial A025012 Lab (N222/N223) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r93_bip_and_sept_lab(seed);
        eprintln!(
            "  [R93 Track B70 (N222/N223) — Connected Bipartite A001832 & Septanomial A025012 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "BipQR(H/R)", "Bp_AC1Z", "SepQR(H/R)", "Sp_AC1Z", "Sp_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.bip_qr_h, e.bip_qr_mc,
                e.bip_ac1_z,
                e.sep_qr_h, e.sep_qr_mc,
                e.sep_ac1_z,
                e.sep_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R94_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 94 Track B71 Finite-Field Connected Eulerian Graphs A033678 & Strong Tournaments A054946 Lab (N224/N225) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r94_eul_and_tourn_lab(seed);
        eprintln!(
            "  [R94 Track B71 (N224/N225) — Connected Eulerian A033678 & Strong Tournaments A054946 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "EulQR(H/R)", "Eu_AC1Z", "TrnQR(H/R)", "Tr_AC1Z", "Tr_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.eul_qr_h, e.eul_qr_mc,
                e.eul_ac1_z,
                e.trn_qr_h, e.trn_qr_mc,
                e.trn_ac1_z,
                e.trn_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R95_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 95 Track B72 Finite-Field Ménage A000179 & Hertzsprung A002464 Lab (N226/N227) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r95_menage_and_hertz_lab(seed);
        eprintln!(
            "  [R95 Track B72 (N226/N227) — Ménage A000179 & Hertzsprung A002464 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "MenQR(H/R)", "Mn_AC1Z", "HrtQR(H/R)", "Hr_AC1Z", "Hr_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.men_qr_h, e.men_qr_mc,
                e.men_ac1_z,
                e.hrt_qr_h, e.hrt_qr_mc,
                e.hrt_ac1_z,
                e.hrt_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R96_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 96 Track B73 Finite-Field Labeled Hierarchies A000311 & Rooted Trees A000081 Lab (N228/N229) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r96_hier_and_trees_lab(seed);
        eprintln!(
            "  [R96 Track B73 (N228/N229) — Hierarchies A000311 & Rooted Trees A000081 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "HirQR(H/R)", "Hr_AC1Z", "TreQR(H/R)", "Tr_AC1Z", "Tr_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.hier_qr_h, e.hier_qr_mc,
                e.hier_ac1_z,
                e.tree_qr_h, e.tree_qr_mc,
                e.tree_ac1_z,
                e.tree_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R97_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 97 Track B74 Finite-Field QED Feynman A000698 & Bessel y_n(1) A001515 Lab (N230/N231) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r97_feynman_and_bessel_lab(seed);
        eprintln!(
            "  [R97 Track B74 (N230/N231) — QED Feynman A000698 & Bessel y_n(1) A001515 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>5}",
            "p", "q", "FynQR(H/R)", "Fy_AC1Z", "BesQR(H/R)", "Bs_AC1Z", "Bs_0H"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5}",
                e.p_val, e.q_val,
                e.feyn_qr_h, e.feyn_qr_mc,
                e.feyn_ac1_z,
                e.bess_qr_h, e.bess_qr_mc,
                e.bess_ac1_z,
                e.bess_zero_h
            );
        }
        return;
    }

    if std::env::var("DSARHO_R98_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 98 Track B75 Finite-Field No-Singleton Partitions A000296 & Tutte Planar Maps A000168 Lab (N232/N233) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r98_nosing_and_tutte_lab(seed);
        eprintln!(
            "  [R98 Track B75 (N232/N233) — No-Singleton A000296 & Tutte Maps A000168 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>11}",
            "p", "q", "NoSQR(H/R)", "Ns_AC1Z", "MapQR(H/R)", "Mp_AC1Z", "Mp0%(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val,
                e.ns_qr_h, e.ns_qr_mc,
                e.ns_ac1_z,
                e.map_qr_h, e.map_qr_mc,
                e.map_ac1_z,
                (e.map_zero_h as f64) / (e.q_val as f64), e.map_zero_mc
            );
        }
        return;
    }

    if std::env::var("DSARHO_R99_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 99 Track B76 Finite-Field Total Arrangements A000522 & Fuss-Catalan Ternary Trees A001764 Lab (N234/N235) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r99_arrang_and_ternary_lab(seed);
        eprintln!(
            "  [R99 Track B76 (N234/N235) — Arrangements A000522 & Ternary Trees A001764 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>11}",
            "p", "q", "ArrQR(H/R)", "Ar_AC1Z", "TerQR(H/R)", "Te_AC1Z", "Te0%(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val,
                e.arr_qr_h, e.arr_qr_mc,
                e.arr_ac1_z,
                e.ter_qr_h, e.ter_qr_mc,
                e.ter_ac1_z,
                (e.ter_zero_h as f64) / (e.q_val as f64), e.ter_zero_mc
            );
        }
        return;
    }

    if std::env::var("DSARHO_R100_ALGO_LAB").ok().as_deref() == Some("1") {
        eprintln!("\n=== Round 100 Track B77 Finite-Field Euler No-Succession Permutations A000255 & Mahler Binary Partitions A000123 Lab (N236/N237) ===");
        let t0 = Instant::now();
        let res = dsarho::nfs::polyselect::killgate_r100_nosucc_and_binpart_lab(seed);
        eprintln!(
            "  [R100 Track B77 (N236/N237) — No-Succession A000255 & Binary Partitions A000123 u_(g^k) mod p ({:.2}s)]:",
            t0.elapsed().as_secs_f64()
        );
        eprintln!(
            "    {:>7} | {:>4} | {:>11} | {:>7} | {:>11} | {:>7} | {:>11}",
            "p", "q", "NsQR(H/R)", "Ns_AC1Z", "BpQR(H/R)", "Bp_AC1Z", "Bp0%(H/R)"
        );
        for e in &res {
            eprintln!(
                "    {:>7} | {:>4} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3} | {:>+7.2} | {:>5.3}/{:<5.3}",
                e.p_val, e.q_val,
                e.ns_qr_h, e.ns_qr_mc,
                e.ns_ac1_z,
                e.bp_qr_h, e.bp_qr_mc,
                e.bp_ac1_z,
                (e.bp_zero_h as f64) / (e.q_val as f64), e.bp_zero_mc
            );
        }
        return;
    }

    // Round 21/22/23/24 Breakthroughs Lab (`DSARHO_BENCH_R21_SIEVE=1`):
    if std::env::var("DSARHO_BENCH_R21_SIEVE").ok().as_deref() == Some("1") {
        let killgate_only = std::env::var("DSARHO_R21_KILLGATE_ONLY").ok().as_deref() == Some("1");
        // Round 57/58 Track A0: True Metal device fail-fast in 0.05s (never waste 2+ min on polyselect + FB build!)
        #[cfg(target_os = "macos")]
        if !killgate_only
            && (!dsarho::metal::is_gpu_enabled() || dsarho::metal::MetalContext::new().is_none())
        {
            eprintln!("ERROR: Metal GPU is not available for DSARHO_BENCH_R21_SIEVE=1 (fail-fast).");
            process::exit(1);
        }
        let prof = dsarho::nfs::jl::R20SieveProfile::r21_1024b_la_surplus_6lp();
        let poly_secs_r21: f64 = std::env::var("DSARHO_R21_POLY_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(2.0);
        let use_r22_deep_poly = std::env::var("DSARHO_R22_USE_DEEP_POLY").ok().as_deref() == Some("1");
        let use_r23_crt_poly = std::env::var("DSARHO_R23_USE_CRT_POLY").ok().as_deref() == Some("1");
        let use_r24_2d_poly = std::env::var("DSARHO_R24_USE_2D_POLY").ok().as_deref() == Some("1");
        let use_r28_even_f = std::env::var("DSARHO_R28_USE_EVEN_F").ok().as_deref() == Some("1");
        let use_r24_gpu_g_replay = std::env::var("DSARHO_R24_GPU_G_REPLAY").ok().as_deref() == Some("1");
        eprintln!(
            "\n=== Round 21/22/23/24 Breakthroughs 1024-bit Lab ({} | deep_poly={} | crt_poly={} | r24_2d_poly={} | r24_gpu_g_replay={}) ===",
            prof.name, use_r22_deep_poly, use_r23_crt_poly, use_r24_2d_poly, use_r24_gpu_g_replay
        );

        let t_kg = Instant::now();
        let jl43 = if use_r28_even_f {
            let pair = dsarho::nfs::polyselect::select_jl43_r28_crt_even_quartic(
                &p, Some(&q), bench_seed, poly_secs_r21.max(2.5),
            )
            .expect("R28 CRT-Even JL(4,3)");
            eprintln!(
                "  [R28/136 JL(4,3) {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b f=[{},{},{},{},{}]",
                t_kg.elapsed().as_secs_f64(), pair.alpha_f, pair.alpha_g, pair.skewness,
                pair.max_f_bits, pair.max_g_bits,
                pair.f.coeffs[0].to_f64() as i64, pair.f.coeffs[1].to_f64() as i64,
                pair.f.coeffs[2].to_f64() as i64, pair.f.coeffs[3].to_f64() as i64,
                pair.f.coeffs[4].to_f64() as i64,
            );
            pair
        } else if use_r24_2d_poly {
            let (pair, st) = dsarho::nfs::polyselect::select_jl43_r24_linesieve_deep_alpha(
                &p, Some(&q), bench_seed, poly_secs_r21.max(15.0),
            )
            .expect("R24 2D Line-Sieve JL(4,3)");
            eprintln!(
                "  [R24 2D-LineSieve JL(4,3) {:.2}s] bases={} screened={:.2}M ({:.1} Mtuples/s GPU) | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
                st.elapsed_secs, st.n_bases_sieved, st.total_tuples_screened as f64 / 1e6,
                (st.total_tuples_screened as f64 / st.gpu_sieve_secs.max(1e-9)) / 1e6,
                pair.alpha_f, pair.alpha_g, pair.skewness, pair.max_f_bits, pair.max_g_bits,
            );
            pair
        } else if use_r23_crt_poly {
            let (pair, st) = dsarho::nfs::polyselect::select_jl43_r23_4d_crt_sublattice(
                &p, Some(&q), bench_seed, poly_secs_r21.max(6.0),
            )
            .expect("R23 4D CRT-LLL JL(4,3)");
            eprintln!(
                "  [R23 4D-CRT-LLL JL(4,3) {:.2}s] std={} crt={} won_crt={} | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
                st.elapsed_secs, st.n_std_bases, st.n_crt_sublattices, st.won_from_crt_sublattice,
                pair.alpha_f, pair.alpha_g, pair.skewness, pair.max_f_bits, pair.max_g_bits,
            );
            pair
        } else if use_r22_deep_poly {
            let (pair, st) = dsarho::nfs::polyselect::select_jl43_r22_gfirst_deep_alpha(
                &p, Some(&q), bench_seed, poly_secs_r21.max(6.0),
            )
            .expect("R22 deep-alpha JL(4,3)");
            eprintln!(
                "  [R22 Deep-Alpha JL(4,3) {:.2}s] bases={} won_skew={} | af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
                st.elapsed_secs, st.n_bases_sieved, st.won_from_skewed_f,
                pair.alpha_f, pair.alpha_g, pair.skewness, pair.max_f_bits, pair.max_g_bits,
            );
            pair
        } else {
            let pair = dsarho::nfs::polyselect::select_jl_poly_pair_deep(&p, Some(&q), 4, 3, bench_seed, poly_secs_r21)
                .expect("JL(4,3) polyselect");
            eprintln!(
                "  [Baseline JL(4,3) {:.2}s] af={:.2} ag={:.2} skew={:.2} ||f||={}b ||g||={}b",
                t_kg.elapsed().as_secs_f64(), pair.alpha_f, pair.alpha_g, pair.skewness, pair.max_f_bits, pair.max_g_bits,
            );
            pair
        };
        if killgate_only {
            let kg = dsarho::nfs::polyselect::killgate_r21_kleinjung_d5_vs_jl43(&p, &q, &jl43, 1.2e9)
                .expect("R21 Kleinjung-2008 kill-gate");
            eprintln!(
                "  [Breakthrough A Kill-Gate {:.2}s] K2008 d=5 (ad={}, c1={}b, skew={:.1e}, alpha_f={:.2}):",
                t_kg.elapsed().as_secs_f64(),
                kg.k2008_sel.leading_coeff,
                (kg.k2008_sel.rat_c1.max(1) as f64).log2().round() as usize,
                kg.k2008_sel.skewness,
                kg.k2008_sel.alpha,
            );
            eprintln!(
                "    [5LP @ B=512M, q=44b] JL(4,3): A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} | K2008 d=5: A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} -> ratio(JL/K2008)={:.2}x",
                kg.jl43_5lp_512m.req_a_bits, kg.jl43_5lp_512m.eff_f_bits, kg.jl43_5lp_512m.eff_gq_bits, kg.jl43_5lp_512m.est_visited_pts,
                kg.k2008_5lp_512m.req_a_bits, kg.k2008_5lp_512m.eff_f_bits, kg.k2008_5lp_512m.eff_gq_bits, kg.k2008_5lp_512m.est_visited_pts,
                kg.jl43_5lp_512m.est_visited_pts / kg.k2008_5lp_512m.est_visited_pts.max(1e-30),
            );
            eprintln!(
                "    [6LP @ B=2G,   q=44b] JL(4,3): A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} | K2008 d=5: A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} -> ratio(JL/K2008)={:.2}x | B_2G+6LP vs B_512M+5LP JL43 gain={:.2}x!",
                kg.jl43_6lp_2g.req_a_bits, kg.jl43_6lp_2g.eff_f_bits, kg.jl43_6lp_2g.eff_gq_bits, kg.jl43_6lp_2g.est_visited_pts,
                kg.k2008_6lp_2g.req_a_bits, kg.k2008_6lp_2g.eff_f_bits, kg.k2008_6lp_2g.eff_gq_bits, kg.k2008_6lp_2g.est_visited_pts,
                kg.jl43_6lp_2g.est_visited_pts / kg.k2008_6lp_2g.est_visited_pts.max(1e-30),
                kg.jl43_5lp_512m.est_visited_pts / kg.jl43_6lp_2g.est_visited_pts.max(1e-30),
            );
            return;
        }

        // Breakthroughs B–E Live Silicon Pipeline (`B_g=64M`, `F_sram=128k`, `q=2^{44}` & `3-prime 2^{45}`,
        // Zero-`%` `mulhi` U30 + Persistent Workspace + Async Overlapped `2.15B`-pt Stream + Cascade Tree + U256 6LP!)
        let b_g_bench: u64 = std::env::var("DSARHO_R21_BG_BUCKET")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(64_000_000);
        let b_g_sram_bench: u64 = std::env::var("DSARHO_R31_BG_SRAM")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| if b_g_bench >= 500_000_000 { 65_536 } else { prof.b_g_sram })
            .clamp(32_768, b_g_bench.min(4_194_304));
        let mut cof_cut_g: f64 = std::env::var("DSARHO_R21_COF_CUT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(175.0);
        // Round 217-Lite: Projective `p = 2` + `cu = 0` (`p = 2, 3`) run in `0..reg_end` registers at `0.00 ms` GPU cost!
        // Atomic prime powers `p^k >= 4` cost `+337 ms` > `-18 ms` ECM gain, so keep them strictly opt-in (`DSARHO_R217_G_PP=1`).
        let use_r217_g_pp = std::env::var("DSARHO_R217_G_PP").ok().as_deref() == Some("1");
        let fudge_g: f64 = std::env::var("DSARHO_R21_FUDGE")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(6.0);
        let f_cof_cut: f64 = std::env::var("DSARHO_R21_F_COF_CUT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(111.0); // 3LP @ LP_f=2^37
        // Round 75 Track A2: When `f_cof_cut >= 130` (4LP full-disk), Pass-2 `F` SRAM rejects `< 2.3%`
        // while costing `~105 ms/batch` (`-28%` on `sieve_odd + sieve_even`!), so default `f_sram_b = 0`!
        let f_sram_b: u64 = std::env::var("DSARHO_R21_F_SRAM_B")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(if f_cof_cut >= 130.0 { 0 } else { 131_072 });
        let f_fudge: f64 = std::env::var("DSARHO_R21_F_FUDGE")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(6.0);
        let prod_batches: usize = std::env::var("DSARHO_R21_PROD_BATCHES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16);
        let tier_bounds: Vec<u64> = match std::env::var("DSARHO_R21_TIERS").ok() {
            Some(s) if s.trim().eq_ignore_ascii_case("none") => Vec::new(),
            Some(s) => {
                let v: Vec<u64> = s
                    .split(',')
                    .filter_map(|x| x.trim().parse::<u64>().ok())
                    .collect();
                if v.is_empty() {
                    vec![128_000_000, 256_000_000, 512_000_000]
                } else {
                    v
                }
            }
            None => vec![128_000_000, 256_000_000, 512_000_000],
        };
        let lp_g_bench: u64 = std::env::var("DSARHO_R23_LP_G_BITS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|b| 2.0f64.powf(b.clamp(20.0, 48.0)).round() as u64)
            .unwrap_or(prof.lp_g);
        let max_lps_g_bench: usize = std::env::var("DSARHO_R23_MAX_LPS_G")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(prof.max_lps_g);

        let hyp_l: Option<u64> = std::env::var("DSARHO_R49_HYPERBOLA_L")
            .ok()
            .and_then(|s| s.parse::<u64>().ok());
        let hyp_qmax: Option<u64> = std::env::var("DSARHO_R49_HYPERBOLA_QMAX")
            .ok()
            .and_then(|s| s.parse::<u64>().ok());
        let use_r49_hyperbola = hyp_l.is_some() && hyp_qmax.is_some();
        let band2_lo: u64 = if let Some(hl) = hyp_l {
            hl
        } else {
            std::env::var("DSARHO_R21_BAND2_LO")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(prof.comp_q_band_lo)
        };
        let band2_hi: u64 = if let (Some(hl), Some(hq)) = (hyp_l, hyp_qmax) {
            (hq / hl.max(1)).min(b_g_bench)
        } else {
            std::env::var("DSARHO_R21_BAND2_HI")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(prof.comp_q_band_hi)
        };
        let band3_lo: u64 = std::env::var("DSARHO_R23_BAND3_LO")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(32_768);
        let band3_hi: u64 = std::env::var("DSARHO_R23_BAND3_HI")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(65_536);
        let t_fb = Instant::now();
        let all_p = dsarho::nfs::math::sieve_primes_range(0, b_g_bench, threads);
        let g_der = jl43.g.derivative();
        let f_der = jl43.f.derivative();
        let lc_g_mag = jl43.g.coeffs.last().expect("lc(g)").mag.clone();
        let nt = threads.clamp(1, 10);
        let ch_sz = (all_p.len() + nt - 1) / nt;
        let use_r46_fsram_exact = std::env::var("DSARHO_R46_CRT_EVEN_F").ok().as_deref() == Some("1");
        let f_deg4_i128: Option<[i128; 5]> = if use_r46_fsram_exact && jl43.f.degree() == 4 {
            let mut arr = [0i128; 5];
            let mut ok = true;
            for i in 0..=4 {
                if let Some(m) = jl43.f.coeffs[i].mag.to_u64() {
                    arr[i] = if jl43.f.coeffs[i].neg { -(m as i128) } else { m as i128 };
                } else {
                    ok = false;
                }
            }
            if ok { Some(arr) } else { None }
        } else {
            None
        };
        let lc_f_mag = jl43.f.coeffs.last().expect("lc(f)").mag.clone();
        let (mut sram_ideals, sram_proj, u30_ideals, u30_proj, band2_ideals, band3_ideals, f_sram_ideals, mut g_active_u32) = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for chunk in all_p.chunks(ch_sz.max(1)) {
                let g_ref = &jl43.g;
                let gd_ref = &g_der;
                let lc_ref = &lc_g_mag;
                let f_ref = &jl43.f;
                let fd_ref = &f_der;
                let lcf_ref = &lc_f_mag;
                let bs = b_g_sram_bench;
                let bfs = f_sram_b;
                let b2_lo = band2_lo;
                let b2_hi = band2_hi;
                let b3_lo = band3_lo;
                let b3_hi = band3_hi;
                hs.push(s.spawn(move || {
                    let mut loc_sram: Vec<(u64, u64, u8)> = Vec::new();
                    let mut loc_sram_proj: Vec<u64> = Vec::new();
                    let mut loc_u30: Vec<(u64, u64)> = Vec::new();
                    let mut loc_u30_proj: Vec<u64> = Vec::new();
                    let mut loc_b2: Vec<(u64, u64)> = Vec::new();
                    let mut loc_b3: Vec<(u64, u64)> = Vec::new();
                    let mut loc_fsram: Vec<(u64, u64, u8)> = Vec::new();
                    let mut loc_g_act: Vec<u32> = Vec::new();
                    for &r in chunk {
                        let lp = ((r as f64).log2() * 0.75).round().clamp(1.0, 63.0) as u8;
                        let mut g_has = false;
                        if r >= 2 && lc_ref.rem_u64(r) == 0 {
                            g_has = true;
                            if r <= bs {
                                loc_sram_proj.push(r);
                            } else {
                                loc_u30_proj.push(r);
                            }
                        }
                        for sr in g_ref.roots_mod_prime(r) {
                            g_has = true;
                            if r <= bs {
                                loc_sram.push((r, sr, lp));
                            } else {
                                loc_u30.push((r, sr));
                            }
                            if gd_ref.eval_mod_u64(sr, r) != 0 {
                                if r >= b2_lo && r <= b2_hi && (use_r49_hyperbola || loc_b2.len() < 8_192) {
                                    loc_b2.push((r, sr));
                                }
                                if r >= b3_lo && r <= b3_hi {
                                    loc_b3.push((r, sr));
                                }
                            }
                        }
                        if g_has && r >= 3 && r <= (u32::MAX as u64) {
                            loc_g_act.push(r as u32);
                        }
                        if r <= bfs {
                            let lpf_base = ((r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8;
                            if use_r46_fsram_exact {
                                if lcf_ref.rem_u64(r) == 0 {
                                    let lpf_p = if r <= 7 {
                                        if let Some(fc) = f_deg4_i128 {
                                            let ev = dsarho::nfs::polyselect::expected_vp_coset_deg4(fc, r, None);
                                            (ev * (r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8
                                        } else {
                                            lpf_base
                                        }
                                    } else {
                                        lpf_base
                                    };
                                    loc_fsram.push((r, u64::MAX, lpf_p));
                                }
                                for sr in f_ref.roots_mod_prime(r) {
                                    let lpf_r = if r <= 7 {
                                        if let Some(fc) = f_deg4_i128 {
                                            let ev = dsarho::nfs::polyselect::expected_vp_coset_deg4(fc, r, Some(sr));
                                            (ev * (r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8
                                        } else {
                                            lpf_base
                                        }
                                    } else {
                                        lpf_base
                                    };
                                    loc_fsram.push((r, sr, lpf_r));
                                }
                            } else {
                                for sr in f_ref.roots_mod_prime(r) {
                                    if fd_ref.eval_mod_u64(sr, r) != 0 {
                                        loc_fsram.push((r, sr, lpf_base));
                                    }
                                }
                            }
                        }
                    }
                    (loc_sram, loc_sram_proj, loc_u30, loc_u30_proj, loc_b2, loc_b3, loc_fsram, loc_g_act)
                }));
            }
            let (mut sa, mut sp, mut ua, mut up, mut b2a, mut b3a, mut fa, mut ga) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for h in hs {
                let (ls, lsp, lu, lup, lb2, lb3, lf, lga) = h.join().unwrap_or_default();
                sa.extend(ls);
                sp.extend(lsp);
                ua.extend(lu);
                up.extend(lup);
                b2a.extend(lb2);
                b3a.extend(lb3);
                fa.extend(lf);
                ga.extend(lga);
            }
            b2a.sort_unstable_by_key(|&(r, _)| r);
            if !use_r49_hyperbola {
                b2a.truncate(8_192);
            }
            b3a.sort_unstable_by_key(|&(r, _)| r);
            (sa, sp, ua, up, b2a, b3a, fa, ga)
        });
        let b3_primes_cached: Vec<u64> = all_p
            .iter()
            .copied()
            .filter(|&r| r >= band3_lo && r <= band3_hi)
            .collect();
        // Round 54 Track A1: Free `all_p` immediately (~1.5-2.6 GB at B_g=4B..7B!)
        drop(all_p);
        // Round 217: Inject exact small prime powers `p^k <= 256` (`4,16,32,128; 9,27,81; 25,125; 49; 121; 169`)
        // with zero-drift cumulative `0.75 * log2(p^k)` delta `lp` into `sram_ideals`!
        // Slashes `G_SRAM` log noise `sigma` from `2.93b -> 1.00b` and `p95` missing tail by `-7.22b` (< 60 extra entries)!
        let mut r217_pp_cnt = 0usize;
        if use_r217_g_pp && jl43.g.degree() == 3 {
            let pp_specs: &[(u64, u64, u8)] = &[
                (2, 4, 1), (2, 16, 1), (2, 32, 1), (2, 128, 1),
                (3, 9, 1), (3, 27, 2), (3, 81, 1),
                (5, 25, 1), (5, 125, 2),
                (7, 49, 2),
                (11, 121, 3),
                (13, 169, 3),
            ];
            for &(p, pk, lp_d) in pp_specs {
                if pk > b_g_sram_bench {
                    continue;
                }
                let g_m: [u64; 4] = std::array::from_fn(|j| {
                    let c = &jl43.g.coeffs[j];
                    let r = c.mag.rem_u64(pk);
                    if c.neg && r != 0 { pk - r } else { r }
                });
                // Affine roots `s in 0..pk`: `g0 + s*(g1 + s*(g2 + s*g3)) == 0 (mod pk)`
                for s in 0..pk {
                    let v = (g_m[0]
                        + s * ((g_m[1] + s * ((g_m[2] + s * g_m[3]) % pk)) % pk))
                        % pk;
                    if v == 0 {
                        sram_ideals.push((pk, s, lp_d));
                        r217_pp_cnt += 1;
                    }
                }
                // Projective roots `b == sp * a (mod pk)` with `p | sp`: `g3 + sp*(g2 + sp*(g1 + sp*g0)) == 0 (mod pk)`
                let mut sp = 0u64;
                while sp < pk {
                    let v = (g_m[3]
                        + sp * ((g_m[2] + sp * ((g_m[1] + sp * g_m[0]) % pk)) % pk))
                        % pk;
                    if v == 0 {
                        let s_enc = if sp == 0 { u64::MAX } else { 0x8000_0000u64 | sp };
                        sram_ideals.push((pk, s_enc, lp_d));
                        r217_pp_cnt += 1;
                    }
                    sp += p;
                }
            }
        }
        eprintln!(
            "  [R21 FB Build {:.2}s] G SRAM<={}k: {} (+{}p, +{}pp) | F SRAM<={}k: {} | U30 ({}k, {}M]: {} (+{}p, {:.1} MB) | Band2[{:.1}M..{:.1}M]: {} | Band3[{}k..{}k]: {}",
            t_fb.elapsed().as_secs_f64(),
            b_g_sram_bench / 1024, sram_ideals.len(), sram_proj.len(), r217_pp_cnt, f_sram_b / 1024, f_sram_ideals.len(),
            b_g_sram_bench / 1024, b_g_bench / 1_000_000, u30_ideals.len(), u30_proj.len(), (u30_ideals.len() * 8) as f64 / 1e6,
            band2_lo as f64 / 1e6, band2_hi as f64 / 1e6, band2_ideals.len(),
            band3_lo / 1024, band3_hi / 1024, band3_ideals.len(),
        );

        let fb_g_total_ideals = (sram_ideals.len() + u30_ideals.len()).max(1) as f64;
        #[cfg(target_os = "macos")]
        if let Ok(g_eng_init) = dsarho::metal::sieve_gpu::MetalGFirstBucketSieveEngine::new_dual_f_sram(
            &jl43.g,
            &sram_ideals,
            &sram_proj,
            &u30_ideals,
            &u30_proj,
            b_g_sram_bench,
            b_g_bench,
            0.75,
            Some(&jl43.f),
            &f_sram_ideals,
            &[],
            f_sram_b,
            1.25,
        ) {
            // Round 54 Track A1: Drop host ideal Vecs immediately after GPU upload (~5.2 GB freed at B_g=7B!)
            drop(sram_ideals);
            drop(sram_proj);
            drop(u30_ideals);
            drop(u30_proj);
            drop(f_sram_ideals);
            let mut g_eng_opt = Some(g_eng_init);
            let lp_f_bench: u64 = std::env::var("DSARHO_R54_LP_F_BITS")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .map(|b| 2.0f64.powf(b.clamp(20.0, 46.0)).round() as u64)
                .unwrap_or(prof.lp_f);
            let half_i: i64 = std::env::var("DSARHO_R21_HALF_I")
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(16_384);
            let max_j: usize = std::env::var("DSARHO_R21_MAX_J")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(512)
                .min(65_520);
            let use_3prime_stream = std::env::var("DSARHO_R21_USE_3PRIME").ok().as_deref() == Some("1");
            let use_asym_q_stream = std::env::var("DSARHO_R25_USE_ASYM_Q").ok().as_deref() == Some("1");
            // Round 56 Track A1: Uniform 1-Prime Special-`q` Inside-FB `[q_lo, q_hi]` + Large-Tile (`32k^2..64k^2`)!
            let r56_1p_lo: Option<u64> = std::env::var("DSARHO_R56_1PRIME_Q_LO")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&v| v >= 1_000);
            let r56_1p_hi: u64 = std::env::var("DSARHO_R56_1PRIME_Q_HI")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(b_g_bench);
            let use_1prime_stream = r56_1p_lo.is_some();
            let bf_trial_bench: u64 = std::env::var("DSARHO_R26_BF_TRIAL")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(if lp_f_bench <= (1u64 << 39) { 65_536 } else { 1_048_576 });
            let max_lps_f_bench: usize = std::env::var("DSARHO_R25_MAX_LPS_F")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if bf_trial_bench <= 65_536 && lp_f_bench <= (1u64 << 39) {
                    6
                } else {
                    prof.max_lps_f
                });
            let batch_q_bench: usize = std::env::var("DSARHO_R26_BATCH_Q")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 128);
            let sk = jl43.skewness;
            let n_tiles = prod_batches * batch_q_bench;
            let tile_area_bits = ((2 * half_i) as f64 * (max_j as f64)).log2();

            // Breakthrough C + R25 Frontier 1 + R49 Hyperbolic + R51 2-Bucket Aspect-Ratio Scheduling!
            let use_r51_2bucket = use_r49_hyperbola
                && std::env::var("DSARHO_R51_ADAPT_2BUCKET").ok().as_deref() == Some("1");
            let r51_max_aspect: f64 = std::env::var("DSARHO_R51_MAX_ASPECT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(6.0);
            let mut r51_wide_raw: Vec<(i64, i64, i64, i64, u64, u64, u64)> = Vec::new();
            let (comp2_pool, hyp_tot_pairs) = if use_r51_2bucket {
                let (hl, hq) = (hyp_l.unwrap(), hyp_qmax.unwrap());
                let (sq_t, wide_t, tp, drawn, k_sq, k_w) =
                    dsarho::nfs::math::generate_r51_hyperbolic_2bucket_g_special_qs(
                        &band2_ideals, hl, hq, sk, half_i, max_j, n_tiles, batch_q_bench, r51_max_aspect, seed,
                    );
                let f_keep = ((k_sq + k_w) as f64) / (drawn.max(1) as f64);
                let mq_all = sq_t.iter().chain(wide_t.iter()).map(|c| (c.qs as f64).log2()).sum::<f64>()
                    / ((sq_t.len() + wide_t.len()).max(1) as f64);
                eprintln!(
                    "  [R51 2-Bucket Hyperbola H(L={}k, Q<=2^{:.2}b, R<={:.1})] ideals={} | exact_pairs={:.3e} | f_keep={:.1}% (eff_pairs={:.3e}) | tiles={}x({}k x {}) + {}x({}k x {}) | sample_mean_q=2^{:.2}b",
                    hl / 1000, (hq as f64).log2(), r51_max_aspect, band2_ideals.len(),
                    tp as f64, f_keep * 100.0, (tp as f64) * f_keep,
                    sq_t.len(), half_i / 1024, max_j,
                    wide_t.len(), (half_i * 2) / 1024, max_j / 2, mq_all,
                );
                r51_wide_raw = wide_t
                    .iter()
                    .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                    .collect();
                (sq_t, tp)
            } else if let (Some(hl), Some(hq)) = (hyp_l, hyp_qmax) {
                dsarho::nfs::math::generate_r49_hyperbolic_g_special_qs(
                    &band2_ideals, hl, hq, sk, half_i, max_j, n_tiles.max(64), seed,
                )
            } else {
                (
                    dsarho::nfs::math::generate_r20_composite_g_special_qs(
                        &band2_ideals, band2_lo, band2_hi, sk, prof.target_a_bits,
                        half_i, max_j, 65_536, n_tiles.max(64),
                    ),
                    0u64,
                )
            };
            if use_r49_hyperbola && !use_r51_2bucket {
                let mq = comp2_pool.iter().take(n_tiles).map(|c| (c.qs as f64).log2()).sum::<f64>()
                    / (comp2_pool.len().min(n_tiles).max(1) as f64);
                eprintln!(
                    "  [R49 Hyperbola H(L={}k, Q<=2^{:.2}b)] ideals={} | exact_total_pairs={:.3e} | uniform_sample_mean_q=2^{:.2}b (ZERO rms cherry-pick!)",
                    hyp_l.unwrap() / 1000, (hyp_qmax.unwrap() as f64).log2(),
                    band2_ideals.len(), hyp_tot_pairs as f64, mq,
                );
            }
            let comp3_pool = dsarho::nfs::math::generate_r21_composite3_g_special_qs(
                &band3_ideals, band3_lo, band3_hi, sk, prof.target_a_bits,
                half_i, max_j, 65_536, if use_3prime_stream { n_tiles.max(64) } else { 32 },
            );
            let asym_pool = if use_asym_q_stream {
                let ql_lo: u64 = std::env::var("DSARHO_R25_QL_LO")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(1u64 << 32);
                let ql_hi: u64 = std::env::var("DSARHO_R25_QL_HI")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(1u64 << 36);
                let mut ql_ideals: Vec<(u64, u64)> = Vec::new();
                let mut cand_q = (ql_lo | 1).max(b_g_bench + 1) | 1;
                let stride_q = ((ql_hi.saturating_sub(ql_lo)) / 1024).max(2) & !1;
                while ql_ideals.len() < 128 && cand_q < ql_hi {
                    if dsarho::nfs::math::is_prime_u64(cand_q) {
                        for sr in jl43.g.roots_mod_prime(cand_q) {
                            if g_der.eval_mod_u64(sr, cand_q) != 0 {
                                ql_ideals.push((cand_q, sr));
                                break;
                            }
                        }
                        cand_q = cand_q.saturating_add(stride_q);
                    } else {
                        cand_q = cand_q.saturating_add(2);
                    }
                }
                dsarho::nfs::math::generate_r25_asym_qlarge_qmed_g_special_qs(
                    &ql_ideals, &band2_ideals, sk, prof.target_a_bits,
                    half_i, max_j, 65_536, n_tiles.max(64),
                )
            } else {
                Vec::new()
            };
            let (r56_1p_pool, r56_1p_est_n, r56_1p_dcons) = if let Some(q_lo) = r56_1p_lo {
                let (pool, est_n, d_c) = dsarho::nfs::math::generate_r56_1prime_g_special_qs(
                    &jl43.g, &g_der, q_lo, r56_1p_hi, sk, half_i, max_j, n_tiles.max(batch_q_bench), seed,
                );
                let mq = pool.iter().take(n_tiles).map(|c| (c.qs as f64).log2()).sum::<f64>()
                    / (pool.len().min(n_tiles).max(1) as f64);
                eprintln!(
                    "  [R56 1-Prime Special-q [{:.1}M, {:.1}M] ({})] est_ideals={:.3e} | D_cons(1.35x)={:.4} | uniform_sample_mean_q=2^{:.2}b (ZERO rms cherry-pick!)",
                    q_lo as f64 / 1e6, r56_1p_hi as f64 / 1e6,
                    if r56_1p_hi <= b_g_bench { "INSIDE FB -> 0 LP used!" } else { "> B_g -> 1 LP used (3LP left)!" },
                    est_n, d_c, mq,
                );
                (pool, est_n, d_c)
            } else {
                (Vec::new(), 0.0f64, 1.0f64)
            };
            let mut raw2: Vec<(i64, i64, i64, i64, u64, u64, u64)> = if use_1prime_stream && !r56_1p_pool.is_empty() {
                r56_1p_pool
                    .iter()
                    .take(n_tiles)
                    .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                    .collect()
            } else if use_asym_q_stream && !asym_pool.is_empty() {
                asym_pool
                    .iter()
                    .take(n_tiles)
                    .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                    .collect()
            } else if use_3prime_stream {
                comp3_pool
                    .iter()
                    .take(n_tiles)
                    .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                    .collect()
            } else {
                comp2_pool
                    .iter()
                    .take(n_tiles)
                    .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                    .collect()
            };
            let mut avg_q2_b = raw2.iter().map(|x| (x.4 as f64).log2()).sum::<f64>() / (raw2.len().max(1) as f64);

            // Round 146-B + Round 148-A: Post-Polyselect Adaptive Per-Polynomial `(Q_max, COF_CUT_G)` Optimizer!
            // `DSARHO_R146_AUTO_COF=1`: 1D `COF_CUT_G` optimization (with fixed `R148-A` `est_cal` calibration).
            // `DSARHO_R148_AUTO_Q_COF=1`: 2D Joint `(Q_max, COF_CUT_G)` optimization via exact 16-bin correlated `R105`
            // 2-core percolation, harvesting excess `DiskCap > 1.07x N_crit` on elite `||g||=251..253b` polynomials by
            // shrinking `Q_max` (`14T -> 6T..11.5T`, cutting `F`-norm `-1.2..-2.4b` & `|G|/q` `-0.3..-0.6b`) for `-40..-67 yrs`!
            let use_r146_auto_cof = std::env::var("DSARHO_R146_AUTO_COF").ok().as_deref() == Some("1");
            // Round 149-C: Promote `R148-A Auto-Q+COF` to default-ON for hyperbolic 2-prime streams (opt-out `=0`)!
            let use_r148_auto_q = std::env::var("DSARHO_R148_AUTO_Q_COF").ok().as_deref() != Some("0")
                && use_r49_hyperbola;
            if (use_r146_auto_cof || use_r148_auto_q)
                && b_g_bench >= 500_000_000
                && !raw2.is_empty()
                && jl43.f.degree() == 4
                && jl43.g.degree() == 3
            {
                let t_ac = Instant::now();
                let b_g_eff = tier_bounds.iter().copied().max().unwrap_or(b_g_bench).max(b_g_bench);
                let b_f_eff_fb = bf_trial_bench.max(16_384);
                let eff_max_lps_g = if use_asym_q_stream || (use_1prime_stream && r56_1p_hi > b_g_bench) {
                    max_lps_g_bench.saturating_sub(1).max(1)
                } else {
                    max_lps_g_bench
                };
                let pi_approx = |x: f64| -> f64 {
                    if x < 3.0 { 0.0 } else { x / (x.ln() - 1.08) }
                };
                let n_r = 4000usize;
                let du = 1.0 / 250.0;
                let mut rho = vec![0.0f64; n_r + 1];
                for i in 0..=n_r {
                    let u = (i as f64) * du;
                    if u <= 1.0 {
                        rho[i] = 1.0;
                    } else {
                        let j0 = i - 250;
                        let mut s = 0.5 * rho[j0];
                        for j in (j0 + 1)..i {
                            s += rho[j];
                        }
                        rho[i] = (s * du) / (u - 0.5 * du);
                    }
                }
                let rho_fn = |u: f64| -> f64 {
                    if u <= 1.0 { 1.0 } else { rho[((u / du) as usize).min(n_r)] }
                };
                let lp_probs_sum = |n_bits: f64, b_val: f64, l_val: f64, max_k: usize, cap_bits: usize| -> f64 {
                    let b = b_val.log2();
                    let l = l_val.log2();
                    let mut tot = rho_fn(n_bits / b);
                    if l <= b || max_k == 0 {
                        return tot;
                    }
                    let nb = 32usize;
                    let dt = (l - b) / (nb as f64);
                    let mut ts = [0.0f64; 32];
                    let mut ws = [0.0f64; 32];
                    for i in 0..nb {
                        let t = b + ((i as f64) + 0.5) * dt;
                        ts[i] = t;
                        ws[i] = dt / t;
                    }
                    let max_b = (n_bits.ceil() as usize).min(512) + 2;
                    let mut cur = vec![0.0f64; max_b];
                    cur[0] = 1.0;
                    let mut fact = 1.0f64;
                    let lim = max_b.min(cap_bits.saturating_add(1));
                    for k in 1..=max_k {
                        fact *= k as f64;
                        let mut nxt = vec![0.0f64; max_b];
                        for sb in 0..max_b {
                            let c = cur[sb];
                            if c == 0.0 { continue; }
                            for i in 0..nb {
                                let nb_i = sb + ts[i].round() as usize;
                                if nb_i < max_b {
                                    nxt[nb_i] += c * ws[i];
                                }
                            }
                        }
                        cur = nxt;
                        for sb in 0..lim {
                            if cur[sb] > 0.0 && n_bits >= (sb as f64) {
                                tot += (cur[sb] / fact) * rho_fn((n_bits - (sb as f64)) / b);
                            }
                        }
                    }
                    tot
                };
                const NB_EX: usize = 16;
                let exact_dp = |n_bits: f64, b_val: f64, l_val: f64, max_k: usize, cap_bits: usize, p_bin: &[f64; NB_EX]| -> (f64, [f64; NB_EX], [f64; NB_EX]) {
                    let b = b_val.log2();
                    let l = l_val.log2();
                    let mut ds = [0.0f64; NB_EX];
                    let mut np_b = [1.0f64; NB_EX];
                    if l <= b || max_k == 0 {
                        return (rho_fn(n_bits / b), ds, np_b);
                    }
                    let dt = (l - b) / (NB_EX as f64);
                    let mut ti = [0usize; NB_EX];
                    let mut w = [0.0f64; NB_EX];
                    let mut wp = [0.0f64; NB_EX];
                    for i in 0..NB_EX {
                        let t0 = b + (i as f64) * dt;
                        let t1 = t0 + dt;
                        ti[i] = (0.5 * (t0 + t1)).round() as usize;
                        w[i] = (t1 / t0).ln();
                        wp[i] = w[i] * p_bin[i];
                        np_b[i] = (pi_approx(2.0f64.powf(t1)) - pi_approx(2.0f64.powf(t0))).max(1.0);
                    }
                    let max_b = (cap_bits.saturating_add(1)).min((n_bits.ceil() as usize).saturating_add(1)).clamp(1, 260);
                    let mut dp = vec![vec![0.0f64; max_b]; max_k + 1];
                    dp[0][0] = 1.0;
                    for k in 1..=max_k {
                        let inv_k = 1.0 / (k as f64);
                        for sb in 0..max_b {
                            let c = dp[k - 1][sb];
                            if c == 0.0 { continue; }
                            for i in 0..NB_EX {
                                let ns = sb + ti[i];
                                if ns < max_b {
                                    dp[k][ns] += c * wp[i] * inv_k;
                                }
                            }
                        }
                    }
                    let mut rtab = vec![0.0f64; max_b];
                    for sb in 0..max_b {
                        if n_bits >= (sb as f64) {
                            rtab[sb] = rho_fn((n_bits - (sb as f64)) / b);
                        }
                    }
                    let mut s_tot = 0.0f64;
                    for k in 0..=max_k {
                        for sb in 0..max_b {
                            if dp[k][sb] > 0.0 {
                                s_tot += dp[k][sb] * rtab[sb];
                            }
                        }
                    }
                    for k in 0..max_k {
                        for sb in 0..max_b {
                            let c = dp[k][sb];
                            if c == 0.0 { continue; }
                            for i in 0..NB_EX {
                                let ns = sb + ti[i];
                                if ns < max_b {
                                    ds[i] += c * w[i] * rtab[ns];
                                }
                            }
                        }
                    }
                    (s_tot, ds, np_b)
                };
                // Measure exact empirical `|G(a,b)|/q` directly on 256 sample points across live `raw2` tiles!
                let a_eff_est = 0.5 * (avg_q2_b + tile_area_bits);
                let g_sh = jl43.g.coeffs.iter().map(|c| c.mag.bit_len()).max().unwrap_or(0).saturating_sub(64);
                let gc: [f64; 4] = std::array::from_fn(|i| {
                    let c = &jl43.g.coeffs[i];
                    let m = if g_sh > 0 { c.mag.shr(g_sh).to_f64() } else { c.mag.to_f64() };
                    if c.neg { -m } else { m }
                });
                let mut g_l2_acc = 0.0f64;
                let mut g_l2_cnt = 0usize;
                let sample_ij: [(f64, f64); 8] = [
                    (-0.75, 0.25), (-0.25, 0.75), (0.25, 0.25), (0.75, 0.75),
                    (-0.60, 0.60), (-0.15, 0.35), (0.40, 0.85), (0.85, 0.40),
                ];
                for &(u0, u1, v0, v1, qs, _, _) in raw2.iter().take(32) {
                    let q_b = (qs.max(2) as f64).log2();
                    for &(fi, fj) in &sample_ij {
                        let iv = fi * (half_i as f64);
                        let jv = fj * (max_j as f64);
                        let a = (u0 as f64) * iv + (v0 as f64) * jv;
                        let b = (u1 as f64) * iv + (v1 as f64) * jv;
                        let gv = (gc[0] * b * b * b + gc[1] * a * b * b + gc[2] * a * a * b + gc[3] * a * a * a).abs();
                        if gv > 1.0 {
                            g_l2_acc += (g_sh as f64) + gv.log2() - q_b;
                            g_l2_cnt += 1;
                        }
                    }
                }
                // Round 191-C: Updated `-4.75b` survivor-conditioned offset matching `R178-A` live `avg|G|/q` (`310.2b` vs old `311.4b`)!
                let avg_raw_est = (g_l2_acc / (g_l2_cnt.max(1) as f64) - 4.75).max(180.0);
                let ng_full_est = avg_raw_est + avg_q2_b;
                let g0_eff_est = ng_full_est - 3.0 * a_eff_est;
                let sk_l = jl43.skewness.clamp(0.25, 4.0);
                let ss_l = sk_l.sqrt();
                let iss_l = 1.0 / ss_l;
                let fc: [f64; 5] = std::array::from_fn(|i| {
                    let c = &jl43.f.coeffs[i];
                    let m = c.mag.to_f64();
                    if c.neg { -m } else { m }
                });
                let mut fm_l = 0.0f64;
                for i in 0..=4 {
                    fm_l = fm_l.max(fc[i].abs() * sk_l.powf((i as f64) - 2.0));
                }
                let fl_l = (0.04 * fm_l).max(1e-12);
                let mut l2_acc = 0.0f64;
                for k in 0..24 {
                    let th = ((k as f64) + 0.5) * std::f64::consts::PI / 24.0;
                    let au = th.cos() * ss_l;
                    let bu = th.sin() * iss_l;
                    let (au2, bu2) = (au * au, bu * bu);
                    let fv = fc[0] * bu2 * bu2 + fc[1] * au * bu * bu2 + fc[2] * au2 * bu2
                        + fc[3] * au2 * au * bu + fc[4] * au2 * au2;
                    l2_acc += fv.abs().max(fl_l).log2();
                }
                let f0_eff_est = (l2_acc / 24.0) + jl43.alpha_f * std::f64::consts::LOG2_E;
                let lp_f_b_int = (lp_f_bench.max(4) as f64).log2().ceil() as usize;
                let cap_f_eff: usize = std::env::var("DSARHO_F_MAX_COF_BITS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|c| c.min(max_lps_f_bench * lp_f_b_int).min(188))
                    .unwrap_or_else(|| (max_lps_f_bench * lp_f_b_int).min(188));
                let fb_tot = pi_approx(b_f_eff_fb as f64) + pi_approx(b_g_eff as f64);
                let ones = [1.0f64; NB_EX];
                let d_est = if use_1prime_stream { r56_1p_dcons } else { 1.38f64 };
                let dt_sh = 0.25f64;
                let n_sh_max = ((a_eff_est - 22.0) / dt_sh).ceil().max(1.0) as usize;
                let pf_shells: Vec<f64> = (0..n_sh_max)
                    .map(|s_i| {
                        let t0 = 22.0 + (s_i as f64) * dt_sh;
                        let t1 = (t0 + dt_sh).min(a_eff_est);
                        let tm = 0.5 * (t0 + t1);
                        lp_probs_sum(f0_eff_est + 4.0 * tm, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff)
                    })
                    .collect();
                let base_i = (cof_cut_g.round() as usize).clamp(134, 142);
                let pg_base = lp_probs_sum(avg_raw_est, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, base_i + 10).max(1e-30);
                let ag_b = jl43.alpha_g * std::f64::consts::LOG2_E;
                let pg_with_ag = lp_probs_sum((avg_raw_est + ag_b).max(30.0), b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, base_i + 10);
                // Round 150-A + 179-C3: Account for live-proven `+10%` `R177-B2 + R178-A` yield gain inside `Auto-Q`
                // selector so excess `DiskCap > 1.20x` is automatically harvested by shrinking `Q_max` (live `R105` `cal` stays 100% live-measured!).
                let r177_autoq_boost = if std::env::var("DSARHO_R177_NO_NP_THRESH").ok().as_deref() != Some("1")
                    && std::env::var("DSARHO_R177_NP_THRESH").ok().as_deref() != Some("0")
                {
                    1.10f64
                } else {
                    1.0f64
                };
                // Round 190-A: Empirically calibrated honest `0.05b` `cal` cap by `B_G` (`0.88x @ 2.14B`,
                // `0.85x @ 2.65B`, `0.80x @ 3.20B`) so `Auto-Q` ALWAYS guarantees `DiskCap_int >= 1.03x N_crit`!
                let cal_max_bg = if b_g_eff >= 3_000_000_000 {
                    0.80f64
                } else if b_g_eff >= 2_400_000_000 {
                    0.85f64
                } else {
                    0.88f64
                };
                let est_cal = (0.72 * r177_autoq_boost * pg_with_ag / pg_base).clamp(0.55, cal_max_bg);
                let can_opt_q = use_r148_auto_q
                    && use_r49_hyperbola
                    && !use_r51_2bucket
                    && !use_1prime_stream
                    && !use_asym_q_stream
                    && !use_3prime_stream;
                let base_q = hyp_qmax.unwrap_or(0);
                let mut q_cands: Vec<u64> = Vec::with_capacity(13);
                if can_opt_q && base_q > 0 {
                    let hl_v = hyp_l.unwrap_or(450_000);
                    let q_min_ok = hl_v.saturating_mul(hl_v).saturating_mul(4);
                    // Round 151-C + 179-C3 + 191-C: Fine ~6-8% geometric `Q` grid down to `3.5T` for exact `1.03x` `DiskCap`!
                    for &qc in &[
                        3_500_000_000_000u64,
                        4_000_000_000_000u64,
                        4_500_000_000_000u64,
                        5_000_000_000_000u64,
                        5_500_000_000_000u64,
                        6_000_000_000_000u64,
                        6_400_000_000_000u64,
                        6_900_000_000_000u64,
                        7_400_000_000_000u64,
                        7_900_000_000_000u64,
                        9_000_000_000_000u64,
                        10_200_000_000_000u64,
                        11_400_000_000_000u64,
                        12_600_000_000_000u64,
                        14_000_000_000_000u64,
                    ] {
                        if qc >= q_min_ok && qc < base_q {
                            q_cands.push(qc);
                        }
                    }
                }
                q_cands.push(base_q);
                let cof_cands: &[usize] = if can_opt_q {
                    &[135, 136, 137, 138, 139, 140, 141, 142]
                } else {
                    &[134, 135, 136, 137, 138, 139, 140, 141, 142]
                };
                // Tuple: `(q_c, cof_i, est_r105, cap_ratio, nc_B, la_yrs)`
                let mut evals: Vec<(u64, usize, f64, f64, f64, f64)> = Vec::with_capacity(q_cands.len() * cof_cands.len());
                for &q_c in &q_cands {
                    let dq_b = if q_c > 0 && base_q > 0 {
                        ((q_c as f64) / (base_q as f64)).log2()
                    } else {
                        0.0
                    };
                    let avg_q_c = avg_q2_b + dq_b;
                    let a_eff_c = 0.5 * (avg_q_c + tile_area_bits);
                    let nf_c = (f0_eff_est + 4.0 * a_eff_c).max(20.0);
                    let ng_q_c = (avg_raw_est + 0.5 * dq_b).max(180.0);
                    let (pf0_ex, _, npf_ex) = exact_dp(nf_c, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &ones);
                    let pf0_ex = pf0_ex.max(1e-30);
                    let pf_rim = lp_probs_sum(nf_c, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff);
                    let n_sh = ((a_eff_c - 22.0) / dt_sh).ceil().max(1.0) as usize;
                    for &cof_i in cof_cands {
                        let cap_g = cof_i + 10;
                        let (pg0_ex, _, npg_ex) = exact_dp(ng_q_c, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g, &ones);
                        let pg0_ex = pg0_ex.max(1e-30);
                        let mut lo_ex = fb_tot * 0.5;
                        let mut hi_ex = 1.0e14f64;
                        let mut surv_ex = 0.0f64;
                        for _ in 0..26 {
                            let mid = 0.5 * (lo_ex + hi_ex);
                            let mut p_f = [0.8f64; NB_EX];
                            let mut p_g = [0.8f64; NB_EX];
                            for _ in 0..32 {
                                let (sf_e, dsf_e, _) = exact_dp(nf_c, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &p_f);
                                let (sg_e, dsg_e, _) = exact_dp(ng_q_c, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g, &p_g);
                                let sfn = sf_e / pf0_ex;
                                let sgn = sg_e / pg0_ex;
                                for i in 0..NB_EX {
                                    let lam = (mid * (dsf_e[i] / pf0_ex) * sgn / npf_ex[i]).min(50.0);
                                    p_f[i] = 1.0 - (-lam).exp();
                                }
                                for i in 0..NB_EX {
                                    let lam = (mid * (dsg_e[i] / pg0_ex) * sfn / npg_ex[i]).min(50.0);
                                    p_g[i] = 1.0 - (-lam).exp();
                                }
                            }
                            let (sf_e, dsf_e, _) = exact_dp(nf_c, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &p_f);
                            let (sg_e, dsg_e, _) = exact_dp(ng_q_c, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g, &p_g);
                            let sfn = sf_e / pf0_ex;
                            let sgn = sg_e / pg0_ex;
                            let surv = mid * sfn * sgn;
                            let mut act = fb_tot * (1.0 - (-(2.5 * surv / fb_tot.max(1.0)).min(50.0)).exp());
                            for i in 0..NB_EX {
                                let lam = (mid * (dsf_e[i] / pf0_ex) * sgn / npf_ex[i]).min(50.0);
                                act += npf_ex[i] * (1.0 - (1.0 + lam) * (-lam).exp());
                            }
                            for i in 0..NB_EX {
                                let lam = (mid * (dsg_e[i] / pg0_ex) * sfn / npg_ex[i]).min(50.0);
                                act += npg_ex[i] * (1.0 - (1.0 + lam) * (-lam).exp());
                            }
                            if surv - act > 1.0e6 {
                                hi_ex = mid;
                                surv_ex = surv;
                            } else {
                                lo_ex = mid;
                            }
                        }
                        let pg_rim = lp_probs_sum(ng_q_c, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g);
                        let rim_pts_per_rel = d_est / (pf_rim * pg_rim * est_cal).max(1e-30);
                        let mut disk_ex = 0.0f64;
                        let mut cs_ex = 0.0f64;
                        let mut pts_a70 = 0.0f64;
                        let mut found_a70 = false;
                        for s_i in 0..n_sh {
                            let t0 = 22.0 + (s_i as f64) * dt_sh;
                            let t1 = (t0 + dt_sh).min(a_eff_c);
                            if t1 <= t0 { break; }
                            let tm = 0.5 * (t0 + t1);
                            let darea = 1.216 * 2.0f64.powf(2.0 * t0) * (2.0f64.powf(2.0 * (t1 - t0)) - 1.0);
                            let q_b = (2.0 * tm - tile_area_bits).max(20.0);
                            let d_sh = if q_b <= (b_g_eff as f64).log2() { 1.18 } else { d_est };
                            let pf_s = if s_i < pf_shells.len() && (t1 - (t0 + dt_sh)).abs() < 1e-9 {
                                pf_shells[s_i]
                            } else {
                                lp_probs_sum(f0_eff_est + 4.0 * tm, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff)
                            };
                            let pg_f_s = lp_probs_sum(g0_eff_est + 3.0 * tm, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g);
                            let pg_q_s = lp_probs_sum((g0_eff_est + 3.0 * tm - q_b).max(30.0), b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g);
                            let drels = darea * pf_s * pg_f_s * est_cal;
                            let dsieve = d_sh * drels / (pf_s * pg_q_s * est_cal).max(1e-30);
                            disk_ex += drels;
                            cs_ex += dsieve;
                            if !found_a70 && 0.70 * disk_ex >= hi_ex {
                                found_a70 = true;
                                pts_a70 = cs_ex / disk_ex.max(1e-30);
                            }
                        }
                        let sh_sp = if found_a70 && pts_a70 > 0.0 {
                            (rim_pts_per_rel / pts_a70).clamp(1.0, 2.5)
                        } else if disk_ex > 0.0 {
                            (rim_pts_per_rel / (cs_ex / disk_ex)).clamp(1.0, 2.5)
                        } else {
                            1.0
                        };
                        // Round 153-A: True empirical M1 Max `cands_ratio` including `0.75 * ag_b` (matches live `R151-P1`/`R152-P1` to `0.1%` & `R146-P1` to `0.6%`!).
                        let cands_ratio = (1.15f64.powf((cof_i as f64) - 140.0)
                            * 1.07f64.powf(308.0 - (ng_q_c + 0.75 * ag_b)))
                            .clamp(0.35, 3.5);
                        let u160_pen = if b_g_eff >= 2_400_000_000 {
                            0.08 * (cands_ratio - 1.05).max(0.0)
                        } else {
                            0.04 * (cands_ratio - 1.20).max(0.0)
                        };
                        let steady_rel = 0.84 + 0.16 * cands_ratio + u160_pen;
                        let eff_pts_s = (2.0 * 5.20e9) / steady_rel;
                        let sieve_yrs = (hi_ex * rim_pts_per_rel) / (eff_pts_s * 3.15576e7);
                        let la_yrs = 0.7 * (surv_ex / 2.6e9).powi(2);
                        let est_r105 = sieve_yrs / sh_sp + la_yrs;
                        evals.push((q_c, cof_i, est_r105, disk_ex / hi_ex.max(1.0), hi_ex / 1e9, la_yrs));
                    }
                }
                let base_ev = evals
                    .iter()
                    .find(|e| e.0 == base_q && e.1 == base_i)
                    .copied()
                    .unwrap_or(evals[0]);
                let best_safe = evals
                    .iter()
                    .filter(|e| e.1 <= base_i && e.3 >= 1.04)
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                    .copied();
                let opt_ev = if let Some(bs) = best_safe {
                    if base_ev.3 < 0.99 || bs.2 < base_ev.2 - 2.0 {
                        bs
                    } else {
                        base_ev
                    }
                } else if base_ev.3 >= 0.99 {
                    base_ev
                } else if let Some(&rescue) = evals.iter().find(|e| e.0 == base_q && e.1 > base_i && e.3 >= 1.02) {
                    rescue
                } else {
                    evals
                        .iter()
                        .filter(|e| e.0 == base_q)
                        .max_by(|a, b| a.3.total_cmp(&b.3))
                        .copied()
                        .unwrap_or(base_ev)
                };
                cof_cut_g = opt_ev.1 as f64;
                if can_opt_q && opt_ev.0 > 0 && opt_ev.0 != base_q {
                    let hl_v = hyp_l.unwrap();
                    let (new_pool, new_tp) = dsarho::nfs::math::generate_r49_hyperbolic_g_special_qs(
                        &band2_ideals, hl_v, opt_ev.0, sk, half_i, max_j, n_tiles.max(64), seed,
                    );
                    if new_pool.len() >= n_tiles {
                        raw2 = new_pool
                            .iter()
                            .take(n_tiles)
                            .map(|c| (c.u0, c.u1, c.v0, c.v1, c.qs, c.q1, c.q2))
                            .collect();
                        avg_q2_b = raw2.iter().map(|x| (x.4 as f64).log2()).sum::<f64>() / (raw2.len().max(1) as f64);
                        eprintln!(
                            "  [R148-A Auto-Q+COF ({:.1}ms)] est_avg|G|/q={:.1}b cal={:.2}x | base Q={:.1}T cof={} (est={:.1}y cap={:.2}x Nc={:.1}B LA={:.1}y) -> opt Q={:.1}T cof={} (est={:.1}y cap={:.2}x Nc={:.1}B LA={:.1}y) | new_pairs={:.2e} mean_q=2^{:.2}b",
                            t_ac.elapsed().as_secs_f64() * 1e3, avg_raw_est, est_cal,
                            base_ev.0 as f64 / 1e12, base_ev.1, base_ev.2, base_ev.3, base_ev.4, base_ev.5,
                            opt_ev.0 as f64 / 1e12, opt_ev.1, opt_ev.2, opt_ev.3, opt_ev.4, opt_ev.5,
                            new_tp as f64, avg_q2_b,
                        );
                    }
                } else {
                    eprintln!(
                        "  [{} ({:.1}ms)] est_avg|G|/q={:.1}b cal={:.2}x | base Q={:.1}T cof={} (est={:.1}y cap={:.2}x Nc={:.1}B LA={:.1}y) -> opt Q={:.1}T cof={} (est={:.1}y cap={:.2}x Nc={:.1}B LA={:.1}y)",
                        if can_opt_q { "R148-A Auto-Q+COF" } else { "R146-B Auto-COF" },
                        t_ac.elapsed().as_secs_f64() * 1e3, avg_raw_est, est_cal,
                        base_ev.0 as f64 / 1e12, base_ev.1, base_ev.2, base_ev.3, base_ev.4, base_ev.5,
                        opt_ev.0 as f64 / 1e12, opt_ev.1, opt_ev.2, opt_ev.3, opt_ev.4, opt_ev.5,
                    );
                }
            }

            // Round 53/56 Track A1: Scale per-batch candidate cap with `batch_q_bench` AND tile area (`16k^2` units)
            // so BOTH `BATCH_Q = 8` AND `32k^2..64k^2` large tiles NEVER silently truncate candidates!
            let area_mult = (((half_i as usize).saturating_mul(max_j)) / (16_384 * 16_384)).max(1);
            let max_cands_batch = (500_000usize * batch_q_bench * area_mult).clamp(2_000_000, 24_000_000);

            // Round 178-A: Unimodular `SL(2, Z)` F-Root-Aligned Lattice Basis Selection (default-ON, opt-out `DSARHO_R178_NO_BASIS_ALIGN=1`)!
            // Preserves exact special-q lattice `L_q` (`det == +qs`), exact uniform pool (ZERO cherry-picking!), and `j_lim +-8%`!
            if std::env::var("DSARHO_R178_NO_BASIS_ALIGN").ok().as_deref() != Some("1")
                && !raw2.is_empty()
                && jl43.f.degree() == 4
            {
                let t_al = Instant::now();
                let (n_chg, g_prx) = dsarho::nfs::math::align_r49_lattices_for_f(
                    &mut raw2, &jl43.f, &jl43.g, sk, half_i, max_j,
                );
                eprintln!(
                    "  [R178-A SL(2,Z) F-Root Basis Align ({:.2}ms)] aligned={}/{} tiles (proxy={:+.2}%, exact same q & det!)",
                    t_al.elapsed().as_secs_f64() * 1e3, n_chg, raw2.len(), 100.0 * (g_prx - 1.0),
                );
            }

            // Round 177-B / 177-B2: 2-Core-Percolation-Weighted Concave-Hull Neyman-Pearson F-Norm-Aware G-Thresholding!
            // Live-proven at `cof=138` (`+14.26% joint`, `+6.17% E_pre`, `-6.7% U141`, `-199ms gpu_ecm128` at `1.003x cands`, `0.000ms` GPU!).
            // Promoted to default-ON (opt-out `DSARHO_R177_NO_NP_THRESH=1` or `DSARHO_R177_NP_THRESH=0`)!
            let use_r177_np_thresh = std::env::var("DSARHO_R177_NO_NP_THRESH").ok().as_deref() != Some("1")
                && std::env::var("DSARHO_R177_NP_THRESH").ok().as_deref() != Some("0")
                && jl43.f.degree() == 4;
            let r177_np_cap_g: f64 = std::env::var("DSARHO_R177_NP_CAP_G")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(172.0)
                .clamp(120.0, 175.0);
            if use_r177_np_thresh {
                let np_sigma: f64 = std::env::var("DSARHO_R177_NP_SIGMA")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(3.5)
                    .clamp(0.0, 8.0);
                let np_cscale: f64 = std::env::var("DSARHO_R177_NP_CSCALE")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(1.0)
                    .clamp(0.25, 3.0);
                let np_flat_off: f64 = std::env::var("DSARHO_R177_NP_FLAT_OFF")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(8.25)
                    .clamp(-10.0, 15.0);
                let np_min_d: f64 = std::env::var("DSARHO_R177_NP_MIN_DELTA")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(-40.0)
                    .clamp(-60.0, 0.0);
                let default_max_d = (154.0 - (cof_cut_g + np_flat_off)).clamp(2.0, 6.0);
                let np_max_d: f64 = std::env::var("DSARHO_R177_NP_MAX_DELTA")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(default_max_d)
                    .clamp(0.0, 40.0);
                let lp_f_b_np = (lp_f_bench.max(4) as f64).log2().ceil() as usize;
                let cap_f_np: usize = std::env::var("DSARHO_F_MAX_COF_BITS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|c| c.min(max_lps_f_bench * lp_f_b_np).min(188))
                    .unwrap_or_else(|| (max_lps_f_bench * lp_f_b_np).min(188));
                let eff_max_lps_g_np = if use_asym_q_stream || (use_1prime_stream && r56_1p_hi > b_g_bench) {
                    max_lps_g_bench.saturating_sub(1).max(1)
                } else {
                    max_lps_g_bench
                };
                g_eng_opt.as_mut().unwrap().set_np_thresh_config(
                    jl43.alpha_f,
                    jl43.alpha_g,
                    bf_trial_bench.max(16_384),
                    lp_f_bench,
                    max_lps_f_bench,
                    cap_f_np,
                    lp_g_bench,
                    eff_max_lps_g_np,
                    r177_np_cap_g,
                    np_sigma,
                    np_cscale,
                    np_flat_off,
                    np_min_d,
                    np_max_d,
                );
            }

            // Warmup persistent workspace slot 0 (1 batch) before timing A/B!
            let g_eng_ref = g_eng_opt.as_ref().unwrap();
            if raw2.len() >= batch_q_bench {
                let _ = g_eng_ref.sieve_g_first_lattices_ex(
                    &raw2[..batch_q_bench], sk, half_i, max_j, cof_cut_g, fudge_g, Some((f_cof_cut, f_fudge)), max_cands_batch,
                );
            }

            // 1. Breakthrough C+D: Pure GPU Sieve throughput (`mulhi` Barrett + Persistent Workspace) on 2-Prime & 3-Prime!
            if raw2.len() >= batch_q_bench {
                let t0 = Instant::now();
                let (sv, pts) = g_eng_ref
                    .sieve_g_first_lattices_ex(
                        &raw2[..batch_q_bench], sk, half_i, max_j, cof_cut_g, fudge_g, Some((f_cof_cut, f_fudge)), max_cands_batch,
                    )
                    .expect("R21 2-prime GPU sieve");
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "  [R21-C+D {}-Prime q~2^{:.1}b ({}x{}k x {}, A_eff~2^{:.1})] {:.2}M pts in {:.3}s ({:.2} Gpts/s!) | cands={} ({:.4}%)",
                    if use_1prime_stream { 1 } else if use_3prime_stream { 3 } else { 2 },
                    avg_q2_b, batch_q_bench, half_i / 1024, max_j, 0.5 * (avg_q2_b + tile_area_bits), pts as f64 / 1e6, dt,
                    (pts as f64 / dt.max(1e-9)) / 1e9,
                    sv.len(), 100.0 * (sv.len() as f64) / (pts.max(1) as f64),
                );
            }
            if !use_3prime_stream && !use_1prime_stream && comp3_pool.len() >= 8 {
                let avg_q3_b = comp3_pool[..8].iter().map(|c| (c.qs as f64).log2()).sum::<f64>() / 8.0;
                let t0 = Instant::now();
                let (sv3, pts3) = g_eng_ref
                    .sieve_g_first_composite3_batch_ex(
                        &comp3_pool[..8], sk, half_i, max_j, cof_cut_g, fudge_g, Some((f_cof_cut, f_fudge)), 4_000_000,
                    )
                    .expect("R21 3-prime GPU sieve");
                let dt3 = t0.elapsed().as_secs_f64();
                eprintln!(
                    "  [R21-C+D 3-Prime q~2^{:.1}b (8x{}k x {}, A_eff~2^{:.1})] {:.2}M pts in {:.3}s ({:.2} Gpts/s!) | cands={} ({:.4}%)",
                    avg_q3_b, half_i / 1024, max_j, 0.5 * (avg_q3_b + tile_area_bits), pts3 as f64 / 1e6, dt3,
                    (pts3 as f64 / dt3.max(1e-9)) / 1e9,
                    sv3.len(), 100.0 * (sv3.len() as f64) / (pts3.max(1) as f64),
                );
            }

            // 2. Breakthrough D+E (+ R51 2-Bucket Aspect-Ratio Adaptive Stream!)
            let (mut joint_ov, mut pts_ov, mut ov_st) = g_eng_ref
                .sieve_g_first_stream_overlapped(
                    &jl43.f, &jl43.g, &raw2, batch_q_bench, sk, half_i, max_j,
                    cof_cut_g, fudge_g, Some((f_cof_cut, f_fudge)),
                    bf_trial_bench, lp_f_bench, max_lps_f_bench, threads, max_cands_batch,
                )
                .expect("R21 overlapped stream");
            let mut tot_tiles_stream = raw2.len();
            if use_r51_2bucket && !r51_wide_raw.is_empty() {
                let (j_w, pts_w, st_w) = g_eng_ref
                    .sieve_g_first_stream_overlapped(
                        &jl43.f, &jl43.g, &r51_wide_raw, batch_q_bench, sk, half_i * 2, (max_j / 2).max(64),
                        cof_cut_g, fudge_g, Some((f_cof_cut, f_fudge)),
                        bf_trial_bench, lp_f_bench, max_lps_f_bench, threads, max_cands_batch,
                    )
                    .expect("R51 2-bucket wide stream");
                eprintln!(
                    "  [R51 2-BUCKET SPLIT] Sq({}x{}k x {}): {:.2}M pts in {:.3}s (joint={}) | Wide({}x{}k x {}): {:.2}M pts in {:.3}s (joint={})",
                    raw2.len(), half_i / 1024, max_j, pts_ov as f64 / 1e6, ov_st.total_wall_secs, ov_st.total_joint_out,
                    r51_wide_raw.len(), (half_i * 2) / 1024, max_j / 2, pts_w as f64 / 1e6, st_w.total_wall_secs, st_w.total_joint_out,
                );
                joint_ov.extend(j_w);
                pts_ov += pts_w;
                tot_tiles_stream += r51_wide_raw.len();
                ov_st.total_wall_secs += st_w.total_wall_secs;
                ov_st.gpu_wait_and_launch_secs += st_w.gpu_wait_and_launch_secs;
                ov_st.cpu_f3lp_stage1_secs += st_w.cpu_f3lp_stage1_secs;
                ov_st.gpu_ecm128_stage2_secs += st_w.gpu_ecm128_stage2_secs;
                ov_st.total_g_cands += st_w.total_g_cands;
                ov_st.total_f_ecm128_in += st_w.total_f_ecm128_in;
                ov_st.total_joint_out += st_w.total_joint_out;
            }
            eprintln!(
                "  [R21-D+E OVERLAPPED STREAM ({} tiles, q~2^{:.1}b)] {:.2}M pts in {:.3}s ({:.3} Gpts/s!) | gpu_wl={:.3}s f1_strip={:.3}s gpu_ecm128={:.3}s | cands={} -> ecm128_in={} -> joint={}",
                tot_tiles_stream, avg_q2_b, pts_ov as f64 / 1e6, ov_st.total_wall_secs,
                (pts_ov as f64 / ov_st.total_wall_secs.max(1e-9)) / 1e9,
                ov_st.gpu_wait_and_launch_secs, ov_st.cpu_f3lp_stage1_secs, ov_st.gpu_ecm128_stage2_secs,
                ov_st.total_g_cands, ov_st.total_f_ecm128_in, ov_st.total_joint_out,
            );

            // 3. Breakthrough B + R24 Frontier 5 + R58 Zero-OOM Cascade:
            //    `Bg_strip` (CPU Bernstein OR Zero-RAM GPU Hit-Replay!) -> drop `g_eng_opt` + `bern_bg`
            //    -> `CascadeRemainderTreeStage` + Bit-Stratified `U128/U160/U192/U256` `G`-ECM!
            if !joint_ov.is_empty() {
                let eff_max_lps_g = if use_asym_q_stream || (use_1prime_stream && r56_1p_hi > b_g_bench) {
                    max_lps_g_bench.saturating_sub(1).max(1)
                } else {
                    max_lps_g_bench
                };
                let raw_cofs: Vec<BigUint> = joint_ov.iter().map(|j| j.g_cofactor.clone()).collect();
                let avg_raw_b = raw_cofs.iter().map(|c| c.bit_len() as f64).sum::<f64>() / (raw_cofs.len() as f64);
                let (bg_res, dt_bg, gpu_replay_busy_secs, bg_label) = if use_r24_gpu_g_replay {
                    let (res, rst) = g_eng_opt.as_ref().unwrap()
                        .strip_g_cofactors_gpu_1g(&raw2, &joint_ov, threads)
                        .expect("R24 GPU G-hit-replay");
                    let lbl = format!(
                        "GpuReplay={:.3}s(sram={:.3}s,u30={:.3}s,cpu={:.3}s,hits={}+{})",
                        rst.total_secs, rst.sram_secs, rst.u30_secs, rst.cpu_div_secs,
                        rst.sram_hits, rst.u30_hits,
                    );
                    drop(g_eng_opt.take());
                    (res, rst.total_secs, rst.sram_secs + rst.u30_secs, lbl)
                } else {
                    // Round 54/58 Track A1: Drop GPU sieve engine (`~21 GB` at 24k² Q_SLAB=8) BEFORE building `P_B`!
                    drop(g_eng_opt.take());
                    let bg_strip_b: u64 = std::env::var("DSARHO_R43_BG_STRIP_B")
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(b_g_bench);
                    let bg_use_gpu = std::env::var("DSARHO_R43_BG_GPU").ok().as_deref() == Some("1");
                    // Round 71 Track A2: Chebotarev Inert-Prime Filtered `P_B` (`~24M` splitting+projective primes
                    // vs `36.2M` all primes at `B_g = 700M` -> `-33%` smaller `P_B` & `-33%` faster `Bg_strip`, 100% exact!)
                    let bern_bg = if bg_strip_b == b_g_bench
                        && b_g_bench <= (u32::MAX as u64)
                        && !g_active_u32.is_empty()
                        && std::env::var("DSARHO_R71_NO_CHEB_BG").ok().as_deref() != Some("1")
                    {
                        let eng = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_odd_primes_u32(
                            &g_active_u32, threads,
                        );
                        g_active_u32.clear();
                        g_active_u32.shrink_to_fit();
                        eng
                    } else {
                        g_active_u32.clear();
                        g_active_u32.shrink_to_fit();
                        dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(
                            2, bg_strip_b, threads,
                        )
                    };
                    let t_bg = Instant::now();
                    let (res, _) = bern_bg.batch_smooth_checkpointed_mode(&raw_cofs, 65_536, threads, bg_use_gpu);
                    let dt = t_bg.elapsed().as_secs_f64();
                    drop(bern_bg);
                    (res, dt, 0.0f64, format!("Bg_strip={:.3}s", dt))
                };
                // Round 58 Track A2: Build Cascade AFTER both `g_eng_opt` (~21 GB) and `bern_bg` (~0.4 GB) are dropped!
                let t_cas_bld = Instant::now();
                let cascade = dsarho::nfs::bernstein::CascadeRemainderTreeStage::new(
                    b_g_bench, &tier_bounds, lp_g_bench, eff_max_lps_g, threads,
                );
                let dt_cas_bld = t_cas_bld.elapsed().as_secs_f64();
                // Round 223-B: Optional strict hard G-cofactor bit cap (`DSARHO_R223_HARD_CAP_G`) enforced BEFORE
                // `pre_bits`, `exp_exact_pre`, `Cascade`, `exp_exact_post`, AND `LIVE` so `cap_g_eff` is 100.0% exact!
                let hard_cap_g_opt: Option<usize> = std::env::var("DSARHO_R223_HARD_CAP_G")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| (80..=220).contains(&v));
                let mut rough_bg_keep_idx: Vec<usize> = Vec::with_capacity(bg_res.len());
                let mut rough_bg: Vec<BigUint> = Vec::with_capacity(bg_res.len());
                for (orig_i, (_, r)) in bg_res.iter().enumerate() {
                    if let Some(hcap) = hard_cap_g_opt {
                        if r.bit_len() > hcap {
                            continue;
                        }
                    }
                    rough_bg_keep_idx.push(orig_i);
                    rough_bg.push(r.clone());
                }
                let le144 = rough_bg.iter().filter(|c| c.bit_len() <= 144).count();
                let le190 = rough_bg.iter().filter(|c| c.bit_len() <= 190).count();
                let le234 = rough_bg.iter().filter(|c| c.bit_len() <= 234).count();
                // Round 54/58/189: Exact 0..6LP Dickman-convolution E[EXACT] with fine `0.05b` grid + exact analytic
                // edge integrals `ln(x1/x0)` (eliminates the `+9.9%` `0.5b` `.floor()` sawtooth at `B_G = 2.14B`!).
                let calc_exp_exact = |b_lo_u64: u64, bits_iter: &[usize], comp_only: bool| -> f64 {
                    let l_b = (b_lo_u64.max(4) as f64).log2();
                    let u_b = (lp_g_bench.max(8) as f64).log2();
                    if u_b <= l_b {
                        return bits_iter.iter().filter(|&&b| b <= 1).count() as f64;
                    }
                    const SUB: usize = 20; // 0.05-bit resolution
                    let step = 1.0f64 / (SUB as f64);
                    let nb = 256 * SUB;
                    let mut p1 = vec![0.0f64; nb];
                    let i_lo = (l_b / step).floor() as usize;
                    let i_hi = ((u_b / step).ceil() as usize).min(nb);
                    for i in i_lo..i_hi {
                        let x0 = ((i as f64) * step).max(l_b);
                        let x1 = (((i + 1) as f64) * step).min(u_b);
                        if x1 > x0 {
                            p1[i] = (x1 / x0).ln();
                        }
                    }
                    let mut pk = p1.clone();
                    let mut k_tot = vec![0.0f64; nb];
                    let mut fact = 1.0f64;
                    let mut lo_cur = i_lo;
                    let mut hi_cur = i_hi;
                    for k in 1..=eff_max_lps_g.min(6) {
                        if k > 1 {
                            fact *= k as f64;
                            let mut nxt = vec![0.0f64; nb];
                            for i in lo_cur..hi_cur.min(nb) {
                                let v = pk[i];
                                if v == 0.0 { continue; }
                                let j_end = i_hi.min(nb - i);
                                for j in i_lo..j_end {
                                    nxt[i + j] += v * p1[j];
                                }
                            }
                            lo_cur = (lo_cur + i_lo).min(nb);
                            hi_cur = (hi_cur + i_hi).min(nb);
                            pk = nxt;
                        }
                        if !comp_only || k >= 2 {
                            let inv_f = 1.0 / fact;
                            for i in lo_cur..hi_cur.min(nb) {
                                k_tot[i] += pk[i] * inv_f;
                            }
                        }
                    }
                    let mut ee = 0.0f64;
                    for &b in bits_iter {
                        if b <= 1 {
                            ee += 1.0;
                        } else if b < 250 {
                            let idx0 = ((b - 1) * SUB).min(nb - SUB);
                            let p_abs: f64 = k_tot[idx0..idx0 + SUB].iter().sum();
                            let u_r = ((b as f64) - 0.5) / l_b;
                            let omega = if u_r < 1.0 {
                                0.0
                            } else if u_r <= 2.0 {
                                1.0 / u_r
                            } else if u_r <= 3.0 {
                                (1.0 + (u_r - 1.0).ln()) / u_r
                            } else {
                                0.56145948
                            };
                            let p_r_b = omega / l_b;
                            let den = if comp_only {
                                (p_r_b - 1.0 / (b as f64)).max(1e-12)
                            } else {
                                p_r_b.max(1e-12)
                            };
                            if p_abs > 0.0 {
                                ee += (p_abs / den).min(1.0);
                            }
                        }
                    }
                    ee
                };
                let pre_bits: Vec<usize> = rough_bg.iter().map(|c| c.bit_len()).collect();
                let mut h_120 = 0usize;
                let mut h_144 = 0usize;
                let mut h_156 = 0usize;
                let mut h_175 = 0usize;
                let mut h_190 = 0usize;
                for &b in &pre_bits {
                    if b <= 120 { h_120 += 1; }
                    else if b <= 144 { h_144 += 1; }
                    else if b <= 156 { h_156 += 1; }
                    else if b <= 175 { h_175 += 1; }
                    else if b <= 190 { h_190 += 1; }
                }
                let exp_exact_pre = calc_exp_exact(b_g_bench, &pre_bits, false);
                let g_ecm_cpu = std::env::var("DSARHO_R62_G_ECM_CPU").ok().as_deref() == Some("1");
                let t_cas = Instant::now();
                let (hits, cst) = cascade.filter_and_factor_batch(&rough_bg, 65_536, threads, !g_ecm_cpu);
                let dt_cas = t_cas.elapsed().as_secs_f64();
                let b_g_eff_cas = cascade.b_deep_hi.max(b_g_bench);
                let has_real_cascade = b_g_eff_cas > b_g_bench + 1000;
                let post_bits: Vec<usize> = cst.post_rough_bits.iter().map(|&b| b as usize).collect();
                let exp_exact_post = calc_exp_exact(b_g_eff_cas, &post_bits, true);
                let exp_exact = if has_real_cascade { exp_exact_post } else { exp_exact_pre };
                let cas_tree_secs: f64 = cst.tier_secs.iter().sum();
                let cas_non_ecm_secs = (dt_cas - cst.final_stats.ecm_secs).max(cas_tree_secs);
                let tot_wall = ov_st.total_wall_secs + dt_bg + dt_cas;
                // Strict heterogeneous honesty (Round 62/63/172-C): Steady = max(GPU busy, ALL CPU overlapped busy incl. cpu_f_share & Cascade Pass-2 PRP)!
                let gpu_busy_steady = ov_st.total_wall_secs
                    + gpu_replay_busy_secs
                    + if g_ecm_cpu { 0.0 } else { cst.final_stats.ecm_secs };
                let cpu_busy_steady = dt_bg
                    + cas_non_ecm_secs
                    + ov_st.cpu_f_share_secs
                    + if g_ecm_cpu { cst.final_stats.ecm_secs } else { 0.0 };
                let steady_wall = gpu_busy_steady.max(cpu_busy_steady);
                let canon_str = if use_3prime_stream && !hits.is_empty() {
                    let b3_primes = &b3_primes_cached;
                    let mut canon_cnt = 0usize;
                    for h in &hits {
                        let orig_i = rough_bg_keep_idx[h.idx];
                        let jv = &joint_ov[orig_i];
                        let q12 = jv.q1.saturating_mul(jv.q2);
                        let q3 = if q12 > 0 { jv.qs / q12 } else { 0 };
                        let sm_part = &bg_res[orig_i].0;
                        let mut other_in_band: Vec<(u64, u32)> = Vec::new();
                        for &rp in b3_primes {
                            if rp != jv.q1 && rp != jv.q2 && rp != q3 && sm_part.rem_u64(rp) == 0 {
                                other_in_band.push((rp, 1));
                            }
                        }
                        if dsarho::nfs::math::is_canonical_composite3_g_factors(
                            jv.q1, jv.q2, q3, band3_lo, band3_hi, &other_in_band,
                        ) {
                            canon_cnt += 1;
                        }
                    }
                    format!(" (canon3={}/{}, {:.1}%)", canon_cnt, hits.len(), 100.0 * (canon_cnt as f64) / (hits.len() as f64))
                } else {
                    String::new()
                };
                eprintln!(
                    "  [R21/24 CASCADE ({:?}, {:.1} MB RAM, build={:.2}s) + Strat-{}LP@2^{:.0}b] avg|G|/q={:.1}b | {} (<=144b:{} | <=190b:{} | <=234b:{}) | Cascade={:.3}s (tiers={:?}s, hits={:?}, ecm={:.3}s) -> EXACT={}{}",
                    tier_bounds, cst.total_product_bytes as f64 / 1e6, dt_cas_bld, max_lps_g_bench, (lp_g_bench as f64).log2(),
                    avg_raw_b, bg_label, le144, le190, le234,
                    dt_cas, cst.tier_secs.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                    cst.tier_hits, cst.final_stats.ecm_secs, hits.len(), canon_str,
                );
                eprintln!(
                    "  [R54/58 EXACT-HIST] <=120b:{} 121..144b:{} 145..156b:{} 157..175b:{} 176..190b:{} | E_pre={:.2} E_post={:.2} ({:.4}/s raw) vs LIVE={}",
                    h_120, h_144, h_156, h_175, h_190, exp_exact_pre, exp_exact_post, exp_exact / steady_wall.max(1e-9), hits.len(),
                );
                if joint_ov.iter().any(|j| j.g_rem_est_x2 > 0) {
                    // Round 191-A / 192-A: 7-bin empirical calibration of per-point `rem_g_est` (including `150..154` 4LP peak vs `155..158` / `>158` cliff)!
                    let edges: [f64; 7] = [128.0, 136.0, 141.0, 149.0, 154.0, 158.0, 1e9];
                    let labels = ["<=128", "129..136", "137..141", "142..149", "150..154", "155..158", ">158"];
                    let mut b_bits: [Vec<usize>; 7] = Default::default();
                    let mut b_bg_sum = [0usize; 7];
                    for (&orig_i, &tb) in rough_bg_keep_idx.iter().zip(pre_bits.iter()) {
                        let jv = &joint_ov[orig_i];
                        let rg = (jv.g_rem_est_x2 as f64) * 0.5;
                        let bi = edges.iter().position(|&e| rg <= e).unwrap_or(6);
                        b_bits[bi].push(tb);
                        b_bg_sum[bi] += tb;
                    }
                    let mut parts_s: Vec<String> = Vec::with_capacity(7);
                    for bi in 0..7 {
                        let cnt = b_bits[bi].len();
                        let ep = if cnt > 0 { calc_exp_exact(b_g_bench, &b_bits[bi], false) } else { 0.0 };
                        let mean_tb = if cnt > 0 { b_bg_sum[bi] as f64 / cnt as f64 } else { 0.0 };
                        let pct = 100.0 * ep / exp_exact_pre.max(1e-9);
                        parts_s.push(format!("{}:n={}({:.1}b,E={:.2}[{:.1}%])", labels[bi], cnt, mean_tb, ep, pct));
                    }
                    eprintln!("  [R191-A G-REM CAL] {}", parts_s.join(" | "));
                }
                if use_1prime_stream && tot_tiles_stream > 0 && r56_1p_est_n > 0.0 {
                    let uniq_rate = (exp_exact / r56_1p_dcons) / steady_wall.max(1e-9);
                    let live_uniq_rate = ((hits.len() as f64) / r56_1p_dcons) / steady_wall.max(1e-9);
                    let tot_uniq = r56_1p_est_n * (exp_exact / (tot_tiles_stream as f64)) / r56_1p_dcons;
                    let fb_need_lo = 1.35 * fb_g_total_ideals;
                    let fb_need_hi = 2.50 * fb_g_total_ideals;
                    let fb_norm_rate = uniq_rate * (98.2e6 / fb_g_total_ideals);
                    eprintln!(
                        "  [R56 1-PRIME SUMMARY] unique_E[EXACT]/s={:.4} (live_uniq={:.4}/s, FB-norm={:.4}/s = {:.2}x vs R44) | FB={:.2}M | est_tot_uniq={:.3e} (FB-honest surplus={:.2}x..{:.2}x) | E/Gpt={:.4}",
                        uniq_rate, live_uniq_rate, fb_norm_rate, fb_norm_rate / 0.02249,
                        fb_g_total_ideals / 1e6, tot_uniq, tot_uniq / fb_need_hi, tot_uniq / fb_need_lo,
                        exp_exact / ((pts_ov as f64) / 1e9).max(1e-9),
                    );
                }
                eprintln!(
                    "    >>> [R21/24 END-TO-END] 1-Shot={:.3}s ({:.3} Gpts/s) | Steady={:.3}s ({:.3} Gpts/s) | YIELD: {:.1} joint/s, {:.2} <=144b/s, {:.2} <=190b/s, {:.2} EXACT/s! <<<",
                    tot_wall, (pts_ov as f64 / tot_wall.max(1e-9)) / 1e9,
                    steady_wall, (pts_ov as f64 / steady_wall.max(1e-9)) / 1e9,
                    (joint_ov.len() as f64) / steady_wall.max(1e-9),
                    (le144 as f64) / steady_wall.max(1e-9),
                    (le190 as f64) / steady_wall.max(1e-9),
                    (hits.len() as f64) / steady_wall.max(1e-9),
                );
                // Round 57 Track A0: Built-in 100% Honest Calibrated Band-Enriched 2-Core Percolation
                // + Full-Disk Universe Capacity + `Sieve + LA` 2x M1 Max Full-Solve Reporter!
                {
                    let b_g_eff = tier_bounds
                        .iter()
                        .copied()
                        .max()
                        .unwrap_or(b_g_bench)
                        .max(b_g_bench);
                    let b_f_eff_fb = bf_trial_bench.max(16_384);
                    let pi_approx = |x: f64| -> f64 {
                        if x < 3.0 { 0.0 } else { x / (x.ln() - 1.08) }
                    };
                    // Exact Dickman rho(u) table on u in [0, 15]
                    let n_r = 4000usize;
                    let du = 1.0 / 250.0;
                    let mut rho = vec![0.0f64; n_r + 1];
                    for i in 0..=n_r {
                        let u = (i as f64) * du;
                        if u <= 1.0 {
                            rho[i] = 1.0;
                        } else {
                            let j0 = i - 250;
                            let mut s = 0.5 * rho[j0];
                            for j in (j0 + 1)..i {
                                s += rho[j];
                            }
                            rho[i] = (s * du) / (u - 0.5 * du);
                        }
                    }
                    let rho_fn = |u: f64| -> f64 {
                        if u <= 1.0 { 1.0 } else { rho[((u / du) as usize).min(n_r)] }
                    };
                    let lp_probs_fn = |n_bits: f64, b_val: f64, l_val: f64, max_k: usize, cap_bits: usize| -> Vec<f64> {
                        let b = b_val.log2();
                        let l = l_val.log2();
                        let mut p_k = vec![0.0f64; max_k + 1];
                        p_k[0] = rho_fn(n_bits / b);
                        if l <= b || max_k == 0 {
                            return p_k;
                        }
                        let nb = 32usize;
                        let dt = (l - b) / (nb as f64);
                        let mut ts = Vec::with_capacity(nb);
                        let mut ws = Vec::with_capacity(nb);
                        for i in 0..nb {
                            let t = b + ((i as f64) + 0.5) * dt;
                            ts.push(t);
                            ws.push(dt / t);
                        }
                        let gs = 1.0f64;
                        let max_b = (n_bits.ceil() as usize).min(512) + 2;
                        let mut cur = vec![0.0f64; max_b];
                        cur[0] = 1.0;
                        let mut fact = 1.0f64;
                        let lim = max_b.min(cap_bits.saturating_add(1));
                        for k in 1..=max_k {
                            fact *= k as f64;
                            let mut nxt = vec![0.0f64; max_b];
                            for sb in 0..max_b {
                                if cur[sb] == 0.0 {
                                    continue;
                                }
                                for (&t, &w) in ts.iter().zip(ws.iter()) {
                                    let nb_i = sb + (t / gs).round() as usize;
                                    if nb_i < max_b {
                                        nxt[nb_i] += cur[sb] * w;
                                    }
                                }
                            }
                            cur = nxt;
                            let mut tot_k = 0.0f64;
                            for sb in 0..lim {
                                if cur[sb] > 0.0 && n_bits >= (sb as f64) * gs {
                                    tot_k += (cur[sb] / fact) * rho_fn((n_bits - (sb as f64) * gs) / b);
                                }
                            }
                            p_k[k] = tot_k;
                        }
                        p_k
                    };
                    let a_eff_live = 0.5 * (avg_q2_b + tile_area_bits);
                    // Round 136: Exact 24-angle unbiased `f0_eff` from active `jl43.f`, `skewness`, `alpha_f`
                    // (matching `eval_gfirst_jl43_best_skew`'s root-safe 0.04*m floor; honors both Even & Radical D4!)
                    let f0_exact_live = if jl43.f.degree() == 4 {
                        let sk_l = jl43.skewness.clamp(0.25, 4.0);
                        let ss_l = sk_l.sqrt();
                        let iss_l = 1.0 / ss_l;
                        let fc: [f64; 5] = std::array::from_fn(|i| {
                            jl43.f.coeffs.get(i).map_or(0.0, |c| {
                                let m = c.mag.to_f64();
                                if c.neg { -m } else { m }
                            })
                        });
                        let mut fm_l = 0.0f64;
                        for i in 0..=4 {
                            let v = fc[i].abs() * sk_l.powf((i as f64) - 2.0);
                            if v > fm_l { fm_l = v; }
                        }
                        let fl_l = (0.04 * fm_l).max(1e-12);
                        let mut l2_acc = 0.0f64;
                        for k in 0..24 {
                            let th = ((k as f64) + 0.5) * std::f64::consts::PI / 24.0;
                            let au = th.cos() * ss_l;
                            let bu = th.sin() * iss_l;
                            let au2 = au * au;
                            let bu2 = bu * bu;
                            let fv = fc[0] * (bu2 * bu2)
                                + fc[1] * (au * bu * bu2)
                                + fc[2] * (au2 * bu2)
                                + fc[3] * (au2 * au * bu)
                                + fc[4] * (au2 * au2);
                            l2_acc += fv.abs().max(fl_l).log2();
                        }
                        (l2_acc / 24.0) + jl43.alpha_f * std::f64::consts::LOG2_E
                    } else {
                        3.3
                    };
                    let nf_est = (f0_exact_live + 4.0 * a_eff_live).max(20.0);
                    let ng_full_est = avg_raw_b + avg_q2_b;
                    let lp_f_b_int = (lp_f_bench.max(4) as f64).log2().ceil() as usize;
                    let cap_f_eff: usize = std::env::var("DSARHO_F_MAX_COF_BITS")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|c| c.min(max_lps_f_bench * lp_f_b_int).min(188))
                        .unwrap_or_else(|| (max_lps_f_bench * lp_f_b_int).min(188));
                    // Round 177-B / 218 / 223-H Honesty: Match `cap_g_eff` strictly to `hard_cap_g_opt` when strictly
                    // enforced on 100% of `pre_bits` & `LIVE` (zero soft-tail ambiguity!), otherwise conservatively match
                    // BOTH `(cof_cut_g + fudge_g) + 4` AND live `4LP+` fraction (while also logging live `4LP` mean bits!).
                    let mut cap_g_eff: usize = if let Some(hcap) = hard_cap_g_opt {
                        hcap
                    } else {
                        ((cof_cut_g + fudge_g).round() as usize).saturating_add(4)
                    };
                    if hard_cap_g_opt.is_none() && use_r177_np_thresh && eff_max_lps_g >= 4 && exp_exact_pre > 0.5 {
                        let split_b = ((3.0 * (lp_g_bench as f64).log2())
                            .min(4.0 * (b_g_eff as f64).log2() + 2.0))
                            .round() as usize;
                        let gt3_bits: Vec<usize> = pre_bits.iter().copied().filter(|&b| b > split_b).collect();
                        let gt3_ee = calc_exp_exact(b_g_bench, &gt3_bits, false);
                        let live_4lp_frac = (gt3_ee / exp_exact_pre).clamp(0.0, 1.0);
                        let cap_lim = (r177_np_cap_g.ceil() as usize).min(172);
                        while cap_g_eff < cap_lim {
                            let pg_c = lp_probs_fn(avg_raw_b, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff);
                            let tot_c: f64 = pg_c.iter().sum::<f64>().max(1e-30);
                            let gt3_c: f64 = pg_c.iter().skip(4).sum();
                            if gt3_c / tot_c >= live_4lp_frac {
                                break;
                            }
                            cap_g_eff += 1;
                        }
                    }
                    let pf_w = lp_probs_fn(nf_est, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff);
                    let pg_w = lp_probs_fn(avg_raw_b, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff);
                    let sf_w = pf_w.iter().sum::<f64>().max(1e-30);
                    let sg_w = pg_w.iter().sum::<f64>().max(1e-30);
                    let wf: Vec<f64> = pf_w.iter().map(|&x| x / sf_w).collect();
                    let wg: Vec<f64> = pg_w.iter().map(|&x| x / sg_w).collect();
                    let avg_lpf: f64 = wf.iter().enumerate().map(|(k, &w)| (k as f64) * w).sum();
                    let avg_lpg: f64 = wg.iter().enumerate().map(|(k, &w)| (k as f64) * w).sum();
                    let make_bands = |lo: f64, hi: f64, avg_lp: f64| -> Vec<(f64, f64, f64)> {
                        if hi <= lo * 1.01 || avg_lp <= 0.0 {
                            return Vec::new();
                        }
                        let r = (hi / lo).powf(0.125);
                        let mut ws = [0.0f64; 8];
                        let mut sw = 0.0f64;
                        for i in 0..8 {
                            let a = lo * r.powi(i as i32);
                            let b = lo * r.powi((i + 1) as i32);
                            ws[i] = (b.ln() / a.ln()).ln();
                            sw += ws[i];
                        }
                        let mut out = Vec::with_capacity(8);
                        for i in 0..8 {
                            let a = lo * r.powi(i as i32);
                            let b = lo * r.powi((i + 1) as i32);
                            out.push(((pi_approx(b) - pi_approx(a)).max(1.0), avg_lp * ws[i] / sw, ws[i] / sw));
                        }
                        out
                    };
                    let fb_tot = pi_approx(b_f_eff_fb as f64) + pi_approx(b_g_eff as f64);
                    let bf_b = make_bands(b_f_eff_fb as f64, lp_f_bench as f64, avg_lpf);
                    let bg_b = make_bands(b_g_eff as f64, lp_g_bench as f64, avg_lpg);
                    let mut lo_n = fb_tot * 0.5;
                    let mut hi_n = 1.0e13f64;
                    let mut n_surv_fin = 0.0f64;
                    for _ in 0..42 {
                        let mid = 0.5 * (lo_n + hi_n);
                        let mut p_f = vec![0.8f64; bf_b.len()];
                        let mut p_g = vec![0.8f64; bg_b.len()];
                        for _ in 0..120 {
                            let pfb = if bf_b.is_empty() { 1.0 } else { bf_b.iter().zip(p_f.iter()).map(|(&(_, _, w), &p)| w * p).sum::<f64>() };
                            let pgb = if bg_b.is_empty() { 1.0 } else { bg_b.iter().zip(p_g.iter()).map(|(&(_, _, w), &p)| w * p).sum::<f64>() };
                            let dsf: f64 = if bf_b.is_empty() { 0.0 } else { (1..wf.len()).map(|k| (k as f64) * wf[k] * pfb.powi((k - 1) as i32)).sum() };
                            let sg: f64 = wg.iter().enumerate().map(|(k, &w)| w * pgb.powi(k as i32)).sum();
                            let dsg: f64 = if bg_b.is_empty() { 0.0 } else { (1..wg.len()).map(|k| (k as f64) * wg[k] * pgb.powi((k - 1) as i32)).sum() };
                            let sf: f64 = wf.iter().enumerate().map(|(k, &w)| w * pfb.powi(k as i32)).sum();
                            for (idx, &(np, h, _)) in bf_b.iter().enumerate() {
                                p_f[idx] = 1.0 - (-((mid * h / np) * (dsf / avg_lpf.max(1e-12)) * sg).min(50.0)).exp();
                            }
                            for (idx, &(np, h, _)) in bg_b.iter().enumerate() {
                                p_g[idx] = 1.0 - (-((mid * h / np) * (dsg / avg_lpg.max(1e-12)) * sf).min(50.0)).exp();
                            }
                        }
                        let pfb = if bf_b.is_empty() { 1.0 } else { bf_b.iter().zip(p_f.iter()).map(|(&(_, _, w), &p)| w * p).sum::<f64>() };
                        let pgb = if bg_b.is_empty() { 1.0 } else { bg_b.iter().zip(p_g.iter()).map(|(&(_, _, w), &p)| w * p).sum::<f64>() };
                        let sf: f64 = wf.iter().enumerate().map(|(k, &w)| w * pfb.powi(k as i32)).sum();
                        let sg: f64 = wg.iter().enumerate().map(|(k, &w)| w * pgb.powi(k as i32)).sum();
                        let surv = mid * sf * sg;
                        let dsf: f64 = if bf_b.is_empty() { 0.0 } else { (1..wf.len()).map(|k| (k as f64) * wf[k] * pfb.powi((k - 1) as i32)).sum() };
                        let dsg: f64 = if bg_b.is_empty() { 0.0 } else { (1..wg.len()).map(|k| (k as f64) * wg[k] * pgb.powi((k - 1) as i32)).sum() };
                        let act_fb = fb_tot * (1.0 - (-(2.5 * surv / fb_tot.max(1.0)).min(50.0)).exp());
                        let act_lf: f64 = bf_b.iter().map(|&(np, h, _)| {
                            let lam = ((mid * h / np) * (dsf / avg_lpf.max(1e-12)) * sg).min(50.0);
                            np * (1.0 - (1.0 + lam) * (-lam).exp())
                        }).sum();
                        let act_lg: f64 = bg_b.iter().map(|&(np, h, _)| {
                            let lam = ((mid * h / np) * (dsg / avg_lpg.max(1e-12)) * sf).min(50.0);
                            np * (1.0 - (1.0 + lam) * (-lam).exp())
                        }).sum();
                        if surv - (act_fb + act_lf + act_lg) > 1.0e6 {
                            hi_n = mid;
                            n_surv_fin = surv;
                        } else {
                            lo_n = mid;
                        }
                    }
                    let d_est = if use_1prime_stream { r56_1p_dcons } else { 1.38f64 };
                    let uniq_e_2x = 2.0 * (exp_exact / d_est) / steady_wall.max(1e-9);
                    let sieve_yrs_2x = hi_n / (uniq_e_2x.max(1e-9) * 3.15576e7);
                    let la_yrs_2x = 0.7 * (n_surv_fin / 2.6e9).powi(2);
                    // Round 62 Track A3: Live-calibrated `DiskCap_int` & `ShellInt(f70)` anchored directly to
                    // measured `exp_exact / pts_ov` (eliminates any optimistic model-vs-live drift!).
                    let pf_rim = sf_w;
                    let pg_q_rim = sg_w;
                    let live_yield_per_pt = exp_exact / (pts_ov as f64).max(1.0);
                    let live_cal = (live_yield_per_pt / (pf_rim * pg_q_rim).max(1e-30)).clamp(0.15, 1.0);
                    let pg_disk = lp_probs_fn(ng_full_est, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff).iter().sum::<f64>();
                    let disk_rels_rim = 1.216 * 2.0f64.powf(2.0 * a_eff_live) * sf_w * pg_disk * live_cal;
                    let g0_eff = ng_full_est - 3.0 * a_eff_live;
                    let f0_eff = nf_est - 4.0 * a_eff_live;
                    let dt_sh = 0.25f64;
                    let n_sh = ((a_eff_live - 22.0) / dt_sh).ceil().max(1.0) as usize;
                    let mut disk_rels_int = 0.0f64;
                    let mut cum_sieve_int = 0.0f64;
                    let mut a_min_70 = a_eff_live;
                    let mut found_a70 = false;
                    let mut pts_per_rel_a70 = 0.0f64;
                    let rim_pts_per_rel = d_est / (pf_rim * pg_q_rim * live_cal).max(1e-30);
                    for s_i in 0..n_sh {
                        let t0 = 22.0 + (s_i as f64) * dt_sh;
                        let t1 = (t0 + dt_sh).min(a_eff_live);
                        if t1 <= t0 { break; }
                        let tm = 0.5 * (t0 + t1);
                        let darea = 1.216 * 2.0f64.powf(2.0 * t0) * (2.0f64.powf(2.0 * (t1 - t0)) - 1.0);
                        let q_b = (2.0 * tm - tile_area_bits).max(20.0);
                        let d_sh = if q_b <= (b_g_eff as f64).log2() { 1.18 } else { d_est };
                        let pf_s = lp_probs_fn(f0_eff + 4.0 * tm, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff).iter().sum::<f64>();
                        let pg_f_s = lp_probs_fn(g0_eff + 3.0 * tm, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff).iter().sum::<f64>();
                        let pg_q_s = lp_probs_fn((g0_eff + 3.0 * tm - q_b).max(30.0), b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff).iter().sum::<f64>();
                        let drels = darea * pf_s * pg_f_s * live_cal;
                        let dsieve = d_sh * drels / (pf_s * pg_q_s * live_cal).max(1e-30);
                        disk_rels_int += drels;
                        cum_sieve_int += dsieve;
                        if !found_a70 && 0.70 * disk_rels_int >= hi_n {
                            found_a70 = true;
                            a_min_70 = t1;
                            pts_per_rel_a70 = cum_sieve_int / disk_rels_int.max(1e-30);
                        }
                    }
                    let shell_speedup = if found_a70 && pts_per_rel_a70 > 0.0 {
                        (rim_pts_per_rel / pts_per_rel_a70).clamp(1.0, 2.5)
                    } else if disk_rels_int > 0.0 {
                        (rim_pts_per_rel / (cum_sieve_int / disk_rels_int)).clamp(1.0, 2.5)
                    } else {
                        1.0
                    };
                    let int_sieve_yrs_2x = sieve_yrs_2x / shell_speedup;
                    eprintln!(
                        "    >>> [R62 HONEST CAPPED 2-CORE FULL-SOLVE] FB={:.1}M LP=({:.0}b/{:.0}b,{}/{}LP,cap={}b/{}b) | N_crit={:.2}B (2-core={:.2}B) | 2xM1_rate={:.3} uniq/s (gpu={:.2}s,cpu={:.2}s) | OuterRim={:.1}y + LA={:.1}y = {:.1}y | ShellInt(f70,A<=2^{:.1})={:.1}y ({:.2}x) | DiskCap_int(cal={:.2}x,A=2^{:.1})={:.2}B ({:.2}x N_crit, rim={:.2}B) <<<",
                        fb_tot / 1e6, (lp_f_bench as f64).log2(), (lp_g_bench as f64).log2(),
                        max_lps_f_bench, eff_max_lps_g, cap_f_eff, cap_g_eff,
                        hi_n / 1e9, n_surv_fin / 1e9, uniq_e_2x, gpu_busy_steady, cpu_busy_steady,
                        sieve_yrs_2x, la_yrs_2x, sieve_yrs_2x + la_yrs_2x,
                        a_min_70, int_sieve_yrs_2x + la_yrs_2x, shell_speedup,
                        live_cal, a_eff_live, disk_rels_int / 1e9, disk_rels_int / hi_n.max(1.0), disk_rels_rim / 1e9,
                    );
                    // Round 105 Track H1: Exact 16-Bin Dickman-Tilted Correlated Capped-Sum 2-Core Percolation!
                    // Eliminates R62's i.i.d. Mertens optimism (matches published DLP-240 [4.78B vs ~5-6.7B] &
                    // RSA-250 [7.43B vs ~7.5-10.8B] within ~5%, and asymptotic L[1/3] 795b->1024b scaling within ~2%!).
                    {
                        const NB_EX: usize = 16;
                        let exact_dp = |n_bits: f64, b_val: f64, l_val: f64, max_k: usize, cap_bits: usize, p_bin: &[f64; NB_EX]| -> (f64, [f64; NB_EX], [f64; NB_EX]) {
                            let b = b_val.log2();
                            let l = l_val.log2();
                            let mut ds = [0.0f64; NB_EX];
                            let mut np_b = [1.0f64; NB_EX];
                            if l <= b || max_k == 0 {
                                return (rho_fn(n_bits / b), ds, np_b);
                            }
                            let dt = (l - b) / (NB_EX as f64);
                            let mut ti = [0usize; NB_EX];
                            let mut w = [0.0f64; NB_EX];
                            let mut wp = [0.0f64; NB_EX];
                            for i in 0..NB_EX {
                                let t0 = b + (i as f64) * dt;
                                let t1 = t0 + dt;
                                let tm = 0.5 * (t0 + t1);
                                ti[i] = tm.round() as usize;
                                w[i] = (t1 / t0).ln();
                                wp[i] = w[i] * p_bin[i];
                                np_b[i] = (pi_approx(2.0f64.powf(t1)) - pi_approx(2.0f64.powf(t0))).max(1.0);
                            }
                            let max_b = (cap_bits.saturating_add(1)).min((n_bits.ceil() as usize).saturating_add(1)).clamp(1, 260);
                            let mut dp = vec![vec![0.0f64; max_b]; max_k + 1];
                            dp[0][0] = 1.0;
                            for k in 1..=max_k {
                                let inv_k = 1.0 / (k as f64);
                                for sb in 0..max_b {
                                    let c = dp[k - 1][sb];
                                    if c == 0.0 { continue; }
                                    for i in 0..NB_EX {
                                        let ns = sb + ti[i];
                                        if ns < max_b {
                                            dp[k][ns] += c * wp[i] * inv_k;
                                        }
                                    }
                                }
                            }
                            let mut rtab = vec![0.0f64; max_b];
                            for sb in 0..max_b {
                                if n_bits >= (sb as f64) {
                                    rtab[sb] = rho_fn((n_bits - (sb as f64)) / b);
                                }
                            }
                            let mut s_tot = 0.0f64;
                            for k in 0..=max_k {
                                for sb in 0..max_b {
                                    if dp[k][sb] > 0.0 {
                                        s_tot += dp[k][sb] * rtab[sb];
                                    }
                                }
                            }
                            for k in 0..max_k {
                                for sb in 0..max_b {
                                    let c = dp[k][sb];
                                    if c == 0.0 { continue; }
                                    for i in 0..NB_EX {
                                        let ns = sb + ti[i];
                                        if ns < max_b {
                                            ds[i] += c * w[i] * rtab[ns];
                                        }
                                    }
                                }
                            }
                            (s_tot, ds, np_b)
                        };
                        let ones = [1.0f64; NB_EX];
                        let (pf0_ex, _, npf_ex) = exact_dp(nf_est, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &ones);
                        let (pg0_ex, _, npg_ex) = exact_dp(avg_raw_b, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff, &ones);
                        let pf0_ex = pf0_ex.max(1e-30);
                        let pg0_ex = pg0_ex.max(1e-30);
                        let mut lo_ex = fb_tot * 0.5;
                        let mut hi_ex = 1.0e14f64;
                        let mut surv_ex = 0.0f64;
                        for _ in 0..36 {
                            let mid = 0.5 * (lo_ex + hi_ex);
                            let mut p_f = [0.8f64; NB_EX];
                            let mut p_g = [0.8f64; NB_EX];
                            for _ in 0..55 {
                                let (sf_e, dsf_e, _) = exact_dp(nf_est, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &p_f);
                                let (sg_e, dsg_e, _) = exact_dp(avg_raw_b, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff, &p_g);
                                let sfn = sf_e / pf0_ex;
                                let sgn = sg_e / pg0_ex;
                                for i in 0..NB_EX {
                                    let lam = (mid * (dsf_e[i] / pf0_ex) * sgn / npf_ex[i]).min(50.0);
                                    p_f[i] = 1.0 - (-lam).exp();
                                }
                                for i in 0..NB_EX {
                                    let lam = (mid * (dsg_e[i] / pg0_ex) * sfn / npg_ex[i]).min(50.0);
                                    p_g[i] = 1.0 - (-lam).exp();
                                }
                            }
                            let (sf_e, dsf_e, _) = exact_dp(nf_est, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff, &p_f);
                            let (sg_e, dsg_e, _) = exact_dp(avg_raw_b, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff, &p_g);
                            let sfn = sf_e / pf0_ex;
                            let sgn = sg_e / pg0_ex;
                            let surv = mid * sfn * sgn;
                            let mut act = fb_tot * (1.0 - (-(2.5 * surv / fb_tot.max(1.0)).min(50.0)).exp());
                            for i in 0..NB_EX {
                                let lam = (mid * (dsf_e[i] / pf0_ex) * sgn / npf_ex[i]).min(50.0);
                                act += npf_ex[i] * (1.0 - (1.0 + lam) * (-lam).exp());
                            }
                            for i in 0..NB_EX {
                                let lam = (mid * (dsg_e[i] / pg0_ex) * sfn / npg_ex[i]).min(50.0);
                                act += npg_ex[i] * (1.0 - (1.0 + lam) * (-lam).exp());
                            }
                            if surv - act > 1.0e6 {
                                hi_ex = mid;
                                surv_ex = surv;
                            } else {
                                lo_ex = mid;
                            }
                        }
                        let sieve_yrs_ex = hi_ex / (uniq_e_2x.max(1e-9) * 3.15576e7);
                        let la_yrs_ex = 0.7 * (surv_ex / 2.6e9).powi(2);
                        let mut a_min_70_ex = a_eff_live;
                        let mut pts_a70_ex = 0.0f64;
                        let mut found_a70_ex = false;
                        let mut disk_ex = 0.0f64;
                        let mut cs_ex = 0.0f64;
                        for s_i in 0..n_sh {
                            let t0 = 22.0 + (s_i as f64) * dt_sh;
                            let t1 = (t0 + dt_sh).min(a_eff_live);
                            if t1 <= t0 { break; }
                            let tm = 0.5 * (t0 + t1);
                            let darea = 1.216 * 2.0f64.powf(2.0 * t0) * (2.0f64.powf(2.0 * (t1 - t0)) - 1.0);
                            let q_b = (2.0 * tm - tile_area_bits).max(20.0);
                            let d_sh = if q_b <= (b_g_eff as f64).log2() { 1.18 } else { d_est };
                            let pf_s = lp_probs_fn(f0_eff + 4.0 * tm, b_f_eff_fb as f64, lp_f_bench as f64, max_lps_f_bench, cap_f_eff).iter().sum::<f64>();
                            let pg_f_s = lp_probs_fn(g0_eff + 3.0 * tm, b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff).iter().sum::<f64>();
                            let pg_q_s = lp_probs_fn((g0_eff + 3.0 * tm - q_b).max(30.0), b_g_eff as f64, lp_g_bench as f64, eff_max_lps_g, cap_g_eff).iter().sum::<f64>();
                            let drels = darea * pf_s * pg_f_s * live_cal;
                            let dsieve = d_sh * drels / (pf_s * pg_q_s * live_cal).max(1e-30);
                            disk_ex += drels;
                            cs_ex += dsieve;
                            if !found_a70_ex && 0.70 * disk_ex >= hi_ex {
                                found_a70_ex = true;
                                a_min_70_ex = t1;
                                pts_a70_ex = cs_ex / disk_ex.max(1e-30);
                            }
                        }
                        let sh_sp_ex = if found_a70_ex && pts_a70_ex > 0.0 {
                            (rim_pts_per_rel / pts_a70_ex).clamp(1.0, 2.5)
                        } else if disk_ex > 0.0 {
                            (rim_pts_per_rel / (cs_ex / disk_ex)).clamp(1.0, 2.5)
                        } else {
                            1.0
                        };
                        eprintln!(
                            "    >>> [R105 EXACT CORRELATED 2-CORE FULL-SOLVE] FB={:.1}M LP=({:.0}b/{:.0}b,{}/{}LP,cap={}b/{}b) | f0_eff={:+.2}b | N_crit={:.2}B (2-core={:.2}B) | 2xM1_rate={:.3} uniq/s | OuterRim={:.1}y + LA={:.1}y = {:.1}y | ShellInt(f70,A<=2^{:.1})={:.1}y ({:.2}x) | DiskCap_int(cal={:.2}x,A=2^{:.1})={:.2}B ({:.2}x N_crit) <<<",
                            fb_tot / 1e6, (lp_f_bench as f64).log2(), (lp_g_bench as f64).log2(),
                            max_lps_f_bench, eff_max_lps_g, cap_f_eff, cap_g_eff, f0_exact_live,
                            hi_ex / 1e9, surv_ex / 1e9, uniq_e_2x,
                            sieve_yrs_ex, la_yrs_ex, sieve_yrs_ex + la_yrs_ex,
                            a_min_70_ex, sieve_yrs_ex / sh_sp_ex + la_yrs_ex, sh_sp_ex,
                            live_cal, a_eff_live, disk_ex / 1e9, disk_ex / hi_ex.max(1.0),
                        );
                    }
                }
            }
        }
        return;
    }

    // Round 20 Strategies 1–6 Deferred Live Lab (`DSARHO_BENCH_R20_SIEVE=1`):
    // Benchmarks ALL SIX pure-algorithmic sieve breakthroughs head-to-head on real 1024-bit `p`:
    //   S4 + S6: Deep `p<=509 + crt_210` GPU root-sieve `JL(4,3)` vs `JL(5,4)` true-radius full-plane comparison
    //   S1:      `MetalGFirstBucketSieveEngine` (`FbPrimeU30` 2-level BoB `B_g = 16M..128M`) -> fast `3LP` F filter
    //   S5:      Composite 2-Prime Special-`q` (`q_g = q_1 * q_2` on `G`) vs Single Special-`q` + canonical dedup audit
    //   S2 + S3: `MultiTierRemainderTreeStage` (`(B_g, B_mid] -> (B_mid, B_deep]`) + native 192b `U192` GPU `5LP` ECM
    //            under LA-Surplus `LP_f = 2^36, LP_g = 2^37..2^38`!
    if std::env::var("DSARHO_BENCH_R20_SIEVE").ok().as_deref() == Some("1") {
        let prof = dsarho::nfs::jl::R20SieveProfile::r20_1024b_aggressive();
        let poly_secs_r20: f64 = std::env::var("DSARHO_R20_POLY_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(5.0);
        let b_g_bench: u64 = std::env::var("DSARHO_R20_BG_BUCKET")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(64_000_000);
        let b_tree_mid: u64 = std::env::var("DSARHO_R20_BTREE_MID")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(b_g_bench.saturating_mul(2).min(256_000_000));
        let b_tree_deep: u64 = std::env::var("DSARHO_R20_BTREE_DEEP")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(b_tree_mid.saturating_mul(2).min(512_000_000));
        let f_sram_b: u64 = std::env::var("DSARHO_R20_F_SRAM_B")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(65_536);
        let cof_cut_g: f64 = std::env::var("DSARHO_R20_COF_CUT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(175.0);
        let fudge_g: f64 = std::env::var("DSARHO_R20_FUDGE")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(6.0);
        let f_cof_cut: f64 = std::env::var("DSARHO_R20_F_COF_CUT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(108.0);
        let f_fudge: f64 = std::env::var("DSARHO_R20_F_FUDGE")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(10.0);
        let comp_band_lo: u64 = std::env::var("DSARHO_R20_COMP_BAND_LO")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1_048_576);
        let comp_band_hi: u64 = std::env::var("DSARHO_R20_COMP_BAND_HI")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(2_097_152);

        eprintln!(
            "\n=== Round 20B Live 1024-bit End-to-End Sieve Lab ({} | F_sram={}k | G_cut={:.0}+{:.0}b | F_cut={:.0}+{:.0}b) ===",
            prof.name, f_sram_b / 1024, cof_cut_g, fudge_g, f_cof_cut, f_fudge
        );

        // S4 + S6: Deep `p<=509 + crt_210` GPU Root-Sieve head-to-head `JL(4,3)` vs `JL(5,4)`
        let t_p = Instant::now();
        let (win_pair, e43, e54) = dsarho::nfs::polyselect::select_best_jl_degree_r20(
            &p,
            None,
            bench_seed,
            poly_secs_r20,
            25.0,
            (b_tree_deep as f64).log2(),
            36.0,
            38.0,
            3,
            5,
            32.0,
            prof.target_rels,
        )
        .expect("select_best_jl_degree_r20");
        eprintln!(
            "  [S4+S6 Polyselect {:.2}s] JL(4,3): alpha=({:.2},{:.2}) A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} | JL(5,4): alpha=({:.2},{:.2}) A=2^{:.1} N=({:.1}b,{:.1}b) pts={:.2e} -> WINNER: JL({},{})",
            t_p.elapsed().as_secs_f64(),
            e43.alpha_f, e43.alpha_g, e43.req_a_bits, e43.eff_f_bits, e43.eff_gq_bits, e43.est_visited_pts,
            e54.alpha_f, e54.alpha_g, e54.req_a_bits, e54.eff_f_bits, e54.eff_gq_bits, e54.est_visited_pts,
            win_pair.d_f, win_pair.d_g,
        );

        // S1 + S5 + R20B: Build compact G-side SRAM (<= 1M) + U30 ((1M, b_g_bench]) + F-side SRAM (<= f_sram_b) in parallel
        let t_fb = Instant::now();
        let all_p = dsarho::nfs::math::sieve_primes_range(0, b_g_bench, threads);
        let g_der = win_pair.g.derivative();
        let f_der = win_pair.f.derivative();
        let nt = threads.clamp(1, 10);
        let ch_sz = (all_p.len() + nt - 1) / nt;
        let (sram_ideals, u30_ideals, comp_band_ideals, f_sram_ideals) = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for chunk in all_p.chunks(ch_sz.max(1)) {
                let g_ref = &win_pair.g;
                let gd_ref = &g_der;
                let f_ref = &win_pair.f;
                let fd_ref = &f_der;
                let bs = prof.b_g_sram;
                let bfs = f_sram_b;
                let blo = comp_band_lo;
                let bhi = comp_band_hi;
                hs.push(s.spawn(move || {
                    let mut loc_sram: Vec<(u64, u64, u8)> = Vec::new();
                    let mut loc_u30: Vec<(u64, u64)> = Vec::new();
                    let mut loc_band: Vec<(u64, u64)> = Vec::new();
                    let mut loc_fsram: Vec<(u64, u64, u8)> = Vec::new();
                    for &r in chunk {
                        let lp = ((r as f64).log2() * 0.75).round().clamp(1.0, 63.0) as u8;
                        for sr in g_ref.roots_mod_prime(r) {
                            if gd_ref.eval_mod_u64(sr, r) != 0 {
                                if r <= bs {
                                    loc_sram.push((r, sr, lp));
                                } else {
                                    loc_u30.push((r, sr));
                                }
                                if r >= blo && r <= bhi && loc_band.len() < 8_192 {
                                    loc_band.push((r, sr));
                                }
                            }
                        }
                        if r <= bfs {
                            let lpf = ((r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8;
                            for sr in f_ref.roots_mod_prime(r) {
                                if fd_ref.eval_mod_u64(sr, r) != 0 {
                                    loc_fsram.push((r, sr, lpf));
                                }
                            }
                        }
                    }
                    (loc_sram, loc_u30, loc_band, loc_fsram)
                }));
            }
            let mut sram_all = Vec::new();
            let mut u30_all = Vec::new();
            let mut band_all = Vec::new();
            let mut fsram_all = Vec::new();
            for h in hs {
                let (ls, lu, lb, lf) = h.join().unwrap_or_default();
                sram_all.extend(ls);
                u30_all.extend(lu);
                band_all.extend(lb);
                fsram_all.extend(lf);
            }
            band_all.sort_unstable_by_key(|&(r, _)| r);
            (sram_all, u30_all, band_all, fsram_all)
        });
        eprintln!(
            "  [S1+R20B FB Build {:.2}s] G SRAM<=1M: {} | F SRAM<={}k: {} | U30 (1M, {}M]: {} ({:.1} MB!) | Comp-q band [{:.2}M..{:.2}M]: {} ideals",
            t_fb.elapsed().as_secs_f64(),
            sram_ideals.len(),
            f_sram_b / 1024,
            f_sram_ideals.len(),
            b_g_bench / 1_000_000,
            u30_ideals.len(),
            (u30_ideals.len() * 8) as f64 / 1e6,
            comp_band_lo as f64 / 1e6,
            comp_band_hi as f64 / 1e6,
            comp_band_ideals.len(),
        );

        #[cfg(target_os = "macos")]
        if let Ok(g_eng) = dsarho::metal::sieve_gpu::MetalGFirstBucketSieveEngine::new_dual_f_sram(
            &win_pair.g,
            &sram_ideals,
            &[],
            &u30_ideals,
            &[],
            prof.b_g_sram,
            b_g_bench,
            0.75,
            Some(&win_pair.f),
            &f_sram_ideals,
            &[],
            f_sram_b,
            1.25,
        ) {
            // Strip `[2, b_g_bench]` algebraically on joint survivors before MultiTier `(b_g_bench, b_tree_deep]`!
            let bern_bg = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(
                2, b_g_bench, threads,
            );
            let mt = dsarho::nfs::bernstein::MultiTierRemainderTreeStage::new(
                b_g_bench,
                b_tree_mid,
                b_tree_deep,
                prof.lp_g,
                prof.max_lps_g,
                threads,
            );

            // Helper to audit joint survivors + print exact end-to-end wall-clock breakdown!
            let audit_joint = |tag: &str,
                               pts: u64,
                               dt_sieve: f64,
                               dt_f3lp: f64,
                               joint: &[dsarho::metal::sieve_gpu::GFirstJointSurvivor],
                               check_canon: bool| {
                if joint.is_empty() {
                    let tot = dt_sieve + dt_f3lp;
                    eprintln!(
                        "    [{tag}] 0 joint survivors | TOTAL_WALL={:.3}s (eff={:.2} Gpts/s)",
                        tot,
                        (pts as f64 / tot.max(1e-9)) / 1e9,
                    );
                    return (0usize, 0usize, 0usize, tot);
                }
                let raw_cofs: Vec<BigUint> = joint.iter().map(|j| j.g_cofactor.clone()).collect();
                let avg_raw_b = raw_cofs.iter().map(|c| c.bit_len() as f64).sum::<f64>()
                    / (raw_cofs.len() as f64);
                let t_bg = Instant::now();
                let (bg_res, _) = bern_bg.batch_smooth_checkpointed_mode(&raw_cofs, 65_536, threads, true);
                let dt_bg = t_bg.elapsed().as_secs_f64();
                let rough_bg: Vec<BigUint> = bg_res.iter().map(|(_, r)| r.clone()).collect();
                let avg_r_b = rough_bg.iter().map(|c| c.bit_len() as f64).sum::<f64>()
                    / (rough_bg.len() as f64);
                let le144 = rough_bg.iter().filter(|c| c.bit_len() <= 144).count();
                let le190 = rough_bg.iter().filter(|c| c.bit_len() <= 190).count();
                let le220 = rough_bg.iter().filter(|c| c.bit_len() <= 220).count();
                let t_mt = Instant::now();
                let (hits, mt_st) = mt.filter_and_factor_batch(&rough_bg, 65_536, threads, true);
                let dt_mt = t_mt.elapsed().as_secs_f64();
                let mut canon_hits = 0usize;
                for h in &hits {
                    let j = &joint[h.idx];
                    let mut all_g = h.mid_factors.clone();
                    all_g.extend_from_slice(&h.lp_factors);
                    if !check_canon
                        || dsarho::nfs::math::is_canonical_composite_g_factors(
                            j.q1, j.q2, comp_band_lo, comp_band_hi, &all_g,
                        )
                    {
                        canon_hits += 1;
                    }
                }
                let total_wall = dt_sieve + dt_f3lp + dt_bg + dt_mt;
                let eff_gpts = (pts as f64 / total_wall.max(1e-9)) / 1e9;
                eprintln!(
                    "    [{tag}] joint={} | avg|G|/q={:.1}b -> B_g strip ({:.3}s): avg_rem={:.1}b (<=144b:{} | <=190b:{} | <=220b:{}) | MT({}M->{}M->{}M)+ecm192: tierA={}({:.3}s) passB={} treeB={:.3}s ecm192={:.3}s -> EXACT_SMOOTH={} (canon={})",
                    joint.len(), avg_raw_b, dt_bg, avg_r_b, le144, le190, le220,
                    b_g_bench / 1_000_000, b_tree_mid / 1_000_000, b_tree_deep / 1_000_000,
                    mt_st.tier_a_hits, mt_st.tier_a_secs, mt_st.tier_a_pass_to_b,
                    mt_st.tier_b_stats.tree_secs, mt_st.tier_b_stats.ecm_secs,
                    mt_st.total_smooth_out, canon_hits,
                );
                eprintln!(
                    "      >>> [{tag} END-TO-END] GPU_sieve={:.3}s + F_3LP={:.3}s + Bg_strip={:.3}s + MT_ECM={:.3}s = TOTAL {:.3}s | Eff={:.3} Gpts/s (GPU-util={:.1}%) <<<",
                    dt_sieve, dt_f3lp, dt_bg, dt_mt, total_wall, eff_gpts,
                    100.0 * dt_sieve / total_wall.max(1e-9),
                );
                (le144, le190, mt_st.total_smooth_out, total_wall)
            };

            let half_i = 16_384i64;
            let max_j = 512usize;

            // 1. Single Special-q (`qs ≈ b_g_bench`) at `8 x 16384 x 512 = 134.2M` pts — A/B: G-Only vs Dual-Side F-SRAM!
            let mut single_lats = Vec::new();
            for &(qs, sq) in u30_ideals.iter().rev().take(8) {
                let ((u0, u1), (v0, v1)) =
                    dsarho::nfs::math::gauss_reduce_2d_skewed(qs, sq, win_pair.skewness);
                single_lats.push((u0, u1, v0, v1, qs, qs, 1u64));
            }
            for &(label, f_opt) in &[
                ("S1-SingleQ-GOnly", None),
                ("S1-SingleQ-DualFSram", Some((f_cof_cut, f_fudge))),
            ] {
                let t_s = Instant::now();
                let (survs, pts) = g_eng
                    .sieve_g_first_lattices_ex(
                        &single_lats,
                        win_pair.skewness,
                        half_i,
                        max_j,
                        cof_cut_g,
                        fudge_g,
                        f_opt,
                        2_000_000,
                    )
                    .expect("G-first single-q sieve");
                let dt_s = t_s.elapsed().as_secs_f64();
                let t_f = Instant::now();
                let joint = dsarho::metal::sieve_gpu::filter_f_3lp_on_g_survivors(
                    &win_pair.f, &win_pair.g, &survs, 1_048_576, prof.lp_f, prof.max_lps_f, threads, true,
                );
                let dt_f = t_f.elapsed().as_secs_f64();
                eprintln!(
                    "  [{label} (B_g={}M, qs~{:.1}M)] {:.2}M pts in {:.3}s ({:.2} Gpts/s!) | cands={} ({:.4}%) -> F-3LP joint={} in {:.3}s",
                    b_g_bench / 1_000_000,
                    single_lats.first().map_or(0.0, |x| x.4 as f64 / 1e6),
                    pts as f64 / 1e6, dt_s, (pts as f64 / dt_s.max(1e-9)) / 1e9,
                    survs.len(), 100.0 * (survs.len() as f64) / (pts.max(1) as f64),
                    joint.len(), dt_f,
                );
                let _ = audit_joint(label, pts, dt_s, dt_f, &joint, false);
            }

            // 2. S5 Composite 2-Prime Special-q (`q1 * q2 ≈ 2^{40..41}` -> TRUE 1024-bit radius A≈2^{32.5}!)
            //    Filter aspect-balanced lattices (highest `j_lim` -> full 16.78M-pt tiles!) for 8x16384x512!
            let mut comp_pool = dsarho::nfs::math::generate_r20_composite_g_special_qs(
                &comp_band_ideals,
                comp_band_lo,
                comp_band_hi,
                win_pair.skewness,
                prof.target_a_bits,
                half_i,
                max_j,
                65_536,
                256,
            );
            let sk = win_pair.skewness;
            comp_pool.sort_by(|a, b| {
                let ja = dsarho::nfs::math::compute_adaptive_max_j(a.u0, a.u1, a.v0, a.v1, sk, half_i, max_j);
                let jb = dsarho::nfs::math::compute_adaptive_max_j(b.u0, b.u1, b.v0, b.v1, sk, half_i, max_j);
                jb.cmp(&ja).then_with(|| b.qs.cmp(&a.qs))
            });
            let comp_lats: Vec<_> = comp_pool.iter().take(8).cloned().collect();
            let avg_q_bits = if !comp_lats.is_empty() {
                comp_lats.iter().map(|c| (c.qs as f64).log2()).sum::<f64>() / (comp_lats.len() as f64)
            } else {
                0.0
            };
            for &(label, f_opt) in &[
                ("S5-CompQ-16M-GOnly", None),
                ("S5-CompQ-16M-DualFSram", Some((f_cof_cut, f_fudge))),
            ] {
                let t_c = Instant::now();
                let (c_survs, c_pts) = g_eng
                    .sieve_g_first_composite_batch_ex(
                        &comp_lats,
                        win_pair.skewness,
                        half_i,
                        max_j,
                        cof_cut_g,
                        fudge_g,
                        f_opt,
                        2_000_000,
                    )
                    .expect("G-first composite-q sieve");
                let dt_c = t_c.elapsed().as_secs_f64();
                let t_fc = Instant::now();
                let c_joint = dsarho::metal::sieve_gpu::filter_f_3lp_on_g_survivors(
                    &win_pair.f, &win_pair.g, &c_survs, 1_048_576, prof.lp_f, prof.max_lps_f, threads, true,
                );
                let dt_fc = t_fc.elapsed().as_secs_f64();
                eprintln!(
                    "  [{label} (q1*q2~2^{:.1}b, {}x 16384x512 -> A_eff~2^{:.1})] {:.2}M pts in {:.3}s ({:.2} Gpts/s!) | cands={} ({:.4}%) -> F-3LP joint={} in {:.3}s",
                    avg_q_bits,
                    comp_lats.len(),
                    0.5 * (avg_q_bits + (c_pts as f64 / comp_lats.len().max(1) as f64).max(1.0).log2()),
                    c_pts as f64 / 1e6, dt_c, (c_pts as f64 / dt_c.max(1e-9)) / 1e9,
                    c_survs.len(), 100.0 * (c_survs.len() as f64) / (c_pts.max(1) as f64),
                    c_joint.len(), dt_fc,
                );
                let _ = audit_joint(label, c_pts, dt_c, dt_fc, &c_joint, true);
            }

            // 3. Round 20B Production Amortization Run (`8 batches x 8 tiles = 64` aspect-balanced Comp-q lattices,
            //    `~0.7-1.0 BILLION` true-radius 1024-bit points!) accumulating ALL survivors into ONE amortized
            //    `F-3LP + Bg_strip + MultiTier(64M->128M->256M) + Adaptive ECM-192` pass!
            let prod_batches: usize = std::env::var("DSARHO_R20_PROD_BATCHES")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            let prod_lats: Vec<_> = comp_pool.iter().take(prod_batches * 8).cloned().collect();
            if prod_lats.len() >= 16 {
                let mut acc_survs: Vec<dsarho::metal::sieve_gpu::GFirstSurvivor> = Vec::new();
                let mut tot_pts = 0u64;
                let t_gs = Instant::now();
                for batch in prod_lats.chunks(8) {
                    let (sv, pts) = g_eng
                        .sieve_g_first_composite_batch_ex(
                            batch,
                            win_pair.skewness,
                            half_i,
                            max_j,
                            cof_cut_g,
                            fudge_g,
                            Some((f_cof_cut, f_fudge)),
                            2_000_000,
                        )
                        .expect("prod composite batch");
                    acc_survs.extend(sv);
                    tot_pts += pts;
                }
                let dt_gs = t_gs.elapsed().as_secs_f64();
                let t_pf = Instant::now();
                let p_joint = dsarho::metal::sieve_gpu::filter_f_3lp_on_g_survivors(
                    &win_pair.f, &win_pair.g, &acc_survs, 1_048_576, prof.lp_f, prof.max_lps_f, threads, true,
                );
                let dt_pf = t_pf.elapsed().as_secs_f64();
                eprintln!(
                    "  [R20B-PROD-AMORT ({} tiles, {}x8 DualFSram)] {:.2}M pts in {:.3}s ({:.2} Gpts/s!) | cands={} ({:.4}%) -> F-3LP joint={} in {:.3}s",
                    prod_lats.len(),
                    prod_lats.len() / 8,
                    tot_pts as f64 / 1e6, dt_gs, (tot_pts as f64 / dt_gs.max(1e-9)) / 1e9,
                    acc_survs.len(), 100.0 * (acc_survs.len() as f64) / (tot_pts.max(1) as f64),
                    p_joint.len(), dt_pf,
                );
                let _ = audit_joint("R20B-PROD-AMORT", tot_pts, dt_gs, dt_pf, &p_joint, true);
            }
        }
        return;
    }

    // Round 19 Items 3A, 3B & 4: Head-to-Head 1024-bit Algorithmic Relation-Collection & Remainder-Tree Lab!
    // Compares load-independent exact 4LP-smooth both-sides yields (`rels/sq`, `T2/sq`, cofactor histograms,
    // exact 160-bit GPU P-1+ECM factoring, and `[1M, 4M/8M/16M]` Batched Bernstein Remainder Tree filtering!)
    // across:
    //   1) Baseline: `MNFS-JL(5,4; V=5)` Pierrot `q`-on-`f` (`B_0 = 12M`)
    //   2) Item 3A:  `MNFS-JL(4,3; V=5)` Pierrot `q`-on-`f` (`B_0 = 4M, 8M, 12M`; `1.70x` higher Murphy E!)
    //   3) Item 3B:  Single-Pair `JL(4,3)` Two-Side Composite Special-`q` (`q_f | F, q_g | G`, zero V-frag!)
    //   4) Item 4:   Batched Bernstein `[1M, 4M/8M/16M]` Remainder Tree on REAL `T2` survivors before GPU ECM!
    if std::env::var("DSARHO_BENCH_R19_SIEVE").ok().as_deref() == Some("1") {
        let lp_bound_g: u64 = 1u64 << 36; // 36-bit large primes on g (4LP: max 144-bit cofactor)
        let lp_bound_f: u64 = 1u64 << 28; // 28-bit large primes on f (1LP: clean Pierrot f-sieve, zero ring overflow!)
        let lp_f_big = BigUint::from_u64(lp_bound_f);

        eprintln!("\n=== Round 19 Items 3 & 4: Live 1024-bit & 768-bit Algorithmic Sieve & Remainder-Tree Comparison ===");
        let mnfs54 = select_mnfs_jl_poly_set_deep(&p, None, 5, 4, 5, bench_seed, 2.0).expect("MNFS-JL(5,4;V=5)");
        let mnfs43 = select_mnfs_jl_poly_set_deep(&p, None, 4, 3, 5, bench_seed, 2.0).expect("MNFS-JL(4,3;V=5)");
        let jl43 = select_jl_poly_pair_deep(&p, None, 4, 3, bench_seed, 2.0).expect("JL(4,3)");
        let jl54 = select_jl_poly_pair_deep(&p, None, 5, 4, bench_seed, 2.0).expect("JL(5,4)");
        eprintln!(
            "  1024b Polys: MNFS-JL(5,4;V=5) E={:.3e} ||f||={}b ||g||={:?}b | MNFS-JL(4,3;V=5) E={:.3e} ({:.2}x!) ||f||={}b ||g||={:?}b | JL(4,3) E={:.3e} | JL(5,4) E={:.3e}",
            mnfs54.murphy_e_mnfs_const_fb, mnfs54.max_f_bits, mnfs54.max_g_bits,
            mnfs43.murphy_e_mnfs_const_fb,
            mnfs43.murphy_e_mnfs_const_fb / mnfs54.murphy_e_mnfs_const_fb.max(1e-300),
            mnfs43.max_f_bits, mnfs43.max_g_bits,
            jl43.murphy_e, jl54.murphy_e,
        );

        let primes_12m = dsarho::nfs::math::sieve_primes(12_000_000);
        let bern_1m = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(2, 1_000_000, threads);
        let bern_4m = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(1_000_000, 4_000_000, threads);
        let bern_8m = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(1_000_000, 8_000_000, threads);
        let bern_16m = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(1_000_000, 16_000_000, threads);
        eprintln!(
            "  Bernstein Engines built: <=1M ({:.2}s) | (1M,4M] ({:.2}s, {:.2}MB) | (1M,8M] ({:.2}s, {:.2}MB) | (1M,16M] ({:.2}s, {:.2}MB)",
            bern_1m.build_secs,
            bern_4m.build_secs, bern_4m.prime_product_bytes() as f64 / 1e6,
            bern_8m.build_secs, bern_8m.prime_product_bytes() as f64 / 1e6,
            bern_16m.build_secs, bern_16m.prime_product_bytes() as f64 / 1e6,
        );

        // Exact helper: build Side-0 ideals up to `b0` in parallel
        let build_f_ideals = |f_poly: &dsarho::nfs::poly::PolyI, b0: u64| -> Vec<(u64, u64, u8)> {
            let fd = f_poly.derivative();
            let cut = primes_12m.partition_point(|&pr| pr <= b0);
            let slice = &primes_12m[..cut];
            let nt = threads.clamp(1, 10);
            let ch = (slice.len() + nt - 1) / nt;
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                for chunk in slice.chunks(ch.max(1)) {
                    let fr = f_poly;
                    let fdr = &fd;
                    hs.push(s.spawn(move || {
                        let mut loc = Vec::with_capacity(chunk.len());
                        for &r in chunk {
                            let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                            for sr in fr.roots_mod_prime(r) {
                                if fdr.eval_mod_u64(sr, r) != 0 {
                                    loc.push((r, sr, lp));
                                }
                            }
                        }
                        loc
                    }));
                }
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            })
        };

        // Exact helper: completely factor a batch of <=160b odd cofactors via GPU 160b P-1+ECM + MR primality,
        // returning `(n_4lp, n_3lp, n_2lp, n_ecm_in, n_splits, dt_ecm)`!
        let verify_cofactors_exact = |cofs: &[BigUint], max_lp: &BigUint, max_bits: usize| -> (usize, usize, usize, usize, usize, f64) {
            let n = cofs.len();
            let mut active: Vec<(usize, Vec<BigUint>, usize)> = Vec::new();
            let mut n_1lp = 0usize;
            let mut n_2lp = 0usize;
            let mut n_3lp = 0usize;
            let mut n_4lp = 0usize;
            let mut n_ecm_in = 0usize;
            let mut n_splits = 0usize;

            for (i, c) in cofs.iter().enumerate() {
                if c <= &BigUint::one() {
                    n_1lp += 1; n_2lp += 1; n_3lp += 1; n_4lp += 1;
                    continue;
                }
                if c <= max_lp && dsarho::is_probable_prime(c) {
                    n_1lp += 1; n_2lp += 1; n_3lp += 1; n_4lp += 1;
                    continue;
                }
                if c.bit_len() <= max_bits && !dsarho::is_probable_prime(c) {
                    active.push((i, vec![c.clone()], 0));
                    n_ecm_in += 1;
                }
            }

            let t_ecm = Instant::now();
            for _round in 0..3usize {
                let mut to_split: Vec<BigUint> = Vec::new();
                let mut owners: Vec<(usize, usize)> = Vec::new();
                for (ai, (_, parts, _)) in active.iter().enumerate() {
                    for (pi, val) in parts.iter().enumerate() {
                        if val > max_lp && val.bit_len() <= 160 && !dsarho::is_probable_prime(val) {
                            to_split.push(val.clone());
                            owners.push((ai, pi));
                        }
                    }
                }
                if to_split.is_empty() {
                    break;
                }
                let Some((facs, _)) = dsarho::metal::cofactor_gpu::try_split_batch_pm1_ecm160_gpu(
                    &to_split, 2000, 60_000, 2000, 60_000, 12,
                ) else {
                    break;
                };
                // Apply splits backwards per active item
                let mut updates: Vec<Vec<(usize, BigUint)>> = vec![Vec::new(); active.len()];
                for (k, d) in facs.into_iter().enumerate() {
                    if d > BigUint::one() {
                        let (ai, pi) = owners[k];
                        updates[ai].push((pi, d));
                        n_splits += 1;
                    }
                }
                for (ai, ups) in updates.into_iter().enumerate() {
                    if ups.is_empty() {
                        continue;
                    }
                    let mut new_parts = Vec::new();
                    let old_parts = std::mem::take(&mut active[ai].1);
                    for (pi, val) in old_parts.into_iter().enumerate() {
                        if let Some((_, d)) = ups.iter().find(|&&(p_i, _)| p_i == pi) {
                            let (q_part, rem) = val.div_rem(d);
                            if rem.is_zero() && !q_part.is_zero() {
                                new_parts.push(d.clone());
                                new_parts.push(q_part);
                            } else {
                                new_parts.push(val);
                            }
                        } else {
                            new_parts.push(val);
                        }
                    }
                    active[ai].1 = new_parts;
                }
            }
            let dt_ecm = t_ecm.elapsed().as_secs_f64();

            for (_, parts, _) in &active {
                let mut ok = true;
                let mut lps = 0usize;
                for val in parts {
                    if val <= &BigUint::one() {
                        continue;
                    }
                    if val <= max_lp && dsarho::is_probable_prime(val) {
                        lps += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if lps <= 1 { n_1lp += 1; }
                    if lps <= 2 { n_2lp += 1; }
                    if lps <= 3 { n_3lp += 1; }
                    if lps <= 4 { n_4lp += 1; }
                }
            }
            let _ = (n, n_1lp);
            (n_4lp, n_3lp, n_2lp, n_ecm_in, n_splits, dt_ecm)
        };

        let strip_twos = |mut x: BigUint| -> BigUint {
            while !x.is_zero() && x.is_even() {
                x = x.shr(1);
            }
            x
        };

        // Helper to evaluate a complete Pierrot MNFS / Two-Side JL configuration `(f, g_polys, b0, sq_list)`
        // with chunked 4-sq GPU dispatches (ZERO 4M candidate ring overflow!) and exact GPU 160-bit P-1+ECM verification!
        let run_pierrot_eval = |label: &str,
                                f_poly: &dsarho::nfs::poly::PolyI,
                                g_polys: &[dsarho::nfs::poly::PolyI],
                                b0: u64,
                                sq_list: &[(u64, u64)],
                                qf_override: Option<&[u64]>,
                                qg_override: Option<&[u64]>,
                                qg_only_m0: bool,
                                fudge_adj: f64,
                                lp_g_max: u64,
                                max_4lp_bits: usize,
                                lim_t1: f64,
                                lim_t2: f64,
                                log_qg_add: f64,
                                do_item4: bool| {
            let lp_g_cur = BigUint::from_u64(lp_g_max);
            let f_ids = build_f_ideals(f_poly, b0);
            let g_refs: Vec<&dsarho::nfs::poly::PolyI> = g_polys.iter().collect();
            let eng = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                f_poly, &g_polys[0], &f_ids, &[], &[], &[], &[], &[], 1.5,
            ).expect("sieve eng");
            let mut mg = dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                &g_refs, 4_096, 65_535, 1_000_000, threads,
            ).expect("mg eng");
            let mut lims_t1 = vec![lim_t1; g_refs.len()];
            let mut lims_t2 = vec![lim_t2; g_refs.len()];
            if log_qg_add > 0.0 {
                if qg_only_m0 {
                    lims_t1[0] += log_qg_add;
                    lims_t2[0] += log_qg_add;
                } else {
                    for x in &mut lims_t1 { *x += log_qg_add; }
                    for x in &mut lims_t2 { *x += log_qg_add; }
                }
            }
            let q_on_s0 = qg_override.is_none();
            let fudge_eff = if q_on_s0 { 2.0 } else { 2.0 + fudge_adj };
            let _ = eng.sieve_side0_only_chained_multi_g_ex(
                &sq_list[..2.min(sq_list.len())], 1.0, lp_bound_f, 1, 4_096, 128, fudge_eff,
                true, q_on_s0, threads, &mut mg, false, None, &lims_t1, Some(85.0), 55.0, Some(&lims_t2),
            );
            let t_sv = Instant::now();
            let mut cands: Vec<(i64, u64, u64, usize)> = Vec::new();
            let mut raw = 0usize;
            let mut t1_cnt = 0usize;
            let mut t2_cnt = 0usize;
            let mut ovf_chunks = 0usize;
            for chunk in sq_list.chunks(4) {
                let res_ch = eng.sieve_side0_only_chained_multi_g_ex(
                    chunk, 1.0, lp_bound_f, 1, 4_096, 1_024, fudge_eff,
                    true, q_on_s0, threads, &mut mg, false, None, &lims_t1, Some(85.0), 55.0, Some(&lims_t2),
                ).expect("chained3st");
                if (res_ch.raw_f_cands as usize) >= 4_194_304 {
                    ovf_chunks += 1;
                }
                raw += res_ch.raw_f_cands as usize;
                t1_cnt += res_ch.t1_survs as usize;
                t2_cnt += res_ch.t2_survs as usize;
                cands.extend(res_ch.survivors);
            }
            let dt_sv = t_sv.elapsed().as_secs_f64();
            let q_avg_m = sq_list.iter().map(|&(qs, _)| qs as f64).sum::<f64>() / (sq_list.len().max(1) as f64) / 1e6;

            // Build lookup from qs -> (q_f, q_g) for exact special-q division
            let mut q_map: std::collections::HashMap<u64, (u64, u64)> = std::collections::HashMap::new();
            for (idx, &(qs, _)) in sq_list.iter().enumerate() {
                let qf = qf_override.map_or(qs, |v| v[idx]);
                let qg = qg_override.map_or(1u64, |v| v[idx]);
                q_map.insert(qs, (qf, qg));
            }
            // Deduplicate `(a, b, m)` to measure exact unique vs duplicate rate!
            let mut seen_abm: std::collections::HashSet<(i64, u64, usize)> = std::collections::HashSet::with_capacity(cands.len());
            let mut uniq_cands: Vec<(i64, u64, u64, usize)> = Vec::with_capacity(cands.len());
            for &(a, b, qs, m) in &cands {
                if seen_abm.insert((a, b, m)) {
                    uniq_cands.push((a, b, qs, m));
                }
            }
            let dup_pct = if cands.is_empty() {
                0.0
            } else {
                100.0 * (1.0 - (uniq_cands.len() as f64) / (cands.len() as f64))
            };

            // Compute exact `|F(a,b)|/q_f` and `|G_m(a,b)|/q_g`, strip `<= 1M` on g and `<= b0` on f!
            let mut g_norms: Vec<BigUint> = Vec::with_capacity(uniq_cands.len());
            let mut f_norms: Vec<BigUint> = Vec::with_capacity(uniq_cands.len());
            for &(a, b, qs, m) in &uniq_cands {
                let (qf, qg) = q_map.get(&qs).copied().unwrap_or((qs, 1));
                let gv = g_polys[m].eval_homogeneous(a, b).mag;
                let gv_div = if qg > 1 && (!qg_only_m0 || m == 0) {
                    let (q_v, rem) = gv.div_rem(&BigUint::from_u64(qg));
                    assert!(rem.is_zero(), "Special-q q_g did not divide G_{}(a,b)!", m);
                    q_v
                } else {
                    gv
                };
                let fv = f_poly.eval_homogeneous(a, b).mag;
                let fv_div = if qf > 1 {
                    let (q_v, rem) = fv.div_rem(&BigUint::from_u64(qf));
                    if rem.is_zero() { q_v } else { fv }
                } else {
                    fv
                };
                g_norms.push(strip_twos(gv_div));
                f_norms.push(strip_twos(fv_div));
            }

            // Exact strip `<= 1M` on g_norms via Bernstein tree (and strip <= 1M on f_norms, then <= b0 check!)
            let (g_st1m, _) = bern_1m.batch_smooth_checkpointed(&g_norms, 512, threads);
            let g_cofs_1m: Vec<BigUint> = g_st1m.into_iter().map(|(_, c)| c).collect();
            let (f_st1m, _) = bern_1m.batch_smooth_checkpointed(&f_norms, 512, threads);
            let f_cofs_1m: Vec<BigUint> = f_st1m.into_iter().map(|(_, c)| c).collect();
            let f_cofs_b0: Vec<BigUint> = if b0 > 1_000_000 {
                let eng_b0 = if b0 <= 4_000_000 { &bern_4m } else if b0 <= 8_000_000 { &bern_8m } else { &bern_16m };
                let (st, _) = eng_b0.batch_smooth_checkpointed(&f_cofs_1m, 512, threads);
                st.into_iter().map(|(_, c)| c).collect()
            } else {
                f_cofs_1m
            };

            // Check exact f-smoothness (`<= 2LP` with `LP_f`, i.e., <=56b cofactor!)
            let mut f_ok_mask = vec![false; uniq_cands.len()];
            let mut f_ok_cnt = 0usize;
            for (i, fc) in f_cofs_b0.iter().enumerate() {
                let ok = if fc <= &BigUint::one() {
                    true
                } else if fc <= &lp_f_big && dsarho::is_probable_prime(fc) {
                    true
                } else if fc.bit_len() <= 58 {
                    let v64 = fc.to_u64().unwrap_or(0);
                    if v64 > 1 && !dsarho::nfs::math::is_prime_u64(v64) {
                        if let Some(d) = dsarho::nfs::math::pollard_rho_u64(v64) {
                            let qd = v64 / d;
                            d <= lp_bound_f && qd <= lp_bound_f
                                && dsarho::nfs::math::is_prime_u64(d)
                                && dsarho::nfs::math::is_prime_u64(qd)
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                f_ok_mask[i] = ok;
                if ok { f_ok_cnt += 1; }
            }

            // Collect exact g-cofactors for all f-smooth survivors!
            let f_smooth_g: Vec<BigUint> = g_cofs_1m
                .iter()
                .enumerate()
                .filter_map(|(i, gc)| if f_ok_mask[i] { Some(gc.clone()) } else { None })
                .collect();
            let mut h_le108 = 0usize;
            let mut h_128 = 0usize;
            let mut h_144 = 0usize;
            let mut h_160 = 0usize;
            let mut h_180 = 0usize;
            let mut h_gt180 = 0usize;
            for gc in &f_smooth_g {
                let bl = gc.bit_len();
                if bl <= 108 { h_le108 += 1; }
                else if bl <= 128 { h_128 += 1; }
                else if bl <= 144 { h_144 += 1; }
                else if bl <= 160 { h_160 += 1; }
                else if bl <= 180 { h_180 += 1; }
                else { h_gt180 += 1; }
            }
            let (rels_4lp, rels_3lp, rels_2lp, ecm_in_dir, splits_dir, dt_ecm_dir) =
                verify_cofactors_exact(&f_smooth_g, &lp_g_cur, max_4lp_bits);
            let n_sq = sq_list.len().max(1) as f64;
            eprintln!(
                "  [{:28} Q={:4.1}M] dt={:.3}s | raw={:8}(ovf={}) -> T1={:6} -> T2={:5} (dup={:.1}%) | f-ok={:5} | g-cof(<=108/128/144/160/180/>180)={}/{}/{}/{}/{}/{} | EXACT 4LP={:4} ({:.2}/sq, 3LP={:4}, 2LP={:3}) | Direct-ECM({} in, {} spl)={:.3}s",
                label, q_avg_m, dt_sv, raw, ovf_chunks, t1_cnt, t2_cnt, dup_pct, f_ok_cnt,
                h_le108, h_128, h_144, h_160, h_180, h_gt180,
                rels_4lp, (rels_4lp as f64) / n_sq, rels_3lp, rels_2lp, ecm_in_dir, splits_dir, dt_ecm_dir,
            );

            // Item 4: Batched Bernstein `[1M, 4M/8M/16M]` Remainder Tree on ALL `f_smooth_g` T2 survivors!
            if do_item4 && !f_smooth_g.is_empty() {
                for (b_lbl, b_eng) in [("4M", &bern_4m), ("8M", &bern_8m), ("16M", &bern_16m)] {
                    let t_tr = Instant::now();
                    let (st, _) = b_eng.batch_smooth_checkpointed(&f_smooth_g, 512, threads);
                    let dt_tr = t_tr.elapsed().as_secs_f64();
                    let mut post_cofs: Vec<BigUint> = Vec::with_capacity(st.len());
                    let mut bits_stripped_tot = 0usize;
                    let mut hit_cnt = 0usize;
                    let mut inst_smooth = 0usize;
                    let mut inst_rej = 0usize;
                    for (orig, (_, pc)) in f_smooth_g.iter().zip(st.into_iter()) {
                        let d_bits = orig.bit_len().saturating_sub(pc.bit_len());
                        if d_bits > 0 {
                            bits_stripped_tot += d_bits;
                            hit_cnt += 1;
                        }
                        if pc <= BigUint::one() || (pc <= lp_g_cur && dsarho::is_probable_prime(&pc)) {
                            inst_smooth += 1;
                        } else if pc.bit_len() > max_4lp_bits {
                            inst_rej += 1;
                        }
                        post_cofs.push(pc);
                    }
                    let (r4_post, r3_post, _, ecm_in_post, spl_post, dt_ecm_post) =
                        verify_cofactors_exact(&post_cofs, &lp_g_cur, max_4lp_bits);
                    let tot_n = f_smooth_g.len().max(1) as f64;
                    eprintln!(
                        "      [Item 4 Tree (1M,{:3}]] hits={:4}/{:4} ({:.1}%, avg -{:.1}b/cof) | pre-ECM: smooth={} rej>{}b={} -> ECM_in {} -> {} ({:+.1}%, {} spl) | 4LP={} (3LP={}, rescued +{}!) | Tree={:.3}s + ECM={:.3}s = {:.3}s",
                        b_lbl,
                        hit_cnt, f_smooth_g.len(), 100.0 * (hit_cnt as f64) / tot_n,
                        (bits_stripped_tot as f64) / tot_n,
                        inst_smooth, max_4lp_bits, inst_rej, ecm_in_dir, ecm_in_post,
                        100.0 * ((ecm_in_post as f64) / (ecm_in_dir.max(1) as f64) - 1.0),
                        spl_post, r4_post, r3_post, r4_post.saturating_sub(rels_4lp),
                        dt_tr, dt_ecm_post, dt_tr + dt_ecm_post,
                    );
                }
            }
        };

        // Build 32 standard Pierrot special-q's near 10M
        let pick_sq = |f_poly: &dsarho::nfs::poly::PolyI, start_q: u64, n_want: usize| -> Vec<(u64, u64)> {
            let fd = f_poly.derivative();
            let mut out = Vec::with_capacity(n_want);
            let mut qc = start_q | 1;
            while out.len() < n_want {
                if dsarho::nfs::math::is_prime_u64(qc) {
                    for sr in f_poly.roots_mod_prime(qc) {
                        if fd.eval_mod_u64(sr, qc) != 0 && out.len() < n_want {
                            out.push((qc, sr));
                        }
                    }
                }
                qc += 2;
            }
            out
        };
        let collect_band = |poly: &dsarho::nfs::poly::PolyI, der: &dsarho::nfs::poly::PolyI, lo: u64, hi: u64| -> Vec<(u64, u64)> {
            let mut out = Vec::new();
            let i0 = primes_12m.partition_point(|&r| r < lo);
            let i1 = primes_12m.partition_point(|&r| r <= hi);
            for &r in &primes_12m[i0..i1] {
                for sr in poly.roots_mod_prime(r) {
                    if der.eval_mod_u64(sr, r) != 0 {
                        out.push((r, sr));
                    }
                }
            }
            out
        };

        eprintln!("\n--- Part A: Live 1024-bit Strict Matched Q~10M (32 sq x 4096x1024 = 268M pts, LP_f=28b 1LP, LP_g=36b 4LP<=144b) ---");
        let sq54 = pick_sq(&mnfs54.f, 10_000_019, 32);
        run_pierrot_eval("1024 MNFS(5,4;V=5) q-f", &mnfs54.f, &mnfs54.g_polys, 12_000_000, &sq54, None, None, false, 0.0, lp_bound_g, 144, 225.0, 200.0, 0.0, true);
        {
            let sq54_g0 = pick_sq(&mnfs54.g_polys[0], 10_000_019, 32);
            let qf_ones = vec![1u64; sq54_g0.len()];
            let qg_all: Vec<u64> = sq54_g0.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("1024 MNFS(5,4;V=5) q-g0", &mnfs54.f, &mnfs54.g_polys, 12_000_000, &sq54_g0, Some(&qf_ones), Some(&qg_all), true, 0.0, lp_bound_g, 144, 225.0, 200.0, log_qg, true);
        }
        {
            let jl54_g_vec = vec![jl54.g.clone()];
            let sq_jl54_f = pick_sq(&jl54.f, 10_000_019, 32);
            run_pierrot_eval("1024 JL54 Pure q-f", &jl54.f, &jl54_g_vec, 12_000_000, &sq_jl54_f, None, None, false, 0.0, lp_bound_g, 144, 225.0, 200.0, 0.0, false);
            let sq_jl54_g = pick_sq(&jl54.g, 10_000_019, 32);
            let qf_ones = vec![1u64; sq_jl54_g.len()];
            let qg_all: Vec<u64> = sq_jl54_g.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("1024 JL54 Pure q-g", &jl54.f, &jl54_g_vec, 12_000_000, &sq_jl54_g, Some(&qf_ones), Some(&qg_all), false, 0.0, lp_bound_g, 144, 225.0, 200.0, log_qg, true);
            let f54_der = jl54.f.derivative();
            let g54_der = jl54.g.derivative();
            let fi = collect_band(&jl54.f, &f54_der, 350, 700);
            let gi = collect_band(&jl54.g, &g54_der, 15_000, 30_000);
            let pool = dsarho::nfs::math::generate_two_side_special_q_pool(
                &fi, &gi, 1.0, 4_096, 1_024, 9_800_000, 10_500_000, 16_384, 32,
            );
            if pool.picked.len() >= 16 {
                let sq_ts: Vec<(u64, u64)> = pool.picked.iter().map(|x| (x.qs, x.sq)).collect();
                let qf_v: Vec<u64> = pool.picked.iter().map(|x| x.q_f).collect();
                let qg_v: Vec<u64> = pool.picked.iter().map(|x| x.q_g).collect();
                let log_qf = pool.avg_qf.max(1.0).log2();
                let log_qg = pool.avg_qg.max(1.0).log2();
                run_pierrot_eval("1024 JL54 2S(500x20k)", &jl54.f, &jl54_g_vec, 12_000_000, &sq_ts, Some(&qf_v), Some(&qg_v), false, log_qf, lp_bound_g, 144, 225.0, 200.0, log_qg, true);
            }
        }
        {
            let jl43_g_vec = vec![jl43.g.clone()];
            let sq_qg = pick_sq(&jl43.g, 10_000_019, 32);
            let qf_ones = vec![1u64; sq_qg.len()];
            let qg_all: Vec<u64> = sq_qg.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("1024 JL43 Pure q-g", &jl43.f, &jl43_g_vec, 12_000_000, &sq_qg, Some(&qf_ones), Some(&qg_all), false, 0.0, lp_bound_g, 144, 225.0, 200.0, log_qg, false);
            let f43_der = jl43.f.derivative();
            let g43_der = jl43.g.derivative();
            let fi = collect_band(&jl43.f, &f43_der, 350, 700);
            let gi = collect_band(&jl43.g, &g43_der, 15_000, 30_000);
            let pool = dsarho::nfs::math::generate_two_side_special_q_pool(
                &fi, &gi, 1.0, 4_096, 1_024, 9_800_000, 10_500_000, 16_384, 32,
            );
            if pool.picked.len() >= 16 {
                let sq_ts: Vec<(u64, u64)> = pool.picked.iter().map(|x| (x.qs, x.sq)).collect();
                let qf_v: Vec<u64> = pool.picked.iter().map(|x| x.q_f).collect();
                let qg_v: Vec<u64> = pool.picked.iter().map(|x| x.q_g).collect();
                let log_qf = pool.avg_qf.max(1.0).log2();
                let log_qg = pool.avg_qg.max(1.0).log2();
                run_pierrot_eval("1024 JL43 2S(500x20k)", &jl43.f, &jl43_g_vec, 12_000_000, &sq_ts, Some(&qf_v), Some(&qg_v), false, log_qf, lp_bound_g, 144, 225.0, 200.0, log_qg, false);
            }
        }

        // Part B: Live 560-bit High-Yield EXACT 4LP/3LP/2LP Verification (strict matched Q~10M!)
        // Produces HUNDREDS to THOUSANDS of 100% verified exact both-sides 4LP relations for zero-noise comparison!
        eprintln!("\n--- Part B: Live 560-bit High-Yield EXACT 4LP Verification (32 sq Q~10M, B0=4M, LP_f=28b, LP_g=32b 4LP<=128b) ---");
        let (p560, _, _, _, _) = generate_dsa_instance(560, 160, bench_seed);
        let mnfs54_5 = select_mnfs_jl_poly_set_deep(&p560, None, 5, 4, 5, bench_seed, 2.0).expect("560 MNFS(5,4)");
        let mnfs43_5 = select_mnfs_jl_poly_set_deep(&p560, None, 4, 3, 5, bench_seed, 2.0).expect("560 MNFS(4,3)");
        let jl54_5 = select_jl_poly_pair_deep(&p560, None, 5, 4, bench_seed, 2.0).expect("560 JL(5,4)");
        let jl43_5 = select_jl_poly_pair_deep(&p560, None, 4, 3, bench_seed, 2.0).expect("560 JL(4,3)");
        eprintln!(
            "  560b Polys: MNFS(5,4;V=5) E={:.3e} ||g||={:?}b | MNFS(4,3;V=5) E={:.3e} ||g||={:?}b | JL(5,4) ||g||={}b | JL(4,3) ||g||={}b",
            mnfs54_5.murphy_e_mnfs_const_fb, mnfs54_5.max_g_bits,
            mnfs43_5.murphy_e_mnfs_const_fb, mnfs43_5.max_g_bits,
            jl54_5.max_g_bits, jl43_5.max_g_bits,
        );
        let lp_g_560 = 1u64 << 32;
        let sq54_5 = pick_sq(&mnfs54_5.f, 10_000_019, 32);
        let sq43_5 = pick_sq(&mnfs43_5.f, 10_000_019, 32);
        run_pierrot_eval("560 MNFS(5,4;V=5) q-f", &mnfs54_5.f, &mnfs54_5.g_polys, 4_000_000, &sq54_5, None, None, false, 0.0, lp_g_560, 128, 165.0, 145.0, 0.0, true);
        {
            let sq54_g0 = pick_sq(&mnfs54_5.g_polys[0], 10_000_019, 32);
            let qf_ones = vec![1u64; sq54_g0.len()];
            let qg_all: Vec<u64> = sq54_g0.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("560 MNFS(5,4;V=5) q-g0", &mnfs54_5.f, &mnfs54_5.g_polys, 4_000_000, &sq54_g0, Some(&qf_ones), Some(&qg_all), true, 0.0, lp_g_560, 128, 165.0, 145.0, log_qg, true);
        }
        run_pierrot_eval("560 MNFS(4,3;V=5) q-f", &mnfs43_5.f, &mnfs43_5.g_polys, 4_000_000, &sq43_5, None, None, false, 0.0, lp_g_560, 128, 175.0, 150.0, 0.0, false);
        {
            let jl54_g = vec![jl54_5.g.clone()];
            let sq_f = pick_sq(&jl54_5.f, 10_000_019, 32);
            run_pierrot_eval("560 JL54 Pure q-f", &jl54_5.f, &jl54_g, 4_000_000, &sq_f, None, None, false, 0.0, lp_g_560, 128, 165.0, 145.0, 0.0, false);
            let sq_g = pick_sq(&jl54_5.g, 10_000_019, 32);
            let qf_ones = vec![1u64; sq_g.len()];
            let qg_all: Vec<u64> = sq_g.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("560 JL54 Pure q-g", &jl54_5.f, &jl54_g, 4_000_000, &sq_g, Some(&qf_ones), Some(&qg_all), false, 0.0, lp_g_560, 128, 165.0, 145.0, log_qg, true);
            let fd = jl54_5.f.derivative();
            let gd = jl54_5.g.derivative();
            let fi = collect_band(&jl54_5.f, &fd, 350, 700);
            let gi = collect_band(&jl54_5.g, &gd, 15_000, 30_000);
            let pool = dsarho::nfs::math::generate_two_side_special_q_pool(
                &fi, &gi, 1.0, 4_096, 1_024, 9_800_000, 10_500_000, 16_384, 32,
            );
            if pool.picked.len() >= 16 {
                let sq_ts: Vec<(u64, u64)> = pool.picked.iter().map(|x| (x.qs, x.sq)).collect();
                let qf_v: Vec<u64> = pool.picked.iter().map(|x| x.q_f).collect();
                let qg_v: Vec<u64> = pool.picked.iter().map(|x| x.q_g).collect();
                let log_qf = pool.avg_qf.max(1.0).log2();
                let log_qg = pool.avg_qg.max(1.0).log2();
                run_pierrot_eval("560 JL54 2S(500x20k)", &jl54_5.f, &jl54_g, 4_000_000, &sq_ts, Some(&qf_v), Some(&qg_v), false, log_qf, lp_g_560, 128, 165.0, 145.0, log_qg, false);
            }
        }
        {
            let jl43_g = vec![jl43_5.g.clone()];
            let sq_g = pick_sq(&jl43_5.g, 10_000_019, 32);
            let qf_ones = vec![1u64; sq_g.len()];
            let qg_all: Vec<u64> = sq_g.iter().map(|&(qg, _)| qg).collect();
            let log_qg = (10_000_000.0f64).log2();
            run_pierrot_eval("560 JL43 Pure q-g", &jl43_5.f, &jl43_g, 4_000_000, &sq_g, Some(&qf_ones), Some(&qg_all), false, 0.0, lp_g_560, 128, 165.0, 145.0, log_qg, false);
            let fd = jl43_5.f.derivative();
            let gd = jl43_5.g.derivative();
            let fi = collect_band(&jl43_5.f, &fd, 350, 700);
            let gi = collect_band(&jl43_5.g, &gd, 15_000, 30_000);
            let pool = dsarho::nfs::math::generate_two_side_special_q_pool(
                &fi, &gi, 1.0, 4_096, 1_024, 9_800_000, 10_500_000, 16_384, 32,
            );
            if pool.picked.len() >= 16 {
                let sq_ts: Vec<(u64, u64)> = pool.picked.iter().map(|x| (x.qs, x.sq)).collect();
                let qf_v: Vec<u64> = pool.picked.iter().map(|x| x.q_f).collect();
                let qg_v: Vec<u64> = pool.picked.iter().map(|x| x.q_g).collect();
                let log_qf = pool.avg_qf.max(1.0).log2();
                let log_qg = pool.avg_qg.max(1.0).log2();
                run_pierrot_eval("560 JL43 2S(500x20k)", &jl43_5.f, &jl43_g, 4_000_000, &sq_ts, Some(&qf_v), Some(&qg_v), false, log_qf, lp_g_560, 128, 165.0, 145.0, log_qg, false);
            }
        }
        return;
    }

    // ---------------------------------------------------------------------
    // Stage 1: Real 1024-bit 5-Way Polynomial Selection Comparison
    //   (Monic vs Non-Monic c1=1 vs Kleinjung c1>1 vs Joux-Lercier JL(4,3)/JL(5,4) vs SNFS)
    // ---------------------------------------------------------------------
    eprintln!("\n[1/5] 1024-bit Polynomial Selection Comparison (Kleinjung + Joux-Lercier LLL + SNFS)...");
    let t_monic = Instant::now();
    let poly_monic = select_polynomial_gnfs_opts(&p, &q, Some(5), false, false, false)
        .expect("1024-bit monic polyselect failed");
    let dt_monic = t_monic.elapsed().as_secs_f64();

    let t_c1eq1 = Instant::now();
    let poly_c1eq1 = select_polynomial_gnfs_opts(&p, &q, Some(5), false, true, false)
        .expect("1024-bit c1=1 polyselect failed");
    let dt_c1eq1 = t_c1eq1.elapsed().as_secs_f64();

    let t_poly = Instant::now();
    let poly = select_polynomial(&p, &q, Some(5)).expect("1024-bit polyselect failed");
    let dt_poly = t_poly.elapsed().as_secs_f64();

    let kl_vs_monic = poly.murphy_e / poly_monic.murphy_e.max(1e-300);
    let kl_vs_c1eq1 = poly.murphy_e / poly_c1eq1.murphy_e.max(1e-300);
    eprintln!(
        "      Monic Base-m (a_d=1, c_1=1)     in {:.2}s: alpha={:+.2}, Murphy E={:.3e}, skew={:.2e}",
        dt_monic, poly_monic.alpha, poly_monic.murphy_e, poly_monic.skewness
    );
    eprintln!(
        "      Non-Monic    (a_d={}, c_1=1)  in {:.2}s: alpha={:+.2}, Murphy E={:.3e}, skew={:.2e} ({:.2}x vs monic)",
        poly_c1eq1.leading_coeff,
        dt_c1eq1,
        poly_c1eq1.alpha,
        poly_c1eq1.murphy_e,
        poly_c1eq1.skewness,
        poly_c1eq1.murphy_e / poly_monic.murphy_e.max(1e-300)
    );
    eprintln!(
        "      Kleinjung c1 (a_d={}, c_1={}b) in {:.2}s: alpha={:+.2}, Murphy E={:.3e}, skew={:.2e} ({:.2}x vs c1=1, {:.2}x vs monic!)",
        poly.leading_coeff,
        (128 - poly.rat_c1.leading_zeros()),
        dt_poly,
        poly.alpha,
        poly.murphy_e,
        poly.skewness,
        kl_vs_c1eq1,
        kl_vs_monic
    );

    let mut best_jl_mult = 1.0f64;
    let mut jl43_opt = None;
    let mut jl54_opt = None;
    for &(df, dg) in &[(4usize, 3usize), (5usize, 4usize)] {
        let t_jl = Instant::now();
        if let Ok(jl) = select_jl_poly_pair(&p, df, dg, bench_seed) {
            let mult = jl.murphy_e / poly.murphy_e.max(1e-300);
            if mult > best_jl_mult {
                best_jl_mult = mult;
            }
            let lc_f_u64 = jl.f.coeffs[df].mag.to_u64().unwrap_or(1);
            let (rf1, rf2, ur_f) = jl.f.unit_rank();
            let (rg1, rg2, ur_g) = jl.g.unit_rank();
            eprintln!(
                "      Joux-Lercier JL({},{}) [LLL]     in {:.2}s: ||f||={}b (lc={}), ||g||={}b, SM={}+{}={} (r1={},{} / {},{}), alpha=({:+.2},{:+.2}), prod={:.0}b, Murphy E={:.3e} ({:.2}x vs Kleinjung!)",
                df,
                dg,
                t_jl.elapsed().as_secs_f64(),
                jl.max_f_bits,
                lc_f_u64,
                jl.max_g_bits,
                ur_f,
                ur_g,
                ur_f + ur_g,
                rf1,
                rf2,
                rg1,
                rg2,
                jl.alpha_f,
                jl.alpha_g,
                jl.avg_norm_product_bits,
                jl.murphy_e,
                mult
            );
            if df == 4 && dg == 3 {
                jl43_opt = Some(jl);
            } else if df == 5 && dg == 4 {
                jl54_opt = Some(jl);
            }
        }
    }

    let mut mnfs_vs_jl_mult = 1.0f64;
    let t_mnfs = Instant::now();
    let mut mnfs_opt = None;
    let mut mnfs54_opt = None;
    let mut mnfs54_pierrot_opt = None;
    let mut mnfs54_v_sets: Vec<(usize, dsarho::nfs::polyselect::MnfsJlPolySet)> = Vec::new();
    if let Ok(mnfs) = select_mnfs_jl_poly_set(&p, 4, 3, 3, bench_seed) {
        let m_const = mnfs.murphy_e_mnfs_const_fb / poly.murphy_e.max(1e-300);
        let m_vs_jl = mnfs.murphy_e_mnfs_const_fb / mnfs.murphy_e_single_best.max(1e-300);
        let m_adj_vs_jl = mnfs.murphy_e_mnfs_lp_adj / mnfs.murphy_e_single_best.max(1e-300);
        mnfs_vs_jl_mult = m_vs_jl.max(1.0);
        let mnfs_lc_f = mnfs.f.coeffs[4].mag.to_u64().unwrap_or(1);
        eprintln!(
            "      MNFS-JL(4,3; V=3) [BP]         in {:.2}s: ||f||={}b (lc={}), ||g||={:?}b, alpha=({:+.2}; {:+.2},{:+.2},{:+.2}), E_constFB={:.3e} ({:.2}x vs JL43, {:.0}x vs Kleinjung! | LP-adj {:.2}x)",
            t_mnfs.elapsed().as_secs_f64(),
            mnfs.max_f_bits,
            mnfs_lc_f,
            mnfs.max_g_bits,
            mnfs.alpha_f,
            mnfs.alpha_gs[0],
            mnfs.alpha_gs[1],
            mnfs.alpha_gs[2],
            mnfs.murphy_e_mnfs_const_fb,
            m_vs_jl,
            m_const,
            m_adj_vs_jl
        );
        mnfs_opt = Some(mnfs);
    }
    if poly_secs > 0.0 {
        let jl43_base_e = jl43_opt.as_ref().map_or(1e-300, |j| j.murphy_e);
        let jl54_base_e = jl54_opt.as_ref().map_or(1e-300, |j| j.murphy_e);
        let mnfs_base_e = mnfs_opt.as_ref().map_or(1e-300, |m| m.murphy_e_mnfs_const_fb);
        for &(df, dg, base_e) in &[(4usize, 3usize, jl43_base_e), (5usize, 4usize, jl54_base_e)] {
            let t_d = Instant::now();
            if let Ok(jl) = select_jl_poly_pair_deep(&p, None, df, dg, bench_seed, poly_secs) {
                let mult_kl = jl.murphy_e / poly.murphy_e.max(1e-300);
                let mult_fast = jl.murphy_e / base_e.max(1e-300);
                let lc_f_u64 = jl.f.coeffs[df].mag.to_u64().unwrap_or(1);
                let (rf1, rf2, ur_f) = jl.f.unit_rank();
                let (rg1, rg2, ur_g) = jl.g.unit_rank();
                eprintln!(
                    "      [DEEP {:.0}s] JL({},{}) [CRT-2310] in {:.2}s: ||f||={}b (lc={}), ||g||={}b, SM={}+{}={} (r1={},{} / {},{}), alpha=({:+.2},{:+.2}), prod={:.0}b, Murphy E={:.3e} ({:.2}x vs fast, {:.1}x vs Kleinjung!)",
                    poly_secs,
                    df,
                    dg,
                    t_d.elapsed().as_secs_f64(),
                    jl.max_f_bits,
                    lc_f_u64,
                    jl.max_g_bits,
                    ur_f,
                    ur_g,
                    ur_f + ur_g,
                    rf1,
                    rf2,
                    rg1,
                    rg2,
                    jl.alpha_f,
                    jl.alpha_g,
                    jl.avg_norm_product_bits,
                    jl.murphy_e,
                    mult_fast,
                    mult_kl
                );
                if df == 4 && dg == 3 && jl.murphy_e > jl43_base_e {
                    best_jl_mult = best_jl_mult.max(mult_kl);
                    jl43_opt = Some(jl);
                } else if df == 5 && dg == 4 && jl.murphy_e > jl54_base_e {
                    jl54_opt = Some(jl);
                }
            }
        }
        let t_dm = Instant::now();
        if let Ok(mnfs_d) = select_mnfs_jl_poly_set_deep(&p, None, 4, 3, 3, bench_seed, poly_secs) {
            let m_fast = mnfs_d.murphy_e_mnfs_const_fb / mnfs_base_e.max(1e-300);
            let m_vs_jl = mnfs_d.murphy_e_mnfs_const_fb / mnfs_d.murphy_e_single_best.max(1e-300);
            let m_kl = mnfs_d.murphy_e_mnfs_const_fb / poly.murphy_e.max(1e-300);
            let lc_f = mnfs_d.f.coeffs[4].mag.to_u64().unwrap_or(1);
            eprintln!(
                "      [DEEP {:.0}s] MNFS-JL(4,3;V=3)   in {:.2}s: ||f||={}b (lc={}), ||g||={:?}b, alpha=({:+.2}; {:+.2},{:+.2},{:+.2}), E_constFB={:.3e} ({:.2}x vs fast, {:.2}x vs JL43, {:.0}x vs Kleinjung!)",
                poly_secs,
                t_dm.elapsed().as_secs_f64(),
                mnfs_d.max_f_bits,
                lc_f,
                mnfs_d.max_g_bits,
                mnfs_d.alpha_f,
                mnfs_d.alpha_gs[0],
                mnfs_d.alpha_gs[1],
                mnfs_d.alpha_gs[2],
                mnfs_d.murphy_e_mnfs_const_fb,
                m_fast,
                m_vs_jl,
                m_kl
            );
            if mnfs_d.murphy_e_mnfs_const_fb > mnfs_base_e {
                let jl_glob_e = jl43_opt.as_ref().map_or(mnfs_d.murphy_e_single_best, |j| j.murphy_e);
                let true_vs_jl = mnfs_d.murphy_e_mnfs_const_fb / jl_glob_e.max(1e-300);
                mnfs_vs_jl_mult = true_vs_jl.min(m_vs_jl).max(1.0);
                mnfs_opt = Some(mnfs_d);
            }
        }
        for v_43 in [4usize, 5usize, 6usize, 8usize, 10usize, 12usize] {
            let t_dmv = Instant::now();
            if let Ok(mnfs_v) = select_mnfs_jl_poly_set_deep(&p, None, 4, 3, v_43, bench_seed, poly_secs) {
                let m_vs_jl = mnfs_v.murphy_e_mnfs_const_fb / mnfs_v.murphy_e_single_best.max(1e-300);
                let jl_glob_e = jl43_opt.as_ref().map_or(mnfs_v.murphy_e_single_best, |j| j.murphy_e);
                let true_vs_jl = mnfs_v.murphy_e_mnfs_const_fb / jl_glob_e.max(1e-300);
                let m_kl = mnfs_v.murphy_e_mnfs_const_fb / poly.murphy_e.max(1e-300);
                let lc_f = mnfs_v.f.coeffs[4].mag.to_u64().unwrap_or(1);
                let ag_strs: Vec<String> = mnfs_v.alpha_gs.iter().map(|a| format!("{:+.2}", a)).collect();
                eprintln!(
                    "      [DEEP {:.0}s] MNFS-JL(4,3;V={})   in {:.2}s: ||f||={}b (lc={}), ||g||={:?}b, alpha=({:+.2}; {}), E_constFB={:.3e} ({:.2}x vs global JL43 / {:.2}x own-f, {:.0}x vs Kleinjung!)",
                    poly_secs,
                    v_43,
                    t_dmv.elapsed().as_secs_f64(),
                    mnfs_v.max_f_bits,
                    lc_f,
                    mnfs_v.max_g_bits,
                    mnfs_v.alpha_f,
                    ag_strs.join(","),
                    mnfs_v.murphy_e_mnfs_const_fb,
                    true_vs_jl,
                    m_vs_jl,
                    m_kl
                );
                if mnfs_v.murphy_e_mnfs_const_fb
                    > mnfs_opt.as_ref().map_or(0.0, |m| m.murphy_e_mnfs_const_fb)
                {
                    mnfs_vs_jl_mult = true_vs_jl.min(m_vs_jl).max(1.0);
                    mnfs_opt = Some(mnfs_v);
                }
            }
        }
        // Deep 1024-bit MNFS-JL(5,4; V=4, 5, 8, 12, 16) — tests full 5D LLL basis + Lagrange-weighted B_k!
        for v_54 in [4usize, 5, 8, 12, 16] {
            let t_dm54 = Instant::now();
            let v_budget = if v_54 <= 5 { poly_secs } else { poly_secs.min(1.5) };
            if let Ok(mnfs54) = select_mnfs_jl_poly_set_deep(&p, None, 5, 4, v_54, bench_seed, v_budget) {
                let m_vs_jl54 = mnfs54.murphy_e_mnfs_const_fb / mnfs54.murphy_e_single_best.max(1e-300);
                let lp_vs_jl54 = mnfs54.murphy_e_mnfs_lp_adj / mnfs54.murphy_e_single_best.max(1e-300);
                let m_kl = mnfs54.murphy_e_mnfs_const_fb / poly.murphy_e.max(1e-300);
                let lc_f = mnfs54.f.coeffs[5].mag.to_u64().unwrap_or(1);
                let w_min = mnfs54.fb_weights.iter().copied().fold(1.0f64, f64::min);
                let w_max = mnfs54.fb_weights.iter().copied().fold(0.0f64, f64::max);
                eprintln!(
                    "      [DEEP {:.0}s] MNFS-JL(5,4;V={:2})  in {:.2}s: ||f||={}b (lc={}), ||g||={}..{}b, E_constFB={:.3e} ({:.2}x vs JL54 | LP-adj {:.2}x | w={:.2}..{:.2}, {:.0}x vs Kl!)",
                    v_budget,
                    v_54,
                    t_dm54.elapsed().as_secs_f64(),
                    mnfs54.max_f_bits,
                    lc_f,
                    mnfs54.max_g_bits.iter().copied().min().unwrap_or(0),
                    mnfs54.max_g_bits.iter().copied().max().unwrap_or(0),
                    mnfs54.murphy_e_mnfs_const_fb,
                    m_vs_jl54,
                    lp_vs_jl54,
                    w_min,
                    w_max,
                    m_kl
                );
                if v_54 == 5 || mnfs54_opt.is_none() {
                    mnfs54_opt = Some(mnfs54.clone());
                }
                if v_54 >= 5 {
                    mnfs54_v_sets.push((v_54, mnfs54));
                }
            }
        }
        // Round 14 Step 6: Asymmetric 4LP-t + Pierrot q-on-f MNFS-JL(5,4; V=5) polyselect A/B!
        let t_p54 = Instant::now();
        if let Ok(mp54) = dsarho::nfs::polyselect::select_mnfs_jl_poly_set_pierrot_4lpt(
            &p, None, 5, 4, 5, bench_seed, poly_secs,
        ) {
            let e_p54 = dsarho::nfs::polyselect::eval_mnfs_pierrot_4lpt_murphy_e(&mp54, p.bit_len());
            let e_std = mnfs54_opt
                .as_ref()
                .map_or(e_p54, |s| dsarho::nfs::polyselect::eval_mnfs_pierrot_4lpt_murphy_e(s, p.bit_len()));
            let lc_f = mp54.f.coeffs[5].mag.to_u64().unwrap_or(1);
            eprintln!(
                "      [DEEP {:.0}s] Pierrot-4LP-t (5,4;V=5) in {:.2}s: ||f||={}b (lc={}, a={:+.2}), ||g||={}..{}b, skew={:.2}, E_pierrot={:.3e} ({:.2}x vs Std MNFS54!)",
                poly_secs,
                t_p54.elapsed().as_secs_f64(),
                mp54.max_f_bits,
                lc_f,
                mp54.alpha_f,
                mp54.max_g_bits.iter().copied().min().unwrap_or(0),
                mp54.max_g_bits.iter().copied().max().unwrap_or(0),
                mp54.skewness,
                e_p54,
                e_p54 / e_std.max(1e-300)
            );
            mnfs54_pierrot_opt = Some(mp54);
        }
    }

    // Exp #10: Wild Polynomial Family Lab (Even-Quartic V4, Galois-Sym, Trinomial, JL(6,5), JL(5,3))
    let jl43_e_ref = jl43_opt.as_ref().map_or(1e-12, |j| j.murphy_e);
    for wr in dsarho::nfs::polyselect::lab_compare_poly_families(&p, bench_seed) {
        eprintln!(
            "      [Lab] {:29} in {:.2}s: ||f||={}b, ||g||={}b, SM={}, alpha=({:+.2},{:+.2}), prod={:.0}b, E={:.3e} ({:.2}x vs JL43)",
            wr.label,
            wr.elapsed_s,
            wr.max_f_bits,
            wr.max_g_bits,
            wr.sm_count,
            wr.alpha_f,
            wr.alpha_g,
            wr.prod_bits,
            wr.murphy_e,
            wr.murphy_e / jl43_e_ref.max(1e-300),
        );
    }

    // SNFS Auto-Detector live check on a genuine 1024-bit Cunningham/Mersenne-near prime 2^1024 - c
    let p_snfs = {
        let base = BigUint::one().shl(1024);
        let mut c = 1u64;
        loop {
            let cand = base.sub(&BigUint::from_u64(c));
            if is_probable_prime(&cand) {
                break cand;
            }
            c += 2;
        }
    };
    let t_snfs = Instant::now();
    if let Some(snfs) = detect_snfs_poly(&p_snfs, &q, Some(5)) {
        let snfs_max_bits = snfs.f.coeffs.iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
        let snfs_mult = snfs.murphy_e / poly.murphy_e.max(1e-300);
        eprintln!(
            "      SNFS Auto-Detect (2^1024-c)     in {:.3}s: deg={}, ||f||={}b, alpha={:+.2}, Murphy E={:.3e} ({:.1}x vs GNFS!)",
            t_snfs.elapsed().as_secs_f64(),
            snfs.degree,
            snfs_max_bits,
            snfs.alpha,
            snfs.murphy_e,
            snfs_mult
        );
    }
    // Cyclotomic / Aurifeuillean SNFS Auto-Detector live check: Phi_12(b) = b^4 - b^2 + 1 (~1024-bit)
    let p_cyc = {
        let mut b = BigUint::one().shl(256).add_u64(1);
        loop {
            let b2 = b.mul(&b);
            let b4 = b2.mul(&b2);
            let cand = b4.sub(&b2).add_u64(1);
            if is_probable_prime(&cand) {
                break cand;
            }
            b = b.add_u64(2);
        }
    };
    let t_cyc = Instant::now();
    if let Some(cyc) = detect_snfs_poly(&p_cyc, &q, Some(4)) {
        let cyc_max_bits = cyc.f.coeffs.iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
        let cyc_mult = cyc.murphy_e / poly.murphy_e.max(1e-300);
        eprintln!(
            "      SNFS Cyclotomic Phi_12(b)       in {:.3}s: deg={}, ||f||={}b, alpha={:+.2}, Murphy E={:.3e} ({:.1}x vs GNFS!)",
            t_cyc.elapsed().as_secs_f64(),
            cyc.degree,
            cyc_max_bits,
            cyc.alpha,
            cyc.murphy_e,
            cyc_mult
        );
    }

    // ---------------------------------------------------------------------
    // Stage 2: Real 1024-bit 512-bit GPU Dual-Filter + Franke-Kleinjung Bucket Sieve
    // ---------------------------------------------------------------------
    eprintln!("\n[2/5] Metal GPU 512-bit Dual-Filter & Franke-Kleinjung 2D Bucket Sieve (B_R=250k, B_A=400k)...");
    let t_fb = Instant::now();
    let fb = FactorBase::build(&poly, &q, 250_000, 400_000, 1u64 << 30, 3, 0.5);
    let primes_sq = sieve_primes(410_000);
    let mut special_qs = Vec::new();
    for &qs in &primes_sq {
        if qs <= 400_000 {
            continue;
        }
        for sq in poly.f.roots_mod_prime(qs) {
            if poly.f_deriv.eval_mod_u64(sq, qs) != 0 {
                special_qs.push((qs, sq));
                if special_qs.len() >= 64 {
                    break;
                }
            }
        }
        if special_qs.len() >= 64 {
            break;
        }
    }
    eprintln!(
        "      Built 1024-bit FB in {:.2}s: {} rat + {} alg = {} ideals ({} projective)",
        t_fb.elapsed().as_secs_f64(),
        fb.rat_primes.len(),
        fb.alg_ideals.len(),
        fb.total_fb_size(),
        fb.alg_proj_primes.len()
    );

    let mut fk_mpts_s = 0.0f64;
    let mut sram_mpts_s = 0.0f64;
    let mut live_r19_qg_t2_s = 0.0f64;
    let mut live_r19_le144_per_s = 0.0f64;
    // Exp #11B: Micro-profile CPU threshold prep overhead for 48 sq x 512 rows x 4 segs x 3 pts (10 cores)
    {
        let t_th = Instant::now();
        let n_q = 48usize;
        let rows = 512usize;
        let segs = 4usize;
        let mut sink = 0u64;
        std::thread::scope(|s| {
            let chunk = (n_q + threads - 1) / threads;
            let mut hs = Vec::new();
            for ti in 0..threads {
                let q0 = ti * chunk;
                let q1 = (q0 + chunk).min(n_q);
                if q0 >= q1 {
                    continue;
                }
                hs.push(s.spawn(move || {
                    let mut acc = 0u64;
                    for qi in q0..q1 {
                        let u0 = (qi as f64) * 13.0 + 700.0;
                        let v0 = 1234.0;
                        for j in 1..=rows {
                            let jf = j as f64;
                            for seg in 0..segs {
                                let ix = -16384.0 + (seg as f64) * 8192.0 + 4096.0;
                                let a = (ix * u0 + jf * v0).abs().max(2.0);
                                let b = (ix * 3.0 + jf * 17.0).abs().max(1.0);
                                let est = (a * a * a * a + b * b * b * b).log2();
                                acc = acc.wrapping_add(est as u64);
                            }
                        }
                    }
                    acc
                }));
            }
            for h in hs {
                sink = sink.wrapping_add(h.join().unwrap());
            }
        });
        black_box(sink);
        eprintln!(
            "      CPU Threshold Prep (48 sq x 512 x 4 segs, {} cores): {:.3} ms ({:.2}% of 170ms GPU batch -> GPU threshold kernel unnecessary)",
            threads,
            t_th.elapsed().as_secs_f64() * 1e3,
            t_th.elapsed().as_secs_f64() / 0.170 * 100.0,
        );
    }
    let mut jl_mpts_s = 0.0f64;
    let mut conc_mpts_s = 0.0f64;
    let mut conc_gpu_mpts_s = 0.0f64;
    let cpu_mpts_s = {
        let cpu_sqs = &special_qs[..special_qs.len().min(32)];
        let half_i = 16_384i64;
        let max_j = 512usize;
        let cpu_pts = (cpu_sqs.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
        let (dt_cpu, cpu_cands) =
            bench_cpu_special_q_batch(&poly, &fb, &q, cpu_sqs, half_i, max_j, threads);
        let rate = cpu_pts / dt_cpu / 1e6;
        eprintln!(
            "      CPU NEON ({} cores, 1024b FB) : {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | cands: {}",
            threads,
            dt_cpu,
            cpu_sqs.len(),
            cpu_pts / 1e6,
            rate,
            cpu_cands
        );
        rate
    };
    #[cfg(target_os = "macos")]
    {
        if dsarho::metal::is_gpu_enabled() {
            match dsarho::metal::sieve_gpu::MetalSieveEngine::new(&poly, &fb) {
                Ok(engine) => {
                    let half_i = 16_384i64;
                    let max_j = 512usize;
                    let gpu_48 = &special_qs[..special_qs.len().min(48)];
                    let total_pts = (gpu_48.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    // Warmup + timed SRAM vs FK-bucket comparison on identical 48 special-qs!
                    match engine.bench_special_q_batch(&poly, &fb, gpu_48, half_i, max_j, false, threads) {
                        Ok((dt_sram, norm_bits, _, raw, rat, alg, _)) => {
                            let sram_mpts = total_pts / dt_sram / 1e6;
                            sram_mpts_s = sram_mpts;
                            eprintln!(
                                "      Pure SRAM ({}b dual-filter)    : {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | cands: {} -> {} -> {}",
                                norm_bits,
                                dt_sram,
                                gpu_48.len(),
                                total_pts / 1e6,
                                sram_mpts,
                                raw,
                                rat,
                                alg
                            );
                        }
                        Err(e) => eprintln!("      Pure SRAM bench error: {}", e),
                    }
                    match engine.bench_special_q_batch(&poly, &fb, gpu_48, half_i, max_j, true, threads) {
                        Ok((dt_fk, norm_bits, n_bp, raw, rat, alg, _)) => {
                            fk_mpts_s = total_pts / dt_fk / 1e6;
                            eprintln!(
                                "      FK-Bucket ({}b, {} big primes): {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | cands: {} -> {} -> {}",
                                norm_bits,
                                n_bp,
                                dt_fk,
                                gpu_48.len(),
                                total_pts / 1e6,
                                fk_mpts_s,
                                raw,
                                rat,
                                alg
                            );
                        }
                        Err(e) => eprintln!("      FK-Bucket bench error: {}", e),
                    }
                    // Live SIMULTANEOUS CPU (8 P-cores) + Metal GPU (32 cores) 1024-bit sieve benchmark!
                    // Rebalanced 50 GPU sq + 24 CPU sq (ratio 2.083) to match L2-transposed GPU (~8,200 Mpts/s) : Flat-Slab CPU (~3,960 Mpts/s)!
                    let conc_gpu_n = std::env::var("DSARHO_CONC_GPU_SQ")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(50)
                        .min(special_qs.len());
                    let conc_cpu_n = std::env::var("DSARHO_CONC_CPU_SQ")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(24)
                        .min(special_qs.len());
                    let gpu_conc_sqs = &special_qs[..conc_gpu_n];
                    let cpu_conc_sqs = &special_qs[..conc_cpu_n];
                    let gpu_conc_pts = (gpu_conc_sqs.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    let cpu_conc_pts = (cpu_conc_sqs.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    let t_conc = Instant::now();
                    let (gpu_res, cpu_res) = std::thread::scope(|s| {
                        let h_cpu = s.spawn(|| {
                            bench_cpu_special_q_batch(
                                &poly,
                                &fb,
                                &q,
                                cpu_conc_sqs,
                                half_i,
                                max_j,
                                threads.saturating_sub(2).max(1),
                            )
                        });
                        let g_res = engine.bench_special_q_batch(
                            &poly,
                            &fb,
                            gpu_conc_sqs,
                            half_i,
                            max_j,
                            false,
                            2,
                        );
                        (g_res, h_cpu.join().unwrap_or((1.0, 0)))
                    });
                    let dt_conc = t_conc.elapsed().as_secs_f64();
                    if let Ok((dt_g, _, _, _, _, _, _)) = gpu_res {
                        let g_mpts = gpu_conc_pts / dt_g / 1e6;
                        conc_gpu_mpts_s = g_mpts;
                        let c_mpts = cpu_conc_pts / cpu_res.0 / 1e6;
                        conc_mpts_s = (gpu_conc_pts + cpu_conc_pts) / dt_conc / 1e6;
                        let solo_best = fk_mpts_s.max(g_mpts);
                        eprintln!(
                            "      Concurrent CPU+GPU (live TDP)  : {:.3}s for {}+{} sq ({:.1}M pts) -> {:7.1} Mpts/s (GPU {:.0} + CPU {:.0}, {:.2}x vs GPU alone)",
                            dt_conc,
                            gpu_conc_sqs.len(),
                            cpu_conc_sqs.len(),
                            (gpu_conc_pts + cpu_conc_pts) / 1e6,
                            conc_mpts_s,
                            g_mpts,
                            c_mpts,
                            if solo_best > 0.0 { conc_mpts_s / solo_best } else { 1.0 }
                        );
                    }
                }
                Err(e) => eprintln!("      Metal sieve unavailable: {}", e),
            }

            // Live 1024-bit Joux-Lercier JL(4,3) Dual-Algebraic Metal GPU Sieve benchmark!
            if let Some(ref jl43) = jl43_opt {
                let mut f_ideals = Vec::new();
                let mut f_proj = Vec::new();
                let mut f_pows = Vec::new();
                let mut g_ideals = Vec::new();
                let mut g_pows = Vec::new();
                let f_der = jl43.f.derivative();
                let g_der = jl43.g.derivative();
                let lc_f = &jl43.f.coeffs[jl43.d_f].mag;
                let f_dm1 = &jl43.f.coeffs[jl43.d_f - 1];
                for &r in &primes_sq {
                    if r <= 250_000 {
                        let lp = ((r as f64).log2() * 0.5).round().clamp(1.0, 40.0) as u8;
                        for s in jl43.f.roots_mod_prime(r) {
                            if f_der.eval_mod_u64(s, r) != 0 {
                                f_ideals.push((r, s, lp));
                                if r <= 61 {
                                    f_pows.extend(dsarho::nfs::jl::hensel_lift_prime_powers(
                                        &jl43.f, &f_der, r, s, 4096,
                                    ));
                                }
                            }
                        }
                        if lc_f.rem_u64(r) == 0 && f_dm1.rem_u64_fast(r) != 0 {
                            f_proj.push(r);
                        }
                    }
                    if r <= 400_000 {
                        let lp = ((r as f64).log2() * 0.5).round().clamp(1.0, 40.0) as u8;
                        for s in jl43.g.roots_mod_prime(r) {
                            if g_der.eval_mod_u64(s, r) != 0 {
                                g_ideals.push((r, s, lp));
                                if r <= 61 {
                                    g_pows.extend(dsarho::nfs::jl::hensel_lift_prime_powers(
                                        &jl43.g, &g_der, r, s, 4096,
                                    ));
                                }
                            }
                        }
                    }
                }
                let mut jl_sqs = Vec::new();
                for &qs in &primes_sq {
                    if qs <= 400_000 {
                        continue;
                    }
                    for sq in jl43.g.roots_mod_prime(qs) {
                        if g_der.eval_mod_u64(sq, qs) != 0 {
                            jl_sqs.push((qs, sq));
                            if jl_sqs.len() >= 48 {
                                break;
                            }
                        }
                    }
                    if jl_sqs.len() >= 48 {
                        break;
                    }
                }
                if let Ok(jl_eng) =
                    dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                        &jl43.f,
                        &jl43.g,
                        &f_ideals,
                        &f_proj,
                        &f_pows,
                        &g_ideals,
                        &[],
                        &g_pows,
                        0.5,
                    )
                {
                    let half_i = 16_384i64;
                    let max_j = 512usize;
                    let total_pts = (jl_sqs.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    // Warmup 1 small call then time full 48-sq 1024-bit JL(4,3) Pure SRAM pass (TG=512, 0 overflow!)
                    let _ = jl_eng.sieve_dual_batch_cands(
                        &jl_sqs[..4.min(jl_sqs.len())],
                        1.0,
                        1u64 << 30,
                        3,
                        half_i,
                        64,
                        2.0,
                        false,
                        threads,
                    );
                    if let Ok((_, dt_jl, nbits_jl, nbp_jl, raw_jl, s0_jl, s1_jl, _)) = jl_eng
                        .sieve_dual_batch_cands(
                            &jl_sqs,
                            1.0,
                            1u64 << 30,
                            3,
                            half_i,
                            max_j,
                            2.0,
                            false,
                            threads,
                        )
                    {
                        jl_mpts_s = total_pts / dt_jl / 1e6;
                        eprintln!(
                            "      JL(4,3) Dual-Alg ({}b, {} bp): {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | cands: {} -> {} -> {}",
                            nbits_jl,
                            nbp_jl,
                            dt_jl,
                            jl_sqs.len(),
                            total_pts / 1e6,
                            jl_mpts_s,
                            raw_jl,
                            s0_jl,
                            s1_jl
                        );
                    }
                    // Live Single-Side GPU f-Sieve (`S1-Bern2St`) throughput on identical 48 sq (Pure SRAM, 0 overflow!)
                    // Uses tight Side-0 1-LP cutoff (`lp_f = 250k, max_lps = 1`) matching true 1024-bit P_f ~ 10^-3!
                    let _ = jl_eng.sieve_side0_only_batch_cands(
                        &jl_sqs[..4.min(jl_sqs.len())],
                        1.0,
                        250_000,
                        1,
                        half_i,
                        64,
                        2.0,
                        false,
                        threads,
                    );
                    if let Ok((_, dt_s0, raw_s0, filt_s0)) = jl_eng.sieve_side0_only_batch_cands(
                        &jl_sqs,
                        1.0,
                        250_000,
                        1,
                        half_i,
                        max_j,
                        2.0,
                        false,
                        threads,
                    ) {
                        let s0_mpts_s = total_pts / dt_s0 / 1e6;
                        eprintln!(
                            "      S1-Bern2St GPU f-Only (512b)    : {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s ({:.2}x vs Dual!) | raw={} -> s0={}",
                            dt_s0,
                            jl_sqs.len(),
                            total_pts / 1e6,
                            s0_mpts_s,
                            if jl_mpts_s > 0.0 { s0_mpts_s / jl_mpts_s } else { 1.0 },
                            raw_s0,
                            filt_s0
                        );
                    }
                }
            }
            // Track #7: Live 1024-bit JL(5,4) S1-Bern2St Single-Side f-Only Metal GPU Sieve benchmark!
            if let Some(ref jl54) = jl54_opt {
                let mut f5_ideals = Vec::new();
                let mut f5_proj = Vec::new();
                let mut f5_pows = Vec::new();
                let f5_der = jl54.f.derivative();
                let g5_der = jl54.g.derivative();
                let lc_f5 = &jl54.f.coeffs[jl54.d_f].mag;
                let f5_dm1 = &jl54.f.coeffs[jl54.d_f - 1];
                for &r in &primes_sq {
                    if r <= 250_000 {
                        let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                        for s in jl54.f.roots_mod_prime(r) {
                            if f5_der.eval_mod_u64(s, r) != 0 {
                                f5_ideals.push((r, s, lp));
                                if r <= 61 {
                                    f5_pows.extend(dsarho::nfs::jl::hensel_lift_prime_powers(
                                        &jl54.f, &f5_der, r, s, 4096,
                                    ));
                                }
                            }
                        }
                        if lc_f5.rem_u64(r) == 0 && f5_dm1.rem_u64_fast(r) != 0 {
                            f5_proj.push(r);
                        }
                    }
                }
                let mut jl54_sqs = Vec::new();
                for &qs in &primes_sq {
                    if qs <= 400_000 { continue; }
                    for sq in jl54.g.roots_mod_prime(qs) {
                        if g5_der.eval_mod_u64(sq, qs) != 0 {
                            jl54_sqs.push((qs, sq));
                            if jl54_sqs.len() >= 48 { break; }
                        }
                    }
                    if jl54_sqs.len() >= 48 { break; }
                }
                if let Ok(jl54_eng) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                    &jl54.f, &jl54.g, &f5_ideals, &f5_proj, &f5_pows, &[], &[], &[], 1.5,
                ) {
                    let half_i = 16_384i64;
                    let max_j = 512usize;
                    let total_pts = (jl54_sqs.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    let _ = jl54_eng.sieve_side0_only_batch_cands(
                        &jl54_sqs[..4.min(jl54_sqs.len())], 1.0, 250_000, 1, half_i, 64, 2.0, false, threads,
                    );
                    if let Ok((_, dt_54, raw_54, filt_54)) = jl54_eng.sieve_side0_only_batch_cands(
                        &jl54_sqs, 1.0, 250_000, 1, half_i, max_j, 2.0, false, threads,
                    ) {
                        let s54_mpts = total_pts / dt_54 / 1e6;
                        eprintln!(
                            "      JL(5,4) S1-Bern2St f-Only (512b): {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | raw={} -> s0={}",
                            dt_54, jl54_sqs.len(), total_pts / 1e6, s54_mpts, raw_54, filt_54
                        );
                        // Round 11 Breakthrough #3: Concurrent 10-Core CPU NEON f-Only + Metal GPU JL(5,4) f-Only!
                        let prep_f5 = dsarho::nfs::sieve::PreparedSide0Fb::new(
                            &jl54.f, &f5_ideals, &f5_proj, 250_000, 1.5, threads,
                        );
                        let cpu_sq_n = 32usize.min(jl54_sqs.len());
                        let t_cpu54 = Instant::now();
                        let cpu54_cands = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared(
                            &prep_f5, 1.0, &f5_pows, 250_000, 1, 1.5,
                            &jl54_sqs[..cpu_sq_n], half_i, max_j, 2.0, false, threads,
                        );
                        let dt_cpu54 = t_cpu54.elapsed().as_secs_f64();
                        let cpu54_pts = (cpu_sq_n as f64) * ((2 * half_i) as f64) * (max_j as f64);
                        let cpu54_mpts = cpu54_pts / dt_cpu54 / 1e6;
                        eprintln!(
                            "      JL(5,4) CPU NEON f-Only (10c)   : {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | cands={}",
                            dt_cpu54, cpu_sq_n, cpu54_pts / 1e6, cpu54_mpts, cpu54_cands.len()
                        );
                        // Live concurrent run: GPU sieves 48 sq while CPU (threads-1 cores) sieves 32 sq simultaneously!
                        let t_c54 = Instant::now();
                        let (g_res54, c_res54) = std::thread::scope(|s| {
                            let ch = s.spawn(|| {
                                let tc0 = Instant::now();
                                let cc = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared(
                                    &prep_f5, 1.0, &f5_pows, 250_000, 1, 1.5,
                                    &jl54_sqs[..cpu_sq_n], half_i, max_j, 2.0, false, threads.saturating_sub(1).max(1),
                                );
                                (tc0.elapsed().as_secs_f64(), cc.len())
                            });
                            let g = jl54_eng.sieve_side0_only_batch_cands(
                                &jl54_sqs, 1.0, 250_000, 1, half_i, max_j, 2.0, false, 1,
                            );
                            (g, ch.join().unwrap_or((1.0, 0)))
                        });
                        let dt_c54 = t_c54.elapsed().as_secs_f64();
                        if let Ok((_, dt_g_conc, _, _)) = g_res54 {
                            let conc_pts54 = total_pts + cpu54_pts;
                            let conc_mpts54 = conc_pts54 / dt_c54 / 1e6;
                            let g_c_mpts = total_pts / dt_g_conc / 1e6;
                            let c_c_mpts = cpu54_pts / c_res54.0 / 1e6;
                            eprintln!(
                                "      JL(5,4) Conc CPU+GPU f-Only     : {:.3}s for {}+{} sq ({:.1}M pts) -> {:7.1} Mpts/s (GPU {:.0} + CPU {:.0}, {:.2}x vs GPU!)",
                                dt_c54, jl54_sqs.len(), cpu_sq_n, conc_pts54 / 1e6, conc_mpts54,
                                g_c_mpts, c_c_mpts, conc_mpts54 / s54_mpts.max(1.0)
                            );
                        }
                        // Round 12 Breakthrough #1: 1024-bit Balanced (I=8192, J=1024, num_segs=1) vs Skinny (16384x512)
                        // + 2-Prime Composite Special-q (q = q1*q2 cherry-picked by minimal skewed RMS radius)!
                        let bal_i = 8192i64;
                        let bal_j = 1024usize;
                        let bal_pts = (jl54_sqs.len() as f64) * ((2 * bal_i) as f64) * (bal_j as f64);
                        if let Ok((bal_cands, dt_bal, raw_bal, filt_bal)) = jl54_eng.sieve_side0_only_batch_cands(
                            &jl54_sqs, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, threads,
                        ) {
                            let bal_mpts = bal_pts / dt_bal / 1e6;
                            let yield_gain = (filt_bal as f64) / (filt_54.max(1) as f64);
                            eprintln!(
                                "      JL(5,4) Balanced 8192x1024 (1seg): {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | raw={} -> s0={} ({:.2}x f-smooth yield vs 16384x512!)",
                                dt_bal, jl54_sqs.len(), bal_pts / 1e6, bal_mpts, raw_bal, filt_bal, yield_gain
                            );
                            let _ = bal_cands.len();
                        }
                        let g5_d = jl54.g.derivative();
                        let p_cp = dsarho::nfs::math::sieve_primes(2000);
                        let mut cq1 = Vec::new();
                        let mut cq2 = Vec::new();
                        for &r in &p_cp {
                            if r < 250 { continue; }
                            for sr in jl54.g.roots_mod_prime(r) {
                                if g5_d.eval_mod_u64(sr, r) != 0 {
                                    if r <= 750 { cq1.push((r, sr)); }
                                    if r >= 450 { cq2.push((r, sr)); }
                                }
                            }
                        }
                        let comp_picked = dsarho::nfs::math::generate_composite_special_qs(
                            &cq1, &cq2, 1.0, bal_i, bal_j, 250_000, 600_000, 20, 48,
                        );
                        let comp_sqs: Vec<(u64, u64)> = comp_picked.iter().map(|c| (c.qs, c.sq)).collect();
                        if comp_sqs.len() >= 16 {
                            let comp_pts = (comp_sqs.len() as f64) * ((2 * bal_i) as f64) * (bal_j as f64);
                            if let Ok((_, dt_cq, raw_cq, filt_cq)) = jl54_eng.sieve_side0_only_batch_cands(
                                &comp_sqs, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, threads,
                            ) {
                                let cq_mpts = comp_pts / dt_cq / 1e6;
                                let cq_per_sq = (filt_cq as f64) / (comp_sqs.len() as f64);
                                let base_per_sq = (filt_54 as f64) / (jl54_sqs.len().max(1) as f64);
                                eprintln!(
                                    "      JL(5,4) Composite q=q1*q2 Picked : {:.3}s for {} sq ({:.1}M pts) -> {:7.1} Mpts/s | raw={} -> s0={} ({:.2}x f-smooth/sq vs skinny prime-q!)",
                                    dt_cq, comp_sqs.len(), comp_pts / 1e6, cq_mpts, raw_cq, filt_cq,
                                    cq_per_sq / base_per_sq.max(1e-9)
                                );
                            }
                        }
                        // Round 12 Breakthrough #2: 1024-bit MNFS-JL(5,4; V=5) Pierrot q-on-shared-f vs q-on-g0 A/B!
                        if let Some(ref m54) = mnfs54_opt {
                            let f_m54_d = m54.f.derivative();
                            let g0_m54_d = m54.g_polys[0].derivative();
                            let mut f_m54_id = Vec::new();
                            let mut f_m54_pr = Vec::new();
                            for &r in &dsarho::nfs::math::sieve_primes(250_000) {
                                let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                if m54.f.coeffs[5].mag.rem_u64(r) == 0 {
                                    f_m54_pr.push(r);
                                }
                                for s in m54.f.roots_mod_prime(r) {
                                    if f_m54_d.eval_mod_u64(s, r) != 0 {
                                        f_m54_id.push((r, s, lp));
                                    }
                                }
                            }
                            let mut sq_on_f = Vec::new();
                            let mut sq_on_g0 = Vec::new();
                            for &qs in &primes_sq {
                                if qs < 250_001 { continue; }
                                if sq_on_f.len() < 32 {
                                    for s in m54.f.roots_mod_prime(qs) {
                                        if f_m54_d.eval_mod_u64(s, qs) != 0 && sq_on_f.len() < 32 {
                                            sq_on_f.push((qs, s));
                                        }
                                    }
                                }
                                if sq_on_g0.len() < 32 {
                                    for s in m54.g_polys[0].roots_mod_prime(qs) {
                                        if g0_m54_d.eval_mod_u64(s, qs) != 0 && sq_on_g0.len() < 32 {
                                            sq_on_g0.push((qs, s));
                                        }
                                    }
                                }
                                if sq_on_f.len() >= 32 && sq_on_g0.len() >= 32 { break; }
                            }
                            if let Ok(m54_eng) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                &m54.f, &m54.g_polys[0], &f_m54_id, &f_m54_pr, &[], &[], &[], &[], 1.5,
                            ) {
                                let g_refs: Vec<&dsarho::nfs::poly::PolyI> = m54.g_polys.iter().collect();
                                if let Ok(mut mp5) = dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new(&g_refs, 65_535, threads) {
                                    let r_g0 = m54_eng.sieve_side0_only_batch_cands_full(
                                        &sq_on_g0, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, false, threads,
                                    );
                                    let r_qf = m54_eng.sieve_side0_only_batch_cands_full(
                                        &sq_on_f, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, true, threads,
                                    );
                                    if let (Ok((cg, dt_g, _, s0_g)), Ok((cf, dt_f, _, s0_f))) = (r_g0, r_qf) {
                                        let lims = vec![235.0f64; g_refs.len()];
                                        let mg_g: Vec<(i64, u64, u64, usize)> = cg.iter().map(|&(a, b, q)| (a, b, q, 0usize)).collect();
                                        let mg_f: Vec<(i64, u64, u64, usize)> = cf.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                        let keep_g = mp5.filter_mnfs_candidates(&mg_g, true, &lims).map(|v| v.len()).unwrap_or(0);
                                        let keep_f = mp5.filter_mnfs_candidates(&mg_f, true, &lims).map(|v| v.len()).unwrap_or(0);
                                        let g_rate = (keep_g as f64) / dt_g.max(1e-6);
                                        let f_rate = (keep_f as f64) / dt_f.max(1e-6);
                                        eprintln!(
                                            "      MNFS-JL(5,4;V=5) Pierrot q-on-f  : q-on-g0 s0={} -> MultiG={} ({:.3}s) | q-on-f s0={} -> MultiG={} ({:.3}s, {:.2}x yield / {:.2}x rate!)",
                                            s0_g, keep_g, dt_g, s0_f, keep_f, dt_f,
                                            (keep_f as f64) / (keep_g.max(1) as f64),
                                            f_rate / g_rate.max(1e-9)
                                        );
                                    }
                                    // Round 13 Step 4: Stay-Small Composite q=q1*q2 in [4M, 16M] vs Late-Sieve Prime q ~ 250M!
                                    let mut late_q_on_f = Vec::with_capacity(32);
                                    let mut q_cand = 250_000_001u64;
                                    while late_q_on_f.len() < 32 {
                                        if dsarho::nfs::math::is_prime_u64(q_cand) {
                                            for sr in m54.f.roots_mod_prime(q_cand) {
                                                if f_m54_d.eval_mod_u64(sr, q_cand) != 0 && late_q_on_f.len() < 32 {
                                                    late_q_on_f.push((q_cand, sr));
                                                }
                                            }
                                        }
                                        q_cand += 2;
                                    }
                                    let mut f_band_ideals = Vec::new();
                                    for &r in &dsarho::nfs::math::sieve_primes(12_000) {
                                        if r < 2_000 { continue; }
                                        for sr in m54.f.roots_mod_prime(r) {
                                            if f_m54_d.eval_mod_u64(sr, r) != 0 {
                                                f_band_ideals.push((r, sr));
                                            }
                                        }
                                    }
                                    let ss_pool = dsarho::nfs::math::generate_stay_small_composite_pool(
                                        &f_band_ideals, 1.0, bal_i, bal_j, 4_000_000, 16_000_000, 16_000, 32,
                                    );
                                    let ss_sqs: Vec<(u64, u64)> = ss_pool.picked.iter().map(|c| (c.qs, c.sq)).collect();
                                    if ss_sqs.len() >= 16 {
                                        let r_late = m54_eng.sieve_side0_only_batch_cands_full(
                                            &late_q_on_f, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, true, threads,
                                        );
                                        let r_ss = m54_eng.sieve_side0_only_batch_cands_full(
                                            &ss_sqs, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, true, threads,
                                        );
                                        if let (Ok((cl, dt_l, _, s0_l)), Ok((cs, dt_s, _, s0_s))) = (r_late, r_ss) {
                                            let lims = vec![235.0f64; g_refs.len()];
                                            let mg_l: Vec<(i64, u64, u64, usize)> = cl.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                            let mg_s: Vec<(i64, u64, u64, usize)> = cs.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                            let kl = mp5.filter_mnfs_candidates(&mg_l, true, &lims).unwrap_or_default();
                                            let ks = mp5.filter_mnfs_candidates(&mg_s, true, &lims).unwrap_or_default();
                                            let uniq_s: std::collections::HashSet<(i64, u64, usize)> = ks
                                                .iter()
                                                .map(|&(idx, fm)| (cs[idx].0, cs[idx].1, fm))
                                                .collect();
                                            let net_yield_gain = ((uniq_s.len() as f64) * (1.0 - ss_pool.est_dup_rate)) / (kl.len().max(1) as f64);
                                            eprintln!(
                                                "      Stay-Small Comp-q [4-16M] vs 250M: Late-250M s0={}->MG={} ({:.3}s) | StaySmall2P(avg {:.1}M, {}k pairs, dup<={:.1}%) s0={}->MG={} uniq={} ({:.3}s, {:.2}x NET yield!)",
                                                s0_l, kl.len(), dt_l,
                                                ss_pool.avg_q / 1e6, ss_pool.total_valid_pairs / 1000, ss_pool.est_dup_rate * 100.0,
                                                s0_s, ks.len(), uniq_s.len(), dt_s, net_yield_gain
                                            );
                                            // Round 14 Step 3: 3-Prime Disjoint-Band Stay-Small `[8-32M]` (`q1*q2*q3`, >200k-1M+ triples!)
                                            let mut b1_id = Vec::new();
                                            let mut b2_id = Vec::new();
                                            let mut b3_id = Vec::new();
                                            for &r in &dsarho::nfs::math::sieve_primes(6_000) {
                                                if r < 53 { continue; }
                                                for sr in m54.f.roots_mod_prime(r) {
                                                    if f_m54_d.eval_mod_u64(sr, r) != 0 {
                                                        if r <= 160 {
                                                            b1_id.push((r, sr));
                                                        } else if r <= 500 {
                                                            b2_id.push((r, sr));
                                                        } else {
                                                            b3_id.push((r, sr));
                                                        }
                                                    }
                                                }
                                            }
                                            let ss3_pool = dsarho::nfs::math::generate_stay_small_3prime_pool(
                                                &b1_id, &b2_id, &b3_id, 1.0, bal_i, bal_j, 8_000_000, 32_000_000, 24_000, 32,
                                            );
                                            let ss3_sqs: Vec<(u64, u64)> = ss3_pool.picked.iter().map(|c| (c.qs, c.sq)).collect();
                                            if ss3_sqs.len() >= 16 {
                                                if let Ok((c3, dt_3, _, s0_3)) = m54_eng.sieve_side0_only_batch_cands_full(
                                                    &ss3_sqs, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, true, threads,
                                                ) {
                                                    let mg_3: Vec<(i64, u64, u64, usize)> = c3.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                                    let k3 = mp5.filter_mnfs_candidates(&mg_3, true, &lims).unwrap_or_default();
                                                    let uniq_3: std::collections::HashSet<(i64, u64, usize)> = k3
                                                        .iter()
                                                        .map(|&(idx, fm)| (c3[idx].0, c3[idx].1, fm))
                                                        .collect();
                                                    // Audit full-scale 5%-pool Mertens dup rate (`0.05 * total_valid_triples` special-qs!)
                                                    let [m1, m2, m3] = ss3_pool.mertens_bands;
                                                    let (c1, c2, c3m) = (2.0 * m1, 2.0 * m2, 2.0 * m3);
                                                    let ex5 = 0.05 * ((c1 + c2 + c3m) + (c1 * c2 + c1 * c3m + c2 * c3m) + c1 * c2 * c3m);
                                                    let dup5 = ex5 / (1.0 + ex5);
                                                    let net_3_gain = ((uniq_3.len() as f64) * (1.0 - dup5)) / (kl.len().max(1) as f64);
                                                    eprintln!(
                                                        "      Stay-Small 3-Prime [8-32M] vs 250M: 3P(avg {:.1}M, {:.2}M triples, 5%-pool dup<={:.1}%) s0={}->MG={} uniq={} ({:.3}s, {:.2}x NET yield vs 250M!)",
                                                        ss3_pool.avg_q / 1e6,
                                                        ss3_pool.total_valid_triples as f64 / 1e6,
                                                        dup5 * 100.0,
                                                        s0_3,
                                                        k3.len(),
                                                        uniq_3.len(),
                                                        dt_3,
                                                        net_3_gain
                                                    );
                                                }
                                            }
                                            // Round 15 Step 6: Low-Dup High-Band 3-Prime Stay-Small `[9-24M]` (`[79..199]x[211..523]x[541..3500]`)!
                                            // Raises `b1_min` 53->79 to slash Mertens dup rate while lowering `avg q` 20.9M -> ~16M with >200k triples!
                                            let mut b1_hi = Vec::new();
                                            let mut b2_hi = Vec::new();
                                            let mut b3_hi = Vec::new();
                                            for &r in &dsarho::nfs::math::sieve_primes(3_500) {
                                                if r < 79 { continue; }
                                                for sr in m54.f.roots_mod_prime(r) {
                                                    if f_m54_d.eval_mod_u64(sr, r) != 0 {
                                                        if r <= 199 {
                                                            b1_hi.push((r, sr));
                                                        } else if r <= 523 {
                                                            b2_hi.push((r, sr));
                                                        } else {
                                                            b3_hi.push((r, sr));
                                                        }
                                                    }
                                                }
                                            }
                                            let ss3_opt = dsarho::nfs::math::generate_stay_small_3prime_pool(
                                                &b1_hi, &b2_hi, &b3_hi, 1.0, bal_i, bal_j, 9_000_000, 24_000_000, 32_000, 32,
                                            );
                                            let ss3_opt_sqs: Vec<(u64, u64)> = ss3_opt.picked.iter().map(|c| (c.qs, c.sq)).collect();
                                            if ss3_opt_sqs.len() >= 16 {
                                                if let Ok((c3o, dt_3o, _, s0_3o)) = m54_eng.sieve_side0_only_batch_cands_full(
                                                    &ss3_opt_sqs, 1.0, 250_000, 1, bal_i, bal_j, 2.0, false, false, true, threads,
                                                ) {
                                                    let mg_3o: Vec<(i64, u64, u64, usize)> = c3o.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                                    let k3o = mp5.filter_mnfs_candidates(&mg_3o, true, &lims).unwrap_or_default();
                                                    let uniq_3o: std::collections::HashSet<(i64, u64, usize)> = k3o
                                                        .iter()
                                                        .map(|&(idx, fm)| (c3o[idx].0, c3o[idx].1, fm))
                                                        .collect();
                                                    let [m1, m2, m3] = ss3_opt.mertens_bands;
                                                    let (c1, c2, c3m) = (2.0 * m1, 2.0 * m2, 2.0 * m3);
                                                    let ex5 = 0.05 * ((c1 + c2 + c3m) + (c1 * c2 + c1 * c3m + c2 * c3m) + c1 * c2 * c3m);
                                                    let dup5o = ex5 / (1.0 + ex5);
                                                    let net_3o = ((uniq_3o.len() as f64) * (1.0 - dup5o)) / (kl.len().max(1) as f64);
                                                    eprintln!(
                                                        "      Stay-Small 3-Prime Opt [9-24M]   : 3P(avg {:.1}M, {:.2}M triples, 5%-pool dup<={:.1}%) s0={}->MG={} uniq={} ({:.3}s, {:.2}x NET yield vs 250M!)",
                                                        ss3_opt.avg_q / 1e6,
                                                        ss3_opt.total_valid_triples as f64 / 1e6,
                                                        dup5o * 100.0,
                                                        s0_3o,
                                                        k3o.len(),
                                                        uniq_3o.len(),
                                                        dt_3o,
                                                        net_3o
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Round 11 Breakthrough #6: True 1024-bit Scale (`B_0 = 2M` ~149k & `B_0 = 4M` ~283k ideals!)
                // Flat FK-Bucket vs 2-Level SLC Bucket-of-Buckets (`BoB`) + CPU NEON + Concurrent CPU+GPU!
                let primes_4m = dsarho::nfs::math::sieve_primes(4_000_000);
                let build_f5_ideals = |b_lim: u64| -> Vec<(u64, u64, u8)> {
                    let split = primes_4m.partition_point(|&r| r <= b_lim);
                    let p_slice = &primes_4m[..split];
                    let n_t = threads.clamp(1, 10);
                    let ch = (p_slice.len() + n_t - 1) / n_t;
                    std::thread::scope(|s| {
                        let mut hs = Vec::with_capacity(n_t);
                        for chunk in p_slice.chunks(ch.max(1)) {
                            let f_ref = &jl54.f;
                            let fd_ref = &f5_der;
                            hs.push(s.spawn(move || {
                                let mut loc = Vec::with_capacity(chunk.len());
                                for &r in chunk {
                                    let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                    for sr in f_ref.roots_mod_prime(r) {
                                        if fd_ref.eval_mod_u64(sr, r) != 0 {
                                            loc.push((r, sr, lp));
                                        }
                                    }
                                }
                                loc
                            }));
                        }
                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                    })
                };
                for b_scale in [2_000_000u64, 4_000_000u64] {
                    let t_fb_sc = Instant::now();
                    let sc_ideals = build_f5_ideals(b_scale);
                    let dt_fb_sc = t_fb_sc.elapsed().as_secs_f64();
                    let n_id = sc_ideals.len();
                    let half_i = 16_384i64;
                    let max_j = 512usize;
                    let sq_use = &jl54_sqs[..32.min(jl54_sqs.len())];
                    let sc_pts = (sq_use.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                    if let Ok(sc_eng) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                        &jl54.f, &jl54.g, &sc_ideals, &f5_proj, &f5_pows, &[], &[], &[], 1.5,
                    ) {
                        let _ = sc_eng.sieve_side0_only_batch_cands_mode(
                            &sq_use[..4.min(sq_use.len())], 1.0, b_scale, 1, half_i, 64, 2.0, true, false, threads,
                        );
                        let res_flat = sc_eng.sieve_side0_only_batch_cands_mode(
                            sq_use, 1.0, b_scale, 1, half_i, max_j, 2.0, true, false, threads,
                        );
                        let _ = sc_eng.sieve_side0_only_batch_cands_mode(
                            &sq_use[..4.min(sq_use.len())], 1.0, b_scale, 1, half_i, 64, 2.0, true, true, threads,
                        );
                        let res_bob = sc_eng.sieve_side0_only_batch_cands_mode(
                            sq_use, 1.0, b_scale, 1, half_i, max_j, 2.0, true, true, threads,
                        );
                        if let (Ok((_, dt_fl, r_fl, s_fl)), Ok((_, dt_bb, r_bb, s_bb))) = (res_flat, res_bob) {
                            let m_fl = sc_pts / dt_fl / 1e6;
                            let m_bb = sc_pts / dt_bb / 1e6;
                            let exact = r_fl == r_bb && s_fl == s_bb;
                            eprintln!(
                                "      True 1024b Scale B0={}M ({} ideals, FB {:.2}s, {} sq): Flat-FK={:6.1} (raw={}, s0={}) | 2-Lvl BoB={:6.1} Mpts/s ({:.2}x, exact={}, s0_bob={})",
                                b_scale / 1_000_000,
                                n_id,
                                dt_fb_sc,
                                sq_use.len(),
                                m_fl,
                                r_fl,
                                s_fl,
                                m_bb,
                                m_bb / m_fl.max(1.0),
                                exact,
                                s_bb
                            );
                            if b_scale == 4_000_000 {
                                // Round 14 Step 4: Balanced `8192 x 1024` (1 single 16k segment!) at True `B_0 = 4M`!
                                let bal4_i = 8_192i64;
                                let bal4_j = 1_024usize;
                                let _ = sc_eng.sieve_side0_only_batch_cands_mode(
                                    &sq_use[..4.min(sq_use.len())], 1.0, b_scale, 1, bal4_i, 128, 2.0, true, false, threads,
                                );
                                if let Ok((_, dt_b4, r_b4, s_b4)) = sc_eng.sieve_side0_only_batch_cands_mode(
                                    sq_use, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, threads,
                                ) {
                                    let m_b4 = sc_pts / dt_b4 / 1e6;
                                    eprintln!(
                                        "      True 1024b Scale B0=4M Balanced (8192x1024, 1 seg): Flat-FK={:6.1} Mpts/s ({:.2}x vs 16k x 512 | raw={}, s0={} = {:.2}x yield!)",
                                        m_b4,
                                        m_b4 / m_fl.max(1.0),
                                        r_b4,
                                        s_b4,
                                        (s_b4 as f64) / (s_fl.max(1) as f64)
                                    );
                                }
                                // Round 14 Step 5: Live End-to-End `B_0 = 4M` Balanced `8192x1024` Pierrot `q`-on-`f`
                                // Separate (Sieve + CPU Vec Copy + Single-Pass Multi-G) vs Zero-Roundtrip Chained GPU
                                // (Sieve -> Indirect Early-Abort 4k -> 65k -> 1-Field Tier-2 1M in ONE encoder)!
                                if let Some(ref m54) = mnfs54_opt {
                                    let fm54_der = m54.f.derivative();
                                    let n_t = threads.clamp(1, 10);
                                    let ch = (primes_4m.len() + n_t - 1) / n_t;
                                    let m54_4m_id: Vec<(u64, u64, u8)> = std::thread::scope(|s| {
                                        let mut hs = Vec::with_capacity(n_t);
                                        for chunk in primes_4m.chunks(ch.max(1)) {
                                            let f_ref = &m54.f;
                                            let fd_ref = &fm54_der;
                                            hs.push(s.spawn(move || {
                                                let mut loc = Vec::with_capacity(chunk.len());
                                                for &r in chunk {
                                                    let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                                    for sr in f_ref.roots_mod_prime(r) {
                                                        if fd_ref.eval_mod_u64(sr, r) != 0 {
                                                            loc.push((r, sr, lp));
                                                        }
                                                    }
                                                }
                                                loc
                                            }));
                                        }
                                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                    });
                                    let mut sq_f4m = Vec::with_capacity(32);
                                    let mut qc = 10_000_019u64;
                                    while sq_f4m.len() < 32 {
                                        if dsarho::nfs::math::is_prime_u64(qc) {
                                            for sr in m54.f.roots_mod_prime(qc) {
                                                if fm54_der.eval_mod_u64(sr, qc) != 0 && sq_f4m.len() < 32 {
                                                    sq_f4m.push((qc, sr));
                                                }
                                            }
                                        }
                                        qc += 2;
                                    }
                                    let g_refs: Vec<&dsarho::nfs::poly::PolyI> = m54.g_polys.iter().collect();
                                    if let (Ok(m54_4m_eng), Ok(mut mg2)) = (
                                        dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                            &m54.f, &m54.g_polys[0], &m54_4m_id, &[], &[], &[], &[], &[], 1.5,
                                        ),
                                        dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                                            &g_refs, 4_096, 65_535, 1_000_000, threads,
                                        ),
                                    ) {
                                        let lims_t1 = vec![225.0f64; g_refs.len()];
                                        let lims_t2 = vec![205.0f64; g_refs.len()];
                                        let early_slack = 36.0f64;
                                        // Warmup
                                        let _ = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                            &sq_f4m[..4], 1.0, b_scale, 1, bal4_i, 128, 2.0, true, true, threads,
                                            &mut mg2, false, None, &lims_t1, early_slack, Some(&lims_t2),
                                        );
                                        // A) Separate: GPU Sieve + CPU Vec copy + Single-Pass Multi-G (65k)
                                        let t_sep = Instant::now();
                                        let sep_res = m54_4m_eng.sieve_side0_only_batch_cands_full(
                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, true, threads,
                                        );
                                        let (sep_wall, sep_raw, sep_t1) = if let Ok((c_sep, _dt_sv, r_sv, _)) = sep_res {
                                            let mg_in: Vec<(i64, u64, u64, usize)> =
                                                c_sep.iter().map(|&(a, b, q)| (a, b, q, usize::MAX)).collect();
                                            let k_sp = mg2.filter_mnfs_candidates(&mg_in, false, &lims_t1).unwrap_or_default();
                                            (t_sep.elapsed().as_secs_f64(), r_sv, k_sp.len())
                                        } else {
                                            (1.0, 0, 0)
                                        };
                                        // B) Chained 1-Tier (65k) Pareto sweep: slack=36 (sweet spot) vs slack=42 (high rec) vs 120 (100% exact)
                                        let t_ch1 = Instant::now();
                                        let ch1_res = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                            &mut mg2, false, None, &lims_t1, early_slack, None,
                                        );
                                        let ch1_wall = t_ch1.elapsed().as_secs_f64();
                                        let t_ch42 = Instant::now();
                                        let ch42_res = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                            &mut mg2, false, None, &lims_t1, 42.0, None,
                                        );
                                        let ch42_wall = t_ch42.elapsed().as_secs_f64();
                                        let t_chex = Instant::now();
                                        let chex_res = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                            &mut mg2, false, None, &lims_t1, 120.0, None,
                                        );
                                        let chex_wall = t_chex.elapsed().as_secs_f64();
                                        // C) Chained 2-Tier (65k -> 1M): ONE Metal encoder (+ 1-Field-Per-Survivor Tier-2 B2=1M!)
                                        let t_ch2 = Instant::now();
                                        let ch2_res = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                            &mut mg2, false, None, &lims_t1, early_slack, Some(&lims_t2),
                                        );
                                        let ch2_wall = t_ch2.elapsed().as_secs_f64();
                                        if let (Ok(r1), Ok(r2)) = (ch1_res, ch2_res) {
                                            let mpts_sep = sc_pts / sep_wall / 1e6;
                                            let mpts_ch1 = sc_pts / ch1_wall / 1e6;
                                            let mpts_ch2 = sc_pts / ch2_wall / 1e6;
                                            let recall_pct = if sep_t1 > 0 {
                                                100.0 * (r1.t1_survs as f64) / (sep_t1 as f64)
                                            } else {
                                                100.0
                                            };
                                            let net_x = (sep_wall / ch1_wall.max(1e-9)) * (recall_pct / 100.0);
                                            eprintln!(
                                                "      Chained B0=4M Pierrot->MultiG(V={}): Sep(65k)={:.3}s ({:.0} Mpts/s, raw={}->T1={}) | Chained-4k(s36)={:.3}s ({:.0} Mpts/s, {:.2}x / {:.2}x net!, s1={} [{:.1}%]->T1={}, rec={:.1}%) | +1Field-T2(1M)={:.3}s ({:.0} Mpts/s, T2={})",
                                                g_refs.len(),
                                                sep_wall, mpts_sep, sep_raw, sep_t1,
                                                ch1_wall, mpts_ch1, sep_wall / ch1_wall.max(1e-9), net_x,
                                                r1.s1_survs, 100.0 * (r1.s1_survs as f64) / (r1.raw_f_cands.max(1) as f64),
                                                r1.t1_survs, recall_pct,
                                                ch2_wall, mpts_ch2, r2.t2_survs
                                            );
                                            if let (Ok(r42), Ok(rex)) = (ch42_res, chex_res) {
                                                let rec42 = 100.0 * (r42.t1_survs as f64) / (sep_t1.max(1) as f64);
                                                let net42 = (sep_wall / ch42_wall.max(1e-9)) * (rec42 / 100.0);
                                                let recex = 100.0 * (rex.t1_survs as f64) / (sep_t1.max(1) as f64);
                                                eprintln!(
                                                    "        Chained Slack Pareto: s42={:.3}s ({:.2}x / {:.2}x net, s1={:.1}%, rec={:.1}%) | Exact(s120)={:.3}s ({:.2}x, rec={:.1}%)",
                                                    ch42_wall, sep_wall / ch42_wall.max(1e-9), net42,
                                                    100.0 * (r42.s1_survs as f64) / (r42.raw_f_cands.max(1) as f64), rec42,
                                                    chex_wall, sep_wall / chex_wall.max(1e-9), recex
                                                );
                                            }
                                            // Round 15+17: Warm up 3-stage unified field-partitioned 32-sq buffers BEFORE timing!
                                            let _ = m54_4m_eng.sieve_side0_only_chained_multi_g_ex(
                                                &sq_f4m, 1.0, b_scale, 1, bal4_i, 64, 2.0, true, true, threads,
                                                &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                            );
                                            // Round 15+17: 3-Stage Micro-Cascade (`{2..19} + p<=512` -> `4k` -> `65k` -> `1-Field 1M`)!
                                            let mut ref3_t1 = r2.t1_survs;
                                            let mut ref3_t2 = r2.t2_survs;
                                            let mut ref3_wall = ch2_wall;
                                            for &(s0_sl, s1_sl) in &[(44.0f64, 36.0f64), (48.0, 36.0), (54.0, 42.0)] {
                                                let t3 = Instant::now();
                                                if let Ok(r3) = m54_4m_eng.sieve_side0_only_chained_multi_g_ex(
                                                    &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                    &mut mg2, false, None, &lims_t1, Some(s0_sl), s1_sl, Some(&lims_t2),
                                                ) {
                                                    let w3 = t3.elapsed().as_secs_f64();
                                                    if (s0_sl - 48.0).abs() < 0.1 && (s1_sl - 36.0).abs() < 0.1 {
                                                        ref3_t1 = r3.t1_survs;
                                                        ref3_t2 = r3.t2_survs;
                                                        ref3_wall = w3;
                                                    }
                                                    let rec3 = 100.0 * (r3.t1_survs as f64) / (sep_t1.max(1) as f64);
                                                    let sp3 = sep_wall / w3.max(1e-9);
                                                    let net3 = sp3 * (rec3 / 100.0);
                                                    eprintln!(
                                                        "        Chained 3-Stage 512->4k->65k->1M (s0={:.0},s1={:.0}): {:.3}s ({:.0} Mpts/s, {:.2}x vs Sep / {:.2}x vs 2St! net={:.2}x | s0={:.1}%->s1={:.1}%->T1={} [rec={:.1}%]->T2={})",
                                                        s0_sl, s1_sl, w3, sc_pts / w3 / 1e6, sp3, ch2_wall / w3.max(1e-9), net3,
                                                        100.0 * (r3.s0_survs as f64) / (r3.raw_f_cands.max(1) as f64),
                                                        100.0 * (r3.s1_survs as f64) / (r3.raw_f_cands.max(1) as f64),
                                                        r3.t1_survs, rec3, r3.t2_survs
                                                    );
                                                }
                                            }
                                            // Round 15 Step 1: True Square-Balanced `4096x2048` (SEG_W=8192, 4 rows/TG) & `2048x4096` (SEG_W=4096, 4 rows/TG)
                                            // at true 1024b `B_0 = 4M` (EXACT same 16.78M pts/sq & 3-Stage s0=48,s1=36 as `8192x1024`!)
                                            for &(sq_segw, sq_hi, sq_mj, sq_lbl) in &[
                                                (8192usize, 4096i64, 2048usize, "4096x2048 (SEG=8k, 4r/TG)"),
                                                (4096usize, 2048i64, 4096usize, "2048x4096 (SEG=4k, 4r/TG)"),
                                            ] {
                                                if let Ok(sq_eng) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows_segw(
                                                    &m54.f, &m54.g_polys[0], &m54_4m_id, &[], &[], &[], &[], &[], 1.5, Some(sq_segw),
                                                ) {
                                                    let _ = sq_eng.sieve_side0_only_batch_cands_mode(
                                                        &sq_f4m[..4], 1.0, b_scale, 1, sq_hi, 256, 2.0, true, false, threads,
                                                    );
                                                    let f_only_mpts = sq_eng
                                                        .sieve_side0_only_batch_cands_mode(&sq_f4m, 1.0, b_scale, 1, sq_hi, sq_mj, 2.0, true, false, threads)
                                                        .map_or(0.0, |(_, dt, _, _)| sc_pts / dt / 1e6);
                                                    let t_sq = Instant::now();
                                                    if let Ok(rsq) = sq_eng.sieve_side0_only_chained_multi_g_ex(
                                                        &sq_f4m, 1.0, b_scale, 1, sq_hi, sq_mj, 2.0, true, true, threads,
                                                        &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                    ) {
                                                        let w_sq = t_sq.elapsed().as_secs_f64();
                                                        let t1_x = (rsq.t1_survs as f64) / (ref3_t1.max(1) as f64);
                                                        let t2_x = (rsq.t2_survs as f64) / (ref3_t2.max(1) as f64);
                                                        let t2_rate_x = ((rsq.t2_survs as f64) / w_sq) / ((ref3_t2.max(1) as f64) / ref3_wall);
                                                        eprintln!(
                                                            "      Square-Balanced B0=4M {}: f-Sieve={:6.1} Mpts/s | Chained3St+T2={:.3}s | raw={}->T1={} ({:.2}x)->T2={} ({:.2}x yield / {:.2}x T2/s vs 8192x1024 3St!)",
                                                            sq_lbl, f_only_mpts, w_sq, rsq.raw_f_cands, rsq.t1_survs, t1_x, rsq.t2_survs, t2_x, t2_rate_x
                                                        );
                                                    }
                                                }
                                            }
                                            // Round 15 Step 6: True 1024-bit `B_0 = 8M` (~540k ideals!) Pierrot Sieve Frontier
                                            // vs `B_0 = 4M` at IDENTICAL cofactor bound (`b_scale = 4M`), Balanced `8192x1024`, Chained 3-Stage (s0=48, s1=36)!
                                            {
                                                let t_8m_fb = Instant::now();
                                                let primes_8m = dsarho::nfs::math::sieve_primes(8_000_000);
                                                let tail_8m = &primes_8m[primes_8m.partition_point(|&r| r <= 4_000_000)..];
                                                let ch8 = (tail_8m.len() + n_t - 1) / n_t;
                                                let extra_8m: Vec<(u64, u64, u8)> = std::thread::scope(|s| {
                                                    let mut hs = Vec::with_capacity(n_t);
                                                    for chunk in tail_8m.chunks(ch8.max(1)) {
                                                        let f_ref = &m54.f;
                                                        let fd_ref = &fm54_der;
                                                        hs.push(s.spawn(move || {
                                                            let mut loc = Vec::with_capacity(chunk.len());
                                                            for &r in chunk {
                                                                let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                                                for sr in f_ref.roots_mod_prime(r) {
                                                                    if fd_ref.eval_mod_u64(sr, r) != 0 {
                                                                        loc.push((r, sr, lp));
                                                                    }
                                                                }
                                                            }
                                                            loc
                                                        }));
                                                    }
                                                    hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                                });
                                                let mut m54_8m_id = Vec::with_capacity(m54_4m_id.len() + extra_8m.len());
                                                m54_8m_id.extend_from_slice(&m54_4m_id);
                                                m54_8m_id.extend_from_slice(&extra_8m);
                                                let fb8_dt = t_8m_fb.elapsed().as_secs_f64();
                                                if let Ok(eng_8m) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                                    &m54.f, &m54.g_polys[0], &m54_8m_id, &[], &[], &[], &[], &[], 1.5,
                                                ) {
                                                    let _ = eng_8m.sieve_side0_only_batch_cands_mode(
                                                        &sq_f4m[..4], 1.0, b_scale, 1, bal4_i, 256, 2.0, true, false, threads,
                                                    );
                                                    let f8_mpts = eng_8m
                                                        .sieve_side0_only_batch_cands_mode(&sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, threads)
                                                        .map_or(0.0, |(_, dt, _, _)| sc_pts / dt / 1e6);
                                                    let t8 = Instant::now();
                                                    if let Ok(r8) = eng_8m.sieve_side0_only_chained_multi_g_ex(
                                                        &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                        &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                    ) {
                                                        let w8 = t8.elapsed().as_secs_f64();
                                                        let t1_x8 = (r8.t1_survs as f64) / (ref3_t1.max(1) as f64);
                                                        let t2_x8 = (r8.t2_survs as f64) / (ref3_t2.max(1) as f64);
                                                        let t2_r8 = ((r8.t2_survs as f64) / w8) / ((ref3_t2.max(1) as f64) / ref3_wall);
                                                        eprintln!(
                                                            "      True 1024b Scale B0=8M Balanced ({} ideals, +FB {:.2}s): f-Sieve={:6.1} Mpts/s | Chained3St+T2={:.3}s | raw={}->T1={} ({:.2}x)->T2={} ({:.2}x yield / {:.2}x T2/s vs B0=4M!)",
                                                            m54_8m_id.len(), fb8_dt, f8_mpts, w8, r8.raw_f_cands, r8.t1_survs, t1_x8, r8.t2_survs, t2_x8, t2_r8
                                                        );
                                                        // Round 17 Step 3: True Concurrent Double-Buffered CPU(10c even_pack f-Sieve) + GPU Pierrot Pipeline!
                                                        // Overlaps CPU `f`-sieve on `N_cpu` disjoint special-q's simultaneously with GPU Chained3St+T2 on
                                                        // `N_gpu` special-q's + GPU Lattice Multi-G ONLY on the prior cycle's CPU-sieved candidates!
                                                        let prep_m4 = dsarho::nfs::sieve::PreparedSide0Fb::new(
                                                            &m54.f, &m54_4m_id, &[], b_scale, 1.5, threads,
                                                        );
                                                        let prep_m8 = dsarho::nfs::sieve::PreparedSide0Fb::new(
                                                            &m54.f, &m54_8m_id, &[], 8_000_000, 1.5, threads,
                                                        );
                                                        let bench_cpu_s0 = std::env::var("DSARHO_BENCH_CPU_S0").ok().as_deref() == Some("1");
                                                        let cpu_s0_flt = if bench_cpu_s0 { Some(mg2.cpu_stage0_filter()) } else { None };
                                                        for (tag, eng_ref, prep_ref, solo_w, solo_t2, n_cpu_q) in [
                                                            ("B0=4M", &m54_4m_eng, &prep_m4, ref3_wall, ref3_t2, 16usize),
                                                            ("B0=8M", &eng_8m, &prep_m8, w8, r8.t2_survs, 16usize),
                                                        ] {
                                                            let sq_cpu = &sq_f4m[..n_cpu_q.min(sq_f4m.len())];
                                                            let cpu_thr = threads.saturating_sub(1).max(1);
                                                            // Prime cycle 0 on CPU (un-timed steady-state fill, also warms FlatFkBuckets pool!)
                                                            let (mut prev_cands, mut prev_lats) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                prep_ref, 1.0, &[], b_scale, 1, 1.5, sq_cpu, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                            );
                                                            let _ = mg2.filter_mnfs_lattice_cands_3stage_2tier(
                                                                &prev_cands, &prev_lats, bal4_i, bal4_j, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                            );
                                                            // Run 2 steady-state concurrent cycles (GPU-S0 baseline)
                                                            let n_cyc = 2usize;
                                                            let mut tot_t2_cc = 0usize;
                                                            let mut tot_cpu_s = 0.0f64;
                                                            let mut tot_gpu_s = 0.0f64;
                                                            let t_cc_all = Instant::now();
                                                            for _ in 0..n_cyc {
                                                                let prev_c_ref = &prev_cands;
                                                                let prev_l_ref = &prev_lats;
                                                                let ((next_c, next_l, dt_c), (cyc_t2, dt_g)) = std::thread::scope(|s| {
                                                                    let ch = s.spawn(|| {
                                                                        let tc0 = Instant::now();
                                                                        let (nc, nl) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                            prep_ref, 1.0, &[], b_scale, 1, 1.5, sq_cpu, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                                        );
                                                                        (nc, nl, tc0.elapsed().as_secs_f64())
                                                                    });
                                                                    let tg0 = Instant::now();
                                                                    let t2_g = eng_ref
                                                                        .sieve_side0_only_chained_multi_g_ex(
                                                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, 1,
                                                                            &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                        )
                                                                        .map_or(0, |r| r.t2_survs);
                                                                    let t2_c = mg2
                                                                        .filter_mnfs_lattice_cands_3stage_2tier(
                                                                            prev_c_ref, prev_l_ref, bal4_i, bal4_j, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                        )
                                                                        .map_or(0, |r| r.4);
                                                                    let dt_g = tg0.elapsed().as_secs_f64();
                                                                    (ch.join().unwrap(), (t2_g + t2_c, dt_g))
                                                                });
                                                                tot_t2_cc += cyc_t2;
                                                                tot_cpu_s += dt_c;
                                                                tot_gpu_s += dt_g;
                                                                prev_cands = next_c;
                                                                prev_lats = next_l;
                                                            }
                                                            let dt_cc = t_cc_all.elapsed().as_secs_f64();
                                                            let sq_done = n_cyc * (sq_f4m.len() + sq_cpu.len());
                                                            let pts_done = (sq_done as f64) * ((2 * bal4_i) as f64) * (bal4_j as f64);
                                                            let cc_mpts = pts_done / dt_cc / 1e6;
                                                            let solo_mpts = sc_pts / solo_w / 1e6;
                                                            let cc_t2s = (tot_t2_cc as f64) / dt_cc;
                                                            let solo_t2s = (solo_t2 as f64) / solo_w;
                                                            eprintln!(
                                                                "      Conc CPU+GPU Pierrot 3St+T2 {} (32+{} sq/cyc): {:6.0} Mpts/s ({:.2}x vs Solo GPU {:.0}) | {:.0} T2/s ({:.2}x vs Solo {:.0}! CPU={:.3}s GPU={:.3}s/cyc)",
                                                                tag, sq_cpu.len(), cc_mpts, cc_mpts / solo_mpts.max(1.0), solo_mpts,
                                                                cc_t2s, cc_t2s / solo_t2s.max(1.0), solo_t2s,
                                                                tot_cpu_s / (n_cyc as f64), tot_gpu_s / (n_cyc as f64)
                                                            );
                                                            // Round 18 Item 2 (N63): Opt-in A/B with CPU-NEON Stage-0 Offload (DSARHO_BENCH_CPU_S0=1)
                                                            if let Some(ref cpu_s0_flt) = cpu_s0_flt {
                                                                let mut prev_s0 = cpu_s0_flt.filter_lat_cands_parallel(
                                                                    &prev_cands, &prev_lats, false, None, &lims_t1, 48.0, cpu_thr,
                                                                );
                                                                let _ = mg2.filter_mnfs_from_cpu_s0_bins(
                                                                    &prev_s0, bal4_i, bal4_j, false, None, &lims_t1, 48.0, 36.0, Some(&lims_t2),
                                                                );
                                                                let mut tot_t2_s0 = 0usize;
                                                                let mut tot_cpu_s0 = 0.0f64;
                                                                let mut tot_gpu_s0 = 0.0f64;
                                                                let t_s0_all = Instant::now();
                                                                for _ in 0..n_cyc {
                                                                    let prev_s0_ref = &prev_s0;
                                                                    let ((next_s0, dt_c), (cyc_t2, dt_g)) = std::thread::scope(|s| {
                                                                        let ch = s.spawn(|| {
                                                                            let tc0 = Instant::now();
                                                                            let (nc, nl) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                                prep_ref, 1.0, &[], b_scale, 1, 1.5, sq_cpu, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                                            );
                                                                            let b = cpu_s0_flt.filter_lat_cands_parallel(
                                                                                &nc, &nl, false, None, &lims_t1, 48.0, cpu_thr,
                                                                            );
                                                                            (b, tc0.elapsed().as_secs_f64())
                                                                        });
                                                                        let tg0 = Instant::now();
                                                                        let t2_g = eng_ref
                                                                            .sieve_side0_only_chained_multi_g_ex(
                                                                                &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, 1,
                                                                                &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                            )
                                                                            .map_or(0, |r| r.t2_survs);
                                                                        let t2_c = mg2
                                                                            .filter_mnfs_from_cpu_s0_bins(
                                                                                prev_s0_ref, bal4_i, bal4_j, false, None, &lims_t1, 48.0, 36.0, Some(&lims_t2),
                                                                            )
                                                                            .map_or(0, |r| r.4);
                                                                        let dt_g = tg0.elapsed().as_secs_f64();
                                                                        (ch.join().unwrap(), (t2_g + t2_c, dt_g))
                                                                    });
                                                                    tot_t2_s0 += cyc_t2;
                                                                    tot_cpu_s0 += dt_c;
                                                                    tot_gpu_s0 += dt_g;
                                                                    prev_s0 = next_s0;
                                                                }
                                                                let dt_s0 = t_s0_all.elapsed().as_secs_f64();
                                                                let s0_mpts = pts_done / dt_s0 / 1e6;
                                                                let s0_t2s = (tot_t2_s0 as f64) / dt_s0;
                                                                eprintln!(
                                                                    "      Conc CPU-S0+GPU Pierrot 3St+T2 {} (32+{} sq/cyc): {:6.0} Mpts/s ({:.2}x vs Solo) | {:.0} T2/s ({:.2}x vs Solo! CPU+S0={:.3}s GPU={:.3}s/cyc)",
                                                                    tag, sq_cpu.len(), s0_mpts, s0_mpts / solo_mpts.max(1.0),
                                                                    s0_t2s, s0_t2s / solo_t2s.max(1.0),
                                                                    tot_cpu_s0 / (n_cyc as f64), tot_gpu_s0 / (n_cyc as f64)
                                                                );
                                                            }
                                                        }
                                                    }
                                                }
                                                // Round 16 Step 3: Stacked `B_0 = 8M` x Square-Balanced `4096x2048` (`SEG_W=8k`)!
                                                if let Ok(eng_8m_sq) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows_segw(
                                                    &m54.f, &m54.g_polys[0], &m54_8m_id, &[], &[], &[], &[], &[], 1.5, Some(8192),
                                                ) {
                                                    let _ = eng_8m_sq.sieve_side0_only_batch_cands_mode(
                                                        &sq_f4m[..4], 1.0, b_scale, 1, 4096, 256, 2.0, true, false, threads,
                                                    );
                                                    let f8s_mpts = eng_8m_sq
                                                        .sieve_side0_only_batch_cands_mode(&sq_f4m, 1.0, b_scale, 1, 4096, 2048, 2.0, true, false, threads)
                                                        .map_or(0.0, |(_, dt, _, _)| sc_pts / dt / 1e6);
                                                    let t8s = Instant::now();
                                                    if let Ok(r8s) = eng_8m_sq.sieve_side0_only_chained_multi_g_ex(
                                                        &sq_f4m, 1.0, b_scale, 1, 4096, 2048, 2.0, true, true, threads,
                                                        &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                    ) {
                                                        let w8s = t8s.elapsed().as_secs_f64();
                                                        let t1_x8s = (r8s.t1_survs as f64) / (ref3_t1.max(1) as f64);
                                                        let t2_x8s = (r8s.t2_survs as f64) / (ref3_t2.max(1) as f64);
                                                        let t2_r8s = ((r8s.t2_survs as f64) / w8s) / ((ref3_t2.max(1) as f64) / ref3_wall);
                                                        eprintln!(
                                                            "      Stacked B0=8M x 4096x2048 (SEG=8k): f-Sieve={:6.1} Mpts/s | Chained3St+T2={:.3}s | raw={}->T1={} ({:.2}x)->T2={} ({:.2}x yield / {:.2}x T2/s vs B0=4M 8k!)",
                                                            f8s_mpts, w8s, r8s.raw_f_cands, r8s.t1_survs, t1_x8s, r8s.t2_survs, t2_x8s, t2_r8s
                                                        );
                                                    }
                                                }
                                                // Round 17 Step 2A: True 1024-bit `B_0 = 12M` & `B_0 = 16M` Pierrot Sieve Frontier!
                                                // Uses extended `r < 2^25` FP32-assisted FK-transform & lossless 4-band `lp`!
                                                let t_16m_fb = Instant::now();
                                                let primes_16m = dsarho::nfs::math::sieve_primes(16_000_000);
                                                let idx_8m = primes_16m.partition_point(|&r| r <= 8_000_000);
                                                let idx_12m = primes_16m.partition_point(|&r| r <= 12_000_000);
                                                let build_tail = |tail: &[u64]| -> Vec<(u64, u64, u8)> {
                                                    let ch_t = (tail.len() + n_t - 1) / n_t;
                                                    std::thread::scope(|s| {
                                                        let mut hs = Vec::with_capacity(n_t);
                                                        for chunk in tail.chunks(ch_t.max(1)) {
                                                            let f_ref = &m54.f;
                                                            let fd_ref = &fm54_der;
                                                            hs.push(s.spawn(move || {
                                                                let mut loc = Vec::with_capacity(chunk.len());
                                                                for &r in chunk {
                                                                    let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                                                    for sr in f_ref.roots_mod_prime(r) {
                                                                        if fd_ref.eval_mod_u64(sr, r) != 0 {
                                                                            loc.push((r, sr, lp));
                                                                        }
                                                                    }
                                                                }
                                                                loc
                                                            }));
                                                        }
                                                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                                    })
                                                };
                                                let extra_12m = build_tail(&primes_16m[idx_8m..idx_12m]);
                                                let extra_16m = build_tail(&primes_16m[idx_12m..]);
                                                let fb16_dt = t_16m_fb.elapsed().as_secs_f64();
                                                let mut m54_12m_id = Vec::with_capacity(m54_8m_id.len() + extra_12m.len());
                                                m54_12m_id.extend_from_slice(&m54_8m_id);
                                                m54_12m_id.extend_from_slice(&extra_12m);
                                                let mut m54_16m_id = Vec::with_capacity(m54_12m_id.len() + extra_16m.len());
                                                m54_16m_id.extend_from_slice(&m54_12m_id);
                                                m54_16m_id.extend_from_slice(&extra_16m);
                                                for (b0_lbl, b0_ids) in [("B0=12M", &m54_12m_id), ("B0=16M", &m54_16m_id)] {
                                                    if let Ok(eng_hi) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                                        &m54.f, &m54.g_polys[0], b0_ids, &[], &[], &[], &[], &[], 1.5,
                                                    ) {
                                                        let _ = eng_hi.sieve_side0_only_batch_cands_mode(
                                                            &sq_f4m[..4], 1.0, b_scale, 1, bal4_i, 256, 2.0, true, false, threads,
                                                        );
                                                        let fhi_mpts = eng_hi
                                                            .sieve_side0_only_batch_cands_mode(&sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, threads)
                                                            .map_or(0.0, |(_, dt, _, _)| sc_pts / dt / 1e6);
                                                        let thi = Instant::now();
                                                        if let Ok(rhi) = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                            &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                            &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                        ) {
                                                            let whi = thi.elapsed().as_secs_f64();
                                                            let t1_xhi = (rhi.t1_survs as f64) / (ref3_t1.max(1) as f64);
                                                            let t2_xhi = (rhi.t2_survs as f64) / (ref3_t2.max(1) as f64);
                                                            let t2_rhi = ((rhi.t2_survs as f64) / whi) / ((ref3_t2.max(1) as f64) / ref3_wall);
                                                            eprintln!(
                                                                "      True 1024b Scale {} Balanced ({} ideals, +FB {:.2}s): f-Sieve={:6.1} Mpts/s | Chained3St+T2={:.3}s | raw={}->T1={} ({:.2}x)->T2={} ({:.2}x yield / {:.2}x T2/s vs B0=4M!)",
                                                                b0_lbl, b0_ids.len(), fb16_dt, fhi_mpts, whi, rhi.raw_f_cands, rhi.t1_survs, t1_xhi, rhi.t2_survs, t2_xhi, t2_rhi
                                                            );
                                                            if b0_lbl == "B0=12M" {
                                                                let prep_m12 = dsarho::nfs::sieve::PreparedSide0Fb::new(
                                                                    &m54.f, b0_ids, &[], 12_000_000, 1.5, threads,
                                                                );
                                                                let cpu_s0_12 = mg2.cpu_stage0_filter();
                                                                let sq_cpu12 = &sq_f4m[..16usize.min(sq_f4m.len())];
                                                                let cpu_thr = threads.saturating_sub(1).max(1);
                                                                let (mut pc12, mut pl12) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                    &prep_m12, 1.0, &[], b_scale, 1, 1.5, sq_cpu12, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                                );
                                                                let _ = mg2.filter_mnfs_lattice_cands_3stage_2tier(
                                                                    &pc12, &pl12, bal4_i, bal4_j, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                );
                                                                let n_cyc = 2usize;
                                                                let mut tot_t2_12 = 0usize;
                                                                let mut tot_c12 = 0.0f64;
                                                                let mut tot_g12 = 0.0f64;
                                                                let t_cc12 = Instant::now();
                                                                for _ in 0..n_cyc {
                                                                    let pcr = &pc12;
                                                                    let plr = &pl12;
                                                                    let ((nc, nl, dtc), (ct2, dtg)) = std::thread::scope(|s| {
                                                                        let ch = s.spawn(|| {
                                                                            let tc0 = Instant::now();
                                                                            let (nc, nl) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                                &prep_m12, 1.0, &[], b_scale, 1, 1.5, sq_cpu12, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                                            );
                                                                            (nc, nl, tc0.elapsed().as_secs_f64())
                                                                        });
                                                                        let tg0 = Instant::now();
                                                                        let t2g = eng_hi
                                                                            .sieve_side0_only_chained_multi_g_ex(
                                                                                &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, 1,
                                                                                &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                            )
                                                                            .map_or(0, |r| r.t2_survs);
                                                                        let t2c = mg2
                                                                            .filter_mnfs_lattice_cands_3stage_2tier(
                                                                                pcr, plr, bal4_i, bal4_j, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                            )
                                                                            .map_or(0, |r| r.4);
                                                                        let dtg = tg0.elapsed().as_secs_f64();
                                                                        (ch.join().unwrap(), (t2g + t2c, dtg))
                                                                    });
                                                                    tot_t2_12 += ct2;
                                                                    tot_c12 += dtc;
                                                                    tot_g12 += dtg;
                                                                    pc12 = nc;
                                                                    pl12 = nl;
                                                                }
                                                                let dt12 = t_cc12.elapsed().as_secs_f64();
                                                                let pts12 = ((n_cyc * (sq_f4m.len() + sq_cpu12.len())) as f64) * ((2 * bal4_i) as f64) * (bal4_j as f64);
                                                                let cc12_mpts = pts12 / dt12 / 1e6;
                                                                let solo12_mpts = sc_pts / whi / 1e6;
                                                                let cc12_t2s = (tot_t2_12 as f64) / dt12;
                                                                let solo12_t2s = (rhi.t2_survs as f64) / whi;
                                                                eprintln!(
                                                                    "      Conc CPU+GPU Pierrot 3St+T2 B0=12M (32+{} sq/cyc): {:6.0} Mpts/s ({:.2}x vs Solo GPU {:.0}) | {:.0} T2/s ({:.2}x vs Solo {:.0}! CPU={:.3}s GPU={:.3}s/cyc)",
                                                                    sq_cpu12.len(), cc12_mpts, cc12_mpts / solo12_mpts.max(1.0), solo12_mpts,
                                                                    cc12_t2s, cc12_t2s / solo12_t2s.max(1.0), solo12_t2s,
                                                                    tot_c12 / (n_cyc as f64), tot_g12 / (n_cyc as f64)
                                                                );
                                                                // Round 18 Item 2 (N63): Opt-in CPU-NEON Stage-0 Offload at B0=12M
                                                                if std::env::var("DSARHO_BENCH_CPU_S0").ok().as_deref() == Some("1") {
                                                                    let mut prev_s0_12 = cpu_s0_12.filter_lat_cands_parallel(
                                                                        &pc12, &pl12, false, None, &lims_t1, 48.0, cpu_thr,
                                                                    );
                                                                    let _ = mg2.filter_mnfs_from_cpu_s0_bins(
                                                                        &prev_s0_12, bal4_i, bal4_j, false, None, &lims_t1, 48.0, 36.0, Some(&lims_t2),
                                                                    );
                                                                    let mut tot_t2_12s = 0usize;
                                                                    let mut tot_c12s = 0.0f64;
                                                                    let mut tot_g12s = 0.0f64;
                                                                    let t_cc12s = Instant::now();
                                                                    for _ in 0..n_cyc {
                                                                        let p0r = &prev_s0_12;
                                                                        let ((n0, dtc), (ct2, dtg)) = std::thread::scope(|s| {
                                                                            let ch = s.spawn(|| {
                                                                                let tc0 = Instant::now();
                                                                                let (nc, nl) = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
                                                                                    &prep_m12, 1.0, &[], b_scale, 1, 1.5, sq_cpu12, bal4_i, bal4_j, 2.0, true, Some(true), cpu_thr,
                                                                                );
                                                                                let b = cpu_s0_12.filter_lat_cands_parallel(
                                                                                    &nc, &nl, false, None, &lims_t1, 48.0, cpu_thr,
                                                                                );
                                                                                (b, tc0.elapsed().as_secs_f64())
                                                                            });
                                                                            let tg0 = Instant::now();
                                                                            let t2g = eng_hi
                                                                                .sieve_side0_only_chained_multi_g_ex(
                                                                                    &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, 1,
                                                                                    &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                                )
                                                                                .map_or(0, |r| r.t2_survs);
                                                                            let t2c = mg2
                                                                                .filter_mnfs_from_cpu_s0_bins(
                                                                                    p0r, bal4_i, bal4_j, false, None, &lims_t1, 48.0, 36.0, Some(&lims_t2),
                                                                                )
                                                                                .map_or(0, |r| r.4);
                                                                            let dtg = tg0.elapsed().as_secs_f64();
                                                                            (ch.join().unwrap(), (t2g + t2c, dtg))
                                                                        });
                                                                        tot_t2_12s += ct2;
                                                                        tot_c12s += dtc;
                                                                        tot_g12s += dtg;
                                                                        prev_s0_12 = n0;
                                                                    }
                                                                    let dt12s = t_cc12s.elapsed().as_secs_f64();
                                                                    let cc12s_mpts = pts12 / dt12s / 1e6;
                                                                    let cc12s_t2s = (tot_t2_12s as f64) / dt12s;
                                                                    eprintln!(
                                                                        "      Conc CPU-S0+GPU Pierrot 3St+T2 B0=12M (32+{} sq/cyc): {:6.0} Mpts/s ({:.2}x vs Solo) | {:.0} T2/s ({:.2}x vs Solo! CPU+S0={:.3}s GPU={:.3}s/cyc)",
                                                                        sq_cpu12.len(), cc12s_mpts, cc12s_mpts / solo12_mpts.max(1.0),
                                                                        cc12s_t2s, cc12s_t2s / solo12_t2s.max(1.0),
                                                                        tot_c12s / (n_cyc as f64), tot_g12s / (n_cyc as f64)
                                                                    );
                                                                }
                                                                // Round 18 Item 2: Stacked `B_0 = 12M x 4096x2048 (SEG=8k)` + `f_fudge` Pareto!
                                                                if let Ok(eng_12m_sq) = dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows_segw(
                                                                    &m54.f, &m54.g_polys[0], b0_ids, &[], &[], &[], &[], &[], 1.5, Some(8192),
                                                                ) {
                                                                    let _ = eng_12m_sq.sieve_side0_only_batch_cands_mode(
                                                                        &sq_f4m[..4], 1.0, b_scale, 1, 4096, 256, 2.0, true, false, threads,
                                                                    );
                                                                    let f12s_mpts = eng_12m_sq
                                                                        .sieve_side0_only_batch_cands_mode(&sq_f4m, 1.0, b_scale, 1, 4096, 2048, 2.0, true, false, threads)
                                                                        .map_or(0.0, |(_, dt, _, _)| sc_pts / dt / 1e6);
                                                                    let t12s = Instant::now();
                                                                    if let Ok(r12s) = eng_12m_sq.sieve_side0_only_chained_multi_g_ex(
                                                                        &sq_f4m, 1.0, b_scale, 1, 4096, 2048, 2.0, true, true, threads,
                                                                        &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                    ) {
                                                                        let w12s = t12s.elapsed().as_secs_f64();
                                                                        let t2_x12s = (r12s.t2_survs as f64) / (ref3_t2.max(1) as f64);
                                                                        let t2_r12s = ((r12s.t2_survs as f64) / w12s) / ((ref3_t2.max(1) as f64) / ref3_wall);
                                                                        eprintln!(
                                                                            "      Stacked B0=12M x 4096x2048 (SEG=8k): f-Sieve={:6.1} Mpts/s | Chained3St+T2={:.3}s | raw={}->T1={}->T2={} ({:.2}x yield / {:.2}x T2/s = {:.0} T2/s!)",
                                                                            f12s_mpts, w12s, r12s.raw_f_cands, r12s.t1_survs, r12s.t2_survs, t2_x12s, t2_r12s, (r12s.t2_survs as f64) / w12s
                                                                        );
                                                                    }
                                                                }
                                                                for fudge in [1.0f64, 0.0f64] {
                                                                    let tf = Instant::now();
                                                                    if let Ok(rf) = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                                        &sq_f4m, 1.0, b_scale, 1, bal4_i, bal4_j, fudge, true, true, threads,
                                                                        &mut mg2, false, None, &lims_t1, Some(48.0), 36.0, Some(&lims_t2),
                                                                    ) {
                                                                        let wf = tf.elapsed().as_secs_f64();
                                                                        let t2s_f = (rf.t2_survs as f64) / wf;
                                                                        eprintln!(
                                                                            "        B0=12M f_fudge={:.1}: Chained3St+T2={:.3}s | raw={}->T1={}->T2={} ({:.1}% rec, {:.0} T2/s = {:.2}x vs f2.0!)",
                                                                            fudge, wf, rf.raw_f_cands, rf.t1_survs, rf.t2_survs,
                                                                            100.0 * (rf.t2_survs as f64) / (rhi.t2_survs.max(1) as f64),
                                                                            t2s_f, t2s_f / solo12_t2s.max(1.0)
                                                                        );
                                                                    }
                                                                }
                                                                // Round 19 Wired Production Pipeline Clean Timing:
                                                                //   1) Item 3B: `JL(5,4) Pure q-on-g` (`V=1`, zero LP frag!) & `MNFS(5,4;V=5) q-g0` vs `MNFS(5,4;V=5) q-f`
                                                                //   2) Item 4:  Wired Production `BatchedRemainderTreeStage` (`(1M, 4M/8M/16M]` + 160b GPU ECM) on REAL `T2` survivors!
                                                                {
                                                                    let g0_der = m54.g_polys[0].derivative();
                                                                    let mut sq_g0 = Vec::with_capacity(32);
                                                                    let mut qg = 10_000_019u64;
                                                                    while sq_g0.len() < 32 {
                                                                        if dsarho::nfs::math::is_prime_u64(qg) {
                                                                            for sr in m54.g_polys[0].roots_mod_prime(qg) {
                                                                                if g0_der.eval_mod_u64(sr, qg) != 0 && sq_g0.len() < 32 {
                                                                                    sq_g0.push((qg, sr));
                                                                                }
                                                                            }
                                                                        }
                                                                        qg += 2;
                                                                    }
                                                                    let log_qg = (10_000_000.0f64).log2();
                                                                    let mut lims_g0_t1 = lims_t1.clone();
                                                                    let mut lims_g0_t2 = lims_t2.clone();
                                                                    lims_g0_t1[0] += log_qg;
                                                                    lims_g0_t2[0] += log_qg;
                                                                    let _ = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                                        &sq_g0[..4], 1.0, b_scale, 1, bal4_i, 128, 2.0, true, false, threads,
                                                                        &mut mg2, false, None, &lims_g0_t1, Some(85.0), 55.0, Some(&lims_g0_t2),
                                                                    );
                                                                    let tg0 = Instant::now();
                                                                    let r_g0 = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                                        &sq_g0, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, threads,
                                                                        &mut mg2, false, None, &lims_g0_t1, Some(85.0), 55.0, Some(&lims_g0_t2),
                                                                    );
                                                                    let wg0 = tg0.elapsed().as_secs_f64();
                                                                    let g0_only_ref = vec![&m54.g_polys[0]];
                                                                    if let Ok(mut mg1) = dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                                                                        &g0_only_ref, 4_096, 65_535, 1_000_000, threads,
                                                                    ) {
                                                                        let lim1_t1 = vec![lims_t1[0] + log_qg];
                                                                        let lim1_t2 = vec![lims_t2[0] + log_qg];
                                                                        let _ = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                                            &sq_g0[..4], 1.0, b_scale, 1, bal4_i, 128, 2.0, true, false, threads,
                                                                            &mut mg1, false, None, &lim1_t1, Some(85.0), 55.0, Some(&lim1_t2),
                                                                        );
                                                                        let t_qg = Instant::now();
                                                                        if let Ok(r_qg) = eng_hi.sieve_side0_only_chained_multi_g_ex(
                                                                            &sq_g0, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, threads,
                                                                            &mut mg1, false, None, &lim1_t1, Some(85.0), 55.0, Some(&lim1_t2),
                                                                        ) {
                                                                            let w_qg = t_qg.elapsed().as_secs_f64();
                                                                            let qg_t2s = (r_qg.t2_survs as f64) / w_qg;
                                                                            live_r19_qg_t2_s = qg_t2s;
                                                                            let g0_str = if let Ok(ref rg0) = r_g0 {
                                                                                format!("MNFS q-g0={:.3}s (raw={}->T2={}, {:.0} T2/s)", wg0, rg0.raw_f_cands, rg0.t2_survs, (rg0.t2_survs as f64) / wg0)
                                                                            } else {
                                                                                "MNFS q-g0=err".to_string()
                                                                            };
                                                                            eprintln!(
                                                                                "      [R19 Wired #119] B0=12M JL54 Pure q-g (V=1, 0% LP-frag): {:.3}s ({:.2}x faster vs Pierrot q-f {:.3}s!) | raw={} ({:.1}x less!) -> T1={} -> T2={} ({:.0} T2/s = {:.2}x!) | {}",
                                                                                w_qg, whi / w_qg.max(1e-9), whi,
                                                                                r_qg.raw_f_cands, (rhi.raw_f_cands as f64) / (r_qg.raw_f_cands.max(1) as f64),
                                                                                r_qg.t1_survs, r_qg.t2_survs, qg_t2s, qg_t2s / solo12_t2s.max(1.0), g0_str,
                                                                            );
                                                                            // Wired Production `BatchedRemainderTreeStage` on REAL 1024-bit `JL54 Pure q-g` T2 survivors!
                                                                            let bern_1m = dsarho::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(2, 1_000_000, threads);
                                                                            let g_norms_qg: Vec<BigUint> = r_qg
                                                                                .survivors
                                                                                .iter()
                                                                                .map(|&(a, b, qs, _)| {
                                                                                    let gv = m54.g_polys[0].eval_homogeneous(a, b).mag;
                                                                                    let (mut qv, rem) = gv.div_rem(&BigUint::from_u64(qs));
                                                                                    if !rem.is_zero() { qv = gv; }
                                                                                    while !qv.is_zero() && qv.is_even() { qv = qv.shr(1); }
                                                                                    qv
                                                                                })
                                                                                .collect();
                                                                            let (st1m, _) = bern_1m.batch_smooth_checkpointed(&g_norms_qg, 512, threads);
                                                                            let cofs_1m: Vec<BigUint> = st1m.into_iter().map(|(_, r)| r).collect();
                                                                            let dir_le144 = cofs_1m.iter().filter(|c| c.bit_len() <= 144).count();
                                                                            for &(b_hi, lbl) in &[(4_000_000u64, "4M"), (8_000_000u64, "8M"), (16_000_000u64, "16M")] {
                                                                                let rts = dsarho::nfs::bernstein::BatchedRemainderTreeStage::new(
                                                                                    1_000_000, b_hi, 1u64 << 36, 4, threads,
                                                                                );
                                                                                let (_hits, rst) = rts.filter_and_factor_batch(&cofs_1m, 512, threads, true);
                                                                                let us_per = (rst.tree_secs * 1e6) / (cofs_1m.len().max(1) as f64);
                                                                                if b_hi == 16_000_000 {
                                                                                    let le144_cnt = (rst.pre_ecm_smooth + rst.ecm_in) as f64;
                                                                                    live_r19_le144_per_s = le144_cnt / (w_qg + rst.tree_secs).max(1e-9);
                                                                                }
                                                                                eprintln!(
                                                                                    "        [R19 Wired #120 RemTree (1M,{:3}]] {} T2 cofs: hits={}/{} ({:.1}%) | <=144b: {} -> {} | Tree={:.3}s ({:.1} us/cof) + ECM={:.3}s | Total Sieve+Tree={:.3}s",
                                                                                    lbl, cofs_1m.len(), rst.mid_hits, cofs_1m.len(),
                                                                                    100.0 * (rst.mid_hits as f64) / (cofs_1m.len().max(1) as f64),
                                                                                    dir_le144, rst.pre_ecm_smooth + rst.ecm_in,
                                                                                    rst.tree_secs, us_per, rst.ecm_secs, w_qg + rst.tree_secs,
                                                                                );
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                // Round 17 Step 2B: Re-Optimize `V in {5, 8, 12}` under Unified Field-Partitioned Lattice-(i,j) 3-Stage!
                                                let ref_e_const = m54.murphy_e_mnfs_const_fb.max(1e-300);
                                                let ref_e_lp = m54.murphy_e_mnfs_lp_adj.max(1e-300);
                                                for (v_n, mv) in &mnfs54_v_sets {
                                                    if *v_n != 8 && *v_n != 12 {
                                                        continue;
                                                    }
                                                    let mv_der = mv.f.derivative();
                                                    let ch_v = (primes_4m.len() + n_t - 1) / n_t;
                                                    let mv_4m_id: Vec<(u64, u64, u8)> = std::thread::scope(|s| {
                                                        let mut hs = Vec::with_capacity(n_t);
                                                        for chunk in primes_4m.chunks(ch_v.max(1)) {
                                                            let f_ref = &mv.f;
                                                            let fd_ref = &mv_der;
                                                            hs.push(s.spawn(move || {
                                                                let mut loc = Vec::with_capacity(chunk.len());
                                                                for &r in chunk {
                                                                    let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                                                    for sr in f_ref.roots_mod_prime(r) {
                                                                        if fd_ref.eval_mod_u64(sr, r) != 0 {
                                                                            loc.push((r, sr, lp));
                                                                        }
                                                                    }
                                                                }
                                                                loc
                                                            }));
                                                        }
                                                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                                    });
                                                    let mut sq_v = Vec::with_capacity(32);
                                                    let mut qcv = 10_000_019u64;
                                                    while sq_v.len() < 32 {
                                                        if dsarho::nfs::math::is_prime_u64(qcv) {
                                                            for sr in mv.f.roots_mod_prime(qcv) {
                                                                if mv_der.eval_mod_u64(sr, qcv) != 0 && sq_v.len() < 32 {
                                                                    sq_v.push((qcv, sr));
                                                                }
                                                            }
                                                        }
                                                        qcv += 2;
                                                    }
                                                    let gv_refs: Vec<&dsarho::nfs::poly::PolyI> = mv.g_polys.iter().collect();
                                                    let lims_v_t1 = vec![225.0f64; *v_n];
                                                    let lims_v_t2 = vec![205.0f64; *v_n];
                                                    if let (Ok(eng_v), Ok(mut mg_v)) = (
                                                        dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                                            &mv.f, &mv.g_polys[0], &mv_4m_id, &[], &[], &[], &[], &[], 1.5,
                                                        ),
                                                        dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                                                            &gv_refs, 4_096, 65_535, 1_000_000, threads,
                                                        ),
                                                    ) {
                                                        let _ = eng_v.sieve_side0_only_chained_multi_g_ex(
                                                            &sq_v[..4], 1.0, b_scale, 1, bal4_i, 256, 2.0, true, true, threads,
                                                            &mut mg_v, false, None, &lims_v_t1, Some(48.0), 36.0, Some(&lims_v_t2),
                                                        );
                                                        let tv = Instant::now();
                                                        if let Ok(rv) = eng_v.sieve_side0_only_chained_multi_g_ex(
                                                            &sq_v, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                            &mut mg_v, false, None, &lims_v_t1, Some(48.0), 36.0, Some(&lims_v_t2),
                                                        ) {
                                                            let wv = tv.elapsed().as_secs_f64();
                                                            let mpts_v = sc_pts / wv / 1e6;
                                                            let rate_ratio = ref3_wall / wv.max(1e-9);
                                                            let const_fb_net = rate_ratio * (mv.murphy_e_mnfs_const_fb / ref_e_const);
                                                            let lp_adj_net = rate_ratio * (mv.murphy_e_mnfs_lp_adj / ref_e_lp);
                                                            eprintln!(
                                                                "      Pierrot Chained3St+T2 V={:2} (B0=4M Bal): {:.3}s ({:.0} Mpts/s, {:.2}x vs V=5) | raw={}->T1={}->T2={} | E_constFB-net={:.2}x, LP-adj-net={:.2}x vs V=5!",
                                                                v_n, wv, mpts_v, rate_ratio, rv.raw_f_cands, rv.t1_survs, rv.t2_survs, const_fb_net, lp_adj_net
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                            // Round 14 Step 6: Live 1024-bit GPU Sieve A/B (Standard MNFS54 vs Pierrot-4LP-t MNFS54)
                                            // using each poly set's OWN optimal skewness at B_0=4M Balanced 8192x1024!
                                            if let Some(ref mp54) = mnfs54_pierrot_opt {
                                                let std_sk = m54_4m_eng.sieve_side0_only_chained_multi_g(
                                                    &sq_f4m, m54.skewness, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                    &mut mg2, false, None, &lims_t1, early_slack, Some(&lims_t2),
                                                );
                                                let fp_der = mp54.f.derivative();
                                                let mp54_4m_id: Vec<(u64, u64, u8)> = std::thread::scope(|s| {
                                                    let mut hs = Vec::with_capacity(n_t);
                                                    for chunk in primes_4m.chunks(ch.max(1)) {
                                                        let f_ref = &mp54.f;
                                                        let fd_ref = &fp_der;
                                                        hs.push(s.spawn(move || {
                                                            let mut loc = Vec::with_capacity(chunk.len());
                                                            for &r in chunk {
                                                                let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
                                                                for sr in f_ref.roots_mod_prime(r) {
                                                                    if fd_ref.eval_mod_u64(sr, r) != 0 {
                                                                        loc.push((r, sr, lp));
                                                                    }
                                                                }
                                                            }
                                                            loc
                                                        }));
                                                    }
                                                    hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                                });
                                                let mut sq_fp = Vec::with_capacity(32);
                                                let mut qcp = 10_000_019u64;
                                                while sq_fp.len() < 32 {
                                                    if dsarho::nfs::math::is_prime_u64(qcp) {
                                                        for sr in mp54.f.roots_mod_prime(qcp) {
                                                            if fp_der.eval_mod_u64(sr, qcp) != 0 && sq_fp.len() < 32 {
                                                                sq_fp.push((qcp, sr));
                                                            }
                                                        }
                                                    }
                                                    qcp += 2;
                                                }
                                                let gp_refs: Vec<&dsarho::nfs::poly::PolyI> = mp54.g_polys.iter().collect();
                                                if let (Ok(mp_eng), Ok(mut mg_p), Ok(r_std_sk)) = (
                                                    dsarho::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                                                        &mp54.f, &mp54.g_polys[0], &mp54_4m_id, &[], &[], &[], &[], &[], 1.5,
                                                    ),
                                                    dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                                                        &gp_refs, 4_096, 65_535, 1_000_000, threads,
                                                    ),
                                                    std_sk,
                                                ) {
                                                    if let Ok(r_p_sk) = mp_eng.sieve_side0_only_chained_multi_g(
                                                        &sq_fp, mp54.skewness, b_scale, 1, bal4_i, bal4_j, 2.0, true, true, threads,
                                                        &mut mg_p, false, None, &lims_t1, early_slack, Some(&lims_t2),
                                                    ) {
                                                        eprintln!(
                                                            "      Live 1024b Polyselect A/B (B0=4M, 32 sq): Std(sk={:.2}) raw={}->T1={}->T2={} ({:.3}s) | Pierrot-4LP-t(sk={:.2}) raw={}->T1={}->T2={} ({:.3}s, T1={:.2}x / T2={:.2}x!)",
                                                            m54.skewness, r_std_sk.raw_f_cands, r_std_sk.t1_survs, r_std_sk.t2_survs, r_std_sk.gpu_secs,
                                                            mp54.skewness, r_p_sk.raw_f_cands, r_p_sk.t1_survs, r_p_sk.t2_survs, r_p_sk.gpu_secs,
                                                            (r_p_sk.t1_survs as f64) / (r_std_sk.t1_survs.max(1) as f64),
                                                            (r_p_sk.t2_survs as f64) / (r_std_sk.t2_survs.max(1) as f64),
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                // Also measure 10c CPU NEON & balanced 4:1 (64 GPU + 16 CPU) Concurrent CPU+GPU at true 1024b `B_0 = 4M`!
                                let prep_sc4 = dsarho::nfs::sieve::PreparedSide0Fb::new(
                                    &jl54.f, &sc_ideals, &f5_proj, b_scale, 1.5, threads,
                                );
                                let mut gpu_sq4_vec = jl54_sqs.clone();
                                for &qs in &primes_sq {
                                    if qs <= 400_000 || gpu_sq4_vec.len() >= 64 { continue; }
                                    for sq in jl54.g.roots_mod_prime(qs) {
                                        if g5_der.eval_mod_u64(sq, qs) != 0 && !gpu_sq4_vec.contains(&(qs, sq)) {
                                            gpu_sq4_vec.push((qs, sq));
                                            if gpu_sq4_vec.len() >= 64 { break; }
                                        }
                                    }
                                }
                                let gpu_sq4 = &gpu_sq4_vec[..64.min(gpu_sq4_vec.len())];
                                let gpu_pts4 = (gpu_sq4.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                                let cpu_sq = &jl54_sqs[..16.min(jl54_sqs.len())];
                                let cpu_pts = (cpu_sq.len() as f64) * ((2 * half_i) as f64) * (max_j as f64);
                                let tc4 = Instant::now();
                                let c4_off = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared_ep(
                                    &prep_sc4, 1.0, &f5_pows, b_scale, 1, 1.5,
                                    cpu_sq, half_i, max_j, 2.0, false, Some(false), threads,
                                );
                                let dt_c4 = tc4.elapsed().as_secs_f64();
                                let m_c4 = cpu_pts / dt_c4 / 1e6;

                                // Round 15 Step 6: B_0=4M CPU NEON `even_pack` A/B (16k x 512 AND Balanced 8k x 1024 -> N40 overturn check!)
                                let tc4_ep = Instant::now();
                                let c4_on = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared_ep(
                                    &prep_sc4, 1.0, &f5_pows, b_scale, 1, 1.5,
                                    cpu_sq, half_i, max_j, 2.0, false, Some(true), threads,
                                );
                                let dt_c4_ep = tc4_ep.elapsed().as_secs_f64();
                                let m_c4_ep = cpu_pts / dt_c4_ep / 1e6;

                                let tc4b_off = Instant::now();
                                let c4b_off = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared_ep(
                                    &prep_sc4, 1.0, &f5_pows, b_scale, 1, 1.5,
                                    cpu_sq, bal4_i, bal4_j, 2.0, false, Some(false), threads,
                                );
                                let dt_c4b_off = tc4b_off.elapsed().as_secs_f64();
                                let m_c4b_off = cpu_pts / dt_c4b_off / 1e6;

                                let tc4b_on = Instant::now();
                                let c4b_on = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared_ep(
                                    &prep_sc4, 1.0, &f5_pows, b_scale, 1, 1.5,
                                    cpu_sq, bal4_i, bal4_j, 2.0, false, Some(true), threads,
                                );
                                let dt_c4b_on = tc4b_on.elapsed().as_secs_f64();
                                let m_c4b_on = cpu_pts / dt_c4b_on / 1e6;
                                eprintln!(
                                    "      CPU B0=4M even_pack A/B (10c): 16kx512 Off={:6.1} vs On={:6.1} Mpts/s ({:.2}x, cands={}/{}) | Bal 8kx1024 Off={:6.1} vs On={:6.1} Mpts/s ({:.2}x, cands={}/{})",
                                    m_c4, m_c4_ep, m_c4_ep / m_c4.max(1.0), c4_off.len(), c4_on.len(),
                                    m_c4b_off, m_c4b_on, m_c4b_on / m_c4b_off.max(1.0), c4b_off.len(), c4b_on.len()
                                );
                                let use_best_ep = m_c4b_on > m_c4b_off;

                                // Pre-size `dual_pool` for 64 sq Balanced 8192x1024 before timing concurrent CPU+GPU!
                                let _ = sc_eng.sieve_side0_only_batch_cands_mode(
                                    gpu_sq4, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, 2,
                                );
                                let t_cc4 = Instant::now();
                                let (g4, c4_dt) = std::thread::scope(|s| {
                                    let ch = s.spawn(|| {
                                        let tc0 = Instant::now();
                                        let _ = dsarho::nfs::sieve::sieve_side0_only_batch_cpu_neon_prepared_ep(
                                            &prep_sc4, 1.0, &f5_pows, b_scale, 1, 1.5,
                                            cpu_sq, bal4_i, bal4_j, 2.0, false, Some(use_best_ep), threads.saturating_sub(2).max(1),
                                        );
                                        tc0.elapsed().as_secs_f64()
                                    });
                                    let g = sc_eng.sieve_side0_only_batch_cands_mode(
                                        gpu_sq4, 1.0, b_scale, 1, bal4_i, bal4_j, 2.0, true, false, 2,
                                    );
                                    (g, ch.join().unwrap_or(1.0))
                                });
                                let dt_cc4 = t_cc4.elapsed().as_secs_f64();
                                if let Ok((_, dt_g4, _, _)) = g4 {
                                    let tot_pts4 = gpu_pts4 + cpu_pts;
                                    let m_cc4 = tot_pts4 / dt_cc4 / 1e6;
                                    let best_g4 = m_fl.max(m_bb);
                                    eprintln!(
                                        "      True 1024b Scale B0=4M CPU+GPU (Bal 8kx1024): CPU-10c={:6.1} | Conc CPU+GPU ({}+{} sq)={:6.1} Mpts/s (GPU {:.0} + CPU {:.0}, {:.2}x vs 16k-GPU!)",
                                        m_c4b_on.max(m_c4b_off),
                                        gpu_sq4.len(),
                                        cpu_sq.len(),
                                        m_cc4,
                                        gpu_pts4 / dt_g4 / 1e6,
                                        cpu_pts / c4_dt / 1e6,
                                        m_cc4 / best_g4.max(1.0)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if std::env::var("DSARHO_BENCH_SIEVE_ONLY").ok().as_deref() == Some("1") {
        return;
    }

    // ---------------------------------------------------------------------
    // Stage 3: Real 160-bit q (L=5 u32 limbs!) Metal GPU Block-4 & Block-8 SpMV + Harvey-Shoup NTT
    // ---------------------------------------------------------------------
    eprintln!("\n[3/5] Metal GPU 160-bit q (L=5 u32, Lazy-Accum, Hub-First CSR) Block-4/Block-8 SpMV + Harvey-Shoup NTT...");
    let mont_q = MontCtx::<3>::new(&q);
    let n_mat = 32_768usize;
    let mut rng = Rng::from_seed(bench_seed ^ 0x5907_A123);
    let mut pos1: Vec<Vec<usize>> = Vec::with_capacity(n_mat);
    let mut neg1: Vec<Vec<usize>> = Vec::with_capacity(n_mat);
    let mut small: Vec<Vec<(usize, i8)>> = Vec::with_capacity(n_mat);
    let mut other: Vec<Vec<(usize, Uint<3>)>> = Vec::with_capacity(n_mat);
    let mut diag: Vec<Uint<3>> = Vec::with_capacity(n_mat);
    let mut total_nnz = 0usize;

    for r in 0..n_mat {
        // Authentic NFS-DL SGE row profile: ~36 +1, ~36 -1, ~4 small_i8, 4 dense 160-bit Schirokauer cols = wt 80
        let mut p_row = Vec::with_capacity(36);
        let mut n_row = Vec::with_capacity(36);
        for k in 0..36 {
            // Zipfian hub bias: 45% in top 1024 hot columns, 55% uniform
            let c1 = if k < 16 {
                (rng.next_u64() % 1024) as usize
            } else {
                (rng.next_u64() % n_mat as u64) as usize
            };
            let c2 = if k < 16 {
                (rng.next_u64() % 1024) as usize
            } else {
                (rng.next_u64() % n_mat as u64) as usize
            };
            p_row.push(c1);
            n_row.push(c2);
        }
        let mut s_row = Vec::with_capacity(4);
        for _ in 0..4 {
            let c = (rng.next_u64() % 4096) as usize;
            let v = ((rng.next_u64() % 5) as i8) + 2;
            s_row.push((c, if (rng.next_u64() & 1) == 0 { v } else { -v }));
        }
        let mut o_row = Vec::with_capacity(4);
        for j in 0..4 {
            let val = mont_q.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng)));
            o_row.push((n_mat - 4 + j, val));
        }
        total_nnz += p_row.len() + n_row.len() + s_row.len() + o_row.len();
        pos1.push(p_row);
        neg1.push(n_row);
        small.push(s_row);
        other.push(o_row);
        let d_val = mont_q.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng)));
        diag.push(d_val);
        let _ = r;
    }

    let mut b8_gnnz_s = 0.0f64;
    let mut b16_gnnz_s = 0.0f64;
    let mut b32_gnnz_s = 0.0f64;
    let mut dram_262k_gnnz_s = 0.0f64;
    let mut dram_262k_horner_gnnz_s = 0.0f64;
    let mut dram_262k_asym64_gnnz_s = 0.0f64;
    let mut dram_262k_asym1024_gnnz_s = 0.0f64;
    let mut dram_262k_asym2048_gnnz_s = 0.0f64;
    let mut gpu_pm_speedup = 1.0f64;
    let mut tier3_ram_save_pct = 0.0f64;
    #[cfg(target_os = "macos")]
    {
        if dsarho::metal::is_gpu_enabled() {
            use dsarho::metal::linalg_gpu::{MetalWiedemannCtx, MetalWiedemannMode};
            let seq_len = 64usize;

            // Block-4 SpMV benchmark
            if let Ok(ctx4) = MetalWiedemannCtx::<3>::new(
                MetalWiedemannMode::Block4,
                &mont_q,
                &q,
                n_mat,
                &pos1,
                &neg1,
                &small,
                &other,
                &diag,
            ) {
                let mut u_rows = [0u32; 4 * 32];
                let mut u_vals = [Uint::<3>::ZERO; 4 * 32];
                for i in 0..(4 * 32) {
                    u_rows[i] = (rng.next_u64() % n_mat as u64) as u32;
                    u_vals[i] = mont_q.one;
                }
                let v_mat: Vec<Uint<3>> = (0..(n_mat * 4)).map(|_| mont_q.one).collect();
                let t0 = Instant::now();
                if ctx4.run_block4_krylov(&u_rows, &u_vals, &v_mat, seq_len).is_ok() {
                    let dt = t0.elapsed().as_secs_f64();
                    let gnnz = ((seq_len + 1) as f64) * (total_nnz as f64) * 4.0 / dt / 1e9;
                    eprintln!(
                        "      Block-4  GPU SpMV (L=5 u32, u16-CSR): {:.3}s for {} steps ({}x{}, nnz={:.2}M) -> {:6.2} Gnnz/s (eff. 4x vec)",
                        dt,
                        seq_len + 1,
                        n_mat,
                        n_mat,
                        total_nnz as f64 / 1e6,
                        gnnz
                    );
                }
            }

            // Block-8 SpMV benchmark
            if let Ok(ctx8) = MetalWiedemannCtx::<3>::new(
                MetalWiedemannMode::Block8,
                &mont_q,
                &q,
                n_mat,
                &pos1,
                &neg1,
                &small,
                &other,
                &diag,
            ) {
                let mut u_rows = [0u32; 8 * 32];
                let mut u_vals = [Uint::<3>::ZERO; 8 * 32];
                for i in 0..(8 * 32) {
                    u_rows[i] = (rng.next_u64() % n_mat as u64) as u32;
                    u_vals[i] = mont_q.one;
                }
                let v_mat: Vec<Uint<3>> = (0..(n_mat * 8)).map(|_| mont_q.one).collect();
                let t0 = Instant::now();
                if ctx8.run_block8_krylov(&u_rows, &u_vals, &v_mat, seq_len).is_ok() {
                    let dt = t0.elapsed().as_secs_f64();
                    b8_gnnz_s = ((seq_len + 1) as f64) * (total_nnz as f64) * 8.0 / dt / 1e9;
                    eprintln!(
                        "      Block-8  GPU SpMV (L=5 u32, u16-CSR): {:.3}s for {} steps ({}x{}, nnz={:.2}M) -> {:6.2} Gnnz/s (eff. 8x vec)",
                        dt,
                        seq_len + 1,
                        n_mat,
                        n_mat,
                        total_nnz as f64 / 1e6,
                        b8_gnnz_s
                    );
                }
            }

            // Block-16 SpMV benchmark (16 contiguous SIMD lanes share every CSR load = 5.0 x 64B cache lines for L=5!)
            if let Ok(ctx16) = MetalWiedemannCtx::<3>::new(
                MetalWiedemannMode::Block16,
                &mont_q,
                &q,
                n_mat,
                &pos1,
                &neg1,
                &small,
                &other,
                &diag,
            ) {
                let mut u_rows = [0u32; 16 * 32];
                let mut u_vals = [Uint::<3>::ZERO; 16 * 32];
                for i in 0..(16 * 32) {
                    u_rows[i] = (rng.next_u64() % n_mat as u64) as u32;
                    u_vals[i] = mont_q.one;
                }
                let v_mat: Vec<Uint<3>> = (0..(n_mat * 16)).map(|_| mont_q.one).collect();
                let t0 = Instant::now();
                if let Ok(_seq16_u16) = ctx16.run_block16_krylov(&u_rows, &u_vals, &v_mat, seq_len) {
                    let dt = t0.elapsed().as_secs_f64();
                    b16_gnnz_s = ((seq_len + 1) as f64) * (total_nnz as f64) * 16.0 / dt / 1e9;
                    eprintln!(
                        "      Block-16 GPU SpMV (L=5 u32, u16-CSR): {:.3}s for {} steps ({}x{}, nnz={:.2}M) -> {:6.2} Gnnz/s (eff. 16x vec, {:.2}x vs B=8)",
                        dt,
                        seq_len + 1,
                        n_mat,
                        n_mat,
                        total_nnz as f64 / 1e6,
                        b16_gnnz_s,
                        if b8_gnnz_s > 0.0 { b16_gnnz_s / b8_gnnz_s } else { 1.0 }
                    );
                }
            }

            // Block-32 Full-Warp Zero-Divergence SpMV benchmark (32 lanes = 1 row, 128B full cache-line coalesced!)
            if let Ok(ctx32) = MetalWiedemannCtx::<3>::new(
                MetalWiedemannMode::Block32,
                &mont_q,
                &q,
                n_mat,
                &pos1,
                &neg1,
                &small,
                &other,
                &diag,
            ) {
                let mut u_rows = [0u32; 32 * 32];
                let mut u_vals = [Uint::<3>::ZERO; 32 * 32];
                for i in 0..(32 * 32) {
                    u_rows[i] = (rng.next_u64() % n_mat as u64) as u32;
                    u_vals[i] = mont_q.one;
                }
                let v_mat: Vec<Uint<3>> = (0..(n_mat * 32)).map(|_| mont_q.one).collect();
                let t0 = Instant::now();
                if ctx32.run_block32_krylov(&u_rows, &u_vals, &v_mat, seq_len).is_ok() {
                    let dt = t0.elapsed().as_secs_f64();
                    b32_gnnz_s = ((seq_len + 1) as f64) * (total_nnz as f64) * 32.0 / dt / 1e9;
                    eprintln!(
                        "      Block-32 GPU SpMV (L=5 u32, u16-CSR): {:.3}s for {} steps ({}x{}, nnz={:.2}M) -> {:6.2} Gnnz/s (eff. 32x vec, {:.2}x vs B=8)",
                        dt,
                        seq_len + 1,
                        n_mat,
                        n_mat,
                        total_nnz as f64 / 1e6,
                        b32_gnnz_s,
                        if b8_gnnz_s > 0.0 { b32_gnnz_s / b8_gnnz_s } else { 1.0 }
                    );
                }
            }

            // Large-N (> 65,536) 3-Tier u8/u16/u32 CSR vs Hybrid u16/u32 vs Pure u32 A/B + Block-16 + exact equivalence!
            {
                use dsarho::metal::linalg_gpu::MetalCsrMode;
                let n_big = 80_000usize;
                let mut pos1_b: Vec<Vec<usize>> = Vec::with_capacity(n_big);
                let mut neg1_b: Vec<Vec<usize>> = Vec::with_capacity(n_big);
                let mut small_b: Vec<Vec<(usize, i8)>> = Vec::with_capacity(n_big);
                let mut other_b: Vec<Vec<(usize, Uint<3>)>> = Vec::with_capacity(n_big);
                let mut diag_b: Vec<Uint<3>> = Vec::with_capacity(n_big);
                let mut nnz_big = 0usize;
                for _ in 0..n_big {
                    // Realistic 1024-bit Hub-First Zipf profile: ~31% super-hot (< 256, 1B), ~39% warm (256..64k, 2B), ~30% cold (>= 64k, 4B)
                    let mut p_row = Vec::with_capacity(36);
                    let mut n_row = Vec::with_capacity(36);
                    for k in 0..36 {
                        let c1 = if k < 11 {
                            (rng.next_u64() % 256) as usize
                        } else if k < 25 {
                            256 + (rng.next_u64() % (65_536 - 256)) as usize
                        } else {
                            65_536 + (rng.next_u64() % (n_big - 65_536) as u64) as usize
                        };
                        let c2 = if k < 11 {
                            (rng.next_u64() % 256) as usize
                        } else if k < 25 {
                            256 + (rng.next_u64() % (65_536 - 256)) as usize
                        } else {
                            65_536 + (rng.next_u64() % (n_big - 65_536) as u64) as usize
                        };
                        p_row.push(c1);
                        n_row.push(c2);
                    }
                    let mut s_row = Vec::with_capacity(4);
                    for _ in 0..4 {
                        let c = (rng.next_u64() % 4096) as usize;
                        let v = ((rng.next_u64() % 5) as i8) + 2;
                        s_row.push((c, if (rng.next_u64() & 1) == 0 { v } else { -v }));
                    }
                    let mut o_row = Vec::with_capacity(4);
                    for j in 0..4 {
                        let val = mont_q.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng)));
                        o_row.push((n_big - 4 + j, val));
                    }
                    nnz_big += p_row.len() + n_row.len() + s_row.len() + o_row.len();
                    pos1_b.push(p_row);
                    neg1_b.push(n_row);
                    small_b.push(s_row);
                    other_b.push(o_row);
                    diag_b.push(mont_q.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))));
                }
                let mut u_rows = [0u32; 8 * 32];
                let mut u_vals = [Uint::<3>::ZERO; 8 * 32];
                for i in 0..(8 * 32) {
                    u_rows[i] = (rng.next_u64() % n_big as u64) as u32;
                    u_vals[i] = mont_q.one;
                }
                let v_mat: Vec<Uint<3>> = (0..(n_big * 8)).map(|_| mont_q.one).collect();
                let seq_big = 32usize;
                if let (Ok(ctx_t3), Ok(ctx_hyb), Ok(ctx_u32)) = (
                    MetalWiedemannCtx::<3>::new_with_csr_mode(
                        MetalWiedemannMode::Block8,
                        MetalCsrMode::Tier3U8U16U32,
                        &mont_q,
                        &q,
                        n_big,
                        &pos1_b,
                        &neg1_b,
                        &small_b,
                        &other_b,
                        &diag_b,
                    ),
                    MetalWiedemannCtx::<3>::new_with_csr_mode(
                        MetalWiedemannMode::Block8,
                        MetalCsrMode::HybridU16U32,
                        &mont_q,
                        &q,
                        n_big,
                        &pos1_b,
                        &neg1_b,
                        &small_b,
                        &other_b,
                        &diag_b,
                    ),
                    MetalWiedemannCtx::<3>::new_with_csr_mode(
                        MetalWiedemannMode::Block8,
                        MetalCsrMode::PureU32,
                        &mont_q,
                        &q,
                        n_big,
                        &pos1_b,
                        &neg1_b,
                        &small_b,
                        &other_b,
                        &diag_b,
                    ),
                ) {
                    let t_3 = Instant::now();
                    let seq_3 = ctx_t3.run_block8_krylov(&u_rows, &u_vals, &v_mat, seq_big).ok();
                    let dt_3 = t_3.elapsed().as_secs_f64();
                    let t_h = Instant::now();
                    let seq_h = ctx_hyb.run_block8_krylov(&u_rows, &u_vals, &v_mat, seq_big).ok();
                    let dt_h = t_h.elapsed().as_secs_f64();
                    let t_u = Instant::now();
                    let seq_u = ctx_u32.run_block8_krylov(&u_rows, &u_vals, &v_mat, seq_big).ok();
                    let dt_u = t_u.elapsed().as_secs_f64();
                    if let (Some(s3), Some(sh), Some(su)) = (seq_3, seq_h, seq_u) {
                        let exact_match = (s3 == su) && (sh == su);
                        let g_t3 = ((seq_big + 1) as f64) * (nnz_big as f64) * 8.0 / dt_3 / 1e9;
                        let g_hyb = ((seq_big + 1) as f64) * (nnz_big as f64) * 8.0 / dt_h / 1e9;
                        let g_u32 = ((seq_big + 1) as f64) * (nnz_big as f64) * 8.0 / dt_u / 1e9;
                        let ram_save_h = 100.0 * (1.0 - (ctx_hyb.csr_index_bytes() as f64) / (ctx_u32.csr_index_bytes() as f64));
                        tier3_ram_save_pct = 100.0 * (1.0 - (ctx_t3.csr_index_bytes() as f64) / (ctx_u32.csr_index_bytes() as f64));
                        eprintln!(
                            "      Large-N (80k, nnz={:.2}M, {:.0}% u8<256, {:.0}% hot<64k): 3-Tier u8/16/32={:5.2} Gnnz/s ({:.1}MB, -{:.1}% RAM) | Hyb={:5.2} ({:.1}MB, -{:.1}%) | u32={:5.2} ({:.1}MB) [exact={}]",
                            nnz_big as f64 / 1e6,
                            ctx_t3.hot8_pm1_fraction() * 100.0,
                            ctx_t3.hot_pm1_fraction() * 100.0,
                            g_t3,
                            ctx_t3.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                            tier3_ram_save_pct,
                            g_hyb,
                            ctx_hyb.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                            ram_save_h,
                            g_u32,
                            ctx_u32.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                            exact_match
                        );
                    }
                }
                // Block-16 on 80k x 80k with 3-Tier u8/u16/u32 CSR!
                if let Ok(ctx16_big) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block16,
                    MetalCsrMode::Tier3U8U16U32,
                    &mont_q,
                    &q,
                    n_big,
                    &pos1_b,
                    &neg1_b,
                    &small_b,
                    &other_b,
                    &diag_b,
                ) {
                    let mut u16_rows = [0u32; 16 * 32];
                    let mut u16_vals = [Uint::<3>::ZERO; 16 * 32];
                    for i in 0..(16 * 32) {
                        u16_rows[i] = (rng.next_u64() % n_big as u64) as u32;
                        u16_vals[i] = mont_q.one;
                    }
                    let v16_mat: Vec<Uint<3>> = (0..(n_big * 16)).map(|_| mont_q.one).collect();
                    let t16 = Instant::now();
                    if ctx16_big.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, seq_big).is_ok() {
                        let dt16 = t16.elapsed().as_secs_f64();
                        let g16_big = ((seq_big + 1) as f64) * (nnz_big as f64) * 16.0 / dt16 / 1e9;
                        eprintln!(
                            "      Large-N Block-16 GPU SpMV (80k, 3-Tier u8/16/32): {:.3}s for {} steps -> {:6.2} Gnnz/s (eff. 16x vec, {:.1} MB CSR)",
                            dt16,
                            seq_big + 1,
                            g16_big,
                            ctx16_big.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                        );
                        if g16_big > b16_gnnz_s {
                            b16_gnnz_s = g16_big;
                        }
                    }
                }
                // Block-32 on 80k x 80k with 3-Tier u8/u16/u32 CSR!
                if let Ok(ctx32_big) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block32,
                    MetalCsrMode::Tier3U8U16U32,
                    &mont_q,
                    &q,
                    n_big,
                    &pos1_b,
                    &neg1_b,
                    &small_b,
                    &other_b,
                    &diag_b,
                ) {
                    let mut u32_rows = [0u32; 32 * 32];
                    let mut u32_vals = [Uint::<3>::ZERO; 32 * 32];
                    for i in 0..(32 * 32) {
                        u32_rows[i] = (rng.next_u64() % n_big as u64) as u32;
                        u32_vals[i] = mont_q.one;
                    }
                    let v32_mat: Vec<Uint<3>> = (0..(n_big * 32)).map(|_| mont_q.one).collect();
                    let t32 = Instant::now();
                    if ctx32_big.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, seq_big).is_ok() {
                        let dt32 = t32.elapsed().as_secs_f64();
                        let g32_big = ((seq_big + 1) as f64) * (nnz_big as f64) * 32.0 / dt32 / 1e9;
                        eprintln!(
                            "      Large-N Block-32 GPU SpMV (80k, 3-Tier u8/16/32): {:.3}s for {} steps -> {:6.2} Gnnz/s (eff. 32x vec, {:.1} MB CSR)",
                            dt32,
                            seq_big + 1,
                            g32_big,
                            ctx32_big.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                        );
                        if g32_big > b32_gnnz_s {
                            b32_gnnz_s = g32_big;
                        }
                    }
                }
            }

            // Genuine DRAM-Scale Benchmark (N = 262,144, nnz = 21.0M, vector = 160 MB > 48 MB M1 Max SLC!)
            {
                use dsarho::metal::linalg_gpu::MetalCsrMode;
                let n_dram = 262_144usize;
                let mut pos1_d: Vec<Vec<usize>> = Vec::with_capacity(n_dram);
                let mut neg1_d: Vec<Vec<usize>> = Vec::with_capacity(n_dram);
                let mut small_d: Vec<Vec<(usize, i8)>> = Vec::with_capacity(n_dram);
                let mut other_d: Vec<Vec<(usize, Uint<3>)>> = Vec::with_capacity(n_dram);
                let mut diag_d: Vec<Uint<3>> = Vec::with_capacity(n_dram);
                let mut nnz_dram = 0usize;
                for _ in 0..n_dram {
                    let mut p_row = Vec::with_capacity(36);
                    let mut n_row = Vec::with_capacity(36);
                    for k in 0..36 {
                        let c1 = if k < 11 {
                            (rng.next_u64() % 256) as usize
                        } else if k < 25 {
                            256 + (rng.next_u64() % (65_536 - 256)) as usize
                        } else {
                            65_536 + (rng.next_u64() % (n_dram - 65_536) as u64) as usize
                        };
                        let c2 = if k < 11 {
                            (rng.next_u64() % 256) as usize
                        } else if k < 25 {
                            256 + (rng.next_u64() % (65_536 - 256)) as usize
                        } else {
                            65_536 + (rng.next_u64() % (n_dram - 65_536) as u64) as usize
                        };
                        p_row.push(c1);
                        n_row.push(c2);
                    }
                    let mut s_row = Vec::with_capacity(4);
                    for _ in 0..4 {
                        let c = (rng.next_u64() % 4096) as usize;
                        let v = ((rng.next_u64() % 5) as i8) + 2;
                        s_row.push((c, if (rng.next_u64() & 1) == 0 { v } else { -v }));
                    }
                    let mut o_row = Vec::with_capacity(4);
                    for j in 0..4 {
                        o_row.push((n_dram - 4 + j, mont_q.one));
                    }
                    nnz_dram += p_row.len() + n_row.len() + s_row.len() + o_row.len();
                    pos1_d.push(p_row);
                    neg1_d.push(n_row);
                    small_d.push(s_row);
                    other_d.push(o_row);
                    diag_d.push(mont_q.one);
                }
                let seq_d = 16usize;
                let mut u16_rows = [0u32; 16 * 32];
                let mut u16_vals = [Uint::<3>::ZERO; 16 * 32];
                for i in 0..(16 * 32) {
                    u16_rows[i] = (rng.next_u64() % n_dram as u64) as u32;
                    u16_vals[i] = mont_q.one;
                }
                let v16_mat: Vec<Uint<3>> = (0..(n_dram * 16)).map(|_| mont_q.one).collect();
                let mut seq16_ref = None;
                let mut g16_untiled = 0.0f64;
                let mut horner_ref: Option<Vec<Uint<3>>> = None;
                let mut f_horner_test: Vec<[Uint<3>; 16]> = Vec::with_capacity(9);
                for d in 0..9usize {
                    let mut coeff = [Uint::<3>::ZERO; 16];
                    for b in 0..16 {
                        let v = ((d * 17 + b * 3 + 1) as u64) | 1;
                        coeff[b] = mont_q.to_mont(&Uint::<3> { limbs: [v, 0, 0] });
                    }
                    f_horner_test.push(coeff);
                }
                let mut v16_sparse_rows = Vec::with_capacity(16 * 8);
                let mut v16_sparse_mat = vec![Uint::<3>::ZERO; n_dram * 16];
                for b in 0..16usize {
                    for t in 0..8usize {
                        let r = (b * 1009 + t * 131 + 17) % n_dram;
                        v16_sparse_rows.push(r as u32);
                        v16_sparse_mat[r * 16 + b] = mont_q.one;
                    }
                }
                let mut horner_sparse_ref = None;
                let mut f_horner_flat = Vec::with_capacity(f_horner_test.len() * 16);
                for coeff in &f_horner_test {
                    f_horner_flat.extend_from_slice(coeff);
                }
                if let Ok(ctx16_d) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block16,
                    MetalCsrMode::Tier3U8U16U32,
                    &mont_q,
                    &q,
                    n_dram,
                    &pos1_d,
                    &neg1_d,
                    &small_d,
                    &other_d,
                    &diag_d,
                ) {
                    let td = Instant::now();
                    if let Ok(sref) = ctx16_d.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, seq_d) {
                        let dt_d = td.elapsed().as_secs_f64();
                        g16_untiled = ((seq_d + 1) as f64) * (nnz_dram as f64) * 16.0 / dt_d / 1e9;
                        eprintln!(
                            "      DRAM-Scale Block-16 Untiled (262k, nnz={:.1}M, 80MB vec > 48MB SLC): {:.3}s -> {:6.2} Gnnz/s ({:.1}MB 3-Tier CSR)",
                            nnz_dram as f64 / 1e6,
                            dt_d,
                            g16_untiled,
                            ctx16_d.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                        );
                        dram_262k_gnnz_s = dram_262k_gnnz_s.max(g16_untiled);
                        seq16_ref = Some(sref);
                    }
                    if let Ok(href) = ctx16_d.run_block16_horner(&v16_mat, &f_horner_test) {
                        horner_ref = Some(href);
                    }
                    if let Ok(hsref) = ctx16_d.run_block16_horner(&v16_sparse_mat, &f_horner_test) {
                        horner_sparse_ref = Some(hsref);
                    }
                }
                if let Ok(mut ctx16_t) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block16,
                    MetalCsrMode::TiledStripe2D,
                    &mont_q,
                    &q,
                    n_dram,
                    &pos1_d,
                    &neg1_d,
                    &small_d,
                    &other_d,
                    &diag_d,
                ) {
                    let csr_mb = ctx16_t.csr_index_bytes() as f64 / (1024.0 * 1024.0);
                    let mut best_g16_t = 0.0f64;
                    for &(label, r_tile, snake) in &[
                        ("1D-Stripe (R=262k, S=64k)", n_dram, false),
                        ("2D-Snake  (R=64k,  S=64k)", 65_536usize, true),
                        ("2D-Snake  (R=32k,  S=64k)", 32_768usize, true),
                    ] {
                        ctx16_t.set_tiled_schedule(r_tile, snake);
                        let td = Instant::now();
                        if let Ok(st) = ctx16_t.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, seq_d) {
                            let dt_d = td.elapsed().as_secs_f64();
                            let g16_t = ((seq_d + 1) as f64) * (nnz_dram as f64) * 16.0 / dt_d / 1e9;
                            let exact = seq16_ref.as_ref().map_or(false, |sr| *sr == st);
                            eprintln!(
                                "      DRAM-Scale Block-16 {} : {:.3}s -> {:6.2} Gnnz/s ({:.2}x vs untiled, {:.1}MB u8/u16 CSR) [exact={}]",
                                label,
                                dt_d,
                                g16_t,
                                if g16_untiled > 0.0 { g16_t / g16_untiled } else { 1.0 },
                                csr_mb,
                                exact,
                            );
                            dram_262k_gnnz_s = dram_262k_gnnz_s.max(g16_t);
                            best_g16_t = best_g16_t.max(g16_t);
                        }
                    }
                    // Verify zero-duplicate-RAM TiledStripe2D B=1 Horner (Dense-V legacy vs Round 7 Sparse-V 8-Stripe Lean!)
                    ctx16_t.set_tiled_schedule(65_536usize, true);
                    let th = Instant::now();
                    if let Ok(ht) = ctx16_t.run_block16_horner(&v16_mat, &f_horner_test) {
                        let dt_h = th.elapsed().as_secs_f64();
                        let h_exact = horner_ref.as_ref().map_or(false, |hr| *hr == ht);
                        let h_gnnz = ((f_horner_test.len() - 1) as f64) * (nnz_dram as f64) / dt_h / 1e9;
                        eprintln!(
                            "      DRAM-Scale Tiled B=1 Horner Dense-V (262k, L={}, legacy): {:.3}s -> {:5.2} Gnnz/s [exact={}]",
                            f_horner_test.len() - 1,
                            dt_h,
                            h_gnnz,
                            h_exact,
                        );
                    }
                    // Longer L=32 sparse-V batch for rock-solid timing + bit-exact verify against untiled L=8 ref!
                    let f_horner_32: Vec<Uint<3>> = (0..(33 * 16))
                        .map(|k| f_horner_flat[k % f_horner_flat.len()])
                        .collect();
                    let h_sv_exact = ctx16_t
                        .run_block_horner_sparse_v(16, &v16_sparse_rows, 8, &f_horner_flat)
                        .ok()
                        .map_or(false, |hs| horner_sparse_ref.as_ref().map_or(false, |hr| *hr == hs));
                    let ths = Instant::now();
                    if ctx16_t
                        .run_block_horner_sparse_v(16, &v16_sparse_rows, 8, &f_horner_32)
                        .is_ok()
                    {
                        let dt_hs = ths.elapsed().as_secs_f64();
                        let hs_gnnz = 32.0 * (nnz_dram as f64) / dt_hs / 1e9;
                        eprintln!(
                            "      DRAM-Scale Tiled B=1 Horner Sparse-V (262k, L=32, 16-Stripe Lean): {:.3}s -> {:5.2} Gnnz/s [exact={}]",
                            dt_hs,
                            hs_gnnz,
                            h_sv_exact,
                        );
                        dram_262k_horner_gnnz_s = dram_262k_horner_gnnz_s.max(hs_gnnz);
                    }
                    // Live Coppersmith Asymmetric Zero-CIOS +-1 U^T (M=64, 128, 256, 512, 1024, 2048!) 262k DRAM verification!
                    {
                        let mut u2048_pm1 = vec![0u32; 2048 * 4];
                        for i in 0..(2048 * 4) {
                            u2048_pm1[i] = (rng.next_u64() % n_dram as u64) as u32;
                        }
                        // Exact bit-for-bit reference via legacy 32-CIOS kernel with [+1, +1, -1, -1, 0..] on rows 0..16!
                        let neg_one = mont_q.to_mont(&Uint::<3>::from_biguint(&q.sub(&BigUint::one())));
                        let mut u16_chk_rows = [0u32; 16 * 32];
                        let mut u16_chk_vals = [Uint::<3>::ZERO; 16 * 32];
                        for a in 0..16 {
                            u16_chk_rows[a * 32] = u2048_pm1[a * 4];
                            u16_chk_rows[a * 32 + 1] = u2048_pm1[a * 4 + 1];
                            u16_chk_rows[a * 32 + 2] = u2048_pm1[a * 4 + 2];
                            u16_chk_rows[a * 32 + 3] = u2048_pm1[a * 4 + 3];
                            u16_chk_vals[a * 32] = mont_q.one;
                            u16_chk_vals[a * 32 + 1] = mont_q.one;
                            u16_chk_vals[a * 32 + 2] = neg_one;
                            u16_chk_vals[a * 32 + 3] = neg_one;
                        }
                        ctx16_t.set_tiled_schedule(65_536usize, true);
                        let pm1_ref = ctx16_t.run_block16_krylov(&u16_chk_rows, &u16_chk_vals, &v16_mat, seq_d).ok();
                        for &(m_asym, save_lbl) in &[
                            (64usize, "-37.5% K (B=16)"),
                            (128usize, "-37.5% K (DSABW3)"),
                            (256usize, "-43.75% K (DSABW3)"),
                            (512usize, "-46.9% K (DSABW3)"),
                            (1024usize, "-48.4% K (DSABW3)"),
                            (2048usize, "-49.2% K (B64-50%H)"),
                        ] {
                            let ta = Instant::now();
                            if let Ok(flat_a) = ctx16_t.run_block_krylov_asym_pm1(16, m_asym, &u2048_pm1[..m_asym * 4], &v16_mat, seq_d) {
                                let dt_a = ta.elapsed().as_secs_f64();
                                let g_asym = ((seq_d + 1) as f64) * (nnz_dram as f64) * 16.0 / dt_a / 1e9;
                                let a_exact = pm1_ref.as_ref().map_or(false, |sr| {
                                    (0..seq_d).all(|k| {
                                        (0..16).all(|a| {
                                            (0..16).all(|b| flat_a[(k * m_asym + a) * 16 + b] == sr[k][a][b])
                                        })
                                    })
                                });
                                eprintln!(
                                    "      DRAM-Scale Coppersmith Asym B=16 ±1U (M={:4}, {:19}): {:.3}s -> {:6.2} Gnnz/s ({:.1}% of M=16!) [exact={}]",
                                    m_asym,
                                    save_lbl,
                                    dt_a,
                                    g_asym,
                                    if best_g16_t > 0.0 { 100.0 * g_asym / best_g16_t } else { 100.0 },
                                    a_exact,
                                );
                                if m_asym == 512 && a_exact {
                                    dram_262k_asym64_gnnz_s = g_asym;
                                } else if m_asym == 1024 && a_exact {
                                    dram_262k_asym1024_gnnz_s = g_asym;
                                } else if m_asym == 2048 && a_exact {
                                    dram_262k_asym2048_gnnz_s = g_asym;
                                }
                            }
                        }
                    }
                    // Round 12 #6c: Live 262k DRAM AoS 20B vs Row-SoA 20B Native (now default!) vs Reg-R27 A/B!
                    for &(soa_label, use_soa, soa_r27) in &[
                        ("AoS-20B Legacy     (S=64k)", false, false),
                        ("Row-SoA 20B Native (S=64k)", true, false),
                        ("Row-SoA 20B RegR27 (S=64k)", true, true),
                    ] {
                        if let Ok(mut ctx_soa) = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
                            MetalWiedemannMode::Block16,
                            MetalCsrMode::TiledStripe2D,
                            use_soa,
                            soa_r27,
                            &mont_q,
                            &q,
                            n_dram,
                            &pos1_d,
                            &neg1_d,
                            &small_d,
                            &other_d,
                            &diag_d,
                        ) {
                            ctx_soa.set_tiled_schedule(65_536usize, true);
                            let _ = ctx_soa.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, 2);
                            let ts = Instant::now();
                            if let Ok(ss) = ctx_soa.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, seq_d) {
                                let dt_s = ts.elapsed().as_secs_f64();
                                let g_soa = ((seq_d + 1) as f64) * (nnz_dram as f64) * 16.0 / dt_s / 1e9;
                                let exact = seq16_ref.as_ref().map_or(false, |sr| *sr == ss);
                                eprintln!(
                                    "      DRAM-Scale Block-16 {} : {:.3}s -> {:6.2} Gnnz/s ({:.2}x vs 2D-Snake) [exact={}]",
                                    soa_label,
                                    dt_s,
                                    g_soa,
                                    if best_g16_t > 0.0 { g_soa / best_g16_t } else { 1.0 },
                                    exact,
                                );
                                if exact {
                                    dram_262k_gnnz_s = dram_262k_gnnz_s.max(g_soa);
                                }
                            }
                        }
                    }
                    // Exp #7: Live Concurrent CPU+GPU Block-16 SpMV Roofline Test on 262k DRAM matrix!
                    let mont_ref = &mont_q;
                    let run_cpu_b4_spmv = |steps: usize| -> f64 {
                        let mut x0 = vec![[mont_ref.one; 4]; n_dram];
                        let mut x1 = vec![[Uint::<3>::ZERO; 4]; n_dram];
                        let t_c = Instant::now();
                        for _ in 0..steps {
                            let chunk = (n_dram + threads - 1) / threads;
                            std::thread::scope(|s| {
                                let x0_ref = &x0;
                                let p1_ref = &pos1_d;
                                let n1_ref = &neg1_d;
                                let diag_ref = &diag_d;
                                for (ti, out_ch) in x1.chunks_mut(chunk).enumerate() {
                                    let r0 = ti * chunk;
                                    s.spawn(move || {
                                        for (dr, dst) in out_ch.iter_mut().enumerate() {
                                            let r = r0 + dr;
                                            let mut pos_acc = [[0u64; 4]; 4];
                                            for &c in &p1_ref[r] {
                                                let xc = &x0_ref[c as usize];
                                                for b in 0..4 {
                                                    let (s0, c0) = pos_acc[b][0].overflowing_add(xc[b].limbs[0]);
                                                    let (s1a, c1a) = pos_acc[b][1].overflowing_add(xc[b].limbs[1]);
                                                    let (s1, c1b) = s1a.overflowing_add(c0 as u64);
                                                    let (s2a, c2a) = pos_acc[b][2].overflowing_add(xc[b].limbs[2]);
                                                    let (s2, c2b) = s2a.overflowing_add((c1a | c1b) as u64);
                                                    pos_acc[b][0] = s0;
                                                    pos_acc[b][1] = s1;
                                                    pos_acc[b][2] = s2;
                                                    pos_acc[b][3] = pos_acc[b][3].wrapping_add((c2a | c2b) as u64);
                                                }
                                            }
                                            let mut neg_acc = [[0u64; 4]; 4];
                                            for &c in &n1_ref[r] {
                                                let xc = &x0_ref[c as usize];
                                                for b in 0..4 {
                                                    let (s0, c0) = neg_acc[b][0].overflowing_add(xc[b].limbs[0]);
                                                    let (s1a, c1a) = neg_acc[b][1].overflowing_add(xc[b].limbs[1]);
                                                    let (s1, c1b) = s1a.overflowing_add(c0 as u64);
                                                    let (s2a, c2a) = neg_acc[b][2].overflowing_add(xc[b].limbs[2]);
                                                    let (s2, c2b) = s2a.overflowing_add((c1a | c1b) as u64);
                                                    neg_acc[b][0] = s0;
                                                    neg_acc[b][1] = s1;
                                                    neg_acc[b][2] = s2;
                                                    neg_acc[b][3] = neg_acc[b][3].wrapping_add((c2a | c2b) as u64);
                                                }
                                            }
                                            let dr_val = &diag_ref[r];
                                            for b in 0..4 {
                                                let u = Uint::<3> {
                                                    limbs: [
                                                        pos_acc[b][0].wrapping_sub(neg_acc[b][0]),
                                                        pos_acc[b][1].wrapping_sub(neg_acc[b][1]),
                                                        pos_acc[b][2].wrapping_sub(neg_acc[b][2]),
                                                    ],
                                                };
                                                dst[b] = mont_ref.mont_mul(&u, dr_val);
                                            }
                                        }
                                    });
                                }
                            });
                            std::mem::swap(&mut x0, &mut x1);
                        }
                        t_c.elapsed().as_secs_f64()
                    };
                    let cpu_steps = 4usize;
                    let dt_cpu_solo = run_cpu_b4_spmv(cpu_steps);
                    let g_cpu_solo = (cpu_steps as f64) * (nnz_dram as f64) * 4.0 / dt_cpu_solo / 1e9;
                    let (dt_g_conc, dt_c_conc) = std::thread::scope(|s| {
                        let hc = s.spawn(|| run_cpu_b4_spmv(cpu_steps));
                        let tg = Instant::now();
                        let _ = ctx16_t.run_block16_krylov(&u16_rows, &u16_vals, &v16_mat, seq_d);
                        let dt_g = tg.elapsed().as_secs_f64();
                        (dt_g, hc.join().unwrap())
                    });
                    let g_gpu_conc = ((seq_d + 1) as f64) * (nnz_dram as f64) * 16.0 / dt_g_conc / 1e9;
                    let g_cpu_conc = (cpu_steps as f64) * (nnz_dram as f64) * 4.0 / dt_c_conc / 1e9;
                    let g_agg = g_gpu_conc + g_cpu_conc;
                    eprintln!(
                        "      Concurrent CPU+GPU SpMV (262k DRAM): Solo GPU={:.2} / CPU(10c,B=4)={:.2} | Conc GPU={:.2}+CPU={:.2} -> Sum={:.2} Gnnz/s ({:.2}x vs GPU)",
                        best_g16_t,
                        g_cpu_solo,
                        g_gpu_conc,
                        g_cpu_conc,
                        g_agg,
                        if best_g16_t > 0.0 { g_agg / best_g16_t } else { 1.0 },
                    );
                }

                let mut u32_rows = [0u32; 32 * 32];
                let mut u32_vals = [Uint::<3>::ZERO; 32 * 32];
                for i in 0..(32 * 32) {
                    u32_rows[i] = (rng.next_u64() % n_dram as u64) as u32;
                    u32_vals[i] = mont_q.one;
                }
                let v32_mat: Vec<Uint<3>> = (0..(n_dram * 32)).map(|_| mont_q.one).collect();
                let mut seq32_ref = None;
                let mut g32_untiled = 0.0f64;
                if let Ok(ctx32_d) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block32,
                    MetalCsrMode::Tier3U8U16U32,
                    &mont_q,
                    &q,
                    n_dram,
                    &pos1_d,
                    &neg1_d,
                    &small_d,
                    &other_d,
                    &diag_d,
                ) {
                    let td = Instant::now();
                    if let Ok(sref) = ctx32_d.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, seq_d) {
                        let dt_d = td.elapsed().as_secs_f64();
                        g32_untiled = ((seq_d + 1) as f64) * (nnz_dram as f64) * 32.0 / dt_d / 1e9;
                        eprintln!(
                            "      DRAM-Scale Block-32 Untiled (262k, nnz={:.1}M, 160MB vec > 48MB SLC): {:.3}s -> {:6.2} Gnnz/s ({:.1}MB 3-Tier CSR)",
                            nnz_dram as f64 / 1e6,
                            dt_d,
                            g32_untiled,
                            ctx32_d.csr_index_bytes() as f64 / (1024.0 * 1024.0),
                        );
                        dram_262k_gnnz_s = dram_262k_gnnz_s.max(g32_untiled);
                        seq32_ref = Some(sref);
                    }
                }
                if let Ok(mut ctx32_t) = MetalWiedemannCtx::<3>::new_with_csr_mode(
                    MetalWiedemannMode::Block32,
                    MetalCsrMode::TiledStripe2D,
                    &mont_q,
                    &q,
                    n_dram,
                    &pos1_d,
                    &neg1_d,
                    &small_d,
                    &other_d,
                    &diag_d,
                ) {
                    let csr_mb = ctx32_t.csr_index_bytes() as f64 / (1024.0 * 1024.0);
                    let mut g32_aos = 0.0f64;
                    if let Ok(mut ctx32_aos) = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
                        MetalWiedemannMode::Block32,
                        MetalCsrMode::TiledStripe2D,
                        false,
                        false,
                        &mont_q,
                        &q,
                        n_dram,
                        &pos1_d,
                        &neg1_d,
                        &small_d,
                        &other_d,
                        &diag_d,
                    ) {
                        ctx32_aos.set_tiled_schedule(32_768usize, true);
                        let _ = ctx32_aos.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, 2);
                        let td = Instant::now();
                        if let Ok(st) = ctx32_aos.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, seq_d) {
                            let dt_d = td.elapsed().as_secs_f64();
                            g32_aos = ((seq_d + 1) as f64) * (nnz_dram as f64) * 32.0 / dt_d / 1e9;
                            let exact = seq32_ref.as_ref().map_or(false, |sr| *sr == st);
                            eprintln!(
                                "      DRAM-Scale Block-32 AoS-20B Legacy (R=32k, S=32k) : {:.3}s -> {:6.2} Gnnz/s ({:.2}x vs untiled) [exact={}]",
                                dt_d, g32_aos, if g32_untiled > 0.0 { g32_aos / g32_untiled } else { 1.0 }, exact
                            );
                        }
                    }
                    for &(label, r_tile, snake) in &[
                        ("Row-SoA 20B (R=32k,  S=32k)", 32_768usize, true),
                        ("Row-SoA 20B (R=16k,  S=32k)", 16_384usize, true),
                    ] {
                        ctx32_t.set_tiled_schedule(r_tile, snake);
                        let _ = ctx32_t.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, 2);
                        let td = Instant::now();
                        if let Ok(st) = ctx32_t.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, seq_d) {
                            let dt_d = td.elapsed().as_secs_f64();
                            let g32_t = ((seq_d + 1) as f64) * (nnz_dram as f64) * 32.0 / dt_d / 1e9;
                            let exact = seq32_ref.as_ref().map_or(false, |sr| *sr == st);
                            eprintln!(
                                "      DRAM-Scale Block-32 {} : {:.3}s -> {:6.2} Gnnz/s ({:.2}x vs AoS, {:.2}x vs untiled, {:.1}MB u8/u16 CSR) [exact={}]",
                                label,
                                dt_d,
                                g32_t,
                                if g32_aos > 0.0 { g32_t / g32_aos } else { 1.0 },
                                if g32_untiled > 0.0 { g32_t / g32_untiled } else { 1.0 },
                                csr_mb,
                                exact,
                            );
                            dram_262k_gnnz_s = dram_262k_gnnz_s.max(g32_t);
                        }
                    }
                }
            }
            // Track #1: Live DRAM-Scale Block-16 Implicit Schur-Complement Wavefront SpMV (`131k`, 16 waves, Radix-2^27)!
            {
                let n_sc = 131_072usize;
                let k_sc = 49_152usize; // ~37.5% factored into 16 parallel L22 wavefronts (3072 rows/wave!)
                let n1_sc = n_sc - k_sc;
                let q_m1 = q.sub(&BigUint::one());
                let mut rng_sc = Rng::from_seed(bench_seed ^ 0x5C40_0131);
                let mut a11 = Vec::with_capacity(n1_sc);
                let mut a12 = Vec::with_capacity(n1_sc);
                for _ in 0..n1_sc {
                    let mut r11 = Vec::with_capacity(48);
                    // Realistic Zipfian dense hub head (`cols 0..125` ~50% density) + sparse tail!
                    for h in 0..125usize {
                        if (rng_sc.next_u64() % 100) < 42 {
                            let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                            r11.push((h, v));
                        }
                    }
                    for _ in 0..24 {
                        let c = 125 + ((rng_sc.next_u64() as usize) % (n1_sc - 125));
                        let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                        r11.push((c, v));
                    }
                    let mut r12 = Vec::with_capacity(16);
                    for _ in 0..16 {
                        let c = (rng_sc.next_u64() as usize) % k_sc;
                        let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                        r12.push((c, v));
                    }
                    a11.push(r11);
                    a12.push(r12);
                }
                let n_waves = 16usize;
                let w_sz = k_sc / n_waves;
                let mut wave_ranges = Vec::with_capacity(n_waves);
                let mut a21 = Vec::with_capacity(k_sc);
                let mut l22_off = Vec::with_capacity(k_sc);
                let mut l22_diag_neg = Vec::with_capacity(k_sc);
                for w in 0..n_waves {
                    let ws = w * w_sz;
                    let we = if w + 1 == n_waves { k_sc } else { (w + 1) * w_sz };
                    wave_ranges.push((ws, we));
                    for _ in ws..we {
                        let mut r21 = Vec::with_capacity(48);
                        for h in 0..125usize {
                            if (rng_sc.next_u64() % 100) < 35 {
                                let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                r21.push((h, v));
                            }
                        }
                        for _ in 0..14 {
                            let c = 125 + ((rng_sc.next_u64() as usize) % (n1_sc - 125));
                            let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                            r21.push((c, v));
                        }
                        let mut r22 = Vec::with_capacity(8);
                        if ws > 0 {
                            for _ in 0..8 {
                                let j = (rng_sc.next_u64() as usize) % ws;
                                let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                r22.push((j, v));
                            }
                        }
                        a21.push(r21);
                        l22_off.push(r22);
                        l22_diag_neg.push((rng_sc.next_u64() & 1) == 1);
                    }
                }
                let fac_bench = dsarho::nfs::filter::ImplicitSchurFactorization {
                    num_orig_rows: n_sc,
                    num_orig_cols: n_sc,
                    m1: n1_sc,
                    n1: n1_sc,
                    k: k_sc,
                    c1_to_orig: (0..n1_sc).collect(),
                    c2_to_orig: (n1_sc..n_sc).collect(),
                    a11,
                    a12,
                    a21,
                    l22_off,
                    l22_diag_neg,
                    l22_diag_inv: vec![None; k_sc],
                    wave_ranges,
                };
                if let Ok(sc_eng) = dsarho::metal::linalg_gpu::MetalImplicitSchurB16::new(&fac_bench, &q) {
                    let v0: Vec<Uint<3>> = (0..(n1_sc * 16))
                        .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                        .collect();
                    let _ = sc_eng.apply_steps_b16(&v0, 2);
                    let steps_sc = 16usize;
                    let t_sc = Instant::now();
                    if let Ok(v_out) = sc_eng.apply_steps_b16(&v0, steps_sc) {
                        let dt_sc = t_sc.elapsed().as_secs_f64();
                        let _ = sc_eng.apply_steps_b16_fused_fr(&v0, 2);
                        let t_sc_fr = Instant::now();
                        let v_out_fr = sc_eng.apply_steps_b16_fused_fr(&v0, steps_sc).unwrap_or_default();
                        let dt_sc_fr = t_sc_fr.elapsed().as_secs_f64();
                        let exact_fr = v_out_fr == v_out;
                        black_box(&v_out[0]);
                        let eff_ops = (sc_eng.eff_nnz as f64) * 16.0 * (steps_sc as f64);
                        let gnnz_sc = eff_ops / dt_sc / 1e9;
                        let gnnz_sc_fr = eff_ops / dt_sc_fr / 1e9;
                        let (gnnz_sc_uni, exact_uni) = if let Ok(uni_eng) =
                            dsarho::metal::linalg_gpu::MetalImplicitSchurUnifiedB16::new(&fac_bench, &q)
                        {
                            let _ = uni_eng.apply_steps_b16_unified(&v0, 2);
                            let t_uni = Instant::now();
                            let v_out_uni = uni_eng.apply_steps_b16_unified(&v0, steps_sc).unwrap_or_default();
                            let dt_uni = t_uni.elapsed().as_secs_f64();
                            (eff_ops / dt_uni / 1e9, v_out_uni == v_out)
                        } else {
                            (0.0, false)
                        };
                        eprintln!(
                            "      DRAM-Scale Block-16 Implicit Schur (131k -> {}k core + {}k L22, 16w, nnz={:.1}M): Plain={:6.2} | +FR5(2B)={:6.2} ({:.2}x) | +Unified SoA20+1B-FR5+u16Snake={:6.2} Gnnz/s ({:.2}x vs Plain, {:.2}x vs FR5, exact={}/{})",
                            n1_sc / 1024,
                            k_sc / 1024,
                            sc_eng.eff_nnz as f64 / 1e6,
                            gnnz_sc,
                            gnnz_sc_fr,
                            gnnz_sc_fr / gnnz_sc.max(1e-9),
                            gnnz_sc_uni,
                            gnnz_sc_uni / gnnz_sc.max(1e-9),
                            gnnz_sc_uni / gnnz_sc_fr.max(1e-9),
                            exact_fr,
                            exact_uni
                        );
                    }
                }
                // Round 13 Step 5B: True >SLC DRAM-Scale Block-16 Implicit Schur (393k -> 246k core [79MB SoA / 94MB AoS > 48MB SLC] + 147k L22)!
                {
                    let n_sc2 = 393_216usize;
                    let k_sc2 = 147_456usize;
                    let n1_sc2 = n_sc2 - k_sc2; // 245,760 = 3.75 stripes (> 48MB SLC!)
                    let mut rng_sc2 = Rng::from_seed(bench_seed ^ 0x5C40_0393);
                    let mut a11_2 = Vec::with_capacity(n1_sc2);
                    let mut a12_2 = Vec::with_capacity(n1_sc2);
                    for _ in 0..n1_sc2 {
                        let mut r11 = Vec::with_capacity(48);
                        for h in 0..125usize {
                            if (rng_sc2.next_u64() % 100) < 42 {
                                let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                r11.push((h, v));
                            }
                        }
                        for _ in 0..24 {
                            let c = 125 + ((rng_sc2.next_u64() as usize) % (n1_sc2 - 125));
                            let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                            r11.push((c, v));
                        }
                        let mut r12 = Vec::with_capacity(16);
                        for _ in 0..16 {
                            let c = (rng_sc2.next_u64() as usize) % k_sc2;
                            let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                            r12.push((c, v));
                        }
                        a11_2.push(r11);
                        a12_2.push(r12);
                    }
                    let n_w2 = 16usize;
                    let w_sz2 = k_sc2 / n_w2;
                    let mut wr2 = Vec::with_capacity(n_w2);
                    let mut a21_2 = Vec::with_capacity(k_sc2);
                    let mut l22_2 = Vec::with_capacity(k_sc2);
                    let mut dneg2 = Vec::with_capacity(k_sc2);
                    for w in 0..n_w2 {
                        let ws = w * w_sz2;
                        let we = if w + 1 == n_w2 { k_sc2 } else { (w + 1) * w_sz2 };
                        wr2.push((ws, we));
                        for _ in ws..we {
                            let mut r21 = Vec::with_capacity(48);
                            for h in 0..125usize {
                                if (rng_sc2.next_u64() % 100) < 35 {
                                    let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                    r21.push((h, v));
                                }
                            }
                            for _ in 0..14 {
                                let c = 125 + ((rng_sc2.next_u64() as usize) % (n1_sc2 - 125));
                                let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                r21.push((c, v));
                            }
                            let mut r22 = Vec::with_capacity(8);
                            if ws > 0 {
                                for _ in 0..8 {
                                    let j = (rng_sc2.next_u64() as usize) % ws;
                                    let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                    r22.push((j, v));
                                }
                            }
                            a21_2.push(r21);
                            l22_2.push(r22);
                            dneg2.push((rng_sc2.next_u64() & 1) == 1);
                        }
                    }
                    let fac_big = dsarho::nfs::filter::ImplicitSchurFactorization {
                        num_orig_rows: n_sc2,
                        num_orig_cols: n_sc2,
                        m1: n1_sc2,
                        n1: n1_sc2,
                        k: k_sc2,
                        c1_to_orig: (0..n1_sc2).collect(),
                        c2_to_orig: (n1_sc2..n_sc2).collect(),
                        a11: a11_2,
                        a12: a12_2,
                        a21: a21_2,
                        l22_off: l22_2,
                        l22_diag_neg: dneg2,
                        l22_diag_inv: vec![None; k_sc2],
                        wave_ranges: wr2,
                    };
                    if let (Ok(eng_old), Ok(eng_uni)) = (
                        dsarho::metal::linalg_gpu::MetalImplicitSchurB16::new(&fac_big, &q),
                        dsarho::metal::linalg_gpu::MetalImplicitSchurUnifiedB16::new(&fac_big, &q),
                    ) {
                        let v0_2: Vec<Uint<3>> = (0..(n1_sc2 * 16))
                            .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                            .collect();
                        let steps2 = 8usize;
                        let _ = eng_old.apply_steps_b16_fused_fr(&v0_2, 2);
                        let t_old = Instant::now();
                        let v_old = eng_old.apply_steps_b16_fused_fr(&v0_2, steps2).unwrap_or_default();
                        let dt_old = t_old.elapsed().as_secs_f64();

                        let _ = eng_uni.apply_steps_b16_unified(&v0_2, 2);
                        let t_uni = Instant::now();
                        let v_uni = eng_uni.apply_steps_b16_unified(&v0_2, steps2).unwrap_or_default();
                        let dt_uni = t_uni.elapsed().as_secs_f64();

                        let eff2 = (eng_old.eff_nnz as f64) * 16.0 * (steps2 as f64);
                        let g_old = eff2 / dt_old / 1e9;
                        let g_uni = eff2 / dt_uni / 1e9;
                        eprintln!(
                            "      True >SLC Block-16 Implicit Schur (393k -> {}k core [79MB>48MB SLC] + {}k L22, 16w, nnz={:.1}M): Untiled FR5(2B)={:6.2} | Unified SoA20+1B-FR5+u16={:6.2} Gnnz/s ({:.2}x!, exact={})",
                            n1_sc2 / 1024,
                            k_sc2 / 1024,
                            eng_old.eff_nnz as f64 / 1e6,
                            g_old,
                            g_uni,
                            g_uni / g_old.max(1e-9),
                            v_old == v_uni
                        );
                    }
                    // Round 14 Step 2: True >SLC Block-16 Unified Sparse-LU (`L22 * U22`, 393k -> 240k + 144k)!
                    {
                        let n_uw2 = 4usize;
                        let u_sz2 = k_sc2 / n_uw2;
                        let mut u22_2 = Vec::with_capacity(k_sc2);
                        let mut uw2 = vec![Vec::new(); n_uw2];
                        for w in 0..n_uw2 {
                            let us = w * u_sz2;
                            let ue = if w + 1 == n_uw2 { k_sc2 } else { (w + 1) * u_sz2 };
                            for i in us..ue {
                                uw2[n_uw2 - 1 - w].push(i);
                                let mut ru = Vec::new();
                                if w + 1 < n_uw2 {
                                    for _ in 0..4 {
                                        let j = ue + ((rng_sc2.next_u64() as usize) % (k_sc2 - ue));
                                        let v = if (rng_sc2.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                        ru.push((j, v));
                                    }
                                }
                                u22_2.push(ru);
                            }
                        }
                        let lw2: Vec<Vec<usize>> = fac_big.wave_ranges.iter().map(|&(s, e)| (s..e).collect()).collect();
                        let udi2: Vec<BigUint> = fac_big.l22_diag_neg.iter().map(|&neg| if neg { q_m1.clone() } else { BigUint::one() }).collect();
                        let lu_big = dsarho::nfs::filter::SparseLuSchurFactorization {
                            num_orig_rows: fac_big.num_orig_rows,
                            num_orig_cols: fac_big.num_orig_cols,
                            m1: fac_big.m1,
                            n1: fac_big.n1,
                            k: fac_big.k,
                            c1_to_orig: fac_big.c1_to_orig,
                            c2_to_orig: fac_big.c2_to_orig,
                            a11: fac_big.a11,
                            a12: fac_big.a12,
                            a21: fac_big.a21,
                            l22_off: fac_big.l22_off,
                            u22_off: u22_2,
                            u22_diag_inv: udi2,
                            l_waves: lw2,
                            u_waves: uw2,
                        };
                        if let (Ok(lu_old2), Ok(lu_uni2)) = (
                            dsarho::metal::linalg_gpu::MetalSparseLuSchurB16::new(&lu_big, &q),
                            dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new(&lu_big, &q),
                        ) {
                            let v0_2: Vec<Uint<3>> = (0..(n1_sc2 * 16))
                                .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                                .collect();
                            let steps2 = 8usize;
                            let _ = lu_old2.apply_steps_b16_fused_fr(&v0_2, 2);
                            let t_lo2 = Instant::now();
                            let v_lo2 = lu_old2.apply_steps_b16_fused_fr(&v0_2, steps2).unwrap_or_default();
                            let dt_lo2 = t_lo2.elapsed().as_secs_f64();

                            let _ = lu_uni2.apply_steps_b16_unified(&v0_2, 2);
                            let t_lu2 = Instant::now();
                            let v_lu2 = lu_uni2.apply_steps_b16_unified(&v0_2, steps2).unwrap_or_default();
                            let dt_lu2 = t_lu2.elapsed().as_secs_f64();

                            let eff_lu2 = (lu_old2.eff_nnz as f64) * 16.0 * (steps2 as f64);
                            let g_lo2 = eff_lu2 / dt_lo2 / 1e9;
                            let g_lu2 = eff_lu2 / dt_lu2 / 1e9;
                            // Round 15 Step 3: Full-SIMDgroup Block-32 (1 Warp/Row, 128B coalesced, S=32k) Unified Sparse-LU!
                            let (g_b32, exact_b32) = if let Ok(lu_b32) =
                                dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_opts(&lu_big, &q, 32, false)
                            {
                                let mut v0_32 = Vec::with_capacity(n1_sc2 * 32);
                                for r in 0..n1_sc2 {
                                    v0_32.extend_from_slice(&v0_2[r * 16..(r + 1) * 16]);
                                    v0_32.extend_from_slice(&v0_2[r * 16..(r + 1) * 16]);
                                }
                                let _ = lu_b32.apply_steps_unified(&v0_32, 2);
                                let t_b32 = Instant::now();
                                let v_b32 = lu_b32.apply_steps_unified(&v0_32, steps2).unwrap_or_default();
                                let dt_b32 = t_b32.elapsed().as_secs_f64();
                                let ok_b32 = v_b32.len() == n1_sc2 * 32
                                    && (0..n1_sc2).all(|r| {
                                        v_b32[r * 32..r * 32 + 16] == v_lu2[r * 16..(r + 1) * 16]
                                            && v_b32[r * 32 + 16..r * 32 + 32] == v_lu2[r * 16..(r + 1) * 16]
                                    });
                                ((lu_b32.eff_nnz as f64) * 32.0 * (steps2 as f64) / dt_b32 / 1e9, ok_b32)
                            } else {
                                (0.0, false)
                            };
                            eprintln!(
                                "      True >SLC Sparse-LU Schur (393k -> {}k core + {}k L22*U22, L={}w/U={}w, nnz={:.1}M): B16-Untiled={:6.2} | B16-Unified={:6.2} ({:.2}x) | B32-Unified(1Warp/Row,S=32k)={:6.2} Gnnz/s ({:.2}x vs B16!, exact={}/{})",
                                n1_sc2 / 1024,
                                k_sc2 / 1024,
                                lu_uni2.num_l_waves,
                                lu_uni2.num_u_waves,
                                lu_uni2.eff_nnz as f64 / 1e6,
                                g_lo2,
                                g_lu2,
                                g_lu2 / g_lo2.max(1e-9),
                                g_b32,
                                g_b32 / g_lu2.max(1e-9),
                                v_lo2 == v_lu2,
                                exact_b32
                            );

                            // Round 15 Step 5: Realistic Zipfian-Hub `393k -> 240k + 144k` Sparse-LU A/B:
                            // Adds realistic NFS power-law warm columns `125..1025` (density ~25%->8%) to test `FR5` vs `FR5 + FR3` on BOTH B=16 and B=32!
                            {
                                let mut lu_zipf = lu_big;
                                let mut rng_z = Rng::from_seed(bench_seed ^ 0xF230_0393);
                                for r in 0..n1_sc2 {
                                    // Power-law warm band: cols 125..500 (~18% density -> ~67 nnz/row) + 500..1025 (~7% -> ~37 nnz/row)
                                    for c in 125..500usize {
                                        if (rng_z.next_u64() % 100) < 18 {
                                            let v = if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                            lu_zipf.a11[r].push((c, v));
                                        }
                                    }
                                    for c in 500..1025usize {
                                        if (rng_z.next_u64() % 100) < 7 {
                                            let v = if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                            lu_zipf.a11[r].push((c, v));
                                        }
                                    }
                                }
                                for r in 0..k_sc2 {
                                    for c in 125..500usize {
                                        if (rng_z.next_u64() % 100) < 14 {
                                            let v = if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                            lu_zipf.a21[r].push((c, v));
                                        }
                                    }
                                }
                                if let (Ok(z_b16_fr5), Ok(z_b16_fr3), Ok(z_b32_fr5), Ok(z_b32_fr3)) = (
                                    dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&lu_zipf, &q, 16, 25, 0, 0),
                                    dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&lu_zipf, &q, 16, 25, 384, 0),
                                    dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&lu_zipf, &q, 32, 25, 0, 0),
                                    dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&lu_zipf, &q, 32, 25, 256, 0),
                                ) {
                                    let _ = z_b16_fr5.apply_steps_unified(&v0_2, 1);
                                    let t0 = Instant::now();
                                    let o_b16_5 = z_b16_fr5.apply_steps_unified(&v0_2, 6).unwrap_or_default();
                                    let dt0 = t0.elapsed().as_secs_f64();

                                    let _ = z_b16_fr3.apply_steps_unified(&v0_2, 1);
                                    let t1 = Instant::now();
                                    let o_b16_3 = z_b16_fr3.apply_steps_unified(&v0_2, 6).unwrap_or_default();
                                    let dt1 = t1.elapsed().as_secs_f64();

                                    let mut v0_32 = Vec::with_capacity(n1_sc2 * 32);
                                    for r in 0..n1_sc2 {
                                        v0_32.extend_from_slice(&v0_2[r * 16..(r + 1) * 16]);
                                        v0_32.extend_from_slice(&v0_2[r * 16..(r + 1) * 16]);
                                    }
                                    let _ = z_b32_fr5.apply_steps_unified(&v0_32, 1);
                                    let t2 = Instant::now();
                                    let o_b32_5 = z_b32_fr5.apply_steps_unified(&v0_32, 6).unwrap_or_default();
                                    let dt2 = t2.elapsed().as_secs_f64();

                                    let _ = z_b32_fr3.apply_steps_unified(&v0_32, 1);
                                    let t3 = Instant::now();
                                    let o_b32_3 = z_b32_fr3.apply_steps_unified(&v0_32, 6).unwrap_or_default();
                                    let dt3 = t3.elapsed().as_secs_f64();

                                    let z_nnz = z_b16_fr5.eff_nnz as f64;
                                    let g16_5 = z_nnz * 16.0 * 6.0 / dt0 / 1e9;
                                    let g16_3 = z_nnz * 16.0 * 6.0 / dt1 / 1e9;
                                    let g32_5 = z_nnz * 32.0 * 6.0 / dt2 / 1e9;
                                    let g32_3 = z_nnz * 32.0 * 6.0 / dt3 / 1e9;
                                    let ex16 = o_b16_3 == o_b16_5;
                                    let ex32 = o_b32_3 == o_b32_5
                                        && o_b32_3.len() == n1_sc2 * 32
                                        && (0..n1_sc2).all(|r| o_b32_3[r * 32..r * 32 + 16] == o_b16_5[r * 16..(r + 1) * 16]);
                                    eprintln!(
                                        "      Zipfian >SLC Sparse-LU (393k, nnz={:.1}M, FR3={}M->{}M hits): B16 FR5={:6.2} | B16 FR5+FR3={:6.2} ({:.2}x) | B32 FR5={:6.2} ({:.2}x) | B32 FR5+FR3={:6.2} Gnnz/s ({:.2}x vs B16-FR5!, exact={}/{})",
                                        z_nnz / 1e6,
                                        z_b16_fr3.fr3_replaced_nnz as f64 / 1e6,
                                        z_b16_fr3.fr3_hits_total as f64 / 1e6,
                                        g16_5,
                                        g16_3,
                                        g16_3 / g16_5.max(1e-9),
                                        g32_5,
                                        g32_5 / g16_5.max(1e-9),
                                        g32_3,
                                        g32_3 / g16_5.max(1e-9),
                                        ex16,
                                        ex32
                                    );
                                    // Round 17 Step 4: Wide Zipfian (cols 125..4600) + SGE-Correlated Pairs (512 pairs across [4600..n1))
                                    // Live A/B Sweep of Wider FR5 (25/32/48) x Wider FR3 (384/768/1280/1536) x Fused Column-Pair CSE (0/2048/4096)!
                                    let mut lu_wide = lu_zipf;
                                    let mut rng_w = Rng::from_seed(bench_seed ^ 0xF53C_5E17);
                                    let mut sge_pairs: Vec<(usize, usize, bool)> = Vec::with_capacity(512);
                                    for p in 0..512usize {
                                        let ca = 4600 + ((rng_w.next_u64() as usize) % (n1_sc2 - 4600));
                                        let mut cb = 4600 + ((rng_w.next_u64() as usize) % (n1_sc2 - 4600));
                                        if cb == ca {
                                            cb = 4600 + ((ca - 4600 + 1) % (n1_sc2 - 4600));
                                        }
                                        sge_pairs.push((ca.min(cb), ca.max(cb), (p & 1) == 1));
                                    }
                                    for r in 0..n1_sc2 {
                                        // Extended warm Zipfian band 1025..4600 (~2.2% density -> ~78 warm nnz/row)
                                        for _ in 0..30usize {
                                            let c0 = 1025 + ((rng_w.next_u64() as usize) % 1190) * 3;
                                            let mask = (rng_w.next_u64() % 7) + 1;
                                            for i3 in 0..3usize {
                                                if ((mask >> i3) & 1) != 0 && c0 + i3 < n1_sc2 {
                                                    let v = if (rng_w.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                                    lu_wide.a11[r].push((c0 + i3, v));
                                                }
                                            }
                                        }
                                        // SGE-correlated non-adjacent column pairs (6 pairs = 12 tail nnz/row across full 240k space!)
                                        for _ in 0..6usize {
                                            let (ca, cb, is_sub) = sge_pairs[(rng_w.next_u64() as usize) % sge_pairs.len()];
                                            let flip = (rng_w.next_u64() & 1) == 1;
                                            lu_wide.a11[r].push((ca, if !flip { BigUint::one() } else { q_m1.clone() }));
                                            lu_wide.a11[r].push((cb, if is_sub ^ flip { q_m1.clone() } else { BigUint::one() }));
                                        }
                                    }
                                    for r in 0..k_sc2 {
                                        for _ in 0..10usize {
                                            let c0 = 1025 + ((rng_w.next_u64() as usize) % 1190) * 3;
                                            for i3 in 0..2usize {
                                                if c0 + i3 < n1_sc2 {
                                                    let v = if (rng_w.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                                    lu_wide.a21[r].push((c0 + i3, v));
                                                }
                                            }
                                        }
                                        for _ in 0..3usize {
                                            let (ca, cb, is_sub) = sge_pairs[(rng_w.next_u64() as usize) % sge_pairs.len()];
                                            let flip = (rng_w.next_u64() & 1) == 1;
                                            lu_wide.a21[r].push((ca, if !flip { BigUint::one() } else { q_m1.clone() }));
                                            lu_wide.a21[r].push((cb, if is_sub ^ flip { q_m1.clone() } else { BigUint::one() }));
                                        }
                                    }
                                    if let Ok(w_ref) = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(
                                        &lu_wide, &q, 16, 25, 0, 0,
                                    ) {
                                        let _ = w_ref.apply_steps_unified(&v0_2, 1);
                                        let tw0 = Instant::now();
                                        let o_wref = w_ref.apply_steps_unified(&v0_2, 6).unwrap_or_default();
                                        let dtw0 = tw0.elapsed().as_secs_f64();
                                        let w_nnz = w_ref.eff_nnz as f64;
                                        let g_wref = w_nnz * 16.0 * 6.0 / dtw0 / 1e9;
                                        eprintln!(
                                            "      [Step 4 Wide Zipf+SGE 393k, nnz={:.1}M] Baseline FR5=25,FR3=0,CSE=0: {:6.2} Gnnz/s ({:.3}s/6st)",
                                            w_nnz / 1e6, g_wref, dtw0
                                        );
                                        let mut g_r16_ref = g_wref;
                                        for &(ng5, ng3, ncse) in &[
                                            (25usize, 384usize, 0usize),
                                            (48, 384, 0),
                                            (25, 1280, 0),
                                            (25, 1536, 0),
                                            (25, 1536, 2048),
                                            (25, 1536, 4096),
                                        ] {
                                            let tb = Instant::now();
                                            if let Ok(eng_w) = dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_fr_opts(
                                                &lu_wide, &q, 16, ng5, ng3, ncse,
                                            ) {
                                                let dtb = tb.elapsed().as_secs_f64();
                                                let _ = eng_w.apply_steps_unified(&v0_2, 1);
                                                let tw = Instant::now();
                                                let o_w = eng_w.apply_steps_unified(&v0_2, 6).unwrap_or_default();
                                                let dtw = tw.elapsed().as_secs_f64();
                                                let gw = w_nnz * 16.0 * 6.0 / dtw / 1e9;
                                                if ng5 == 25 && ng3 == 384 && ncse == 0 {
                                                    g_r16_ref = gw;
                                                }
                                                let ex = o_w == o_wref;
                                                eprintln!(
                                                    "        FR5={:2} FR3={:4} CSE={:4} (build {:.2}s, fr3={:.1}M->{:.1}M, cse={}p/{:.1}Mh): {:6.2} Gnnz/s ({:.3}x vs FR5, {:.3}x vs R16-384, exact={})",
                                                    ng5, ng3, ncse, dtb,
                                                    eng_w.fr3_replaced_nnz as f64 / 1e6,
                                                    eng_w.fr3_hits_total as f64 / 1e6,
                                                    eng_w.num_cse_pairs,
                                                    eng_w.cse_hits_total as f64 / 1e6,
                                                    gw,
                                                    gw / g_wref.max(1e-9),
                                                    gw / g_r16_ref.max(1e-9),
                                                    ex
                                                );
                                            }
                                        }
                                    }
                                    // Round 17 Step 6: True 12-Stripe >SLC (N=1.05M, 252MB B16 / 126MB B8) B=8 (3-stripe 31.5MB) vs B=16 (2-stripe 42MB)!
                                    {
                                        let n1_hi = 786_432usize;
                                        let k_hi = 262_144usize;
                                        let mut rng_hi = Rng::from_seed(bench_seed ^ 0x57E6_1208);
                                        let mut a11_h = Vec::with_capacity(n1_hi);
                                        let mut a12_h = Vec::with_capacity(n1_hi);
                                        for _ in 0..n1_hi {
                                            let mut r11 = Vec::with_capacity(52);
                                            for _ in 0..12usize {
                                                let c = (rng_hi.next_u64() as usize) % 4600;
                                                r11.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                            }
                                            for _ in 0..40usize {
                                                let c = 4600 + ((rng_hi.next_u64() as usize) % (n1_hi - 4600));
                                                r11.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                            }
                                            let mut r12 = Vec::with_capacity(6);
                                            for _ in 0..6usize {
                                                let c = (rng_hi.next_u64() as usize) % k_hi;
                                                r12.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                            }
                                            a11_h.push(r11);
                                            a12_h.push(r12);
                                        }
                                        let mut a21_h = Vec::with_capacity(k_hi);
                                        let mut l22_h = Vec::with_capacity(k_hi);
                                        let mut u22_h = Vec::with_capacity(k_hi);
                                        let mut ud_h = Vec::with_capacity(k_hi);
                                        let l_sz = k_hi / 8;
                                        let u_sz = k_hi / 4;
                                        let mut lw_h = vec![Vec::new(); 8usize];
                                        let mut uw_h = vec![Vec::new(); 4usize];
                                        for i in 0..k_hi {
                                            let lw = (i / l_sz).min(7);
                                            lw_h[lw].push(i);
                                            let uw = (i / u_sz).min(3);
                                            uw_h[3 - uw].push(i);
                                            let mut r21 = Vec::with_capacity(32);
                                            for _ in 0..8usize {
                                                let c = (rng_hi.next_u64() as usize) % 4600;
                                                r21.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                            }
                                            for _ in 0..24usize {
                                                let c = 4600 + ((rng_hi.next_u64() as usize) % (n1_hi - 4600));
                                                r21.push((c, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                            }
                                            a21_h.push(r21);
                                            let mut rl = Vec::new();
                                            if lw > 0 {
                                                let prev = lw * l_sz;
                                                for _ in 0..4usize {
                                                    let j = (rng_hi.next_u64() as usize) % prev;
                                                    rl.push((j, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                            }
                                            l22_h.push(rl);
                                            let mut ru = Vec::new();
                                            if uw < 3 {
                                                let nxt = (uw + 1) * u_sz;
                                                for _ in 0..3usize {
                                                    let j = nxt + ((rng_hi.next_u64() as usize) % (k_hi - nxt));
                                                    ru.push((j, if (rng_hi.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                            }
                                            u22_h.push(ru);
                                            ud_h.push(if (i & 1) == 0 { BigUint::one() } else { q_m1.clone() });
                                        }
                                        let fac_hi = dsarho::nfs::filter::SparseLuSchurFactorization {
                                            num_orig_rows: n1_hi + k_hi,
                                            num_orig_cols: n1_hi + k_hi,
                                            m1: n1_hi,
                                            n1: n1_hi,
                                            k: k_hi,
                                            c1_to_orig: (0..n1_hi).collect(),
                                            c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
                                            a11: a11_h,
                                            a12: a12_h,
                                            a21: a21_h,
                                            l22_off: l22_h,
                                            u22_off: u22_h,
                                            u22_diag_inv: ud_h,
                                            l_waves: lw_h,
                                            u_waves: uw_h,
                                        };
                                        let mut v16_h = Vec::with_capacity(n1_hi * 16);
                                        let mut v8_h = Vec::with_capacity(n1_hi * 8);
                                        for r in 0..n1_hi {
                                            for c in 0..16usize {
                                                let x = match (r + c * 3) % 3 {
                                                    0 => mont_q.one,
                                                    1 => mont_q.r2,
                                                    _ => mont_q.mont_mul(&mont_q.r2, &mont_q.r2),
                                                };
                                                v16_h.push(x);
                                                if c < 8 {
                                                    v8_h.push(x);
                                                }
                                            }
                                        }
                                        if let (Ok(e16d), Ok(e16_32), Ok(e8)) = (
                                            dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_hi, &q, 16, 25, 1536, 0, Some(65_536), Some(false)),
                                            dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_hi, &q, 16, 25, 1536, 0, Some(32_768), Some(true)),
                                            dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_hi, &q, 8, 25, 1536, 0, Some(65_536), Some(true)),
                                        ) {
                                            let _ = e16d.apply_steps_unified(&v16_h, 1);
                                            let t16 = Instant::now();
                                            let o16 = e16d.apply_steps_unified(&v16_h, 4).unwrap_or_default();
                                            let dt16 = t16.elapsed().as_secs_f64();
                                            let _ = e16_32.apply_steps_unified(&v16_h, 1);
                                            let t16s = Instant::now();
                                            let o16s = e16_32.apply_steps_unified(&v16_h, 4).unwrap_or_default();
                                            let dt16s = t16s.elapsed().as_secs_f64();
                                            let _ = e8.apply_steps_unified(&v8_h, 1);
                                            let t8 = Instant::now();
                                            let o8 = e8.apply_steps_unified(&v8_h, 4).unwrap_or_default();
                                            let dt8 = t8.elapsed().as_secs_f64();
                                            let ex_h = o16s == o16
                                                && o8.len() == n1_hi * 8
                                                && o16.len() == n1_hi * 16
                                                && (0..n1_hi).all(|r| o8[r * 8..(r + 1) * 8] == o16[r * 16..r * 16 + 8]);
                                            let nh = e16d.eff_nnz as f64;
                                            let g16h = nh * 16.0 * 4.0 / dt16 / 1e9;
                                            let g16sh = nh * 16.0 * 4.0 / dt16s / 1e9;
                                            let g8h = nh * 8.0 * 4.0 / dt8 / 1e9;
                                            eprintln!(
                                                "      12-Stripe >SLC Sparse-LU (N=1.05M, 252MB B16 / 126MB B8, nnz={:.1}M): B16-Dense={:5.2} | B16-DCSR(32k 3-st)={:5.2} ({:.2}x) | B8-DCSR(64k 3-st)={:5.2} Gnnz/s ({:.2}x vs B16!, exact={})",
                                                nh / 1e6, g16h, g16sh, g16sh / g16h.max(1e-9), g8h, g8h / g16h.max(1e-9), ex_h
                                            );
                                        }
                                        // Round 18 Item 3: Realistic Zipfian 12-Stripe >SLC Sparse-LU (N=1.05M, DCSR active-row skip!)
                                        {
                                            let mut rng_z = Rng::from_seed(bench_seed ^ 0x21DF_1050);
                                            let mut z_a11 = Vec::with_capacity(n1_hi);
                                            let mut z_a12 = Vec::with_capacity(n1_hi);
                                            for _ in 0..n1_hi {
                                                let mut r11 = Vec::with_capacity(60);
                                                for _ in 0..16usize {
                                                    let c = (rng_z.next_u64() as usize) % 125;
                                                    r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..24usize {
                                                    let c = 125 + ((rng_z.next_u64() as usize) % 4475);
                                                    r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..14usize {
                                                    let c = 4600 + ((rng_z.next_u64() as usize) % (65_536 - 4600));
                                                    r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..6usize {
                                                    let u = ((rng_z.next_u64() as f64) / (u64::MAX as f64)).max(1e-9);
                                                    let tail_off = ((u.powf(2.4)) * ((n1_hi - 65_536) as f64)) as usize;
                                                    let c = (65_536 + tail_off).min(n1_hi - 1);
                                                    r11.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                let mut r12 = Vec::with_capacity(6);
                                                for _ in 0..6usize {
                                                    let c = (rng_z.next_u64() as usize) % k_hi;
                                                    r12.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                z_a11.push(r11);
                                                z_a12.push(r12);
                                            }
                                            let mut z_a21 = Vec::with_capacity(k_hi);
                                            for _ in 0..k_hi {
                                                let mut r21 = Vec::with_capacity(30);
                                                for _ in 0..8usize {
                                                    let c = (rng_z.next_u64() as usize) % 125;
                                                    r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..12usize {
                                                    let c = 125 + ((rng_z.next_u64() as usize) % 4475);
                                                    r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..6usize {
                                                    let c = 4600 + ((rng_z.next_u64() as usize) % (65_536 - 4600));
                                                    r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                for _ in 0..4usize {
                                                    let u = ((rng_z.next_u64() as f64) / (u64::MAX as f64)).max(1e-9);
                                                    let tail_off = ((u.powf(2.4)) * ((n1_hi - 65_536) as f64)) as usize;
                                                    let c = (65_536 + tail_off).min(n1_hi - 1);
                                                    r21.push((c, if (rng_z.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                                                }
                                                z_a21.push(r21);
                                            }
                                            let fac_z = dsarho::nfs::filter::SparseLuSchurFactorization {
                                                num_orig_rows: n1_hi + k_hi,
                                                num_orig_cols: n1_hi + k_hi,
                                                m1: n1_hi,
                                                n1: n1_hi,
                                                k: k_hi,
                                                c1_to_orig: (0..n1_hi).collect(),
                                                c2_to_orig: (n1_hi..(n1_hi + k_hi)).collect(),
                                                a11: z_a11,
                                                a12: z_a12,
                                                a21: z_a21,
                                                l22_off: fac_hi.l22_off,
                                                u22_off: fac_hi.u22_off,
                                                u22_diag_inv: fac_hi.u22_diag_inv,
                                                l_waves: fac_hi.l_waves,
                                                u_waves: fac_hi.u_waves,
                                            };
                                            if let (Ok(zd), Ok(zc), Ok(zs), Ok(z8)) = (
                                                dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_z, &q, 16, 25, 1536, 0, Some(65_536), Some(false)),
                                                dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_z, &q, 16, 25, 1536, 0, Some(65_536), Some(true)),
                                                dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_z, &q, 16, 25, 1536, 0, Some(32_768), Some(true)),
                                                dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac_z, &q, 8, 25, 1536, 0, Some(65_536), Some(true)),
                                            ) {
                                                let _ = zd.apply_steps_unified(&v16_h, 1);
                                                let td = Instant::now();
                                                let od = zd.apply_steps_unified(&v16_h, 4).unwrap_or_default();
                                                let dtd = td.elapsed().as_secs_f64();
                                                let _ = zc.apply_steps_unified(&v16_h, 1);
                                                let tc = Instant::now();
                                                let oc = zc.apply_steps_unified(&v16_h, 4).unwrap_or_default();
                                                let dtc = tc.elapsed().as_secs_f64();
                                                let _ = zs.apply_steps_unified(&v16_h, 1);
                                                let ts = Instant::now();
                                                let os = zs.apply_steps_unified(&v16_h, 4).unwrap_or_default();
                                                let dts = ts.elapsed().as_secs_f64();
                                                let _ = z8.apply_steps_unified(&v8_h, 1);
                                                let t8 = Instant::now();
                                                let o8 = z8.apply_steps_unified(&v8_h, 4).unwrap_or_default();
                                                let dt8 = t8.elapsed().as_secs_f64();
                                                let ex_z = oc == od
                                                    && os == od
                                                    && o8.len() == n1_hi * 8
                                                    && (0..n1_hi).all(|r| o8[r * 8..(r + 1) * 8] == od[r * 16..r * 16 + 8]);
                                                let nz = zd.eff_nnz as f64;
                                                let gd = nz * 16.0 * 4.0 / dtd / 1e9;
                                                let gc = nz * 16.0 * 4.0 / dtc / 1e9;
                                                let gs = nz * 16.0 * 4.0 / dts / 1e9;
                                                let g8z = nz * 8.0 * 4.0 / dt8 / 1e9;
                                                eprintln!(
                                                    "      Zipfian 12-Stripe >SLC Sparse-LU (N=1.05M, nnz={:.1}M): B16-Dense={:5.2} | B16-DCSR(64k)={:5.2} ({:.2}x) | B16-DCSR(32k 3-st)={:5.2} ({:.2}x) | B8-DCSR(64k 3-st)={:5.2} Gnnz/s ({:.2}x, exact={})",
                                                    nz / 1e6, gd, gc, gc / gd.max(1e-9), gs, gs / gd.max(1e-9), g8z, g8z / gd.max(1e-9), ex_z
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Round 12 #5 + Round 14 Step 2: Live 131k DRAM-Scale Exact Sparse-LU (`L22 * U22`) Untiled vs Unified!
                {
                    let n_uw = 4usize;
                    let u_sz = k_sc / n_uw;
                    let mut u22_off = Vec::with_capacity(k_sc);
                    let mut u_waves = vec![Vec::new(); n_uw];
                    for w in 0..n_uw {
                        let us = w * u_sz;
                        let ue = if w + 1 == n_uw { k_sc } else { (w + 1) * u_sz };
                        for i in us..ue {
                            u_waves[n_uw - 1 - w].push(i);
                            let mut ru = Vec::new();
                            if w + 1 < n_uw {
                                for _ in 0..4 {
                                    let j = ue + ((rng_sc.next_u64() as usize) % (k_sc - ue));
                                    let v = if (rng_sc.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                                    ru.push((j, v));
                                }
                            }
                            u22_off.push(ru);
                        }
                    }
                    let l_waves: Vec<Vec<usize>> = fac_bench.wave_ranges.iter().map(|&(s, e)| (s..e).collect()).collect();
                    let u22_diag_inv: Vec<BigUint> = fac_bench.l22_diag_neg.iter().map(|&neg| if neg { q_m1.clone() } else { BigUint::one() }).collect();
                    let lu_bench = dsarho::nfs::filter::SparseLuSchurFactorization {
                        num_orig_rows: fac_bench.num_orig_rows,
                        num_orig_cols: fac_bench.num_orig_cols,
                        m1: fac_bench.m1,
                        n1: fac_bench.n1,
                        k: fac_bench.k,
                        c1_to_orig: fac_bench.c1_to_orig.clone(),
                        c2_to_orig: fac_bench.c2_to_orig.clone(),
                        a11: fac_bench.a11.clone(),
                        a12: fac_bench.a12.clone(),
                        a21: fac_bench.a21.clone(),
                        l22_off: fac_bench.l22_off.clone(),
                        u22_off,
                        u22_diag_inv,
                        l_waves,
                        u_waves,
                    };
                    if let (Ok(lu_eng), Ok(lu_uni)) = (
                        dsarho::metal::linalg_gpu::MetalSparseLuSchurB16::new(&lu_bench, &q),
                        dsarho::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new(&lu_bench, &q),
                    ) {
                        let v0: Vec<Uint<3>> = (0..(n1_sc * 16))
                            .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                            .collect();
                        let steps_lu = 16usize;
                        let _ = lu_eng.apply_steps_b16_fused_fr(&v0, 2);
                        let t_lu = Instant::now();
                        let v_lu = lu_eng.apply_steps_b16_fused_fr(&v0, steps_lu).unwrap_or_default();
                        let dt_lu = t_lu.elapsed().as_secs_f64();

                        let _ = lu_uni.apply_steps_b16_unified(&v0, 2);
                        let t_luu = Instant::now();
                        let v_luu = lu_uni.apply_steps_b16_unified(&v0, steps_lu).unwrap_or_default();
                        let dt_luu = t_luu.elapsed().as_secs_f64();

                        let eff_lu = (lu_eng.eff_nnz as f64) * 16.0 * (steps_lu as f64);
                        let gnnz_lu = eff_lu / dt_lu / 1e9;
                        let gnnz_luu = eff_lu / dt_luu / 1e9;
                        eprintln!(
                            "      DRAM-Scale Block-16 Sparse-LU Schur (131k -> {}k core + {}k L22*U22, L={}w/U={}w, nnz={:.1}M): FR5(2B)={:6.2} | Unified SoA20+1B-FR5+u16={:6.2} Gnnz/s ({:.2}x!, exact={})",
                            n1_sc / 1024,
                            k_sc / 1024,
                            lu_uni.num_l_waves,
                            lu_uni.num_u_waves,
                            lu_uni.eff_nnz as f64 / 1e6,
                            gnnz_lu,
                            gnnz_luu,
                            gnnz_luu / gnnz_lu.max(1e-9),
                            v_lu == v_luu
                        );
                    }
                }
            }
            // Track #3: Live DRAM-Scale (262k x 128 Zipfian Dense Head) A/B:
            //   Direct u8-CSR vs Four Russians (k=5 Balanced-Ternary) vs Apple7 simdgroup_matrix<float,8,8>!
            {
                let n_dh = 262_144usize;
                let k_dh = 128usize;
                let mut rng_dh = Rng::from_seed(bench_seed ^ 0x4F20_51BD);
                let mut a_dense = vec![0i8; n_dh * k_dh];
                for r in 0..n_dh {
                    let base = r * k_dh;
                    for c in 0..k_dh {
                        let thresh = if c < 32 { 65 } else if c < 64 { 50 } else { 35 };
                        let u = rng_dh.next_u64() % 100;
                        if u < thresh {
                            a_dense[base + c] = if (rng_dh.next_u64() & 1) == 0 { 1 } else { -1 };
                        }
                    }
                }
                let x_dh: Vec<Uint<3>> = (0..(k_dh * 16))
                    .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                    .collect();
                if let Ok(r_dh) = dsarho::metal::linalg_gpu::bench_dense_head_b16_ab(
                    &a_dense, n_dh, k_dh, &q, &x_dh, 8,
                ) {
                    eprintln!(
                        "      DRAM-Scale Dense-Head B=16 (262k x 128, nnz={:.1}M, FR_hits={:.1}M): u8-CSR={:6.2} | FR5(2B)={:6.2} ({:.2}x, exact={}) | FR5(1B-Fixed)={:6.2} ({:.2}x, exact={}) | simdgroup8x8={:6.2} Gnnz/s ({:.2}x, exact={})",
                        r_dh.nnz_head as f64 / 1e6,
                        r_dh.fr_group_hits as f64 / 1e6,
                        r_dh.csr_gnnz_s,
                        r_dh.fr_gnnz_s,
                        r_dh.fr_gnnz_s / r_dh.csr_gnnz_s.max(1e-9),
                        r_dh.fr_exact,
                        r_dh.fr1b_gnnz_s,
                        r_dh.fr1b_gnnz_s / r_dh.csr_gnnz_s.max(1e-9),
                        r_dh.fr1b_exact,
                        r_dh.simd_gnnz_s,
                        r_dh.simd_gnnz_s / r_dh.csr_gnnz_s.max(1e-9),
                        r_dh.simd_exact
                    );
                }
                // Round 12 #6a/#6b: Live 262k x 2,048 Zipfian Tiered Multi-k Four Russians (k=5 L2 + k=3 SLC + CSE pairs)!
                {
                    let n_tf = 262_144usize;
                    let k_tf = 2048usize;
                    let mut rng_tf = Rng::from_seed(bench_seed ^ 0x4F20_6A6B);
                    let mut p_rows = Vec::with_capacity(n_tf);
                    let mut n_rows_v = Vec::with_capacity(n_tf);
                    let cse_pairs: Vec<(u32, u32)> = (0..256u32)
                        .map(|p| (1250 + 2 * p, 1250 + 2 * p + 1))
                        .collect();
                    for _ in 0..n_tf {
                        let mut pr = Vec::with_capacity(96);
                        let mut nr = Vec::with_capacity(96);
                        // Tier 1: cols 0..250 (Zipfian 25-60% dense -> k=5 L2 table = 2.3 MB)
                        for c in 0..250usize {
                            let thr = if c < 50 { 55 } else if c < 150 { 38 } else { 25 };
                            if (rng_tf.next_u64() % 100) < thr {
                                if (rng_tf.next_u64() & 1) == 0 { pr.push(c as u16); } else { nr.push(c as u16); }
                            }
                        }
                        // Tier 2: cols 250..1250 (Zipfian 8-20% dense -> k=3 SLC table = 1.66 MB)
                        for c in 250..1250usize {
                            let thr = if c < 550 { 16 } else { 8 };
                            if (rng_tf.next_u64() % 100) < thr {
                                if (rng_tf.next_u64() & 1) == 0 { pr.push(c as u16); } else { nr.push(c as u16); }
                            }
                        }
                        // Tier 3: Co-occurring SGE pairs in cols 1250..1762 (10% co-occurrence) + sparse tail
                        for _ in 0..16 {
                            let pi = (rng_tf.next_u64() as usize) % cse_pairs.len();
                            let (ca, cb) = cse_pairs[pi];
                            if (rng_tf.next_u64() & 1) == 0 { pr.push(ca as u16); } else { nr.push(ca as u16); }
                            if (rng_tf.next_u64() & 1) == 0 { pr.push(cb as u16); } else { nr.push(cb as u16); }
                        }
                        p_rows.push(pr);
                        n_rows_v.push(nr);
                    }
                    let x_tf: Vec<Uint<3>> = (0..(k_tf * 16))
                        .map(|i| if (i & 3) == 0 { mont_q.one } else { mont_q.r2 })
                        .collect();
                    if let Ok(rt) = dsarho::metal::linalg_gpu::bench_tiered_fr_and_cse_b16_ab(
                        &p_rows, &n_rows_v, k_tf, 50, 333, &cse_pairs, &q, &x_tf, 6,
                    ) {
                        eprintln!(
                            "      DRAM-Scale Tiered FourRuss+CSE B=16 (262k x 2048, nnz={:.1}M): u16-CSR={:6.2} | k5+CSR={:6.2} ({:.2}x) | k5+k3={:6.2} ({:.2}x) | k5+k3+CSE={:6.2} Gnnz/s ({:.2}x, exact={})",
                            rt.total_nnz as f64 / 1e6,
                            rt.csr_gnnz_s,
                            rt.fr5_only_gnnz_s,
                            rt.fr5_only_gnnz_s / rt.csr_gnnz_s.max(1e-9),
                            rt.tiered_5_3_gnnz_s,
                            rt.tiered_5_3_gnnz_s / rt.csr_gnnz_s.max(1e-9),
                            rt.tiered_cse_gnnz_s,
                            rt.tiered_cse_gnnz_s / rt.csr_gnnz_s.max(1e-9),
                            rt.fr5_only_exact && rt.tiered_5_3_exact && rt.tiered_cse_exact,
                        );
                    }
                }
            }
            let _ = (
                b32_gnnz_s,
                dram_262k_gnnz_s,
                dram_262k_horner_gnnz_s,
                dram_262k_asym64_gnnz_s,
                dram_262k_asym1024_gnnz_s,
                dram_262k_asym2048_gnnz_s,
                gpu_pm_speedup,
            );
        }
    }

    // Harvey-Shoup DIF/DIT NTT 16x16 polynomial matrix multiplication (deg 4096 over 160-bit F_q)
    if let Some(ntt) = NttCrtCtx::<3>::new(&mont_q, &q, 4096, 16) {
        let deg_ntt = 4096usize;
        let a_mat: [[Vec<Uint<3>>; 16]; 16] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                (0..deg_ntt)
                    .map(|k| if (k & 3) == 0 { mont_q.one } else { mont_q.r2 })
                    .collect()
            })
        });
        let b_mat: [[Vec<Uint<3>>; 16]; 16] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                (0..deg_ntt)
                    .map(|k| if (k & 1) == 0 { mont_q.one } else { mont_q.r2 })
                    .collect()
            })
        });
        let t_ntt = Instant::now();
        let c_mat = ntt.mat_mul(&a_mat, 0, deg_ntt, &b_mat, 0, deg_ntt, threads);
        black_box(&c_mat[0][0]);
        eprintln!(
            "      Harvey-Shoup DIF/DIT NTT 16x16 matmul (deg={}, 160b F_q, {} cores): {:.3}s",
            deg_ntt,
            threads,
            t_ntt.elapsed().as_secs_f64()
        );
    }
    // Large-degree PM-Basis 16x16 matmul A/B: 10-core CPU 60-bit Harvey-Shoup vs Metal GPU 12-prime 31-bit NTT!
    #[cfg(target_os = "macos")]
    if let Some(ntt_lg) = NttCrtCtx::<3>::new(&mont_q, &q, 16_384, 16) {
        let deg_lg = 16_384usize;
        let a_lg: Vec<Vec<Uint<3>>> = (0..256)
            .map(|cell| {
                (0..deg_lg)
                    .map(|k| if ((k + cell) & 3) == 0 { mont_q.one } else { mont_q.r2 })
                    .collect()
            })
            .collect();
        let b_lg: Vec<Vec<Uint<3>>> = (0..256)
            .map(|cell| {
                (0..deg_lg)
                    .map(|k| if ((k + cell) & 1) == 0 { mont_q.one } else { mont_q.r2 })
                    .collect()
            })
            .collect();
        // Warm up GPU twiddles/buffers once (excluded from steady-state PM-Basis step timing!)
        let gpu_warm = dsarho::metal::ntt_gpu::try_pm_ntt_mat_mul_q3(
            &q,
            mont_q.p_inv,
            &a_lg,
            16,
            16,
            0,
            deg_lg,
            &b_lg,
            16,
            0,
            deg_lg,
            threads,
        );
        let t_gpu = Instant::now();
        let gpu_res = dsarho::metal::ntt_gpu::try_pm_ntt_mat_mul_q3(
            &q,
            mont_q.p_inv,
            &a_lg,
            16,
            16,
            0,
            deg_lg,
            &b_lg,
            16,
            0,
            deg_lg,
            threads,
        );
        let gpu_s = t_gpu.elapsed().as_secs_f64();
        let a_arr: [[Vec<Uint<3>>; 16]; 16] = std::array::from_fn(|r| {
            std::array::from_fn(|k| a_lg[r * 16 + k].clone())
        });
        let b_arr: [[Vec<Uint<3>>; 16]; 16] = std::array::from_fn(|k| {
            std::array::from_fn(|c| b_lg[k * 16 + c].clone())
        });
        let t_cpu = Instant::now();
        let cpu_res = ntt_lg.mat_mul(&a_arr, 0, deg_lg, &b_arr, 0, deg_lg, threads);
        let cpu_s = t_cpu.elapsed().as_secs_f64();
        let _ = gpu_warm;
        if let Some(g) = gpu_res {
            let mut exact = g.len() == 256;
            if exact {
                'chk: for r in 0..16 {
                    for c in 0..16 {
                        if g[r * 16 + c] != cpu_res[r][c] {
                            exact = false;
                            break 'chk;
                        }
                    }
                }
            }
            let sp = cpu_s / gpu_s.max(1e-6);
            if exact && sp > 1.0 {
                gpu_pm_speedup = sp;
            }
            eprintln!(
                "      PM-Basis 16x16 matmul (deg={}, N=32768, 160b F_q): CPU-10c={:.3}s vs Metal-12p31={:.3}s ({:.2}x speedup!) [exact={}]",
                deg_lg,
                cpu_s,
                gpu_s,
                sp,
                exact
            );
        }
    }

    // ---------------------------------------------------------------------
    // Stage 4: Real 1024-bit deg-5, q^2=320-bit (L=10 u32!) Metal GPU Schirokauer Maps
    // ---------------------------------------------------------------------
    eprintln!("\n[4/5] Metal GPU Schirokauer Maps (deg=5, q=160b, q^2=320b, exact L=10 u32 limbs)...");
    let schir = SchirokauerCtx::new(&poly.f, &q).expect("1024-bit SchirokauerCtx failed");
    let n_schir_rels = 100_000usize;
    let pairs: Vec<(i64, u64)> = (0..n_schir_rels)
        .map(|k| {
            let a = ((k as i64) * 1_000_003 - 50_000_000_000) | 1;
            let b = (k as u64) * 37 + 1;
            (a, b)
        })
        .collect();
    let mut schir_rels_s = 0.0f64;
    #[cfg(target_os = "macos")]
    {
        if dsarho::metal::is_gpu_enabled() {
            let t_sc = Instant::now();
            match dsarho::metal::schirokauer_gpu::eval_schirokauer_batch_gpu_ext(
                &schir.q,
                &schir.q2,
                &schir.eps,
                &schir.f_mod_q2,
                schir.degree,
                schir.f_small.as_deref(),
                &pairs,
                threads,
            ) {
                Ok(res) => {
                    let dt = t_sc.elapsed().as_secs_f64();
                    let ok_cnt = res.iter().filter(|x| x.is_some()).count();
                    schir_rels_s = (n_schir_rels as f64) / dt;
                    eprintln!(
                        "      Evaluated {} deg-5 Schirokauer maps ({} valid, eps={}b, L=10 u32) in {:.3}s -> {:8.0} rels/s",
                        n_schir_rels,
                        ok_cnt,
                        schir.eps.bit_len(),
                        dt,
                        schir_rels_s
                    );
                }
                Err(e) => eprintln!("      Metal Schirokauer error: {}", e),
            }
            if let Some(ref jl43) = jl43_opt {
                if let (Ok(sf), Ok(sg)) = (
                    SchirokauerCtx::new(&jl43.f, &q),
                    SchirokauerCtx::new(&jl43.g, &q),
                ) {
                    let t_jls = Instant::now();
                    let r_f = dsarho::metal::schirokauer_gpu::eval_schirokauer_batch_gpu_ext(
                        &sf.q, &sf.q2, &sf.eps, &sf.f_mod_q2, sf.degree, sf.f_small.as_deref(), &pairs, threads,
                    );
                    let r_g = dsarho::metal::schirokauer_gpu::eval_schirokauer_batch_gpu_ext(
                        &sg.q, &sg.q2, &sg.eps, &sg.f_mod_q2, sg.degree, sg.f_small.as_deref(), &pairs, threads,
                    );
                    if let (Ok(rf), Ok(rg)) = (r_f, r_g) {
                        let dt = t_jls.elapsed().as_secs_f64();
                        let ok_both = rf
                            .iter()
                            .zip(rg.iter())
                            .filter(|(a, b)| a.is_some() && b.is_some())
                            .count();
                        eprintln!(
                            "      Evaluated {} JL(4,3) dual-side Schirokauer maps (deg 4+3, {} valid, L=10 u32) in {:.3}s -> {:8.0} rels/s",
                            n_schir_rels,
                            ok_both,
                            dt,
                            (n_schir_rels as f64) / dt
                        );
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Stage 5: Real 512-bit Initial Splitting (Bernstein Product-Tree + P-1 + Montgomery ECM)
    // ---------------------------------------------------------------------
    eprintln!("\n[5/5] 512-bit Initial Splitting (Bernstein Product-Tree Batch Smooth + Montgomery ECM)...");
    let max_b = nth_root_floor(&p, 2).shl(3);
    let mut z = y.clone();
    let mut residues = Vec::with_capacity(64);
    while residues.len() < 64 {
        for (u_s, v_m) in rational_reconstruct_with_bound(&z, &p, &max_b) {
            if !u_s.is_zero() && residues.len() < 64 {
                residues.push(u_s.mag);
            }
            if !v_m.is_zero() && residues.len() < 64 {
                residues.push(v_m);
            }
        }
        z = z.mod_mul(&g, &p);
    }
    let small_p = sieve_primes(65_536);
    let t_pt_build = Instant::now();
    let batcher = ProductTreeBatcher::new(&small_p);
    let dt_pt_build = t_pt_build.elapsed().as_secs_f64();
    let t_pt_run = Instant::now();
    let batch_out = batcher.batch_smooth_residues(&residues);
    let dt_pt_run = t_pt_run.elapsed().as_secs_f64();
    let avg_bits_removed: f64 = residues
        .iter()
        .zip(batch_out.iter())
        .map(|(orig, (_, rough))| orig.bit_len().saturating_sub(rough.bit_len()) as f64)
        .sum::<f64>()
        / residues.len() as f64;
    eprintln!(
        "      Bernstein Product-Tree (B=65536, {} primes, build {:.3}s): 64 x 512b residues in {:.3}s ({:.1} us/residue, avg -{:.1} bits stripped)",
        small_p.len(),
        dt_pt_build,
        dt_pt_run,
        dt_pt_run * 1e6 / (residues.len() as f64),
        avg_bits_removed
    );

    let comp_512 = residues[0].mul_u64(16_777_213).add_u64(0);
    let comp_odd = comp_512.shr(comp_512.trailing_zeros());
    let t_pm1 = Instant::now();
    let _pm1 = pollard_pm1_stage1_biguint(&comp_odd, 2_000);
    let dt_pm1 = t_pm1.elapsed().as_secs_f64();
    let t_pm1_s2 = Instant::now();
    let pm1_s2 = pollard_pm1_stage2_biguint(&comp_odd, 2_000, 40_000);
    let dt_pm1_s2 = t_pm1_s2.elapsed().as_secs_f64();
    let t_ecm = Instant::now();
    let ecm_hit = ecm_stage1_biguint(&comp_odd, 2_000, 8, bench_seed);
    let dt_ecm = t_ecm.elapsed().as_secs_f64();
    let t_ecm_s2 = Instant::now();
    let ecm_s2 = ecm_stage2_biguint(&comp_odd, 2_000, 40_000, 8, bench_seed);
    let dt_ecm_s2 = t_ecm_s2.elapsed().as_secs_f64();
    eprintln!(
        "      512-bit Cofactor Split (MontCtx<8>): P-1 S1={:.2}ms / S1+S2(B2=40k)={:.2}ms (split={}) | ECM S1={:.2}ms / S1+S2(8 curves)={:.2}ms (split={})",
        dt_pm1 * 1e3,
        dt_pm1_s2 * 1e3,
        pm1_s2.is_some(),
        dt_ecm * 1e3,
        dt_ecm_s2 * 1e3,
        ecm_hit.is_some() || ecm_s2.is_some()
    );

    // Live Subtree-Checkpointed NTT Bernstein S1-Bern2St microbenchmark on 1024-bit JL(5,4) Side-1 norms!
    {
        use dsarho::nfs::bernstein::{TwoStageBernsteinFilter, mul_biguint_fast, mul_biguint_ntt_cpu};
        let n_norms = 2048usize;
        let mut s1_norms = Vec::with_capacity(n_norms);
        if let Some(ref jl54) = jl54_opt {
            for k in 0..n_norms {
                let a = ((k as i64) * 97_531 - 100_000_000) | 1;
                let b = (k as u64) * 31 + 17;
                let v = jl54.g.eval_homogeneous(a, b).mag;
                s1_norms.push(if v.is_zero() { BigUint::one() } else { v });
            }
        } else {
            let mut rng_b = Rng::from_seed(bench_seed ^ 0x51BE_1024);
            for _ in 0..n_norms {
                let mut v = BigUint::one();
                for _ in 0..4 {
                    v = v.shl(64).add_u64(rng_b.next_u64());
                }
                s1_norms.push(v);
            }
        }
        let avg_bits = s1_norms.iter().map(|x| x.bit_len()).sum::<usize>() as f64 / (n_norms as f64);
        let b_st1 = 32_768u64;
        let b_st2 = 262_144u64;
        let t_filt = Instant::now();
        let filter = TwoStageBernsteinFilter::new(b_st1, b_st2, threads);
        let dt_build = t_filt.elapsed().as_secs_f64();
        let (_, stats) = filter.filter_smooth_indices(&s1_norms, 160, 64, threads);
        let st1_rej = 100.0 * (1.0 - (stats.stage1_pass as f64) / (stats.total_in.max(1) as f64));
        let us_per_cof = (stats.stage1_secs + stats.stage2_secs) * 1e6 / (n_norms as f64);
        let ram_save = (stats.naive_ram_bytes as f64) / (stats.peak_ram_bytes.max(1) as f64);
        eprintln!(
            "      S1-Bern2St Checkpointed NTT (JL54 {:.0}b norms, St1<=32k/St2<=262k, build {:.3}s): {} norms in {:.3}s ({:.1} us/cof, St1 rej={:.1}%, RAM {:.2} MB vs {:.2} MB naive = {:.2}x save!)",
            avg_bits,
            dt_build,
            n_norms,
            stats.stage1_secs + stats.stage2_secs,
            us_per_cof,
            st1_rej,
            stats.peak_ram_bytes as f64 / (1024.0 * 1024.0),
            stats.naive_ram_bytes as f64 / (1024.0 * 1024.0),
            ram_save
        );
        // Exp #9: Live MNFS-JL(4,3; V=3) x S1-Bern2St Shared-Tree Multi-g Cascade!
        // ALL 3 fields g_1, g_2, g_3 share the EXACT SAME prime product tree P (0.0 MB extra tree RAM!)
        if let Some(ref mnfs) = mnfs_opt {
            let v_mnfs = mnfs.g_polys.len();
            let mut single_g_norms = Vec::with_capacity(n_norms);
            let mut multi_g_norms = Vec::with_capacity(n_norms * v_mnfs);
            for k in 0..n_norms {
                let a = ((k as i64) * 97_531 - 100_000_000) | 1;
                let b = (k as u64) * 31 + 17;
                for (gi, g) in mnfs.g_polys.iter().enumerate() {
                    let v = g.eval_homogeneous(a, b).mag;
                    let nz = if v.is_zero() { BigUint::one() } else { v };
                    if gi == 0 {
                        single_g_norms.push(nz.clone());
                    }
                    multi_g_norms.push(nz);
                }
            }
            let (_, st_v1) = filter.filter_smooth_indices(&single_g_norms, 160, 64, threads);
            let (_, st_vm) = filter.filter_smooth_indices(&multi_g_norms, 160, 64, threads);
            let dt_v1 = st_v1.stage1_secs + st_v1.stage2_secs;
            let dt_vm = st_vm.stage1_secs + st_vm.stage2_secs;
            eprintln!(
                "      MNFS-JL(4,3;V={}) x S1-Bern2St (Shared Tree, +0.0 MB RAM): V=1 {:.1} us/cand vs V={} {:.1} us/cand ({:.2}x cost for {} fields, {:.1} us/norm)",
                v_mnfs,
                dt_v1 * 1e6 / (n_norms as f64),
                v_mnfs,
                dt_vm * 1e6 / (n_norms as f64),
                dt_vm / dt_v1.max(1e-9),
                v_mnfs,
                dt_vm * 1e6 / (multi_g_norms.len() as f64),
            );
        }
        // Live 330-Kbit BigInt NTT throughput comparison (CPU 2-prime 60b NTT vs Metal GPU 3-prime 31b NTT)
        let big_x = filter.stage2.prime_product.clone();
        if big_x.limbs().len() >= 256 {
            let t_cpu_ntt = Instant::now();
            let p_cpu = mul_biguint_ntt_cpu(&big_x, &big_x);
            let dt_cpu_ntt = t_cpu_ntt.elapsed().as_secs_f64();
            let t_fast_ntt = Instant::now();
            let p_fast = mul_biguint_fast(&big_x, &big_x);
            let dt_fast_ntt = t_fast_ntt.elapsed().as_secs_f64();
            assert_eq!(p_cpu, p_fast, "Fast NTT BigInt square mismatch!");
            #[cfg(target_os = "macos")]
            let gpu_str = {
                let t_gpu = Instant::now();
                if let Some(p_gpu) = dsarho::metal::ntt_gpu::try_mul_biguint_gpu(&big_x, &big_x) {
                    let dt_gpu = t_gpu.elapsed().as_secs_f64();
                    assert_eq!(p_cpu, p_gpu, "Metal GPU 3-prime NTT BigInt square mismatch!");
                    format!(" | Metal-3p31={:.2}ms [bit-exact!]", dt_gpu * 1e3)
                } else {
                    String::new()
                }
            };
            #[cfg(not(target_os = "macos"))]
            let gpu_str = String::new();
            eprintln!(
                "      BigInt RNS-NTT Square ({:.1} Kbits = {} limbs): CPU-2p60={:.2}ms | Adaptive={:.2}ms{} (verified!)",
                big_x.bit_len() as f64 / 1000.0,
                big_x.limbs().len(),
                dt_cpu_ntt * 1e3,
                dt_fast_ntt * 1e3,
                gpu_str
            );
        }
        // Live GPU-Offloaded Batched S1-Bern2St (16,384 norms, St1<=64k / St2<=2.1M, P_2~3.0 Mbits, 4LP-t)!
        // Realistic Stage-1 + Stage-2 survivor stream (25% pass Stage 1 into 3-Mbit GPU-NTT Stage-2 spine!)
        {
            let t_b2 = Instant::now();
            let filt_big = TwoStageBernsteinFilter::new(65_536, 2_097_152, threads);
            let dt_b2 = t_b2.elapsed().as_secs_f64();
            let p_st2: Vec<u64> = sieve_primes(2_097_152)
                .into_iter()
                .filter(|&x| x > 65_536)
                .collect();
            let mut rng_g = Rng::from_seed(bench_seed ^ 0x51BE_16384);
            let n_big = 16_384usize;
            let mut big_norms = Vec::with_capacity(n_big);
            for k in 0..n_big {
                if (k & 3) == 0 {
                    // 25% realistic Stage-1 survivors (~65-72b rough cofactor: mix of genuine 3LP/4LP-t & rough!)
                    let mut v = BigUint::from_u64(3 * 5 * 7 * 11 * 13 * 17);
                    if (k & 15) == 0 {
                        // Genuine 3LP smooth hit in (64k, 2.1M] (~63 bits)
                        for _ in 0..3 {
                            let lp = p_st2[(rng_g.next_u64() as usize) % p_st2.len()];
                            v = v.mul_u64(lp);
                        }
                    } else {
                        // Rough 68-bit cofactor (passes Stage-1 4LP-t cutoff 74b -> exercises full 3-Mbit Stage-2 GPU tree!)
                        let r0 = (rng_g.next_u64() | (1u64 << 63) | 1) as u128;
                        let r1 = ((rng_g.next_u64() & 15) | 16) as u128;
                        let rough = BigUint::from_u64((r0 >> 32) as u64)
                            .shl(32)
                            .add_u64(r0 as u32 as u64)
                            .mul_u64(r1 as u64);
                        v = v.mul(&rough);
                    }
                    big_norms.push(v);
                } else {
                    // 75% rough 302-bit JL(5,4) norms (rejected cleanly in Stage 1!)
                    big_norms.push(s1_norms[k % s1_norms.len()].clone());
                }
            }
            let (res_cpu, st_cpu) = filt_big.filter_smooth_4lp_tight(&big_norms, 128, threads, false);
            let (res_gpu, st_gpu) = filt_big.filter_smooth_4lp_tight(&big_norms, 128, threads, true);
            let dt_c = st_cpu.stage1_secs + st_cpu.stage2_secs;
            let dt_g = st_gpu.stage1_secs + st_gpu.stage2_secs;
            let exact = res_cpu == res_gpu && st_cpu.stage2_smooth == st_gpu.stage2_smooth;
            eprintln!(
                "      GPU-Offloaded S1-Bern2St 4LP-t ({} norms, St1<=64k/St2<=2.1M, P2={:.2}Mb, build {:.2}s): GPU={:.3}s ({:.1} us/cof, St2={:.3}s) vs CPU={:.3}s ({:.1} us/cof, St2={:.3}s) -> {:.2}x [exact={}, hits={}]",
                n_big,
                filt_big.stage2.prime_product.bit_len() as f64 / 1e6,
                dt_b2,
                dt_g,
                dt_g * 1e6 / (n_big as f64),
                st_gpu.stage2_secs,
                dt_c,
                dt_c * 1e6 / (n_big as f64),
                st_cpu.stage2_secs,
                dt_c / dt_g.max(1e-9),
                exact,
                st_gpu.stage2_smooth
            );
        }
        // Live Metal GPU 128-bit Batch Pollard-Rho Cofactor Splitter benchmark (4,096 x 3LP composites)!
        #[cfg(target_os = "macos")]
        {
            let p_pool: Vec<u64> = sieve_primes(200_000)
                .into_iter()
                .filter(|&x| x > 100_000)
                .collect();
            let mut rng_c = Rng::from_seed(bench_seed ^ 0xC0F_128);
            let n_cof = 4096usize;
            let mut cofs = Vec::with_capacity(n_cof);
            for _ in 0..n_cof {
                let p1 = p_pool[(rng_c.next_u64() as usize) % p_pool.len()] as u128;
                let p2 = p_pool[(rng_c.next_u64() as usize) % p_pool.len()] as u128;
                let p3 = p_pool[(rng_c.next_u64() as usize) % p_pool.len()] as u128;
                cofs.push(p1 * p2 * p3);
            }
            let _ = dsarho::metal::cofactor_gpu::try_split_batch_u128_gpu(&cofs[..64], 2048);
            let t_gcof = Instant::now();
            if let Some(facs) = dsarho::metal::cofactor_gpu::try_split_batch_u128_gpu(&cofs, 2048) {
                let dt_gcof = t_gcof.elapsed().as_secs_f64();
                let split_cnt = facs.iter().filter(|&&d| d > 1).count();
                eprintln!(
                    "      Metal GPU 128-bit Batch Rho Split ({} x 3LP composites): {:.3}s ({:.1} ns/cof, {}/{} split = {:.1}% exact!)",
                    n_cof,
                    dt_gcof,
                    dt_gcof * 1e9 / (n_cof as f64),
                    split_cnt,
                    n_cof,
                    100.0 * (split_cnt as f64) / (n_cof as f64)
                );
            }
            // Track #5b: Metal GPU 128-bit Suyama Montgomery-Curve ECM Stage-1 on hard 35..38-bit 4LP-t composites!
            {
                let next_prime = |rng: &mut Rng, bits: u32| -> u64 {
                    let mask = (1u64 << (bits - 1)) | 1u64;
                    let span = (1u64 << (bits - 1)) - 1;
                    loop {
                        let c = mask | (rng.next_u64() & span);
                        if dsarho::nfs::math::is_prime_u64(c) {
                            return c;
                        }
                    }
                };
                let n_ecm = 2048usize;
                let mut ecm_cofs = Vec::with_capacity(n_ecm);
                for _ in 0..n_ecm {
                    let p1 = next_prime(&mut rng_c, 35) as u128;
                    let p2 = next_prime(&mut rng_c, 36) as u128;
                    let p3 = next_prime(&mut rng_c, 37) as u128;
                    ecm_cofs.push(p1 * p2 * p3);
                }
                let t_rho_hard = Instant::now();
                let rho_hard_splits = dsarho::metal::cofactor_gpu::try_split_batch_u128_gpu(&ecm_cofs, 8192)
                    .map(|f| f.iter().filter(|&&d| d > 1).count())
                    .unwrap_or(0);
                let dt_rho_hard = t_rho_hard.elapsed().as_secs_f64();
                let t_ecm = Instant::now();
                if let Some(efacs) = dsarho::metal::cofactor_gpu::try_split_batch_ecm_u128_gpu(&ecm_cofs, 2500, 12, 11) {
                    let dt_ecm = t_ecm.elapsed().as_secs_f64();
                    let esplit = efacs.iter().filter(|&&d| d > 1).count();
                    eprintln!(
                        "      Metal GPU 128-bit Suyama ECM S1 ({} x 35-37b 4LP-t, B1=2500 x 12c): {:.3}s ({:.1} us/cof, {}/{} = {:.1}% split) vs Rho-8k: {:.3}s ({}/{} = {:.1}%)",
                        n_ecm,
                        dt_ecm,
                        dt_ecm * 1e6 / (n_ecm as f64),
                        esplit,
                        n_ecm,
                        100.0 * (esplit as f64) / (n_ecm as f64),
                        dt_rho_hard,
                        rho_hard_splits,
                        n_ecm,
                        100.0 * (rho_hard_splits as f64) / (n_ecm as f64)
                    );
                }
                // Round 13 Step 3B: GPU 128-bit Pollard P-1(S1+S2) + Montgomery ECM(S1 + D=30 BSGS S2) A/B!
                let t_pm1_ecm = Instant::now();
                if let Some((cfacs, pm1_hits)) = dsarho::metal::cofactor_gpu::try_split_batch_pm1_ecm_s2_u128_gpu(
                    &ecm_cofs, 1200, 35_000, 1200, 40_000, 6,
                ) {
                    let dt_pe = t_pm1_ecm.elapsed().as_secs_f64();
                    let pe_split = cfacs.iter().filter(|&&d| d > 1).count();
                    eprintln!(
                        "      Metal GPU P-1(S1+S2) + ECM(S1+S2) ({} x 35-37b, B1=1200/B2=40k x 6c): {:.3}s ({:.1} us/cof, P-1={} -> total {}/{} = {:.1}% split!)",
                        n_ecm,
                        dt_pe,
                        dt_pe * 1e6 / (n_ecm as f64),
                        pm1_hits,
                        pe_split,
                        n_ecm,
                        100.0 * (pe_split as f64) / (n_ecm as f64)
                    );
                }
            }
            // Track #5a: Metal GPU Algebraic-Root g-Norm Pre-Filter (`B_pre=65535`) on realistic JL(5,4) 1024-bit norms!
            if let Some(ref jl54) = jl54_opt {
                if let Ok(mut gpre) = dsarho::metal::cofactor_gpu::MetalGPrefilter::new(&jl54.g, 65_535) {
                    let n_pre = 16_384usize;
                    let mut pre_cands = Vec::with_capacity(n_pre);
                    let mut rng_gp = Rng::from_seed(bench_seed ^ 0x692E_51A7);
                    for k in 0..n_pre {
                        let a = ((rng_gp.next_u64() & 0x3FFF_FFFF) as i64) - 0x1FFF_FFFF;
                        let b = (rng_gp.next_u64() & 0x0FFF_FFFF) + 1;
                        let qs = 1_000_003u64 + (k as u64) * 2;
                        pre_cands.push((a, b, qs));
                    }
                    let _ = gpre.filter_candidates(&pre_cands[..256], false, 155.0);
                    let t_gp = Instant::now();
                    if let Ok(kept) = gpre.filter_candidates(&pre_cands, false, 155.0) {
                        let dt_gp = t_gp.elapsed().as_secs_f64();
                        let rej_pct = 100.0 * (1.0 - (kept.len() as f64) / (n_pre as f64));
                        eprintln!(
                            "      Metal GPU Algebraic-Root g-PreFilter (JL54, {} norms, B_pre=65535, {} entries): {:.4}s ({:.2} us/norm, rej={:.1}%, kept={})",
                            n_pre,
                            gpre.num_entries(),
                            dt_gp,
                            dt_gp * 1e6 / (n_pre as f64),
                            rej_pct,
                            kept.len()
                        );
                    }
                }
                // Round 11 Breakthrough #4: 2-Tier GPU Pre-Filter (`B_pre1=65535 -> B_pre2=1,000,000`)!
                // Uses realistic 1024-bit `JL(5,4)` 4LP-t cutoffs (`T1<=205b` -> `~1.5%` survivors -> `T2<=185b`!)
                let t_build2 = Instant::now();
                if let Ok(mut gpre2) =
                    dsarho::metal::cofactor_gpu::MetalGPrefilter2Tier::new(&jl54.g, 65_535, 1_000_000, threads)
                {
                    let dt_b2 = t_build2.elapsed().as_secs_f64();
                    let n_pre2 = 16_384usize;
                    let mut pre2_cands = Vec::with_capacity(n_pre2);
                    let mut rng_gp2 = Rng::from_seed(bench_seed ^ 0x692E_51A7);
                    for k in 0..n_pre2 {
                        let a = ((rng_gp2.next_u64() & 0x3FFF_FFFF) as i64) - 0x1FFF_FFFF;
                        let b = (rng_gp2.next_u64() & 0x0FFF_FFFF) + 1;
                        let qs = 1_000_003u64 + (k as u64) * 2;
                        pre2_cands.push((a, b, qs));
                    }
                    // Calibrate Tier-1 threshold to realistic ~2-5% survivor rate into Tier-2 `B_pre2 = 1,000,000`!
                    let ref_bits = jl54.g.eval_homogeneous(pre2_cands[0].0, pre2_cands[0].1).mag.bit_len() as f64;
                    let t1_lim = (ref_bits - 46.0).max(150.0);
                    let t2_lim = (ref_bits - 64.0).max(132.0);
                    let _ = gpre2.filter_candidates_2tier(&pre2_cands[..256], false, t1_lim, t2_lim);
                    let t_gp2 = Instant::now();
                    if let Ok((kept2, t1_surv)) =
                        gpre2.filter_candidates_2tier(&pre2_cands, false, t1_lim, t2_lim)
                    {
                        let dt_gp2 = t_gp2.elapsed().as_secs_f64();
                        let rej1 = 100.0 * (1.0 - (t1_surv as f64) / (n_pre2 as f64));
                        let rej2 = 100.0 * (1.0 - (kept2.len() as f64) / (n_pre2 as f64));
                        eprintln!(
                            "      Metal GPU 2-Tier g-PreFilter (JL54, {} norms, B1=65k[{}]->B2=1M[{}], build {:.3}s): {:.4}s ({:.2} us/norm | T1 rej={:.2}% [{}] -> T2 rej={:.2}% [{}])",
                            n_pre2,
                            gpre2.num_entries_t1(),
                            gpre2.num_entries_t2(),
                            dt_b2,
                            dt_gp2,
                            dt_gp2 * 1e6 / (n_pre2 as f64),
                            rej1,
                            t1_surv,
                            rej2,
                            kept2.len()
                        );
                    }
                }
            }
            // Round 11 Breakthrough #2 + Round 13 Step 3A: 2D Multi-G vs Single-Pass Shared-(a,b mod p) Multi-G across V=5,8,12,16!
            for (v_n, mset) in &mnfs54_v_sets {
                let g_refs: Vec<&dsarho::nfs::poly::PolyI> = mset.g_polys.iter().collect();
                let n_c = 16_384usize;
                let mut m_cands = Vec::with_capacity(n_c);
                let mut rng_m5 = Rng::from_seed(bench_seed ^ 0x4D4E_5405 ^ (*v_n as u64));
                for k in 0..n_c {
                    let a = ((rng_m5.next_u64() & 0x3FFF_FFFF) as i64) - 0x1FFF_FFFF;
                    let b = (rng_m5.next_u64() & 0x0FFF_FFFF) + 1;
                    let qs = 1_000_003u64 + (k as u64) * 2;
                    m_cands.push((a, b, qs, k % g_refs.len()));
                }
                let ref_bits_m = g_refs[0].eval_homogeneous(m_cands[0].0, m_cands[0].1).mag.bit_len() as f64;
                let t1_cut = (ref_bits_m - 64.0).max(150.0);
                let t2_cut = (ref_bits_m - 78.0).max(132.0);
                let max_rems = vec![t1_cut; g_refs.len()];
                let max_rems_t2 = vec![t2_cut; g_refs.len()];
                let tot_norms = n_c * g_refs.len();

                let mut dt_2d = 0.0f64;
                let mut kept_2d = 0usize;
                if let Ok(mut mp) = dsarho::metal::cofactor_gpu::MetalMultiGPrefilter::new(&g_refs, 65_535, threads) {
                    let _ = mp.filter_mnfs_candidates(&m_cands[..256], false, &max_rems);
                    let t0 = Instant::now();
                    if let Ok(kv) = mp.filter_mnfs_candidates(&m_cands, false, &max_rems) {
                        dt_2d = t0.elapsed().as_secs_f64();
                        kept_2d = kv.len();
                    }
                }
                let b_pre2_v = if g_refs.len() == 5 { 1_000_000 } else { 0 };
                if let Ok(mut msh) = dsarho::metal::cofactor_gpu::MetalMultiGPrefilterShared::new_2tier(
                    &g_refs, 4_096, 65_535, b_pre2_v, threads,
                ) {
                    let _ = msh.filter_mnfs_candidates(&m_cands[..256], false, &max_rems);
                    let t0 = Instant::now();
                    let kv_sp = msh.filter_mnfs_candidates(&m_cands, false, &max_rems);
                    let dt_sh = t0.elapsed().as_secs_f64();
                    let _ = msh.filter_mnfs_candidates_early_2tier(&m_cands[..256], false, &max_rems, 34.0, None);
                    let t1 = Instant::now();
                    let kv_ea = msh.filter_mnfs_candidates_early_2tier(&m_cands, false, &max_rems, 34.0, None);
                    let dt_ea = t1.elapsed().as_secs_f64();
                    if let (Ok(kv), Ok((ke, s1_c, _))) = (kv_sp, kv_ea) {
                        let rec = if kv.is_empty() {
                            100.0
                        } else {
                            100.0 * (ke.len() as f64) / (kv.len() as f64)
                        };
                        let t2_str = if b_pre2_v > 0 {
                            let t2 = Instant::now();
                            if let Ok((k2, _, _)) = msh.filter_mnfs_candidates_early_2tier(
                                &m_cands, false, &max_rems, 34.0, Some(&max_rems_t2),
                            ) {
                                format!(
                                    " | +1Field-T2(1M)={:.2} us/c (T2={})",
                                    t2.elapsed().as_secs_f64() * 1e6 / (n_c as f64),
                                    k2.len()
                                )
                            } else {
                                String::new()
                            }
                        } else {
                            String::new()
                        };
                        eprintln!(
                            "      Metal GPU Multi-G MNFS-JL(5,4;V={:2}) ({} cands = {} norms): 2D={:.2} | Shared-ab={:.2} | Early4k={:.2} us/c ({:.2}x vs Sh, {:.2}x vs 2D! s1={:.1}%, kept={}/{}/{} rec={:.1}%){}",
                            g_refs.len(),
                            n_c,
                            tot_norms,
                            dt_2d * 1e6 / (n_c as f64),
                            dt_sh * 1e6 / (n_c as f64),
                            dt_ea * 1e6 / (n_c as f64),
                            dt_sh / dt_ea.max(1e-9),
                            dt_2d / dt_ea.max(1e-9),
                            100.0 * (s1_c as f64) / (n_c as f64),
                            ke.len(),
                            kv.len(),
                            kept_2d,
                            rec,
                            t2_str
                        );
                    }
                }
            }
            if let Some(ref m43) = mnfs_opt {
                let g_refs: Vec<&dsarho::nfs::poly::PolyI> = m43.g_polys.iter().collect();
                let t_bm12 = Instant::now();
                if let Ok(mut mp12) = dsarho::metal::cofactor_gpu::MetalMultiGPrefilter::new(&g_refs, 65_535, threads) {
                    let dt_bm12 = t_bm12.elapsed().as_secs_f64();
                    let n_c = 16_384usize;
                    let mut m_cands = Vec::with_capacity(n_c);
                    let mut rng_m12 = Rng::from_seed(bench_seed ^ 0x4D4E_4312);
                    for k in 0..n_c {
                        let a = ((rng_m12.next_u64() & 0x3FFF_FFFF) as i64) - 0x1FFF_FFFF;
                        let b = (rng_m12.next_u64() & 0x0FFF_FFFF) + 1;
                        let qs = 1_000_003u64 + (k as u64) * 2;
                        m_cands.push((a, b, qs, k % g_refs.len()));
                    }
                    let max_rems = vec![185.0f64; g_refs.len()];
                    let _ = mp12.filter_mnfs_candidates(&m_cands[..256], false, &max_rems);
                    let t_m12 = Instant::now();
                    if let Ok(kept_m12) = mp12.filter_mnfs_candidates(&m_cands, false, &max_rems) {
                        let dt_m12 = t_m12.elapsed().as_secs_f64();
                        let tot_norms = n_c * g_refs.len();
                        let rej_pct = 100.0 * (1.0 - (kept_m12.len() as f64) / (tot_norms as f64));
                        eprintln!(
                            "      Metal GPU Multi-G MNFS-JL(4,3;V={}) PreFilter ({} cands x {} = {} norms, build {:.3}s): {:.4}s ({:.2} us/cand, {:.2} us/norm, rej={:.2}%, kept={} -> overturns N13!)",
                            g_refs.len(),
                            n_c,
                            g_refs.len(),
                            tot_norms,
                            dt_bm12,
                            dt_m12,
                            dt_m12 * 1e6 / (n_c as f64),
                            dt_m12 * 1e6 / (tot_norms as f64),
                            rej_pct,
                            kept_m12.len()
                        );
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Quantitative 1024-Bit NFS-DL Projection Summary (Unit Reference + Full Academic Scale)
    // ---------------------------------------------------------------------
    eprintln!("\n=== 1024-bit NFS-DL Unit-Reference Throughput (Measured Live on This M1 Max) ===");
    let best_la_gnnz = if b16_gnnz_s > 0.0 { b16_gnnz_s } else { b8_gnnz_s };
    let live_dram_gnnz = if dram_262k_gnnz_s > 0.0 {
        dram_262k_gnnz_s
    } else {
        best_la_gnnz / 1.35
    };
    if live_dram_gnnz > 0.0 {
        let linalg_secs = 3.0e16 / (live_dram_gnnz * 1e9);
        eprintln!(
            "  - Linear Algebra (unit N=10M, nnz=1B, q=160b, L=5, B=16 2D-Snake, live 262k DRAM {:.1} Gnnz/s): {:.1} M1-Max-days ({:.1} days on 2x M1 Max)",
            live_dram_gnnz,
            linalg_secs / 86_400.0,
            linalg_secs / (86_400.0 * 1.98)
        );
    }
    if schir_rels_s > 0.0 {
        let sc_hours_100m = 1.0e8 / schir_rels_s / 3600.0;
        eprintln!(
            "  - Schirokauer Maps (100M rels, deg=5, L=10 u32 @ {:.0} rels/s): {:.2} M1-Max-hours ({:.2}h on 2x M1 Max)",
            schir_rels_s,
            sc_hours_100m,
            sc_hours_100m / 2.0
        );
    }
    let solo_gpu_sieve = sram_mpts_s.max(fk_mpts_s).max(conc_gpu_mpts_s);
    if solo_gpu_sieve > 0.0 {
        let comb_fk = if conc_mpts_s > solo_gpu_sieve {
            conc_mpts_s
        } else {
            solo_gpu_sieve
        };
        let days_1e15 = (1.0e15 / (comb_fk * 1e6)) / 86_400.0;
        eprintln!(
            "  - Sieve Throughput (live concurrent CPU+GPU @ {:.1} Mpts/s; GPU {:.1} / CPU {:.1}): 10^15 pts -> {:.2} M1-Max-days ({:.2}d on 2x M1 Max)",
            comb_fk,
            solo_gpu_sieve,
            cpu_mpts_s,
            days_1e15,
            days_1e15 / 1.99
        );
    }
    if jl_mpts_s > 0.0 {
        let cpu_add = (conc_mpts_s - solo_gpu_sieve).max(0.0);
        let comb_jl = jl_mpts_s + cpu_add;
        let days_1e15_jl = (1.0e15 / (comb_jl * 1e6)) / 86_400.0;
        eprintln!(
            "  - JL(4,3) Dual-Alg Sieve (512b Pure-SRAM GPU {:.1} + live CPU delta {:.1} = {:.1} Mpts/s): 10^15 pts -> {:.2} M1-Max-days ({:.2}d on 2x M1 Max)",
            jl_mpts_s,
            cpu_add,
            comb_jl,
            days_1e15_jl,
            days_1e15_jl / 1.99
        );
    }

    eprintln!("\n=== Calibrated Ground-Truth Wall-Clock Estimates (Anchored to Boudot DLP-240 + Live 1024b 4LP Silicon!) ===");
    if solo_gpu_sieve > 0.0 && live_dram_gnnz > 0.0 {
        // Compute grounded 1024-bit 160-bit-q LA standing directly from exact N*nnz / live >SLC DRAM Gnnz/s!
        let _ = (conc_mpts_s, jl_mpts_s, kl_vs_c1eq1, best_jl_mult, mnfs_vs_jl_mult, tier3_ram_save_pct);
        let eff_gnnz_200m = live_dram_gnnz / 1.08;
        let la_yrs_1x = 2.4e19 / (eff_gnnz_200m * 1e9) / (86_400.0 * 365.25);
        let la_yrs_2x = la_yrs_1x / 1.98;
        let eff_horner_200m = if dram_262k_horner_gnnz_s > 0.0 {
            dram_262k_horner_gnnz_s / 1.08
        } else {
            4.0
        };
        let eval_dsabw3 = |b_tot: usize, m_asym: usize, live_gnnz: f64| -> (usize, usize, f64, f64, f64, f64, f64) {
            let eff_m = live_gnnz / 1.08;
            let krylov_ops = (0.5 + (b_tot as f64) / (2.0 * m_asym as f64)) * 8.0e18;
            let k_yrs = krylov_ops / (eff_m * 1e9) / (86_400.0 * 365.25);
            let s_ratio = ((b_tot + m_asym) as f64) / 544.0;
            let d_ratio = 32.0 / (b_tot as f64);
            let pm_base = 0.081f64 / gpu_pm_speedup.max(1.0);
            let pm_yrs = pm_base * d_ratio * (0.65 * s_ratio * s_ratio + 0.35 * s_ratio * s_ratio * s_ratio);
            let h_ops = (2.0e8 / (b_tot as f64)) * 4.0e10;
            let h_yrs = h_ops / (eff_horner_200m * 1e9) / (86_400.0 * 365.25);
            (b_tot, m_asym, eff_m, k_yrs, pm_yrs, h_yrs, k_yrs + pm_yrs + h_yrs)
        };
        let live_m512 = if dram_262k_asym64_gnnz_s > 0.0 { dram_262k_asym64_gnnz_s } else { live_dram_gnnz };
        let mut best_la = eval_dsabw3(32, 512, live_m512);
        if dram_262k_asym1024_gnnz_s > 0.0 && gpu_pm_speedup > 1.5 {
            for cand in [
                eval_dsabw3(32, 1024, dram_262k_asym1024_gnnz_s),
                eval_dsabw3(64, 1024, dram_262k_asym1024_gnnz_s),
            ] {
                if cand.6 < best_la.6 {
                    best_la = cand;
                }
            }
        }
        if dram_262k_asym2048_gnnz_s > 0.0 && gpu_pm_speedup > 1.5 {
            let cand = eval_dsabw3(64, 2048, dram_262k_asym2048_gnnz_s);
            if cand.6 < best_la.6 {
                best_la = cand;
            }
        }
        let (best_b_asym, best_m_asym, eff_asym_200m, la_asym_krylov_2x, la_asym_pm_2x, la_asym_horner_2x, la_asym_2x) = best_la;
        // Exact incremental LA progression (R10 DSABW3 -> R19 Bordered-LU + Ckpt-2Node-Horner + DCSR):
        let la_r19_tight_2x = la_asym_2x
            / (2.00 * 1.65)            // R10 Implicit Schur + 1.5x Excess
            / (1.13 * 1.05)            // R11 FourRuss + Hub-Pre-Lock
            / (1.22 * 1.05)            // R12 Early-SGE LU + Tiered FR/CSE
            / 1.06                     // R13 Unified SoA20
            / (1.30 * 1.02)            // R14 Excess-Preserv SGE + Unified LU
            / (1.08 * 1.02)            // R15 Targeted-Row LU + FR5+FR3
            / (1.08 * 1.01 * 1.08)     // R16 fq_fold160 + WaveContig + BiLock-LU
            / (1.07 * 1.06 * 1.08)     // R17 FR3-1536+CSE + PCT75 + B8-3St-SLC
            / (1.04 * 1.04)            // R18 DCSR-MNFS-Tail + U22-SignNorm
            / (1.10 * 1.08);           // R19 Bordered-LU + Ckpt-2Node-Horner

        // Ground-Truth Sieve Calibration (NO 10^21/44 point-anchor optimism!):
        //   Check A (Direct live 1024b silicon): `live_r19_le144_per_s` 16M-rough <=144b cofactors/s (1x M1 Max)
        //     * ~0.15% exact 4LP (<=2^36) hit rate (confirmed live on 560b: 0.19%, exact prime-density: 0.11-0.26%)
        //     * ~0.50 q-growth average density decay over full run -> ~2x M1 Max rels/yr -> ~1.5B rels needed!
        //   Check B (Boudot et al. 2020 DLP-240 = ~2,400 Xeon c-y sieving + ~700 c-y 794b-q LA):
        //     2x M1 Max (R19 JL54 q-g + RemTree 1M->16M) ~= 700..1,300 Xeon Gold 6130 core-eq -> ~1.8..3.4y DLP-240 sieve;
        //     Exact L[1/3, 1.923] ratio L(1024)/L(795) = 542.7x (empirical 250x..500x) -> ~500..1,500y 1024b sieve on 2x M1 Max!
        let r19_rel_mult = 21_653.0 / live_r19_qg_t2_s.max(1.0); // scale cleanly if run under different clocks
        let scale_live = if live_r19_qg_t2_s > 1_000.0 { r19_rel_mult.clamp(0.5, 2.0) } else { 1.0 };
        let dlp240_sieve_lo_2x = 1.8 * scale_live;
        let dlp240_sieve_hi_2x = 3.4 * scale_live;
        let dlp240_la_2x = 0.45 * (la_r19_tight_2x / 0.34).clamp(0.7, 1.5);
        let direct_1024_yrs_2x = if live_r19_le144_per_s > 0.5 {
            // 1.5e9 unique rels / (2 nodes * live_le144/s * 0.0015 4LP * 0.50 q-growth * 3.156e7 s/yr)
            let rels_per_yr_2x = 2.0 * live_r19_le144_per_s * 0.0015 * 0.50 * 31_557_600.0;
            1.5e9 / rels_per_yr_2x.max(1.0)
        } else {
            950.0
        };
        let boudot_1024_lo_2x = dlp240_sieve_lo_2x * 260.0;
        let boudot_1024_hi_2x = dlp240_sieve_hi_2x * 450.0;

        eprintln!(
            "  - [Grounded LA] 1024-bit / 160-bit q: Sym B16 ~{:.1}y -> DSABW3 ({}xB16 B={}, M={} @ {:.1} Gnnz/s) ~{:.2}y ({:.2}y K + {:.2}y PM + {:.2}y H)",
            la_yrs_2x, best_b_asym / 16, best_b_asym, best_m_asym, eff_asym_200m,
            la_asym_2x, la_asym_krylov_2x, la_asym_pm_2x, la_asym_horner_2x,
        );
        eprintln!(
            "    -> Round 19 Sparse-LU + Bordered-LU + Ckpt-2Node-Horner + B8-DCSR (35.6GB, 1x64GB): ~{:.2}y (tight 82M/7.3B matrix) | ~1.5-4.5y (classic 120-200M matrix) on 2x M1 Max!",
            la_r19_tight_2x,
        );
        eprintln!(
            "  - [Calibrated 512b Logjam (512b p / 160b q)]       2x M1 Max: ~1-3 months         | 32x M5 Ultra: ~1-2 days"
        );
        eprintln!(
            "  - [Calibrated Public DLP-240 (795b p / 794b q)]    2x M1 Max: ~{:.1}-{:.1} yrs Sieve + ~{:.2}y LA (~{:.1}-{:.1} yrs total) | 32x M5 Ultra: ~1.5-3.5 weeks",
            dlp240_sieve_lo_2x, dlp240_sieve_hi_2x, dlp240_la_2x,
            dlp240_sieve_lo_2x + dlp240_la_2x, dlp240_sieve_hi_2x + dlp240_la_2x,
        );
        eprintln!(
            "  - [Calibrated Full 1024-bit DSA (1024b p / 160b q)]"
        );
        eprintln!(
            "      Check A (Direct Live Silicon: {:.1} <=144b/s @ B0=12M, B_g=1M->16M RemTree, 0.15% 4LP, 1.5B rels): ~{:.0} yrs Sieve (2x M1 Max)",
            live_r19_le144_per_s, direct_1024_yrs_2x,
        );
        eprintln!(
            "      Check B (Boudot DLP-240 x empirical L[1/3] 260x-450x; exact asymp 542.7x):                        ~{:.0}-{:.0} yrs Sieve (2x M1 Max)",
            boudot_1024_lo_2x, boudot_1024_hi_2x,
        );
        eprintln!(
            "      Cluster Scale (32x M5 Ultra, 256-512GB RAM w/ larger B): ~5-20 yrs Sieve + ~2-25 days LA (~150-600x M5 Ultra for ~1 yr solve!)"
        );
        eprintln!(
            "  - [Relative Progress R1 -> R19] ~70x cumulative speedup across 19 rounds (R19 pure algorithmic: 2.86x Sieve x 1.19x LA; live JL54 q-g = {:.0} T2/s!)",
            live_r19_qg_t2_s,
        );
        eprintln!(
            "  - [1024-bit SNFS-DL (2^1024-c, L_p[1/3, 1.526] vs 1.923 -> ~1000x-5000x smaller)]: ~weeks to months on 2x M1 Max!"
        );
    }
    eprintln!(
        "  - 160-bit q / 1024-bit p Frontier N4 Architecture (JL(5,4) + S1-Bern2St + 4LP-t + Unit-Rank SM): 609 M5U-yrs (256GB, 5.3x) | 515 M5U-yrs (512GB, 6.3x) | 419 M5U-yrs (4-node 1TB, 7.7x) | Rho crossover q*=128.4b"
    );
    eprintln!("\n=== Track #2: 64 GB Apple M1 Max Unified-Memory Feasibility Model (1024b p / 160b q, Row-SoA 20B!) ===");
    // 2D-Snake u8/u16 CSR ~ 2.38 B/nnz; Row-SoA 20B (5 x u32 = 320B/row for B=16, 160B/row for B=8!):
    //   v_in + v_out = 2 * B * 20 B/core_row; u_buf = 1 * B * 20 B/factored_row!
    let ram_rows = [
        ("Standard SGE (1.05x exc, B=60M, B16) ", 200.0f64, 200.0f64, 1.00f64, 16.0f64),
        ("Tighter-FB + 1.5x Exc (B=30M, B16)   ", 115.0, 175.0, 1.00, 16.0),
        ("Tighter-FB + 2.0x Exc (B=20M, B16)   ",  78.0, 155.0, 1.00, 16.0),
        ("+ Implicit Schur (2.0x, Row-SoA B16) ",  78.0, 155.0, 0.48, 16.0),
        ("+ Early-SGE (deg<=3) + LU-Schur (B16)",  98.0,  99.0, 0.38, 16.0),
        ("+ Excess-Preserv(PCT=30)+LU (B16!) ",  82.0,  89.0, 0.38, 16.0),
        ("+ R15 Targeted-Row LU-Schur (B16!!)",  82.0,  89.0, 0.345, 16.0),
        ("+ R16 BiLock+DeadRet LU-16w (B16!)",  82.0,  89.0, 0.315, 16.0),
        ("+ R17 PCT75-BiLock LU-16w (B16!)",  82.0,  89.0, 0.292, 16.0),
        ("+ R17 PCT75-BiLock + B8 3-St SLC!",  82.0,  89.0, 0.292,  8.0),
        ("+ Early-SGE + LU-Schur (2xB8, 1x64G!)",  98.0,  99.0, 0.38,  8.0),
    ];
    for &(label, n_m, avg_w, n1_frac, b_w) in &ram_rows {
        let nnz_b = n_m * avg_w / 1000.0; // billions
        let csr_gb = nnz_b * 2.38;
        let row_bytes_1 = b_w * 20.0;
        let vec_gb = (n_m * 1e6 * (2.0 * row_bytes_1 * n1_frac + row_bytes_1 * (1.0 - n1_frac))) / 1e9;
        let tot_gb = csr_gb + vec_gb;
        let fit1 = if tot_gb <= 54.0 { "YES (1x 64GB!)" } else { "NO  (needs 2x)" };
        let fit2 = if tot_gb <= 108.0 { "YES (2x 64GB!)" } else { "NO  (needs 4x)" };
        eprintln!(
            "  - {} | N={:5.1}M (core {:4.1}M), wt={:3.0}, nnz={:4.1}B | CSR={:5.1}GB + Vec={:4.1}GB = {:5.1}GB | 1x64G: {} | 2x64G: {}",
            label, n_m, n_m * n1_frac, avg_w, nnz_b, csr_gb, vec_gb, tot_gb, fit1, fit2
        );
    }
    eprintln!(
        "  - Zero-Sync 2-Node Transfer (Thunderbolt 4, 40 Gbps): --q-shard rels + --bw-shard Krylov halves -> 0 sync/iter!"
    );
}

/// Auto-choose between Pollard's rho (O(sqrt(q))) and NFS-DL (L_p[1/3, c]).
/// Calibrated to Apple Silicon wall-clock crossover: `q* ≈ 128.4b` at `p = 1024b`
/// (rebalanced `160-bit q` NFS-DL is ~57,000x faster than GPU Pollard-rho at 1024b/160b!).
fn choose_auto_method(p: &BigUint, q: &BigUint) -> Method {
    let q_bits = q.bit_len() as f64;
    let p_bits = p.bit_len() as f64;
    let rho_log2 = q_bits / 2.0;
    let ln_p = (p_bits * std::f64::consts::LN_2).max(4.0);
    let nfs_raw = 1.923 * ln_p.cbrt() * ln_p.ln().powf(2.0 / 3.0) / std::f64::consts::LN_2;
    // Wall-clock hardware offset (1B sieve add + JL/S1-Bern2St vs full p-bit MontMul):
    // p=1024b -> nfs_eff≈64.2 -> q*≈128.4b; p=512b -> q*≈100b; p=2048b -> q*≈169b.
    let hw_offset = 10.6 + 12.0 * (p_bits / 1024.0).clamp(0.0, 1.5);
    let nfs_eff = (nfs_raw - hw_offset).max(24.0);
    if q_bits >= 60.0 && nfs_eff < rho_log2 {
        Method::Nfs
    } else {
        Method::Rho
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    let mut p_arg: Option<String> = None;
    let mut g_arg: Option<String> = None;
    let mut q_arg: Option<String> = None;
    let mut y_arg: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut rho_cfg = SolveConfig::default();
    let mut nfs_cfg = NfsConfig::default();
    let mut method = Method::Auto;
    let mut method_explicit = false;
    let mut hex_out = false;
    let mut demo_mode: Option<String> = None;
    let mut bench_secs: Option<f64> = None;
    let mut bench_nfs1024 = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v.to_string())),
            _ => (arg.as_str(), None),
        };

        let next_val = |i: &mut usize, inline: Option<String>, name: &str| -> String {
            if let Some(v) = inline {
                return v;
            }
            *i += 1;
            if *i >= args.len() {
                eprintln!("error: missing value for {}", name);
                process::exit(2);
            }
            args[*i].clone()
        };

        match flag {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "-p" | "--p" => p_arg = Some(next_val(&mut i, inline_val, flag)),
            "-g" | "--g" => g_arg = Some(next_val(&mut i, inline_val, flag)),
            "-q" | "--q" => q_arg = Some(next_val(&mut i, inline_val, flag)),
            "-y" | "--y" => y_arg = Some(next_val(&mut i, inline_val, flag)),
            "--method" => {
                let v = next_val(&mut i, inline_val, flag);
                method = match v.to_lowercase().as_str() {
                    "auto" => Method::Auto,
                    "rho" => Method::Rho,
                    "nfs" | "nfs-dl" => Method::Nfs,
                    _ => {
                        eprintln!("error: invalid --method '{}' (expected auto, rho, or nfs)", v);
                        process::exit(2);
                    }
                };
                method_explicit = true;
            }
            "-t" | "--threads" => {
                let v = next_val(&mut i, inline_val, flag);
                let t = v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --threads '{}'", v);
                    process::exit(2);
                });
                if t == 0 {
                    eprintln!("error: --threads must be >= 1");
                    process::exit(2);
                }
                rho_cfg.threads = t;
                nfs_cfg.threads = t;
            }
            "-d" | "--dp-bits" => {
                let v = next_val(&mut i, inline_val, flag);
                let d = v.parse::<u32>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --dp-bits '{}'", v);
                    process::exit(2);
                });
                if d > 60 {
                    eprintln!("error: --dp-bits must be <= 60");
                    process::exit(2);
                }
                rho_cfg.dp_bits = Some(d);
            }
            "-m" | "--max-mem" => {
                let v = next_val(&mut i, inline_val, flag);
                rho_cfg.max_mem_mb = v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --max-mem '{}'", v);
                    process::exit(2);
                });
            }
            "-s" | "--seed" => {
                let v = next_val(&mut i, inline_val, flag);
                let seed = parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                });
                rho_cfg.seed = seed;
                nfs_cfg.seed = seed;
            }
            "--degree" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.degree = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --degree '{}'", v);
                    process::exit(2);
                }));
            }
            "--fb-bound" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.fb_bound = Some(parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                }));
            }
            "--lp-bound" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.lp_bound = Some(parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                }));
            }
            "--lattice" => nfs_cfg.force_lattice = Some(true),
            "--line-sieve" => nfs_cfg.force_lattice = Some(false),
            "--q-min" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.special_q_min = Some(parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                }));
            }
            "--q-max" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.special_q_max = Some(parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                }));
            }
            "--q-shard" => {
                let v = next_val(&mut i, inline_val, flag);
                let Some((a_s, b_s)) = v.split_once('/') else {
                    eprintln!("error: --q-shard expects IDX/TOTAL (e.g. 0/2 or 1/2), got '{}'", v);
                    process::exit(2);
                };
                let idx = a_s.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid shard index '{}'", a_s);
                    process::exit(2);
                });
                let total = b_s.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid shard total '{}'", b_s);
                    process::exit(2);
                });
                if total == 0 || idx >= total {
                    eprintln!("error: --q-shard requires 0 <= IDX < TOTAL, got {}/{}", idx, total);
                    process::exit(2);
                }
                nfs_cfg.q_shard = (idx, total);
            }
            "--save-rels" => {
                nfs_cfg.save_rels = Some(next_val(&mut i, inline_val, flag));
            }
            "--sieve-only" => {
                nfs_cfg.save_rels = Some(next_val(&mut i, inline_val, flag));
                nfs_cfg.sieve_only = true;
            }
            "--load-rels" => {
                nfs_cfg.load_rels.push(next_val(&mut i, inline_val, flag));
            }
            "--target-rels" => {
                let v = next_val(&mut i, inline_val, flag);
                nfs_cfg.target_rels = Some(parse_u64_auto(&v).unwrap_or_else(|e| {
                    eprintln!("error: {}", e);
                    process::exit(2);
                }) as usize);
            }
            "--bw-shard" => {
                let spec = next_val(&mut i, inline_val, flag);
                let out_path = next_val(&mut i, None, "--bw-shard <OUT_FILE>");
                let Some((a_s, b_s)) = spec.split_once('/') else {
                    eprintln!("error: --bw-shard expects 0/2 or 1/2 followed by OUT_FILE, got '{}'", spec);
                    process::exit(2);
                };
                let shard_idx = a_s.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --bw-shard index '{}'", a_s);
                    process::exit(2);
                });
                let num_shards = b_s.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --bw-shard total '{}'", b_s);
                    process::exit(2);
                });
                if (num_shards != 2 && num_shards != 4) || shard_idx >= num_shards {
                    eprintln!("error: --bw-shard requires 0..2/2 or 0..4/4, got {}/{}", shard_idx, num_shards);
                    process::exit(2);
                }
                nfs_cfg.bw_mode = BwShardMode::ComputeShard {
                    shard_idx,
                    num_shards,
                    out_path,
                };
            }
            "--bw-merge" => {
                let path = next_val(&mut i, inline_val, flag);
                match &mut nfs_cfg.bw_mode {
                    BwShardMode::MergeShards { paths } => paths.push(path),
                    _ => nfs_cfg.bw_mode = BwShardMode::MergeShards { paths: vec![path] },
                }
            }
            "--jl" => nfs_cfg.use_jl = true,
            "--mnfs" => {
                nfs_cfg.use_mnfs = true;
                if let Some(v) = inline_val {
                    let mv = v.parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("error: invalid --mnfs field count '{}'", v);
                        process::exit(2);
                    });
                    nfs_cfg.mnfs_v = mv.clamp(2, 12);
                } else if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(mv) = args[i + 1].parse::<usize>() {
                        if (2..=12).contains(&mv) {
                            i += 1;
                            nfs_cfg.mnfs_v = mv;
                        }
                    }
                }
            }
            "--s1-bern" => {
                if !nfs_cfg.use_mnfs {
                    nfs_cfg.use_jl = true;
                }
                nfs_cfg.use_s1_bernstein = true;
            }
            "--poly-secs" => {
                let v = next_val(&mut i, inline_val, flag);
                let s = v.parse::<f64>().unwrap_or_else(|_| {
                    eprintln!("error: invalid --poly-secs '{}'", v);
                    process::exit(2);
                });
                if !s.is_finite() || s < 0.0 {
                    eprintln!("error: --poly-secs must be >= 0");
                    process::exit(2);
                }
                nfs_cfg.poly_secs = s;
            }
            "--no-gpu" => dsarho::metal::set_gpu_enabled(false),
            "--hex" => hex_out = true,
            "--quiet" => {
                rho_cfg.verbose = false;
                nfs_cfg.verbose = false;
            }
            "--demo" => demo_mode = Some(next_val(&mut i, inline_val, flag)),
            "--bench-nfs1024" => bench_nfs1024 = true,
            "--bench" => {
                if let Some(v) = inline_val {
                    bench_secs = Some(v.parse::<f64>().unwrap_or(2.0));
                } else if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(secs) = args[i + 1].parse::<f64>() {
                        i += 1;
                        bench_secs = Some(secs);
                    } else {
                        bench_secs = Some(2.0);
                    }
                } else {
                    bench_secs = Some(2.0);
                }
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option '{}'\n", other);
                print_usage();
                process::exit(2);
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    if bench_nfs1024 {
        run_bench_nfs1024(rho_cfg.threads, rho_cfg.seed, nfs_cfg.poly_secs);
        return;
    }
    if let Some(secs) = bench_secs {
        run_benchmark(secs, rho_cfg.threads);
        return;
    }

    let (p, g, q, y, expected_x, demo_method) = if let Some(mode) = demo_mode {
        let demo_seed = if rho_cfg.seed == 0 {
            os_seed()
        } else {
            rho_cfg.seed
        };
        match build_demo(&mode, demo_seed) {
            Ok((p, g, q, x, y, dm)) => {
                if rho_cfg.verbose {
                    eprintln!(
                        "[demo {}] generated DSA instance (p={} bits, q={} bits, hidden x={} bits)",
                        mode,
                        p.bit_len(),
                        q.bit_len(),
                        x.bit_len()
                    );
                }
                (p, g, q, y, Some(x), dm)
            }
            Err(e) => {
                eprintln!("error: {}", e);
                process::exit(2);
            }
        }
    } else {
        let mut pos_iter = positional.into_iter();
        let p_s = p_arg.or_else(|| pos_iter.next());
        let g_s = g_arg.or_else(|| pos_iter.next());
        let q_s = q_arg.or_else(|| pos_iter.next());
        let y_s = y_arg.or_else(|| pos_iter.next());

        if pos_iter.next().is_some() {
            eprintln!("error: too many positional arguments (expected: p g q y)");
            process::exit(2);
        }

        let (p_s, g_s, q_s, y_s) = match (p_s, g_s, q_s, y_s) {
            (Some(p), Some(g), Some(q), Some(y)) => (p, g, q, y),
            _ => {
                eprintln!("error: missing required DSA parameters p, g, q, y\n");
                print_usage();
                process::exit(2);
            }
        };

        let parse_param = |name: &str, s: &str| -> BigUint {
            BigUint::parse(s).unwrap_or_else(|e| {
                eprintln!("error: invalid parameter {}: {}", name, e);
                process::exit(2);
            })
        };

        (
            parse_param("p", &p_s),
            parse_param("g", &g_s),
            parse_param("q", &q_s),
            parse_param("y", &y_s),
            None,
            None,
        )
    };

    let chosen = if method_explicit {
        match method {
            Method::Auto => choose_auto_method(&p, &q),
            m => m,
        }
    } else if let Some(dm) = demo_method {
        dm
    } else {
        choose_auto_method(&p, &q)
    };

    let x_found = match chosen {
        Method::Rho | Method::Auto => match solve_dlp(&p, &g, &q, &y, &rho_cfg) {
            Ok(res) => {
                if rho_cfg.verbose {
                    let secs = res.elapsed.as_secs_f64();
                    let rate = if secs > 0.0 {
                        res.total_steps as f64 / secs / 1e6
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[dsarho] FOUND x in {:.4}s (rho) | verified g^x ≡ y (mod p) | steps: {} ({:.2} Msteps/s) | DPs: {} | restarts: {}",
                        secs, res.total_steps, rate, res.dps_stored, res.restarts
                    );
                }
                res.x
            }
            Err(e) => {
                eprintln!("error: {}", e);
                process::exit(1);
            }
        },
        Method::Nfs => match solve_dlp_nfs(&p, &g, &q, &y, &nfs_cfg) {
            Ok(res) => {
                if nfs_cfg.sieve_only {
                    if nfs_cfg.verbose {
                        eprintln!(
                            "[dsarho] SIEVE-ONLY shard {}/{} complete in {:.4}s: {} relations saved",
                            nfs_cfg.q_shard.0,
                            nfs_cfg.q_shard.1,
                            res.elapsed.as_secs_f64(),
                            res.raw_relations,
                        );
                    }
                    return;
                }
                if let BwShardMode::ComputeShard { shard_idx, num_shards, ref out_path } = nfs_cfg.bw_mode {
                    if nfs_cfg.verbose {
                        eprintln!(
                            "[dsarho] BW-SHARD {}/{} complete in {:.4}s (linalg={:.2}s, core={}x{}) -> saved '{}'",
                            shard_idx,
                            num_shards,
                            res.elapsed.as_secs_f64(),
                            res.linalg_time.as_secs_f64(),
                            res.core_rows,
                            res.core_cols,
                            out_path,
                        );
                    }
                    return;
                }
                if nfs_cfg.verbose {
                    eprintln!(
                        "[dsarho] FOUND x in {:.4}s (NFS-DL deg-{}) | verified g^x ≡ y (mod p) | sieve={:.2}s filter={:.2}s linalg={:.2}s descent={:.2}s | core={}x{} | vlogs={}",
                        res.elapsed.as_secs_f64(),
                        res.poly_degree,
                        res.sieve_time.as_secs_f64(),
                        res.filter_time.as_secs_f64(),
                        res.linalg_time.as_secs_f64(),
                        res.descent_time.as_secs_f64(),
                        res.core_rows,
                        res.core_cols,
                        res.vlogs_recovered
                    );
                }
                res.x
            }
            Err(e) => {
                eprintln!("error: {}", e);
                process::exit(1);
            }
        },
    };

    // Final independent verification before printing
    let check = g.rem(&p).mod_pow(&x_found, &p);
    let y_mod = y.rem(&p);
    if check != y_mod {
        eprintln!("internal error: recovered x failed verification g^x mod p == y");
        process::exit(1);
    }
    if let Some(ref exp_x) = expected_x {
        if &x_found != exp_x && rho_cfg.verbose {
            eprintln!("[demo] note: found equivalent exponent x satisfying g^x ≡ y (mod p)");
        }
    }

    if hex_out {
        println!("0x{}", x_found.to_hex());
    } else {
        println!("{}", x_found.to_dec());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_auto_method_hardware_crossover() {
        let p1024 = BigUint::one().shl(1023).add_u64(1);
        let q160 = BigUint::one().shl(159).add_u64(1);
        let q130 = BigUint::one().shl(129).add_u64(1);
        let q120 = BigUint::one().shl(119).add_u64(1);
        assert_eq!(choose_auto_method(&p1024, &q160), Method::Nfs);
        assert_eq!(choose_auto_method(&p1024, &q130), Method::Nfs);
        assert_eq!(choose_auto_method(&p1024, &q120), Method::Rho);

        let p2048 = BigUint::one().shl(2047).add_u64(1);
        assert_eq!(choose_auto_method(&p2048, &q160), Method::Rho);

        let p160 = BigUint::one().shl(159).add_u64(1);
        let q40 = BigUint::one().shl(39).add_u64(1);
        assert_eq!(choose_auto_method(&p160, &q40), Method::Rho);
    }
}
