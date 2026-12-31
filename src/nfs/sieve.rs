//! Cache-tiled, NEON-accelerated multi-threaded NFS-DL Siever.
//!
//! Features:
//! - L1-cache-resident 32 KB segmented log-sieving (fits 64 KB dual-side inside Apple M1's 128 KB L1D).
//! - `aarch64` NEON 64-byte dual-side threshold scanner (`vld1q_u8` + `vcgeq_u8` + `vmaxvq_u8`).
//! - Supports BOTH segmented Line Sieving (fast for <= 150-bit p) AND Special-q Lattice Sieving
//!   with 2D Gauss reduction (essential for larger p).
//! - 1-LP and 2-LP cofactorization via deterministic 64-bit Miller-Rabin + Brent Pollard's rho.
//! - Guaranteed exact ideal factorization via monic `f` + non-singular root check `f'(s) ≢ 0 (mod r)`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use crate::bigint::BigUint;
use crate::nfs::math::{
    BigInt, factor_u64, gauss_reduce_2d_skewed, gcd_u64, mod_inv_u64, mod_mul_u64, sieve_primes,
    split_cofactor,
};
use crate::nfs::polyselect::PolySelection;

/// Sentinel root `s` representing a projective prime ideal `(r, ∞)` for `r | a_d`.
pub const PROJ_ROOT: u64 = u64::MAX;
/// Sentinel prime `r = 0` representing the constant non-monic denominator ideal `J_0` (`a_d > 1`).
pub const ALG_J0_PRIME: u64 = 0;

/// Unique identifier for a factor-base or large-prime ideal column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IdealKey {
    /// Rational prime `r`
    Rational(u64),
    /// Side-0 algebraic prime ideal `(r, s)` in Two-Number-Field Joux-Lercier `JL(d_f, d_g)`
    Side0Alg(u64, u64),
    /// Algebraic degree-1 prime ideal `(r, s)` with `f(s) ≡ 0 (mod r)`, `f'(s) ≢ 0 (mod r)`
    Algebraic(u64, u64),
    /// Side-1 algebraic prime ideal `(field_idx, r, s)` for field `g_{field_idx}` in `MNFS-JL(d_f, d_g; V)`
    MnfsSide(u8, u64, u64),
}

/// Verified relation `(a, b)` with `gcd(|a|, b) == 1, b > 0`:
///   `|a - b*m| = prod r^e`
///   `(a - b*alpha) O_K = prod (r, s)^e`
#[derive(Clone, Debug)]
pub struct Relation {
    pub a: i64,
    pub b: u64,
    pub rat_factors: Vec<(u64, u32)>,
    pub alg_factors: Vec<(u64, u64, u32)>,
}

/// Factor bases for both rational and algebraic sides.
#[derive(Clone)]
pub struct FactorBase {
    pub rat_primes: Vec<u64>,
    pub rat_m_mod: Vec<u64>,
    pub rat_log: Vec<u8>,
    /// Precomputed 64-bit Barrett reciprocals `floor(2^64 / r)` for rational primes (shared read-only across threads)
    pub rat_recip: Vec<u64>,

    /// Non-singular algebraic ideals `(r, s, log_p)`
    pub alg_ideals: Vec<(u64, u64, u8)>,
    /// Precomputed 64-bit Barrett reciprocals `floor(2^64 / r)` for algebraic ideals (shared read-only across threads)
    pub alg_recip: Vec<u64>,
    /// Projective primes `r | a_d` for non-monic polynomials (`gcd(a_d, a_{d-1}) == 1`)
    pub alg_proj_primes: Vec<u64>,
    /// Singular `(r, s)` roots where `f(s) ≡ f'(s) ≡ 0 (mod r)` — relations hitting these are rejected!
    pub alg_singular: Vec<(u64, u64)>,

    pub b_rat: u64,
    pub b_alg: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
    pub log_scale: f64,
}

impl FactorBase {
    pub fn build(poly: &PolySelection, q: &BigUint, b_rat: u64, b_alg: u64, lp_bound: u64, max_lps: usize, log_scale: f64) -> Self {
        let q_u64 = q.to_u64();
        let max_b = b_rat.max(b_alg);
        let all_primes = sieve_primes(max_b);

        let mut rat_primes = Vec::new();
        let mut rat_m_mod = Vec::new();
        let mut rat_log = Vec::new();
        let mut alg_ideals = Vec::new();
        let mut alg_singular = Vec::new();

        for &r in &all_primes {
            // Never include q itself in the factor base
            if q_u64 == Some(r) {
                continue;
            }
            let lp = ((r as f64).log2() * log_scale).round().clamp(1.0, 250.0) as u8;
            if r <= b_rat {
                let m_mod = if poly.rat_c1 <= 1 {
                    let mut m_tmp = poly.m.clone();
                    m_tmp.div_rem_u64_in_place(r)
                } else if (poly.rat_c1 % (r as u128)) == 0 {
                    PROJ_ROOT
                } else {
                    let c0_r = poly.m.rem_u64(r);
                    let c1_inv = mod_inv_u64((poly.rat_c1 % (r as u128)) as u64, r).unwrap();
                    mod_mul_u64(c0_r, c1_inv, r)
                };
                rat_primes.push(r);
                rat_m_mod.push(m_mod);
                rat_log.push(lp);
            }
            if r <= b_alg {
                let roots = poly.f.roots_mod_prime(r);
                for s in roots {
                    if poly.f_deriv.eval_mod_u64(s, r) == 0 {
                        alg_singular.push((r, s));
                    } else {
                        alg_ideals.push((r, s, lp));
                    }
                }
            }
        }

        // Collect all prime factors of leading coeff `a_d` for non-monic projective ideals `(r, ∞)`!
        let mut alg_proj_primes = Vec::new();
        if let Some(ad) = poly.f.coeffs[poly.degree].mag.to_u64() {
            if ad > 1 {
                for (pr, _) in factor_u64(ad) {
                    if q_u64 != Some(pr) {
                        alg_proj_primes.push(pr);
                    }
                }
                alg_proj_primes.sort_unstable();
                alg_proj_primes.dedup();
            }
        }

        let rat_recip: Vec<u64> = rat_primes
            .iter()
            .map(|&r| if r > 1 { ((1u128 << 64) / (r as u128)) as u64 } else { 0 })
            .collect();
        let alg_recip: Vec<u64> = alg_ideals
            .iter()
            .map(|&(r, _, _)| if r > 1 { ((1u128 << 64) / (r as u128)) as u64 } else { 0 })
            .collect();

        Self {
            rat_primes,
            rat_m_mod,
            rat_log,
            rat_recip,
            alg_ideals,
            alg_recip,
            alg_proj_primes,
            alg_singular,
            b_rat,
            b_alg,
            lp_bound,
            max_lps,
            log_scale,
        }
    }

    pub fn total_fb_size(&self) -> usize {
        self.rat_primes.len() + self.alg_ideals.len()
    }
}

/// Sieving parameters for NFS-DL.
#[derive(Clone, Debug)]
pub struct SieveParams {
    pub b_rat: u64,
    pub b_alg: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
    pub log_scale: f64,
    /// Half-width `A` for line sieve (`a in [-A, A)`), or `I` for lattice sieve
    pub half_width: i64,
    /// `J` height for lattice sieve (0 => line sieve)
    pub lattice_j: u64,
    /// Use special-q lattice sieve instead of line sieve
    pub use_lattice: bool,
    /// Special-q range `[q_min, q_max]` when using lattice sieve (optional override)
    pub special_q_min: u64,
    pub special_q_max: u64,
    /// Required row excess over active columns after singleton pruning
    pub target_excess: usize,
    /// Multi-node strided special-q shard `(shard_idx, num_shards)` (default `(0, 1)`).
    /// E.g. `(0, 2)` and `(1, 2)` split special-qs round-robin across 2 identical machines!
    pub q_shard: (usize, usize),
    /// Optional raw relation count cap (used by `--sieve-only` multi-node workers).
    pub target_rels_cap: Option<usize>,
}

impl SieveParams {
    /// Auto-tune NFS-DL sieving parameters for a `p_bits`-bit prime `p`.
    pub fn for_bits(p_bits: usize) -> Self {
        let mut p = match p_bits {
            0..=64 => Self {
                b_rat: 600,
                b_alg: 600,
                lp_bound: 6_000,
                max_lps: 1,
                log_scale: 3.0,
                half_width: 8_192,
                lattice_j: 0,
                use_lattice: false,
                special_q_min: 0,
                special_q_max: 0,
                target_excess: 30,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            65..=90 => Self {
                b_rat: 1_500,
                b_alg: 1_500,
                lp_bound: 15_000,
                max_lps: 1,
                log_scale: 3.0,
                half_width: 65_536,
                lattice_j: 0,
                use_lattice: false,
                special_q_min: 0,
                special_q_max: 0,
                target_excess: 40,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            91..=120 => Self {
                b_rat: 3_000,
                b_alg: 3_500,
                lp_bound: 75_000,
                max_lps: 2,
                log_scale: 2.0,
                half_width: 16_384,
                lattice_j: 128,
                use_lattice: true,
                special_q_min: 3_501,
                special_q_max: 100_000,
                target_excess: 50,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            121..=150 => Self {
                b_rat: 7_000,
                b_alg: 9_000,
                lp_bound: 250_000,
                max_lps: 2,
                log_scale: 2.0,
                half_width: 16_384,
                lattice_j: 192,
                use_lattice: true,
                special_q_min: 9_001,
                special_q_max: 350_000,
                target_excess: 60,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            151..=185 => Self {
                b_rat: 10_000,
                b_alg: 12_000,
                lp_bound: 250_000,
                max_lps: 2,
                log_scale: 2.0,
                half_width: 8_192,
                lattice_j: 512,
                use_lattice: true,
                special_q_min: 12_001,
                special_q_max: 250_000,
                target_excess: 600,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            186..=205 => Self {
                b_rat: 18_000,
                b_alg: 22_000,
                lp_bound: 600_000,
                max_lps: 2,
                log_scale: 1.5,
                half_width: 8_192,
                lattice_j: 512,
                use_lattice: true,
                special_q_min: 22_001,
                special_q_max: 600_000,
                target_excess: 1_500,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            206..=225 => Self {
                b_rat: 30_000,
                b_alg: 36_000,
                lp_bound: 1_500_000,
                max_lps: 2,
                log_scale: 1.5,
                half_width: 8_192,
                lattice_j: 512,
                use_lattice: true,
                special_q_min: 36_001,
                special_q_max: 1_500_000,
                target_excess: 3_500,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            226..=245 => Self {
                b_rat: 48_000,
                b_alg: 58_000,
                lp_bound: 3_000_000,
                max_lps: 2,
                log_scale: 1.5,
                half_width: 8_192,
                lattice_j: 768,
                use_lattice: true,
                special_q_min: 58_001,
                special_q_max: 3_000_000,
                target_excess: 8_000,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            246..=265 => Self {
                b_rat: 70_000,
                b_alg: 85_000,
                lp_bound: 5_000_000,
                max_lps: 2,
                log_scale: 1.5,
                half_width: 8_192,
                lattice_j: 1024,
                use_lattice: true,
                special_q_min: 85_001,
                special_q_max: 5_000_000,
                target_excess: 12_000,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            266..=320 => Self {
                b_rat: 200_000,
                b_alg: 250_000,
                lp_bound: 64_000_000,
                max_lps: 2,
                log_scale: 1.0,
                half_width: 16_384,
                lattice_j: 2048,
                use_lattice: true,
                special_q_min: 250_001,
                special_q_max: 32_000_000,
                target_excess: 20_000,
                q_shard: (0, 1),
                target_rels_cap: None,
            },
            _ => {
                // High-bit parameter template (512..1024-bit; supports distributed --q-min/--q-max & --q-shard)
                let scale = if p_bits > 600 { 0.5 } else { 1.0 };
                Self {
                    b_rat: 1_000_000,
                    b_alg: 1_500_000,
                    lp_bound: 1u64 << 30,
                    max_lps: if p_bits >= 512 { 3 } else { 2 },
                    log_scale: scale,
                    half_width: 16_384,
                    lattice_j: 4096,
                    use_lattice: true,
                    special_q_min: 1_500_001,
                    special_q_max: 1u64 << 28,
                    target_excess: 30_000,
                    q_shard: (0, 1),
                    target_rels_cap: None,
                }
            }
        };
        p.q_shard = (0, 1);
        if let Ok(v) = std::env::var("DSARHO_TARGET_EXCESS") {
            if let Ok(ex) = v.parse::<usize>() {
                p.target_excess = ex.max(30);
            }
        }
        p
    }
}

/// Fast NEON 64-byte dual-side threshold scanner on `aarch64` (portable fallback elsewhere).
/// Appends all indices `idx in 0..len` where `rat[idx] >= r_thresh && alg[idx] >= a_thresh`.
#[inline]
pub(crate) fn scan_dual_threshold(
    rat: &[u8],
    alg: &[u8],
    r_thresh: u8,
    a_thresh: u8,
    out: &mut Vec<usize>,
) {
    let len = rat.len();
    debug_assert_eq!(len, alg.len());

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        unsafe {
            let vr = vdupq_n_u8(r_thresh);
            let va = vdupq_n_u8(a_thresh);
            let rp = rat.as_ptr();
            let ap = alg.as_ptr();
            let mut i = 0usize;
            while i + 64 <= len {
                // Alg-first early exit: algebraic norms are far larger/rarer than rational norms,
                // so ~98-99.9% of 64-byte chunks have zero algebraic hits and skip all 4 `rat` loads!
                let a0 = vld1q_u8(ap.add(i));
                let a1 = vld1q_u8(ap.add(i + 16));
                let a2 = vld1q_u8(ap.add(i + 32));
                let a3 = vld1q_u8(ap.add(i + 48));

                let ma0 = vcgeq_u8(a0, va);
                let ma1 = vcgeq_u8(a1, va);
                let ma2 = vcgeq_u8(a2, va);
                let ma3 = vcgeq_u8(a3, va);

                let any_a = vorrq_u8(vorrq_u8(ma0, ma1), vorrq_u8(ma2, ma3));
                if vmaxvq_u8(any_a) != 0 {
                    let r0 = vld1q_u8(rp.add(i));
                    let r1 = vld1q_u8(rp.add(i + 16));
                    let r2 = vld1q_u8(rp.add(i + 32));
                    let r3 = vld1q_u8(rp.add(i + 48));

                    let m0 = vandq_u8(vcgeq_u8(r0, vr), ma0);
                    let m1 = vandq_u8(vcgeq_u8(r1, vr), ma1);
                    let m2 = vandq_u8(vcgeq_u8(r2, vr), ma2);
                    let m3 = vandq_u8(vcgeq_u8(r3, vr), ma3);

                    let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
                    if vmaxvq_u8(any) != 0 {
                        for k in i..(i + 64) {
                            if *rp.add(k) >= r_thresh && *ap.add(k) >= a_thresh {
                                out.push(k);
                            }
                        }
                    }
                }
                i += 64;
            }
            while i < len {
                if *rp.add(i) >= r_thresh && *ap.add(i) >= a_thresh {
                    out.push(i);
                }
                i += 1;
            }
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..len {
            if rat[i] >= r_thresh && alg[i] >= a_thresh {
                out.push(i);
            }
        }
    }
}

/// Round 11 Breakthrough #3: 64-byte/iter NEON single-side threshold scanner for `f`-only CPU sieving!
#[inline]
pub(crate) fn scan_single_threshold_neon(buf: &[u8], thresh: u8, out: &mut Vec<usize>) {
    let len = buf.len();
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        unsafe {
            let vt = vdupq_n_u8(thresh);
            let bp = buf.as_ptr();
            let mut i = 0usize;
            while i + 64 <= len {
                let v0 = vld1q_u8(bp.add(i));
                let v1 = vld1q_u8(bp.add(i + 16));
                let v2 = vld1q_u8(bp.add(i + 32));
                let v3 = vld1q_u8(bp.add(i + 48));

                let m0 = vcgeq_u8(v0, vt);
                let m1 = vcgeq_u8(v1, vt);
                let m2 = vcgeq_u8(v2, vt);
                let m3 = vcgeq_u8(v3, vt);

                let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
                if vmaxvq_u8(any) != 0 {
                    for k in i..(i + 64) {
                        if *bp.add(k) >= thresh {
                            out.push(k);
                        }
                    }
                }
                i += 64;
            }
            while i < len {
                if *bp.add(i) >= thresh {
                    out.push(i);
                }
                i += 1;
            }
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..len {
            if buf[i] >= thresh {
                out.push(i);
            }
        }
    }
}

/// Fast modular residue of signed `a` mod `r` using single-instruction 64-bit `sdiv` when `r <= i64::MAX`.
#[inline(always)]
pub(crate) fn rem_i64_mod_u64(a: i64, r: u64) -> u64 {
    if r <= i64::MAX as u64 {
        let ri = r as i64;
        let m = a % ri;
        if m < 0 {
            (m + ri) as u64
        } else {
            m as u64
        }
    } else {
        (a as i128).rem_euclid(r as i128) as u64
    }
}

/// Fast modular multiply for factor-base primes `r < 2^32` (avoids 128-bit `__umodti3`).
#[inline(always)]
pub(crate) fn mod_mul_fb(a: u64, b: u64, r: u64) -> u64 {
    if r < (1u64 << 32) {
        (a * b) % r
    } else {
        mod_mul_u64(a, b, r)
    }
}

/// Try to verify and factor a candidate `(a, b)` into a full or 1-LP/2-LP `Relation`.
/// If `special_q = Some((qs, sq))`, divides `qs` out of the algebraic norm first.
pub fn verify_candidate(
    a: i64,
    b: u64,
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    special_q: Option<(u64, u64)>,
) -> Option<Relation> {
    if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
        return None;
    }

    // Reject if (a, b) hits any known singular root of f mod small prime
    for &(r, s) in &fb.alg_singular {
        let a_mod = rem_i64_mod_u64(a, r);
        let bs = mod_mul_fb(b % r, s, r);
        if a_mod == bs {
            return None;
        }
    }

    // 1. Rational norm: |rat_c1 * a - b * m|
    let bm = BigInt::from_biguint(poly.m.mul_u64(b));
    let ac1 = if poly.rat_c1 <= 1 {
        BigInt::from_i64(a)
    } else {
        BigInt::from_biguint(BigUint::from_u128(poly.rat_c1)).mul_i64(a)
    };
    let rat_signed = ac1.sub(&bm);
    if rat_signed.is_zero() {
        return None;
    }
    let mut rat_rem = rat_signed.mag;
    if &rat_rem >= q && rat_rem.rem(q).is_zero() {
        return None;
    }

    let mut rat_factors: Vec<(u64, u32)> = Vec::with_capacity(16);
    if let Some(mut v) = rat_rem.to_u64() {
        for idx in 0..fb.rat_primes.len() {
            if v == 1 {
                break;
            }
            let r = fb.rat_primes[idx];
            if r.saturating_mul(r) > v {
                if v <= fb.b_rat {
                    rat_factors.push((v, 1));
                    v = 1;
                }
                break;
            }
            if v % r == 0 {
                let mut e = 0u32;
                while v % r == 0 {
                    v /= r;
                    e += 1;
                }
                rat_factors.push((r, e));
            }
        }
        rat_rem = BigUint::from_u64(v);
    } else {
        for idx in 0..fb.rat_primes.len() {
            if let Some(mut v) = rat_rem.to_u64() {
                for j in idx..fb.rat_primes.len() {
                    if v == 1 {
                        break;
                    }
                    let r = fb.rat_primes[j];
                    if r.saturating_mul(r) > v {
                        if v <= fb.b_rat {
                            rat_factors.push((v, 1));
                            v = 1;
                        }
                        break;
                    }
                    if v % r == 0 {
                        let mut e = 0u32;
                        while v % r == 0 {
                            v /= r;
                            e += 1;
                        }
                        rat_factors.push((r, e));
                    }
                }
                rat_rem = BigUint::from_u64(v);
                break;
            }
            let r = fb.rat_primes[idx];
            let s_r = fb.rat_m_mod[idx];
            let hit = if s_r == PROJ_ROOT {
                b % r == 0
            } else {
                let a_mod = rem_i64_mod_u64(a, r);
                let bm_mod = mod_mul_fb(b % r, s_r, r);
                a_mod == bm_mod
            };
            if hit {
                let mut e = 0u32;
                while rat_rem.rem_u64(r) == 0 {
                    rat_rem.div_rem_u64_in_place(r);
                    e += 1;
                }
                if e > 0 {
                    rat_factors.push((r, e));
                }
            }
        }
    }

    let rat_lps = split_cofactor(&rat_rem, fb.lp_bound, fb.max_lps)?;
    for (lp, e) in rat_lps {
        if q.to_u64() == Some(lp) {
            return None;
        }
        rat_factors.push((lp, e));
    }

    // 2. Algebraic norm: |F(a, b)|
    let alg_signed = poly.f.eval_homogeneous(a, b);
    if alg_signed.is_zero() {
        return None;
    }
    let mut alg_rem = alg_signed.mag;
    if &alg_rem >= q && alg_rem.rem(q).is_zero() {
        return None;
    }

    let mut alg_factors: Vec<(u64, u64, u32)> = Vec::with_capacity(16);

    // Divide out special-q first if lattice sieving
    if let Some((qs, sq)) = special_q {
        let mut e = 0u32;
        while alg_rem.rem_u64(qs) == 0 {
            alg_rem.div_rem_u64_in_place(qs);
            e += 1;
        }
        if e > 0 {
            alg_factors.push((qs, sq, e));
        }
    }

    // For non-monic f(x), strip projective prime ideals `(r, ∞)` whenever `r | a_d` and `r | b`!
    for &pr in &fb.alg_proj_primes {
        if b % pr == 0 {
            let mut e = 0u32;
            while alg_rem.rem_u64(pr) == 0 {
                alg_rem.div_rem_u64_in_place(pr);
                e += 1;
            }
            if e > 0 {
                alg_factors.push((pr, PROJ_ROOT, e));
            }
        }
    }

    // Trial divide by algebraic factor base, switching to ultra-fast u64 path as soon as alg_rem < 2^64!
    let mut alg_idx = 0usize;
    while alg_idx < fb.alg_ideals.len() {
        if let Some(mut v) = alg_rem.to_u64() {
            while alg_idx < fb.alg_ideals.len() {
                if v == 1 {
                    break;
                }
                let (r, s, _) = fb.alg_ideals[alg_idx];
                alg_idx += 1;
                if r.saturating_mul(r) > v {
                    break;
                }
                if v % r != 0 {
                    continue;
                }
                let a_mod = rem_i64_mod_u64(a, r);
                let bs = mod_mul_fb(b % r, s, r);
                if a_mod == bs {
                    let mut e = 0u32;
                    while v % r == 0 {
                        v /= r;
                        e += 1;
                    }
                    alg_factors.push((r, s, e));
                }
            }
            alg_rem = BigUint::from_u64(v);
            break;
        }
        let (r, s, _) = fb.alg_ideals[alg_idx];
        alg_idx += 1;
        let a_mod = rem_i64_mod_u64(a, r);
        let bs = mod_mul_fb(b % r, s, r);
        if a_mod == bs {
            let mut e = 0u32;
            while alg_rem.rem_u64(r) == 0 {
                alg_rem.div_rem_u64_in_place(r);
                e += 1;
            }
            if e > 0 {
                alg_factors.push((r, s, e));
            }
        }
    }

    let alg_lps = split_cofactor(&alg_rem, fb.lp_bound, fb.max_lps)?;
    for (lp, e) in alg_lps {
        if q.to_u64() == Some(lp) {
            return None;
        }
        // Monic f and gcd(|a|, b) == 1 guarantees lp does not divide b!
        let b_inv = mod_inv_u64(b % lp, lp)?;
        let s = mod_mul_u64(rem_i64_mod_u64(a, lp), b_inv, lp);
        // Crucial exactness check: root must be non-singular (f'(s) != 0 mod lp)!
        if poly.f.eval_mod_u64(s, lp) != 0 || poly.f_deriv.eval_mod_u64(s, lp) == 0 {
            return None;
        }
        // Avoid duplicating special_q if lp == qs
        if let Some(entry) = alg_factors.iter_mut().find(|x| x.0 == lp && x.1 == s) {
            entry.2 += e;
        } else {
            alg_factors.push((lp, s, e));
        }
    }

    // Constant denominator ideal `J_0` whenever algebraic `a_d > 1` OR rational `rat_c1 > 1`
    if !fb.alg_proj_primes.is_empty() || poly.rat_c1 > 1 {
        alg_factors.push((ALG_J0_PRIME, PROJ_ROOT, 1));
    }

    Some(Relation {
        a,
        b,
        rat_factors,
        alg_factors,
    })
}

/// Fast estimate of effective excess `(surviving_rows - surviving_cols)` after iterative singleton pruning.
/// Used during sieving to know the EXACT moment we have enough independent relations to stop!
pub fn estimate_pruned_excess(relations: &[Relation], num_schirokauer: usize) -> (usize, usize) {
    if relations.is_empty() {
        return (0, 0);
    }
    let mut id_map: HashMap<IdealKey, usize> = HashMap::with_capacity(relations.len() * 2);
    let mut rows: Vec<Vec<usize>> = Vec::with_capacity(relations.len());
    let mut col_deg: Vec<usize> = Vec::new();

    for rel in relations {
        let mut cols = Vec::with_capacity(rel.rat_factors.len() + rel.alg_factors.len());
        for &(r, _) in &rel.rat_factors {
            let key = IdealKey::Rational(r);
            let cid = *id_map.entry(key).or_insert_with(|| {
                let id = col_deg.len();
                col_deg.push(0);
                id
            });
            cols.push(cid);
        }
        for &(r, s, _) in &rel.alg_factors {
            let key = IdealKey::Algebraic(r, s);
            let cid = *id_map.entry(key).or_insert_with(|| {
                let id = col_deg.len();
                col_deg.push(0);
                id
            });
            cols.push(cid);
        }
        cols.sort_unstable();
        cols.dedup();
        for &c in &cols {
            col_deg[c] += 1;
        }
        rows.push(cols);
    }

    let mut active_rows = vec![true; rows.len()];
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); col_deg.len()];
    for (ri, cols) in rows.iter().enumerate() {
        for &c in cols {
            col_rows[c].push(ri);
        }
    }

    // Queue all singleton columns (degree == 1) and prune cascade!
    let mut stack: Vec<usize> = (0..col_deg.len()).filter(|&c| col_deg[c] == 1).collect();
    while let Some(c) = stack.pop() {
        if col_deg[c] != 1 {
            continue;
        }
        if let Some(&ri) = col_rows[c].iter().find(|&&r| active_rows[r]) {
            active_rows[ri] = false;
            for &oc in &rows[ri] {
                col_deg[oc] = col_deg[oc].saturating_sub(1);
                if col_deg[oc] == 1 {
                    stack.push(oc);
                }
            }
        }
    }

    let surv_rows = active_rows.iter().filter(|&&x| x).count();
    let surv_cols = col_deg.iter().filter(|&&d| d > 0).count() + num_schirokauer;
    (surv_rows, surv_cols)
}

/// Incremental singleton-pruning excess estimator: appends newly discovered relations in O(wt)
/// without rebuilding the `HashMap` or adjacency lists on every check (`15x` faster pruning checks!).
pub struct PruneTracker {
    id_map: HashMap<IdealKey, u32>,
    rows: Vec<Vec<u32>>,
    col_rows: Vec<Vec<u32>>,
    base_col_deg: Vec<u32>,
}

impl PruneTracker {
    pub fn new() -> Self {
        Self {
            id_map: HashMap::with_capacity(65_536),
            rows: Vec::with_capacity(65_536),
            col_rows: Vec::with_capacity(65_536),
            base_col_deg: Vec::with_capacity(65_536),
        }
    }

    pub fn push(&mut self, rel: &Relation) {
        let ri = self.rows.len() as u32;
        let mut cols = Vec::with_capacity(rel.rat_factors.len() + rel.alg_factors.len());
        for &(r, _) in &rel.rat_factors {
            let key = IdealKey::Rational(r);
            let cid = *self.id_map.entry(key).or_insert_with(|| {
                let id = self.base_col_deg.len() as u32;
                self.base_col_deg.push(0);
                self.col_rows.push(Vec::new());
                id
            });
            cols.push(cid);
        }
        for &(r, s, _) in &rel.alg_factors {
            let key = IdealKey::Algebraic(r, s);
            let cid = *self.id_map.entry(key).or_insert_with(|| {
                let id = self.base_col_deg.len() as u32;
                self.base_col_deg.push(0);
                self.col_rows.push(Vec::new());
                id
            });
            cols.push(cid);
        }
        cols.sort_unstable();
        cols.dedup();
        for &c in &cols {
            let cu = c as usize;
            self.base_col_deg[cu] += 1;
            self.col_rows[cu].push(ri);
        }
        self.rows.push(cols);
    }

    pub fn estimate_excess(&self, num_schirokauer: usize) -> (usize, usize) {
        if self.rows.is_empty() {
            return (0, 0);
        }
        let mut col_deg = self.base_col_deg.clone();
        let mut active_rows = vec![true; self.rows.len()];
        let mut stack: Vec<usize> = (0..col_deg.len())
            .filter(|&c| col_deg[c] == 1)
            .collect();
        while let Some(c) = stack.pop() {
            if col_deg[c] != 1 {
                continue;
            }
            if let Some(&ri_u32) = self.col_rows[c].iter().find(|&&r| active_rows[r as usize]) {
                let ri = ri_u32 as usize;
                active_rows[ri] = false;
                for &oc_u32 in &self.rows[ri] {
                    let oc = oc_u32 as usize;
                    col_deg[oc] = col_deg[oc].saturating_sub(1);
                    if col_deg[oc] == 1 {
                        stack.push(oc);
                    }
                }
            }
        }
        let surv_rows = active_rows.iter().filter(|&&x| x).count();
        let surv_cols = col_deg.iter().filter(|&&d| d > 0).count() + num_schirokauer;
        (surv_rows, surv_cols)
    }
}

/// Compute log threshold for a norm value with allowance for `max_lps` large primes.
#[inline]
fn norm_threshold(log2_norm: f64, lp_bound: u64, max_lps: usize, log_scale: f64, fudge_bits: f64) -> u8 {
    let lp_bits = (lp_bound as f64).log2() * (max_lps as f64);
    let target_bits = (log2_norm - lp_bits - fudge_bits).max(1.0);
    (target_bits * log_scale).floor().clamp(1.0, 245.0) as u8
}

const SEG_LEN: usize = 32_768;

/// Run parallel cache-tiled NEON sieving (Line Sieve OR Special-q Lattice Sieve) until
/// pruned relation excess exceeds `params.target_excess`.
pub fn collect_relations(
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    params: &SieveParams,
    threads: usize,
    verbose: bool,
) -> Vec<Relation> {
    if params.use_lattice {
        #[cfg(target_os = "macos")]
        if fb.total_fb_size() >= 600 && crate::metal::is_gpu_enabled() {
            match crate::metal::sieve_gpu::collect_relations_lattice_gpu(
                poly, fb, q, params, threads, verbose,
            ) {
                Ok(rels) => return rels,
                Err(e) => {
                    if verbose {
                        eprintln!("[nfs-sieve] Metal GPU unavailable ({}), using CPU/NEON lattice sieve", e);
                    }
                }
            }
        }
        collect_relations_lattice(poly, fb, q, params, threads, verbose)
    } else {
        collect_relations_line(poly, fb, q, params, threads, verbose)
    }
}

/// Multi-threaded cache-tiled Line Sieve over `b = 1, 2, 3, ...`, `a in [-A, A)`.
fn collect_relations_line(
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    params: &SieveParams,
    threads: usize,
    verbose: bool,
) -> Vec<Relation> {
    let start = Instant::now();
    // Respect polynomial skewness so high-skewness polynomials (e.g. deg-2) sieve wide `a` with small `b`!
    let skew_w = ((poly.skewness * 8.0) as i64).clamp(1024, 1_048_576);
    let half_w = params.half_width.max(skew_w);
    let num_schir = poly.degree - 1;
    let fudge_bits = 4.0f64;

    let stop = Arc::new(AtomicBool::new(false));
    let next_b = Arc::new(AtomicU64::new(1));
    let cand_tested = Arc::new(AtomicU64::new(0));
    let raw_count = Arc::new(AtomicUsize::new(0));
    let collected = Arc::new(Mutex::new((Vec::<Relation>::new(), HashSet::<(i64, u64)>::new())));

    let min_raw_before_check = (fb.total_fb_size() / 2).max(150);

    thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let stop = Arc::clone(&stop);
            let next_b = Arc::clone(&next_b);
            let cand_tested = Arc::clone(&cand_tested);
            let raw_count = Arc::clone(&raw_count);
            let collected = Arc::clone(&collected);

            s.spawn(move || {
                let mut rat_sieve = vec![0u8; SEG_LEN];
                let mut alg_sieve = vec![0u8; SEG_LEN];
                let mut hits = Vec::with_capacity(256);
                let mut local_rels = Vec::with_capacity(64);
                let mut local_cands = 0u64;

                while !stop.load(Ordering::Relaxed) {
                    let b_start = next_b.fetch_add(16, Ordering::Relaxed);
                    let b_end = b_start + 16;

                    for b in b_start..b_end {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let bm_f = poly.m.to_f64() * (b as f64);
                        let c1_f = (poly.rat_c1.max(1)) as f64;

                        let mut seg_start = -half_w;
                        while seg_start < half_w {
                            let seg_len = ((half_w - seg_start) as usize).min(SEG_LEN);
                            let seg_mid = seg_start + (seg_len as i64) / 2;
                            let rat_mid = ((seg_mid as f64) * c1_f - bm_f).abs().max(2.0);
                            let alg_mid = poly.f.eval_homogeneous(seg_mid, b).mag.to_f64().max(2.0);
                            let r_thresh = norm_threshold(rat_mid.log2(), fb.lp_bound, fb.max_lps, fb.log_scale, fudge_bits);
                            let a_thresh = norm_threshold(alg_mid.log2(), fb.lp_bound, fb.max_lps, fb.log_scale, fudge_bits);

                            rat_sieve[..seg_len].fill(0);
                            alg_sieve[..seg_len].fill(0);

                            // Sieve rational primes into L1-resident rat_sieve
                            for idx in 0..fb.rat_primes.len() {
                                let r = fb.rat_primes[idx];
                                let lp = fb.rat_log[idx];
                                let s_r = fb.rat_m_mod[idx];
                                if s_r == PROJ_ROOT {
                                    if b % r == 0 {
                                        for byte in &mut rat_sieve[..seg_len] {
                                            *byte = byte.wrapping_add(lp);
                                        }
                                    }
                                    continue;
                                }
                                let root = mod_mul_fb(b % r, s_r, r);
                                let start_mod = rem_i64_mod_u64(seg_start, r);
                                let mut pos = if root >= start_mod {
                                    (root - start_mod) as usize
                                } else {
                                    (r - (start_mod - root)) as usize
                                };
                                let step = r as usize;
                                while pos + 3 * step < seg_len {
                                    rat_sieve[pos] = rat_sieve[pos].wrapping_add(lp);
                                    rat_sieve[pos + step] = rat_sieve[pos + step].wrapping_add(lp);
                                    rat_sieve[pos + 2 * step] = rat_sieve[pos + 2 * step].wrapping_add(lp);
                                    rat_sieve[pos + 3 * step] = rat_sieve[pos + 3 * step].wrapping_add(lp);
                                    pos += 4 * step;
                                }
                                while pos < seg_len {
                                    rat_sieve[pos] = rat_sieve[pos].wrapping_add(lp);
                                    pos += step;
                                }
                            }

                            // Sieve algebraic ideals into L1-resident alg_sieve
                            for &(r, s, lp) in &fb.alg_ideals {
                                let root = mod_mul_fb(b % r, s, r);
                                let start_mod = rem_i64_mod_u64(seg_start, r);
                                let mut pos = if root >= start_mod {
                                    (root - start_mod) as usize
                                } else {
                                    (r - (start_mod - root)) as usize
                                };
                                let step = r as usize;
                                while pos + 3 * step < seg_len {
                                    alg_sieve[pos] = alg_sieve[pos].wrapping_add(lp);
                                    alg_sieve[pos + step] = alg_sieve[pos + step].wrapping_add(lp);
                                    alg_sieve[pos + 2 * step] = alg_sieve[pos + 2 * step].wrapping_add(lp);
                                    alg_sieve[pos + 3 * step] = alg_sieve[pos + 3 * step].wrapping_add(lp);
                                    pos += 4 * step;
                                }
                                while pos < seg_len {
                                    alg_sieve[pos] = alg_sieve[pos].wrapping_add(lp);
                                    pos += step;
                                }
                            }

                            // NEON 64-byte dual-side threshold scan
                            hits.clear();
                            scan_dual_threshold(
                                &rat_sieve[..seg_len],
                                &alg_sieve[..seg_len],
                                r_thresh,
                                a_thresh,
                                &mut hits,
                            );

                            for &pos in &hits {
                                local_cands += 1;
                                let a = seg_start + (pos as i64);
                                if let Some(rel) = verify_candidate(a, b, poly, fb, q, None) {
                                    local_rels.push(rel);
                                }
                            }
                            seg_start += seg_len as i64;
                        }
                    }

                    cand_tested.fetch_add(local_cands, Ordering::Relaxed);
                    local_cands = 0;

                    if !local_rels.is_empty() {
                        let mut guard = collected.lock().unwrap();
                        let (ref mut rels, ref mut seen) = *guard;
                        let prev_len = rels.len();
                        for rel in local_rels.drain(..) {
                            if seen.insert((rel.a, rel.b)) {
                                rels.push(rel);
                            }
                        }
                        let new_len = rels.len();
                        raw_count.store(new_len, Ordering::Relaxed);

                        // Periodically check exact pruned excess to stop right on target!
                        let check_step = (fb.total_fb_size() / 8).max(60);
                        if new_len >= min_raw_before_check
                            && (new_len / check_step > prev_len / check_step)
                        {
                            let (sr, sc) = estimate_pruned_excess(rels, num_schir);
                            if verbose {
                                let dt = start.elapsed().as_secs_f64().max(1e-3);
                                eprintln!(
                                    "[nfs-sieve] {:5.1}s | b={:<6} | raw rels: {:<6} | pruned: {:>5} rows / {:>5} cols (excess {:+}) | {:.0} rels/s",
                                    dt,
                                    next_b.load(Ordering::Relaxed),
                                    new_len,
                                    sr,
                                    sc,
                                    (sr as isize) - (sc as isize),
                                    (new_len as f64) / dt,
                                );
                            }
                            if let Some(cap) = params.target_rels_cap {
                                if new_len >= cap {
                                    stop.store(true, Ordering::Release);
                                }
                            } else if sr >= sc + params.target_excess {
                                stop.store(true, Ordering::Release);
                            }
                        }
                    }
                }
            });
        }
    });

    let mut guard = collected.lock().unwrap();
    let rels = std::mem::take(&mut guard.0);
    if verbose {
        eprintln!(
            "[nfs-sieve] line sieve done in {:.2}s: {} unique relations ({} candidates checked)",
            start.elapsed().as_secs_f64(),
            rels.len(),
            cand_tested.load(Ordering::Relaxed),
        );
    }
    rels
}

/// Compact 16-byte lattice prime entry for zero-division incremental row stepping.
#[derive(Clone, Copy)]
pub(crate) struct LatPrime {
    pub r: u32,
    pub root_ij: u32,
    pub cur_pos: u32,
    pub seg_pos: u32,
    pub lp: u8,
}

/// ARM64 NEON 16-byte vector pattern blit for small power-of-2 lattice primes (`step in {2, 4, 8, 16}`).
/// Adds `lp` at every `pos + k * step < seg_len` using 4x-unrolled `vaddq_u8` vector loads/stores,
/// returning exact final `p >= seg_len`!
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sieve_lat_pow2_neon(ptr: *mut u8, seg_len: usize, pos: usize, step: usize, lp: u8) -> usize {
    use core::arch::aarch64::{vaddq_u8, vld1q_u8, vst1q_u8};
    if pos >= seg_len {
        return pos;
    }
    let mut pat = [0u8; 16];
    let mut k = pos;
    while k < 16 {
        pat[k] = lp;
        k += step;
    }
    let vpat = unsafe { vld1q_u8(pat.as_ptr()) };
    let mut i = 0usize;
    while i + 64 <= seg_len {
        unsafe {
            let p0 = ptr.add(i);
            let p1 = p0.add(16);
            let p2 = p0.add(32);
            let p3 = p0.add(48);
            vst1q_u8(p0, vaddq_u8(vld1q_u8(p0), vpat));
            vst1q_u8(p1, vaddq_u8(vld1q_u8(p1), vpat));
            vst1q_u8(p2, vaddq_u8(vld1q_u8(p2), vpat));
            vst1q_u8(p3, vaddq_u8(vld1q_u8(p3), vpat));
        }
        i += 64;
    }
    while i + 16 <= seg_len {
        unsafe {
            let p0 = ptr.add(i);
            vst1q_u8(p0, vaddq_u8(vld1q_u8(p0), vpat));
        }
        i += 16;
    }
    let mut p = i + pos;
    while p < seg_len {
        unsafe {
            let dst = ptr.add(p);
            *dst = (*dst).wrapping_add(lp);
        }
        p += step;
    }
    p
}

/// Sieve a list of `LatPrime`s into `buf` (single-segment fast path: advances `cur_pos` directly).
#[inline]
pub(crate) fn sieve_lat_single_seg(buf: &mut [u8], primes: &mut [LatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut start_idx = 0usize;
    #[cfg(target_arch = "aarch64")]
    if seg_len >= 64 {
        while start_idx < primes.len() && primes[start_idx].r <= 16 {
            let entry = &mut primes[start_idx];
            let step = entry.r as usize;
            let pos = entry.cur_pos as usize;
            if step >= 2 && (step & (step - 1)) == 0 && pos < step {
                unsafe {
                    let _ = sieve_lat_pow2_neon(ptr, seg_len, pos, step, entry.lp);
                }
                let next = entry.cur_pos + entry.root_ij;
                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
            } else {
                let mut p = pos;
                let lp = entry.lp;
                let step4 = step << 2;
                while p + 3 * step < seg_len {
                    unsafe {
                        let p0 = ptr.add(p);
                        let p1 = p0.add(step);
                        let p2 = p1.add(step);
                        let p3 = p2.add(step);
                        *p0 = (*p0).wrapping_add(lp);
                        *p1 = (*p1).wrapping_add(lp);
                        *p2 = (*p2).wrapping_add(lp);
                        *p3 = (*p3).wrapping_add(lp);
                    }
                    p += step4;
                }
                while p < seg_len {
                    unsafe {
                        let q = ptr.add(p);
                        *q = (*q).wrapping_add(lp);
                    }
                    p += step;
                }
                let next = entry.cur_pos + entry.root_ij;
                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
            }
            start_idx += 1;
        }
    }
    for entry in primes[start_idx..].iter_mut() {
        let mut pos = entry.cur_pos as usize;
        let step = entry.r as usize;
        let lp = entry.lp;
        let step4 = step << 2;
        while pos + 3 * step < seg_len {
            unsafe {
                let p0 = ptr.add(pos);
                let p1 = p0.add(step);
                let p2 = p1.add(step);
                let p3 = p2.add(step);
                *p0 = (*p0).wrapping_add(lp);
                *p1 = (*p1).wrapping_add(lp);
                *p2 = (*p2).wrapping_add(lp);
                *p3 = (*p3).wrapping_add(lp);
            }
            pos += step4;
        }
        while pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(lp);
            }
            pos += step;
        }
        let next = entry.cur_pos + entry.root_ij;
        entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
    }
}

/// Sieve a list of `LatPrime`s into one segment of a multi-segment row (updates `seg_pos` for next segment).
#[inline]
pub(crate) fn sieve_lat_multi_seg(buf: &mut [u8], primes: &mut [LatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut start_idx = 0usize;
    #[cfg(target_arch = "aarch64")]
    if seg_len >= 64 {
        while start_idx < primes.len() && primes[start_idx].r <= 16 {
            let entry = &mut primes[start_idx];
            let step = entry.r as usize;
            let pos = entry.seg_pos as usize;
            if step >= 2 && (step & (step - 1)) == 0 && pos < step {
                let end_pos = unsafe { sieve_lat_pow2_neon(ptr, seg_len, pos, step, entry.lp) };
                entry.seg_pos = (end_pos - seg_len) as u32;
            } else {
                let mut p = pos;
                let lp = entry.lp;
                let step4 = step << 2;
                while p + 3 * step < seg_len {
                    unsafe {
                        let p0 = ptr.add(p);
                        let p1 = p0.add(step);
                        let p2 = p1.add(step);
                        let p3 = p2.add(step);
                        *p0 = (*p0).wrapping_add(lp);
                        *p1 = (*p1).wrapping_add(lp);
                        *p2 = (*p2).wrapping_add(lp);
                        *p3 = (*p3).wrapping_add(lp);
                    }
                    p += step4;
                }
                while p < seg_len {
                    unsafe {
                        let q = ptr.add(p);
                        *q = (*q).wrapping_add(lp);
                    }
                    p += step;
                }
                entry.seg_pos = (p - seg_len) as u32;
            }
            start_idx += 1;
        }
    }
    for entry in primes[start_idx..].iter_mut() {
        let mut pos = entry.seg_pos as usize;
        let step = entry.r as usize;
        let lp = entry.lp;
        let step4 = step << 2;
        while pos + 3 * step < seg_len {
            unsafe {
                let p0 = ptr.add(pos);
                let p1 = p0.add(step);
                let p2 = p1.add(step);
                let p3 = p2.add(step);
                *p0 = (*p0).wrapping_add(lp);
                *p1 = (*p1).wrapping_add(lp);
                *p2 = (*p2).wrapping_add(lp);
                *p3 = (*p3).wrapping_add(lp);
            }
            pos += step4;
        }
        while pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(lp);
            }
            pos += step;
        }
        entry.seg_pos = (pos - seg_len) as u32;
    }
}

/// Multi-threaded cache-tiled Special-q Lattice Siever!
/// Each worker pops a special-q algebraic ideal `(qs, sq)`, Gauss-reduces its 2D lattice,
/// maps factor bases into the `(i, j)` lattice, and NEON-sieves in 32 KB L1-cache chunks
/// with zero per-row modular divisions.
fn collect_relations_lattice(
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    params: &SieveParams,
    threads: usize,
    verbose: bool,
) -> Vec<Relation> {
    let start = Instant::now();
    let q_u64 = q.to_u64();
    let half_i = params.half_width.max(1024);
    let max_j = params.lattice_j.max(64);
    let num_schir = poly.degree - 1;
    let fudge_bits = 5.0f64;
    let total_w = (2 * half_i) as usize;
    let single_seg = total_w <= SEG_LEN;

    // Build queue of special-q algebraic ideals (qs, sq) in [special_q_min, special_q_max]
    let q_min = params.special_q_min.max(fb.b_alg + 1);
    let q_max = params.special_q_max.max(q_min + 100_000);
    let primes_up = sieve_primes(q_max);
    let mut special_qs: Vec<(u64, u64)> = Vec::new();
    let (shard_idx, shard_total) = params.q_shard;
    let shard_total = shard_total.max(1);
    let shard_idx = shard_idx % shard_total;
    let mut sq_counter = 0usize;
    for &qs in &primes_up {
        if qs < q_min || q_u64 == Some(qs) {
            continue;
        }
        for sq in poly.f.roots_mod_prime(qs) {
            if poly.f_deriv.eval_mod_u64(sq, qs) != 0 {
                if sq_counter % shard_total == shard_idx {
                    special_qs.push((qs, sq));
                }
                sq_counter += 1;
            }
        }
    }

    if verbose {
        eprintln!(
            "[nfs-sieve] lattice sieve: {} special-q ideals in [{}, {}], I={}, J={}",
            special_qs.len(),
            q_min,
            q_max,
            half_i,
            max_j
        );
    }

    let stop = Arc::new(AtomicBool::new(false));
    let next_q_idx = Arc::new(AtomicUsize::new(0));
    let cand_tested = Arc::new(AtomicU64::new(0));
    let collected = Arc::new(Mutex::new((Vec::<Relation>::new(), HashSet::<(i64, u64)>::new())));
    let min_raw_before_check = (fb.total_fb_size() / 2).max(200);

    thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let stop = Arc::clone(&stop);
            let next_q_idx = Arc::clone(&next_q_idx);
            let cand_tested = Arc::clone(&cand_tested);
            let collected = Arc::clone(&collected);
            let special_qs = &special_qs;

            s.spawn(move || {
                let buf_len = if single_seg { total_w } else { SEG_LEN };
                let mut rat_sieve = vec![0u8; buf_len];
                let mut alg_sieve = vec![0u8; buf_len];
                let mut hits = Vec::with_capacity(256);
                let mut local_rels = Vec::with_capacity(64);
                let mut rat_lat: Vec<LatPrime> = Vec::with_capacity(fb.rat_primes.len());
                let mut alg_lat: Vec<LatPrime> = Vec::with_capacity(fb.alg_ideals.len());
                let half_u = half_i as u64;

                while !stop.load(Ordering::Relaxed) {
                    let q_idx = next_q_idx.fetch_add(1, Ordering::Relaxed);
                    if q_idx >= special_qs.len() {
                        break;
                    }
                    let (qs, sq) = special_qs[q_idx];
                    let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, poly.skewness);

                    // Transform rational & algebraic factor bases into the (i, j) lattice:
                    // i * (u0 - s*u1) + j * (v0 - s*v1) ≡ 0 (mod r)  =>  i ≡ j * root_ij (mod r)
                    // At j = 1, pos = i + half_i ≡ root_ij + half_i (mod r).
                    rat_lat.clear();
                    for idx in 0..fb.rat_primes.len() {
                        let r = fb.rat_primes[idx];
                        let s = fb.rat_m_mod[idx];
                        let (cu, cv) = if s == PROJ_ROOT {
                            (rem_i64_mod_u64(u1, r), rem_i64_mod_u64(v1, r))
                        } else {
                            (
                                (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r,
                                (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r,
                            )
                        };
                        if let Some(cu_inv) = mod_inv_u64(cu, r) {
                            let neg_cv = if cv == 0 { 0 } else { r - cv };
                            let root_ij = mod_mul_fb(neg_cv, cu_inv, r);
                            let cur_pos = (root_ij + (half_u % r)) % r;
                            rat_lat.push(LatPrime {
                                r: r as u32,
                                root_ij: root_ij as u32,
                                cur_pos: cur_pos as u32,
                                seg_pos: 0,
                                lp: fb.rat_log[idx],
                            });
                        }
                    }

                    alg_lat.clear();
                    for &(r, s, lp) in &fb.alg_ideals {
                        let cu = (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r;
                        if let Some(cu_inv) = mod_inv_u64(cu, r) {
                            let cv = (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r;
                            let neg_cv = if cv == 0 { 0 } else { r - cv };
                            let root_ij = mod_mul_fb(neg_cv, cu_inv, r);
                            let cur_pos = (root_ij + (half_u % r)) % r;
                            alg_lat.push(LatPrime {
                                r: r as u32,
                                root_ij: root_ij as u32,
                                cur_pos: cur_pos as u32,
                                seg_pos: 0,
                                lp,
                            });
                        }
                    }

                    let qs_log2 = (qs as f64).log2();
                    let mut local_cands = 0u64;
                    let win_len = (buf_len / 8).max(64) & !63;

                    let eval_norms_f64 = |i_sample: i64, j: u64| -> (f64, f64) {
                        let a128 = (i_sample as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                        let b128 = (i_sample as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                        let (sa, sb) = if b128 < 0 {
                            (
                                (-a128).clamp(i64::MIN as i128, i64::MAX as i128) as i64,
                                (-b128).min(u64::MAX as i128) as u64,
                            )
                        } else {
                            (
                                a128.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
                                b128.min(u64::MAX as i128) as u64,
                            )
                        };
                        let sb = sb.max(1);
                        let rat_est = BigInt::from_biguint(BigUint::from_u128(poly.rat_c1.max(1)))
                            .mul_i64(sa)
                            .sub(&BigInt::from_biguint(poly.m.mul_u64(sb)))
                            .mag
                            .to_f64()
                            .max(2.0);
                        let alg_est = poly
                            .f
                            .eval_homogeneous(sa, sb)
                            .mag
                            .to_f64()
                            .max(2.0);
                        (rat_est, alg_est)
                    };

                    for j in 1..=max_j {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }

                        if single_seg {
                            rat_sieve.fill(0);
                            alg_sieve.fill(0);
                            sieve_lat_single_seg(&mut rat_sieve, &mut rat_lat);
                            sieve_lat_single_seg(&mut alg_sieve, &mut alg_lat);

                            // Scan in 8 NEON-aligned sub-windows with local norm estimates so small-norm
                            // regions near i=0 or near real roots of f are never over-thresholded!
                            let mut w0 = 0usize;
                            while w0 < buf_len {
                                let w1 = (w0 + win_len).min(buf_len);
                                let i_mid = -half_i + ((w0 + w1) / 2) as i64;
                                let (rat_est, alg_est) = eval_norms_f64(i_mid, j);
                                let r_thresh = norm_threshold(
                                    rat_est.log2(),
                                    fb.lp_bound,
                                    fb.max_lps,
                                    fb.log_scale,
                                    fudge_bits,
                                );
                                let a_thresh = norm_threshold(
                                    (alg_est.log2() - qs_log2).max(1.0),
                                    fb.lp_bound,
                                    fb.max_lps,
                                    fb.log_scale,
                                    fudge_bits,
                                );

                                hits.clear();
                                scan_dual_threshold(
                                    &rat_sieve[w0..w1],
                                    &alg_sieve[w0..w1],
                                    r_thresh,
                                    a_thresh,
                                    &mut hits,
                                );

                                for &rel_pos in &hits {
                                    let i_val = -half_i + ((w0 + rel_pos) as i64);
                                    if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                                        continue;
                                    }
                                    local_cands += 1;
                                    let mut a = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                                    let mut b = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                                    if b == 0 {
                                        continue;
                                    }
                                    if b < 0 {
                                        a = -a;
                                        b = -b;
                                    }
                                    if a < i64::MIN as i128 || a > i64::MAX as i128 || b > u64::MAX as i128 {
                                        continue;
                                    }
                                    if let Some(rel) =
                                        verify_candidate(a as i64, b as u64, poly, fb, q, Some((qs, sq)))
                                    {
                                        local_rels.push(rel);
                                    }
                                }
                                w0 = w1;
                            }
                        } else {
                            // Initialize seg_pos from cur_pos and step cur_pos for j+1
                            for entry in &mut rat_lat {
                                entry.seg_pos = entry.cur_pos;
                                let next = entry.cur_pos + entry.root_ij;
                                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
                            }
                            for entry in &mut alg_lat {
                                entry.seg_pos = entry.cur_pos;
                                let next = entry.cur_pos + entry.root_ij;
                                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
                            }

                            let mut seg_start = -half_i;
                            while seg_start < half_i {
                                let seg_len = ((half_i - seg_start) as usize).min(SEG_LEN);
                                let (rat_est, alg_est) = eval_norms_f64(seg_start + (seg_len as i64) / 2, j);
                                let r_thresh = norm_threshold(
                                    rat_est.log2(),
                                    fb.lp_bound,
                                    fb.max_lps,
                                    fb.log_scale,
                                    fudge_bits,
                                );
                                let a_thresh = norm_threshold(
                                    (alg_est.log2() - qs_log2).max(1.0),
                                    fb.lp_bound,
                                    fb.max_lps,
                                    fb.log_scale,
                                    fudge_bits,
                                );
                                rat_sieve[..seg_len].fill(0);
                                alg_sieve[..seg_len].fill(0);
                                sieve_lat_multi_seg(&mut rat_sieve[..seg_len], &mut rat_lat);
                                sieve_lat_multi_seg(&mut alg_sieve[..seg_len], &mut alg_lat);

                                hits.clear();
                                scan_dual_threshold(
                                    &rat_sieve[..seg_len],
                                    &alg_sieve[..seg_len],
                                    r_thresh,
                                    a_thresh,
                                    &mut hits,
                                );

                                for &pos in &hits {
                                    let i_val = seg_start + (pos as i64);
                                    if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                                        continue;
                                    }
                                    local_cands += 1;
                                    let mut a = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                                    let mut b = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                                    if b == 0 {
                                        continue;
                                    }
                                    if b < 0 {
                                        a = -a;
                                        b = -b;
                                    }
                                    if a < i64::MIN as i128 || a > i64::MAX as i128 || b > u64::MAX as i128 {
                                        continue;
                                    }
                                    if let Some(rel) =
                                        verify_candidate(a as i64, b as u64, poly, fb, q, Some((qs, sq)))
                                    {
                                        local_rels.push(rel);
                                    }
                                }
                                seg_start += seg_len as i64;
                            }
                        }
                    }

                    cand_tested.fetch_add(local_cands, Ordering::Relaxed);
                    if !local_rels.is_empty() {
                        let mut guard = collected.lock().unwrap();
                        let (ref mut rels, ref mut seen) = *guard;
                        let prev_len = rels.len();
                        for rel in local_rels.drain(..) {
                            if seen.insert((rel.a, rel.b)) {
                                rels.push(rel);
                            }
                        }
                        let new_len = rels.len();
                        let check_step = (fb.total_fb_size() / 4).max(200);
                        if new_len >= min_raw_before_check
                            && (new_len / check_step > prev_len / check_step)
                        {
                            let (sr, sc) = estimate_pruned_excess(rels, num_schir);
                            if verbose {
                                let dt = start.elapsed().as_secs_f64().max(1e-3);
                                eprintln!(
                                    "[nfs-sieve] {:5.1}s | sq={}/{} | raw rels: {:<6} | pruned: {:>5} rows / {:>5} cols (excess {:+}) | {:.0} rels/s",
                                    dt,
                                    next_q_idx.load(Ordering::Relaxed),
                                    special_qs.len(),
                                    new_len,
                                    sr,
                                    sc,
                                    (sr as isize) - (sc as isize),
                                    (new_len as f64) / dt,
                                );
                            }
                            if let Some(cap) = params.target_rels_cap {
                                if new_len >= cap {
                                    stop.store(true, Ordering::Release);
                                }
                            } else if sr >= sc + params.target_excess {
                                stop.store(true, Ordering::Release);
                            }
                        }
                    }
                }
            });
        }
    });

    let mut guard = collected.lock().unwrap();
    let rels = std::mem::take(&mut guard.0);
    if verbose {
        eprintln!(
            "[nfs-sieve] lattice sieve done in {:.2}s: {} unique relations ({} candidates checked)",
            start.elapsed().as_secs_f64(),
            rels.len(),
            cand_tested.load(Ordering::Relaxed),
        );
    }
    rels
}

/// Ultra-compact 8-byte single-segment lattice prime entry (`r <= 65535`, 2.5x smaller than `LatPrime`!)
/// Keeps ~7,000 small+medium primes inside Apple Firestorm's 128 KB L1D cache.
#[repr(C)]
#[derive(Clone, Copy)]
struct SmallLatPrime {
    r: u16,
    root_ij: u16,
    cur_pos: u16,
    lp: u8,
    _pad: u8,
}

const CRT1_M: usize = 2_310; // 2 * 3 * 5 * 7 * 11
const CRT1_PRIMES: [u32; 5] = [2, 3, 5, 7, 11];
const CRT1_COEFFS: [usize; 5] = [1155, 1540, 1386, 330, 210];

const CRT2_M: usize = 4_199; // 13 * 17 * 19
const CRT2_PRIMES: [u32; 3] = [13, 17, 19];
const CRT2_COEFFS: [usize; 3] = [1938, 494, 1768];

/// Precomputed per-special-q CRT periodic pattern tile (`M + 64` bytes with 64-byte wrap apron).
/// Built ONCE per special-q: replaces `buf.fill(0)` + all scalar byte-RMW passes for its prime group
/// with a single zero-branch 64-byte/iter NEON streaming load/add/store pass!
struct CrtTile {
    period: usize,
    buf: Vec<u8>,
    off: usize,
    seg_off: usize,
    step: usize,
    mask: u8,
}

impl CrtTile {
    fn new(period: usize) -> Self {
        Self {
            period,
            buf: vec![0u8; period + 64],
            off: 0,
            seg_off: 0,
            step: 0,
            mask: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.off = 0;
        self.seg_off = 0;
        self.step = 0;
        self.mask = 0;
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.mask != 0
    }

    #[inline]
    fn add_prime(&mut self, slot: usize, r: u32, crt_coeff: usize, root_ij: u32, cur_pos: u32, lp: u8) {
        if self.mask == 0 {
            self.buf[..self.period].fill(0);
        }
        self.mask |= 1u8 << slot;
        let ru = r as usize;
        let mut k = 0usize;
        while k < self.period {
            self.buf[k] = self.buf[k].wrapping_add(lp);
            k += ru;
        }
        // Reading `tile[(off + x) % M]` hits iff `off + x ≡ 0 (mod r)` <=> `x ≡ -off (mod r)`.
        // We require `x ≡ cur_pos (mod r)` => `off ≡ -cur_pos (mod r)`, `step ≡ -root_ij (mod r)`.
        let r_neg = if cur_pos == 0 { 0 } else { (r - cur_pos) as usize };
        let s_neg = if root_ij == 0 { 0 } else { (r - root_ij) as usize };
        self.off = (self.off + r_neg * crt_coeff) % self.period;
        self.step = (self.step + s_neg * crt_coeff) % self.period;
    }

    #[inline]
    fn finalize(&mut self) {
        if self.mask != 0 {
            let m = self.period;
            for k in 0..64 {
                self.buf[m + k] = self.buf[k];
            }
        }
    }

    #[inline]
    fn advance_row(&mut self) {
        let mut n = self.off + self.step;
        if n >= self.period {
            n -= self.period;
        }
        self.off = n;
    }

    #[inline]
    fn begin_multi_seg_row(&mut self) {
        self.seg_off = self.off;
        self.advance_row();
    }

    #[inline]
    fn advance_seg(&mut self, seg_len: usize) {
        self.seg_off = (self.seg_off + seg_len) % self.period;
    }
}

#[inline]
fn blit_tile1_init(dst: &mut [u8], t1: &CrtTile, off1_in: usize) {
    let seg_len = dst.len();
    let m1 = t1.period;
    let mut off1 = off1_in;
    let dst_ptr = dst.as_mut_ptr();
    let t1_ptr = t1.buf.as_ptr();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u8, vst1q_u8};
        while i + 64 <= seg_len {
            unsafe {
                let s1 = t1_ptr.add(off1);
                let d = dst_ptr.add(i);
                vst1q_u8(d, vld1q_u8(s1));
                vst1q_u8(d.add(16), vld1q_u8(s1.add(16)));
                vst1q_u8(d.add(32), vld1q_u8(s1.add(32)));
                vst1q_u8(d.add(48), vld1q_u8(s1.add(48)));
            }
            off1 += 64;
            if off1 >= m1 {
                off1 -= m1;
            }
            i += 64;
        }
    }
    while i < seg_len {
        unsafe {
            *dst_ptr.add(i) = *t1_ptr.add(off1);
        }
        off1 += 1;
        if off1 >= m1 {
            off1 = 0;
        }
        i += 1;
    }
}

#[inline]
fn blit_tile2_fused_init(dst: &mut [u8], t1: &CrtTile, off1_in: usize, t2: &CrtTile, off2_in: usize) {
    let seg_len = dst.len();
    let m1 = t1.period;
    let m2 = t2.period;
    let mut off1 = off1_in;
    let mut off2 = off2_in;
    let dst_ptr = dst.as_mut_ptr();
    let t1_ptr = t1.buf.as_ptr();
    let t2_ptr = t2.buf.as_ptr();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vaddq_u8, vld1q_u8, vst1q_u8};
        while i + 64 <= seg_len {
            unsafe {
                let s1 = t1_ptr.add(off1);
                let s2 = t2_ptr.add(off2);
                let d = dst_ptr.add(i);
                vst1q_u8(d, vaddq_u8(vld1q_u8(s1), vld1q_u8(s2)));
                vst1q_u8(d.add(16), vaddq_u8(vld1q_u8(s1.add(16)), vld1q_u8(s2.add(16))));
                vst1q_u8(d.add(32), vaddq_u8(vld1q_u8(s1.add(32)), vld1q_u8(s2.add(32))));
                vst1q_u8(d.add(48), vaddq_u8(vld1q_u8(s1.add(48)), vld1q_u8(s2.add(48))));
            }
            off1 += 64;
            if off1 >= m1 {
                off1 -= m1;
            }
            off2 += 64;
            if off2 >= m2 {
                off2 -= m2;
            }
            i += 64;
        }
    }
    while i < seg_len {
        unsafe {
            *dst_ptr.add(i) = (*t1_ptr.add(off1)).wrapping_add(*t2_ptr.add(off2));
        }
        off1 += 1;
        if off1 >= m1 {
            off1 = 0;
        }
        off2 += 1;
        if off2 >= m2 {
            off2 = 0;
        }
        i += 1;
    }
}

#[inline]
fn blit_tile3_fused_init(
    dst: &mut [u8],
    t1: &CrtTile,
    off1_in: usize,
    t2: &CrtTile,
    off2_in: usize,
    t3: &CrtTile,
    off3_in: usize,
) {
    let seg_len = dst.len();
    let m1 = t1.period;
    let m2 = t2.period;
    let m3 = t3.period;
    let mut off1 = off1_in;
    let mut off2 = off2_in;
    let mut off3 = off3_in;
    let dst_ptr = dst.as_mut_ptr();
    let t1_ptr = t1.buf.as_ptr();
    let t2_ptr = t2.buf.as_ptr();
    let t3_ptr = t3.buf.as_ptr();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vaddq_u8, vld1q_u8, vst1q_u8};
        while i + 64 <= seg_len {
            unsafe {
                let s1 = t1_ptr.add(off1);
                let s2 = t2_ptr.add(off2);
                let s3 = t3_ptr.add(off3);
                let d = dst_ptr.add(i);
                vst1q_u8(d, vaddq_u8(vaddq_u8(vld1q_u8(s1), vld1q_u8(s2)), vld1q_u8(s3)));
                vst1q_u8(
                    d.add(16),
                    vaddq_u8(vaddq_u8(vld1q_u8(s1.add(16)), vld1q_u8(s2.add(16))), vld1q_u8(s3.add(16))),
                );
                vst1q_u8(
                    d.add(32),
                    vaddq_u8(vaddq_u8(vld1q_u8(s1.add(32)), vld1q_u8(s2.add(32))), vld1q_u8(s3.add(32))),
                );
                vst1q_u8(
                    d.add(48),
                    vaddq_u8(vaddq_u8(vld1q_u8(s1.add(48)), vld1q_u8(s2.add(48))), vld1q_u8(s3.add(48))),
                );
            }
            off1 += 64;
            if off1 >= m1 {
                off1 -= m1;
            }
            off2 += 64;
            if off2 >= m2 {
                off2 -= m2;
            }
            off3 += 64;
            if off3 >= m3 {
                off3 -= m3;
            }
            i += 64;
        }
    }
    while i < seg_len {
        unsafe {
            *dst_ptr.add(i) = (*t1_ptr.add(off1))
                .wrapping_add(*t2_ptr.add(off2))
                .wrapping_add(*t3_ptr.add(off3));
        }
        off1 += 1;
        if off1 >= m1 {
            off1 = 0;
        }
        off2 += 1;
        if off2 >= m2 {
            off2 = 0;
        }
        off3 += 1;
        if off3 >= m3 {
            off3 = 0;
        }
        i += 1;
    }
}

#[inline]
fn blit_tile_add(dst: &mut [u8], t: &CrtTile, off_in: usize) {
    let seg_len = dst.len();
    let m = t.period;
    let mut off = off_in;
    let dst_ptr = dst.as_mut_ptr();
    let t_ptr = t.buf.as_ptr();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vaddq_u8, vld1q_u8, vst1q_u8};
        while i + 64 <= seg_len {
            unsafe {
                let s = t_ptr.add(off);
                let d = dst_ptr.add(i);
                vst1q_u8(d, vaddq_u8(vld1q_u8(d), vld1q_u8(s)));
                vst1q_u8(d.add(16), vaddq_u8(vld1q_u8(d.add(16)), vld1q_u8(s.add(16))));
                vst1q_u8(d.add(32), vaddq_u8(vld1q_u8(d.add(32)), vld1q_u8(s.add(32))));
                vst1q_u8(d.add(48), vaddq_u8(vld1q_u8(d.add(48)), vld1q_u8(s.add(48))));
            }
            off += 64;
            if off >= m {
                off -= m;
            }
            i += 64;
        }
    }
    while i < seg_len {
        unsafe {
            let p = dst_ptr.add(i);
            *p = (*p).wrapping_add(*t_ptr.add(off));
        }
        off += 1;
        if off >= m {
            off = 0;
        }
        i += 1;
    }
}

struct CrtTileSet {
    t1: CrtTile,
    t2: CrtTile,
    t1_extra: CrtTile,
    t2_extra: CrtTile,
}

impl CrtTileSet {
    fn new() -> Self {
        Self {
            t1: CrtTile::new(CRT1_M),
            t2: CrtTile::new(CRT2_M),
            t1_extra: CrtTile::new(CRT1_M),
            t2_extra: CrtTile::new(CRT2_M),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.t1.reset();
        self.t2.reset();
        self.t1_extra.reset();
        self.t2_extra.reset();
    }

    #[inline]
    fn try_add(&mut self, r: u32, root_ij: u32, cur_pos: u32, lp: u8) -> bool {
        if r <= 11 {
            if let Some(slot) = CRT1_PRIMES.iter().position(|&p| p == r) {
                if (self.t1.mask & (1u8 << slot)) == 0 {
                    self.t1.add_prime(slot, r, CRT1_COEFFS[slot], root_ij, cur_pos, lp);
                    return true;
                }
                if (self.t1_extra.mask & (1u8 << slot)) == 0 {
                    self.t1_extra.add_prime(slot, r, CRT1_COEFFS[slot], root_ij, cur_pos, lp);
                    return true;
                }
            }
            return false;
        }
        if r <= 19 {
            if let Some(slot) = CRT2_PRIMES.iter().position(|&p| p == r) {
                if (self.t2.mask & (1u8 << slot)) == 0 {
                    self.t2.add_prime(slot, r, CRT2_COEFFS[slot], root_ij, cur_pos, lp);
                    return true;
                }
                if (self.t2_extra.mask & (1u8 << slot)) == 0 {
                    self.t2_extra.add_prime(slot, r, CRT2_COEFFS[slot], root_ij, cur_pos, lp);
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn finalize(&mut self) {
        self.t1.finalize();
        self.t2.finalize();
        self.t1_extra.finalize();
        self.t2_extra.finalize();
    }

    #[inline]
    fn init_and_step_single(&mut self, buf: &mut [u8]) {
        let a1 = self.t1.is_active();
        let a2 = self.t2.is_active();
        let a1e = self.t1_extra.is_active();
        let a2e = self.t2_extra.is_active();
        if a1 && a2 && a1e {
            blit_tile3_fused_init(
                buf,
                &self.t1,
                self.t1.off,
                &self.t2,
                self.t2.off,
                &self.t1_extra,
                self.t1_extra.off,
            );
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.off);
            }
        } else if a1 && a2 {
            blit_tile2_fused_init(buf, &self.t1, self.t1.off, &self.t2, self.t2.off);
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.off);
            }
        } else if a1 && a1e {
            blit_tile2_fused_init(buf, &self.t1, self.t1.off, &self.t1_extra, self.t1_extra.off);
        } else if a1 {
            blit_tile1_init(buf, &self.t1, self.t1.off);
        } else if a2 {
            blit_tile1_init(buf, &self.t2, self.t2.off);
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.off);
            }
        } else {
            buf.fill(0);
        }

        if a1 {
            self.t1.advance_row();
        }
        if a2 {
            self.t2.advance_row();
        }
        if a1e {
            self.t1_extra.advance_row();
        }
        if a2e {
            self.t2_extra.advance_row();
        }
    }

    #[inline]
    fn begin_multi_seg_row(&mut self) {
        if self.t1.is_active() {
            self.t1.begin_multi_seg_row();
        }
        if self.t2.is_active() {
            self.t2.begin_multi_seg_row();
        }
        if self.t1_extra.is_active() {
            self.t1_extra.begin_multi_seg_row();
        }
        if self.t2_extra.is_active() {
            self.t2_extra.begin_multi_seg_row();
        }
    }

    #[inline]
    fn init_and_step_multi_seg(&mut self, buf: &mut [u8]) {
        let seg_len = buf.len();
        let a1 = self.t1.is_active();
        let a2 = self.t2.is_active();
        let a1e = self.t1_extra.is_active();
        let a2e = self.t2_extra.is_active();
        if a1 && a2 && a1e {
            blit_tile3_fused_init(
                buf,
                &self.t1,
                self.t1.seg_off,
                &self.t2,
                self.t2.seg_off,
                &self.t1_extra,
                self.t1_extra.seg_off,
            );
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.seg_off);
            }
        } else if a1 && a2 {
            blit_tile2_fused_init(buf, &self.t1, self.t1.seg_off, &self.t2, self.t2.seg_off);
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.seg_off);
            }
        } else if a1 && a1e {
            blit_tile2_fused_init(buf, &self.t1, self.t1.seg_off, &self.t1_extra, self.t1_extra.seg_off);
        } else if a1 {
            blit_tile1_init(buf, &self.t1, self.t1.seg_off);
        } else if a2 {
            blit_tile1_init(buf, &self.t2, self.t2.seg_off);
            if a2e {
                blit_tile_add(buf, &self.t2_extra, self.t2_extra.seg_off);
            }
        } else {
            buf.fill(0);
        }

        if a1 {
            self.t1.advance_seg(seg_len);
        }
        if a2 {
            self.t2.advance_seg(seg_len);
        }
        if a1e {
            self.t1_extra.advance_seg(seg_len);
        }
        if a2e {
            self.t2_extra.advance_seg(seg_len);
        }
    }
}

#[inline]
fn sieve_small_u16_single_seg(buf: &mut [u8], primes: &mut [SmallLatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    for entry in primes.iter_mut() {
        let step = entry.r as usize;
        let mut pos = entry.cur_pos as usize;
        let lp = entry.lp;
        let step4 = step << 2;
        while pos + 3 * step < seg_len {
            unsafe {
                let p0 = ptr.add(pos);
                let p1 = p0.add(step);
                let p2 = p1.add(step);
                let p3 = p2.add(step);
                *p0 = (*p0).wrapping_add(lp);
                *p1 = (*p1).wrapping_add(lp);
                *p2 = (*p2).wrapping_add(lp);
                *p3 = (*p3).wrapping_add(lp);
            }
            pos += step4;
        }
        while pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(lp);
            }
            pos += step;
        }
        let next = (entry.cur_pos as u32) + (entry.root_ij as u32);
        let r32 = entry.r as u32;
        entry.cur_pos = (if next >= r32 { next - r32 } else { next }) as u16;
    }
}

/// 2x-unrolled branchless dummy-sink sieve for primes with `ceil(seg_len/4) <= r < floor(seg_len/2)` (2..4 hits/row).
/// First two hits are unconditionally in `[0, seg_len)`; hits 3 & 4 use single-instruction `CSEL`
/// redirecting out-of-bounds writes to disjoint dummy sink bytes `buf[seg_len..seg_len+32]`!
#[inline]
fn sieve_mid4_u16_branchless(buf: &mut [u8], seg_len: usize, primes: &mut [SmallLatPrime]) {
    debug_assert!(buf.len() >= seg_len + 32);
    let ptr = buf.as_mut_ptr();
    let n = primes.len();
    let mut i = 0usize;
    while i + 2 <= n {
        unsafe {
            let e0 = primes.get_unchecked_mut(i);
            let step0 = e0.r as usize;
            let p00 = e0.cur_pos as usize;
            let lp0 = e0.lp;
            let p01 = p00 + step0;
            let p02r = p01 + step0;
            let p03r = p02r + step0;
            let p02 = if p02r < seg_len { p02r } else { seg_len };
            let p03 = if p03r < seg_len { p03r } else { seg_len + 8 };
            let n0 = (e0.cur_pos as u32) + (e0.root_ij as u32);
            let r0 = e0.r as u32;
            e0.cur_pos = (if n0 >= r0 { n0 - r0 } else { n0 }) as u16;

            let e1 = primes.get_unchecked_mut(i + 1);
            let step1 = e1.r as usize;
            let p10 = e1.cur_pos as usize;
            let lp1 = e1.lp;
            let p11 = p10 + step1;
            let p12r = p11 + step1;
            let p13r = p12r + step1;
            let p12 = if p12r < seg_len { p12r } else { seg_len + 16 };
            let p13 = if p13r < seg_len { p13r } else { seg_len + 24 };
            let n1 = (e1.cur_pos as u32) + (e1.root_ij as u32);
            let r1 = e1.r as u32;
            e1.cur_pos = (if n1 >= r1 { n1 - r1 } else { n1 }) as u16;

            *ptr.add(p00) = (*ptr.add(p00)).wrapping_add(lp0);
            *ptr.add(p01) = (*ptr.add(p01)).wrapping_add(lp0);
            *ptr.add(p02) = (*ptr.add(p02)).wrapping_add(lp0);
            *ptr.add(p03) = (*ptr.add(p03)).wrapping_add(lp0);
            *ptr.add(p10) = (*ptr.add(p10)).wrapping_add(lp1);
            *ptr.add(p11) = (*ptr.add(p11)).wrapping_add(lp1);
            *ptr.add(p12) = (*ptr.add(p12)).wrapping_add(lp1);
            *ptr.add(p13) = (*ptr.add(p13)).wrapping_add(lp1);
        }
        i += 2;
    }
    if i < n {
        let entry = &mut primes[i];
        let step = entry.r as usize;
        let p0 = entry.cur_pos as usize;
        let lp = entry.lp;
        let p1 = p0 + step;
        let p2_raw = p1 + step;
        let p3_raw = p2_raw + step;
        let p2 = if p2_raw < seg_len { p2_raw } else { seg_len };
        let p3 = if p3_raw < seg_len { p3_raw } else { seg_len + 8 };
        unsafe {
            *ptr.add(p0) = (*ptr.add(p0)).wrapping_add(lp);
            *ptr.add(p1) = (*ptr.add(p1)).wrapping_add(lp);
            *ptr.add(p2) = (*ptr.add(p2)).wrapping_add(lp);
            *ptr.add(p3) = (*ptr.add(p3)).wrapping_add(lp);
        }
        let next = (entry.cur_pos as u32) + (entry.root_ij as u32);
        let r32 = entry.r as u32;
        entry.cur_pos = (if next >= r32 { next - r32 } else { next }) as u16;
    }
}

/// 2x-unrolled branchless dummy-sink sieve for primes with `ceil(seg_len/2) <= r < seg_len` (1..2 hits/row).
/// First hit is unconditionally in `[0, seg_len)`; 2nd hit redirects OOB via `CSEL` to separate sinks
/// (`seg_len` & `seg_len+8`) eliminating both 50% branch mispredicts and store-forwarding stalls!
#[inline]
fn sieve_mid2_u16_branchless(buf: &mut [u8], seg_len: usize, primes: &mut [SmallLatPrime]) {
    debug_assert!(buf.len() >= seg_len + 16);
    let ptr = buf.as_mut_ptr();
    let n = primes.len();
    let mut i = 0usize;
    while i + 2 <= n {
        unsafe {
            let e0 = primes.get_unchecked_mut(i);
            let step0 = e0.r as usize;
            let p0a = e0.cur_pos as usize;
            let lp0 = e0.lp;
            let p0b_raw = p0a + step0;
            let p0b = if p0b_raw < seg_len { p0b_raw } else { seg_len };
            let n0 = (e0.cur_pos as u32) + (e0.root_ij as u32);
            let r0 = e0.r as u32;
            e0.cur_pos = (if n0 >= r0 { n0 - r0 } else { n0 }) as u16;

            let e1 = primes.get_unchecked_mut(i + 1);
            let step1 = e1.r as usize;
            let p1a = e1.cur_pos as usize;
            let lp1 = e1.lp;
            let p1b_raw = p1a + step1;
            let p1b = if p1b_raw < seg_len { p1b_raw } else { seg_len + 8 };
            let n1 = (e1.cur_pos as u32) + (e1.root_ij as u32);
            let r1 = e1.r as u32;
            e1.cur_pos = (if n1 >= r1 { n1 - r1 } else { n1 }) as u16;

            let q0a = ptr.add(p0a);
            *q0a = (*q0a).wrapping_add(lp0);
            let q0b = ptr.add(p0b);
            *q0b = (*q0b).wrapping_add(lp0);
            let q1a = ptr.add(p1a);
            *q1a = (*q1a).wrapping_add(lp1);
            let q1b = ptr.add(p1b);
            *q1b = (*q1b).wrapping_add(lp1);
        }
        i += 2;
    }
    if i < n {
        let e0 = &mut primes[i];
        let step0 = e0.r as usize;
        let p0a = e0.cur_pos as usize;
        let lp0 = e0.lp;
        let p0b_raw = p0a + step0;
        let p0b = if p0b_raw < seg_len { p0b_raw } else { seg_len };
        unsafe {
            let q0a = ptr.add(p0a);
            *q0a = (*q0a).wrapping_add(lp0);
            let q0b = ptr.add(p0b);
            *q0b = (*q0b).wrapping_add(lp0);
        }
        let n0 = (e0.cur_pos as u32) + (e0.root_ij as u32);
        let r0 = e0.r as u32;
        e0.cur_pos = (if n0 >= r0 { n0 - r0 } else { n0 }) as u16;
    }
}

/// 4x-unrolled branchless dummy-sink sieve for primes with `r >= seg_len` (0..1 hit/row).
/// Saturates Apple Firestorm's 3 L/S pipes with 4 disjoint dummy sinks (`seg_len + {0,8,16,24}`)
/// while eliminating the ~50%-mispredicted `if pos < seg_len` branch!
#[inline]
fn sieve_large_u16_branchless(buf: &mut [u8], seg_len: usize, primes: &mut [SmallLatPrime]) {
    debug_assert!(buf.len() >= seg_len + 32);
    let ptr = buf.as_mut_ptr();
    let n = primes.len();
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let e0 = primes.get_unchecked_mut(i);
            let pos0 = e0.cur_pos as usize;
            let p0 = if pos0 < seg_len { pos0 } else { seg_len };
            let lp0 = e0.lp;
            let n0 = (e0.cur_pos as u32) + (e0.root_ij as u32);
            let r0 = e0.r as u32;
            e0.cur_pos = (if n0 >= r0 { n0 - r0 } else { n0 }) as u16;

            let e1 = primes.get_unchecked_mut(i + 1);
            let pos1 = e1.cur_pos as usize;
            let p1 = if pos1 < seg_len { pos1 } else { seg_len + 8 };
            let lp1 = e1.lp;
            let n1 = (e1.cur_pos as u32) + (e1.root_ij as u32);
            let r1 = e1.r as u32;
            e1.cur_pos = (if n1 >= r1 { n1 - r1 } else { n1 }) as u16;

            let e2 = primes.get_unchecked_mut(i + 2);
            let pos2 = e2.cur_pos as usize;
            let p2 = if pos2 < seg_len { pos2 } else { seg_len + 16 };
            let lp2 = e2.lp;
            let n2 = (e2.cur_pos as u32) + (e2.root_ij as u32);
            let r2 = e2.r as u32;
            e2.cur_pos = (if n2 >= r2 { n2 - r2 } else { n2 }) as u16;

            let e3 = primes.get_unchecked_mut(i + 3);
            let pos3 = e3.cur_pos as usize;
            let p3 = if pos3 < seg_len { pos3 } else { seg_len + 24 };
            let lp3 = e3.lp;
            let n3 = (e3.cur_pos as u32) + (e3.root_ij as u32);
            let r3 = e3.r as u32;
            e3.cur_pos = (if n3 >= r3 { n3 - r3 } else { n3 }) as u16;

            *ptr.add(p0) = (*ptr.add(p0)).wrapping_add(lp0);
            *ptr.add(p1) = (*ptr.add(p1)).wrapping_add(lp1);
            *ptr.add(p2) = (*ptr.add(p2)).wrapping_add(lp2);
            *ptr.add(p3) = (*ptr.add(p3)).wrapping_add(lp3);
        }
        i += 4;
    }
    while i < n {
        let e0 = &mut primes[i];
        let pos0 = e0.cur_pos as usize;
        let p0 = if pos0 < seg_len { pos0 } else { seg_len };
        unsafe {
            *ptr.add(p0) = (*ptr.add(p0)).wrapping_add(e0.lp);
        }
        let n0 = (e0.cur_pos as u32) + (e0.root_ij as u32);
        let r0 = e0.r as u32;
        e0.cur_pos = (if n0 >= r0 { n0 - r0 } else { n0 }) as u16;
        i += 1;
    }
}

#[inline]
fn sieve_mid_u16_single_seg(buf: &mut [u8], primes: &mut [SmallLatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    for entry in primes.iter_mut() {
        let step = entry.r as usize;
        let mut pos = entry.cur_pos as usize;
        let lp = entry.lp;
        while pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(lp);
            }
            pos += step;
        }
        let next = (entry.cur_pos as u32) + (entry.root_ij as u32);
        let r32 = entry.r as u32;
        entry.cur_pos = (if next >= r32 { next - r32 } else { next }) as u16;
    }
}

#[inline]
fn sieve_large_u16_single_seg(buf: &mut [u8], primes: &mut [SmallLatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    for entry in primes.iter_mut() {
        let pos = entry.cur_pos as usize;
        if pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(entry.lp);
            }
        }
        let next = (entry.cur_pos as u32) + (entry.root_ij as u32);
        let r32 = entry.r as u32;
        entry.cur_pos = (if next >= r32 { next - r32 } else { next }) as u16;
    }
}

/// Exact division-free 64-bit Barrett remainder `x % r` using `recip = floor(2^64 / r)`.
/// Proof: `q = floor(x * recip / 2^64)` satisfies `x/r - 2 < q <= x/r`, so `0 <= x - q*r < 2*r`.
#[inline(always)]
fn barrett_mod_u64(x: u64, r: u64, recip: u64) -> u64 {
    let q = (((x as u128) * (recip as u128)) >> 64) as u64;
    let mut rem = x.wrapping_sub(q.wrapping_mul(r));
    if rem >= r {
        rem -= r;
    }
    rem
}

#[inline(always)]
fn barrett_rem_i64(a: i64, r: u64, recip: u64) -> u64 {
    let mag = a.unsigned_abs();
    let rem = barrett_mod_u64(mag, r, recip);
    if a < 0 && rem != 0 {
        r - rem
    } else {
        rem
    }
}

/// Pure unsigned 32-bit Extended Euclidean modular inverse (7-cycle 32-bit `UDIV`, zero `i128`!).
#[inline(always)]
fn mod_inv_u32_fast_inner<const USE_GK: bool>(a: u32, m: u32) -> Option<u32> {
    if a == 0 || m <= 1 {
        return None;
    }
    let mut r0 = m;
    let mut r1 = if a >= m { a % m } else { a };
    if r1 == 0 {
        return None;
    }
    let mut t0 = 0u32;
    let mut t1 = 1u32;
    let mut neg = true;
    while r1 != 0 {
        let (r2, t2) = if USE_GK {
            let r1_2 = r1.wrapping_shl(1);
            if r1 < (1u32 << 30) && r0 < r1_2 {
                (r0 - r1, t0 + t1)
            } else if r1 < (1u32 << 30) && r0 < r1_2.wrapping_add(r1) {
                (r0 - r1_2, t0 + t1.wrapping_shl(1))
            } else if r1 < (1u32 << 30) && r0 < r1.wrapping_shl(2) {
                (r0 - r1_2 - r1, t0 + t1.wrapping_shl(1) + t1)
            } else {
                let q = r0 / r1;
                (r0 - q * r1, t0 + q * t1)
            }
        } else {
            let q = r0 / r1;
            (r0 - q * r1, t0 + q * t1)
        };
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    if r0 != 1 {
        return None;
    }
    Some(if neg { m - t0 } else { t0 })
}

#[inline(always)]
fn mod_inv_u32_fast(a: u32, m: u32) -> Option<u32> {
    mod_inv_u32_fast_inner::<false>(a, m)
}

/// Montgomery's trick: simultaneously invert up to `k <= 8` residues `vals[0..k]` modulo
/// `r < 2^32` using ONE `mod_inv_u32_fast` + `3*(k-1)` division-free Barrett multiplies!
/// Zero inputs (or non-coprime inputs) produce `out[t] = 0`; all invertible inputs satisfy
/// `(vals[t] * out[t]) % r == 1`.
#[inline]
fn batch_inv_mod_r_u32_inner<const USE_GK: bool>(vals: &[u64], r: u64, recip: u64, out: &mut [u64]) {
    let k = vals.len();
    debug_assert!(k <= 8 && out.len() >= k && r < (1u64 << 32));
    if k == 0 || r <= 1 {
        return;
    }
    let mut nz = [1u64; 8];
    let mut pref = [1u64; 8];
    let mut acc = 1u64;
    for t in 0..k {
        let v = vals[t];
        let x = if v == 0 { 1 } else { v };
        nz[t] = x;
        acc = if t == 0 { x } else { barrett_mod_u64(acc * x, r, recip) };
        pref[t] = acc;
    }
    if let Some(inv_all) = mod_inv_u32_fast_inner::<USE_GK>(acc as u32, r as u32) {
        let mut inv_acc = inv_all as u64;
        for t in (1..k).rev() {
            let inv_t = barrett_mod_u64(inv_acc * pref[t - 1], r, recip);
            out[t] = if vals[t] == 0 { 0 } else { inv_t };
            inv_acc = barrett_mod_u64(inv_acc * nz[t], r, recip);
        }
        out[0] = if vals[0] == 0 { 0 } else { inv_acc };
    } else {
        // Fallback for composite moduli where one element shares a factor with `r`
        for t in 0..k {
            out[t] = mod_inv_u32_fast_inner::<USE_GK>(vals[t] as u32, r as u32).map_or(0, |v| v as u64);
        }
    }
}

#[inline]
pub(crate) fn batch_inv_mod_r_u32(vals: &[u64], r: u64, recip: u64, out: &mut [u64]) {
    batch_inv_mod_r_u32_inner::<false>(vals, r, recip, out);
}

/// Flat single-slab 16-bit FK row buckets: replaces `Vec<Vec<u16>>` (24B/row metadata across
/// 513 fragmented heap allocations = 12.3 KB L1D metadata) with a 2B/row `lens` array (1.0 KB
/// in 16 L1D lines!) + ONE contiguous `u16` slab + zero-cost rare overflow fallback!
struct FlatFkBuckets {
    data: Vec<std::mem::MaybeUninit<u16>>,
    lens: Vec<u16>,
    stride: usize,
    num_rows: usize,
    overflow: Vec<Vec<u16>>,
    has_overflow: bool,
}

impl FlatFkBuckets {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            lens: Vec::new(),
            stride: 0,
            num_rows: 0,
            overflow: Vec::new(),
            has_overflow: false,
        }
    }

    fn reset(&mut self, num_rows: usize, stride: usize) {
        // Odd multiple of 64B L1D line (+96 u16 = 192B mod 256B) for large strides so rows
        // j = 1..512 distribute uniformly across all Apple Firestorm L1D & L2 cache sets!
        let s = if stride >= 64 {
            ((stride + 127) & !127) + 96
        } else {
            stride.max(1)
        };
        if self.num_rows < num_rows || self.stride < s {
            self.num_rows = self.num_rows.max(num_rows);
            self.stride = self.stride.max(s);
            let total = self.num_rows * self.stride;
            self.data.clear();
            if self.data.capacity() < total {
                self.data.reserve_exact(total);
            }
            assert!(self.data.capacity() >= total);
            // SAFETY: MaybeUninit<u16> needs no initialization; `row_slices` only reads `0..lens[j]`,
            // eliminating ~100MB of cold macOS VM page zero-fill faults on worker startup.
            unsafe {
                self.data.set_len(total);
            }
            self.lens.resize(self.num_rows, 0u16);
        }
        self.lens[..num_rows].fill(0u16);
        if self.has_overflow {
            for v in &mut self.overflow {
                v.clear();
            }
            self.has_overflow = false;
        }
    }

    #[inline(always)]
    fn push(&mut self, j: usize, val: u16) {
        unsafe {
            let len_ptr = self.lens.get_unchecked_mut(j);
            let l = *len_ptr as usize;
            if l < self.stride {
                self.data.get_unchecked_mut(j * self.stride + l).write(val);
                *len_ptr = (l + 1) as u16;
                return;
            }
        }
        self.push_overflow(j, val);
    }

    #[cold]
    fn push_overflow(&mut self, j: usize, val: u16) {
        if self.overflow.len() < self.num_rows {
            self.overflow.resize_with(self.num_rows, Vec::new);
        }
        self.overflow[j].push(val);
        self.has_overflow = true;
    }

    #[inline]
    fn push_sentinel_all(&mut self, max_j: usize, sent: u16) {
        for j in 1..=max_j {
            self.push(j, sent);
        }
    }

    #[inline]
    fn push_sentinel_0based(&mut self, n_rows: usize, sent: u16) {
        for j in 0..n_rows {
            self.push(j, sent);
        }
    }

    #[inline]
    fn row_slices(&self, j: usize) -> (&[u16], &[u16]) {
        let l = self.lens[j] as usize;
        let base = j * self.stride;
        // SAFETY: `0..l` were initialized via `.write(val)` in `push` since the last `reset`.
        let main = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr().add(base) as *const u16, l)
        };
        let ovf = if self.has_overflow && j < self.overflow.len() {
            self.overflow[j].as_slice()
        } else {
            &[]
        };
        (main, ovf)
    }
}

/// Private zero-atomic 2-level L1D-striped FK super-buckets for large `B_0 >= 1M` CPU sieving!
/// Level-1 scatters FK hits into only `ceil(max_j / 32)` (<= 16) coarse write streams (`<= 1 KB`
/// hot in L1D, `<= 16` DTLB entries — ZERO 512-row L1D/L2/DTLB thrashing!), then Level-2 streams
/// ONE 32-row slab at a time into a 32-row L2-resident `FlatFkBuckets` (~800 KB) right before
/// sieving those 32 rows!
const CPU_FK_SLAB_SHIFT: usize = 5;
const CPU_FK_SLAB_ROWS: usize = 1 << CPU_FK_SLAB_SHIFT;
const CPU_FK_SLAB_MASK: usize = CPU_FK_SLAB_ROWS - 1;

struct SlabFkBuckets {
    data: Vec<std::mem::MaybeUninit<u32>>,
    lens: Vec<u32>,
    stride: usize,
    num_slabs: usize,
    overflow: Vec<Vec<u32>>,
    has_overflow: bool,
}

impl SlabFkBuckets {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            lens: Vec::new(),
            stride: 0,
            num_slabs: 0,
            overflow: Vec::new(),
            has_overflow: false,
        }
    }

    fn reset(&mut self, num_slabs: usize, stride: usize) {
        let s = if stride >= 64 {
            ((stride + 63) & !63) + 48
        } else {
            stride.max(1)
        };
        if self.num_slabs < num_slabs || self.stride < s {
            self.num_slabs = self.num_slabs.max(num_slabs);
            self.stride = self.stride.max(s);
            let total = self.num_slabs * self.stride;
            self.data.clear();
            if self.data.capacity() < total {
                self.data.reserve_exact(total);
            }
            assert!(self.data.capacity() >= total);
            unsafe {
                self.data.set_len(total);
            }
            self.lens.resize(self.num_slabs, 0u32);
        }
        self.lens[..num_slabs].fill(0u32);
        if self.has_overflow {
            for v in &mut self.overflow {
                v.clear();
            }
            self.has_overflow = false;
        }
    }

    #[inline(always)]
    fn push_raw(&mut self, slab: usize, val: u32) {
        unsafe {
            let len_ptr = self.lens.get_unchecked_mut(slab);
            let l = *len_ptr as usize;
            if l < self.stride {
                self.data.get_unchecked_mut(slab * self.stride + l).write(val);
                *len_ptr = (l + 1) as u32;
                return;
            }
        }
        self.push_overflow(slab, val);
    }

    #[inline(always)]
    fn push_hit(&mut self, j: usize, x: u16) {
        let j0 = j - 1;
        let slab = j0 >> CPU_FK_SLAB_SHIFT;
        let j_in = (j0 & CPU_FK_SLAB_MASK) as u32;
        self.push_raw(slab, (j_in << 16) | (x as u32));
    }

    #[cold]
    fn push_overflow(&mut self, slab: usize, val: u32) {
        if self.overflow.len() < self.num_slabs {
            self.overflow.resize_with(self.num_slabs, Vec::new);
        }
        self.overflow[slab].push(val);
        self.has_overflow = true;
    }

    #[inline]
    fn push_sentinel_all(&mut self, num_slabs: usize, lp: u8) {
        let sent = 0x8000_0000u32 | (lp as u32);
        for slab in 0..num_slabs {
            self.push_raw(slab, sent);
        }
    }

    #[inline]
    fn slab_slices(&self, slab: usize) -> (&[u32], &[u32]) {
        let l = self.lens[slab] as usize;
        let base = slab * self.stride;
        let main = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr().add(base) as *const u32, l)
        };
        let ovf = if self.has_overflow && slab < self.overflow.len() {
            self.overflow[slab].as_slice()
        } else {
            &[]
        };
        (main, ovf)
    }

    #[inline]
    fn populate_sub_buckets(
        &self,
        slab: usize,
        sub: &mut FlatFkBuckets,
        slab_rows: usize,
        row_cap: usize,
    ) {
        sub.reset(slab_rows, row_cap);
        let (main, ovf) = self.slab_slices(slab);
        for &v in main {
            if (v & 0x8000_0000) != 0 {
                let sent = 0x8000u16 | ((v & 0xFF) as u16);
                sub.push_sentinel_0based(slab_rows, sent);
            } else {
                sub.push((v >> 16) as usize, (v & 0xFFFF) as u16);
            }
        }
        for &v in ovf {
            if (v & 0x8000_0000) != 0 {
                let sent = 0x8000u16 | ((v & 0xFF) as u16);
                sub.push_sentinel_0based(slab_rows, sent);
            } else {
                sub.push((v >> 16) as usize, (v & 0xFFFF) as u16);
            }
        }
    }
}

/// Reusable zero-allocation scratch state for a CPU NEON special-q lattice worker thread
/// (used by concurrent heterogeneous CPU+GPU sieving and 1024-bit CPU throughput profiling!).
pub(crate) struct CpuSieveScratch {
    rat_sieve: Vec<u8>,
    alg_sieve: Vec<u8>,
    hits: Vec<usize>,
    rat_small: Vec<LatPrime>,
    rat_large: Vec<LatPrime>,
    alg_small: Vec<LatPrime>,
    alg_large: Vec<LatPrime>,
    rat_small_u16: Vec<SmallLatPrime>,
    rat_mid4_u16: Vec<SmallLatPrime>,
    rat_mid2_u16: Vec<SmallLatPrime>,
    rat_med_u16: Vec<SmallLatPrime>,
    alg_small_u16: Vec<SmallLatPrime>,
    alg_mid4_u16: Vec<SmallLatPrime>,
    alg_mid2_u16: Vec<SmallLatPrime>,
    alg_med_u16: Vec<SmallLatPrime>,
    rat_roots_batch: Vec<u32>,
    alg_roots_batch: Vec<u32>,
    rat_tiles: CrtTileSet,
    alg_tiles: CrtTileSet,
    rat_tiles_even: CrtTileSet,
    alg_tiles_even: CrtTileSet,
    rat_fk_buckets: FlatFkBuckets,
    alg_fk_buckets: FlatFkBuckets,
    f_coeffs_f64: Vec<f64>,
    m_f64: f64,
    c1_f64: f64,
}

impl CpuSieveScratch {
    pub(crate) fn new(poly: &PolySelection, fb: &FactorBase, buf_len: usize) -> Self {
        let f_coeffs_f64: Vec<f64> = poly
            .f
            .coeffs
            .iter()
            .map(|c| {
                let v = c.mag.to_f64();
                if c.neg { -v } else { v }
            })
            .collect();
        Self {
            // +64B dummy sink cache line at `buf[buf_len..buf_len+64]` for branchless CSEL sieving!
            rat_sieve: vec![0u8; buf_len + 64],
            alg_sieve: vec![0u8; buf_len + 64],
            hits: Vec::with_capacity(256),
            rat_small: Vec::with_capacity(fb.rat_primes.len().min(4096)),
            rat_large: Vec::with_capacity(fb.rat_primes.len().min(4096)),
            alg_small: Vec::with_capacity(fb.alg_ideals.len().min(4096)),
            alg_large: Vec::with_capacity(fb.alg_ideals.len().min(4096)),
            rat_small_u16: Vec::with_capacity(1536),
            rat_mid4_u16: Vec::with_capacity(1536),
            rat_mid2_u16: Vec::with_capacity(2048),
            rat_med_u16: Vec::with_capacity(4096),
            alg_small_u16: Vec::with_capacity(1536),
            alg_mid4_u16: Vec::with_capacity(1536),
            alg_mid2_u16: Vec::with_capacity(2048),
            alg_med_u16: Vec::with_capacity(4096),
            rat_roots_batch: Vec::new(),
            alg_roots_batch: Vec::new(),
            rat_tiles: CrtTileSet::new(),
            alg_tiles: CrtTileSet::new(),
            rat_tiles_even: CrtTileSet::new(),
            alg_tiles_even: CrtTileSet::new(),
            rat_fk_buckets: FlatFkBuckets::new(),
            alg_fk_buckets: FlatFkBuckets::new(),
            f_coeffs_f64,
            m_f64: poly.m.to_f64(),
            c1_f64: poly.rat_c1.max(1) as f64,
        }
    }
}

#[inline]
fn eval_poly_f64_cpu(coeffs: &[f64], a: f64, b: f64) -> f64 {
    let d = coeffs.len() - 1;
    let mut sum = 0.0f64;
    let mut b_pow = 1.0f64;
    let mut a_pows = [1.0f64; 8];
    for i in 1..=d {
        a_pows[i] = a_pows[i - 1] * a;
    }
    for i in (0..=d).rev() {
        sum += coeffs[i] * a_pows[i] * b_pow;
        b_pow *= b;
    }
    sum.abs().max(2.0)
}

/// Exact Franke-Kleinjung 2D Euclidean basis reduction helper with early exit when both
/// `j0 > max_j && j1 > max_j` (zero hits possible in `[1, max_j]`) and optional Gauss-Kuzmin
/// `q = 1, 2, 3` subtract fast paths!
#[inline(always)]
fn fk_reduce_basis<const USE_GK: bool>(
    r: u32,
    root_ij: u32,
    w: u32,
    max_j: u32,
) -> Option<(u32, u32, u32, u32)> {
    let (mut i0, mut j0) = (r, 0u32);
    let (mut m1, mut j1) = (r - root_ij, 1u32);
    loop {
        if i0 >= w {
            if m1 >= w {
                if USE_GK {
                    let m1_2 = m1.wrapping_shl(1);
                    if m1 < (1u32 << 30) && i0 < m1_2 {
                        i0 -= m1;
                        j0 += j1;
                    } else if m1 < (1u32 << 30) && i0 < m1_2.wrapping_add(m1) {
                        i0 -= m1_2;
                        j0 += j1.wrapping_shl(1);
                    } else if m1 < (1u32 << 30) && i0 < m1.wrapping_shl(2) {
                        i0 -= m1_2 + m1;
                        j0 += j1.wrapping_shl(1) + j1;
                    } else {
                        let q = i0 / m1;
                        i0 -= q * m1;
                        j0 += q * j1;
                    }
                } else {
                    let q = i0 / m1;
                    i0 -= q * m1;
                    j0 += q * j1;
                }
                if i0 == 0 {
                    break;
                }
            } else {
                let d = i0 - w;
                if USE_GK && m1 < (1u32 << 30) {
                    if d < m1 {
                        i0 -= m1;
                        j0 += j1;
                    } else if d < m1.wrapping_shl(1) {
                        i0 -= m1.wrapping_shl(1);
                        j0 += j1.wrapping_shl(1);
                    } else if d < m1.wrapping_shl(1).wrapping_add(m1) {
                        i0 -= m1.wrapping_shl(1) + m1;
                        j0 += j1.wrapping_shl(1) + j1;
                    } else {
                        let q = d / m1 + 1;
                        i0 -= q * m1;
                        j0 += q * j1;
                    }
                } else {
                    let q = d / m1 + 1;
                    i0 -= q * m1;
                    j0 += q * j1;
                }
                break;
            }
        }
        if m1 >= w {
            if i0 >= w {
                if USE_GK {
                    let i0_2 = i0.wrapping_shl(1);
                    if i0 < (1u32 << 30) && m1 < i0_2 {
                        m1 -= i0;
                        j1 += j0;
                    } else if i0 < (1u32 << 30) && m1 < i0_2.wrapping_add(i0) {
                        m1 -= i0_2;
                        j1 += j0.wrapping_shl(1);
                    } else if i0 < (1u32 << 30) && m1 < i0.wrapping_shl(2) {
                        m1 -= i0_2 + i0;
                        j1 += j0.wrapping_shl(1) + j0;
                    } else {
                        let q = m1 / i0;
                        m1 -= q * i0;
                        j1 += q * j0;
                    }
                } else {
                    let q = m1 / i0;
                    m1 -= q * i0;
                    j1 += q * j0;
                }
                if m1 == 0 {
                    break;
                }
            } else {
                let d = m1 - w;
                if USE_GK && i0 < (1u32 << 30) {
                    if d < i0 {
                        m1 -= i0;
                        j1 += j0;
                    } else if d < i0.wrapping_shl(1) {
                        m1 -= i0.wrapping_shl(1);
                        j1 += j0.wrapping_shl(1);
                    } else if d < i0.wrapping_shl(1).wrapping_add(i0) {
                        m1 -= i0.wrapping_shl(1) + i0;
                        j1 += j0.wrapping_shl(1) + j0;
                    } else {
                        let q = d / i0 + 1;
                        m1 -= q * i0;
                        j1 += q * j0;
                    }
                } else {
                    let q = d / i0 + 1;
                    m1 -= q * i0;
                    j1 += q * j0;
                }
                break;
            }
        } else {
            break;
        }
        if j0 > max_j && j1 > max_j {
            return None;
        }
    }
    if i0 == 0 || m1 == 0 || (j0 > max_j && j1 > max_j) {
        return None;
    }
    Some((i0, j0, m1, j1))
}

/// Zero-allocation CPU Franke-Kleinjung 2D lattice walk directly into flat-slab 16-bit (`u16`)
/// per-row buckets (1 KB L1D `lens` metadata, ZERO heap grow checks on hot pushes!).
#[inline]
fn fk_scatter_row_buckets_u16_inner<const USE_GK: bool>(
    r: u32,
    root_ij: u32,
    half_i: u32,
    max_j: u32,
    even_pack: bool,
    buckets: &mut FlatFkBuckets,
) {
    let w = half_i * 2;
    if root_ij == 0 {
        let x16 = half_i as u16;
        if even_pack {
            // `half_i` is even -> on even j, (even i, even j) has gcd >= 2 -> odd j ONLY!
            let mut j = 1usize;
            while j <= max_j as usize {
                buckets.push(j, x16);
                j += 2;
            }
        } else {
            for j in 1..=(max_j as usize) {
                buckets.push(j, x16);
            }
        }
        return;
    }
    let Some((i0, j0, m1, j1)) = fk_reduce_basis::<USE_GK>(r, root_ij, w, max_j) else {
        return;
    };
    let mut x = half_i;
    let mut j = 0u32;
    let lim_add = w - i0;
    // Keep speculative `if / else if / else` on the Sturmian FK walk: Firestorm's TAGE predictor
    // predicts this quasi-periodic sequence >93% accurately (1-cycle `x += i0` recurrence vs 6-cycle
    // CSEL data-dependency chain, which regressed CPU NEON -15% in N37!).
    loop {
        if x < lim_add {
            x += i0;
            j += j0;
        } else if x >= m1 {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if j > max_j {
            break;
        }
        if even_pack && (j & 1) == 0 {
            if (x & 1) != 0 {
                buckets.push(j as usize, (x >> 1) as u16);
            }
        } else {
            buckets.push(j as usize, x as u16);
        }
    }
}

#[inline]
fn fk_scatter_row_buckets_u16(
    r: u32,
    root_ij: u32,
    half_i: u32,
    max_j: u32,
    even_pack: bool,
    buckets: &mut FlatFkBuckets,
) {
    fk_scatter_row_buckets_u16_inner::<false>(r, root_ij, half_i, max_j, even_pack, buckets);
}

/// Zero-allocation CPU Franke-Kleinjung 2D lattice walk into 2-level L1D-striped `SlabFkBuckets`
/// (`<= 16` sequential write streams in L1D instead of 512 random row streams!).
#[inline]
fn fk_scatter_slab_buckets_u32<const USE_GK: bool>(
    r: u32,
    root_ij: u32,
    half_i: u32,
    max_j: u32,
    even_pack: bool,
    slabs: &mut SlabFkBuckets,
) {
    let w = half_i * 2;
    if root_ij == 0 {
        let x16 = half_i as u16;
        if even_pack {
            let mut j = 1usize;
            while j <= max_j as usize {
                slabs.push_hit(j, x16);
                j += 2;
            }
        } else {
            for j in 1..=(max_j as usize) {
                slabs.push_hit(j, x16);
            }
        }
        return;
    }
    let Some((i0, j0, m1, j1)) = fk_reduce_basis::<USE_GK>(r, root_ij, w, max_j) else {
        return;
    };
    let mut x = half_i;
    let mut j = 0u32;
    let lim_add = w - i0;
    loop {
        if x < lim_add {
            x += i0;
            j += j0;
        } else if x >= m1 {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if j > max_j {
            break;
        }
        if even_pack && (j & 1) == 0 {
            if (x & 1) != 0 {
                slabs.push_hit(j as usize, (x >> 1) as u16);
            }
        } else {
            slabs.push_hit(j as usize, x as u16);
        }
    }
}

/// 8x-unrolled monotonic-`lp` FK row-bucket applier: tests `(h0|...|h7) & 0x8000 == 0`
/// once per 8 hits (saturates Apple Firestorm 8-wide OoO issue + 3 L/S pipes!).
#[inline]
fn apply_fk_slice_u16(buf: &mut [u8], bucket: &[u16], lp: &mut u8) {
    let ptr = buf.as_mut_ptr();
    let mut cur_lp = *lp;
    let n = bucket.len();
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let h0 = *bucket.get_unchecked(i);
            let h1 = *bucket.get_unchecked(i + 1);
            let h2 = *bucket.get_unchecked(i + 2);
            let h3 = *bucket.get_unchecked(i + 3);
            let h4 = *bucket.get_unchecked(i + 4);
            let h5 = *bucket.get_unchecked(i + 5);
            let h6 = *bucket.get_unchecked(i + 6);
            let h7 = *bucket.get_unchecked(i + 7);
            if ((h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7) & 0x8000) == 0 {
                let p0 = ptr.add(h0 as usize);
                *p0 = (*p0).wrapping_add(cur_lp);
                let p1 = ptr.add(h1 as usize);
                *p1 = (*p1).wrapping_add(cur_lp);
                let p2 = ptr.add(h2 as usize);
                *p2 = (*p2).wrapping_add(cur_lp);
                let p3 = ptr.add(h3 as usize);
                *p3 = (*p3).wrapping_add(cur_lp);
                let p4 = ptr.add(h4 as usize);
                *p4 = (*p4).wrapping_add(cur_lp);
                let p5 = ptr.add(h5 as usize);
                *p5 = (*p5).wrapping_add(cur_lp);
                let p6 = ptr.add(h6 as usize);
                *p6 = (*p6).wrapping_add(cur_lp);
                let p7 = ptr.add(h7 as usize);
                *p7 = (*p7).wrapping_add(cur_lp);
                i += 8;
                continue;
            }
        }
        for _ in 0..8 {
            let h = unsafe { *bucket.get_unchecked(i) };
            if (h & 0x8000) != 0 {
                cur_lp = (h & 0xFF) as u8;
            } else {
                unsafe {
                    let p = ptr.add(h as usize);
                    *p = (*p).wrapping_add(cur_lp);
                }
            }
            i += 1;
        }
    }
    while i < n {
        let h = unsafe { *bucket.get_unchecked(i) };
        if (h & 0x8000) != 0 {
            cur_lp = (h & 0xFF) as u8;
        } else {
            unsafe {
                let p = ptr.add(h as usize);
                *p = (*p).wrapping_add(cur_lp);
            }
        }
        i += 1;
    }
    *lp = cur_lp;
}

#[inline]
fn apply_fk_bucket_u16(buf: &mut [u8], buckets: &FlatFkBuckets, j: usize) {
    let (main, ovf) = buckets.row_slices(j);
    let mut lp = 0u8;
    apply_fk_slice_u16(buf, main, &mut lp);
    if !ovf.is_empty() {
        apply_fk_slice_u16(buf, ovf, &mut lp);
    }
}

#[inline]
fn sieve_lat_large_single_seg(buf: &mut [u8], primes: &mut [LatPrime]) {
    let seg_len = buf.len();
    let ptr = buf.as_mut_ptr();
    for entry in primes.iter_mut() {
        let pos = entry.cur_pos as usize;
        if pos < seg_len {
            unsafe {
                let p = ptr.add(pos);
                *p = (*p).wrapping_add(entry.lp);
            }
        }
        let next = entry.cur_pos + entry.root_ij;
        entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
    }
}

/// Core single-special-q CPU NEON lattice sieve worker.
/// When `batch_slot == Some(slot_t)`, reads pre-inverted `root_ij` tables from
/// `scratch.rat_roots_batch` / `scratch.alg_roots_batch` (computed via 8x Montgomery batch inversion!).
#[allow(clippy::too_many_arguments)]
fn sieve_one_special_q_inner(
    qs: u64,
    sq: u64,
    lat: ((i64, i64), (i64, i64)),
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    half_i: i64,
    max_j: u64,
    fudge_bits: f64,
    stop: &AtomicBool,
    pause: Option<&(AtomicBool, Mutex<bool>, Condvar)>,
    scratch: &mut CpuSieveScratch,
    out_rels: &mut Vec<Relation>,
    verify: bool,
    batch_slot: Option<usize>,
) -> u64 {
    let total_w = (2 * half_i) as usize;
    let single_seg = total_w <= SEG_LEN;
    let buf_len = if single_seg { total_w } else { SEG_LEN };
    if scratch.rat_sieve.len() < buf_len + 64 {
        scratch.rat_sieve.resize(buf_len + 64, 0);
        scratch.alg_sieve.resize(buf_len + 64, 0);
    }

    let ((u0, u1), (v0, v1)) = lat;
    let half_u = half_i as u64;
    let seg_cut = buf_len as u64;
    let use_fk_cpu = single_seg && max_j <= 2048;
    let fk_cut = std::env::var("DSARHO_CPU_FK_CUT")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|v| v.max(seg_cut))
        .unwrap_or_else(|| seg_cut.saturating_mul(2));
    if use_fk_cpu {
        let need = (max_j as usize) + 1;
        // Tight Mertens estimate of FK hits/row for primes in [fk_cut, b_max] (+10% headroom + odd-line pad),
        // keeping per-thread working set compact while eliminating power-of-2 L1D/L2 set aliasing.
        let est_fk_cap = |b_max: u64, n_ideals: usize| -> usize {
            if b_max <= fk_cut || n_ideals == 0 {
                return 128;
            }
            let b_f = b_max as f64;
            let cut_f = fk_cut as f64;
            let mertens = (b_f.ln().ln() - cut_f.ln().ln()).max(0.01);
            let pi_est = (b_f / b_f.ln()).max(1.0);
            let density = (n_ideals as f64 / pi_est).clamp(0.85, 2.5);
            let est = ((buf_len as f64) * mertens * density * 1.10 + 128.0) as usize;
            est.clamp(128, 7680)
        };
        let rat_cap = est_fk_cap(fb.b_rat, fb.rat_primes.len());
        let alg_cap = est_fk_cap(fb.b_alg, fb.alg_ideals.len());
        scratch.rat_fk_buckets.reset(need, rat_cap);
        scratch.alg_fk_buckets.reset(need, alg_cap);
    }

    let use_crt_tiles = std::env::var_os("DSARHO_NO_ODD_NEON_TILE").is_none();
    let use_branchless = std::env::var_os("DSARHO_CPU_NO_BRANCHLESS").is_none();
    let use_even_pack = single_seg
        && (buf_len & 127) == 0
        && (half_i & 1) == 0
        && max_j >= 2
        && std::env::var("DSARHO_NO_EVEN_PACK").ok().as_deref() != Some("1")
        && (std::env::var("DSARHO_EVEN_PACK").ok().as_deref() == Some("1")
            || (use_fk_cpu && fb.b_alg >= 4_000_000));
    let half_k_u = half_u >> 1;
    let mid4_lo = ((seg_cut + 3) / 4).max(2048); // ceil(seg/4): 2..4 hits/row
    let mid4_hi = seg_cut / 2;                   // floor(seg/2)
    let mid2_lo = (seg_cut + 1) / 2;             // ceil(seg/2): 1..2 hits/row
    let max_j_u = max_j as usize;
    let n_rat = fb.rat_primes.len();
    let n_alg = fb.alg_ideals.len();

    scratch.rat_small.clear();
    scratch.rat_large.clear();
    scratch.rat_small_u16.clear();
    scratch.rat_mid4_u16.clear();
    scratch.rat_mid2_u16.clear();
    scratch.rat_med_u16.clear();
    scratch.rat_tiles.reset();
    scratch.rat_tiles_even.reset();
    let mut last_rat_fk_lp = 0xFFu8;
    for idx in 0..n_rat {
        let r = fb.rat_primes[idx];
        let recip = fb.rat_recip[idx];
        let root_opt = if let Some(slot_t) = batch_slot {
            let v = unsafe { *scratch.rat_roots_batch.get_unchecked(slot_t * n_rat + idx) };
            if v == u32::MAX { None } else { Some(v as u64) }
        } else {
            let s = fb.rat_m_mod[idx];
            let (cu, cv) = if s == PROJ_ROOT {
                (barrett_rem_i64(u1, r, recip), barrett_rem_i64(v1, r, recip))
            } else {
                let u0m = barrett_rem_i64(u0, r, recip);
                let u1m = barrett_rem_i64(u1, r, recip);
                let u1s = barrett_mod_u64(u1m * s, r, recip);
                let cu = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
                let v0m = barrett_rem_i64(v0, r, recip);
                let v1m = barrett_rem_i64(v1, r, recip);
                let v1s = barrett_mod_u64(v1m * s, r, recip);
                let cv = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                (cu, cv)
            };
            let cu_inv_opt = if r < (1u64 << 32) {
                mod_inv_u32_fast(cu as u32, r as u32).map(|x| x as u64)
            } else {
                mod_inv_u64(cu, r)
            };
            cu_inv_opt.map(|cu_inv| {
                let neg_cv = if cv == 0 { 0 } else { r - cv };
                barrett_mod_u64(neg_cv * cu_inv, r, recip)
            })
        };
        if let Some(root_ij) = root_opt {
            let lp = fb.rat_log[idx];
            if use_fk_cpu && r >= fk_cut {
                if lp != last_rat_fk_lp {
                    let sent = 0x8000u16 | (lp as u16);
                    scratch.rat_fk_buckets.push_sentinel_all(max_j_u, sent);
                    last_rat_fk_lp = lp;
                }
                fk_scatter_row_buckets_u16(
                    r as u32,
                    root_ij as u32,
                    half_i as u32,
                    max_j as u32,
                    use_even_pack,
                    &mut scratch.rat_fk_buckets,
                );
            } else {
                let half_m = if half_u < r { half_u } else { barrett_mod_u64(half_u, r, recip) };
                let sum = root_ij + half_m;
                let cur_pos = if sum >= r { sum - r } else { sum };
                let step_odd = if use_even_pack {
                    let s2 = root_ij + root_ij;
                    if s2 >= r { s2 - r } else { s2 }
                } else {
                    root_ij
                };
                if use_crt_tiles && r <= 19 {
                    let added_odd = scratch
                        .rat_tiles
                        .try_add(r as u32, step_odd as u32, cur_pos as u32, lp);
                    if added_odd {
                        if use_even_pack && (r & 1) == 1 {
                            let hk_m = half_k_u % r;
                            let mut kp = root_ij + hk_m + (r >> 1);
                            while kp >= r {
                                kp -= r;
                            }
                            let _ = scratch
                                .rat_tiles_even
                                .try_add(r as u32, root_ij as u32, kp as u32, lp);
                        }
                        continue;
                    }
                }
                if single_seg && r <= 65_535 {
                    let sp = SmallLatPrime {
                        r: r as u16,
                        root_ij: step_odd as u16,
                        cur_pos: cur_pos as u16,
                        lp,
                        _pad: 0,
                    };
                    if r >= seg_cut {
                        scratch.rat_med_u16.push(sp);
                    } else if r >= mid2_lo {
                        scratch.rat_mid2_u16.push(sp);
                    } else if r >= mid4_lo && r < mid4_hi {
                        scratch.rat_mid4_u16.push(sp);
                    } else {
                        scratch.rat_small_u16.push(sp);
                    }
                } else {
                    let lp_ent = LatPrime {
                        r: r as u32,
                        root_ij: step_odd as u32,
                        cur_pos: cur_pos as u32,
                        seg_pos: 0,
                        lp,
                    };
                    if single_seg && r >= seg_cut {
                        scratch.rat_large.push(lp_ent);
                    } else {
                        scratch.rat_small.push(lp_ent);
                    }
                }
            }
        }
    }
    scratch.rat_tiles.finalize();
    if use_even_pack {
        scratch.rat_tiles_even.finalize();
    }

    scratch.alg_small.clear();
    scratch.alg_large.clear();
    scratch.alg_small_u16.clear();
    scratch.alg_mid4_u16.clear();
    scratch.alg_mid2_u16.clear();
    scratch.alg_med_u16.clear();
    scratch.alg_tiles.reset();
    scratch.alg_tiles_even.reset();
    let mut last_alg_fk_lp = 0xFFu8;
    for (idx, &(r, s, lp)) in fb.alg_ideals.iter().enumerate() {
        let recip = fb.alg_recip[idx];
        let root_opt = if let Some(slot_t) = batch_slot {
            let v = unsafe { *scratch.alg_roots_batch.get_unchecked(slot_t * n_alg + idx) };
            if v == u32::MAX { None } else { Some(v as u64) }
        } else {
            let u0m = barrett_rem_i64(u0, r, recip);
            let u1m = barrett_rem_i64(u1, r, recip);
            let u1s = barrett_mod_u64(u1m * s, r, recip);
            let cu = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
            let cu_inv_opt = if r < (1u64 << 32) {
                mod_inv_u32_fast(cu as u32, r as u32).map(|x| x as u64)
            } else {
                mod_inv_u64(cu, r)
            };
            cu_inv_opt.map(|cu_inv| {
                let v0m = barrett_rem_i64(v0, r, recip);
                let v1m = barrett_rem_i64(v1, r, recip);
                let v1s = barrett_mod_u64(v1m * s, r, recip);
                let cv = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                let neg_cv = if cv == 0 { 0 } else { r - cv };
                barrett_mod_u64(neg_cv * cu_inv, r, recip)
            })
        };
        if let Some(root_ij) = root_opt {
            if use_fk_cpu && r >= fk_cut {
                if lp != last_alg_fk_lp {
                    let sent = 0x8000u16 | (lp as u16);
                    scratch.alg_fk_buckets.push_sentinel_all(max_j_u, sent);
                    last_alg_fk_lp = lp;
                }
                fk_scatter_row_buckets_u16(
                    r as u32,
                    root_ij as u32,
                    half_i as u32,
                    max_j as u32,
                    use_even_pack,
                    &mut scratch.alg_fk_buckets,
                );
            } else {
                let half_m = if half_u < r { half_u } else { barrett_mod_u64(half_u, r, recip) };
                let sum = root_ij + half_m;
                let cur_pos = if sum >= r { sum - r } else { sum };
                let step_odd = if use_even_pack {
                    let s2 = root_ij + root_ij;
                    if s2 >= r { s2 - r } else { s2 }
                } else {
                    root_ij
                };
                if use_crt_tiles && r <= 19 {
                    let added_odd = scratch
                        .alg_tiles
                        .try_add(r as u32, step_odd as u32, cur_pos as u32, lp);
                    if added_odd {
                        if use_even_pack && (r & 1) == 1 {
                            let hk_m = half_k_u % r;
                            let mut kp = root_ij + hk_m + (r >> 1);
                            while kp >= r {
                                kp -= r;
                            }
                            let _ = scratch
                                .alg_tiles_even
                                .try_add(r as u32, root_ij as u32, kp as u32, lp);
                        }
                        continue;
                    }
                }
                if single_seg && r <= 65_535 {
                    let sp = SmallLatPrime {
                        r: r as u16,
                        root_ij: step_odd as u16,
                        cur_pos: cur_pos as u16,
                        lp,
                        _pad: 0,
                    };
                    if r >= seg_cut {
                        scratch.alg_med_u16.push(sp);
                    } else if r >= mid2_lo {
                        scratch.alg_mid2_u16.push(sp);
                    } else if r >= mid4_lo && r < mid4_hi {
                        scratch.alg_mid4_u16.push(sp);
                    } else {
                        scratch.alg_small_u16.push(sp);
                    }
                } else {
                    let lp_ent = LatPrime {
                        r: r as u32,
                        root_ij: step_odd as u32,
                        cur_pos: cur_pos as u32,
                        seg_pos: 0,
                        lp,
                    };
                    if single_seg && r >= seg_cut {
                        scratch.alg_large.push(lp_ent);
                    } else {
                        scratch.alg_small.push(lp_ent);
                    }
                }
            }
        }
    }
    scratch.alg_tiles.finalize();
    if use_even_pack {
        scratch.alg_tiles_even.finalize();
    }

    let qs_log2 = (qs as f64).log2();
    let u0f = u0 as f64;
    let u1f = u1 as f64;
    let v0f = v0 as f64;
    let v1f = v1 as f64;
    let win_len = (buf_len / 8).max(64) & !63;
    let mut cached_thresh = [(0u8, 0u8); 16];
    let mut local_cands = 0u64;

    let j_step: u64 = if use_even_pack { 2 } else { 1 };
    let mut j = 1u64;
    while j <= max_j {
        if ((j - 1) & 15) == 0 {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if let Some((paused_flag, paused_mu, paused_cv)) = pause {
                if paused_flag.load(Ordering::Relaxed) {
                    let mut g = paused_mu.lock().unwrap();
                    while *g && !stop.load(Ordering::Relaxed) {
                        g = paused_cv.wait(g).unwrap();
                    }
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                }
            }
        }
        let jf = j as f64;
        if single_seg {
            scratch.rat_tiles.init_and_step_single(&mut scratch.rat_sieve[..buf_len]);
            if !scratch.rat_small_u16.is_empty() {
                sieve_small_u16_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_small_u16);
            }
            if use_branchless {
                if !scratch.rat_mid4_u16.is_empty() {
                    sieve_mid4_u16_branchless(&mut scratch.rat_sieve, buf_len, &mut scratch.rat_mid4_u16);
                }
                if !scratch.rat_mid2_u16.is_empty() {
                    sieve_mid2_u16_branchless(&mut scratch.rat_sieve, buf_len, &mut scratch.rat_mid2_u16);
                }
                if !scratch.rat_med_u16.is_empty() {
                    sieve_large_u16_branchless(&mut scratch.rat_sieve, buf_len, &mut scratch.rat_med_u16);
                }
            } else {
                if !scratch.rat_mid4_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_mid4_u16);
                }
                if !scratch.rat_mid2_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_mid2_u16);
                }
                if !scratch.rat_med_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_med_u16);
                }
            }
            if !scratch.rat_small.is_empty() {
                sieve_lat_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_small);
            }
            if !scratch.rat_large.is_empty() {
                sieve_lat_large_single_seg(&mut scratch.rat_sieve[..buf_len], &mut scratch.rat_large);
            }
            if use_fk_cpu {
                apply_fk_bucket_u16(&mut scratch.rat_sieve[..buf_len], &scratch.rat_fk_buckets, j as usize);
            }

            scratch.alg_tiles.init_and_step_single(&mut scratch.alg_sieve[..buf_len]);
            if !scratch.alg_small_u16.is_empty() {
                sieve_small_u16_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_small_u16);
            }
            if use_branchless {
                if !scratch.alg_mid4_u16.is_empty() {
                    sieve_mid4_u16_branchless(&mut scratch.alg_sieve, buf_len, &mut scratch.alg_mid4_u16);
                }
                if !scratch.alg_mid2_u16.is_empty() {
                    sieve_mid2_u16_branchless(&mut scratch.alg_sieve, buf_len, &mut scratch.alg_mid2_u16);
                }
                if !scratch.alg_med_u16.is_empty() {
                    sieve_large_u16_branchless(&mut scratch.alg_sieve, buf_len, &mut scratch.alg_med_u16);
                }
            } else {
                if !scratch.alg_mid4_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_mid4_u16);
                }
                if !scratch.alg_mid2_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_mid2_u16);
                }
                if !scratch.alg_med_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_med_u16);
                }
            }
            if !scratch.alg_small.is_empty() {
                sieve_lat_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_small);
            }
            if !scratch.alg_large.is_empty() {
                sieve_lat_large_single_seg(&mut scratch.alg_sieve[..buf_len], &mut scratch.alg_large);
            }
            if use_fk_cpu {
                apply_fk_bucket_u16(&mut scratch.alg_sieve[..buf_len], &scratch.alg_fk_buckets, j as usize);
            }

            let reuse_thresh = if use_even_pack {
                j >= 65 && ((j - 1) & 2) == 2
            } else {
                j >= 64 && (j & 1) == 1
            };
            let mut w0 = 0usize;
            let mut w_idx = 0usize;
            while w0 < buf_len {
                let w1 = (w0 + win_len).min(buf_len);
                let (r_thresh, a_thresh) = if reuse_thresh && w_idx < 16 {
                    cached_thresh[w_idx]
                } else {
                    let i_mid = (-half_i + ((w0 + w1) / 2) as i64) as f64;
                    let mut af = i_mid * u0f + jf * v0f;
                    let mut bf = i_mid * u1f + jf * v1f;
                    if bf < 0.0 {
                        af = -af;
                        bf = -bf;
                    }
                    let bf_safe = bf.max(1.0);
                    let rat_est = (af * scratch.c1_f64 - bf_safe * scratch.m_f64).abs().max(2.0);
                    let alg_est = eval_poly_f64_cpu(&scratch.f_coeffs_f64, af, bf_safe);
                    let rt = norm_threshold(
                        rat_est.log2(),
                        fb.lp_bound,
                        fb.max_lps,
                        fb.log_scale,
                        fudge_bits,
                    );
                    let at = norm_threshold(
                        (alg_est.log2() - qs_log2).max(1.0),
                        fb.lp_bound,
                        fb.max_lps,
                        fb.log_scale,
                        fudge_bits,
                    );
                    if w_idx < 16 {
                        cached_thresh[w_idx] = (rt, at);
                    }
                    (rt, at)
                };
                w_idx += 1;

                scratch.hits.clear();
                scan_dual_threshold(
                    &scratch.rat_sieve[w0..w1],
                    &scratch.alg_sieve[w0..w1],
                    r_thresh,
                    a_thresh,
                    &mut scratch.hits,
                );
                for &rel_pos in &scratch.hits {
                    let i_val = -half_i + ((w0 + rel_pos) as i64);
                    if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                        continue;
                    }
                    local_cands += 1;
                    if !verify {
                        continue;
                    }
                    let mut a = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                    let mut b = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                    if b == 0 {
                        continue;
                    }
                    if b < 0 {
                        a = -a;
                        b = -b;
                    }
                    if a < i64::MIN as i128 || a > i64::MAX as i128 || b > u64::MAX as i128 {
                        continue;
                    }
                    if let Some(rel) =
                        verify_candidate(a as i64, b as u64, poly, fb, q, Some((qs, sq)))
                    {
                        out_rels.push(rel);
                    }
                }
                w0 = w1;
            }
        } else {
            scratch.rat_tiles.begin_multi_seg_row();
            scratch.alg_tiles.begin_multi_seg_row();
            for entry in &mut scratch.rat_small {
                entry.seg_pos = entry.cur_pos;
                let next = entry.cur_pos + entry.root_ij;
                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
            }
            for entry in &mut scratch.alg_small {
                entry.seg_pos = entry.cur_pos;
                let next = entry.cur_pos + entry.root_ij;
                entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
            }
            let mut seg_start = -half_i;
            while seg_start < half_i {
                let seg_len = ((half_i - seg_start) as usize).min(SEG_LEN);
                let i_mid = (seg_start + (seg_len as i64) / 2) as f64;
                let mut af = i_mid * u0f + jf * v0f;
                let mut bf = i_mid * u1f + jf * v1f;
                if bf < 0.0 {
                    af = -af;
                    bf = -bf;
                }
                let bf_safe = bf.max(1.0);
                let rat_est = (af * scratch.c1_f64 - bf_safe * scratch.m_f64).abs().max(2.0);
                let alg_est = eval_poly_f64_cpu(&scratch.f_coeffs_f64, af, bf_safe);
                let r_thresh = norm_threshold(
                    rat_est.log2(),
                    fb.lp_bound,
                    fb.max_lps,
                    fb.log_scale,
                    fudge_bits,
                );
                let a_thresh = norm_threshold(
                    (alg_est.log2() - qs_log2).max(1.0),
                    fb.lp_bound,
                    fb.max_lps,
                    fb.log_scale,
                    fudge_bits,
                );
                scratch.rat_tiles.init_and_step_multi_seg(&mut scratch.rat_sieve[..seg_len]);
                scratch.alg_tiles.init_and_step_multi_seg(&mut scratch.alg_sieve[..seg_len]);
                sieve_lat_multi_seg(&mut scratch.rat_sieve[..seg_len], &mut scratch.rat_small);
                sieve_lat_multi_seg(&mut scratch.alg_sieve[..seg_len], &mut scratch.alg_small);
                scratch.hits.clear();
                scan_dual_threshold(
                    &scratch.rat_sieve[..seg_len],
                    &scratch.alg_sieve[..seg_len],
                    r_thresh,
                    a_thresh,
                    &mut scratch.hits,
                );
                for &pos in &scratch.hits {
                    let i_val = seg_start + (pos as i64);
                    if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                        continue;
                    }
                    local_cands += 1;
                    if !verify {
                        continue;
                    }
                    let mut a = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                    let mut b = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                    if b == 0 {
                        continue;
                    }
                    if b < 0 {
                        a = -a;
                        b = -b;
                    }
                    if a < i64::MIN as i128 || a > i64::MAX as i128 || b > u64::MAX as i128 {
                        continue;
                    }
                    if let Some(rel) =
                        verify_candidate(a as i64, b as u64, poly, fb, q, Some((qs, sq)))
                    {
                        out_rels.push(rel);
                    }
                }
                seg_start += seg_len as i64;
            }
        }
        j += j_step;
    }

    // Track #4 Pass 2: Even-j Odd-i Half-Row Packed CPU Sieve (`j = 2, 4, ..., max_j`, HALF buffer width!)
    // Skips 100% of dead (even i, even j) pairs, halves NEON CRT init/scan, halves FK hits,
    // and promotes mid4->mid2 and mid2->large branchless 4x-unrolled!
    if use_even_pack && !stop.load(Ordering::Relaxed) {
        let half_len = buf_len >> 1;
        let half_win_len = (half_len / 8).max(64) & !63;
        let convert_u16_odd_gt_hk = |v: &mut [SmallLatPrime]| {
            // Fast path for r >= half_k_u (mid4/mid2/med): all odd, zero divisions, zero retain copy!
            for e in v.iter_mut() {
                let r = e.r as u64;
                let s2 = e.root_ij as u64;
                let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                let mut kp = root + half_k_u + (r >> 1);
                if kp >= r {
                    kp -= r;
                }
                if kp >= r {
                    kp -= r;
                }
                e.root_ij = root as u16;
                e.cur_pos = kp as u16;
            }
        };
        let convert_u16 = |v: &mut Vec<SmallLatPrime>| {
            v.retain_mut(|e| {
                let r = e.r as u64;
                if (r & 1) == 0 {
                    return false;
                }
                let s2 = e.root_ij as u64;
                let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                let hk_m = if half_k_u < r { half_k_u } else { half_k_u % r };
                let mut kp = root + hk_m + (r >> 1);
                while kp >= r {
                    kp -= r;
                }
                e.root_ij = root as u16;
                e.cur_pos = kp as u16;
                true
            });
        };
        let convert_lat = |v: &mut Vec<LatPrime>| {
            v.retain_mut(|e| {
                let r = e.r as u64;
                if (r & 1) == 0 {
                    return false;
                }
                let s2 = e.root_ij as u64;
                let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                let hk_m = if half_k_u < r { half_k_u } else { half_k_u % r };
                let mut kp = root + hk_m + (r >> 1);
                while kp >= r {
                    kp -= r;
                }
                e.root_ij = root as u32;
                e.cur_pos = kp as u32;
                true
            });
        };
        convert_u16(&mut scratch.rat_small_u16);
        if mid4_lo > half_k_u {
            convert_u16_odd_gt_hk(&mut scratch.rat_mid4_u16);
        } else {
            convert_u16(&mut scratch.rat_mid4_u16);
        }
        convert_u16_odd_gt_hk(&mut scratch.rat_mid2_u16);
        convert_u16_odd_gt_hk(&mut scratch.rat_med_u16);
        convert_lat(&mut scratch.rat_small);
        convert_lat(&mut scratch.rat_large);
        convert_u16(&mut scratch.alg_small_u16);
        if mid4_lo > half_k_u {
            convert_u16_odd_gt_hk(&mut scratch.alg_mid4_u16);
        } else {
            convert_u16(&mut scratch.alg_mid4_u16);
        }
        convert_u16_odd_gt_hk(&mut scratch.alg_mid2_u16);
        convert_u16_odd_gt_hk(&mut scratch.alg_med_u16);
        convert_lat(&mut scratch.alg_small);
        convert_lat(&mut scratch.alg_large);

        let mut j_ev = 2u64;
        while j_ev <= max_j {
            if (j_ev & 15) == 0 {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if let Some((paused_flag, paused_mu, paused_cv)) = pause {
                    if paused_flag.load(Ordering::Relaxed) {
                        let mut g = paused_mu.lock().unwrap();
                        while *g && !stop.load(Ordering::Relaxed) {
                            g = paused_cv.wait(g).unwrap();
                        }
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                }
            }
            let jf = j_ev as f64;
            scratch.rat_tiles_even.init_and_step_single(&mut scratch.rat_sieve[..half_len]);
            if !scratch.rat_small_u16.is_empty() {
                sieve_small_u16_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_small_u16);
            }
            if use_branchless {
                if !scratch.rat_mid4_u16.is_empty() {
                    // `r >= buf_len/4 == half_len/2` -> at most 2 hits/row in half_len!
                    sieve_mid2_u16_branchless(&mut scratch.rat_sieve, half_len, &mut scratch.rat_mid4_u16);
                }
                if !scratch.rat_mid2_u16.is_empty() {
                    // `r >= buf_len/2 == half_len` -> at most 1 hit/row in half_len (4x unrolled)!
                    sieve_large_u16_branchless(&mut scratch.rat_sieve, half_len, &mut scratch.rat_mid2_u16);
                }
                if !scratch.rat_med_u16.is_empty() {
                    sieve_large_u16_branchless(&mut scratch.rat_sieve, half_len, &mut scratch.rat_med_u16);
                }
            } else {
                if !scratch.rat_mid4_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_mid4_u16);
                }
                if !scratch.rat_mid2_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_mid2_u16);
                }
                if !scratch.rat_med_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_med_u16);
                }
            }
            if !scratch.rat_small.is_empty() {
                sieve_lat_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_small);
            }
            if !scratch.rat_large.is_empty() {
                sieve_lat_large_single_seg(&mut scratch.rat_sieve[..half_len], &mut scratch.rat_large);
            }
            if use_fk_cpu {
                apply_fk_bucket_u16(&mut scratch.rat_sieve[..half_len], &scratch.rat_fk_buckets, j_ev as usize);
            }

            scratch.alg_tiles_even.init_and_step_single(&mut scratch.alg_sieve[..half_len]);
            if !scratch.alg_small_u16.is_empty() {
                sieve_small_u16_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_small_u16);
            }
            if use_branchless {
                if !scratch.alg_mid4_u16.is_empty() {
                    sieve_mid2_u16_branchless(&mut scratch.alg_sieve, half_len, &mut scratch.alg_mid4_u16);
                }
                if !scratch.alg_mid2_u16.is_empty() {
                    sieve_large_u16_branchless(&mut scratch.alg_sieve, half_len, &mut scratch.alg_mid2_u16);
                }
                if !scratch.alg_med_u16.is_empty() {
                    sieve_large_u16_branchless(&mut scratch.alg_sieve, half_len, &mut scratch.alg_med_u16);
                }
            } else {
                if !scratch.alg_mid4_u16.is_empty() {
                    sieve_mid_u16_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_mid4_u16);
                }
                if !scratch.alg_mid2_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_mid2_u16);
                }
                if !scratch.alg_med_u16.is_empty() {
                    sieve_large_u16_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_med_u16);
                }
            }
            if !scratch.alg_small.is_empty() {
                sieve_lat_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_small);
            }
            if !scratch.alg_large.is_empty() {
                sieve_lat_large_single_seg(&mut scratch.alg_sieve[..half_len], &mut scratch.alg_large);
            }
            if use_fk_cpu {
                apply_fk_bucket_u16(&mut scratch.alg_sieve[..half_len], &scratch.alg_fk_buckets, j_ev as usize);
            }

            let reuse_thresh = j_ev >= 66 && (j_ev & 2) == 2;
            let mut w0 = 0usize;
            let mut w_idx = 0usize;
            while w0 < half_len {
                let w1 = (w0 + half_win_len).min(half_len);
                let (r_thresh, a_thresh) = if reuse_thresh && w_idx < 16 {
                    cached_thresh[w_idx]
                } else {
                    let i_mid = (-half_i + (w0 + w1) as i64) as f64;
                    let mut af = i_mid * u0f + jf * v0f;
                    let mut bf = i_mid * u1f + jf * v1f;
                    if bf < 0.0 {
                        af = -af;
                        bf = -bf;
                    }
                    let bf_safe = bf.max(1.0);
                    let rat_est = (af * scratch.c1_f64 - bf_safe * scratch.m_f64).abs().max(2.0);
                    let alg_est = eval_poly_f64_cpu(&scratch.f_coeffs_f64, af, bf_safe);
                    let rt = norm_threshold(
                        rat_est.log2(),
                        fb.lp_bound,
                        fb.max_lps,
                        fb.log_scale,
                        fudge_bits,
                    );
                    let at = norm_threshold(
                        (alg_est.log2() - qs_log2).max(1.0),
                        fb.lp_bound,
                        fb.max_lps,
                        fb.log_scale,
                        fudge_bits,
                    );
                    if w_idx < 16 {
                        cached_thresh[w_idx] = (rt, at);
                    }
                    (rt, at)
                };
                w_idx += 1;

                scratch.hits.clear();
                scan_dual_threshold(
                    &scratch.rat_sieve[w0..w1],
                    &scratch.alg_sieve[w0..w1],
                    r_thresh,
                    a_thresh,
                    &mut scratch.hits,
                );
                for &rel_pos in &scratch.hits {
                    let k_pos = w0 + rel_pos;
                    let i_val = -half_i + ((2 * k_pos + 1) as i64);
                    if gcd_u64(i_val.unsigned_abs(), j_ev) != 1 {
                        continue;
                    }
                    local_cands += 1;
                    if !verify {
                        continue;
                    }
                    let mut a = (i_val as i128) * (u0 as i128) + (j_ev as i128) * (v0 as i128);
                    let mut b = (i_val as i128) * (u1 as i128) + (j_ev as i128) * (v1 as i128);
                    if b == 0 {
                        continue;
                    }
                    if b < 0 {
                        a = -a;
                        b = -b;
                    }
                    if a < i64::MIN as i128 || a > i64::MAX as i128 || b > u64::MAX as i128 {
                        continue;
                    }
                    if let Some(rel) =
                        verify_candidate(a as i64, b as u64, poly, fb, q, Some((qs, sq)))
                    {
                        out_rels.push(rel);
                    }
                }
                w0 = w1;
            }
            j_ev += 2;
        }
    }
    local_cands
}

/// Sieve ONE algebraic special-q ideal `(qs, sq)` on CPU using L1-resident NEON scanning,
/// pure-`f64` norm thresholds, branchless CSEL sieve, and cooperative pause/early-stop checking!
#[allow(clippy::too_many_arguments)]
pub(crate) fn sieve_one_special_q_cpu(
    qs: u64,
    sq: u64,
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    half_i: i64,
    max_j: u64,
    fudge_bits: f64,
    stop: &AtomicBool,
    pause: Option<&(AtomicBool, Mutex<bool>, Condvar)>,
    scratch: &mut CpuSieveScratch,
    out_rels: &mut Vec<Relation>,
    verify: bool,
) -> u64 {
    let lat = gauss_reduce_2d_skewed(qs, sq, poly.skewness);
    sieve_one_special_q_inner(
        qs, sq, lat, poly, fb, q, half_i, max_j, fudge_bits, stop, pause, scratch, out_rels,
        verify, None,
    )
}

/// Sieve a batch of special-q ideals on CPU using `k <= 8` **Montgomery Batch-Inversion**
/// (`1` `mod_inv_u32_fast` + `3*(k-1)` Barrett muls per FB prime across `k` lattices -> `8x` fewer
/// UDIV inversions and `8x` fewer FB memory loads!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sieve_batch_special_q_cpu(
    sqs: &[(u64, u64)],
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    half_i: i64,
    max_j: u64,
    fudge_bits: f64,
    stop: &AtomicBool,
    pause: Option<&(AtomicBool, Mutex<bool>, Condvar)>,
    scratch: &mut CpuSieveScratch,
    out_rels: &mut Vec<Relation>,
    verify: bool,
) -> u64 {
    let all_u32 = fb.b_rat < (1u64 << 32) && fb.b_alg < (1u64 << 32);
    let disable_batch = std::env::var_os("DSARHO_CPU_NO_BATCH_INV").is_some();
    if !all_u32 || disable_batch || sqs.len() <= 1 {
        let mut total = 0u64;
        for &(qs, sq) in sqs {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            total += sieve_one_special_q_cpu(
                qs, sq, poly, fb, q, half_i, max_j, fudge_bits, stop, pause, scratch, out_rels,
                verify,
            );
        }
        return total;
    }

    let n_rat = fb.rat_primes.len();
    let n_alg = fb.alg_ideals.len();
    let mut total = 0u64;

    for chunk in sqs.chunks(8) {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let k = chunk.len();
        if k == 1 {
            let (qs, sq) = chunk[0];
            total += sieve_one_special_q_cpu(
                qs, sq, poly, fb, q, half_i, max_j, fudge_bits, stop, pause, scratch, out_rels,
                verify,
            );
            continue;
        }

        let mut lats = [((0i64, 0i64), (0i64, 0i64)); 8];
        for (t, &(qs, sq)) in chunk.iter().enumerate() {
            lats[t] = gauss_reduce_2d_skewed(qs, sq, poly.skewness);
        }

        if scratch.rat_roots_batch.len() < k * n_rat {
            scratch.rat_roots_batch.resize(k * n_rat, u32::MAX);
        }
        if scratch.alg_roots_batch.len() < k * n_alg {
            scratch.alg_roots_batch.resize(k * n_alg, u32::MAX);
        }

        let mut cus = [0u64; 8];
        let mut cvs = [0u64; 8];
        let mut invs = [0u64; 8];
        // Fused signed i64 `(u0 - u1 * s) mod r` cuts 64x64->128-bit UMULH Barrett reductions 3.0x
        // (6 -> 2 per prime-lattice!) whenever `|u0|,|v0| < 2^60` and `|u1|,|v1| * max_b < 2^60`!
        let max_b = fb.b_rat.max(fb.b_alg) as i128;
        let fast_i64_xform = (0..k).all(|t| {
            let ((u0, u1), (v0, v1)) = lats[t];
            (u0 as i128).abs() < (1i128 << 60)
                && (v0 as i128).abs() < (1i128 << 60)
                && (u1 as i128).abs() * max_b < (1i128 << 60)
                && (v1 as i128).abs() * max_b < (1i128 << 60)
        });

        // 1. Batched k-way Montgomery inversion across all rational FB primes
        for idx in 0..n_rat {
            let r = fb.rat_primes[idx];
            let s = fb.rat_m_mod[idx];
            let recip = fb.rat_recip[idx];
            if s == PROJ_ROOT {
                for t in 0..k {
                    let ((_, u1), (_, v1)) = lats[t];
                    cus[t] = barrett_rem_i64(u1, r, recip);
                    cvs[t] = barrett_rem_i64(v1, r, recip);
                }
            } else if fast_i64_xform {
                let si = s as i64;
                for t in 0..k {
                    let ((u0, u1), (v0, v1)) = lats[t];
                    cus[t] = barrett_rem_i64(u0.wrapping_sub(u1.wrapping_mul(si)), r, recip);
                    cvs[t] = barrett_rem_i64(v0.wrapping_sub(v1.wrapping_mul(si)), r, recip);
                }
            } else {
                for t in 0..k {
                    let ((u0, u1), (v0, v1)) = lats[t];
                    let u0m = barrett_rem_i64(u0, r, recip);
                    let u1m = barrett_rem_i64(u1, r, recip);
                    let u1s = barrett_mod_u64(u1m * s, r, recip);
                    cus[t] = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
                    let v0m = barrett_rem_i64(v0, r, recip);
                    let v1m = barrett_rem_i64(v1, r, recip);
                    let v1s = barrett_mod_u64(v1m * s, r, recip);
                    cvs[t] = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                }
            }
            batch_inv_mod_r_u32(&cus[..k], r, recip, &mut invs[..k]);
            for t in 0..k {
                let val = if cus[t] == 0 || invs[t] == 0 {
                    u32::MAX
                } else {
                    let neg_cv = if cvs[t] == 0 { 0 } else { r - cvs[t] };
                    barrett_mod_u64(neg_cv * invs[t], r, recip) as u32
                };
                unsafe {
                    *scratch.rat_roots_batch.get_unchecked_mut(t * n_rat + idx) = val;
                }
            }
        }

        // 2. Batched k-way Montgomery inversion across all algebraic FB ideals
        for (idx, &(r, s, _)) in fb.alg_ideals.iter().enumerate() {
            let recip = fb.alg_recip[idx];
            if fast_i64_xform {
                let si = s as i64;
                for t in 0..k {
                    let ((u0, u1), (v0, v1)) = lats[t];
                    cus[t] = barrett_rem_i64(u0.wrapping_sub(u1.wrapping_mul(si)), r, recip);
                    cvs[t] = barrett_rem_i64(v0.wrapping_sub(v1.wrapping_mul(si)), r, recip);
                }
            } else {
                for t in 0..k {
                    let ((u0, u1), (v0, v1)) = lats[t];
                    let u0m = barrett_rem_i64(u0, r, recip);
                    let u1m = barrett_rem_i64(u1, r, recip);
                    let u1s = barrett_mod_u64(u1m * s, r, recip);
                    cus[t] = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
                    let v0m = barrett_rem_i64(v0, r, recip);
                    let v1m = barrett_rem_i64(v1, r, recip);
                    let v1s = barrett_mod_u64(v1m * s, r, recip);
                    cvs[t] = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                }
            }
            batch_inv_mod_r_u32(&cus[..k], r, recip, &mut invs[..k]);
            for t in 0..k {
                let val = if cus[t] == 0 || invs[t] == 0 {
                    u32::MAX
                } else {
                    let neg_cv = if cvs[t] == 0 { 0 } else { r - cvs[t] };
                    barrett_mod_u64(neg_cv * invs[t], r, recip) as u32
                };
                unsafe {
                    *scratch.alg_roots_batch.get_unchecked_mut(t * n_alg + idx) = val;
                }
            }
        }

        // 3. Sieve each of the k special-qs using the pre-inverted root tables
        for (t, &(qs, sq)) in chunk.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            total += sieve_one_special_q_inner(
                qs,
                sq,
                lats[t],
                poly,
                fb,
                q,
                half_i,
                max_j,
                fudge_bits,
                stop,
                pause,
                scratch,
                out_rels,
                verify,
                Some(t),
            );
        }
    }
    total
}

/// Multi-core NEON CPU special-q lattice sieve throughput benchmark (for `--bench-nfs1024`).
/// Returns `(elapsed_secs, total_cands)`.
pub fn bench_cpu_special_q_batch(
    poly: &PolySelection,
    fb: &FactorBase,
    q: &BigUint,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    threads: usize,
) -> (f64, u64) {
    let t0 = Instant::now();
    let stop = AtomicBool::new(false);
    let next_q = AtomicUsize::new(0);
    let total_cands = AtomicU64::new(0);
    let buf_len = ((2 * half_i) as usize).min(SEG_LEN);
    let n_t = threads.max(1).min(special_qs.len().max(1));
    // Heterogeneous 8P+2E-aware batch size: keeps slow E-cores from straggling while enabling
    // 2x-8x Montgomery batch inversion in steady state (and exact 3x on 8 homogenous P-cores!).
    let chunk_k = if special_qs.len() >= 8 * n_t {
        8
    } else if special_qs.len() >= 5 * n_t || (n_t <= 8 && special_qs.len() == 4 * n_t) {
        4
    } else if n_t <= 8 && special_qs.len() == 3 * n_t {
        3
    } else if special_qs.len() >= 2 * n_t {
        2
    } else {
        1
    };

    thread::scope(|s| {
        for _ in 0..n_t {
            let stop_ref = &stop;
            let next_ref = &next_q;
            let cands_ref = &total_cands;
            s.spawn(move || {
                let mut scratch = CpuSieveScratch::new(poly, fb, buf_len);
                let mut dummy_rels = Vec::new();
                loop {
                    let qi = next_ref.fetch_add(chunk_k, Ordering::Relaxed);
                    if qi >= special_qs.len() {
                        break;
                    }
                    let q_end = (qi + chunk_k).min(special_qs.len());
                    let c = sieve_batch_special_q_cpu(
                        &special_qs[qi..q_end],
                        poly,
                        fb,
                        q,
                        half_i,
                        max_j as u64,
                        5.0,
                        stop_ref,
                        None,
                        &mut scratch,
                        &mut dummy_rels,
                        false,
                    );
                    cands_ref.fetch_add(c, Ordering::Relaxed);
                }
            });
        }
    });

    (t0.elapsed().as_secs_f64(), total_cands.load(Ordering::Relaxed))
}

/// Round 11 Breakthrough #3: 10-Core Apple Firestorm CPU NEON + CRT Small-Tile + Branchless +
/// 8x Montgomery Batch-Inv + FK-Bucket Single-Side `f`-Only Lattice Sieve!
///
/// Designed to run CONCURRENTLY on all freed CPU cores alongside the Metal GPU `JL(5,4)` `f`-Only
/// sieve (disjoint special-q slices!), returning `(a, b, qs)` candidates identical in format to
/// `MetalSieveEngine::sieve_side0_only_batch_cands` so both streams merge directly into `MetalGPrefilter`!
#[allow(clippy::too_many_arguments)]
pub fn sieve_side0_only_batch_cpu_neon(
    f: &crate::nfs::poly::PolyI,
    skewness: f64,
    side0_ideals: &[(u64, u64, u8)],
    side0_proj_primes: &[u64],
    side0_prime_pows: &[(u64, u64, u64)],
    b0: u64,
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    threads: usize,
) -> Vec<(i64, u64, u64)> {
    sieve_side0_only_batch_cpu_neon_ex(
        f, skewness, side0_ideals, side0_proj_primes, side0_prime_pows,
        b0, lp_bound, max_lps, log_scale, special_qs, half_i, max_j, fudge_bits, false, threads,
    )
}

/// Precomputed Side-0 factor base with Barrett reciprocals sorted by `r` — built ONCE in
/// parallel and reused across all CPU NEON `f`-only sieve batches (eliminates ~20 ms of
/// single-threaded `u64::MAX / r` divisions & sorting per batch at true 1024-bit `B_0 = 4M`!).
pub struct PreparedSide0Fb {
    flat_primes: Vec<(u64, u64, u8, u64)>,
    f_coeffs_f64: Vec<f64>,
    max_b: u64,
    // Round 18 Item 2: Reusable per-thread `FlatFkBuckets` pool eliminating ~150-250 MB/cyc
    // macOS mmap/vm_fault/munmap page-fault churn across concurrent CPU+GPU sieve batches!
    fk_pool: std::sync::Mutex<Vec<FlatFkBuckets>>,
}

impl PreparedSide0Fb {
    pub fn new(
        f: &crate::nfs::poly::PolyI,
        side0_ideals: &[(u64, u64, u8)],
        side0_proj_primes: &[u64],
        b0: u64,
        log_scale: f64,
        threads: usize,
    ) -> Self {
        let n_id = side0_ideals.len();
        let mut flat_primes: Vec<(u64, u64, u8, u64)> = if n_id >= 16_384 && threads > 1 {
            let n_t = threads.min(8).max(1);
            let ch = (n_id + n_t - 1) / n_t;
            let parts: Vec<Vec<(u64, u64, u8, u64)>> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(n_t);
                for chunk in side0_ideals.chunks(ch.max(1)) {
                    hs.push(s.spawn(move || {
                        let mut loc = Vec::with_capacity(chunk.len());
                        for &(r, sr, lp) in chunk {
                            let recip = if r > 0 { u64::MAX / r } else { 0 };
                            loc.push((r, sr, lp, recip));
                        }
                        loc
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            let mut merged = Vec::with_capacity(n_id + side0_proj_primes.len());
            for p in parts {
                merged.extend(p);
            }
            merged
        } else {
            let mut v = Vec::with_capacity(n_id + side0_proj_primes.len());
            for &(r, sr, lp) in side0_ideals {
                let recip = if r > 0 { u64::MAX / r } else { 0 };
                v.push((r, sr, lp, recip));
            }
            v
        };
        for &r in side0_proj_primes {
            let lp = ((r as f64).log2() * log_scale).round().clamp(1.0, 250.0) as u8;
            let recip = if r > 0 { u64::MAX / r } else { 0 };
            flat_primes.push((r, PROJ_ROOT, lp, recip));
        }
        if !flat_primes.windows(2).all(|w| w[0].0 <= w[1].0) {
            flat_primes.sort_unstable_by_key(|e| e.0);
        }
        let f_coeffs_f64: Vec<f64> = f
            .coeffs
            .iter()
            .map(|c| {
                let v = c.mag.to_f64();
                if c.neg { -v } else { v }
            })
            .collect();
        let max_b = flat_primes.last().map_or(1u64, |e| e.0).max(b0);
        Self {
            flat_primes,
            f_coeffs_f64,
            max_b,
            fk_pool: std::sync::Mutex::new(Vec::new()),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sieve_side0_only_batch_cpu_neon_ex(
    f: &crate::nfs::poly::PolyI,
    skewness: f64,
    side0_ideals: &[(u64, u64, u8)],
    side0_proj_primes: &[u64],
    side0_prime_pows: &[(u64, u64, u64)],
    b0: u64,
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    q_on_side0: bool,
    threads: usize,
) -> Vec<(i64, u64, u64)> {
    if special_qs.is_empty() || half_i <= 0 || max_j == 0 {
        return Vec::new();
    }
    let prep = PreparedSide0Fb::new(f, side0_ideals, side0_proj_primes, b0, log_scale, threads);
    sieve_side0_only_batch_cpu_neon_prepared(
        &prep,
        skewness,
        side0_prime_pows,
        lp_bound,
        max_lps,
        log_scale,
        special_qs,
        half_i,
        max_j,
        fudge_bits,
        q_on_side0,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sieve_side0_only_batch_cpu_neon_prepared(
    prep: &PreparedSide0Fb,
    skewness: f64,
    side0_prime_pows: &[(u64, u64, u64)],
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    q_on_side0: bool,
    threads: usize,
) -> Vec<(i64, u64, u64)> {
    let ep_opt = match std::env::var("DSARHO_CPU_FONLY_EVEN_PACK").ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    };
    sieve_side0_only_batch_cpu_neon_prepared_ep(
        prep, skewness, side0_prime_pows, lp_bound, max_lps, log_scale,
        special_qs, half_i, max_j, fudge_bits, q_on_side0, ep_opt, threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sieve_side0_only_batch_cpu_neon_prepared_ep(
    prep: &PreparedSide0Fb,
    skewness: f64,
    side0_prime_pows: &[(u64, u64, u64)],
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    q_on_side0: bool,
    even_pack_opt: Option<bool>,
    threads: usize,
) -> Vec<(i64, u64, u64)> {
    let use_gk = std::env::var("DSARHO_CPU_GK").ok().as_deref() == Some("1");
    let (ab, _, _) = if use_gk {
        sieve_side0_only_batch_cpu_neon_prepared_inner::<true, false>(
            prep, skewness, side0_prime_pows, lp_bound, max_lps, log_scale,
            special_qs, half_i, max_j, fudge_bits, q_on_side0, even_pack_opt, threads,
        )
    } else {
        sieve_side0_only_batch_cpu_neon_prepared_inner::<false, false>(
            prep, skewness, side0_prime_pows, lp_bound, max_lps, log_scale,
            special_qs, half_i, max_j, fudge_bits, q_on_side0, even_pack_opt, threads,
        )
    };
    ab
}

/// Round 17 Step 3: 10-Core CPU NEON `even_pack` `f`-Sieve returning compact lattice-`(q_local, i, j)`
/// candidates + per-q `(u0, u1, v0, v1, qs)` lattices to feed DIRECTLY into Round 17's GPU
/// Unified Field-Partitioned Lattice-`(i, j)` Multi-`G` pipeline (ZERO CPU 128-bit `(a, b)` work)!
#[allow(clippy::too_many_arguments)]
pub fn sieve_side0_only_batch_cpu_neon_lat(
    prep: &PreparedSide0Fb,
    skewness: f64,
    side0_prime_pows: &[(u64, u64, u64)],
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    q_on_side0: bool,
    even_pack_opt: Option<bool>,
    threads: usize,
) -> (Vec<(u32, i32, u32)>, Vec<(i64, i64, i64, i64, u64)>) {
    let use_gk = std::env::var("DSARHO_CPU_GK").ok().as_deref() == Some("1");
    let (_, lat_cands, lats) = if use_gk {
        sieve_side0_only_batch_cpu_neon_prepared_inner::<true, true>(
            prep, skewness, side0_prime_pows, lp_bound, max_lps, log_scale,
            special_qs, half_i, max_j, fudge_bits, q_on_side0, even_pack_opt, threads,
        )
    } else {
        sieve_side0_only_batch_cpu_neon_prepared_inner::<false, true>(
            prep, skewness, side0_prime_pows, lp_bound, max_lps, log_scale,
            special_qs, half_i, max_j, fudge_bits, q_on_side0, even_pack_opt, threads,
        )
    };
    (lat_cands, lats)
}

#[allow(clippy::too_many_arguments)]
fn sieve_side0_only_batch_cpu_neon_prepared_inner<const USE_GK: bool, const EMIT_LAT: bool>(
    prep: &PreparedSide0Fb,
    skewness: f64,
    side0_prime_pows: &[(u64, u64, u64)],
    lp_bound: u64,
    max_lps: usize,
    log_scale: f64,
    special_qs: &[(u64, u64)],
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    q_on_side0: bool,
    even_pack_opt: Option<bool>,
    threads: usize,
) -> (Vec<(i64, u64, u64)>, Vec<(u32, i32, u32)>, Vec<(i64, i64, i64, i64, u64)>) {
    if special_qs.is_empty() || half_i <= 0 || max_j == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let flat_ref = &prep.flat_primes;
    let f_f64_ref = &prep.f_coeffs_f64;
    let max_b = prep.max_b;
    let all_u32 = max_b < (1u64 << 32);
    let n_pr = flat_ref.len();
    let buf_len = ((2 * half_i) as usize).min(SEG_LEN);
    let single_seg = (2 * half_i) as usize <= SEG_LEN;
    let seg_cut = buf_len as u64;
    let fk_cut = seg_cut.saturating_mul(2);
    let use_fk_cpu = single_seg && max_b >= fk_cut && std::env::var_os("DSARHO_CPU_NO_FK").is_none();
    // 2-level L1D-striped `SlabFkBuckets` (opt-in via `DSARHO_CPU_SLAB_FK=1` for huge `B_0 >= 16M` / `max_j >= 2048`;
    // at `B_0 = 4M` on M1 Max, fixed-cap 1-pass `FlatFkBuckets` wins +18% -> 2,540 Mpts/s!).
    let use_slab_fk = use_fk_cpu
        && max_j > CPU_FK_SLAB_ROWS * 2
        && n_pr >= 32_768
        && std::env::var("DSARHO_CPU_SLAB_FK").ok().as_deref() == Some("1");
    let use_crt_tiles = std::env::var_os("DSARHO_NO_ODD_NEON_TILE").is_none();
    let use_branchless = std::env::var_os("DSARHO_CPU_NO_BRANCHLESS").is_none();
    // Round 15 Step 6: Live M1 Max A/B at true 1024b `B_0 = 4M` (`283k` ideals, 98% FK-bucketed)
    // proved `even_pack` wins +10.3% (16kx512) to +13.2% (Balanced 8kx1024) -> overturns N40!
    // Auto-enable for large FBs (`n_pr >= 100_000`); keep off for small FBs (`B_0 <= 1M`, N40).
    let use_even_pack = even_pack_opt.unwrap_or(use_fk_cpu && n_pr >= 100_000)
        && single_seg
        && !use_slab_fk
        && (buf_len & 127) == 0
        && (half_i & 1) == 0
        && max_j >= 2;
    let mid4_lo = ((seg_cut + 3) / 4).max(2048);
    let mid4_hi = seg_cut / 2;
    let mid2_lo = (seg_cut + 1) / 2;
    let half_u = half_i as u64;
    let half_k_u = half_u >> 1;
    let (fk_cap, slab_cap) = if use_fk_cpu && max_b > fk_cut && n_pr > 0 {
        let b_f = max_b as f64;
        let cut_f = fk_cut as f64;
        let mertens = (b_f.ln().ln() - cut_f.ln().ln()).max(0.01);
        let pi_est = (b_f / b_f.ln()).max(1.0);
        let density = (n_pr as f64 / pi_est).clamp(0.85, 2.5);
        let mean_row = (buf_len as f64) * mertens * density;
        let row_cap = ((mean_row * 1.20 + 128.0) as usize).clamp(128, 32_768);
        let sc = ((mean_row * (CPU_FK_SLAB_ROWS as f64) * 1.12 + 512.0) as usize).clamp(1024, 1_048_576);
        (row_cap, sc)
    } else {
        (128, 1024)
    };
    let num_slabs = (max_j + CPU_FK_SLAB_ROWS - 1) >> CPU_FK_SLAB_SHIFT;

    let mut n_t = threads.max(1).min(special_qs.len());
    // On large FBs (`n_pr >= 32k`, e.g., B_0 = 2M-4M), ensure `chunk_k >= 2` so every worker
    // engages Montgomery batch inversion (`batch_inv_mod_r_u32`) AND caps at 8 P-cores on
    // Apple Silicon (eliminating E-core stragglers!).
    if n_pr >= 32_768 && special_qs.len() >= 4 && special_qs.len() < 2 * n_t {
        n_t = (special_qs.len() / 2).clamp(1, n_t.min(8));
    }
    let chunk_k = if special_qs.len() >= 8 * n_t {
        8
    } else if special_qs.len() >= 4 * n_t {
        4
    } else if special_qs.len() >= 2 * n_t {
        2
    } else {
        1
    };
    let all_lats: Vec<(i64, i64, i64, i64, u64)> = if EMIT_LAT {
        special_qs
            .iter()
            .map(|&(qs, sq)| {
                let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, skewness);
                (u0, u1, v0, v1, qs)
            })
            .collect()
    } else {
        Vec::new()
    };
    let all_lats_ref = &all_lats;
    let next_q = AtomicUsize::new(0);

    let per_thread: Vec<(Vec<(i64, u64, u64)>, Vec<(u32, i32, u32)>)> = thread::scope(|s| {
        let mut hs = Vec::with_capacity(n_t);
        for _ in 0..n_t {
            let next_ref = &next_q;
            hs.push(s.spawn(move || {
                // +64B dummy sink cache line at `sieve_buf[buf_len..buf_len+64]` for branchless CSEL!
                let mut sieve_buf = vec![0u8; buf_len + 64];
                let mut hits: Vec<usize> = Vec::with_capacity(512);
                let mut small_u16: Vec<SmallLatPrime> = Vec::with_capacity(n_pr.min(4096));
                let mut mid4_u16: Vec<SmallLatPrime> = Vec::with_capacity(n_pr.min(4096));
                let mut mid2_u16: Vec<SmallLatPrime> = Vec::with_capacity(n_pr.min(4096));
                let mut med_u16: Vec<SmallLatPrime> = Vec::with_capacity(n_pr.min(4096));
                let mut small_u32: Vec<LatPrime> = Vec::with_capacity(1024);
                let mut large_u32: Vec<LatPrime> = Vec::with_capacity(1024);
                let mut crt_tiles = CrtTileSet::new();
                let mut crt_tiles_even = CrtTileSet::new();
                let mut fk_buckets = prep
                    .fk_pool
                    .lock()
                    .ok()
                    .and_then(|mut pool| pool.pop())
                    .unwrap_or_else(FlatFkBuckets::new);
                let mut fk_slabs = SlabFkBuckets::new();
                let mut roots_batch: Vec<u32> = Vec::new();
                let mut out_cands: Vec<(i64, u64, u64)> = if EMIT_LAT { Vec::new() } else { Vec::with_capacity(2048) };
                let mut out_lat: Vec<(u32, i32, u32)> = if EMIT_LAT { Vec::with_capacity(8192) } else { Vec::new() };

                loop {
                    let qi = next_ref.fetch_add(chunk_k, Ordering::Relaxed);
                    if qi >= special_qs.len() {
                        break;
                    }
                    let q_end = (qi + chunk_k).min(special_qs.len());
                    let chunk = &special_qs[qi..q_end];
                    let k = chunk.len();

                    let mut lats = [((0i64, 0i64), (0i64, 0i64)); 8];
                    for (t, &(qs, sq)) in chunk.iter().enumerate() {
                        lats[t] = if EMIT_LAT {
                            let (u0, u1, v0, v1, _) = all_lats_ref[qi + t];
                            ((u0, u1), (v0, v1))
                        } else {
                            gauss_reduce_2d_skewed(qs, sq, skewness)
                        };
                    }

                    let do_batch = all_u32 && k > 1;
                    if do_batch {
                        if roots_batch.len() < k * n_pr {
                            roots_batch.resize(k * n_pr, u32::MAX);
                        }
                        let max_b128 = max_b as i128;
                        let fast_i64_xform = (0..k).all(|t| {
                            let ((u0, u1), (v0, v1)) = lats[t];
                            (u0 as i128).abs() < (1i128 << 60)
                                && (v0 as i128).abs() < (1i128 << 60)
                                && (u1 as i128).abs() * max_b128 < (1i128 << 60)
                                && (v1 as i128).abs() * max_b128 < (1i128 << 60)
                        });
                        let mut cus = [0u64; 8];
                        let mut cvs = [0u64; 8];
                        let mut invs = [0u64; 8];
                        for idx in 0..n_pr {
                            let (r, s, _, recip) = flat_ref[idx];
                            if s == PROJ_ROOT {
                                for t in 0..k {
                                    let ((_, u1), (_, v1)) = lats[t];
                                    cus[t] = barrett_rem_i64(u1, r, recip);
                                    cvs[t] = barrett_rem_i64(v1, r, recip);
                                }
                            } else if fast_i64_xform {
                                let si = s as i64;
                                for t in 0..k {
                                    let ((u0, u1), (v0, v1)) = lats[t];
                                    cus[t] = barrett_rem_i64(u0.wrapping_sub(u1.wrapping_mul(si)), r, recip);
                                    cvs[t] = barrett_rem_i64(v0.wrapping_sub(v1.wrapping_mul(si)), r, recip);
                                }
                            } else {
                                for t in 0..k {
                                    let ((u0, u1), (v0, v1)) = lats[t];
                                    let u0m = barrett_rem_i64(u0, r, recip);
                                    let u1m = barrett_rem_i64(u1, r, recip);
                                    let u1s = barrett_mod_u64(u1m * s, r, recip);
                                    cus[t] = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
                                    let v0m = barrett_rem_i64(v0, r, recip);
                                    let v1m = barrett_rem_i64(v1, r, recip);
                                    let v1s = barrett_mod_u64(v1m * s, r, recip);
                                    cvs[t] = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                                }
                            }
                            batch_inv_mod_r_u32_inner::<USE_GK>(&cus[..k], r, recip, &mut invs[..k]);
                            for t in 0..k {
                                let val = if cus[t] == 0 || invs[t] == 0 {
                                    u32::MAX
                                } else {
                                    let neg_cv = if cvs[t] == 0 { 0 } else { r - cvs[t] };
                                    barrett_mod_u64(neg_cv * invs[t], r, recip) as u32
                                };
                                unsafe {
                                    *roots_batch.get_unchecked_mut(t * n_pr + idx) = val;
                                }
                            }
                        }
                    }

                    for t in 0..k {
                        let (qs, _sq) = chunk[t];
                        let ((u0, u1), (v0, v1)) = lats[t];
                        let u0f = u0 as f64;
                        let u1f = u1 as f64;
                        let v0f = v0 as f64;
                        let v1f = v1 as f64;

                        small_u16.clear();
                        mid4_u16.clear();
                        mid2_u16.clear();
                        med_u16.clear();
                        small_u32.clear();
                        large_u32.clear();
                        crt_tiles.reset();
                        crt_tiles_even.reset();
                        if use_slab_fk {
                            fk_slabs.reset(num_slabs, slab_cap);
                        } else if use_fk_cpu {
                            fk_buckets.reset(max_j + 1, fk_cap);
                        }
                        let mut last_fk_lp = 0xFFu8;

                        for idx in 0..n_pr {
                            let (r, s, lp, recip) = flat_ref[idx];
                            let root_opt = if do_batch {
                                let v = unsafe { *roots_batch.get_unchecked(t * n_pr + idx) };
                                if v == u32::MAX { None } else { Some(v as u64) }
                            } else {
                                let (cu, cv) = if s == PROJ_ROOT {
                                    (barrett_rem_i64(u1, r, recip), barrett_rem_i64(v1, r, recip))
                                } else {
                                    let u0m = barrett_rem_i64(u0, r, recip);
                                    let u1m = barrett_rem_i64(u1, r, recip);
                                    let u1s = barrett_mod_u64(u1m * s, r, recip);
                                    let cu = if u0m >= u1s { u0m - u1s } else { u0m + r - u1s };
                                    let v0m = barrett_rem_i64(v0, r, recip);
                                    let v1m = barrett_rem_i64(v1, r, recip);
                                    let v1s = barrett_mod_u64(v1m * s, r, recip);
                                    let cv = if v0m >= v1s { v0m - v1s } else { v0m + r - v1s };
                                    (cu, cv)
                                };
                                let inv_opt = if r < (1u64 << 32) {
                                    mod_inv_u32_fast_inner::<USE_GK>(cu as u32, r as u32).map(|x| x as u64)
                                } else {
                                    mod_inv_u64(cu, r)
                                };
                                inv_opt.map(|cu_inv| {
                                    let neg_cv = if cv == 0 { 0 } else { r - cv };
                                    barrett_mod_u64(neg_cv * cu_inv, r, recip)
                                })
                            };
                            if let Some(root_ij) = root_opt {
                                if use_slab_fk && r >= fk_cut {
                                    if lp != last_fk_lp {
                                        fk_slabs.push_sentinel_all(num_slabs, lp);
                                        last_fk_lp = lp;
                                    }
                                    fk_scatter_slab_buckets_u32::<USE_GK>(
                                        r as u32,
                                        root_ij as u32,
                                        half_i as u32,
                                        max_j as u32,
                                        false,
                                        &mut fk_slabs,
                                    );
                                } else if use_fk_cpu && r >= fk_cut {
                                    if lp != last_fk_lp {
                                        let sent = 0x8000u16 | (lp as u16);
                                        fk_buckets.push_sentinel_all(max_j, sent);
                                        last_fk_lp = lp;
                                    }
                                    fk_scatter_row_buckets_u16_inner::<USE_GK>(
                                        r as u32,
                                        root_ij as u32,
                                        half_i as u32,
                                        max_j as u32,
                                        use_even_pack,
                                        &mut fk_buckets,
                                    );
                                } else {
                                    let half_m = if half_u < r { half_u } else { barrett_mod_u64(half_u, r, recip) };
                                    let sum = root_ij + half_m;
                                    let cur_pos = if sum >= r { sum - r } else { sum };
                                    let step_odd = if use_even_pack {
                                        let s2 = root_ij + root_ij;
                                        if s2 >= r { s2 - r } else { s2 }
                                    } else {
                                        root_ij
                                    };
                                    if use_crt_tiles && r <= 19
                                        && crt_tiles.try_add(r as u32, step_odd as u32, cur_pos as u32, lp)
                                    {
                                        if use_even_pack && (r & 1) == 1 {
                                            let hk_m = half_k_u % r;
                                            let mut kp = root_ij + hk_m + (r >> 1);
                                            while kp >= r {
                                                kp -= r;
                                            }
                                            let _ = crt_tiles_even.try_add(r as u32, root_ij as u32, kp as u32, lp);
                                        }
                                        continue;
                                    }
                                    if single_seg && r <= 65_535 {
                                        let sp = SmallLatPrime {
                                            r: r as u16,
                                            root_ij: step_odd as u16,
                                            cur_pos: cur_pos as u16,
                                            lp,
                                            _pad: 0,
                                        };
                                        if r >= seg_cut {
                                            med_u16.push(sp);
                                        } else if r >= mid2_lo {
                                            mid2_u16.push(sp);
                                        } else if r >= mid4_lo && r < mid4_hi {
                                            mid4_u16.push(sp);
                                        } else {
                                            small_u16.push(sp);
                                        }
                                    } else {
                                        let lp_ent = LatPrime {
                                            r: r as u32,
                                            root_ij: step_odd as u32,
                                            cur_pos: cur_pos as u32,
                                            seg_pos: 0,
                                            lp,
                                        };
                                        if single_seg && r >= seg_cut {
                                            large_u32.push(lp_ent);
                                        } else {
                                            small_u32.push(lp_ent);
                                        }
                                    }
                                }
                            }
                        }

                        // Exact prime powers `p^k` (handled individually to avoid composite zero-divisors!)
                        for &(pk, sk, base_r) in side0_prime_pows {
                            let u0m = rem_i64_mod_u64(u0, pk);
                            let u1m = rem_i64_mod_u64(u1, pk);
                            let u1s = ((u1m as u128 * sk as u128) % (pk as u128)) as u64;
                            let cu = if u0m >= u1s { u0m - u1s } else { u0m + pk - u1s };
                            let Some(cu_inv) = mod_inv_u64(cu, pk) else {
                                continue;
                            };
                            let v0m = rem_i64_mod_u64(v0, pk);
                            let v1m = rem_i64_mod_u64(v1, pk);
                            let v1s = ((v1m as u128 * sk as u128) % (pk as u128)) as u64;
                            let cv = if v0m >= v1s { v0m - v1s } else { v0m + pk - v1s };
                            let neg_cv = if cv == 0 { 0 } else { pk - cv };
                            let root_ij = ((neg_cv as u128 * cu_inv as u128) % (pk as u128)) as u64;
                            let lp = ((base_r as f64).log2() * log_scale).round().clamp(1.0, 250.0) as u8;
                            let cur_pos = (root_ij + (half_u % pk)) % pk;
                            let step_odd = if use_even_pack {
                                let s2 = root_ij + root_ij;
                                if s2 >= pk { s2 - pk } else { s2 }
                            } else {
                                root_ij
                            };
                            if single_seg && pk <= 65_535 {
                                small_u16.push(SmallLatPrime {
                                    r: pk as u16,
                                    root_ij: step_odd as u16,
                                    cur_pos: cur_pos as u16,
                                    lp,
                                    _pad: 0,
                                });
                            } else {
                                small_u32.push(LatPrime {
                                    r: pk as u32,
                                    root_ij: step_odd as u32,
                                    cur_pos: cur_pos as u32,
                                    seg_pos: 0,
                                    lp,
                                });
                            }
                        }
                        crt_tiles.finalize();
                        if use_even_pack {
                            crt_tiles_even.finalize();
                        }

                        let win_len = (buf_len / 8).max(128) & !63;
                        let mut cached_thresh = [0u8; 16];
                        let qs_log2 = if q_on_side0 { (qs as f64).log2() } else { 0.0 };
                        let j_step: u64 = if use_even_pack { 2 } else { 1 };
                        let mut j = 1u64;
                        while j <= max_j as u64 {
                            let jf = j as f64;
                            if single_seg {
                                if use_slab_fk && (((j as usize - 1) & CPU_FK_SLAB_MASK) == 0) {
                                    let slab = (j as usize - 1) >> CPU_FK_SLAB_SHIFT;
                                    let slab_rows = CPU_FK_SLAB_ROWS.min(max_j - slab * CPU_FK_SLAB_ROWS);
                                    fk_slabs.populate_sub_buckets(slab, &mut fk_buckets, slab_rows, fk_cap);
                                }
                                crt_tiles.init_and_step_single(&mut sieve_buf[..buf_len]);
                                if !small_u16.is_empty() {
                                    sieve_small_u16_single_seg(&mut sieve_buf[..buf_len], &mut small_u16);
                                }
                                if use_branchless {
                                    if !mid4_u16.is_empty() {
                                        sieve_mid4_u16_branchless(&mut sieve_buf, buf_len, &mut mid4_u16);
                                    }
                                    if !mid2_u16.is_empty() {
                                        sieve_mid2_u16_branchless(&mut sieve_buf, buf_len, &mut mid2_u16);
                                    }
                                    if !med_u16.is_empty() {
                                        sieve_large_u16_branchless(&mut sieve_buf, buf_len, &mut med_u16);
                                    }
                                } else {
                                    if !mid4_u16.is_empty() {
                                        sieve_mid_u16_single_seg(&mut sieve_buf[..buf_len], &mut mid4_u16);
                                    }
                                    if !mid2_u16.is_empty() {
                                        sieve_mid_u16_single_seg(&mut sieve_buf[..buf_len], &mut mid2_u16);
                                    }
                                    if !med_u16.is_empty() {
                                        sieve_large_u16_single_seg(&mut sieve_buf[..buf_len], &mut med_u16);
                                    }
                                }
                                if !small_u32.is_empty() {
                                    sieve_lat_single_seg(&mut sieve_buf[..buf_len], &mut small_u32);
                                }
                                if !large_u32.is_empty() {
                                    sieve_lat_large_single_seg(&mut sieve_buf[..buf_len], &mut large_u32);
                                }
                                if use_slab_fk {
                                    let j_in = (j as usize - 1) & CPU_FK_SLAB_MASK;
                                    apply_fk_bucket_u16(&mut sieve_buf[..buf_len], &fk_buckets, j_in);
                                } else if use_fk_cpu {
                                    apply_fk_bucket_u16(&mut sieve_buf[..buf_len], &fk_buckets, j as usize);
                                }

                                let reuse_thresh = if use_even_pack {
                                    j >= 65 && ((j - 1) & 2) != 0
                                } else {
                                    j >= 64 && (j & 1) == 1
                                };
                                let mut w0 = 0usize;
                                let mut w_idx = 0usize;
                                while w0 < buf_len {
                                    let w1 = (w0 + win_len).min(buf_len);
                                    let t0 = if reuse_thresh && w_idx < 16 {
                                        cached_thresh[w_idx]
                                    } else {
                                        let i_mid = (-half_i + ((w0 + w1) / 2) as i64) as f64;
                                        let mut af = i_mid * u0f + jf * v0f;
                                        let mut bf = i_mid * u1f + jf * v1f;
                                        if bf < 0.0 {
                                            af = -af;
                                            bf = -bf;
                                        }
                                        let f_est = eval_poly_f64_cpu(f_f64_ref, af, bf.max(1.0));
                                        let th = norm_threshold(
                                            (f_est.log2() - qs_log2).max(1.0),
                                            lp_bound,
                                            max_lps,
                                            log_scale,
                                            fudge_bits,
                                        );
                                        if w_idx < 16 {
                                            cached_thresh[w_idx] = th;
                                        }
                                        th
                                    };
                                    w_idx += 1;
                                    hits.clear();
                                    scan_single_threshold_neon(&sieve_buf[w0..w1], t0, &mut hits);
                                    for &rel_pos in &hits {
                                        let i_val = -half_i + ((w0 + rel_pos) as i64);
                                        if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                                            continue;
                                        }
                                        if EMIT_LAT {
                                            out_lat.push(((qi + t) as u32, i_val as i32, j as u32));
                                        } else {
                                            let a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                                            let b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                                            if b128 == 0 {
                                                continue;
                                            }
                                            let (a, b) = if b128 < 0 { (-a128, -b128) } else { (a128, b128) };
                                            if a >= i64::MIN as i128 && a <= i64::MAX as i128 && b <= u64::MAX as i128 {
                                                out_cands.push((a as i64, b as u64, qs));
                                            }
                                        }
                                    }
                                    w0 = w1;
                                }
                            } else {
                                crt_tiles.begin_multi_seg_row();
                                for entry in &mut small_u32 {
                                    entry.seg_pos = entry.cur_pos;
                                    let next = entry.cur_pos + entry.root_ij;
                                    entry.cur_pos = if next >= entry.r { next - entry.r } else { next };
                                }
                                let mut seg_start = -half_i;
                                while seg_start < half_i {
                                    let seg_len = ((half_i - seg_start) as usize).min(SEG_LEN);
                                    let i_mid = (seg_start + (seg_len as i64) / 2) as f64;
                                    let mut af = i_mid * u0f + jf * v0f;
                                    let mut bf = i_mid * u1f + jf * v1f;
                                    if bf < 0.0 {
                                        af = -af;
                                        bf = -bf;
                                    }
                                    let f_est = eval_poly_f64_cpu(f_f64_ref, af, bf.max(1.0));
                                    let t0 = norm_threshold(
                                        (f_est.log2() - qs_log2).max(1.0),
                                        lp_bound,
                                        max_lps,
                                        log_scale,
                                        fudge_bits,
                                    );
                                    crt_tiles.init_and_step_multi_seg(&mut sieve_buf[..seg_len]);
                                    sieve_lat_multi_seg(&mut sieve_buf[..seg_len], &mut small_u32);
                                    hits.clear();
                                    scan_single_threshold_neon(&sieve_buf[..seg_len], t0, &mut hits);
                                    for &pos in &hits {
                                        let i_val = seg_start + (pos as i64);
                                        if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                                            continue;
                                        }
                                        if EMIT_LAT {
                                            out_lat.push(((qi + t) as u32, i_val as i32, j as u32));
                                        } else {
                                            let a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                                            let b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                                            if b128 == 0 {
                                                continue;
                                            }
                                            let (a, b) = if b128 < 0 { (-a128, -b128) } else { (a128, b128) };
                                            if a >= i64::MIN as i128 && a <= i64::MAX as i128 && b <= u64::MAX as i128 {
                                                out_cands.push((a as i64, b as u64, qs));
                                            }
                                        }
                                    }
                                    seg_start += seg_len as i64;
                                }
                            }
                            j += j_step;
                        }

                        // Round 15 Step 6: Pass 2 Even-j Odd-i Half-Row Packed CPU Sieve (`j = 2, 4, ..., max_j`)!
                        if use_even_pack {
                            let half_len = buf_len >> 1;
                            let half_win_len = (half_len / 8).max(64) & !63;
                            let convert_u16_odd_gt_hk = |v: &mut [SmallLatPrime]| {
                                for e in v.iter_mut() {
                                    let r = e.r as u64;
                                    let s2 = e.root_ij as u64;
                                    let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                                    let mut kp = root + half_k_u + (r >> 1);
                                    if kp >= r { kp -= r; }
                                    if kp >= r { kp -= r; }
                                    e.root_ij = root as u16;
                                    e.cur_pos = kp as u16;
                                }
                            };
                            let convert_u16 = |v: &mut Vec<SmallLatPrime>| {
                                v.retain_mut(|e| {
                                    let r = e.r as u64;
                                    if (r & 1) == 0 { return false; }
                                    let s2 = e.root_ij as u64;
                                    let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                                    let hk_m = if half_k_u < r { half_k_u } else { half_k_u % r };
                                    let mut kp = root + hk_m + (r >> 1);
                                    while kp >= r { kp -= r; }
                                    e.root_ij = root as u16;
                                    e.cur_pos = kp as u16;
                                    true
                                });
                            };
                            let convert_lat = |v: &mut Vec<LatPrime>| {
                                v.retain_mut(|e| {
                                    let r = e.r as u64;
                                    if (r & 1) == 0 { return false; }
                                    let s2 = e.root_ij as u64;
                                    let root = if (s2 & 1) == 0 { s2 >> 1 } else { (s2 + r) >> 1 };
                                    let hk_m = if half_k_u < r { half_k_u } else { half_k_u % r };
                                    let mut kp = root + hk_m + (r >> 1);
                                    while kp >= r { kp -= r; }
                                    e.root_ij = root as u32;
                                    e.cur_pos = kp as u32;
                                    true
                                });
                            };
                            convert_u16(&mut small_u16);
                            if mid4_lo > half_k_u {
                                convert_u16_odd_gt_hk(&mut mid4_u16);
                            } else {
                                convert_u16(&mut mid4_u16);
                            }
                            convert_u16_odd_gt_hk(&mut mid2_u16);
                            convert_u16_odd_gt_hk(&mut med_u16);
                            convert_lat(&mut small_u32);
                            convert_lat(&mut large_u32);

                            let mut j_ev = 2u64;
                            while j_ev <= max_j as u64 {
                                let jf = j_ev as f64;
                                crt_tiles_even.init_and_step_single(&mut sieve_buf[..half_len]);
                                if !small_u16.is_empty() {
                                    sieve_small_u16_single_seg(&mut sieve_buf[..half_len], &mut small_u16);
                                }
                                if use_branchless {
                                    if !mid4_u16.is_empty() {
                                        sieve_mid2_u16_branchless(&mut sieve_buf, half_len, &mut mid4_u16);
                                    }
                                    if !mid2_u16.is_empty() {
                                        sieve_large_u16_branchless(&mut sieve_buf, half_len, &mut mid2_u16);
                                    }
                                    if !med_u16.is_empty() {
                                        sieve_large_u16_branchless(&mut sieve_buf, half_len, &mut med_u16);
                                    }
                                } else {
                                    if !mid4_u16.is_empty() {
                                        sieve_mid_u16_single_seg(&mut sieve_buf[..half_len], &mut mid4_u16);
                                    }
                                    if !mid2_u16.is_empty() {
                                        sieve_large_u16_single_seg(&mut sieve_buf[..half_len], &mut mid2_u16);
                                    }
                                    if !med_u16.is_empty() {
                                        sieve_large_u16_single_seg(&mut sieve_buf[..half_len], &mut med_u16);
                                    }
                                }
                                if !small_u32.is_empty() {
                                    sieve_lat_single_seg(&mut sieve_buf[..half_len], &mut small_u32);
                                }
                                if !large_u32.is_empty() {
                                    sieve_lat_large_single_seg(&mut sieve_buf[..half_len], &mut large_u32);
                                }
                                if use_fk_cpu {
                                    apply_fk_bucket_u16(&mut sieve_buf[..half_len], &fk_buckets, j_ev as usize);
                                }

                                let reuse_thresh = j_ev >= 66 && (j_ev & 2) != 0;
                                let mut w0 = 0usize;
                                let mut w_idx = 0usize;
                                while w0 < half_len {
                                    let w1 = (w0 + half_win_len).min(half_len);
                                    let t0 = if reuse_thresh && w_idx < 16 {
                                        cached_thresh[w_idx]
                                    } else {
                                        let i_mid = (-half_i + ((w0 + w1) as i64)) as f64;
                                        let mut af = i_mid * u0f + jf * v0f;
                                        let mut bf = i_mid * u1f + jf * v1f;
                                        if bf < 0.0 {
                                            af = -af;
                                            bf = -bf;
                                        }
                                        let f_est = eval_poly_f64_cpu(f_f64_ref, af, bf.max(1.0));
                                        let th = norm_threshold(
                                            (f_est.log2() - qs_log2).max(1.0),
                                            lp_bound,
                                            max_lps,
                                            log_scale,
                                            fudge_bits,
                                        );
                                        if w_idx < 16 {
                                            cached_thresh[w_idx] = th;
                                        }
                                        th
                                    };
                                    w_idx += 1;
                                    hits.clear();
                                    scan_single_threshold_neon(&sieve_buf[w0..w1], t0, &mut hits);
                                    for &rel_pos in &hits {
                                        let i_val = -half_i + 2 * ((w0 + rel_pos) as i64) + 1;
                                        if gcd_u64(i_val.unsigned_abs(), j_ev) != 1 {
                                            continue;
                                        }
                                        if EMIT_LAT {
                                            out_lat.push(((qi + t) as u32, i_val as i32, j_ev as u32));
                                        } else {
                                            let a128 = (i_val as i128) * (u0 as i128) + (j_ev as i128) * (v0 as i128);
                                            let b128 = (i_val as i128) * (u1 as i128) + (j_ev as i128) * (v1 as i128);
                                            if b128 == 0 {
                                                continue;
                                            }
                                            let (a, b) = if b128 < 0 { (-a128, -b128) } else { (a128, b128) };
                                            if a >= i64::MIN as i128 && a <= i64::MAX as i128 && b <= u64::MAX as i128 {
                                                out_cands.push((a as i64, b as u64, qs));
                                            }
                                        }
                                    }
                                    w0 = w1;
                                }
                                j_ev += 2;
                            }
                        }
                    }
                }
                if let Ok(mut pool) = prep.fk_pool.lock() {
                    pool.push(fk_buckets);
                }
                (out_cands, out_lat)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });

    if EMIT_LAT {
        let total: usize = per_thread.iter().map(|(_, v)| v.len()).sum();
        let mut merged_lat = Vec::with_capacity(total);
        for (_, v) in per_thread {
            merged_lat.extend(v);
        }
        (Vec::new(), merged_lat, all_lats)
    } else {
        let total: usize = per_thread.iter().map(|(v, _)| v.len()).sum();
        let mut merged = Vec::with_capacity(total);
        for (v, _) in per_thread {
            merged.extend(v);
        }
        (merged, Vec::new(), Vec::new())
    }
}

/// Exact CPU mirror of the GPU Franke-Kleinjung 2D lattice walk for large primes `r >= 2 * half_i`.
/// Returns all `(x, j)` with `x in [0, 2 * half_i)`, `j in [1, max_j]` satisfying
/// `(x - half_i) ≡ j * root_ij (mod r)`.
pub fn franke_kleinjung_2d_walk(
    r: u32,
    root_ij: u32,
    half_i: u32,
    max_j: u32,
) -> Vec<(u32, u32)> {
    let w = half_i * 2;
    let mut hits = Vec::new();
    if root_ij == 0 {
        for j in 1..=max_j {
            hits.push((half_i, j));
        }
        return hits;
    }

    let (mut i0, mut j0) = (r, 0u32);
    let (mut m1, mut j1) = (r - root_ij, 1u32);
    loop {
        if i0 >= w {
            if m1 >= w {
                let q = i0 / m1;
                i0 -= q * m1;
                j0 += q * j1;
                if i0 == 0 {
                    break;
                }
            } else {
                let q = (i0 - w) / m1 + 1;
                i0 -= q * m1;
                j0 += q * j1;
                break;
            }
        }
        if m1 >= w {
            if i0 >= w {
                let q = m1 / i0;
                m1 -= q * i0;
                j1 += q * j0;
                if m1 == 0 {
                    break;
                }
            } else {
                let q = (m1 - w) / i0 + 1;
                m1 -= q * i0;
                j1 += q * j0;
                break;
            }
        } else {
            break;
        }
    }
    if i0 == 0 || m1 == 0 {
        return hits;
    }

    let mut x = half_i;
    let mut j = 0u32;
    let lim_add = w - i0;
    loop {
        if x < lim_add {
            x += i0;
            j += j0;
        } else if x >= m1 {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if j > max_j {
            break;
        }
        hits.push((x, j));
    }
    hits
}

/// Save collected relations to a compact binary file (`DSARHO_RELS_V1`) for multi-machine merging.
pub fn save_relations_file(path: &str, rels: &[Relation]) -> Result<(), String> {
    use std::fs::File;
    use std::io::{BufWriter, Write};

    let f = File::create(path).map_err(|e| format!("failed to create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    w.write_all(b"DSARELS1")
        .map_err(|e| format!("write header failed: {}", e))?;
    w.write_all(&(rels.len() as u64).to_le_bytes())
        .map_err(|e| format!("write count failed: {}", e))?;
    for rel in rels {
        w.write_all(&rel.a.to_le_bytes())
            .and_then(|_| w.write_all(&rel.b.to_le_bytes()))
            .and_then(|_| w.write_all(&(rel.rat_factors.len() as u32).to_le_bytes()))
            .and_then(|_| w.write_all(&(rel.alg_factors.len() as u32).to_le_bytes()))
            .map_err(|e| format!("write rel header failed: {}", e))?;
        for &(r, e) in &rel.rat_factors {
            w.write_all(&r.to_le_bytes())
                .and_then(|_| w.write_all(&e.to_le_bytes()))
                .map_err(|e| format!("write rat factor failed: {}", e))?;
        }
        for &(r, s, e) in &rel.alg_factors {
            w.write_all(&r.to_le_bytes())
                .and_then(|_| w.write_all(&s.to_le_bytes()))
                .and_then(|_| w.write_all(&e.to_le_bytes()))
                .map_err(|e| format!("write alg factor failed: {}", e))?;
        }
    }
    w.flush().map_err(|e| format!("flush '{}' failed: {}", path, e))
}

/// Load & deduplicate relations from one or more multi-machine shard files (`DSARELS1`).
pub fn load_relations_files(paths: &[String]) -> Result<Vec<Relation>, String> {
    use std::fs::File;
    use std::io::{BufReader, Read};

    let mut out = Vec::new();
    let mut seen: HashSet<(i64, u64)> = HashSet::new();

    for path in paths {
        let f = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read header from '{}' failed: {}", path, e))?;
        if &magic != b"DSARELS1" {
            return Err(format!("invalid relation file header in '{}'", path));
        }
        let mut buf8 = [0u8; 8];
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf8)
            .map_err(|e| format!("read count from '{}' failed: {}", path, e))?;
        let count = u64::from_le_bytes(buf8) as usize;
        out.reserve(count);

        for _ in 0..count {
            r.read_exact(&mut buf8).map_err(|e| format!("read a failed: {}", e))?;
            let a = i64::from_le_bytes(buf8);
            r.read_exact(&mut buf8).map_err(|e| format!("read b failed: {}", e))?;
            let b = u64::from_le_bytes(buf8);
            r.read_exact(&mut buf4).map_err(|e| format!("read nr failed: {}", e))?;
            let nr = u32::from_le_bytes(buf4) as usize;
            r.read_exact(&mut buf4).map_err(|e| format!("read na failed: {}", e))?;
            let na = u32::from_le_bytes(buf4) as usize;

            let mut rat_factors = Vec::with_capacity(nr);
            for _ in 0..nr {
                r.read_exact(&mut buf8).map_err(|e| format!("read rp failed: {}", e))?;
                let rp = u64::from_le_bytes(buf8);
                r.read_exact(&mut buf4).map_err(|e| format!("read re failed: {}", e))?;
                let re = u32::from_le_bytes(buf4);
                rat_factors.push((rp, re));
            }
            let mut alg_factors = Vec::with_capacity(na);
            for _ in 0..na {
                r.read_exact(&mut buf8).map_err(|e| format!("read ap failed: {}", e))?;
                let ap = u64::from_le_bytes(buf8);
                r.read_exact(&mut buf8).map_err(|e| format!("read as failed: {}", e))?;
                let as_ = u64::from_le_bytes(buf8);
                r.read_exact(&mut buf4).map_err(|e| format!("read ae failed: {}", e))?;
                let ae = u32::from_le_bytes(buf4);
                alg_factors.push((ap, as_, ae));
            }
            if seen.insert((a, b)) {
                out.push(Relation {
                    a,
                    b,
                    rat_factors,
                    alg_factors,
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_franke_kleinjung_2d_walk_exact() {
        let mut rng = Rng::from_seed(0xF4A4_CE2D_51E7_0001);
        let primes = sieve_primes(50_000);
        let big_primes: Vec<u32> = primes
            .into_iter()
            .filter(|&p| p > 1024)
            .map(|p| p as u32)
            .collect();

        for trial in 0..1_000usize {
            let half_i: u32 = match trial % 3 {
                0 => 256,
                1 => 512,
                _ => 128,
            };
            let w = half_i * 2;
            let max_j: u32 = 40 + (rng.next_u64() % 180) as u32;
            let r = big_primes[(rng.next_u64() as usize) % big_primes.len()];
            assert!(r > w);
            let root_ij = if trial % 17 == 0 {
                0
            } else if trial % 19 == 0 {
                1
            } else if trial % 23 == 0 {
                r - 1
            } else {
                (rng.next_u64() as u32) % r
            };

            let mut got = franke_kleinjung_2d_walk(r, root_ij, half_i, max_j);
            got.sort_unstable();

            let mut expected = Vec::new();
            for j in 1..=max_j {
                let target = ((j as u64 * root_ij as u64) % r as u64) as i64;
                // Find i in [-half_i, half_i) with i ≡ target (mod r)
                let i_val = if target < half_i as i64 {
                    Some(target)
                } else if target - (r as i64) >= -(half_i as i64) {
                    Some(target - (r as i64))
                } else {
                    None
                };
                if let Some(iv) = i_val {
                    expected.push(((iv + half_i as i64) as u32, j));
                }
            }
            expected.sort_unstable();

            assert_eq!(
                got, expected,
                "FK 2D walk mismatch at trial={} r={} root_ij={} half_i={} max_j={}",
                trial, r, root_ij, half_i, max_j
            );
        }
    }

    #[test]
    fn test_relation_save_load_roundtrip() {
        let r1 = Relation {
            a: -123456789,
            b: 42,
            rat_factors: vec![(2, 3), (7, 1), (1009, 2)],
            alg_factors: vec![(0, PROJ_ROOT, 1), (5, 3, 2), (10007, 4512, 1)],
        };
        let r2 = Relation {
            a: 987654321,
            b: 99,
            rat_factors: vec![(3, 2), (13, 1)],
            alg_factors: vec![(11, PROJ_ROOT, 1), (29, 17, 1)],
        };
        let p1 = "/tmp/dsarho_test_shard1.rels";
        let p2 = "/tmp/dsarho_test_shard2.rels";
        save_relations_file(p1, &[r1.clone(), r2.clone()]).unwrap();
        save_relations_file(p2, &[r2.clone()]).unwrap(); // duplicate r2 must dedup!
        let loaded = load_relations_files(&[p1.to_string(), p2.to_string()]).unwrap();
        let _ = std::fs::remove_file(p1);
        let _ = std::fs::remove_file(p2);
        assert_eq!(loaded.len(), 2);
        assert_eq!((loaded[0].a, loaded[0].b), (r1.a, r1.b));
        assert_eq!(loaded[0].rat_factors, r1.rat_factors);
        assert_eq!(loaded[0].alg_factors, r1.alg_factors);
        assert_eq!((loaded[1].a, loaded[1].b), (r2.a, r2.b));
        assert_eq!(loaded[1].alg_factors, r2.alg_factors);
    }

    #[test]
    fn test_crt_neon_sieve_tile_bit_exact() {
        // Verify CRT idempotents mathematically first
        for (i, _) in CRT1_PRIMES.iter().enumerate() {
            let c = CRT1_COEFFS[i];
            for (j, &q) in CRT1_PRIMES.iter().enumerate() {
                assert_eq!(c % (q as usize), if i == j { 1 } else { 0 });
            }
        }
        for (i, _) in CRT2_PRIMES.iter().enumerate() {
            let c = CRT2_COEFFS[i];
            for (j, &q) in CRT2_PRIMES.iter().enumerate() {
                assert_eq!(c % (q as usize), if i == j { 1 } else { 0 });
            }
        }

        // Verify bit-exact equivalence between 2-Tile Fused CrtTileSet + SmallLatPrime and scalar
        // sieve_lat_single_seg AND multi-segment sieve_lat_multi_seg across multi-root primes up to 97!
        let mut rng = Rng::from_seed(0xC477_11E5_BEEF_0042);
        let all_primes = [2u32, 3, 3, 5, 5, 7, 11, 13, 13, 17, 19, 23, 29, 31, 37, 41, 43, 97];
        let mut ref_primes = Vec::new();
        let mut tiles = CrtTileSet::new();
        let mut rem_multi = Vec::new();
        for &r in &all_primes {
            let root_ij = (rng.next_u64() as u32) % r;
            let cur_pos = (rng.next_u64() as u32) % r;
            let lp = (1 + (rng.next_u64() % 11)) as u8;
            ref_primes.push(LatPrime { r, root_ij, cur_pos, seg_pos: 0, lp });
            if !tiles.try_add(r, root_ij, cur_pos, lp) {
                rem_multi.push(LatPrime { r, root_ij, cur_pos, seg_pos: 0, lp });
            }
        }
        tiles.finalize();

        // Single-segment check (unaligned non-power-of-2 length)
        let mut ref_s = ref_primes.clone();
        let mut tiles_s = CrtTileSet::new();
        let mut rem_u16_s = Vec::new();
        for e in &ref_primes {
            if !tiles_s.try_add(e.r, e.root_ij, e.cur_pos, e.lp) {
                rem_u16_s.push(SmallLatPrime {
                    r: e.r as u16,
                    root_ij: e.root_ij as u16,
                    cur_pos: e.cur_pos as u16,
                    lp: e.lp,
                    _pad: 0,
                });
            }
        }
        tiles_s.finalize();
        let mut buf_ref = vec![0u8; 5003];
        let mut buf_crt = vec![0u8; 5003];
        for row in 0..16 {
            buf_ref.fill(0);
            sieve_lat_single_seg(&mut buf_ref, &mut ref_s);
            tiles_s.init_and_step_single(&mut buf_crt);
            sieve_small_u16_single_seg(&mut buf_crt, &mut rem_u16_s);
            assert_eq!(buf_crt, buf_ref, "Single-seg CRT tile mismatch at row={}", row);
        }

        // Multi-segment check (3 segments of 2048 bytes each = 6144 bytes per row)
        let mut ref_m = ref_primes.clone();
        let mut seg_ref = vec![0u8; 2048];
        let mut seg_crt = vec![0u8; 2048];
        for row in 0..8 {
            for e in &mut ref_m {
                e.seg_pos = e.cur_pos;
                let n = e.cur_pos + e.root_ij;
                e.cur_pos = if n >= e.r { n - e.r } else { n };
            }
            for e in &mut rem_multi {
                e.seg_pos = e.cur_pos;
                let n = e.cur_pos + e.root_ij;
                e.cur_pos = if n >= e.r { n - e.r } else { n };
            }
            tiles.begin_multi_seg_row();
            for seg in 0..3 {
                seg_ref.fill(0);
                sieve_lat_multi_seg(&mut seg_ref, &mut ref_m);
                tiles.init_and_step_multi_seg(&mut seg_crt);
                sieve_lat_multi_seg(&mut seg_crt, &mut rem_multi);
                assert_eq!(seg_crt, seg_ref, "Multi-seg CRT tile mismatch row={} seg={}", row, seg);
            }
        }
    }

    #[test]
    fn test_cpu_barrett_and_u16_fk_exact() {
        let mut rng = Rng::from_seed(0xBA77_E770_F001_0016);
        let test_primes = [2u64, 3, 5, 17, 257, 65537, 250_007, 400_009, 1_000_003];
        for &r in &test_primes {
            let recip = ((1u128 << 64) / (r as u128)) as u64;
            for _ in 0..64 {
                let x = rng.next_u64();
                assert_eq!(barrett_mod_u64(x, r, recip), x % r);
                let s = (rng.next_u64() as i64) >> 1;
                assert_eq!(barrett_rem_i64(s, r, recip), rem_i64_mod_u64(s, r));
            }
            for _ in 0..32 {
                let a = (rng.next_u64() % r) as u32;
                assert_eq!(
                    mod_inv_u32_fast(a, r as u32).map(|v| v as u64),
                    mod_inv_u64(a as u64, r)
                );
            }
        }
        // Verify u16 monotonic-lp sentinel FK buckets match exact scalar sieve_lat_single_seg!
        let half_i = 16_384u32;
        let seg_len = (2 * half_i) as usize;
        let max_j = 32u32;
        let fk_primes = [(65537u32, 9u8), (99991, 9), (150001, 10), (250007, 10), (399989, 11)];
        let mut ref_p = Vec::new();
        let mut buckets = FlatFkBuckets::new();
        buckets.reset((max_j + 1) as usize, 4); // tiny stride=4 forces overflow path testing too!
        let mut last_lp = 0xFFu8;
        for &(r, lp) in &fk_primes {
            let root_ij = (rng.next_u64() as u32) % r;
            let cur_pos = (root_ij + half_i) % r;
            ref_p.push(LatPrime { r, root_ij, cur_pos, seg_pos: 0, lp });
            if lp != last_lp {
                let sent = 0x8000u16 | (lp as u16);
                buckets.push_sentinel_all(max_j as usize, sent);
                last_lp = lp;
            }
            fk_scatter_row_buckets_u16(r, root_ij, half_i, max_j, false, &mut buckets);
        }
        let mut buf_ref = vec![0u8; seg_len];
        let mut buf_fk = vec![0u8; seg_len];
        for j in 1..=(max_j as usize) {
            buf_ref.fill(0);
            buf_fk.fill(0);
            sieve_lat_single_seg(&mut buf_ref, &mut ref_p);
            apply_fk_bucket_u16(&mut buf_fk, &buckets, j);
            assert_eq!(buf_fk, buf_ref, "u16 FK bucket mismatch at j={}", j);
        }
    }

    #[test]
    fn test_cpu_batch_inv_branchless_and_neon_scan_exact() {
        let mut rng = Rng::from_seed(0xC0DE_BA7C_8811_0042);

        // 1. Exactness of Montgomery 8x batch inversion across primes + zeros + composite fallback
        let primes = sieve_primes(50_000);
        for &r in primes.iter().skip(1).step_by(17).chain([15u64, 65537, 399_989].iter()) {
            let recip = ((1u128 << 64) / (r as u128)) as u64;
            for k in 1..=8usize {
                let mut vals = [0u64; 8];
                let mut out = [0u64; 8];
                for t in 0..k {
                    vals[t] = if (rng.next_u64() & 7) == 0 {
                        0
                    } else {
                        rng.next_u64() % r
                    };
                }
                batch_inv_mod_r_u32(&vals[..k], r, recip, &mut out[..k]);
                for t in 0..k {
                    let expected = mod_inv_u64(vals[t], r).unwrap_or(0);
                    assert_eq!(
                        out[t], expected,
                        "batch_inv mismatch r={} k={} t={} v={}",
                        r, k, t, vals[t]
                    );
                }
            }
        }

        // 2. Exactness of Alg-First 64-byte NEON scan_dual_threshold vs scalar reference
        for &len in &[0usize, 1, 17, 63, 64, 65, 127, 128, 129, 1000, 4096, 4113] {
            let mut rat = vec![0u8; len];
            let mut alg = vec![0u8; len];
            for mode in 0..4usize {
                for i in 0..len {
                    rat[i] = (rng.next_u64() & 0xFF) as u8;
                    alg[i] = match mode {
                        0 => (rng.next_u64() % 180) as u8, // 0% alg hits
                        1 => if (rng.next_u64() & 255) == 0 { 220 } else { 50 }, // ~0.4% hits
                        2 => (rng.next_u64() & 0xFF) as u8, // ~20% hits
                        _ => 255, // 100% alg hits
                    };
                }
                let r_th = 190u8;
                let a_th = 200u8;
                let mut got = Vec::new();
                scan_dual_threshold(&rat, &alg, r_th, a_th, &mut got);
                let expected: Vec<usize> = (0..len)
                    .filter(|&i| rat[i] >= r_th && alg[i] >= a_th)
                    .collect();
                assert_eq!(got, expected, "scan_dual_threshold mismatch len={} mode={}", len, mode);
            }
        }

        // 3. Bit-exactness of branchless dummy-sink mid4 / mid2 / large u16 sieves vs scalar reference
        let seg_len = 32_768usize;
        let mut mid4_p = Vec::new();
        let mut mid2_p = Vec::new();
        let mut med_p = Vec::new();
        let mut ref_p = Vec::new();
        for &r64 in &[8192u64, 8209, 12007, 16381, 16384, 16411, 24001, 32749, 32768, 32771, 49999, 65521] {
            let root_ij = (rng.next_u64() % r64) as u16;
            let cur_pos = (rng.next_u64() % r64) as u16;
            let lp = (1 + (rng.next_u64() % 13)) as u8;
            let sp = SmallLatPrime { r: r64 as u16, root_ij, cur_pos, lp, _pad: 0 };
            ref_p.push(LatPrime {
                r: r64 as u32,
                root_ij: root_ij as u32,
                cur_pos: cur_pos as u32,
                seg_pos: 0,
                lp,
            });
            if r64 >= seg_len as u64 {
                med_p.push(sp);
            } else if r64 >= (seg_len as u64 + 1) / 2 {
                mid2_p.push(sp);
            } else {
                mid4_p.push(sp);
            }
        }
        let mut buf_ref = vec![0u8; seg_len];
        let mut buf_bl = vec![0u8; seg_len + 64];
        for row in 0..24 {
            buf_ref.fill(0);
            buf_bl[..seg_len].fill(0);
            sieve_lat_single_seg(&mut buf_ref, &mut ref_p);
            sieve_mid4_u16_branchless(&mut buf_bl, seg_len, &mut mid4_p);
            sieve_mid2_u16_branchless(&mut buf_bl, seg_len, &mut mid2_p);
            sieve_large_u16_branchless(&mut buf_bl, seg_len, &mut med_p);
            assert_eq!(&buf_bl[..seg_len], &buf_ref[..], "branchless u16 sieve mismatch row={}", row);
        }
    }

    #[test]
    fn test_cpu_slab_fk_and_fast_euclid_exact() {
        let mut rng = Rng::from_seed(0x1313_F4B0);
        // 1. Exactness of Gauss-Kuzmin mod_inv_u32_fast_inner::<true> vs reference
        for &r in &[3u32, 5, 17, 257, 65521, 999_983, 3_999_971, 16_777_213] {
            for _ in 0..200 {
                let a = (rng.next_u64() as u32) % (r.saturating_mul(2).max(1));
                let r_std = mod_inv_u32_fast_inner::<false>(a, r);
                let r_gk = mod_inv_u32_fast_inner::<true>(a, r);
                assert_eq!(r_gk, r_std, "mod_inv GK mismatch a={} r={}", a, r);
            }
        }
        // 2. Bit-exactness of 2-level SlabFkBuckets + GK FK vs FlatFkBuckets across 241 primes
        let half_i = 16_384u32;
        let w = (2 * half_i) as usize;
        let max_j = 192usize;
        let num_slabs = (max_j + CPU_FK_SLAB_ROWS - 1) >> CPU_FK_SLAB_SHIFT;
        let mut flat = FlatFkBuckets::new();
        flat.reset(max_j + 1, 256);
        let mut slabs = SlabFkBuckets::new();
        slabs.reset(num_slabs, 256 * CPU_FK_SLAB_ROWS);
        let mut sub = FlatFkBuckets::new();

        let mut last_lp = 0xFFu8;
        let mut primes: Vec<(u32, u32, u8)> = Vec::new();
        for _ in 0..240 {
            let r = 65_537u32 + ((rng.next_u64() as u32) % 3_900_000) | 1;
            let root = (rng.next_u64() as u32) % r;
            let lp = (((r as f64).log2() * 1.0).round() as u8).clamp(1, 40);
            primes.push((r, root, lp));
        }
        primes.push((70_001, 0, 16)); // root_ij == 0 edge case!
        primes.sort_unstable_by_key(|e| e.0);

        for &(r, root, lp) in &primes {
            if lp != last_lp {
                flat.push_sentinel_all(max_j, 0x8000u16 | (lp as u16));
                slabs.push_sentinel_all(num_slabs, lp);
                last_lp = lp;
            }
            fk_scatter_row_buckets_u16_inner::<false>(r, root, half_i, max_j as u32, false, &mut flat);
            fk_scatter_slab_buckets_u32::<true>(r, root, half_i, max_j as u32, false, &mut slabs);
        }

        let mut buf_flat = vec![0u8; w];
        let mut buf_slab = vec![0u8; w];
        for j in 1..=max_j {
            if ((j - 1) & CPU_FK_SLAB_MASK) == 0 {
                let slab = (j - 1) >> CPU_FK_SLAB_SHIFT;
                let slab_rows = CPU_FK_SLAB_ROWS.min(max_j - slab * CPU_FK_SLAB_ROWS);
                slabs.populate_sub_buckets(slab, &mut sub, slab_rows, 256);
            }
            buf_flat.fill(0);
            buf_slab.fill(0);
            apply_fk_bucket_u16(&mut buf_flat, &flat, j);
            apply_fk_bucket_u16(&mut buf_slab, &sub, (j - 1) & CPU_FK_SLAB_MASK);
            assert_eq!(buf_slab, buf_flat, "SlabFkBuckets mismatch at row j={}", j);
        }
    }

    #[test]
    fn test_cpu_side0_even_pack_matches_exact() {
        // Round 15 Step 6: Verify even-j odd-i packed CPU side-0-only sieve (`even_pack = true`)
        // matches `even_pack = false` on a realistic FK-bucketed factor base (B=200k, 8192x128)!
        let f = crate::nfs::poly::PolyI::new(vec![
            BigInt::from_i64(-11),
            BigInt::from_i64(5),
            BigInt::from_i64(-7),
            BigInt::from_i64(3),
            BigInt::from_i64(1),
        ]);
        let fd = f.derivative();
        let mut ideals = Vec::new();
        for &r in &crate::nfs::math::sieve_primes(200_000) {
            let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
            for sr in f.roots_mod_prime(r) {
                if fd.eval_mod_u64(sr, r) != 0 {
                    ideals.push((r, sr, lp));
                }
            }
        }
        let prep = PreparedSide0Fb::new(&f, &ideals, &[], 200_000, 1.5, 4);
        let mut sqs = Vec::new();
        let mut q = 250_007u64;
        while sqs.len() < 4 {
            if crate::nfs::math::is_prime_u64(q) {
                for sr in f.roots_mod_prime(q) {
                    if fd.eval_mod_u64(sr, q) != 0 && sqs.len() < 4 {
                        sqs.push((q, sr));
                    }
                }
            }
            q += 2;
        }
        let mut c_off = sieve_side0_only_batch_cpu_neon_prepared_ep(
            &prep, 1.0, &[], 200_000, 1, 1.5, &sqs, 8192, 64, 4.0, true, Some(false), 2,
        );
        let mut c_on = sieve_side0_only_batch_cpu_neon_prepared_ep(
            &prep, 1.0, &[], 200_000, 1, 1.5, &sqs, 8192, 64, 4.0, true, Some(true), 2,
        );
        c_off.sort_unstable();
        c_on.sort_unstable();
        assert!(!c_off.is_empty(), "expected side-0 candidates");
        assert_eq!(c_on, c_off, "CPU side-0 even_pack candidates != reference!");
    }
}
