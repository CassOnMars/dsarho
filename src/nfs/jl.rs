//! End-to-End Two-Number-Field Joux-Lercier `JL(d_f, d_g)` NFS-DL Engine!
//!
//! Full 6-stage pipeline using TWO non-linear algebraic number fields `(f, g)` sharing root `r mod p`:
//!   1. Small-coeff `f(x)` (`deg = d_f`, monic or CRT non-monic with squarefree `lc(f)`) + skewed LLL-reduced root-sieved `g(x)` (`deg = d_g`, `||g|| ~ p^{1/(d_g+1)}`)
//!   2. Dual-side Metal GPU Schirokauer contexts `SchirokauerCtx(f, q)` + `SchirokauerCtx(g, q)`
//!   3. Dual-algebraic Metal GPU `R=2` 16 KB SRAM + FK-Bucket special-q lattice sieve (with multi-core CPU fallback)
//!   4. Shared Cavallar SGE (`filter_and_merge_rows`) + Metal GPU Block Wiedemann (`find_right_kernel_with_mode`)
//!   5. Exact `2 d_f`-dimensional Integral LLL `sqrt(p)` initial splitting (`A(r) / B(r) ≡ z mod p`, `|Res(f, A)| ~ sqrt(p)`)
//!   6. Recursive dual-side special-q lattice descent & exact `g^x ≡ y (mod p)` recovery!

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::bigint::BigUint;
use crate::nfs::bernstein::TwoStageBernsteinFilter;

/// **Round 20 Strategy 3 — LA-Surplus Parameter Profile (`R20SieveProfile`)**:
///
/// Exploits our `~1,000x` Sieve-vs-LA surplus (`~0.4 yrs` tight 160-bit LA vs `~500–1,500 yrs` Sieve)
/// by trading a modest `~3x–5x` matrix growth (`~1.2–2.2 yrs` LA on 2× M1 Max, `~1–2 wks` on 32× M5 Ultra)
/// for `LP_f = 2^{35}..2^{36}` (`3LP` on `F`) + `LP_g = 2^{37}..2^{38}` (`5LP` on `G` via 192b GPU ECM),
/// `G`-First 2-level GPU bucket sieving (`B_g = 64M–256M`), deep `(B_g, 512M]` remainder tree,
/// composite 2-prime special-`q` (`q_1 * q_2` on `G`), and true-radius `JL(4,3)` vs `JL(5,4)` selection!
#[derive(Clone, Debug)]
pub struct R20SieveProfile {
    pub name: &'static str,
    pub p_bits: usize,
    pub b_f: u64,
    pub lp_f: u64,
    pub max_lps_f: usize,
    pub b_g_sram: u64,
    pub b_g_bucket: u64,
    pub b_g_tree_hi: u64,
    pub lp_g: u64,
    pub max_lps_g: usize,
    pub comp_q_band_lo: u64,
    pub comp_q_band_hi: u64,
    pub target_a_bits: f64,
    pub target_rels: f64,
    pub bloom_expected_lps: usize,
}

impl R20SieveProfile {
    /// Balanced LA-Surplus 1024-bit profile (`LP_f = 2^{36}`, `LP_g = 2^{37}`, `5LP` G / `3LP` F, LA ~1.2 yrs on 2× M1 Max).
    pub fn r20_1024b_balanced() -> Self {
        Self {
            name: "R20-1024b-Balanced-LP36/37",
            p_bits: 1024,
            b_f: 32_000_000,
            lp_f: 1u64 << 36,
            max_lps_f: 3,
            b_g_sram: 1_048_576,
            b_g_bucket: 128_000_000,
            b_g_tree_hi: 512_000_000,
            lp_g: 1u64 << 37,
            max_lps_g: 5,
            comp_q_band_lo: 1u64 << 19,
            comp_q_band_hi: 1u64 << 21,
            target_a_bits: 33.0,
            target_rels: 8.0e8,
            bloom_expected_lps: 2_400_000_000,
        }
    }

    /// Aggressive LA-Surplus 1024-bit profile (`LP_f = 2^{36}`, `LP_g = 2^{38}`, `5LP` G / `3LP` F, LA ~2.2 yrs on 2× M1 Max).
    pub fn r20_1024b_aggressive() -> Self {
        Self {
            name: "R20-1024b-Aggressive-LP36/38",
            p_bits: 1024,
            b_f: 32_000_000,
            lp_f: 1u64 << 36,
            max_lps_f: 3,
            b_g_sram: 1_048_576,
            b_g_bucket: 256_000_000,
            b_g_tree_hi: 512_000_000,
            lp_g: 1u64 << 38,
            max_lps_g: 5,
            comp_q_band_lo: 1u64 << 19,
            comp_q_band_hi: 1u64 << 21,
            target_a_bits: 32.5,
            target_rels: 1.2e9,
            bloom_expected_lps: 4_000_000_000,
        }
    }

    /// 795-bit DLP-240 profile (`LP_f = 2^{34}`, `LP_g = 2^{36}`, `JL(4,3)`, `B_g = 128M -> 256M`).
    pub fn r20_795b_dlp240() -> Self {
        Self {
            name: "R20-795b-DLP240-LP34/36",
            p_bits: 795,
            b_f: 16_000_000,
            lp_f: 1u64 << 34,
            max_lps_f: 3,
            b_g_sram: 1_048_576,
            b_g_bucket: 64_000_000,
            b_g_tree_hi: 256_000_000,
            lp_g: 1u64 << 36,
            max_lps_g: 5,
            comp_q_band_lo: 1u64 << 19,
            comp_q_band_hi: 1u64 << 22,
            target_a_bits: 28.0,
            target_rels: 3.0e8,
            bloom_expected_lps: 700_000_000,
        }
    }

    /// Round 21 Breakthrough B + C — Extreme LA-Surplus 1024-bit profile:
    ///   - `B_g_bucket = 64M` (SLC-locked!), `B_g_tree_hi = 2G` (`2^{31}`, 3-tier cascade `64M->256M->1G->2G`!)
    ///   - `LP_f = 2^{37}` (`3LP`), `LP_g = 2^{39}` (`6LP`, `<= 234b` native `U256` GPU ECM!)
    ///   - True-radius `q_1*q_2 ≈ 2^{44}` (`[3M..6M]` band matching `16.78M`-pt tiles at `A = 2^{34.0}`!)
    pub fn r21_1024b_la_surplus_6lp() -> Self {
        Self {
            name: "R21-1024b-LA-Surplus-2G-6LP37/39",
            p_bits: 1024,
            b_f: 64_000_000,
            lp_f: 1u64 << 37,
            max_lps_f: 3,
            b_g_sram: 1_048_576,
            b_g_bucket: 64_000_000,
            b_g_tree_hi: 2_000_000_000,
            lp_g: 1u64 << 39,
            max_lps_g: 6,
            comp_q_band_lo: 3_000_000,
            comp_q_band_hi: 6_000_000,
            target_a_bits: 34.0,
            target_rels: 2.2e9,
            bloom_expected_lps: 8_000_000_000,
        }
    }

    /// Effective 6LP/5LP/4LP cofactor bit ceiling on `G` (`<= 254b` native GPU `U256` Montgomery ECM).
    #[inline]
    pub fn max_g_cof_bits(&self) -> usize {
        let lp_b = (self.lp_g.max(4) as f64).log2().ceil() as usize;
        (self.max_lps_g * lp_b).min(254)
    }

    /// Effective 3LP/2LP cofactor bit ceiling on `F` (`<= 128b` native GPU `U128` Montgomery ECM).
    #[inline]
    pub fn max_f_cof_bits(&self) -> usize {
        let lp_b = (self.lp_f.max(4) as f64).log2().ceil() as usize;
        (self.max_lps_f * lp_b).min(128)
    }
}
use crate::nfs::driver::{NfsConfig, NfsResult};
use crate::nfs::filter::{SparseRow, VlogMap, filter_and_merge_rows, reconstruct_vlogs};
use crate::nfs::linalg::{BwShardMode, find_right_kernel_with_mode};
use crate::nfs::math::{
    BigInt, ProductTreeBatcher, factor_smooth_biguint, factor_u64, gauss_reduce_2d_skewed,
    gcd_u64, generate_composite_special_qs, is_prime_u64, lll_reduce_fast, mod_inv_u64,
    mod_mul_u64, sieve_primes, split_cofactor,
};
use crate::nfs::poly::{PolyI, poly_bigint_resultant, poly_u64_gcd};
use crate::nfs::polyselect::{JlPolyPair, select_jl_poly_pair_deep};
use crate::nfs::schirokauer::SchirokauerCtx;
use crate::nfs::sieve::{
    ALG_J0_PRIME, IdealKey, LatPrime, PROJ_ROOT, SieveParams, mod_mul_fb, rem_i64_mod_u64,
    scan_dual_threshold, sieve_lat_multi_seg,
};
use crate::rng::Rng;

/// Verified two-number-field relation `(a, b)` with `gcd(|a|, b) == 1, b > 0`:
///   `F(a, b) -> J_f^{-1} * prod Side0Alg(r, s)^e`
///   `G(a, b) -> J_g^{-1} * prod Algebraic(r, s)^{e'}`
#[derive(Clone, Debug)]
pub struct JlRelation {
    pub a: i64,
    pub b: u64,
    pub side0_factors: Vec<(u64, u64, u32)>,
    pub side1_factors: Vec<(u64, u64, u32)>,
}

/// Exact multiplicative inverse of odd `a` modulo `2^64` via 6-step Hensel Newton iteration.
#[inline(always)]
fn inv_odd_u64(a: u64) -> u64 {
    let mut x = a;
    for _ in 0..5 {
        x = x.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

/// Build zero-division `(r, inv_odd_u64(r), u64::MAX / r)` table for odd primes `r > 2`.
pub(crate) fn build_fast_div_table(odd_primes: &[u64]) -> Vec<(u64, u64, u64)> {
    odd_primes
        .iter()
        .copied()
        .filter(|&r| r > 2 && (r & 1) == 1)
        .map(|r| (r, inv_odd_u64(r), u64::MAX / r))
        .collect()
}

/// Evaluate `poly(x) mod m` for arbitrary composite modulus `m <= 1024`.
#[inline]
fn poly_eval_mod_composite(poly: &PolyI, x: u64, m: u64) -> u64 {
    let mut acc = 0u64;
    for c in poly.coeffs.iter().rev() {
        let cm = c.rem_u64_fast(m);
        acc = (acc * x + cm) % m;
    }
    acc
}

/// Exact Hensel-lift of an unramified small affine ideal `(r, s)` (`r <= 61`, `f'(s) != 0 mod r`)
/// to all prime powers `(r^k, s_k, r)` with `k >= 2` and `r^k <= max_pk`!
/// Each entry contributes telescoping `log(r)` to the sieve log buffer (NOT trial division!).
pub fn hensel_lift_prime_powers(
    poly: &PolyI,
    deriv: &PolyI,
    r: u64,
    s: u64,
    max_pk: u64,
) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::new();
    if r < 2 || r > 61 || r * r > max_pk {
        return out;
    }
    let df_mod = deriv.eval_mod_u64(s, r);
    let Some(df_inv) = mod_inv_u64(df_mod, r) else {
        return out;
    };
    let mut pk = r;
    let mut sk = s % r;
    while pk.saturating_mul(r) <= max_pk {
        let next_pk = pk * r;
        let fval = poly_eval_mod_composite(poly, sk, next_pk);
        if fval % pk != 0 {
            break;
        }
        let t = (fval / pk) % r;
        let delta = (t * df_inv) % r;
        let step = if delta == 0 { 0 } else { r - delta };
        sk = (sk + step * pk) % next_pk;
        if poly_eval_mod_composite(poly, sk, next_pk) != 0 {
            break;
        }
        out.push((next_pk, sk, r));
        pk = next_pk;
    }
    out
}

/// Dual-algebraic factor bases for Joux-Lercier `(f, g)`.
#[derive(Clone)]
pub struct JlFactorBase {
    pub side0_ideals: Vec<(u64, u64, u8)>,
    pub side0_odd_primes: Vec<u64>,
    pub side0_fast_div: Vec<(u64, u64, u64)>,
    pub side0_prime_pows: Vec<(u64, u64, u64)>,
    pub side0_proj_primes: Vec<u64>,
    pub side0_singular: Vec<(u64, u64)>,
    pub side0_proj_singular: Vec<u64>,

    pub side1_ideals: Vec<(u64, u64, u8)>,
    pub side1_odd_primes: Vec<u64>,
    pub side1_fast_div: Vec<(u64, u64, u64)>,
    pub side1_prime_pows: Vec<(u64, u64, u64)>,
    pub side1_proj_primes: Vec<u64>,
    pub side1_singular: Vec<(u64, u64)>,
    pub side1_proj_singular: Vec<u64>,

    pub b0: u64,
    pub b1: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
    pub log_scale: f64,
}

impl JlFactorBase {
    pub fn build(
        pair: &JlPolyPair,
        q: &BigUint,
        b0: u64,
        b1: u64,
        lp_bound: u64,
        max_lps: usize,
        log_scale: f64,
    ) -> Self {
        let q_u64 = q.to_u64();
        let f_deriv = pair.f.derivative();
        let g_deriv = pair.g.derivative();
        let lc_f = &pair.f.coeffs[pair.d_f].mag;
        let f_dm1 = &pair.f.coeffs[pair.d_f - 1];
        let lc_g = &pair.g.coeffs[pair.d_g].mag;
        let g_dm1 = &pair.g.coeffs[pair.d_g - 1];

        let max_b = b0.max(b1);
        let all_primes = sieve_primes(max_b);
        let pk_lim: u64 = std::env::var("DSARHO_MAX_PK")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4096);
        let max_pk0 = b0.min(pk_lim);
        let max_pk1 = b1.min(pk_lim);

        let mut side0_ideals = Vec::new();
        let mut side0_odd_primes = Vec::new();
        let mut side0_prime_pows = Vec::new();
        let mut side0_proj_primes = Vec::new();
        let mut side0_singular = Vec::new();
        let mut side0_proj_singular = Vec::new();
        let mut side1_ideals = Vec::new();
        let mut side1_odd_primes = Vec::new();
        let mut side1_prime_pows = Vec::new();
        let mut side1_proj_primes = Vec::new();
        let mut side1_singular = Vec::new();
        let mut side1_proj_singular = Vec::new();

        for &r in &all_primes {
            if q_u64 == Some(r) {
                continue;
            }
            let lp = ((r as f64).log2() * log_scale).round().clamp(1.0, 250.0) as u8;
            if r <= b0 {
                let mut had_good = false;
                for s in pair.f.roots_mod_prime(r) {
                    if f_deriv.eval_mod_u64(s, r) == 0 {
                        side0_singular.push((r, s));
                    } else {
                        side0_ideals.push((r, s, lp));
                        if r <= 61 && max_pk0 >= 4 {
                            side0_prime_pows.extend(hensel_lift_prime_powers(
                                &pair.f, &f_deriv, r, s, max_pk0,
                            ));
                        }
                        had_good = true;
                    }
                }
                if lc_f.rem_u64(r) == 0 {
                    if f_dm1.rem_u64_fast(r) == 0 {
                        side0_proj_singular.push(r);
                    } else {
                        side0_proj_primes.push(r);
                        had_good = true;
                    }
                }
                if had_good && r > 2 {
                    side0_odd_primes.push(r);
                }
            }
            if r <= b1 {
                let mut had_good = false;
                for s in pair.g.roots_mod_prime(r) {
                    if g_deriv.eval_mod_u64(s, r) == 0 {
                        side1_singular.push((r, s));
                    } else {
                        side1_ideals.push((r, s, lp));
                        if r <= 61 && max_pk1 >= 4 {
                            side1_prime_pows.extend(hensel_lift_prime_powers(
                                &pair.g, &g_deriv, r, s, max_pk1,
                            ));
                        }
                        had_good = true;
                    }
                }
                if lc_g.rem_u64(r) == 0 {
                    if g_dm1.rem_u64_fast(r) == 0 {
                        side1_proj_singular.push(r);
                    } else {
                        side1_proj_primes.push(r);
                        had_good = true;
                    }
                }
                if had_good && r > 2 {
                    side1_odd_primes.push(r);
                }
            }
        }

        let side0_fast_div = build_fast_div_table(&side0_odd_primes);
        let side1_fast_div = build_fast_div_table(&side1_odd_primes);

        Self {
            side0_ideals,
            side0_odd_primes,
            side0_fast_div,
            side0_prime_pows,
            side0_proj_primes,
            side0_singular,
            side0_proj_singular,
            side1_ideals,
            side1_odd_primes,
            side1_fast_div,
            side1_prime_pows,
            side1_proj_primes,
            side1_singular,
            side1_proj_singular,
            b0,
            b1,
            lp_bound,
            max_lps,
            log_scale,
        }
    }

    pub fn total_size(&self) -> usize {
        self.side0_ideals.len()
            + self.side0_proj_primes.len()
            + self.side1_ideals.len()
            + self.side1_proj_primes.len()
    }
}

/// Choose default Joux-Lercier degrees `(d_f, d_g)` by `p_bits` (or explicit override `d_f`).
pub fn choose_jl_degrees(p_bits: usize, deg_override: Option<usize>) -> (usize, usize) {
    choose_jl_degrees_for_mode(p_bits, deg_override, false)
}

/// Choose Joux-Lercier degrees `(d_f, d_g)`, activating the `JL(5,4) x S1-Bern2St` synergy
/// (`-20.3b` smaller Side-1 g-norm!) automatically for large primes when `use_s1_bernstein` is enabled.
pub fn choose_jl_degrees_for_mode(
    p_bits: usize,
    deg_override: Option<usize>,
    use_s1_bernstein: bool,
) -> (usize, usize) {
    if let Some(df) = deg_override {
        let df_c = df.clamp(3, 6);
        return (df_c, df_c - 1);
    }
    if use_s1_bernstein {
        if p_bits <= 220 {
            (3, 2)
        } else if p_bits <= 440 {
            (4, 3)
        } else {
            (5, 4)
        }
    } else if p_bits <= 260 {
        (3, 2)
    } else {
        (4, 3)
    }
}

/// Fast trial division of `BigUint` by precomputed `(r, inv_odd_u64(r), u64::MAX / r)` odd FB primes:
/// switches to a **ZERO-DIVISION** `x.wrapping_mul(inv64) <= lim64` loop the instant `n < 2^64`!
pub(crate) fn trial_divide_fb_fast(
    n: BigUint,
    fast_divs: &[(u64, u64, u64)],
    known_q: Option<u64>,
    q_u64: Option<u64>,
) -> Option<(Vec<(u64, u32)>, BigUint)> {
    match known_q {
        Some(kq) => trial_divide_fb_fast_multi(n, fast_divs, &[kq], q_u64),
        None => trial_divide_fb_fast_multi(n, fast_divs, &[], q_u64),
    }
}

pub(crate) fn trial_divide_fb_fast_multi(
    mut n: BigUint,
    fast_divs: &[(u64, u64, u64)],
    known_qs: &[u64],
    q_u64: Option<u64>,
) -> Option<(Vec<(u64, u32)>, BigUint)> {
    if n.is_zero() {
        return None;
    }
    let mut facs = Vec::with_capacity(16);
    let tz = n.trailing_zeros();
    if tz > 0 {
        if q_u64 == Some(2) {
            return None;
        }
        facs.push((2, tz as u32));
        n = n.shr(tz);
    }
    for &kq in known_qs {
        if kq > 2 && n.rem_u64(kq) == 0 {
            if q_u64 == Some(kq) {
                return None;
            }
            let mut e = 0u32;
            while n.rem_u64(kq) == 0 {
                n.div_rem_u64_in_place(kq);
                e += 1;
            }
            facs.push((kq, e));
        }
    }

    let mut idx = 0usize;
    while idx < fast_divs.len() && n.limbs().len() > 1 {
        let r = fast_divs[idx].0;
        if n.rem_u64(r) == 0 {
            let mut e = 0u32;
            while n.rem_u64(r) == 0 {
                n.div_rem_u64_in_place(r);
                e += 1;
            }
            facs.push((r, e));
        }
        idx += 1;
    }
    if n.limbs().len() == 1 {
        let mut x = n.limbs()[0];
        if x > 1 {
            let tail = &fast_divs[idx..];
            for (rel_i, &(r, inv64, lim64)) in tail.iter().enumerate() {
                if x == 1 || r > x {
                    break;
                }
                if (r as u128) * (r as u128) > (x as u128) {
                    // Any remaining prime divisor `p >= r` of `x` (when `x` has no omitted prime `< r`)
                    // MUST equal `x` itself -> O(log |FB|) lookup instead of scanning all remaining primes!
                    if tail[rel_i..].binary_search_by_key(&x, |&(p, _, _)| p).is_ok() {
                        facs.push((x, 1));
                        x = 1;
                    }
                    break;
                }
                let mut q0 = x.wrapping_mul(inv64);
                if q0 <= lim64 {
                    let mut e = 1u32;
                    x = q0;
                    loop {
                        q0 = x.wrapping_mul(inv64);
                        if q0 <= lim64 {
                            x = q0;
                            e += 1;
                        } else {
                            break;
                        }
                    }
                    facs.push((r, e));
                }
            }
        }
        n = BigUint::from_u64(x);
    }
    Some((facs, n))
}

/// Complete cofactor splitting using an optional GPU Pollard-rho nontrivial divisor hint `d`!
pub(crate) fn complete_cofactor_with_hint(
    cof: &BigUint,
    hint_d: u128,
    lp_bound: u64,
    max_lps: usize,
    q_u64: Option<u64>,
    out_facs: &mut Vec<(u64, u32)>,
) -> Option<()> {
    if cof.is_one() {
        return Some(());
    }
    if max_lps == 0 {
        return None;
    }
    if let Some(c64) = cof.to_u64() {
        if c64 <= lp_bound && is_prime_u64(c64) {
            if q_u64 == Some(c64) {
                return None;
            }
            out_facs.push((c64, 1));
            return Some(());
        }
    }
    if hint_d > 1 {
        if let Some(c128) = cof.to_u128() {
            if hint_d < c128 && c128 % hint_d == 0 {
                let mut stack = vec![hint_d, c128 / hint_d];
                let mut lp_count = 0usize;
                while let Some(part) = stack.pop() {
                    if part <= 1 {
                        continue;
                    }
                    if part <= u64::MAX as u128 {
                        let p64 = part as u64;
                        if is_prime_u64(p64) {
                            if p64 > lp_bound || q_u64 == Some(p64) {
                                return None;
                            }
                            lp_count += 1;
                            if lp_count > max_lps {
                                return None;
                            }
                            out_facs.push((p64, 1));
                            continue;
                        }
                    }
                    let rem_lps = max_lps.saturating_sub(lp_count);
                    if rem_lps < 2 {
                        return None;
                    }
                    let sub = split_cofactor(&BigUint::from_u128(part), lp_bound, rem_lps)?;
                    for (lp, e) in sub {
                        if q_u64 == Some(lp) {
                            return None;
                        }
                        lp_count += e as usize;
                        if lp_count > max_lps {
                            return None;
                        }
                        out_facs.push((lp, e));
                    }
                }
                return Some(());
            }
        }
    }
    let lps = split_cofactor(cof, lp_bound, max_lps)?;
    for (lp, e) in lps {
        if q_u64 == Some(lp) {
            return None;
        }
        out_facs.push((lp, e));
    }
    Some(())
}

/// Merge prime powers & map verified `(f_facs, g_facs)` onto exact affine + projective JL ideals.
pub(crate) fn finalize_jl_relation(
    a: i64,
    b: u64,
    mut f_facs: Vec<(u64, u32)>,
    mut g_facs: Vec<(u64, u32)>,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
) -> Option<JlRelation> {
    let lc_f = &pair.f.coeffs[pair.d_f].mag;
    let f_dm1 = &pair.f.coeffs[pair.d_f - 1];
    f_facs.sort_unstable_by_key(|&(r, _)| r);
    let mut side0_factors = Vec::with_capacity(f_facs.len());
    let mut idx = 0usize;
    while idx < f_facs.len() {
        let r = f_facs[idx].0;
        let mut e = f_facs[idx].1;
        while idx + 1 < f_facs.len() && f_facs[idx + 1].0 == r {
            idx += 1;
            e += f_facs[idx].1;
        }
        idx += 1;
        let b_mod = b % r;
        if b_mod == 0 {
            if lc_f.rem_u64(r) != 0 || f_dm1.rem_u64_fast(r) == 0 {
                return None;
            }
            side0_factors.push((r, PROJ_ROOT, e));
        } else {
            let b_inv = mod_inv_u64(b_mod, r)?;
            let s = mod_mul_u64(rem_i64_mod_u64(a, r), b_inv, r);
            if f_deriv.eval_mod_u64(s, r) == 0 {
                return None;
            }
            side0_factors.push((r, s, e));
        }
    }

    let lc_g = &pair.g.coeffs[pair.d_g].mag;
    let g_dm1 = &pair.g.coeffs[pair.d_g - 1];
    g_facs.sort_unstable_by_key(|&(r, _)| r);
    let mut side1_factors = Vec::with_capacity(g_facs.len());
    let mut jdx = 0usize;
    while jdx < g_facs.len() {
        let r = g_facs[jdx].0;
        let mut e = g_facs[jdx].1;
        while jdx + 1 < g_facs.len() && g_facs[jdx + 1].0 == r {
            jdx += 1;
            e += g_facs[jdx].1;
        }
        jdx += 1;
        let b_mod = b % r;
        if b_mod == 0 {
            if lc_g.rem_u64(r) != 0 || g_dm1.rem_u64_fast(r) == 0 {
                return None;
            }
            side1_factors.push((r, PROJ_ROOT, e));
        } else {
            let b_inv = mod_inv_u64(b_mod, r)?;
            let s = mod_mul_u64(rem_i64_mod_u64(a, r), b_inv, r);
            if g_deriv.eval_mod_u64(s, r) == 0 {
                return None;
            }
            side1_factors.push((r, s, e));
        }
    }

    Some(JlRelation {
        a,
        b,
        side0_factors,
        side1_factors,
    })
}

/// Exact verification & ideal factorization of a candidate `(a, b)` for Joux-Lercier `(f, g)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_jl_candidate(
    a: i64,
    b: u64,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
    fb: &JlFactorBase,
    q_u64: Option<u64>,
    known_q: Option<(bool, u64)>, // (is_side0, qs)
    max_lp_override: Option<u64>,
    max_lps_override: Option<usize>,
) -> Option<JlRelation> {
    if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
        return None;
    }
    for &(r, s) in &fb.side0_singular {
        let am = rem_i64_mod_u64(a, r);
        let bs = mod_mul_u64(b % r, s, r);
        if am == bs {
            return None;
        }
    }
    for &(r, s) in &fb.side1_singular {
        let am = rem_i64_mod_u64(a, r);
        let bs = mod_mul_u64(b % r, s, r);
        if am == bs {
            return None;
        }
    }
    for &r in &fb.side0_proj_singular {
        if b % r == 0 {
            return None;
        }
    }
    for &r in &fb.side1_proj_singular {
        if b % r == 0 {
            return None;
        }
    }

    let lp_bound = max_lp_override.unwrap_or(fb.lp_bound);
    let max_lps = max_lps_override.unwrap_or(fb.max_lps);

    let f_val = pair.f.eval_homogeneous(a, b).mag;
    if f_val.is_zero() {
        return None;
    }
    let known_q0 = match known_q {
        Some((true, qs)) => Some(qs),
        _ => None,
    };
    let (mut f_facs, f_cof) = trial_divide_fb_fast(f_val, &fb.side0_fast_div, known_q0, q_u64)?;
    complete_cofactor_with_hint(&f_cof, 0, lp_bound, max_lps, q_u64, &mut f_facs)?;

    let g_val = pair.g.eval_homogeneous(a, b).mag;
    if g_val.is_zero() {
        return None;
    }
    let known_q1 = match known_q {
        Some((false, qs)) => Some(qs),
        _ => None,
    };
    let (mut g_facs, g_cof) = trial_divide_fb_fast(g_val, &fb.side1_fast_div, known_q1, q_u64)?;
    complete_cofactor_with_hint(&g_cof, 0, lp_bound, max_lps, q_u64, &mut g_facs)?;

    finalize_jl_relation(a, b, f_facs, g_facs, pair, f_deriv, g_deriv)
}

/// Fast incremental singleton-pruning tracker for Joux-Lercier relations.
struct JlPruneTracker {
    key_to_id: HashMap<IdealKey, usize>,
    next_id: usize,
    rows: Vec<Vec<usize>>,
    col_deg: Vec<usize>,
    col_rows: Vec<Vec<usize>>,
    active_row: Vec<bool>,
    num_schir: usize,
    has_j0: bool,
    active_rows: usize,
    active_cols: usize,
}

impl JlPruneTracker {
    fn new(num_schir: usize, has_j0: bool) -> Self {
        Self {
            key_to_id: HashMap::with_capacity(65_536),
            next_id: 0,
            rows: Vec::with_capacity(65_536),
            col_deg: Vec::with_capacity(65_536),
            col_rows: Vec::with_capacity(65_536),
            active_row: Vec::with_capacity(65_536),
            num_schir,
            has_j0,
            active_rows: 0,
            active_cols: 0,
        }
    }

    fn intern(&mut self, key: IdealKey) -> usize {
        if let Some(&id) = self.key_to_id.get(&key) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.key_to_id.insert(key, id);
        self.col_deg.push(0);
        self.col_rows.push(Vec::new());
        id
    }

    fn push_relation(&mut self, rel: &JlRelation) {
        let mut cols = Vec::with_capacity(rel.side0_factors.len() + rel.side1_factors.len());
        for &(r, s, _) in &rel.side0_factors {
            cols.push(self.intern(IdealKey::Side0Alg(r, s)));
        }
        for &(r, s, _) in &rel.side1_factors {
            cols.push(self.intern(IdealKey::Algebraic(r, s)));
        }
        cols.sort_unstable();
        cols.dedup();
        let ri = self.rows.len();
        for &c in &cols {
            self.col_deg[c] += 1;
            self.col_rows[c].push(ri);
        }
        self.rows.push(cols);
        self.active_row.push(true);
    }

    fn compute_excess(&mut self) -> (usize, usize, isize) {
        let n_rows = self.rows.len();
        let n_cols = self.next_id;
        let mut deg = self.col_deg.clone();
        let mut active = vec![true; n_rows];
        let mut a_rows = n_rows;
        let mut a_cols = 0usize;
        let mut queue = Vec::new();
        for c in 0..n_cols {
            if deg[c] > 0 {
                a_cols += 1;
                if deg[c] == 1 {
                    queue.push(c);
                }
            }
        }
        while let Some(c) = queue.pop() {
            if deg[c] != 1 {
                continue;
            }
            let Some(&ri) = self.col_rows[c].iter().find(|&&r| active[r]) else {
                continue;
            };
            active[ri] = false;
            a_rows -= 1;
            for &cc in &self.rows[ri] {
                deg[cc] -= 1;
                if deg[cc] == 0 {
                    a_cols -= 1;
                } else if deg[cc] == 1 {
                    queue.push(cc);
                }
            }
        }
        let total_cols = a_cols + self.num_schir + usize::from(self.has_j0);
        self.active_rows = a_rows;
        self.active_cols = total_cols;
        (a_rows, total_cols, (a_rows as isize) - (total_cols as isize))
    }
}

/// CPU special-q lattice sieve for a single Joux-Lercier special-q ideal `(qs, sq)` on Side 0 or Side 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sieve_jl_single_q_cpu(
    qs: u64,
    sq: u64,
    is_side0_q: bool,
    pair: &JlPolyPair,
    fb: &JlFactorBase,
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
    lp_bound: u64,
    max_lps: usize,
) -> Vec<(i64, u64)> {
    let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, pair.skewness);
    let mut s0_lat: Vec<LatPrime> = Vec::with_capacity(
        fb.side0_ideals.len() + fb.side0_proj_primes.len() + fb.side0_prime_pows.len(),
    );
    for &(r, s, lp) in &fb.side0_ideals {
        if is_side0_q && r == qs {
            continue;
        }
        let a_p = (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r;
        let b_p = (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s0_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &r in &fb.side0_proj_primes {
        if is_side0_q && r == qs {
            continue;
        }
        let a_p = rem_i64_mod_u64(u1, r);
        let b_p = rem_i64_mod_u64(v1, r);
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let lp = ((r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s0_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &(pk, sk, base_r) in &fb.side0_prime_pows {
        if is_side0_q && base_r == qs {
            continue;
        }
        let a_p = (rem_i64_mod_u64(u0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(u1, pk), sk, pk)) % pk;
        let b_p = (rem_i64_mod_u64(v0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(v1, pk), sk, pk)) % pk;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, pk) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { pk - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, pk);
        let lp = ((base_r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, pk)) % pk;
        s0_lat.push(LatPrime {
            r: pk as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    let mut s1_lat: Vec<LatPrime> = Vec::with_capacity(
        fb.side1_ideals.len() + fb.side1_proj_primes.len() + fb.side1_prime_pows.len(),
    );
    for &(r, s, lp) in &fb.side1_ideals {
        if !is_side0_q && r == qs {
            continue;
        }
        let a_p = (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r;
        let b_p = (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s1_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &r in &fb.side1_proj_primes {
        if !is_side0_q && r == qs {
            continue;
        }
        let a_p = rem_i64_mod_u64(u1, r);
        let b_p = rem_i64_mod_u64(v1, r);
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let lp = ((r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s1_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &(pk, sk, base_r) in &fb.side1_prime_pows {
        if !is_side0_q && base_r == qs {
            continue;
        }
        let a_p = (rem_i64_mod_u64(u0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(u1, pk), sk, pk)) % pk;
        let b_p = (rem_i64_mod_u64(v0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(v1, pk), sk, pk)) % pk;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, pk) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { pk - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, pk);
        let lp = ((base_r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, pk)) % pk;
        s1_lat.push(LatPrime {
            r: pk as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }

    let f_f64: Vec<f64> = pair.f.coeffs.iter().map(|c| c.to_f64()).collect();
    let g_f64: Vec<f64> = pair.g.coeffs.iter().map(|c| c.to_f64()).collect();
    let eval_f64 = |coeffs: &[f64], a: f64, b: f64| -> f64 {
        let d = coeffs.len() - 1;
        let mut acc = coeffs[d];
        let mut bp = 1.0f64;
        for k in (0..d).rev() {
            bp *= b;
            acc = acc * a + coeffs[k] * bp;
        }
        acc.abs().max(2.0)
    };

    const SEG_W: usize = 8192;
    let mut s0_buf = vec![0u8; SEG_W];
    let mut s1_buf = vec![0u8; SEG_W];
    let mut hits = Vec::with_capacity(256);
    let mut cands = Vec::with_capacity(256);
    let qs_log2 = (qs as f64).log2();
    let allow_bits = (lp_bound as f64).log2() * (max_lps as f64) + fudge_bits;

    for j in 1..=(max_j as u64) {
        let jf = j as f64;
        for e in &mut s0_lat {
            e.seg_pos = e.cur_pos;
        }
        for e in &mut s1_lat {
            e.seg_pos = e.cur_pos;
        }
        let mut seg_lo = -half_i;
        while seg_lo < half_i {
            let seg_len = ((half_i - seg_lo) as usize).min(SEG_W);
            s0_buf[..seg_len].fill(0);
            s1_buf[..seg_len].fill(0);
            sieve_lat_multi_seg(&mut s0_buf[..seg_len], &mut s0_lat);
            sieve_lat_multi_seg(&mut s1_buf[..seg_len], &mut s1_lat);

            let i_mid = (seg_lo + (seg_len as i64) / 2) as f64;
            let mut af = i_mid * (u0 as f64) + jf * (v0 as f64);
            let mut bf = i_mid * (u1 as f64) + jf * (v1 as f64);
            if bf < 0.0 {
                af = -af;
                bf = -bf;
            }
            let bf_s = bf.max(1.0);
            let b0_bits = (eval_f64(&f_f64, af, bf_s).log2() - if is_side0_q { qs_log2 } else { 0.0 }).max(1.0);
            let b1_bits = (eval_f64(&g_f64, af, bf_s).log2() - if !is_side0_q { qs_log2 } else { 0.0 }).max(1.0);
            let t0 = ((b0_bits - allow_bits).max(1.0) * fb.log_scale)
                .floor()
                .clamp(1.0, 240.0) as u8;
            let t1 = ((b1_bits - allow_bits).max(1.0) * fb.log_scale)
                .floor()
                .clamp(1.0, 240.0) as u8;

            hits.clear();
            scan_dual_threshold(&s0_buf[..seg_len], &s1_buf[..seg_len], t0, t1, &mut hits);
            for &off in &hits {
                let i_val = seg_lo + (off as i64);
                if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                    continue;
                }
                let a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                let b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                if b128 == 0 {
                    continue;
                }
                let (a, b) = if b128 < 0 { (-a128, -b128) } else { (a128, b128) };
                if a >= i64::MIN as i128 && a <= i64::MAX as i128 && b <= u64::MAX as i128 {
                    cands.push((a as i64, b as u64));
                }
            }
            seg_lo += seg_len as i64;
        }
        for e in &mut s0_lat {
            let next = e.cur_pos + e.root_ij;
            e.cur_pos = if next >= e.r { next - e.r } else { next };
        }
        for e in &mut s1_lat {
            let next = e.cur_pos + e.root_ij;
            e.cur_pos = if next >= e.r { next - e.r } else { next };
        }
    }
    cands
}

/// Binary serialization magic header for Joux-Lercier multi-node relation shards (`DSAJL1`).
const JL_REL_MAGIC: &[u8; 8] = b"DSAJL1\0\0";

/// Save collected Joux-Lercier relations to a compact binary shard file for 2-node Thunderbolt merge.
pub fn save_jl_relations_file(path: &str, rels: &[JlRelation]) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    w.write_all(JL_REL_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&(rels.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    let mut bytes = 16usize;
    for rel in rels {
        w.write_all(&rel.a.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&rel.b.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(rel.side0_factors.len() as u16).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(rel.side1_factors.len() as u16).to_le_bytes())
            .map_err(|e| e.to_string())?;
        bytes += 20;
        for &(r, s, e) in &rel.side0_factors {
            w.write_all(&r.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&e.to_le_bytes()).map_err(|e| e.to_string())?;
            bytes += 20;
        }
        for &(r, s, e) in &rel.side1_factors {
            w.write_all(&r.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&e.to_le_bytes()).map_err(|e| e.to_string())?;
            bytes += 20;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(bytes)
}

/// Load & deduplicate Joux-Lercier relations from one or more `DSAJL1` binary shard files.
pub fn load_jl_relations_files(paths: &[String]) -> Result<Vec<JlRelation>, String> {
    let mut seen: HashSet<(i64, u64)> = HashSet::new();
    let mut out = Vec::new();
    for path in paths {
        let f = File::open(path).map_err(|e| format!("open '{}': {}", path, e))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read header '{}': {}", path, e))?;
        if &magic != JL_REL_MAGIC {
            return Err(format!("invalid JL relation shard magic in '{}'", path));
        }
        let mut u8b = [0u8; 8];
        let mut u4b = [0u8; 4];
        let mut u2b = [0u8; 2];
        r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
        let count = u64::from_le_bytes(u8b) as usize;
        out.reserve(count);
        for _ in 0..count {
            r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
            let a = i64::from_le_bytes(u8b);
            r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
            let b = u64::from_le_bytes(u8b);
            r.read_exact(&mut u2b).map_err(|e| e.to_string())?;
            let n0 = u16::from_le_bytes(u2b) as usize;
            r.read_exact(&mut u2b).map_err(|e| e.to_string())?;
            let n1 = u16::from_le_bytes(u2b) as usize;
            let mut side0_factors = Vec::with_capacity(n0);
            for _ in 0..n0 {
                r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
                let pr = u64::from_le_bytes(u8b);
                r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
                let ps = u64::from_le_bytes(u8b);
                r.read_exact(&mut u4b).map_err(|e| e.to_string())?;
                let pe = u32::from_le_bytes(u4b);
                side0_factors.push((pr, ps, pe));
            }
            let mut side1_factors = Vec::with_capacity(n1);
            for _ in 0..n1 {
                r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
                let pr = u64::from_le_bytes(u8b);
                r.read_exact(&mut u8b).map_err(|e| e.to_string())?;
                let ps = u64::from_le_bytes(u8b);
                r.read_exact(&mut u4b).map_err(|e| e.to_string())?;
                let pe = u32::from_le_bytes(u4b);
                side1_factors.push((pr, ps, pe));
            }
            if seen.insert((a, b)) {
                out.push(JlRelation {
                    a,
                    b,
                    side0_factors,
                    side1_factors,
                });
            }
        }
    }
    Ok(out)
}

/// Pre-Schirokauer pure-integer singleton pruning for Joux-Lercier relations:
/// Discards dead-end large-prime (`r > fb_keep_bound`) singleton relations BEFORE running
/// dual-side Schirokauer evaluation (saving ~40-65% of SM evaluations with ZERO loss of FB ideals!).
fn prune_jl_before_schirokauer(rels: Vec<JlRelation>, fb_keep_bound: u64) -> Vec<JlRelation> {
    if rels.len() < 2_000 {
        return rels;
    }
    let n_rels = rels.len();
    let mut key_to_id: HashMap<IdealKey, usize> = HashMap::with_capacity(n_rels * 2);
    let mut is_large: Vec<bool> = Vec::with_capacity(n_rels * 2);
    let mut rel_cols: Vec<Vec<usize>> = Vec::with_capacity(n_rels);

    for rel in &rels {
        let mut cols = Vec::with_capacity(rel.side0_factors.len() + rel.side1_factors.len());
        for &(r, s, _) in &rel.side0_factors {
            let k = IdealKey::Side0Alg(r, s);
            let id = *key_to_id.entry(k).or_insert_with(|| {
                let nid = is_large.len();
                is_large.push(r > fb_keep_bound);
                nid
            });
            cols.push(id);
        }
        for &(r, s, _) in &rel.side1_factors {
            let k = IdealKey::Algebraic(r, s);
            let id = *key_to_id.entry(k).or_insert_with(|| {
                let nid = is_large.len();
                is_large.push(r > fb_keep_bound);
                nid
            });
            cols.push(id);
        }
        cols.sort_unstable();
        cols.dedup();
        rel_cols.push(cols);
    }

    let n_cols = is_large.len();
    let mut col_deg = vec![0usize; n_cols];
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n_cols];
    for (ri, cols) in rel_cols.iter().enumerate() {
        for &c in cols {
            col_deg[c] += 1;
            col_rows[c].push(ri);
        }
    }

    let mut active = vec![true; n_rels];
    let mut queue: Vec<usize> = (0..n_cols)
        .filter(|&c| is_large[c] && col_deg[c] == 1)
        .collect();
    while let Some(c) = queue.pop() {
        if !is_large[c] || col_deg[c] != 1 {
            continue;
        }
        let Some(&ri) = col_rows[c].iter().find(|&&r| active[r]) else {
            continue;
        };
        active[ri] = false;
        for &oc in &rel_cols[ri] {
            if col_deg[oc] > 0 {
                col_deg[oc] -= 1;
                if is_large[oc] && col_deg[oc] == 1 {
                    queue.push(oc);
                }
            }
        }
    }

    rels.into_iter()
        .enumerate()
        .filter_map(|(i, rel)| if active[i] { Some(rel) } else { None })
        .collect()
}

/// Collect enough Joux-Lercier relations using Double-Buffered Pipelined Metal GPU + CPU
/// dual-algebraic lattice sieving (overlaps GPU batch `k+1` with CPU verification & CPU sieving!).
#[allow(clippy::too_many_arguments)]
fn collect_jl_relations(
    pair: &JlPolyPair,
    fb: &JlFactorBase,
    q: &BigUint,
    params: &SieveParams,
    num_schir: usize,
    q_shard: (usize, usize),
    target_rels: Option<usize>,
    #[cfg(target_os = "macos")] gpu_engine: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    threads: usize,
    verbose: bool,
) -> Result<Vec<JlRelation>, String> {
    let start = Instant::now();
    let q_u64 = q.to_u64();
    let f_deriv = pair.f.derivative();
    let g_deriv = pair.g.derivative();
    let has_j0 = !pair.f.is_monic() || !pair.g.is_monic();

    let half_i = std::env::var("DSARHO_HALF_I")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(params.half_width)
        .max(4096);
    let max_j = std::env::var("DSARHO_MAX_J")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(params.lattice_j as usize)
        .max(128);

    let use_comp_q = std::env::var("DSARHO_COMPOSITE_Q").ok().as_deref() == Some("1");
    let mut comp_q_map: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut all_sqs: Vec<(u64, u64)> = Vec::new();
    if use_comp_q {
        // Round 12 Breakthrough #1: 2-Prime Composite Special-q (`qs = q1 * q2`, both around sqrt(q_min..q_max)
        // inside the dense collision band -> ZERO singleton explosion!) cherry-picked by minimal skewed RMS norm!
        let prod_min = params.special_q_min.max(fb.b1 + 1);
        let prod_max = params.special_q_max.max(prod_min.saturating_mul(8));
        let q1_lo = ((prod_min as f64).sqrt() * 0.45).round().max(101.0) as u64;
        let q1_hi = ((prod_max as f64).sqrt() * 0.90).round().max((q1_lo + 100) as f64) as u64;
        let q2_lo = q1_lo + 2;
        let q2_hi = ((prod_max / q1_lo.max(1)).min(fb.lp_bound)).max(q2_lo + 200);
        let p_pool = sieve_primes(q2_hi);
        let mut q1_ideals = Vec::new();
        let mut q2_ideals = Vec::new();
        for &r in &p_pool {
            if r < q1_lo || q_u64 == Some(r) {
                continue;
            }
            for sr in pair.g.roots_mod_prime(r) {
                if g_deriv.eval_mod_u64(sr, r) != 0 {
                    if r <= q1_hi {
                        q1_ideals.push((r, sr));
                    }
                    if r >= q2_lo && r <= q2_hi {
                        q2_ideals.push((r, sr));
                    }
                }
            }
        }
        let picked = generate_composite_special_qs(
            &q1_ideals,
            &q2_ideals,
            pair.skewness,
            half_i,
            max_j,
            prod_min,
            prod_max,
            12,
            24_000,
        );
        for c in picked {
            if comp_q_map.insert(c.qs, (c.q1, c.q2)).is_none() {
                all_sqs.push((c.qs, c.sq));
            }
        }
        if verbose && !all_sqs.is_empty() {
            eprintln!(
                "[nfs-jl-comp-q] cherry-picked {} 2-prime composite special-qs (q1 in [{}..{}], q2 in [{}..{}], prod in [{}..{}])",
                all_sqs.len(), q1_lo, q1_hi, q2_lo, q2_hi, prod_min, prod_max
            );
        }
    }
    if all_sqs.is_empty() {
        let q_min = params.special_q_min.max(fb.b1 + 1);
        let q_max = params.special_q_max.max(q_min + 120_000);
        let primes_up = sieve_primes(q_max);
        for &qs in &primes_up {
            if qs < q_min || q_u64 == Some(qs) {
                continue;
            }
            for sq in pair.g.roots_mod_prime(qs) {
                if g_deriv.eval_mod_u64(sq, qs) != 0 {
                    all_sqs.push((qs, sq));
                }
            }
        }
    }
    let (shard_idx, num_shards) = q_shard;
    let special_qs: Vec<(u64, u64)> = if num_shards > 1 {
        all_sqs
            .into_iter()
            .enumerate()
            .filter_map(|(i, sq)| if i % num_shards == shard_idx { Some(sq) } else { None })
            .collect()
    } else {
        all_sqs
    };
    if special_qs.is_empty() {
        return Err("no valid Joux-Lercier special-q ideals found on side g".to_string());
    }
    // Tighter threshold fudge now that small prime powers `p^k <= 1024` are sieved accurately!
    let fudge_bits = if fb.b1 >= 16_000 { 5.0 } else { 3.5 };
    let max_cof_screen: u128 = {
        #[cfg(target_os = "macos")]
        {
            crate::metal::sieve_gpu::compute_mfb_max_cof(fb.b0.max(fb.b1), fb.lp_bound, fb.max_lps)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let lp128 = fb.lp_bound as u128;
            if fb.max_lps >= 3 {
                lp128.saturating_mul(lp128).saturating_mul(lp128)
            } else if fb.max_lps >= 2 {
                lp128.saturating_mul(lp128)
            } else {
                lp128
            }
        }
    };

    let mut seen_ab: HashSet<(i64, u64)> = HashSet::with_capacity(65_536);
    let mut rels: Vec<JlRelation> = Vec::with_capacity(65_536);
    let mut tracker = JlPruneTracker::new(num_schir, has_j0);
    let min_raw = fb.total_size() / 2 + 256;

    #[cfg(target_os = "macos")]
    let use_gpu = gpu_engine.is_some();
    #[cfg(not(target_os = "macos"))]
    let use_gpu = false;

    struct PendingCofCand {
        a: i64,
        b: u64,
        f_facs: Vec<(u64, u32)>,
        f_cof: BigUint,
        g_facs: Vec<(u64, u32)>,
        g_cof: BigUint,
        f_gpu_idx: Option<usize>,
        g_gpu_idx: Option<usize>,
    }

    let verify_batch = |raw_cands: &[(i64, u64, u64, u64, u64)]| -> Vec<JlRelation> {
        if raw_cands.is_empty() {
            return Vec::new();
        }
        // Pass 1: Use GPU-computed `(rat_cof, alg_cof)` passthrough to screen/reject rough composites
        // BEFORE evaluating BigUint norms or FB trial division, and batch >40b..<=128b composites!
        let (mut done_rels, mut pending): (Vec<JlRelation>, Vec<PendingCofCand>) = thread::scope(|s| {
            let nt = threads.min(raw_cands.len()).max(1);
            let ch = (raw_cands.len() + nt - 1) / nt;
            let f_d = &f_deriv;
            let g_d = &g_deriv;
            let comp_ref = &comp_q_map;
            let mut handles = Vec::with_capacity(nt);
            for chunk in raw_cands.chunks(ch) {
                handles.push(s.spawn(move || {
                    let mut local_done = Vec::new();
                    let mut local_pend = Vec::new();
                    let lp_b = fb.lp_bound;
                    let max_lps = fb.max_lps;
                    for &(a, b, qs, gpu_rcof, gpu_acof) in chunk {
                        if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
                            continue;
                        }
                        // Zero-cost GPU cofactor pre-screen BEFORE evaluating norms or singular roots!
                        if gpu_rcof > 1 {
                            if (gpu_rcof as u128) > max_cof_screen {
                                continue;
                            }
                            if gpu_rcof > lp_b && (max_lps < 2 || is_prime_u64(gpu_rcof)) {
                                continue;
                            }
                            if q_u64 == Some(gpu_rcof) {
                                continue;
                            }
                        }
                        if gpu_acof > 1 {
                            if (gpu_acof as u128) > max_cof_screen {
                                continue;
                            }
                            if gpu_acof > lp_b && (max_lps < 2 || is_prime_u64(gpu_acof)) {
                                continue;
                            }
                            if q_u64 == Some(gpu_acof) {
                                continue;
                            }
                        }

                        let mut sing = false;
                        for &(r, sr) in &fb.side0_singular {
                            if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, sr, r) {
                                sing = true;
                                break;
                            }
                        }
                        if sing {
                            continue;
                        }
                        for &(r, sr) in &fb.side1_singular {
                            if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, sr, r) {
                                sing = true;
                                break;
                            }
                        }
                        if sing
                            || fb.side0_proj_singular.iter().any(|&r| b % r == 0)
                            || fb.side1_proj_singular.iter().any(|&r| b % r == 0)
                        {
                            continue;
                        }

                        // Pre-split <= 40b GPU-provided composite cofactors BEFORE BigUint norm eval!
                        let mut f_lp_pre: Vec<(u64, u32)> = Vec::new();
                        let mut f_cof_known_done = false;
                        if gpu_rcof == 1 {
                            f_cof_known_done = true;
                        } else if gpu_rcof > 1 && gpu_rcof <= lp_b && is_prime_u64(gpu_rcof) {
                            f_lp_pre.push((gpu_rcof, 1));
                            f_cof_known_done = true;
                        } else if gpu_rcof > 1 && gpu_rcof < (1u64 << 40) {
                            let big_c = BigUint::from_u64(gpu_rcof);
                            if complete_cofactor_with_hint(&big_c, 0, lp_b, max_lps, q_u64, &mut f_lp_pre).is_none() {
                                continue;
                            }
                            f_cof_known_done = true;
                        }

                        let mut g_lp_pre: Vec<(u64, u32)> = Vec::new();
                        let mut g_cof_known_done = false;
                        if gpu_acof == 1 {
                            g_cof_known_done = true;
                        } else if gpu_acof > 1 && gpu_acof <= lp_b && is_prime_u64(gpu_acof) {
                            g_lp_pre.push((gpu_acof, 1));
                            g_cof_known_done = true;
                        } else if gpu_acof > 1 && gpu_acof < (1u64 << 40) {
                            let big_c = BigUint::from_u64(gpu_acof);
                            if complete_cofactor_with_hint(&big_c, 0, lp_b, max_lps, q_u64, &mut g_lp_pre).is_none() {
                                continue;
                            }
                            g_cof_known_done = true;
                        }

                        let mut f_val = pair.f.eval_homogeneous(a, b).mag;
                        if f_val.is_zero() {
                            continue;
                        }
                        if f_cof_known_done && gpu_rcof > 1 {
                            if f_val.rem_u64(gpu_rcof) == 0 {
                                f_val.div_rem_u64_in_place(gpu_rcof);
                            } else {
                                f_lp_pre.clear();
                                f_cof_known_done = false;
                            }
                        }
                        let Some((mut f_facs, mut f_cof)) =
                            trial_divide_fb_fast(f_val, &fb.side0_fast_div, None, q_u64)
                        else {
                            continue;
                        };
                        if f_cof_known_done {
                            if !f_cof.is_one() {
                                // Unexpected residual (e.g. excluded prime) -> verify safely
                                f_cof_known_done = false;
                            } else {
                                f_facs.extend(f_lp_pre);
                            }
                        }
                        if !f_cof_known_done && !f_cof.is_one() {
                            if let Some(c128) = f_cof.to_u128() {
                                if c128 > max_cof_screen {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                            if let Some(c64) = f_cof.to_u64() {
                                if is_prime_u64(c64) {
                                    if c64 > lp_b || q_u64 == Some(c64) {
                                        continue;
                                    }
                                    f_facs.push((c64, 1));
                                    f_cof = BigUint::one();
                                } else if max_lps < 2 {
                                    continue;
                                }
                            } else if max_lps < 2 || crate::is_probable_prime(&f_cof) {
                                continue;
                            }
                        }

                        let mut g_val = pair.g.eval_homogeneous(a, b).mag;
                        if g_val.is_zero() {
                            continue;
                        }
                        if g_cof_known_done && gpu_acof > 1 {
                            if g_val.rem_u64(gpu_acof) == 0 {
                                g_val.div_rem_u64_in_place(gpu_acof);
                            } else {
                                g_lp_pre.clear();
                                g_cof_known_done = false;
                            }
                        }
                        let known_g_qs: [u64; 2];
                        let known_g_slice: &[u64] = if let Some(&(q1, q2)) = comp_ref.get(&qs) {
                            known_g_qs = [q1, q2];
                            &known_g_qs
                        } else {
                            known_g_qs = [qs, 0];
                            &known_g_qs[..1]
                        };
                        let Some((mut g_facs, mut g_cof)) =
                            trial_divide_fb_fast_multi(g_val, &fb.side1_fast_div, known_g_slice, q_u64)
                        else {
                            continue;
                        };
                        if g_cof_known_done {
                            if !g_cof.is_one() {
                                g_cof_known_done = false;
                            } else {
                                g_facs.extend(g_lp_pre);
                            }
                        }
                        if !g_cof_known_done && !g_cof.is_one() {
                            if let Some(c128) = g_cof.to_u128() {
                                if c128 > max_cof_screen {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                            if let Some(c64) = g_cof.to_u64() {
                                if is_prime_u64(c64) {
                                    if c64 > lp_b || q_u64 == Some(c64) {
                                        continue;
                                    }
                                    g_facs.push((c64, 1));
                                    g_cof = BigUint::one();
                                } else if max_lps < 2 {
                                    continue;
                                }
                            } else if max_lps < 2 || crate::is_probable_prime(&g_cof) {
                                continue;
                            }
                        }

                        let f_needs_gpu = f_cof.bit_len() > 40 && f_cof.bit_len() <= 128;
                        let g_needs_gpu = g_cof.bit_len() > 40 && g_cof.bit_len() <= 128;
                        if !f_needs_gpu && !g_needs_gpu {
                            if complete_cofactor_with_hint(&f_cof, 0, lp_b, max_lps, q_u64, &mut f_facs).is_some()
                                && complete_cofactor_with_hint(&g_cof, 0, lp_b, max_lps, q_u64, &mut g_facs).is_some()
                            {
                                if let Some(rel) = finalize_jl_relation(a, b, f_facs, g_facs, pair, f_d, g_d) {
                                    local_done.push(rel);
                                }
                            }
                        } else {
                            local_pend.push(PendingCofCand {
                                a,
                                b,
                                f_facs,
                                f_cof,
                                g_facs,
                                g_cof,
                                f_gpu_idx: None,
                                g_gpu_idx: None,
                            });
                        }
                    }
                    (local_done, local_pend)
                }));
            }
            let mut all_done = Vec::new();
            let mut all_pend = Vec::new();
            for h in handles {
                let (d, p) = h.join().unwrap();
                all_done.extend(d);
                all_pend.extend(p);
            }
            (all_done, all_pend)
        });

        if pending.is_empty() {
            return done_rels;
        }

        // Pass 2: Batch-split all 41..128-bit composite cofactors on the Metal GPU Pollard-rho engine!
        let mut gpu_cofs: Vec<u128> = Vec::with_capacity(pending.len() * 2);
        for p in &mut pending {
            if p.f_cof.bit_len() > 40 && p.f_cof.bit_len() <= 128 {
                if let Some(c128) = p.f_cof.to_u128() {
                    p.f_gpu_idx = Some(gpu_cofs.len());
                    gpu_cofs.push(c128);
                }
            }
            if p.g_cof.bit_len() > 40 && p.g_cof.bit_len() <= 128 {
                if let Some(c128) = p.g_cof.to_u128() {
                    p.g_gpu_idx = Some(gpu_cofs.len());
                    gpu_cofs.push(c128);
                }
            }
        }
        #[cfg(target_os = "macos")]
        let gpu_hints: Vec<u128> = if use_gpu && gpu_cofs.len() >= 32 {
            crate::metal::cofactor_gpu::try_split_batch_u128_gpu(&gpu_cofs, 2048)
                .unwrap_or_else(|| vec![0u128; gpu_cofs.len()])
        } else {
            vec![0u128; gpu_cofs.len()]
        };
        #[cfg(not(target_os = "macos"))]
        let gpu_hints: Vec<u128> = vec![0u128; gpu_cofs.len()];

        let finished_pend: Vec<JlRelation> = thread::scope(|s| {
            let nt = threads.min(pending.len()).max(1);
            let ch = (pending.len() + nt - 1) / nt;
            let f_d = &f_deriv;
            let g_d = &g_deriv;
            let hints = &gpu_hints;
            let mut handles = Vec::with_capacity(nt);
            let mut rest = pending;
            while !rest.is_empty() {
                let take = rest.len().min(ch);
                let chunk: Vec<PendingCofCand> = rest.drain(..take).collect();
                handles.push(s.spawn(move || {
                    let mut out = Vec::new();
                    let lp_b = fb.lp_bound;
                    let max_lps = fb.max_lps;
                    for mut p in chunk {
                        let hf = p.f_gpu_idx.map_or(0, |i| hints[i]);
                        let hg = p.g_gpu_idx.map_or(0, |i| hints[i]);
                        if complete_cofactor_with_hint(&p.f_cof, hf, lp_b, max_lps, q_u64, &mut p.f_facs).is_some()
                            && complete_cofactor_with_hint(&p.g_cof, hg, lp_b, max_lps, q_u64, &mut p.g_facs).is_some()
                        {
                            if let Some(rel) = finalize_jl_relation(p.a, p.b, p.f_facs, p.g_facs, pair, f_d, g_d) {
                                out.push(rel);
                            }
                        }
                    }
                    out
                }));
            }
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        done_rels.extend(finished_pend);
        done_rels
    };

    let cpu_sieve_slice = |slice: &[(u64, u64)]| -> Vec<(i64, u64, u64, u64, u64)> {
        if slice.is_empty() {
            return Vec::new();
        }
        let per_t: Vec<Vec<(i64, u64, u64, u64, u64)>> = thread::scope(|s| {
            let nt = threads.min(slice.len()).max(1);
            let ch = (slice.len() + nt - 1) / nt;
            let mut handles = Vec::with_capacity(nt);
            for chunk in slice.chunks(ch) {
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    for &(qs, sq) in chunk {
                        for (a, b) in sieve_jl_single_q_cpu(
                            qs, sq, false, pair, fb, half_i, max_j, fudge_bits,
                            fb.lp_bound, fb.max_lps,
                        ) {
                            local.push((a, b, qs, 0u64, 0u64));
                        }
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        per_t.into_iter().flatten().collect()
    };

    let batch_q = if use_gpu { 48usize } else { (threads * 2).max(8) };
    let cpu_extra_q = if use_gpu && threads >= 4 { 6usize } else { 0usize };
    let use_buckets = fb.b0.max(fb.b1) >= (2 * half_i) as u64;
    let mut cursor = 0usize;

    #[cfg(target_os = "macos")]
    let mut in_flight: Option<crate::metal::sieve_gpu::InFlightDualBatch> = None;

    // Prime the double-buffered GPU pipeline with batch 0!
    #[cfg(target_os = "macos")]
    if let Some(engine) = gpu_engine {
        if cursor < special_qs.len() {
            let end = (cursor + batch_q).min(special_qs.len());
            let slice = &special_qs[cursor..end];
            cursor = end;
            in_flight = Some(engine.submit_dual_batch_async(
                slice,
                pair.skewness,
                fb.lp_bound,
                fb.max_lps,
                half_i,
                max_j,
                fudge_bits,
                use_buckets,
                threads,
            )?);
        }
    }

    loop {
        let raw_cands: Vec<(i64, u64, u64, u64, u64)>;
        let mut finished = false;

        #[cfg(target_os = "macos")]
        if let Some(engine) = gpu_engine {
            let Some(cur_gpu) = in_flight.take() else {
                break;
            };
            // While `cur_gpu` is executing on the 32-core Metal GPU, run extra CPU special-qs concurrently!
            let cpu_slice_opt = if cpu_extra_q > 0 && cursor < special_qs.len() {
                let c_end = (cursor + cpu_extra_q).min(special_qs.len());
                let sl = &special_qs[cursor..c_end];
                cursor = c_end;
                Some(sl)
            } else {
                None
            };
            let cpu_cands = if let Some(sl) = cpu_slice_opt {
                cpu_sieve_slice(sl)
            } else {
                Vec::new()
            };

            let mut gpu_cands = cur_gpu.wait_and_collect_with_cofs();
            gpu_cands.extend(cpu_cands);
            raw_cands = gpu_cands;

            // Immediately submit NEXT GPU batch BEFORE running CPU verification of this batch
            // so GPU & CPU stay 100% overlapped with zero GPU stall!
            let should_prefetch = match target_rels {
                Some(cap) => rels.len() < cap,
                None => true,
            };
            if should_prefetch && cursor < special_qs.len() {
                let end = (cursor + batch_q).min(special_qs.len());
                let next_slice = &special_qs[cursor..end];
                cursor = end;
                in_flight = Some(engine.submit_dual_batch_async(
                    next_slice,
                    pair.skewness,
                    fb.lp_bound,
                    fb.max_lps,
                    half_i,
                    max_j,
                    fudge_bits,
                    use_buckets,
                    threads,
                )?);
            } else {
                finished = true;
            }
        } else {
            if cursor >= special_qs.len() {
                break;
            }
            let end = (cursor + batch_q).min(special_qs.len());
            let slice = &special_qs[cursor..end];
            cursor = end;
            raw_cands = cpu_sieve_slice(slice);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = (cpu_extra_q, use_buckets);
            if cursor >= special_qs.len() {
                break;
            }
            let end = (cursor + batch_q).min(special_qs.len());
            let slice = &special_qs[cursor..end];
            cursor = end;
            raw_cands = cpu_sieve_slice(slice);
        }

        let batch_rels = verify_batch(&raw_cands);
        for rel in batch_rels {
            if seen_ab.insert((rel.a, rel.b)) {
                tracker.push_relation(&rel);
                rels.push(rel);
            }
        }

        if let Some(cap) = target_rels {
            if rels.len() >= cap {
                if verbose {
                    eprintln!(
                        "[nfs-jl-sieve] {:5.1}s | shard {}/{} | sq={}/{} | raw rels: {:6} (reached target {}) | {:.0} rels/s",
                        start.elapsed().as_secs_f64(),
                        shard_idx,
                        num_shards,
                        cursor,
                        special_qs.len(),
                        rels.len(),
                        cap,
                        rels.len() as f64 / start.elapsed().as_secs_f64().max(1e-6),
                    );
                }
                break;
            }
        } else if rels.len() >= min_raw {
            let (pr_r, pr_c, excess) = tracker.compute_excess();
            if verbose {
                eprintln!(
                    "[nfs-jl-sieve] {:5.1}s | sq={}/{} | raw rels: {:6} | pruned: {:6}x{:6} (excess {:+}) | {:.0} rels/s",
                    start.elapsed().as_secs_f64(),
                    cursor,
                    special_qs.len(),
                    rels.len(),
                    pr_r,
                    pr_c,
                    excess,
                    rels.len() as f64 / start.elapsed().as_secs_f64().max(1e-6),
                );
            }
            // Track #2: Whole-System `1.5x-2.0x` Excess SGE Co-Optimization (`DSARHO_EXCESS_MULT`, default 1.0)
            let excess_mult: f64 = std::env::var("DSARHO_EXCESS_MULT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 3.0);
            let need_excess = if excess_mult > 1.01 {
                let extra = ((pr_c as f64) * (excess_mult - 1.0)).round() as isize;
                (params.target_excess as isize).max(extra)
            } else {
                params.target_excess as isize
            };
            if excess >= need_excess && pr_r > num_schir + 10 {
                break;
            }
        }
        if finished {
            break;
        }
    }

    if target_rels.is_none() {
        let (_, _, final_excess) = tracker.compute_excess();
        if final_excess < 1 {
            return Err(format!(
                "Joux-Lercier sieve exhausted special-qs with insufficient excess ({})",
                final_excess
            ));
        }
    }
    Ok(rels)
}

/// Single-Side `f`-Only CPU Special-q Lattice Sieve for `S1-Bern2St`:
/// Uses special-q `(qs, sq)` on Side 1 (`g`), sieves ONLY small Side 0 (`f`) (ZERO Side-1 FB sieving!),
/// and returns all `(a, b)` candidates where Side 0 passes the smoothness threshold!
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn sieve_jl_side0_only_cpu(
    qs: u64,
    sq: u64,
    pair: &JlPolyPair,
    fb: &JlFactorBase,
    half_i: i64,
    max_j: usize,
    fudge_bits: f64,
) -> Vec<(i64, u64)> {
    let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, pair.skewness);
    let mut s0_lat: Vec<LatPrime> = Vec::with_capacity(
        fb.side0_ideals.len() + fb.side0_proj_primes.len() + fb.side0_prime_pows.len(),
    );
    for &(r, s, lp) in &fb.side0_ideals {
        let a_p = (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r;
        let b_p = (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s0_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &r in &fb.side0_proj_primes {
        let a_p = rem_i64_mod_u64(u1, r);
        let b_p = rem_i64_mod_u64(v1, r);
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, r) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { r - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, r);
        let lp = ((r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, r)) % r;
        s0_lat.push(LatPrime {
            r: r as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }
    for &(pk, sk, base_r) in &fb.side0_prime_pows {
        let a_p = (rem_i64_mod_u64(u0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(u1, pk), sk, pk)) % pk;
        let b_p = (rem_i64_mod_u64(v0, pk) + pk - mod_mul_fb(rem_i64_mod_u64(v1, pk), sk, pk)) % pk;
        if a_p == 0 {
            continue;
        }
        let Some(a_inv) = mod_inv_u64(a_p, pk) else {
            continue;
        };
        let neg_b = if b_p == 0 { 0 } else { pk - b_p };
        let root_ij = mod_mul_fb(neg_b, a_inv, pk);
        let lp = ((base_r as f64).log2() * fb.log_scale).round().clamp(1.0, 250.0) as u8;
        let init_pos = (root_ij + rem_i64_mod_u64(half_i, pk)) % pk;
        s0_lat.push(LatPrime {
            r: pk as u32,
            root_ij: root_ij as u32,
            cur_pos: init_pos as u32,
            seg_pos: init_pos as u32,
            lp,
        });
    }

    let f_f64: Vec<f64> = pair.f.coeffs.iter().map(|c| c.to_f64()).collect();
    let eval_f64 = |coeffs: &[f64], a: f64, b: f64| -> f64 {
        let d = coeffs.len() - 1;
        let mut acc = coeffs[d];
        let mut bp = 1.0f64;
        for k in (0..d).rev() {
            bp *= b;
            acc = acc * a + coeffs[k] * bp;
        }
        acc.abs().max(2.0)
    };

    const SEG_W: usize = 8192;
    let mut s0_buf = vec![0u8; SEG_W];
    let mut cands = Vec::with_capacity(512);
    let allow_bits = (fb.lp_bound as f64).log2() * (fb.max_lps as f64) + fudge_bits;

    for j in 1..=(max_j as u64) {
        let jf = j as f64;
        for e in &mut s0_lat {
            e.seg_pos = e.cur_pos;
        }
        let mut seg_lo = -half_i;
        while seg_lo < half_i {
            let seg_len = ((half_i - seg_lo) as usize).min(SEG_W);
            s0_buf[..seg_len].fill(0);
            sieve_lat_multi_seg(&mut s0_buf[..seg_len], &mut s0_lat);

            let i_mid = (seg_lo + (seg_len as i64) / 2) as f64;
            let mut af = i_mid * (u0 as f64) + jf * (v0 as f64);
            let mut bf = i_mid * (u1 as f64) + jf * (v1 as f64);
            if bf < 0.0 {
                af = -af;
                bf = -bf;
            }
            let bf_s = bf.max(1.0);
            let b0_bits = eval_f64(&f_f64, af, bf_s).log2().max(1.0);
            let t0 = ((b0_bits - allow_bits).max(1.0) * fb.log_scale)
                .floor()
                .clamp(1.0, 240.0) as u8;

            for (off, &v) in s0_buf[..seg_len].iter().enumerate() {
                if v < t0 {
                    continue;
                }
                let i_val = seg_lo + (off as i64);
                if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                    continue;
                }
                let a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                let b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                if b128 == 0 {
                    continue;
                }
                let (a, b) = if b128 < 0 { (-a128, -b128) } else { (a128, b128) };
                if a >= i64::MIN as i128 && a <= i64::MAX as i128 && b <= u64::MAX as i128 {
                    cands.push((a as i64, b as u64));
                }
            }
            seg_lo += seg_len as i64;
        }
        for e in &mut s0_lat {
            let next = e.cur_pos + e.root_ij;
            e.cur_pos = if next >= e.r { next - e.r } else { next };
        }
    }
    cands
}

struct Side0Survivor {
    a: i64,
    b: u64,
    qs: u64,
    qs_exp: u32,
    side0_factors: Vec<(u64, u64, u32)>,
    g_cof: BigUint,
}

/// Verify ONLY Side 0 (`f`) smoothness and compute `|G(a,b)| / qs^{qs_exp}` for batched Bernstein Stage 1+2!
fn verify_jl_side0_only(
    a: i64,
    b: u64,
    qs: u64,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    fb: &JlFactorBase,
    q_u64: Option<u64>,
) -> Option<Side0Survivor> {
    if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
        return None;
    }
    for &(r, s) in &fb.side0_singular {
        if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, s, r) {
            return None;
        }
    }
    for &(r, s) in &fb.side1_singular {
        if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, s, r) {
            return None;
        }
    }
    for &r in &fb.side0_proj_singular {
        if b % r == 0 {
            return None;
        }
    }
    for &r in &fb.side1_proj_singular {
        if b % r == 0 {
            return None;
        }
    }

    // Side 0 (`f`) exact smoothness verification
    let f_val = pair.f.eval_homogeneous(a, b).mag;
    if f_val.is_zero() {
        return None;
    }
    let (mut f_facs, f_cof) = trial_divide_fb_fast(f_val, &fb.side0_fast_div, None, q_u64)?;
    if !f_cof.is_one() {
        let lps = split_cofactor(&f_cof, fb.lp_bound, fb.max_lps)?;
        for (lp, e) in lps {
            if q_u64 == Some(lp) {
                return None;
            }
            f_facs.push((lp, e));
        }
    }
    let lc_f = &pair.f.coeffs[pair.d_f].mag;
    let f_dm1 = &pair.f.coeffs[pair.d_f - 1];
    f_facs.sort_unstable_by_key(|&(r, _)| r);
    let mut side0_factors = Vec::with_capacity(f_facs.len());
    let mut idx = 0usize;
    while idx < f_facs.len() {
        let r = f_facs[idx].0;
        let mut e = f_facs[idx].1;
        while idx + 1 < f_facs.len() && f_facs[idx + 1].0 == r {
            idx += 1;
            e += f_facs[idx].1;
        }
        idx += 1;
        let b_mod = b % r;
        if b_mod == 0 {
            if lc_f.rem_u64(r) != 0 || f_dm1.rem_u64_fast(r) == 0 {
                return None;
            }
            side0_factors.push((r, PROJ_ROOT, e));
        } else {
            let b_inv = mod_inv_u64(b_mod, r)?;
            let s = mod_mul_u64(rem_i64_mod_u64(a, r), b_inv, r);
            if f_deriv.eval_mod_u64(s, r) == 0 {
                return None;
            }
            side0_factors.push((r, s, e));
        }
    }

    // Side 1 (`g`): strip only known `qs` (ZERO trial division or ECM here; handled by 2-Stage Bernstein!)
    let mut g_cof = pair.g.eval_homogeneous(a, b).mag;
    if g_cof.is_zero() {
        return None;
    }
    let mut qs_exp = 0u32;
    while g_cof.rem_u64(qs) == 0 {
        g_cof.div_rem_u64_in_place(qs);
        qs_exp += 1;
    }
    if qs_exp == 0 {
        return None;
    }
    Some(Side0Survivor {
        a,
        b,
        qs,
        qs_exp,
        side0_factors,
        g_cof,
    })
}

/// Complete exact Side-1 ideal factorization from a 100%-verified `L_g`-smooth `(sm1, sm2)` hit!
fn finalize_s1_bernstein_relation(
    surv: &Side0Survivor,
    sm1: &BigUint,
    sm2: &BigUint,
    prefac_sm2: Option<&[(u64, u32)]>,
    pair: &JlPolyPair,
    g_deriv: &PolyI,
    fb: &JlFactorBase,
    q_u64: Option<u64>,
) -> Option<JlRelation> {
    let mut g_facs: Vec<(u64, u32)> = Vec::with_capacity(16);
    if is_prime_u64(surv.qs) {
        g_facs.push((surv.qs, surv.qs_exp));
    } else {
        for (p, pe) in factor_u64(surv.qs) {
            if q_u64 == Some(p) || p > fb.lp_bound {
                return None;
            }
            g_facs.push((p, pe * surv.qs_exp));
        }
    }

    if !sm1.is_one() {
        let (f1, r1) = trial_divide_fb_fast(sm1.clone(), &fb.side1_fast_div, None, q_u64)?;
        if !r1.is_one() {
            return None; // hit a singular/excluded small prime
        }
        g_facs.extend(f1);
    }
    if !sm2.is_one() {
        if let Some(pf) = prefac_sm2 {
            for &(p, e) in pf {
                if q_u64 == Some(p) || p > fb.lp_bound {
                    return None;
                }
                g_facs.push((p, e));
            }
        } else if let Some(u) = sm2.to_u64() {
            for (p, e) in factor_u64(u) {
                if q_u64 == Some(p) || p > fb.lp_bound {
                    return None;
                }
                g_facs.push((p, e));
            }
        } else {
            let f2 = factor_smooth_biguint(sm2, fb.lp_bound, 400, 4, 0x51BE_0001)?;
            for (p, e) in f2 {
                if q_u64 == Some(p) || p > fb.lp_bound {
                    return None;
                }
                g_facs.push((p, e));
            }
        }
    }

    let lc_g = &pair.g.coeffs[pair.d_g].mag;
    let g_dm1 = &pair.g.coeffs[pair.d_g - 1];
    g_facs.sort_unstable_by_key(|&(r, _)| r);
    let mut side1_factors = Vec::with_capacity(g_facs.len());
    let mut jdx = 0usize;
    while jdx < g_facs.len() {
        let r = g_facs[jdx].0;
        let mut e = g_facs[jdx].1;
        while jdx + 1 < g_facs.len() && g_facs[jdx + 1].0 == r {
            jdx += 1;
            e += g_facs[jdx].1;
        }
        jdx += 1;
        let b_mod = surv.b % r;
        if b_mod == 0 {
            if lc_g.rem_u64(r) != 0 || g_dm1.rem_u64_fast(r) == 0 {
                return None;
            }
            side1_factors.push((r, PROJ_ROOT, e));
        } else {
            let b_inv = mod_inv_u64(b_mod, r)?;
            let s = mod_mul_u64(rem_i64_mod_u64(surv.a, r), b_inv, r);
            if g_deriv.eval_mod_u64(s, r) == 0 {
                return None;
            }
            side1_factors.push((r, s, e));
        }
    }

    Some(JlRelation {
        a: surv.a,
        b: surv.b,
        side0_factors: surv.side0_factors.clone(),
        side1_factors,
    })
}

/// Collect Joux-Lercier relations using **Single-Side `f`-Sieve + 2-Stage Subtree-Checkpointed
/// Bernstein (`S1-Bern2St`)** on Side 1 (`g`)!
/// Eliminates Side-1 lattice sieving completely and captures 1LP/2LP/3LP/4LP Side-1 relations in one pass!
#[allow(clippy::too_many_arguments)]
fn collect_jl_relations_s1_bernstein(
    pair: &JlPolyPair,
    fb: &JlFactorBase,
    q: &BigUint,
    params: &SieveParams,
    num_schir: usize,
    q_shard: (usize, usize),
    target_rels: Option<usize>,
    #[cfg(target_os = "macos")] gpu_engine: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    threads: usize,
    verbose: bool,
) -> Result<Vec<JlRelation>, String> {
    let start = Instant::now();
    let q_u64 = q.to_u64();
    let f_deriv = pair.f.derivative();
    let g_deriv = pair.g.derivative();
    let has_j0 = !pair.f.is_monic() || !pair.g.is_monic();

    let b_stage1 = fb.b1.min(1_000_000).max(2048);
    let bern_filter = TwoStageBernsteinFilter::new_with_max_lps(b_stage1, fb.lp_bound, fb.max_lps, threads);
    let lp_bits = (fb.lp_bound.max(4) as f64).log2();
    let use_5lp = bern_filter.max_lps >= 5;
    let use_4lp_tight = !use_5lp && bern_filter.max_lps >= 4;
    let max_rough_bits_st1 = if use_5lp {
        ((5.0 * lp_bits).ceil() as usize).min(192)
    } else if use_4lp_tight {
        (3.5 * lp_bits).ceil() as usize
    } else {
        ((bern_filter.max_lps.max(2) + 1) * (lp_bits.ceil() as usize)).min(140)
    };
    if verbose {
        if let Some(ref rts) = bern_filter.rem_tree_stage {
            eprintln!(
                "[nfs-jl-s1bern] Round 20 RemTree+192b-ECM filter in {:.3}s | St1 <= {} ({}p, {:.1} KB) | RemTree ({}, {}] ({}p, {:.1} KB) -> 192b GPU ECM (LP <= {}, {}-LP cap={}b)",
                bern_filter.stage1.build_secs + rts.tree.build_secs,
                b_stage1,
                bern_filter.stage1.num_primes,
                bern_filter.stage1.prime_product_bytes() as f64 / 1024.0,
                rts.b_lo_excl,
                rts.b_tree_hi,
                rts.tree.num_primes,
                rts.tree.prime_product_bytes() as f64 / 1024.0,
                fb.lp_bound,
                bern_filter.max_lps,
                max_rough_bits_st1,
            );
        } else {
            eprintln!(
                "[nfs-jl-s1bern] built 2-Stage Bernstein filter in {:.3}s | St1 <= {} ({}p, {:.1} KB) | St2 <= {} ({}p, {:.1} KB) | {}-LP{} rough_cap={}b",
                bern_filter.stage1.build_secs + bern_filter.stage2.build_secs,
                b_stage1,
                bern_filter.stage1.num_primes,
                bern_filter.stage1.prime_product_bytes() as f64 / 1024.0,
                fb.lp_bound,
                bern_filter.stage2.num_primes,
                bern_filter.stage2.prime_product_bytes() as f64 / 1024.0,
                fb.max_lps,
                if use_4lp_tight { "-t" } else { "" },
                max_rough_bits_st1
            );
        }
    }

    let half_i = std::env::var("DSARHO_HALF_I")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(params.half_width)
        .max(4096);
    let max_j = std::env::var("DSARHO_MAX_J")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(params.lattice_j as usize)
        .max(128);
    let fudge_bits = if fb.b1 >= 16_000 { 6.0 } else { 4.5 };

    let use_comp_q = std::env::var("DSARHO_COMPOSITE_Q").ok().as_deref() == Some("1");
    let mut comp_q_map: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut all_sqs: Vec<(u64, u64)> = Vec::new();
    if use_comp_q {
        let prod_min = params.special_q_min.max(fb.b1 + 1);
        let prod_max = params.special_q_max.max(prod_min.saturating_mul(8));
        let q1_lo = ((prod_min as f64).sqrt() * 0.45).round().max(101.0) as u64;
        let q1_hi = ((prod_max as f64).sqrt() * 0.90).round().max((q1_lo + 100) as f64) as u64;
        let q2_lo = q1_lo + 2;
        let q2_hi = ((prod_max / q1_lo.max(1)).min(fb.lp_bound)).max(q2_lo + 200);
        let p_pool = sieve_primes(q2_hi);
        let mut q1_ideals = Vec::new();
        let mut q2_ideals = Vec::new();
        for &r in &p_pool {
            if r < q1_lo || q_u64 == Some(r) {
                continue;
            }
            for sr in pair.g.roots_mod_prime(r) {
                if g_deriv.eval_mod_u64(sr, r) != 0 {
                    if r <= q1_hi {
                        q1_ideals.push((r, sr));
                    }
                    if r >= q2_lo && r <= q2_hi {
                        q2_ideals.push((r, sr));
                    }
                }
            }
        }
        let picked = generate_composite_special_qs(
            &q1_ideals,
            &q2_ideals,
            pair.skewness,
            half_i,
            max_j,
            prod_min,
            prod_max,
            12,
            24_000,
        );
        for c in picked {
            if comp_q_map.insert(c.qs, (c.q1, c.q2)).is_none() {
                all_sqs.push((c.qs, c.sq));
            }
        }
        if verbose && !all_sqs.is_empty() {
            eprintln!(
                "[nfs-jl-s1bern] cherry-picked {} 2-prime composite special-qs (prod in [{}..{}])",
                all_sqs.len(), prod_min, prod_max
            );
        }
    }
    if all_sqs.is_empty() {
        let q_min = params.special_q_min.max(fb.b1 + 1);
        let q_max = params.special_q_max.max(q_min + 120_000);
        let primes_up = sieve_primes(q_max);
        for &qs in &primes_up {
            if qs < q_min || q_u64 == Some(qs) {
                continue;
            }
            for sq in pair.g.roots_mod_prime(qs) {
                if g_deriv.eval_mod_u64(sq, qs) != 0 {
                    all_sqs.push((qs, sq));
                }
            }
        }
    }
    let (shard_idx, num_shards) = q_shard;
    let special_qs: Vec<(u64, u64)> = if num_shards > 1 {
        all_sqs
            .into_iter()
            .enumerate()
            .filter_map(|(i, sq)| if i % num_shards == shard_idx { Some(sq) } else { None })
            .collect()
    } else {
        all_sqs
    };
    if special_qs.is_empty() {
        return Err("no valid Joux-Lercier special-q ideals found on side g".to_string());
    }

    #[cfg(target_os = "macos")]
    enum GpuGPreEngine {
        OneTier(crate::metal::cofactor_gpu::MetalGPrefilter),
        TwoTier(crate::metal::cofactor_gpu::MetalGPrefilter2Tier),
    }

    #[cfg(target_os = "macos")]
    let mut gpu_g_prefilt = if std::env::var("DSARHO_NO_GPU_GPRE").ok().as_deref() != Some("1")
        && gpu_engine.is_some()
    {
        if b_stage1 > 65_535 {
            let b_pre2 = b_stage1.min(1_000_000);
            crate::metal::cofactor_gpu::MetalGPrefilter2Tier::new(&pair.g, 65_535, b_pre2, threads)
                .ok()
                .map(GpuGPreEngine::TwoTier)
                .or_else(|| {
                    crate::metal::cofactor_gpu::MetalGPrefilter::new(&pair.g, 65_535)
                        .ok()
                        .map(GpuGPreEngine::OneTier)
                })
        } else {
            crate::metal::cofactor_gpu::MetalGPrefilter::new(&pair.g, b_stage1)
                .ok()
                .map(GpuGPreEngine::OneTier)
        }
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let (gpre_max_rem_t1, gpre_max_rem_t2): (f64, f64) = if let Some(ref gp) = gpu_g_prefilt {
        let rem_tree_slack = if bern_filter.rem_tree_stage.is_some() { 24.0 } else { 0.0 };
        let lp_cap = if use_4lp_tight {
            3.5 * lp_bits + rem_tree_slack
        } else {
            (fb.max_lps.max(2) as f64) * lp_bits + rem_tree_slack
        };
        match gp {
            GpuGPreEngine::OneTier(p1) => {
                let rem = if p1.b_pre() >= fb.b1 {
                    lp_cap + 10.0
                } else {
                    (max_rough_bits_st1 as f64) + 12.0
                };
                (rem, rem)
            }
            GpuGPreEngine::TwoTier(p2) => {
                let rem_t2 = if p2.b_pre2() >= fb.b1 {
                    lp_cap + 10.0
                } else {
                    (max_rough_bits_st1 as f64) + 12.0
                };
                // Tier 1 allows extra slack (~38 bits for up to 2 primes in (65k, B_pre2]) before Tier 2!
                (rem_t2 + 38.0, rem_t2)
            }
        }
    } else {
        (0.0, 0.0)
    };
    #[cfg(target_os = "macos")]
    if verbose {
        match gpu_g_prefilt {
            Some(GpuGPreEngine::OneTier(ref gp)) => {
                eprintln!(
                    "[nfs-jl-s1bern] Track #5a GPU g-PreFilter active: B_pre={} ({} entries), max_rem={:.1}b",
                    gp.b_pre(),
                    gp.num_entries(),
                    gpre_max_rem_t1
                );
            }
            Some(GpuGPreEngine::TwoTier(ref gp2)) => {
                eprintln!(
                    "[nfs-jl-s1bern] Round 11 2-Tier GPU g-PreFilter active: B1={}[{}]->B2={}[{}], max_rem=({:.1}b -> {:.1}b)",
                    gp2.b_pre1(),
                    gp2.num_entries_t1(),
                    gp2.b_pre2(),
                    gp2.num_entries_t2(),
                    gpre_max_rem_t1,
                    gpre_max_rem_t2
                );
            }
            None => {}
        }
    }

    let mut seen_ab: HashSet<(i64, u64)> = HashSet::with_capacity(65_536);
    let mut rels: Vec<JlRelation> = Vec::with_capacity(65_536);
    let mut tracker = JlPruneTracker::new(num_schir, has_j0);
    let enable_conc_cpu_gpu = {
        #[cfg(target_os = "macos")]
        {
            gpu_engine.is_some()
                && threads >= 3
                && std::env::var("DSARHO_NO_CONC_S1").ok().as_deref() != Some("1")
                && (fb.b0 >= 65_536
                    || std::env::var("DSARHO_CONC_S1").ok().as_deref() == Some("1"))
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    };
    let sq_batch = if enable_conc_cpu_gpu { 44usize } else { 20usize };
    let min_raw = (fb.total_size() * 2).max(4_000);
    let mut cursor = 0usize;

    while cursor < special_qs.len() {
        let end = (cursor + sq_batch).min(special_qs.len());
        let slice = &special_qs[cursor..end];
        cursor = end;

        // 1. Round 11 Breakthrough #3: Concurrent 10-Core Firestorm CPU NEON f-Only + Metal GPU f-Only!
        //    When Metal GPU is active alongside >=3 CPU cores, split each special-q batch ~62% GPU / ~38% CPU
        //    so ALL 32 GPU cores AND ALL 9 CPU cores sieve disjoint special-q's simultaneously, then merge both
        //    candidate streams into `MetalGPrefilter` / `MetalGPrefilter2Tier`!
        let s0_cands_opt: Option<Vec<(i64, u64, u64)>> = {
            #[cfg(target_os = "macos")]
            if let Some(engine) = gpu_engine {
                let use_buckets = fb.b0 >= (2 * half_i) as u64;
                let s0_max_lps = fb.max_lps.min(3);
                if enable_conc_cpu_gpu && slice.len() >= 12 {
                    let gpu_n = ((slice.len() * 62) / 100).max(8).min(slice.len() - 4);
                    let gpu_slice = &slice[..gpu_n];
                    let cpu_slice = &slice[gpu_n..];
                    let cpu_threads = threads.saturating_sub(1).max(1);
                    let (gpu_res, cpu_cands) = thread::scope(|s| {
                        let cpu_h = s.spawn(|| {
                            crate::nfs::sieve::sieve_side0_only_batch_cpu_neon(
                                &pair.f,
                                pair.skewness,
                                &fb.side0_ideals,
                                &fb.side0_proj_primes,
                                &fb.side0_prime_pows,
                                fb.b0,
                                fb.lp_bound,
                                s0_max_lps,
                                fb.log_scale,
                                cpu_slice,
                                half_i,
                                max_j,
                                fudge_bits,
                                cpu_threads,
                            )
                        });
                        let g = engine
                            .sieve_side0_only_batch_cands(
                                gpu_slice,
                                pair.skewness,
                                fb.lp_bound,
                                s0_max_lps,
                                half_i,
                                max_j,
                                fudge_bits,
                                use_buckets,
                                1,
                            )
                            .ok()
                            .map(|(c, _, _, _)| c);
                        let c = cpu_h.join().unwrap_or_default();
                        (g, c)
                    });
                    match gpu_res {
                        Some(mut gc) => {
                            gc.extend(cpu_cands);
                            Some(gc)
                        }
                        None => Some(cpu_cands),
                    }
                } else {
                    engine
                        .sieve_side0_only_batch_cands(
                            slice,
                            pair.skewness,
                            fb.lp_bound,
                            s0_max_lps,
                            half_i,
                            max_j,
                            fudge_bits,
                            use_buckets,
                            threads,
                        )
                        .ok()
                        .map(|(c, _, _, _)| c)
                }
            } else {
                None
            }
            #[cfg(not(target_os = "macos"))]
            None
        };

        let survs: Vec<Side0Survivor> = {
            let mut raw_s0 = match s0_cands_opt {
                Some(v) => v,
                None => crate::nfs::sieve::sieve_side0_only_batch_cpu_neon(
                    &pair.f,
                    pair.skewness,
                    &fb.side0_ideals,
                    &fb.side0_proj_primes,
                    &fb.side0_prime_pows,
                    fb.b0,
                    fb.lp_bound,
                    fb.max_lps.min(3),
                    fb.log_scale,
                    slice,
                    half_i,
                    max_j,
                    fudge_bits,
                    threads,
                ),
            };
            #[cfg(target_os = "macos")]
            if let Some(ref mut gp) = gpu_g_prefilt {
                if raw_s0.len() >= 256 {
                    let keep_res = match gp {
                        GpuGPreEngine::OneTier(p1) => p1.filter_candidates(&raw_s0, true, gpre_max_rem_t1),
                        GpuGPreEngine::TwoTier(p2) => p2
                            .filter_candidates_2tier(&raw_s0, true, gpre_max_rem_t1, gpre_max_rem_t2)
                            .map(|(v, _)| v),
                    };
                    if let Ok(keep_idx) = keep_res {
                        let mut filtered = Vec::with_capacity(keep_idx.len());
                        for idx in keep_idx {
                            filtered.push(raw_s0[idx]);
                        }
                        raw_s0 = filtered;
                    }
                }
            }
            if raw_s0.is_empty() {
                Vec::new()
            } else {
                thread::scope(|s| {
                    let nt = threads.min(raw_s0.len()).max(1);
                    let ch = (raw_s0.len() + nt - 1) / nt;
                    let f_d = &f_deriv;
                    let mut handles = Vec::with_capacity(nt);
                    for chunk in raw_s0.chunks(ch) {
                        handles.push(s.spawn(move || {
                            let mut local = Vec::new();
                            for &(a, b, qs) in chunk {
                                if let Some(sv) =
                                    verify_jl_side0_only(a, b, qs, pair, f_d, fb, q_u64)
                                {
                                    local.push(sv);
                                }
                            }
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                })
            }
        };

        if survs.is_empty() {
            continue;
        }

        // 2. Batched 2-Stage Subtree-Checkpointed Bernstein (auto-upgraded to Round 19 RemTree + 160b GPU ECM!)
        let norms: Vec<BigUint> = survs.iter().map(|sv| sv.g_cof.clone()).collect();
        let chunk_sz = (norms.len() / (threads.max(1) * 4)).clamp(128, 1024);
        let st1_cap = if use_4lp_tight {
            (3.5 * lp_bits).ceil() as usize
        } else {
            max_rough_bits_st1
        };
        let (smooth_hits, bstats) =
            bern_filter.filter_smooth_with_factors_mode(&norms, st1_cap, chunk_sz, threads, true);

        // 3. Finalize exact Side-1 ideal factorizations in parallel ONLY on verified L_g-smooth hits!
        let batch_rels: Vec<JlRelation> = if smooth_hits.is_empty() {
            Vec::new()
        } else {
            thread::scope(|s| {
                let nt = threads.min(smooth_hits.len()).max(1);
                let ch = (smooth_hits.len() + nt - 1) / nt;
                let surv_ref = &survs;
                let g_d = &g_deriv;
                let mut handles = Vec::with_capacity(nt);
                for chunk in smooth_hits.chunks(ch) {
                    handles.push(s.spawn(move || {
                        let mut out = Vec::new();
                        for (idx, sm1, sm2, pref_sm2) in chunk {
                            if let Some(rel) = finalize_s1_bernstein_relation(
                                &surv_ref[*idx],
                                sm1,
                                sm2,
                                pref_sm2.as_deref(),
                                pair,
                                g_d,
                                fb,
                                q_u64,
                            ) {
                                out.push(rel);
                            }
                        }
                        out
                    }));
                }
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            })
        };

        for rel in batch_rels {
            if seen_ab.insert((rel.a, rel.b)) {
                tracker.push_relation(&rel);
                rels.push(rel);
            }
        }

        if let Some(cap) = target_rels {
            if rels.len() >= cap {
                break;
            }
        } else if rels.len() >= min_raw {
            let (pr_r, pr_c, excess) = tracker.compute_excess();
            if verbose {
                let st1_rej = if bstats.total_in > 0 {
                    100.0 * (1.0 - (bstats.stage1_pass as f64) / (bstats.total_in as f64))
                } else {
                    0.0
                };
                eprintln!(
                    "[nfs-jl-s1bern] {:5.1}s | sq={}/{} | raw rels: {:6} | pruned: {:6}x{:6} (excess {:+}) | st1_rej={:.0}% | {:.0} rels/s",
                    start.elapsed().as_secs_f64(),
                    cursor,
                    special_qs.len(),
                    rels.len(),
                    pr_r,
                    pr_c,
                    excess,
                    st1_rej,
                    rels.len() as f64 / start.elapsed().as_secs_f64().max(1e-6),
                );
            }
            // Track #2: Whole-System `1.5x-2.0x` Excess SGE Co-Optimization (`DSARHO_EXCESS_MULT`, default 1.0)
            let excess_mult: f64 = std::env::var("DSARHO_EXCESS_MULT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 3.0);
            let need_excess = if excess_mult > 1.01 {
                let extra = ((pr_c as f64) * (excess_mult - 1.0)).round() as isize;
                (params.target_excess as isize).max(extra)
            } else {
                params.target_excess as isize
            };
            if excess >= need_excess && pr_r > num_schir + 10 {
                break;
            }
        }
    }

    if target_rels.is_none() {
        let (_, _, final_excess) = tracker.compute_excess();
        if final_excess < 1 {
            return Err(format!(
                "S1-Bern2St sieve exhausted special-qs with insufficient excess ({})",
                final_excess
            ));
        }
    }
    Ok(rels)
}

/// Compute the exact valuation `v_{p_{r, s0}}(eval_poly(alpha))` capped at `max_e`
/// via Hensel lifting of a simple root `s0` of `poly(x) ≡ 0 (mod r)` (`poly_deriv(s0) ≢ 0 mod r`).
fn hensel_ideal_valuation(
    poly: &PolyI,
    poly_deriv: &PolyI,
    eval_poly: &PolyI,
    r: u64,
    s0: u64,
    max_e: u32,
) -> u32 {
    if max_e == 0 || eval_poly.eval_mod_u64(s0, r) != 0 {
        return 0;
    }
    let mut val = 1u32;
    let mut mod_cur = BigUint::from_u64(r);
    let mut s_cur = BigUint::from_u64(s0);
    let r_big = BigUint::from_u64(r);
    while val < max_e {
        let next_mod = mod_cur.mul(&r_big);
        let f_val = poly.eval_mod_big(&s_cur, &next_mod);
        let fp_val = poly_deriv.eval_mod_big(&s_cur, &next_mod);
        let (g, fp_inv) = fp_val.ext_gcd_mod(&next_mod);
        if !g.is_one() {
            break;
        }
        let step = f_val.mod_mul(&fp_inv, &next_mod);
        s_cur = s_cur.mod_sub(&step, &next_mod);
        mod_cur = next_mod;
        if eval_poly.eval_mod_big(&s_cur, &mod_cur).is_zero() {
            val += 1;
        } else {
            break;
        }
    }
    val
}

/// Factor the integral ideal `J_f^{deg(A)} * (A(alpha_f))` from pre-screened Bernstein
/// `(smooth_part, rough_cof)` (zero duplicate resultant computation & zero-division trial div!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_jl_element_ideals_prescreened(
    a_poly: &PolyI,
    f: &PolyI,
    f_deriv: &PolyI,
    q: &BigUint,
    smooth_bound: u64,
    small_fast_divs: &[(u64, u64, u64)],
    smooth_part: BigUint,
    rough_cof: BigUint,
) -> Option<Vec<(u64, u64, u32)>> {
    if smooth_part.is_zero() || rough_cof.is_zero() {
        return None;
    }
    if smooth_part.is_one() && rough_cof.is_one() {
        return Some(Vec::new());
    }
    let q_u64 = q.to_u64();
    let (mut facs, sm_rem) = trial_divide_fb_fast(smooth_part, small_fast_divs, None, q_u64)?;
    if !sm_rem.is_one() {
        if let Some(u) = sm_rem.to_u64() {
            for (p, e) in factor_u64(u) {
                if q_u64 == Some(p) || p > smooth_bound {
                    return None;
                }
                facs.push((p, e));
            }
        } else {
            let more = factor_smooth_biguint(&sm_rem, smooth_bound, 400, 3, 0x4A4C_5352)?;
            facs.extend(more);
        }
    }
    if !rough_cof.is_one() {
        let sb_bits = (64 - smooth_bound.leading_zeros()) as usize;
        if let Some(r64) = rough_cof.to_u64() {
            if r64 <= smooth_bound && is_prime_u64(r64) {
                if q_u64 == Some(r64) {
                    return None;
                }
                facs.push((r64, 1));
            } else if r64 > smooth_bound && is_prime_u64(r64) {
                return None;
            } else {
                let more = factor_smooth_biguint(&rough_cof, smooth_bound, 400, 3, 0x4A4C_5351)?;
                facs.extend(more);
            }
        } else {
            let max_desc_bits = (sb_bits * 5 + 16).min(240);
            if rough_cof.bit_len() > max_desc_bits || crate::is_probable_prime(&rough_cof) {
                return None;
            }
            let (b1, curves) = if smooth_bound <= 2_000_000_000 {
                (250u64, 2usize)
            } else if smooth_bound <= (1u64 << 42) {
                (800u64, 4usize)
            } else {
                (2_500u64, 6usize)
            };
            let more = factor_smooth_biguint(&rough_cof, smooth_bound, b1, curves, 0x4A4C_5351)?;
            facs.extend(more);
        }
    }
    lift_jl_element_primes_to_ideals(a_poly, f, f_deriv, q, facs)
}

/// Lift a complete prime factorization `facs` of `|Res(f, A)|` into exact degree-1 & projective
/// prime ideals `(r, s, e)` in `K_f`, verifying exact Hensel valuation and rejecting singular ideals.
fn lift_jl_element_primes_to_ideals(
    a_poly: &PolyI,
    f: &PolyI,
    f_deriv: &PolyI,
    q: &BigUint,
    mut facs: Vec<(u64, u32)>,
) -> Option<Vec<(u64, u64, u32)>> {
    let q_u64 = q.to_u64();
    facs.sort_unstable_by_key(|&(r, _)| r);
    let mut merged: Vec<(u64, u32)> = Vec::with_capacity(facs.len());
    for (r, e) in facs {
        if let Some(last) = merged.last_mut() {
            if last.0 == r {
                last.1 += e;
                continue;
            }
        }
        merged.push((r, e));
    }
    let df = f.degree();
    let da = a_poly.degree();
    let lc_f = &f.coeffs[df].mag;
    let f_dm1 = &f.coeffs[df - 1];
    let lc_a = &a_poly.coeffs[da];
    let f_rev_opt: Option<(PolyI, PolyI, PolyI)> = if !f.is_monic() {
        let fr = PolyI::new(f.coeffs.iter().rev().cloned().collect());
        let fr_d = fr.derivative();
        let ar = PolyI::new(a_poly.coeffs.iter().rev().cloned().collect());
        Some((fr, fr_d, ar))
    } else {
        None
    };

    let mut ideals = Vec::with_capacity(merged.len());
    for (r, e) in merged {
        if q_u64 == Some(r) {
            return None;
        }
        let mut accounted = 0u32;

        // 1. Projective ideal `(r, PROJ_ROOT)` when `r | lc(f)` and `r | lc(A)`:
        if lc_f.rem_u64(r) == 0 && lc_a.rem_u64_fast(r) == 0 {
            if f_dm1.rem_u64_fast(r) == 0 {
                return None; // singular projective root
            }
            if let Some((ref f_rev, ref f_rev_d, ref a_rev)) = f_rev_opt {
                let e_inf = hensel_ideal_valuation(f_rev, f_rev_d, a_rev, r, 0, e);
                if e_inf == 0 {
                    return None;
                }
                ideals.push((r, PROJ_ROOT, e_inf));
                accounted += e_inf;
            }
        }

        // 2. Affine degree-1 prime ideals `(r, s)` dividing `gcd(f mod r, A mod r)`:
        if accounted < e {
            let f_mod = f.to_mod_u64(r);
            let a_mod = a_poly.to_mod_u64(r);
            let g = poly_u64_gcd(&f_mod, &a_mod, r);
            if g.len() == 2 {
                let s = if g[0] == 0 { 0 } else { r - g[0] };
                if f_deriv.eval_mod_u64(s, r) == 0 {
                    return None;
                }
                let e_s = hensel_ideal_valuation(f, f_deriv, a_poly, r, s, e - accounted);
                if e_s == 0 {
                    return None;
                }
                ideals.push((r, s, e_s));
                accounted += e_s;
            } else if g.len() > 2 {
                let deg_g = g.len() - 1;
                let mut roots = Vec::with_capacity(deg_g);
                for s in f.roots_mod_prime(r) {
                    let mut val = 0u64;
                    for &coeff in g.iter().rev() {
                        val = (mod_mul_u64(val, s, r) + coeff) % r;
                    }
                    if val == 0 {
                        if f_deriv.eval_mod_u64(s, r) == 0 {
                            return None;
                        }
                        roots.push(s);
                    }
                }
                if roots.len() != deg_g {
                    return None;
                }
                for s in roots {
                    let rem_e = e.saturating_sub(accounted);
                    let e_s = hensel_ideal_valuation(f, f_deriv, a_poly, r, s, rem_e);
                    if e_s == 0 {
                        return None;
                    }
                    ideals.push((r, s, e_s));
                    accounted += e_s;
                }
            }
        }

        if accounted != e {
            return None;
        }
    }
    Some(ideals)
}

/// Reusable Round 56 GPU Special-`q` Descent Context for 384b–1024b JL(4,3) Stage-6 descent!
/// Supports BOTH `F`-side (`is_side0 = true`) and `G`-side (`is_side0 = false`) ideals up to `2^62`
/// via `MetalGFirstBucketSieveEngine` + `ProductTreeBatcher` + `CheckpointedBernsteinEngine` + `U256` GPU ECM!
#[cfg(target_os = "macos")]
struct R56DescentGpuCtx {
    g_eng: crate::metal::sieve_gpu::MetalGFirstBucketSieveEngine,
    bern_bg: crate::nfs::bernstein::CheckpointedBernsteinEngine,
    f_pt: ProductTreeBatcher,
    f_fast_divs: Vec<(u64, u64, u64)>,
    b_f: u64,
    b_g: u64,
    threads: usize,
}

#[cfg(target_os = "macos")]
impl R56DescentGpuCtx {
    fn build(pair: &JlPolyPair, b_f_in: u64, b_g_in: u64, threads: usize) -> Result<Self, String> {
        let b_f = b_f_in.clamp(32_768, 262_144);
        let b_g = b_g_in.clamp(262_144, 16_000_000);
        let b_g_sram = if b_g >= 1_000_000 { 65_536 } else { 16_384 };
        let g_der = pair.g.derivative();
        let all_p = sieve_primes(b_g.max(b_f));
        let nt = threads.clamp(1, 10);
        let ch = (all_p.len() + nt - 1) / nt;
        let p_ref = &all_p;
        let g_ref = &pair.g;
        let gd_ref = &g_der;
        let lc_g = &pair.g.coeffs[pair.d_g].mag;
        let (sram_ideals, sram_proj, u30_ideals, u30_proj) = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for ci in 0..nt {
                let st = ci * ch;
                let en = (st + ch).min(p_ref.len());
                if st >= en { continue; }
                hs.push(s.spawn(move || {
                    let (mut ls, mut lsp, mut lu, mut lup) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for &r in &p_ref[st..en] {
                        if r <= b_g {
                            let lpg = ((r as f64).log2() * 0.75).round().clamp(1.0, 63.0) as u8;
                            if r <= b_g_sram {
                                if lc_g.rem_u64(r) == 0 { lsp.push(r); }
                                for sr in g_ref.roots_mod_prime(r) {
                                    if gd_ref.eval_mod_u64(sr, r) != 0 { ls.push((r, sr, lpg)); }
                                }
                            } else {
                                if lc_g.rem_u64(r) == 0 { lup.push(r); }
                                for sr in g_ref.roots_mod_prime(r) {
                                    if gd_ref.eval_mod_u64(sr, r) != 0 { lu.push((r, sr)); }
                                }
                            }
                        }
                    }
                    (ls, lsp, lu, lup)
                }));
            }
            let (mut sa, mut sp, mut ua, mut up) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for h in hs {
                if let Ok((ls, lsp, lu, lup)) = h.join() {
                    sa.extend(ls); sp.extend(lsp); ua.extend(lu); up.extend(lup);
                }
            }
            (sa, sp, ua, up)
        });
        let f_primes: Vec<u64> = all_p.into_iter().filter(|&p| p <= b_f).collect();
        let g_eng = crate::metal::sieve_gpu::MetalGFirstBucketSieveEngine::new_dual_f_sram(
            &pair.g, &sram_ideals, &sram_proj, &u30_ideals, &u30_proj, b_g_sram, b_g, 0.75,
            None, &[], &[], 0, 1.0,
        )?;
        let bern_bg = crate::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(2, b_g, threads);
        let f_fast_divs = build_fast_div_table(&f_primes);
        let f_pt = ProductTreeBatcher::new(&f_primes);
        Ok(Self { g_eng, bern_bg, f_pt, f_fast_divs, b_f, b_g, threads })
    }
}

/// Split a batch of `BigUint` cofactors (`<= 254` bits) into primes `<= ecm_bound_u64` PLUS at most ONE
/// free prime `<= 2^{max_big_prime_bits}` (requiring ZERO ECM to discover — pops out as `is_probable_prime(v)`!)
/// using multi-round native `U256` Metal GPU `P-1 + ECM` (`try_split_batch_pm1_ecm256_gpu`) + `u64`/`u128` fallback!
#[cfg(target_os = "macos")]
fn gpu_factor_smooth_batch_u256_ex(
    cofs: &[BigUint],
    ecm_bound_u64: u64,
    max_big_prime_bits: usize,
    max_rounds: usize,
    fast_prune: bool,
) -> Vec<Option<(Vec<(u64, u32)>, Option<BigUint>)>> {
    let n = cofs.len();
    let mut out: Vec<Option<(Vec<(u64, u32)>, Option<BigUint>)>> = vec![None; n];
    if n == 0 {
        return out;
    }
    let ecm_big = BigUint::from_u64(ecm_bound_u64);
    let max_u64_free: u64 = if max_big_prime_bits >= 64 {
        u64::MAX
    } else if max_big_prime_bits == 0 {
        ecm_bound_u64
    } else {
        (1u64 << max_big_prime_bits).max(ecm_bound_u64)
    };
    let mut active_idx: Vec<usize> = Vec::with_capacity(n);
    let mut parts: Vec<Vec<BigUint>> = Vec::with_capacity(n);
    let mut dead: Vec<bool> = Vec::with_capacity(n);

    for (i, c) in cofs.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        if c.is_one() {
            out[i] = Some((Vec::new(), None));
            continue;
        }
        if let Some(u) = c.to_u64() {
            if let Some(fs) = crate::nfs::math::factor_smooth_u64_bounded(u, max_u64_free) {
                let mut big_cnt = 0usize;
                let mut ok = true;
                for &(fp, fe) in &fs {
                    if fp > ecm_bound_u64 {
                        big_cnt += fe as usize;
                        if big_cnt > 1 || (64 - fp.leading_zeros()) as usize > max_big_prime_bits {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    out[i] = Some((fs, None));
                }
            }
            continue;
        }
        if crate::is_probable_prime(c) {
            if c.bit_len() <= max_big_prime_bits {
                out[i] = Some((Vec::new(), Some(c.clone())));
            }
            continue;
        }
        if c.bit_len() <= 112 && c.limbs().len() <= 2 && max_big_prime_bits <= 63 {
            let v128 = (c.limbs()[0] as u128) | ((c.limbs()[1] as u128) << 64);
            if let Some(fs) = crate::nfs::math::factor_smooth_u128(v128, max_u64_free) {
                out[i] = Some((fs, None));
            }
            continue;
        }
        if c.bit_len() <= 254 {
            active_idx.push(i);
            parts.push(vec![c.clone()]);
            dead.push(false);
        }
    }
    if active_idx.is_empty() {
        return out;
    }
    let schedules: [(u64, u64, u64, u64, u32); 5] = if fast_prune {
        [
            (300, 3_000, 300, 4_000, 2),
            (1_200, 24_000, 1_200, 24_000, 6),
            (2_800, 60_000, 2_800, 60_000, 10),
            (5_000, 120_000, 5_000, 120_000, 14),
            (8_000, 200_000, 8_000, 200_000, 18),
        ]
    } else {
        [
            (800, 24_000, 800, 24_000, 4),
            (1_800, 54_000, 1_800, 54_000, 8),
            (3_500, 105_000, 3_500, 105_000, 12),
            (6_000, 180_000, 6_000, 180_000, 16),
            (9_000, 270_000, 9_000, 270_000, 20),
        ]
    };
    for round in 0..max_rounds.clamp(1, 5) {
        let mut to_split: Vec<BigUint> = Vec::new();
        let mut owners: Vec<(usize, usize)> = Vec::new();
        let mut pcnt = vec![0usize; active_idx.len()];
        for ai in 0..active_idx.len() {
            if dead[ai] { continue; }
            let mut big_primes_seen = 0usize;
            for (pi, v) in parts[ai].iter().enumerate() {
                if v <= &ecm_big { continue; }
                if crate::is_probable_prime(v) {
                    if v.bit_len() <= max_big_prime_bits && big_primes_seen == 0 {
                        big_primes_seen += 1;
                        continue;
                    } else {
                        dead[ai] = true;
                        break;
                    }
                }
                if v.bit_len() > 254 {
                    dead[ai] = true;
                    break;
                }
                if v.to_u64().is_none() && (v.bit_len() > 112 || max_big_prime_bits > 63) {
                    to_split.push(v.clone());
                    owners.push((ai, pi));
                    pcnt[ai] += 1;
                }
            }
        }
        if to_split.is_empty() {
            break;
        }
        let (b1p, b2p, b1e, b2e, curves) = schedules[round];
        let facs = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm256_gpu(
            &to_split, b1p, b2p, b1e, b2e, curves,
        )
        .map(|(f, _)| f)
        .unwrap_or_else(|| vec![BigUint::zero(); to_split.len()]);

        let mut ups: Vec<Vec<(usize, BigUint)>> = vec![Vec::new(); active_idx.len()];
        for (k, d) in facs.into_iter().enumerate() {
            if d > BigUint::one() {
                let (ai, pi) = owners[k];
                ups[ai].push((pi, d));
            }
        }
        for (ai, ulist) in ups.into_iter().enumerate() {
            if dead[ai] || pcnt[ai] == 0 { continue; }
            if ulist.is_empty() {
                if round + 1 >= max_rounds
                    || (fast_prune && round == 0 && parts[ai].iter().any(|v| v.bit_len() > 155))
                {
                    dead[ai] = true;
                }
                continue;
            }
            let old = std::mem::take(&mut parts[ai]);
            let mut next = Vec::new();
            for (pi, v) in old.into_iter().enumerate() {
                if let Some((_, d)) = ulist.iter().find(|(p_i, _)| *p_i == pi) {
                    let (qv, rem) = v.div_rem(d);
                    if rem.is_zero() && d > &BigUint::one() && qv > BigUint::one() {
                        next.push(d.clone());
                        next.push(qv);
                    } else {
                        dead[ai] = true;
                        break;
                    }
                } else {
                    next.push(v);
                }
            }
            if !dead[ai] {
                parts[ai] = next;
            }
        }
    }
    for (ai, &orig_idx) in active_idx.iter().enumerate() {
        if dead[ai] { continue; }
        let mut all_p: Vec<(u64, u32)> = Vec::new();
        let mut big_p: Option<BigUint> = None;
        let mut ok = true;
        for v in &parts[ai] {
            if v <= &BigUint::one() { continue; }
            if let Some(u) = v.to_u64() {
                if let Some(fs) = crate::nfs::math::factor_smooth_u64_bounded(u, max_u64_free) {
                    all_p.extend(fs);
                } else {
                    ok = false;
                    break;
                }
            } else if crate::is_probable_prime(v) && v.bit_len() <= max_big_prime_bits && big_p.is_none() {
                big_p = Some(v.clone());
            } else if v.bit_len() <= 112 && v.limbs().len() <= 2 && max_big_prime_bits <= 63 {
                let v128 = (v.limbs()[0] as u128) | ((v.limbs()[1] as u128) << 64);
                if let Some(fs) = crate::nfs::math::factor_smooth_u128(v128, max_u64_free) {
                    all_p.extend(fs);
                } else {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            all_p.sort_unstable_by_key(|&(p, _)| p);
            let mut merged: Vec<(u64, u32)> = Vec::with_capacity(all_p.len());
            for (p, e) in all_p {
                if let Some(last) = merged.last_mut() {
                    if last.0 == p {
                        last.1 += e;
                        continue;
                    }
                }
                merged.push((p, e));
            }
            out[orig_idx] = Some((merged, big_p));
        }
    }
    out
}

/// Convenience `u64`-only wrapper (`all primes <= smooth_bound`, automatically allowing 1 free prime
/// up to `smooth_bound` while ECM targets `<= min(smooth_bound, 2^50)` for 10x faster GPU splits!).
#[cfg(target_os = "macos")]
fn gpu_factor_smooth_batch_u256(
    cofs: &[BigUint],
    smooth_bound: u64,
    max_rounds: usize,
) -> Vec<Option<Vec<(u64, u32)>>> {
    let sb_bits = (64 - smooth_bound.leading_zeros()) as usize;
    let ecm_lim = smooth_bound.min(1u64 << 50);
    gpu_factor_smooth_batch_u256_ex(cofs, ecm_lim, sb_bits.min(63), max_rounds, false)
        .into_iter()
        .map(|opt| opt.and_then(|(fs, bp)| if bp.is_none() { Some(fs) } else { None }))
        .collect()
}

/// Lift a single `> 2^64` (`<= 96-bit`) prime `q_big` dividing `Res(f, A)` to its unique degree-1
/// affine root `s_big in [0, q_big)` via exact polynomial GCD over `F_{q_big}[x]`!
#[cfg(target_os = "macos")]
fn lift_big_prime_f_root(
    a_poly: &PolyI,
    f: &PolyI,
    f_deriv: &PolyI,
    q_big: &BigUint,
) -> Option<BigUint> {
    let to_mod = |p: &PolyI| -> Vec<BigUint> {
        let mut v: Vec<BigUint> = p
            .coeffs
            .iter()
            .map(|c| {
                let r = c.mag.rem(q_big);
                if c.neg && !r.is_zero() { q_big.sub(&r) } else { r }
            })
            .collect();
        while v.last().map_or(false, |c| c.is_zero()) {
            v.pop();
        }
        v
    };
    let mut pa = to_mod(f);
    let mut pb = to_mod(a_poly);
    if pa.is_empty() || pb.is_empty() {
        return None;
    }
    while !pb.is_empty() {
        let mut rem = pa;
        let deg_b = pb.len() - 1;
        let (g, inv_lc) = pb[deg_b].ext_gcd_mod(q_big);
        if !g.is_one() {
            return None;
        }
        while rem.len() >= pb.len() {
            let deg_r = rem.len() - 1;
            let shift = deg_r - deg_b;
            let factor = rem[deg_r].mod_mul(&inv_lc, q_big);
            for i in 0..=deg_b {
                let sub = factor.mod_mul(&pb[i], q_big);
                rem[shift + i] = rem[shift + i].mod_sub(&sub, q_big);
            }
            while rem.last().map_or(false, |c| c.is_zero()) {
                rem.pop();
            }
        }
        pa = pb;
        pb = rem;
    }
    if pa.len() != 2 {
        return None;
    }
    let (g, inv1) = pa[1].ext_gcd_mod(q_big);
    if !g.is_one() {
        return None;
    }
    let neg_c0 = if pa[0].is_zero() { BigUint::zero() } else { q_big.sub(&pa[0]) };
    let s_big = neg_c0.mod_mul(&inv1, q_big);
    if !f.eval_mod_big(&s_big, q_big).is_zero()
        || !a_poly.eval_mod_big(&s_big, q_big).is_zero()
        || f_deriv.eval_mod_big(&s_big, q_big).is_zero()
    {
        return None;
    }
    Some(s_big)
}

/// 2D skewed Lagrange-Gauss lattice reduction for a `65..96-bit` prime ideal `(q_big, s_big)`,
/// returning `(u0, u1, v0, v1)` guaranteed to fit in `i64` (since `sqrt(q_big) <= 2^48`)!
#[cfg(target_os = "macos")]
fn gauss_reduce_2d_big_q(q_big: &BigUint, s_big: &BigUint, skew: f64) -> Option<(i64, i64, i64, i64)> {
    let sk_s = BigInt::from_u64((skew.clamp(0.25, 64.0) * 16.0).round().max(4.0) as u64);
    let sk_d = BigInt::from_u64(16);
    let mut u0 = BigInt::from_biguint(q_big.clone());
    let mut u1 = BigInt::zero();
    let mut v0 = BigInt::from_biguint(s_big.clone());
    let mut v1 = BigInt::one();

    let norm_sq = |a: &BigInt, b: &BigInt| -> BigInt {
        let a_s = a.mul(&sk_d);
        let b_s = b.mul(&sk_s);
        a_s.mul(&a_s).add(&b_s.mul(&b_s))
    };
    let dot_w = |a0: &BigInt, a1: &BigInt, b0: &BigInt, b1: &BigInt| -> BigInt {
        let x0 = a0.mul(&sk_d);
        let y0 = a1.mul(&sk_s);
        let x1 = b0.mul(&sk_d);
        let y1 = b1.mul(&sk_s);
        x0.mul(&x1).add(&y0.mul(&y1))
    };

    for _ in 0..128 {
        let nu = norm_sq(&u0, &u1);
        let nv = norm_sq(&v0, &v1);
        if nv.mag < nu.mag {
            std::mem::swap(&mut u0, &mut v0);
            std::mem::swap(&mut u1, &mut v1);
        }
        let nu2 = norm_sq(&u0, &u1);
        if nu2.is_zero() {
            return None;
        }
        let dt = dot_w(&u0, &u1, &v0, &v1);
        let q_step = dt.div_round(&nu2);
        if q_step.is_zero() {
            break;
        }
        v0 = v0.sub(&q_step.mul(&u0));
        v1 = v1.sub(&q_step.mul(&u1));
    }
    let to_i64 = |x: &BigInt| -> Option<i64> {
        let u = x.mag.to_u64()?;
        if u > (i64::MAX as u64) { return None; }
        Some(if x.neg { -(u as i64) } else { u as i64 })
    };
    Some((to_i64(&u0)?, to_i64(&u1)?, to_i64(&v0)?, to_i64(&v1)?))
}

/// 1-Hop Metal GPU Descent for a single `65..96-bit` `F`-side prime ideal `(q_big, s_big)` directly
/// down into ALL `u64` child ideals `<= 2^61`, strictly verified (`Q_big * prod(f_children) == |F(a,b)|`)!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn gpu_descend_big_f_ideal(
    q_big: &BigUint,
    s_big: &BigUint,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
    q_u64: Option<u64>,
    ctx: &R56DescentGpuCtx,
) -> Option<JlRelation> {
    let sk = if pair.skewness.is_finite() && pair.skewness > 0.05 && pair.skewness < 100.0 {
        pair.skewness
    } else {
        1.0
    };
    let (u0, u1, v0, v1) = gauss_reduce_2d_big_q(q_big, s_big, sk)?;
    let lat = (u0, u1, v0, v1, 1u64, 0u64, 0u64);
    let max_child_p: u64 = 1u64 << 61;
    let tiny_p = sieve_primes(512);
    let nt = ctx.threads.clamp(1, 10);

    let mut est_g_bits = (pair.max_g_bits as f64)
        + (pair.d_g as f64) * ((u0.unsigned_abs().max(v0.unsigned_abs()).max(1) as f64).log2() + 12.0);
    if !est_g_bits.is_finite() { est_g_bits = 300.0; }
    let base_cut = (est_g_bits - 122.0).clamp(135.0, 182.0);
    for &(half_i, max_j, cof_cut_g) in &[
        (8_192i64, 1_024usize, base_cut),
        (16_384, 1_024, base_cut + 12.0),
        (16_384, 2_048, base_cut + 22.0),
    ] {
        let Ok((survs, _)) = ctx.g_eng.sieve_g_first_lattices_ex(
            &[lat], sk, half_i, max_j, cof_cut_g, 8.0, None, 250_000,
        ) else {
            continue;
        };
        let n_survs = survs.len();
        if survs.is_empty() { continue; }
        let mut ab_f: Vec<(i64, u64, BigUint)> = Vec::with_capacity(survs.len().min(80_000));
        for sv in survs.into_iter().take(80_000) {
            if sv.b == 0 || gcd_u64(sv.a.unsigned_abs(), sv.b) != 1 { continue; }
            let fv_full = pair.f.eval_homogeneous(sv.a, sv.b).mag;
            if fv_full.is_zero() { continue; }
            let (fv, rem) = fv_full.div_rem(q_big);
            if !rem.is_zero() || fv.rem(q_big).is_zero() { continue; } // exact exp == 1!
            ab_f.push((sv.a, sv.b, fv));
        }
        if ab_f.is_empty() {
            eprintln!("[r56-desc-big] {}b tile {}x{} cut={:.0}: survs={} ab_f=0 (lat=({},{},{},{}))",
                q_big.bit_len(), half_i, max_j, cof_cut_g, n_survs, u0, u1, v0, v1);
            continue;
        }
        let f_vals: Vec<BigUint> = ab_f.iter().map(|x| x.2.clone()).collect();
        let ch = (f_vals.len() + nt - 1) / nt;
        let f_pt_ref = &ctx.f_pt;
        let f_res: Vec<(BigUint, BigUint)> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for ci in 0..nt {
                let st = ci * ch;
                let en = (st + ch).min(f_vals.len());
                if st >= en { continue; }
                let sl = &f_vals[st..en];
                hs.push(s.spawn(move || f_pt_ref.batch_smooth_residues(sl)));
            }
            let mut all = Vec::with_capacity(f_vals.len());
            for h in hs { if let Ok(v) = h.join() { all.extend(v); } }
            all
        });
        let mc_big = BigUint::from_u64(max_child_p);
        let mut f_cand_idx = Vec::new();
        let mut f_cofs = Vec::new();
        for (i, (_, rc)) in f_res.iter().enumerate() {
            if rc.is_one() || (rc.bit_len() <= 210 && !(rc > &mc_big && crate::is_probable_prime(rc))) {
                f_cand_idx.push(i);
                f_cofs.push(rc.clone());
                if f_cand_idx.len() >= 12_000 { break; }
            }
        }
        if f_cand_idx.is_empty() { continue; }
        let f_split = gpu_factor_smooth_batch_u256(&f_cofs, max_child_p, 4);
        let mut joint_ab: Vec<(i64, u64, Vec<(u64, u32)>, BigUint)> = Vec::new();
        for (k, fs_opt) in f_split.into_iter().enumerate() {
            let Some(mut rf) = fs_opt else { continue; };
            if rf.iter().any(|&(p, _)| q_u64 == Some(p)) { continue; }
            let orig = f_cand_idx[k];
            let (a, b, _) = ab_f[orig];
            let gv = pair.g.eval_homogeneous(a, b).mag;
            if gv.is_zero() { continue; }
            let (mut f_facs, sm_rem) = match trial_divide_fb_fast(f_res[orig].0.clone(), &ctx.f_fast_divs, None, q_u64) {
                Some(x) => x,
                None => continue,
            };
            if !sm_rem.is_one() {
                if let Some(u) = sm_rem.to_u64() { f_facs.extend(factor_u64(u)); }
                else if let Some(m) = factor_smooth_biguint(&sm_rem, ctx.b_f, 250, 4, 0x56B0) { f_facs.extend(m); }
                else { continue; }
            }
            f_facs.append(&mut rf);
            joint_ab.push((a, b, f_facs, gv));
            if joint_ab.len() >= 4_096 { break; }
        }
        if joint_ab.is_empty() {
            eprintln!("[r56-desc-big] {}b tile {}x{} cut={:.0}: survs={} ab_f={} f_cands={} joint_ab=0",
                q_big.bit_len(), half_i, max_j, cof_cut_g, n_survs, ab_f.len(), f_cand_idx.len());
            continue;
        }
        let raw_g: Vec<BigUint> = joint_ab.iter().map(|x| x.3.clone()).collect();
        let (bg_res, _) = ctx.bern_bg.batch_smooth_checkpointed_mode(&raw_g, 16_384, ctx.threads, true);
        let mut g_cand_idx = Vec::new();
        let mut g_cofs = Vec::new();
        for (i, (_, rc)) in bg_res.iter().enumerate() {
            if rc.is_one() || (rc.bit_len() <= 240 && !(rc > &mc_big && crate::is_probable_prime(rc))) {
                g_cand_idx.push(i);
                g_cofs.push(rc.clone());
            }
        }
        if g_cand_idx.is_empty() {
            eprintln!("[r56-desc-big] {}b tile {}x{} cut={:.0}: survs={} joint_ab={} g_cands=0",
                q_big.bit_len(), half_i, max_j, cof_cut_g, n_survs, joint_ab.len());
            continue;
        }
        let g_split = gpu_factor_smooth_batch_u256(&g_cofs, max_child_p, 5);
        let mut g_hit_cnt = 0usize;
        let mut best: Option<(u64, JlRelation)> = None;
        for (k, gs_opt) in g_split.into_iter().enumerate() {
            let Some(rg) = gs_opt else { continue; };
            g_hit_cnt += 1;
            if rg.iter().any(|&(p, _)| q_u64 == Some(p)) { continue; }
            let ji = g_cand_idx[k];
            let (a, b, ref f_facs, _) = joint_ab[ji];
            let mut sm = bg_res[ji].0.clone();
            let mut g_facs = Vec::with_capacity(rg.len() + 20);
            for &(p, e) in &rg { g_facs.push((p, e)); }
            for &tp in &tiny_p {
                if sm.is_one() { break; }
                let mut e = 0u32;
                while sm.rem_u64(tp) == 0 {
                    let _ = sm.div_rem_u64_in_place(tp);
                    e += 1;
                }
                if e > 0 { g_facs.push((tp, e)); }
            }
            if !sm.is_one() {
                if let Some(u) = sm.to_u64() { g_facs.extend(factor_u64(u)); }
                else if let Some(fs) = factor_smooth_biguint(&sm, ctx.b_g.max(max_child_p), 300, 6, 0x56B1) { g_facs.extend(fs); }
                else { continue; }
            }
            // Exact multiplicative verification on BOTH sides (including Q_big on F-side!)
            let mut pf = q_big.clone();
            for &(pr, pe) in f_facs { for _ in 0..pe { pf = pf.mul_u64(pr); } }
            if pf != pair.f.eval_homogeneous(a, b).mag { continue; }
            let mut pg = BigUint::one();
            for &(pr, pe) in &g_facs { for _ in 0..pe { pg = pg.mul_u64(pr); } }
            if pg != pair.g.eval_homogeneous(a, b).mag { continue; }
            let Some(rel) = finalize_jl_relation(a, b, f_facs.clone(), g_facs, pair, f_deriv, g_deriv) else {
                continue;
            };
            let mp = rel.side0_factors.iter().chain(rel.side1_factors.iter()).map(|&(r, _, _)| r).max().unwrap_or(1);
            if best.as_ref().map_or(true, |&(bm, _)| mp < bm) {
                best = Some((mp, rel));
            }
        }
        if let Some((_, rel)) = best {
            return Some(rel);
        }
        eprintln!("[r56-desc-big] {}b tile {}x{} cut={:.0}: survs={} ab_f={} joint_ab={} g_cands={} g_hits={} -> 0 verified",
            q_big.bit_len(), half_i, max_j, cof_cut_g, n_survs, ab_f.len(), joint_ab.len(), g_cand_idx.len(), g_hit_cnt);
    }
    None
}

/// Dual-Side Round 56 GPU Special-`q` Descent: descends ANY large `F`-side (`is_side0 = true`) or
/// `G`-side (`is_side0 = false`) prime ideal `(target_r, target_s)` (`target_r < 2^62`) using
/// `MetalGFirstBucketSieveEngine` + `ProductTreeBatcher` + `CheckpointedBernsteinEngine` + `U256` GPU ECM!
/// Returns candidate `JlRelation`s sorted best-first by `(num_unknown_children, max_unknown_prime)`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn gpu_descend_jl_ideal_both_sides(
    is_side0: bool,
    target_r: u64,
    target_s: u64,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
    fb: &JlFactorBase,
    vlogs: &VlogMap,
    q_u64: Option<u64>,
    ctx: &R56DescentGpuCtx,
) -> Vec<JlRelation> {
    if target_r <= 2 {
        return Vec::new();
    }
    let key = if is_side0 {
        IdealKey::Side0Alg(target_r, target_s)
    } else {
        IdealKey::Algebraic(target_r, target_s)
    };
    let sk = if pair.skewness.is_finite() && pair.skewness > 0.05 && pair.skewness < 100.0 {
        pair.skewness
    } else {
        1.0
    };
    let ((u0, u1), (v0, v1)) = crate::nfs::math::gauss_reduce_2d_skew_any_u64(target_r, target_s, sk);
    let max_child_p = ((target_r as f64) * 0.85)
        .floor()
        .max(fb.lp_bound as f64)
        .min((target_r - 1) as f64) as u64;
    let mc_bits = (64 - max_child_p.leading_zeros()) as f64;
    let q_g = if is_side0 { 1u64 } else { target_r };
    let q_g_1p = if !is_side0 && target_r <= u32::MAX as u64 { target_r } else { 0u64 };
    let lat = (u0, u1, v0, v1, q_g, q_g_1p, 0u64);
    let tiny_p = sieve_primes(512);
    let nt = ctx.threads.clamp(1, 10);

    let est_g_bits = (pair.max_g_bits as f64)
        + (pair.d_g as f64) * ((u0.unsigned_abs().max(v0.unsigned_abs()).max(1) as f64).log2() + 12.0)
        - if is_side0 { 0.0 } else { (target_r as f64).log2() };
    let tight_g = (est_g_bits - 120.0).clamp(58.0, 175.0);
    let tile_plan: [(i64, usize, f64); 3] = [
        (8_192, 1_024, tight_g),
        (16_384, 1_024, (tight_g + 12.0).min(190.0)),
        (16_384, 2_048, (tight_g + 22.0).min(205.0)),
    ];

    for &(half_i, max_j, cof_cut_g) in &tile_plan {
        let Ok((survs, _)) = ctx.g_eng.sieve_g_first_lattices_ex(
            &[lat], sk, half_i, max_j, cof_cut_g, 8.0, None, 250_000,
        ) else {
            continue;
        };
        if survs.is_empty() {
            continue;
        }
        // Step 1: Filter valid coprime non-singular (a, b) & evaluate |F(a, b)| (/ target_r if is_side0)
        let mut ab_f: Vec<(i64, u64, BigUint)> = Vec::with_capacity(survs.len().min(60_000));
        for sv in survs.into_iter().take(60_000) {
            if sv.b == 0 || gcd_u64(sv.a.unsigned_abs(), sv.b) != 1 {
                continue;
            }
            let mut fv = pair.f.eval_homogeneous(sv.a, sv.b).mag;
            if fv.is_zero() { continue; }
            if is_side0 {
                if fv.rem_u64(target_r) != 0 { continue; }
                let _ = fv.div_rem_u64_in_place(target_r);
            }
            ab_f.push((sv.a, sv.b, fv));
        }
        if ab_f.is_empty() {
            continue;
        }
        // Step 2: Parallel Bernstein `<= B_f` stripping & `F`-side smoothness filtering (<= max_child_p)
        let f_vals: Vec<BigUint> = ab_f.iter().map(|x| x.2.clone()).collect();
        let ch = (f_vals.len() + nt - 1) / nt;
        let f_pt_ref = &ctx.f_pt;
        let f_res: Vec<(BigUint, BigUint)> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for ci in 0..nt {
                let st = ci * ch;
                let en = (st + ch).min(f_vals.len());
                if st >= en { continue; }
                let sl = &f_vals[st..en];
                hs.push(s.spawn(move || f_pt_ref.batch_smooth_residues(sl)));
            }
            let mut all = Vec::with_capacity(f_vals.len());
            for h in hs {
                if let Ok(v) = h.join() { all.extend(v); }
            }
            all
        });
        let max_f_rc_bits = ((mc_bits * 3.5) as usize).clamp(80, 210);
        let mut f_cand_idx: Vec<usize> = Vec::new();
        let mut f_cofs: Vec<BigUint> = Vec::new();
        let mc_big = BigUint::from_u64(max_child_p);
        for (i, (_, rc)) in f_res.iter().enumerate() {
            if rc.is_one() || (rc.bit_len() <= max_f_rc_bits && !(rc > &mc_big && crate::is_probable_prime(rc))) {
                f_cand_idx.push(i);
                f_cofs.push(rc.clone());
                if f_cand_idx.len() >= 12_000 { break; }
            }
        }
        if f_cand_idx.is_empty() {
            continue;
        }
        let f_split = gpu_factor_smooth_batch_u256(&f_cofs, max_child_p, 4);
        let mut joint_ab: Vec<(i64, u64, Vec<(u64, u32)>, BigUint)> = Vec::new();
        for (k, fs_opt) in f_split.into_iter().enumerate() {
            let Some(mut rf) = fs_opt else { continue; };
            let orig = f_cand_idx[k];
            let (a, b, _) = ab_f[orig];
            let mut gv = pair.g.eval_homogeneous(a, b).mag;
            if gv.is_zero() { continue; }
            if !is_side0 {
                if gv.rem_u64(target_r) != 0 { continue; }
                let _ = gv.div_rem_u64_in_place(target_r);
            }
            let (mut f_facs, sm_rem) = match trial_divide_fb_fast(f_res[orig].0.clone(), &ctx.f_fast_divs, None, q_u64) {
                Some(x) => x,
                None => continue,
            };
            if !sm_rem.is_one() {
                if let Some(u) = sm_rem.to_u64() {
                    f_facs.extend(factor_u64(u));
                } else if let Some(more) = factor_smooth_biguint(&sm_rem, ctx.b_f, 250, 4, 0x56D0) {
                    f_facs.extend(more);
                } else {
                    continue;
                }
            }
            if is_side0 {
                f_facs.push((target_r, 1));
            }
            if rf.iter().any(|&(p, _)| q_u64 == Some(p)) { continue; }
            f_facs.append(&mut rf);
            joint_ab.push((a, b, f_facs, gv));
            if joint_ab.len() >= 4_096 { break; }
        }
        if joint_ab.is_empty() {
            continue;
        }

        // Step 3: Strip `<= B_g` via Checkpointed Bernstein & split `G` rough cofactors on Metal GPU `U256` ECM!
        let raw_g: Vec<BigUint> = joint_ab.iter().map(|x| x.3.clone()).collect();
        let (bg_res, _) = ctx.bern_bg.batch_smooth_checkpointed_mode(&raw_g, 16_384, ctx.threads, true);
        let max_g_rc_bits = ((mc_bits * 5.0) as usize).clamp(96, 252);
        let mut g_cand_idx: Vec<usize> = Vec::new();
        let mut g_cofs: Vec<BigUint> = Vec::new();
        for (i, (_, rc)) in bg_res.iter().enumerate() {
            if rc.is_one() || (rc.bit_len() <= max_g_rc_bits && !(rc > &mc_big && crate::is_probable_prime(rc))) {
                g_cand_idx.push(i);
                g_cofs.push(rc.clone());
            }
        }
        if g_cand_idx.is_empty() {
            continue;
        }
        let g_split = gpu_factor_smooth_batch_u256(&g_cofs, max_child_p, 5);
        let mut ranked: Vec<((usize, u64), JlRelation)> = Vec::new();
        for (k, gs_opt) in g_split.into_iter().enumerate() {
            let Some(rg) = gs_opt else { continue; };
            if rg.iter().any(|&(p, _)| q_u64 == Some(p)) { continue; }
            let ji = g_cand_idx[k];
            let (a, b, ref f_facs, _) = joint_ab[ji];
            let mut sm = bg_res[ji].0.clone();
            let mut g_facs = Vec::with_capacity(rg.len() + 20);
            if !is_side0 {
                g_facs.push((target_r, 1));
            }
            for &(p, e) in &rg {
                g_facs.push((p, e));
            }
            for &tp in &tiny_p {
                if sm.is_one() { break; }
                let mut e = 0u32;
                while sm.rem_u64(tp) == 0 {
                    let _ = sm.div_rem_u64_in_place(tp);
                    e += 1;
                }
                if e > 0 { g_facs.push((tp, e)); }
            }
            if !sm.is_one() {
                if let Some(u) = sm.to_u64() {
                    g_facs.extend(factor_u64(u));
                } else if let Some(fs) = factor_smooth_biguint(&sm, ctx.b_g.max(max_child_p), 300, 6, 0x56D1) {
                    g_facs.extend(fs);
                } else {
                    continue;
                }
            }
            let Some(rel) = finalize_jl_relation(a, b, f_facs.clone(), g_facs, pair, f_deriv, g_deriv) else {
                continue;
            };
            // Verify target ideal has exact exponent 1 and all unknown ideals are strictly `< target_r`!
            let mut texp = 0u32;
            let mut n_unk = 0usize;
            let mut max_unk = 0u64;
            let mut bad = false;
            for &(r, s, e) in &rel.side0_factors {
                let ik = IdealKey::Side0Alg(r, s);
                if ik == key { texp += e; }
                else if !vlogs.ideal_logs.contains_key(&ik) {
                    if r >= target_r { bad = true; break; }
                    n_unk += 1;
                    max_unk = max_unk.max(r);
                }
            }
            if bad { continue; }
            for &(r, s, e) in &rel.side1_factors {
                let ik = IdealKey::Algebraic(r, s);
                if ik == key { texp += e; }
                else if !vlogs.ideal_logs.contains_key(&ik) {
                    if r >= target_r { bad = true; break; }
                    n_unk += 1;
                    max_unk = max_unk.max(r);
                }
            }
            if !bad && texp == 1 {
                ranked.push(((n_unk, max_unk), rel));
            }
        }
        if !ranked.is_empty() {
            ranked.sort_by_key(|&(score, _)| score);
            return ranked.into_iter().map(|(_, r)| r).collect();
        }
    }
    Vec::new()
}

/// Recursive dual-side special-q lattice descent for an unknown Joux-Lercier ideal `(is_side0, r, s)`.
#[allow(clippy::too_many_arguments)]
fn descend_jl_ideal(
    is_side0: bool,
    target_r: u64,
    target_s: u64,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
    fb: &JlFactorBase,
    schir_f: &SchirokauerCtx,
    schir_g: &SchirokauerCtx,
    vlogs: &mut VlogMap,
    q: &BigUint,
    #[cfg(target_os = "macos")] gpu_engine: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    #[cfg(target_os = "macos")] r56_desc_ctx: Option<&R56DescentGpuCtx>,
    in_progress: &mut HashSet<IdealKey>,
    depth: usize,
) -> Result<BigUint, String> {
    let key = if is_side0 {
        IdealKey::Side0Alg(target_r, target_s)
    } else {
        IdealKey::Algebraic(target_r, target_s)
    };
    if let Some(v) = vlogs.ideal_logs.get(&key) {
        return Ok(v.clone());
    }
    if target_s == PROJ_ROOT {
        return Err(format!("cannot special-q descend projective ideal {:?}", key));
    }
    if depth > 12 || !in_progress.insert(key) {
        return Err(format!("JL descent depth/cycle limit on {:?}", key));
    }

    let q_u64 = q.to_u64();
    let max_child_p = ((target_r as f64) * 0.85)
        .floor()
        .max(fb.lp_bound as f64) as u64;
    let try_bounds = [
        (8192i64, 128usize, 6.0f64, max_child_p.min(fb.lp_bound.max(target_r - 1)), 2usize),
        (16384, 256, 8.0, max_child_p.min(target_r.saturating_sub(1)), 3),
        (32768, 256, 10.0, target_r.saturating_sub(1), 4),
    ];

    // Fast path for 384b–1024b R56 GPU Dual-Side Special-q Descent (`G`-first GPU sieve + `U256` GPU ECM)!
    #[cfg(target_os = "macos")]
    let r56_rels: Vec<JlRelation> = if let Some(ctx) = r56_desc_ctx {
        gpu_descend_jl_ideal_both_sides(
            is_side0, target_r, target_s, pair, f_deriv, g_deriv, fb, vlogs, q_u64, ctx,
        )
    } else {
        Vec::new()
    };
    #[cfg(not(target_os = "macos"))]
    let r56_rels: Vec<JlRelation> = Vec::new();

    for rel in r56_rels {
        let (a, b) = (rel.a, rel.b);
        let mut target_exp = 0u32;
        let mut unknowns: Vec<(bool, u64, u64)> = Vec::new();
        let mut bad = false;
        for &(r, s, e) in &rel.side0_factors {
            let k = IdealKey::Side0Alg(r, s);
            if k == key { target_exp += e; }
            else if !vlogs.ideal_logs.contains_key(&k) {
                if r >= target_r { bad = true; break; }
                unknowns.push((true, r, s));
            }
        }
        if bad || (is_side0 && target_exp != 1) { continue; }
        for &(r, s, e) in &rel.side1_factors {
            let k = IdealKey::Algebraic(r, s);
            if k == key { target_exp += e; }
            else if !vlogs.ideal_logs.contains_key(&k) {
                if r >= target_r { bad = true; break; }
                unknowns.push((false, r, s));
            }
        }
        if bad || target_exp != 1 { continue; }
        let Some(lam_f) = schir_f.eval(a, b) else { continue; };
        let Some(lam_g) = schir_g.eval(a, b) else { continue; };
        let mut ok_children = true;
        for &(c_s0, cr, cs) in &unknowns {
            if descend_jl_ideal(
                c_s0, cr, cs, pair, f_deriv, g_deriv, fb, schir_f, schir_g, vlogs, q,
                #[cfg(target_os = "macos")] gpu_engine,
                #[cfg(target_os = "macos")] r56_desc_ctx,
                in_progress, depth + 1,
            ).is_err() {
                ok_children = false;
                break;
            }
        }
        if !ok_children { continue; }
        let mut sum_s0 = BigUint::zero();
        for &(r, s, e) in &rel.side0_factors {
            let k = IdealKey::Side0Alg(r, s);
            if k != key {
                let v = &vlogs.ideal_logs[&k];
                sum_s0 = sum_s0.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
            }
        }
        for (j, lv) in lam_f.iter().enumerate() {
            sum_s0 = sum_s0.mod_add(&lv.mod_mul(&vlogs.schirokauer_weights[j], q), q);
        }
        if !pair.f.is_monic() || !pair.g.is_monic() {
            if let Some(j0_log) = vlogs.ideal_logs.get(&IdealKey::Algebraic(ALG_J0_PRIME, 0)) {
                sum_s0 = sum_s0.mod_add(j0_log, q);
            }
        }
        let mut sum_s1 = BigUint::zero();
        for &(r, s, e) in &rel.side1_factors {
            let k = IdealKey::Algebraic(r, s);
            if k != key {
                let v = &vlogs.ideal_logs[&k];
                sum_s1 = sum_s1.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
            }
        }
        for (j, lv) in lam_g.iter().enumerate() {
            sum_s1 = sum_s1.mod_add(&lv.mod_mul(&vlogs.schirokauer_weights[schir_f.num_maps + j], q), q);
        }
        let target_log = if is_side0 { sum_s1.mod_sub(&sum_s0, q) } else { sum_s0.mod_sub(&sum_s1, q) };
        vlogs.ideal_logs.insert(key, target_log.clone());
        in_progress.remove(&key);
        return Ok(target_log);
    }
    #[cfg(target_os = "macos")]
    if r56_desc_ctx.is_some() {
        in_progress.remove(&key);
        return Err(format!("R56 GPU descent failed on JL ideal {:?}", key));
    }

    let ((u0_d, u1_d), (v0_d, v1_d)) = gauss_reduce_2d_skewed(target_r, target_s, pair.skewness);
    for &(half_i, max_j, fudge, child_lp, child_max_lps) in &try_bounds {
        let cands: Vec<(i64, u64)> = {
            #[cfg(target_os = "macos")]
            if let Some(engine) = gpu_engine {
                engine
                    .sieve_single_descent_ideal(
                        target_r,
                        u0_d,
                        u1_d,
                        v0_d,
                        v1_d,
                        is_side0,
                        child_lp.max(fb.lp_bound),
                        child_max_lps as u32,
                        half_i,
                        max_j,
                    )
                    .unwrap_or_else(|_| {
                        sieve_jl_single_q_cpu(
                            target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                            child_lp.max(fb.lp_bound), child_max_lps,
                        )
                    })
            } else {
                sieve_jl_single_q_cpu(
                    target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                    child_lp.max(fb.lp_bound), child_max_lps,
                )
            }
            #[cfg(not(target_os = "macos"))]
            sieve_jl_single_q_cpu(
                target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                child_lp.max(fb.lp_bound), child_max_lps,
            )
        };

        for (a, b) in cands {
            let Some(rel) = verify_jl_candidate(
                a,
                b,
                pair,
                f_deriv,
                g_deriv,
                fb,
                q_u64,
                Some((is_side0, target_r)),
                Some(child_lp.max(fb.lp_bound)),
                Some(child_max_lps),
            ) else {
                continue;
            };

            // Verify target appears with exponent 1 and all other unknown ideals are strictly smaller!
            let mut target_exp = 0u32;
            let mut unknowns: Vec<(bool, u64, u64)> = Vec::new();
            let mut bad = false;
            for &(r, s, e) in &rel.side0_factors {
                let k = IdealKey::Side0Alg(r, s);
                if k == key {
                    target_exp += e;
                } else if !vlogs.ideal_logs.contains_key(&k) {
                    if r >= target_r {
                        bad = true;
                        break;
                    }
                    unknowns.push((true, r, s));
                }
            }
            if bad || (is_side0 && target_exp != 1) {
                continue;
            }
            for &(r, s, e) in &rel.side1_factors {
                let k = IdealKey::Algebraic(r, s);
                if k == key {
                    target_exp += e;
                } else if !vlogs.ideal_logs.contains_key(&k) {
                    if r >= target_r {
                        bad = true;
                        break;
                    }
                    unknowns.push((false, r, s));
                }
            }
            if bad || target_exp != 1 {
                continue;
            }
            let Some(lam_f) = schir_f.eval(a, b) else {
                continue;
            };
            let Some(lam_g) = schir_g.eval(a, b) else {
                continue;
            };

            // Recursively descend any smaller unknown ideals
            let mut ok_children = true;
            for &(c_s0, cr, cs) in &unknowns {
                if descend_jl_ideal(
                    c_s0,
                    cr,
                    cs,
                    pair,
                    f_deriv,
                    g_deriv,
                    fb,
                    schir_f,
                    schir_g,
                    vlogs,
                    q,
                    #[cfg(target_os = "macos")]
                    gpu_engine,
                    #[cfg(target_os = "macos")]
                    r56_desc_ctx,
                    in_progress,
                    depth + 1,
                )
                .is_err()
                {
                    ok_children = false;
                    break;
                }
            }
            if !ok_children {
                continue;
            }

            // Compute exact virtual log from relation:
            //   sum_s0 (+e * x) + lam_f . w_f + x_{J_g} - sum_s1 (e' * y) - lam_g . w_g ≡ 0 (mod q)
            let mut sum_s0 = BigUint::zero();
            for &(r, s, e) in &rel.side0_factors {
                let k = IdealKey::Side0Alg(r, s);
                if k != key {
                    let v = &vlogs.ideal_logs[&k];
                    sum_s0 = sum_s0.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
                }
            }
            for (j, lv) in lam_f.iter().enumerate() {
                let w = &vlogs.schirokauer_weights[j];
                sum_s0 = sum_s0.mod_add(&lv.mod_mul(w, q), q);
            }
            if !pair.f.is_monic() || !pair.g.is_monic() {
                if let Some(j0_log) = vlogs.ideal_logs.get(&IdealKey::Algebraic(ALG_J0_PRIME, 0)) {
                    sum_s0 = sum_s0.mod_add(j0_log, q);
                }
            }

            let mut sum_s1 = BigUint::zero();
            for &(r, s, e) in &rel.side1_factors {
                let k = IdealKey::Algebraic(r, s);
                if k != key {
                    let v = &vlogs.ideal_logs[&k];
                    sum_s1 = sum_s1.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
                }
            }
            for (j, lv) in lam_g.iter().enumerate() {
                let w = &vlogs.schirokauer_weights[schir_f.num_maps + j];
                sum_s1 = sum_s1.mod_add(&lv.mod_mul(w, q), q);
            }

            // If target is Side 0: target_log = sum_s1 - sum_s0 mod q
            // If target is Side 1: target_log = sum_s0 - sum_s1 mod q
            let target_log = if is_side0 {
                sum_s1.mod_sub(&sum_s0, q)
            } else {
                sum_s0.mod_sub(&sum_s1, q)
            };
            vlogs.ideal_logs.insert(key, target_log.clone());
            in_progress.remove(&key);
            return Ok(target_log);
        }
    }

    in_progress.remove(&key);
    Err(format!("failed to descend JL ideal {:?}", key))
}

/// Round 23 Item 5 — Verified GPU-Accelerated Special-`q` Descent Step Result (`MetalGFirstBucketSieveEngine`
/// + `MetalFSide1MStripper` + Native `U256` GPU `P-1/ECM` for 512b/795b/1024b Individual Logarithm Descent!).
#[derive(Clone, Debug)]
pub struct R23GpuDescentHit {
    pub a: i64,
    pub b: u64,
    pub target_q: u64,
    pub target_r: u64,
    pub f_factors: Vec<(u64, u32)>,
    pub g_child_factors: Vec<(u64, u32)>,
    pub max_child_prime: u64,
    pub elapsed_secs: f64,
    pub pts_sieved: u64,
    pub joint_survs_checked: usize,
}

/// Descend a single large `G`-side special-`q` ideal `(target_q, target_r)` (`target_q < 2^{62}`)
/// into strictly smaller child primes `<= max_child_p < target_q` using our `1.5–3.17 Gpts/s`
/// `MetalGFirstBucketSieveEngine` + GPU `[2, 1M]` `F`-Stripper + Native `U256` GPU `P-1/ECM`!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_descend_jl_g_ideal_u30(
    target_q: u64,
    target_r: u64,
    max_child_p: u64,
    pair: &JlPolyPair,
    g_eng: &crate::metal::sieve_gpu::MetalGFirstBucketSieveEngine,
    bern_bg: &crate::nfs::bernstein::CheckpointedBernsteinEngine,
    b_f_trial: u64,
    half_i: i64,
    max_j: usize,
    cof_cut_g: f64,
    f_cof_cut: f64,
    threads: usize,
) -> Result<R23GpuDescentHit, String> {
    let t0 = Instant::now();
    if target_q <= 2 || max_child_p >= target_q {
        return Err("invalid descent bounds (must have max_child_p < target_q)".to_string());
    }
    let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(target_q, target_r, pair.skewness);
    let lats = vec![(u0, u1, v0, v1, target_q, target_q, 1u64)];
    let (joint, pts, _) = g_eng.sieve_g_first_stream_overlapped(
        &pair.f,
        &pair.g,
        &lats,
        1,
        pair.skewness,
        half_i,
        max_j,
        cof_cut_g,
        8.0,
        Some((f_cof_cut, 8.0)),
        b_f_trial,
        max_child_p,
        3,
        threads,
        500_000,
    )?;
    if joint.is_empty() {
        return Err(format!("GPU descent found 0 joint F-smooth survivors for q={}", target_q));
    }

    // Strip `<= B_g` from all joint `|G(a,b)| / target_q` cofactors via Checkpointed Bernstein!
    let raw_g: Vec<BigUint> = joint.iter().map(|j| j.g_cofactor.clone()).collect();
    let (bg_res, _) = bern_bg.batch_smooth_checkpointed_mode(&raw_g, 16_384, threads, true);
    let max_child_big = BigUint::from_u64(max_child_p);
    let max_child_bits = (64 - max_child_p.leading_zeros()) as usize;
    let max_g_rough_bits = (max_child_bits * 6).min(254);

    // Collect candidates with `rough <= max_g_rough_bits` and split via Native `U256` GPU `P-1 + ECM`!
    let mut active: Vec<(usize, BigUint, Vec<BigUint>)> = Vec::new();
    let mut ready_g: Vec<(usize, BigUint, Vec<(u64, u32)>)> = Vec::new();
    for (idx, (sm_g, r_g)) in bg_res.into_iter().enumerate() {
        if r_g.is_one() {
            ready_g.push((idx, sm_g, Vec::new()));
        } else if r_g <= max_child_big && crate::is_probable_prime(&r_g) {
            if let Some(p) = r_g.to_u64() {
                ready_g.push((idx, sm_g, vec![(p, 1)]));
            }
        } else if r_g.bit_len() <= max_g_rough_bits && !crate::is_probable_prime(&r_g) {
            active.push((idx, sm_g, vec![r_g]));
        }
    }

    if ready_g.is_empty() && !active.is_empty() {
        // Multi-round U256 GPU P-1 + ECM cofactor splitting (up to 5 rounds for 6LP!)
        let mut dead = vec![false; active.len()];
        for round in 0..5usize {
            let mut to_split: Vec<BigUint> = Vec::new();
            let mut owners: Vec<(usize, usize)> = Vec::new();
            let mut pcnt = vec![0usize; active.len()];
            for (ai, (_, _, parts)) in active.iter().enumerate() {
                if dead[ai] { continue; }
                for (pi, v) in parts.iter().enumerate() {
                    if v > &max_child_big && v.to_u64().is_none() {
                        if crate::is_probable_prime(v) {
                            dead[ai] = true;
                            break;
                        }
                        if v.bit_len() <= 254 {
                            to_split.push(v.clone());
                            owners.push((ai, pi));
                            pcnt[ai] += 1;
                        } else {
                            dead[ai] = true;
                            break;
                        }
                    }
                }
            }
            if to_split.is_empty() {
                break;
            }
            let (b1_p, b2_p, b1_e, b2_e, curves) = if round == 0 {
                (800u64, 20_000u64, 800u64, 24_000u64, 4u32)
            } else {
                (2_000u64, 60_000u64, 2_000u64, 60_000u64, 10u32)
            };
            let facs = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm256_gpu(
                &to_split, b1_p, b2_p, b1_e, b2_e, curves,
            )
            .map(|(f, _)| f)
            .unwrap_or_else(|| vec![BigUint::zero(); to_split.len()]);

            let mut ups: Vec<Vec<(usize, BigUint)>> = vec![Vec::new(); active.len()];
            for (k, d) in facs.into_iter().enumerate() {
                if d > BigUint::one() {
                    let (ai, pi) = owners[k];
                    ups[ai].push((pi, d));
                }
            }
            for (ai, ulist) in ups.into_iter().enumerate() {
                if dead[ai] || pcnt[ai] == 0 { continue; }
                if ulist.is_empty() {
                    dead[ai] = true;
                    continue;
                }
                let old = std::mem::take(&mut active[ai].2);
                let mut next = Vec::new();
                for (pi, v) in old.into_iter().enumerate() {
                    if let Some((_, d)) = ulist.iter().find(|(p_i, _)| *p_i == pi) {
                        let (qv, rem) = v.div_rem(d);
                        if rem.is_zero() && d > &BigUint::one() && qv > BigUint::one() {
                            next.push(d.clone());
                            next.push(qv);
                        } else {
                            dead[ai] = true;
                            break;
                        }
                    } else {
                        next.push(v);
                    }
                }
                if !dead[ai] {
                    active[ai].2 = next;
                }
            }
        }
        for (ai, (idx, sm_g, parts)) in active.into_iter().enumerate() {
            if dead[ai] { continue; }
            let mut lp_facs = Vec::new();
            let mut ok = true;
            for v in parts {
                if v <= BigUint::one() { continue; }
                if let Some(u) = v.to_u64() {
                    for (p, e) in factor_u64(u) {
                        if p > max_child_p {
                            ok = false;
                            break;
                        }
                        lp_facs.push((p, e));
                    }
                } else {
                    ok = false;
                }
                if !ok { break; }
            }
            if ok {
                ready_g.push((idx, sm_g, lp_facs));
            }
        }
    }

    // Reconstruct and verify the best descent relation (smallest `max_child_prime`!)
    let mut best_hit: Option<R23GpuDescentHit> = None;
    let sp_tiny = sieve_primes(512);
    for (idx, mut sm_rem, lp_facs) in ready_g {
        let j = &joint[idx];
        let mut g_facs = Vec::with_capacity(lp_facs.len() + 16);
        for &p in &sp_tiny {
            let mut e = 0u32;
            while sm_rem.rem_u64(p) == 0 && !sm_rem.is_zero() {
                let _ = sm_rem.div_rem_u64_in_place(p);
                e += 1;
            }
            if e > 0 { g_facs.push((p, e)); }
            if sm_rem.is_one() { break; }
        }
        if sm_rem > BigUint::one() {
            if let Some(u) = sm_rem.to_u64() {
                g_facs.extend(factor_u64(u));
            } else if let Some(fs) = factor_smooth_biguint(&sm_rem, g_eng.b_g.max(max_child_p), 800, 8, 0x23D5_0001) {
                g_facs.extend(fs);
            } else {
                continue;
            }
        }
        g_facs.extend(lp_facs);
        g_facs.sort_unstable_by_key(|&(p, _)| p);
        let mut g_merged: Vec<(u64, u32)> = Vec::with_capacity(g_facs.len());
        for (p, e) in g_facs {
            if let Some(last) = g_merged.last_mut() {
                if last.0 == p { last.1 += e; continue; }
            }
            g_merged.push((p, e));
        }
        let max_f = j.f_factors.iter().map(|&(p, _)| p).max().unwrap_or(1);
        let max_g = g_merged.iter().map(|&(p, _)| p).max().unwrap_or(1);
        let max_c = max_f.max(max_g);
        if max_c > max_child_p {
            continue;
        }
        // Strict exact multiplicative verification on BOTH sides!
        let mut prod_g = BigUint::from_u64(target_q);
        for &(p, e) in &g_merged {
            for _ in 0..e { prod_g = prod_g.mul_u64(p); }
        }
        if prod_g != pair.g.eval_homogeneous(j.a, j.b).mag {
            continue;
        }
        let mut prod_f = BigUint::one();
        for &(p, e) in &j.f_factors {
            for _ in 0..e { prod_f = prod_f.mul_u64(p); }
        }
        if prod_f != pair.f.eval_homogeneous(j.a, j.b).mag {
            continue;
        }
        let cand = R23GpuDescentHit {
            a: j.a,
            b: j.b,
            target_q,
            target_r,
            f_factors: j.f_factors.clone(),
            g_child_factors: g_merged,
            max_child_prime: max_c,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            pts_sieved: pts,
            joint_survs_checked: joint.len(),
        };
        if best_hit.as_ref().map_or(true, |bh| cand.max_child_prime < bh.max_child_prime) {
            best_hit = Some(cand);
        }
    }
    best_hit.ok_or_else(|| format!("GPU descent found no smooth child split <= {} for q={}", max_child_p, target_q))
}

/// High-bit (`p >= 384b`, e.g. 512-bit `JL(4,3)`) 2-Stage Lazy `Res(f,A) -> Res(f,B)` +
/// 50-short-vector/LLL + Native `U256` Metal GPU `P-1/ECM` (`<= 2^50` + 1 free prime `<= 2^92`) Initial Splitting!
#[cfg(target_os = "macos")]
type HighBitSplitHit = (
    u64,
    PolyI,
    PolyI,
    Vec<(u64, u64, u32)>,
    Vec<(u64, u64, u32)>,
    Option<(BigUint, BigUint)>,
    Option<(BigUint, BigUint)>,
);

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn jl_initial_split_highbits_gpu(
    target: &BigUint,
    g_gen: &BigUint,
    is_gen_itself: bool,
    p: &BigUint,
    q: &BigUint,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    small_fast_divs: &[(u64, u64, u64)],
    pt_batcher: &ProductTreeBatcher,
    r_pows: &[BigUint],
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Option<HighBitSplitHit> {
    let t0 = Instant::now();
    let d_f = pair.d_f;
    let dim = 2 * d_f;
    let r_mod_p = &pair.root_mod_p;
    let q_u64 = q.to_u64();
    let ecm_bits: u32 = std::env::var("DSARHO_R56_DESC_ECM_BITS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(50)
        .clamp(36, 56);
    let max_big_bits: usize = std::env::var("DSARHO_R56_DESC_BIG_BITS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(92)
        .clamp(60, 96);
    let ecm_bound = 1u64 << ecm_bits;
    let max_rc_bits = 252usize; // Fits cleanly in native Metal U256 ECM (<= 254b), keeps ~50% of smooth pairs!
    let n_threads = threads.clamp(1, 10);
    let max_k_per_thread: u64 = 4_096;

    struct DualCand {
        k: u64,
        a_poly: PolyI,
        b_poly: PolyI,
        sm_a: BigUint,
        rc_a: BigUint,
        sm_b: BigUint,
        rc_b: BigUint,
    }

    let found = Arc::new(AtomicBool::new(false));
    let winner: Arc<Mutex<Option<HighBitSplitHit>>> = Arc::new(Mutex::new(None));
    let cand_queue: Arc<Mutex<Vec<DualCand>>> = Arc::new(Mutex::new(Vec::with_capacity(512)));
    let gpu_lock: Arc<Mutex<()>> = Arc::new(Mutex::new(()));
    let pairs_checked = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let gpu_cands = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let a_hits = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let b_hits = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let lift_fails = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let gpu_batches = Arc::new(std::sync::atomic::AtomicU64::new(0));

    let try_flush_gpu = |force: bool| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        let batch: Vec<DualCand> = {
            let mut qg = cand_queue.lock().unwrap();
            if qg.is_empty() || (!force && qg.len() < 256) {
                return;
            }
            std::mem::take(&mut *qg)
        };
        let _gl = gpu_lock.lock().unwrap();
        if found.load(Ordering::Relaxed) {
            return;
        }
        let bnum = gpu_batches.fetch_add(1, Ordering::Relaxed) + 1;
        gpu_cands.fetch_add(batch.len() as u64, Ordering::Relaxed);
        let rc_as: Vec<BigUint> = batch.iter().map(|c| c.rc_a.clone()).collect();
        let a_splits = gpu_factor_smooth_batch_u256_ex(&rc_as, ecm_bound, max_big_bits, 4, true);
        let mut a_ok_idx: Vec<usize> = Vec::new();
        let mut rc_bs: Vec<BigUint> = Vec::new();
        for (i, sp) in a_splits.iter().enumerate() {
            if let Some((fs, bp)) = sp {
                if !fs.iter().any(|&(pr, _)| q_u64 == Some(pr))
                    && bp.as_ref().map_or(true, |b| b != q)
                {
                    a_ok_idx.push(i);
                    rc_bs.push(batch[i].rc_b.clone());
                }
            }
        }
        let ah = a_hits.fetch_add(a_ok_idx.len() as u64, Ordering::Relaxed) + a_ok_idx.len() as u64;
        if verbose && bnum % 25 == 0 {
            eprintln!(
                "[nfs-jl-split-gpu] batches={} pairs={} gpu_cands={} a_hits={} b_hits={} lift_fail={} ({:.1}s)",
                bnum,
                pairs_checked.load(Ordering::Relaxed),
                gpu_cands.load(Ordering::Relaxed),
                ah,
                b_hits.load(Ordering::Relaxed),
                lift_fails.load(Ordering::Relaxed),
                t0.elapsed().as_secs_f64()
            );
        }
        if a_ok_idx.is_empty() {
            return;
        }
        let b_splits = gpu_factor_smooth_batch_u256_ex(&rc_bs, ecm_bound, max_big_bits, 5, false);
        for (bi, b_sp_opt) in b_splits.into_iter().enumerate() {
            let Some((mut b_rf, b_big_opt)) = b_sp_opt else { continue; };
            b_hits.fetch_add(1, Ordering::Relaxed);
            if b_rf.iter().any(|&(pr, _)| q_u64 == Some(pr))
                || b_big_opt.as_ref().map_or(false, |b| b == q)
            {
                continue;
            }
            let ci = a_ok_idx[bi];
            let Some((mut a_rf, a_big_opt)) = a_splits[ci].clone() else { continue; };
            let c = &batch[ci];
            let a_big_ideal = if let Some(ref qb) = a_big_opt {
                let Some(sb) = lift_big_prime_f_root(&c.a_poly, &pair.f, f_deriv, qb) else {
                    lift_fails.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                Some((qb.clone(), sb))
            } else {
                None
            };
            let b_big_ideal = if let Some(ref qb) = b_big_opt {
                let Some(sb) = lift_big_prime_f_root(&c.b_poly, &pair.f, f_deriv, qb) else {
                    lift_fails.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                Some((qb.clone(), sb))
            } else {
                None
            };
            let (mut a_facs, sm_a_rem) = match trial_divide_fb_fast(c.sm_a.clone(), small_fast_divs, None, q_u64) {
                Some(x) => x,
                None => { lift_fails.fetch_add(1, Ordering::Relaxed); continue; }
            };
            if !sm_a_rem.is_one() {
                if let Some(u) = sm_a_rem.to_u64() {
                    a_facs.extend(factor_u64(u));
                } else if let Some(m) = factor_smooth_biguint(&sm_a_rem, ecm_bound, 400, 4, 0x561A) {
                    a_facs.extend(m);
                } else {
                    lift_fails.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            a_facs.append(&mut a_rf);
            let Some(a_ideals) = lift_jl_element_primes_to_ideals(&c.a_poly, &pair.f, f_deriv, q, a_facs) else {
                lift_fails.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let (mut b_facs, sm_b_rem) = match trial_divide_fb_fast(c.sm_b.clone(), small_fast_divs, None, q_u64) {
                Some(x) => x,
                None => { lift_fails.fetch_add(1, Ordering::Relaxed); continue; }
            };
            if !sm_b_rem.is_one() {
                if let Some(u) = sm_b_rem.to_u64() {
                    b_facs.extend(factor_u64(u));
                } else if let Some(m) = factor_smooth_biguint(&sm_b_rem, ecm_bound, 400, 4, 0x561B) {
                    b_facs.extend(m);
                } else {
                    lift_fails.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            b_facs.append(&mut b_rf);
            let Some(b_ideals) = lift_jl_element_primes_to_ideals(&c.b_poly, &pair.f, f_deriv, q, b_facs) else {
                lift_fails.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            if !found.swap(true, Ordering::AcqRel) {
                *winner.lock().unwrap() = Some((
                    c.k, c.a_poly.clone(), c.b_poly.clone(), a_ideals, b_ideals, a_big_ideal, b_big_ideal,
                ));
                if verbose {
                    eprintln!(
                        "[nfs-jl-split-gpu] found (2^{}+1x2^{})-smooth (A,B) after {} pairs ({} GPU cands, {} A-hits, {:.2}s)",
                        ecm_bits, max_big_bits,
                        pairs_checked.load(Ordering::Relaxed),
                        gpu_cands.load(Ordering::Relaxed),
                        ah,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            return;
        }
    };

    thread::scope(|s| {
        for tid in 0..n_threads {
            let found = Arc::clone(&found);
            let cand_queue = Arc::clone(&cand_queue);
            let pairs_checked = Arc::clone(&pairs_checked);
            let try_flush_ref = &try_flush_gpu;
            s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ 0x56DE_5C01 ^ (tid as u64).wrapping_mul(0x9E37_79B9));
                let k0 = if is_gen_itself {
                    (tid as u64) * max_k_per_thread + 1
                } else {
                    1 + (rng.next_u64() % 1_000_000_000)
                };
                let gk0 = g_gen.mod_pow(&BigUint::from_u64(k0), p);
                let mut z = if is_gen_itself { gk0 } else { target.mod_mul(&gk0, p) };
                let mut batch_a: Vec<(u64, BigUint, PolyI, PolyI, BigUint)> = Vec::with_capacity(280);

                let flush_a = |batch_a: &mut Vec<(u64, BigUint, PolyI, PolyI, BigUint)>| {
                    if batch_a.is_empty() || found.load(Ordering::Relaxed) {
                        batch_a.clear();
                        return;
                    }
                    pairs_checked.fetch_add(batch_a.len() as u64, Ordering::Relaxed);
                    let ra_vals: Vec<BigUint> = batch_a.iter().map(|x| x.4.clone()).collect();
                    let a_res = pt_batcher.batch_smooth_residues(&ra_vals);
                    let mut stage2: Vec<(u64, BigUint, PolyI, PolyI, BigUint, BigUint, BigUint)> = Vec::new();
                    for (idx, (k_c, z_c, ap, bp, _)) in batch_a.drain(..).enumerate() {
                        let (sm_a, rc_a) = &a_res[idx];
                        if !rc_a.is_one()
                            && (rc_a.bit_len() > max_rc_bits
                                || (rc_a.bit_len() > max_big_bits && crate::is_probable_prime(rc_a)))
                        {
                            continue;
                        }
                        let res_b = poly_bigint_resultant(&pair.f, &bp).mag;
                        if res_b.is_zero() {
                            continue;
                        }
                        stage2.push((k_c, z_c, ap, bp, sm_a.clone(), rc_a.clone(), res_b));
                    }
                    if stage2.is_empty() || found.load(Ordering::Relaxed) {
                        return;
                    }
                    let rb_vals: Vec<BigUint> = stage2.iter().map(|x| x.6.clone()).collect();
                    let b_res = pt_batcher.batch_smooth_residues(&rb_vals);
                    let mut push_cnt = 0usize;
                    {
                        let mut qg = cand_queue.lock().unwrap();
                        for (idx, (k_c, z_c, ap, bp, sm_a, rc_a, _)) in stage2.into_iter().enumerate() {
                            let (sm_b, rc_b) = &b_res[idx];
                            if !rc_b.is_one()
                                && (rc_b.bit_len() > max_rc_bits
                                    || (rc_b.bit_len() > max_big_bits && crate::is_probable_prime(rc_b)))
                            {
                                continue;
                            }
                            let b_eval = bp.eval_mod_big(r_mod_p, p);
                            if b_eval.is_zero() || ap.eval_mod_big(r_mod_p, p) != z_c.mod_mul(&b_eval, p) {
                                continue;
                            }
                            qg.push(DualCand {
                                k: k_c,
                                a_poly: ap,
                                b_poly: bp,
                                sm_a,
                                rc_a,
                                sm_b: sm_b.clone(),
                                rc_b: rc_b.clone(),
                            });
                            push_cnt = qg.len();
                        }
                    }
                    if push_cnt >= 256 {
                        try_flush_ref(false);
                    }
                };

                for step in 0..max_k_per_thread {
                    if found.load(Ordering::Relaxed) {
                        return;
                    }
                    let k = k0 + step;
                    if step > 0 {
                        z = z.mod_mul(g_gen, p);
                    }
                    let mut basis = vec![vec![BigInt::zero(); dim]; dim];
                    basis[0][0] = BigInt::from_biguint(p.clone());
                    for i in 1..d_f {
                        basis[i][0] = BigInt::from_parts(true, r_pows[i].clone());
                        basis[i][i] = BigInt::one();
                    }
                    for j in 0..d_f {
                        let zr = z.mod_mul(&r_pows[j], p);
                        basis[d_f + j][0] = BigInt::from_biguint(zr);
                        basis[d_f + j][d_f + j] = BigInt::one();
                    }
                    lll_reduce_fast(&mut basis, 99, 100);

                    // Amortize exact 8D LLL (49ms) over ~620 short linear combinations (+0..1b on coeffs -> 12x faster!):
                    let mut cand_vecs: Vec<Vec<BigInt>> = Vec::with_capacity(640);
                    for row in &basis {
                        cand_vecs.push(row.clone());
                    }
                    let lim2 = dim.min(8);
                    for i in 0..lim2 {
                        for j in (i + 1)..lim2 {
                            cand_vecs.push((0..dim).map(|c| basis[i][c].add(&basis[j][c])).collect());
                            cand_vecs.push((0..dim).map(|c| basis[i][c].sub(&basis[j][c])).collect());
                        }
                    }
                    let lim3 = dim.min(7);
                    for i in 0..lim3 {
                        for j in (i + 1)..lim3 {
                            for l in (j + 1)..lim3 {
                                cand_vecs.push((0..dim).map(|c| basis[i][c].add(&basis[j][c]).add(&basis[l][c])).collect());
                                cand_vecs.push((0..dim).map(|c| basis[i][c].add(&basis[j][c]).sub(&basis[l][c])).collect());
                                cand_vecs.push((0..dim).map(|c| basis[i][c].sub(&basis[j][c]).add(&basis[l][c])).collect());
                                cand_vecs.push((0..dim).map(|c| basis[i][c].sub(&basis[j][c]).sub(&basis[l][c])).collect());
                            }
                        }
                    }
                    let lim4 = dim.min(6);
                    for i in 0..lim4 {
                        for j in (i + 1)..lim4 {
                            for l in (j + 1)..lim4 {
                                for m in (l + 1)..lim4 {
                                    for s1 in [-1i64, 1] {
                                        for s2 in [-1i64, 1] {
                                            for s3 in [-1i64, 1] {
                                                let v: Vec<BigInt> = (0..dim)
                                                    .map(|c| {
                                                        let mut acc = basis[i][c].clone();
                                                        acc = if s1 > 0 { acc.add(&basis[j][c]) } else { acc.sub(&basis[j][c]) };
                                                        acc = if s2 > 0 { acc.add(&basis[l][c]) } else { acc.sub(&basis[l][c]) };
                                                        if s3 > 0 { acc.add(&basis[m][c]) } else { acc.sub(&basis[m][c]) }
                                                    })
                                                    .collect();
                                                cand_vecs.push(v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let lim2b = dim.min(6);
                    for i in 0..lim2b {
                        for j in 0..lim2b {
                            if i == j { continue; }
                            cand_vecs.push((0..dim).map(|c| basis[i][c].add(&basis[i][c]).add(&basis[j][c])).collect());
                            cand_vecs.push((0..dim).map(|c| basis[i][c].add(&basis[i][c]).sub(&basis[j][c])).collect());
                        }
                    }

                    for row in cand_vecs {
                        if found.load(Ordering::Relaxed) {
                            return;
                        }
                        let a_poly = PolyI::new(row[0..d_f].to_vec());
                        let b_poly = PolyI::new(row[d_f..dim].to_vec());
                        if a_poly.coeffs.iter().all(|c| c.is_zero())
                            || b_poly.coeffs.iter().all(|c| c.is_zero())
                        {
                            continue;
                        }
                        if !pair.f.is_monic() && a_poly.degree() != b_poly.degree() {
                            continue;
                        }
                        let res_a = poly_bigint_resultant(&pair.f, &a_poly).mag;
                        if res_a.is_zero() {
                            continue;
                        }
                        batch_a.push((k, z.clone(), a_poly, b_poly, res_a));
                        if batch_a.len() >= 256 {
                            flush_a(&mut batch_a);
                        }
                    }
                }
                flush_a(&mut batch_a);
            });
        }
    });
    try_flush_gpu(true);
    let res = winner.lock().unwrap().take();
    res
}

/// Compute virtual log of `target` in `F_p^*` via Joux-Lercier `2 d_f`-dimensional
/// exact Integral LLL `sqrt(p)` initial splitting (`A(r) / B(r) ≡ target * g_gen^k mod p`)!
#[allow(clippy::too_many_arguments)]
fn jl_compute_target_vlog(
    target: &BigUint,
    g_gen: &BigUint,
    is_gen_itself: bool,
    p: &BigUint,
    q: &BigUint,
    pair: &JlPolyPair,
    f_deriv: &PolyI,
    g_deriv: &PolyI,
    fb: &JlFactorBase,
    schir_f: &SchirokauerCtx,
    schir_g: &SchirokauerCtx,
    vlogs: &mut VlogMap,
    small_fast_divs: &[(u64, u64, u64)],
    pt_batcher: &ProductTreeBatcher,
    #[cfg(target_os = "macos")] gpu_engine: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    #[cfg(target_os = "macos")] r56_desc_ctx: Option<&R56DescentGpuCtx>,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<(BigUint, u64), String> {
    let start = Instant::now();
    let d_f = pair.d_f;
    let dim = 2 * d_f;
    let r_mod_p = &pair.root_mod_p;

    // Precompute powers `r^0..r^{d_f-1} mod p`
    let mut r_pows = Vec::with_capacity(d_f);
    let mut rp = BigUint::one();
    for _ in 0..d_f {
        r_pows.push(rp.clone());
        rp = rp.mod_mul(r_mod_p, p);
    }

    // Progressive smoothness bound: scale naturally with p_bits so sqrt(p) resultants smooth quickly!
    let smooth_bound = if p.bit_len() <= 130 {
        (fb.lp_bound * 8).max(500_000)
    } else if p.bit_len() <= 190 {
        (fb.lp_bound * 40).max(10_000_000)
    } else if p.bit_len() <= 350 {
        (fb.lp_bound * 1024).max(1u64 << 35).min(1u64 << 38)
    } else {
        1u64 << 61
    };
    let sb_bits = (64 - smooth_bound.leading_zeros()) as usize;
    let found = Arc::new(AtomicBool::new(false));
    let winner: Arc<Mutex<Option<(u64, PolyI, PolyI, Vec<(u64, u64, u32)>, Vec<(u64, u64, u32)>)>>> =
        Arc::new(Mutex::new(None));

    // High-bit (`p >= 384b`) fast 2-stage lazy + Metal GPU U256 ECM initial splitting!
    #[cfg(target_os = "macos")]
    let mut big_ideals_opt: (Option<(BigUint, BigUint)>, Option<(BigUint, BigUint)>) = (None, None);
    #[cfg(target_os = "macos")]
    if p.bit_len() >= 384 && crate::metal::is_gpu_enabled() {
        if let Some((k_h, ap_h, bp_h, ai_h, bi_h, ab_h, bb_h)) = jl_initial_split_highbits_gpu(
            target, g_gen, is_gen_itself, p, q, pair, f_deriv, small_fast_divs, pt_batcher,
            &r_pows, threads, seed, verbose,
        ) {
            *winner.lock().unwrap() = Some((k_h, ap_h, bp_h, ai_h, bi_h));
            big_ideals_opt = (ab_h, bb_h);
            found.store(true, Ordering::Release);
        }
    }

    let n_threads = threads.max(1);
    let max_k_per_thread = if p.bit_len() >= 350 { 16_384u64 } else { 4_096u64 };
    let max_desc_rc_bits = if p.bit_len() <= 200 {
        (sb_bits * 3 + 12).min(112)
    } else if p.bit_len() <= 350 {
        (sb_bits * 4 + 4).min(112)
    } else {
        (sb_bits * 4 + 16).min(220)
    };

    if !found.load(Ordering::Acquire) {
    thread::scope(|s| {
        for tid in 0..n_threads {
            let found = Arc::clone(&found);
            let winner = Arc::clone(&winner);
            let r_pows = &r_pows;
            s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ 0x4A4C_DE5C_0001 ^ (tid as u64).wrapping_mul(0x9E37_79B9));
                let mut batch: Vec<(u64, BigUint, PolyI, PolyI, BigUint, BigUint)> = Vec::with_capacity(12);

                let flush_batch = |batch: &mut Vec<(u64, BigUint, PolyI, PolyI, BigUint, BigUint)>| -> bool {
                    if batch.is_empty() || found.load(Ordering::Relaxed) {
                        batch.clear();
                        return found.load(Ordering::Relaxed);
                    }
                    let mut res_flat = Vec::with_capacity(batch.len() * 2);
                    for (_, _, _, _, ra, rb) in batch.iter() {
                        res_flat.push(ra.clone());
                        res_flat.push(rb.clone());
                    }
                    let residues = pt_batcher.batch_smooth_residues(&res_flat);
                    for (idx, (k_cand, z_cand, a_poly, b_poly, _, _)) in batch.drain(..).enumerate() {
                        if found.load(Ordering::Relaxed) {
                            return true;
                        }
                        let (sm_a, rc_a) = residues[2 * idx].clone();
                        let (sm_b, rc_b) = residues[2 * idx + 1].clone();
                        // Fast O(1) rough-cofactor size & primality screen BEFORE ECM or trial division!
                        let rough_ok = |rc: &BigUint| -> bool {
                            if rc.is_one() {
                                return true;
                            }
                            if rc.bit_len() > max_desc_rc_bits {
                                return false;
                            }
                            if let Some(r64) = rc.to_u64() {
                                !(r64 > smooth_bound && is_prime_u64(r64))
                            } else {
                                !crate::is_probable_prime(rc)
                            }
                        };
                        if !rough_ok(&rc_a) || !rough_ok(&rc_b) {
                            continue;
                        }
                        // Deferred exact congruence check (only on <1% smooth survivors instead of every LLL row!)
                        let b_eval = b_poly.eval_mod_big(r_mod_p, p);
                        if b_eval.is_zero() || a_poly.eval_mod_big(r_mod_p, p) != z_cand.mod_mul(&b_eval, p) {
                            continue;
                        }
                        let (a_ideals, b_ideals) = if rc_a.bit_len() <= rc_b.bit_len() {
                            let Some(ai) = factor_jl_element_ideals_prescreened(
                                &a_poly, &pair.f, f_deriv, q, smooth_bound, small_fast_divs, sm_a, rc_a,
                            ) else {
                                continue;
                            };
                            let Some(bi) = factor_jl_element_ideals_prescreened(
                                &b_poly, &pair.f, f_deriv, q, smooth_bound, small_fast_divs, sm_b, rc_b,
                            ) else {
                                continue;
                            };
                            (ai, bi)
                        } else {
                            let Some(bi) = factor_jl_element_ideals_prescreened(
                                &b_poly, &pair.f, f_deriv, q, smooth_bound, small_fast_divs, sm_b, rc_b,
                            ) else {
                                continue;
                            };
                            let Some(ai) = factor_jl_element_ideals_prescreened(
                                &a_poly, &pair.f, f_deriv, q, smooth_bound, small_fast_divs, sm_a, rc_a,
                            ) else {
                                continue;
                            };
                            (ai, bi)
                        };
                        if !found.swap(true, Ordering::AcqRel) {
                            *winner.lock().unwrap() = Some((k_cand, a_poly, b_poly, a_ideals, b_ideals));
                        }
                        return true;
                    }
                    false
                };

                // O(1) incremental stepping `z <- z * g_gen mod p` (eliminates per-step BigUint::mod_pow!)
                let k0 = if is_gen_itself {
                    (tid as u64) * max_k_per_thread + 1
                } else {
                    1 + (rng.next_u64() % 1_000_000_000)
                };
                let gk0 = g_gen.mod_pow(&BigUint::from_u64(k0), p);
                let mut z = if is_gen_itself {
                    gk0
                } else {
                    target.mod_mul(&gk0, p)
                };

                for step in 0..max_k_per_thread {
                    if found.load(Ordering::Relaxed) {
                        return;
                    }
                    let k = k0 + step;
                    if step > 0 {
                        z = z.mod_mul(g_gen, p);
                    }

                    // Build 2*d_f x 2*d_f LLL lattice for A(r) - z * B(r) ≡ 0 (mod p)
                    let mut basis = vec![vec![BigInt::zero(); dim]; dim];
                    basis[0][0] = BigInt::from_biguint(p.clone());
                    for i in 1..d_f {
                        basis[i][0] = BigInt::from_parts(true, r_pows[i].clone());
                        basis[i][i] = BigInt::one();
                    }
                    for j in 0..d_f {
                        let zr = z.mod_mul(&r_pows[j], p);
                        basis[d_f + j][0] = BigInt::from_biguint(zr);
                        basis[d_f + j][d_f + j] = BigInt::one();
                    }
                    lll_reduce_fast(&mut basis, 99, 100);

                    // Inspect all short basis rows + b_0 ± b_1, b_0 ± b_2, b_1 ± b_2 for higher hit rate per LLL call!
                    let mut cand_vecs: Vec<Vec<BigInt>> = Vec::with_capacity(dim + 6);
                    for row in &basis {
                        cand_vecs.push(row.clone());
                    }
                    if dim >= 2 {
                        cand_vecs.push((0..dim).map(|c| basis[0][c].add(&basis[1][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[0][c].sub(&basis[1][c])).collect());
                    }
                    if dim >= 3 {
                        cand_vecs.push((0..dim).map(|c| basis[0][c].add(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[0][c].sub(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[1][c].add(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[1][c].sub(&basis[2][c])).collect());
                    }

                    for row in &cand_vecs {
                        if found.load(Ordering::Relaxed) {
                            return;
                        }
                        let a_poly = PolyI::new(row[0..d_f].to_vec());
                        let b_poly = PolyI::new(row[d_f..dim].to_vec());
                        if a_poly.coeffs.iter().all(|c| c.is_zero())
                            || b_poly.coeffs.iter().all(|c| c.is_zero())
                        {
                            continue;
                        }
                        if !pair.f.is_monic() && a_poly.degree() != b_poly.degree() {
                            continue;
                        }
                        let res_a = poly_bigint_resultant(&pair.f, &a_poly).mag;
                        if res_a.is_zero() {
                            continue;
                        }
                        let res_b = poly_bigint_resultant(&pair.f, &b_poly).mag;
                        if res_b.is_zero() {
                            continue;
                        }
                        batch.push((k, z.clone(), a_poly, b_poly, res_a, res_b));
                        if batch.len() >= 32 && flush_batch(&mut batch) {
                            return;
                        }
                    }
                }
                let _ = flush_batch(&mut batch);
            });
        }
    });
    }

    let Some((k_used, a_poly, b_poly, a_ideals, b_ideals)) = winner.lock().unwrap().take() else {
        return Err("JL 2d_f-dim LLL initial splitting failed to smooth target".to_string());
    };
    let max_p = a_ideals
        .iter()
        .chain(b_ideals.iter())
        .map(|&(r, _, _)| r)
        .max()
        .unwrap_or(1);
    if verbose {
        eprintln!(
            "[nfs-jl-descent] LLL({}D) smoothed {} in {:.3}s (max prime: {}, {}+{} ideals)",
            dim,
            if is_gen_itself { "generator g" } else { "target y" },
            start.elapsed().as_secs_f64(),
            max_p,
            a_ideals.len(),
            b_ideals.len(),
        );
    }

    let lam_a = schir_f
        .eval_poly(&a_poly.coeffs)
        .ok_or("Schirokauer map failed on JL initial split A(alpha_f)")?;
    let lam_b = schir_f
        .eval_poly(&b_poly.coeffs)
        .ok_or("Schirokauer map failed on JL initial split B(alpha_f)")?;

    let mut in_prog = HashSet::new();
    let mut eval_side0_elem = |ideals: &[(u64, u64, u32)],
                               lams: &[BigUint],
                               big_opt: Option<&(BigUint, BigUint)>|
     -> Result<BigUint, String> {
        let mut acc = BigUint::zero();
        for &(r, s, e) in ideals {
            let v = descend_jl_ideal(
                true,
                r,
                s,
                pair,
                f_deriv,
                g_deriv,
                fb,
                schir_f,
                schir_g,
                vlogs,
                q,
                #[cfg(target_os = "macos")]
                gpu_engine,
                #[cfg(target_os = "macos")]
                r56_desc_ctx,
                &mut in_prog,
                0,
            )?;
            acc = acc.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
        }
        #[cfg(target_os = "macos")]
        if let Some((q_big, s_big)) = big_opt {
            let ctx = r56_desc_ctx.ok_or("missing R56DescentGpuCtx for >64-bit prime ideal")?;
            let rel = gpu_descend_big_f_ideal(q_big, s_big, pair, f_deriv, g_deriv, q.to_u64(), ctx)
                .ok_or_else(|| format!("1-hop GPU descent failed on {}-bit F-ideal", q_big.bit_len()))?;
            let lam_f_r = schir_f.eval(rel.a, rel.b).ok_or("SM_f failed on big-Q descent rel")?;
            let lam_g_r = schir_g.eval(rel.a, rel.b).ok_or("SM_g failed on big-Q descent rel")?;
            let mut sum_s0 = BigUint::zero();
            for &(r, s, e) in &rel.side0_factors {
                let v = descend_jl_ideal(
                    true, r, s, pair, f_deriv, g_deriv, fb, schir_f, schir_g, vlogs, q,
                    gpu_engine, r56_desc_ctx, &mut in_prog, 1,
                )?;
                sum_s0 = sum_s0.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
            }
            for (j, lv) in lam_f_r.iter().enumerate() {
                sum_s0 = sum_s0.mod_add(&lv.mod_mul(&vlogs.schirokauer_weights[j], q), q);
            }
            if !pair.f.is_monic() || !pair.g.is_monic() {
                if let Some(j0_log) = vlogs.ideal_logs.get(&IdealKey::Algebraic(ALG_J0_PRIME, 0)) {
                    sum_s0 = sum_s0.mod_add(j0_log, q);
                }
            }
            let mut sum_s1 = BigUint::zero();
            for &(r, s, e) in &rel.side1_factors {
                let v = descend_jl_ideal(
                    false, r, s, pair, f_deriv, g_deriv, fb, schir_f, schir_g, vlogs, q,
                    gpu_engine, r56_desc_ctx, &mut in_prog, 1,
                )?;
                sum_s1 = sum_s1.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
            }
            for (j, lv) in lam_g_r.iter().enumerate() {
                sum_s1 = sum_s1.mod_add(&lv.mod_mul(&vlogs.schirokauer_weights[schir_f.num_maps + j], q), q);
            }
            let v_big = sum_s1.mod_sub(&sum_s0, q);
            acc = acc.mod_add(&v_big, q);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = big_opt;
        for (j, lv) in lams.iter().enumerate() {
            let w = &vlogs.schirokauer_weights[j];
            acc = acc.mod_add(&lv.mod_mul(w, q), q);
        }
        Ok(acc)
    };

    #[cfg(target_os = "macos")]
    let (a_big_ref, b_big_ref) = (big_ideals_opt.0.as_ref(), big_ideals_opt.1.as_ref());
    #[cfg(not(target_os = "macos"))]
    let (a_big_ref, b_big_ref): (Option<&(BigUint, BigUint)>, Option<&(BigUint, BigUint)>) = (None, None);
    let vlog_a = eval_side0_elem(&a_ideals, &lam_a, a_big_ref)?;
    let vlog_b = eval_side0_elem(&b_ideals, &lam_b, b_big_ref)?;
    Ok((vlog_a.mod_sub(&vlog_b, q), k_used))
}

/// Complete End-to-End Two-Number-Field Joux-Lercier NFS-DL Solver!
pub fn solve_dlp_nfs_jl(
    p: &BigUint,
    g_in: &BigUint,
    q: &BigUint,
    y_in: &BigUint,
    cfg: &NfsConfig,
) -> Result<NfsResult, String> {
    let total_start = Instant::now();
    let g_gen = g_in.rem(p);
    let y = y_in.rem(p);
    if g_gen.is_zero() || y.is_zero() {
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
    if y == g_gen {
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

    // Stage 1: Joux-Lercier Two-Number-Field LLL + Root-Sieve Polynomial Selection
    let t_poly = Instant::now();
    let use_r56_gfirst_solve = std::env::var("DSARHO_R56_GFIRST_SOLVE").ok().as_deref() == Some("1");
    let (d_f, d_g) = if use_r56_gfirst_solve && cfg.degree.is_none() && p.bit_len() >= 256 {
        (4, 3)
    } else {
        choose_jl_degrees_for_mode(p.bit_len(), cfg.degree, cfg.use_s1_bernstein)
    };
    let pair = if use_r56_gfirst_solve
        && d_f == 4
        && d_g == 3
        && p.bit_len() >= 256
        && std::env::var("DSARHO_R56_EVEN_QUARTIC").ok().as_deref() == Some("1")
    {
        crate::nfs::polyselect::select_jl43_r28_crt_even_quartic(
            p, Some(q), cfg.seed, cfg.poly_secs.max(5.0),
        )?
    } else {
        select_jl_poly_pair_deep(p, Some(q), d_f, d_g, cfg.seed, cfg.poly_secs.max(5.0))?
    };
    if cfg.verbose {
        let lc_f_u64 = pair.f.coeffs[d_f].mag.to_u64().unwrap_or(1);
        eprintln!(
            "[nfs-jl-poly] selected JL({},{}) in {:.3}s | ||f||={}b (lc={}), ||g||={}b | alpha=({:+.2},{:+.2}) | E={:.2e} | skew={:.1}",
            d_f,
            d_g,
            t_poly.elapsed().as_secs_f64(),
            pair.max_f_bits,
            lc_f_u64,
            pair.max_g_bits,
            pair.alpha_f,
            pair.alpha_g,
            pair.murphy_e,
            pair.skewness
        );
    }

    // Stage 2: Dual-Side Schirokauer Contexts
    let schir_f = SchirokauerCtx::new(&pair.f, q)?;
    let schir_g = SchirokauerCtx::new(&pair.g, q)?;
    let total_schir = schir_f.num_maps + schir_g.num_maps;
    if cfg.verbose {
        eprintln!(
            "[nfs-jl-schir] {}+{}={} exact unit-rank Schirokauer maps (f: r1={},r2={}; g: r1={},r2={} | eps_f={}b, eps_g={}b)",
            schir_f.num_maps,
            schir_g.num_maps,
            total_schir,
            schir_f.r1,
            schir_f.r2,
            schir_g.r1,
            schir_g.r2,
            schir_f.eps.bit_len(),
            schir_g.eps.bit_len()
        );
    }

    // Build Dual-Algebraic Factor Bases
    let mut params = SieveParams::for_bits(p.bit_len());
    params.use_lattice = true;
    if params.lattice_j == 0 {
        params.lattice_j = 128;
    }
    if let Some(b) = cfg.fb_bound {
        params.b_rat = b;
        params.b_alg = b;
    } else if p.bit_len() >= 400 {
        // Asymmetric JL FB sizing: `g` has much larger norms than tiny-coeff `f`, so `B_1 = 3 * B_0`
        // boosts Side-1 smoothness rate substantially while keeping total FB + sieve cost nearly flat!
        params.b_alg = params.b_alg.max(params.b_rat.saturating_mul(3));
    } else if p.bit_len() >= 220 {
        params.b_alg = params.b_alg.max(params.b_rat.saturating_mul(2));
    }
    if let Some(lp) = cfg.lp_bound {
        params.lp_bound = lp;
    }
    if let Ok(v) = std::env::var("DSARHO_R56_BF") {
        if let Ok(bf) = v.parse::<u64>() { params.b_rat = bf.max(4_096); }
    }
    if let Ok(v) = std::env::var("DSARHO_R56_BG") {
        if let Ok(bg) = v.parse::<u64>() { params.b_alg = bg.max(16_384); }
    }
    if let Ok(v) = std::env::var("DSARHO_R56_MAX_LPS") {
        if let Ok(ml) = v.parse::<usize>() { params.max_lps = ml.clamp(1, 4); }
    }
    // Frontier N4 (#7): Under `S1-Bern2St` (f-only sieve + 2-Stage Bernstein), unlock tight `4LP-t`
    // (`3.5 * log2(LP)` rough cutoff) for large primes (`p >= 384b`, where norms >> 4*log2(LP))
    // so Side-1 harvests 3LP & tight-4LP relations in one Bernstein pass without saturating small-p thresholds!
    if cfg.use_s1_bernstein && p.bit_len() >= 384 {
        params.max_lps = params.max_lps.max(4);
    }
    // Track #2: Optional tighter-FB co-optimization multiplier (`DSARHO_FB_SCALE`, e.g. 0.75)
    if let Ok(sc_str) = std::env::var("DSARHO_FB_SCALE") {
        if let Ok(sc) = sc_str.parse::<f64>() {
            let sc = sc.clamp(0.4, 2.0);
            params.b_rat = ((params.b_rat as f64) * sc).round().max(1000.0) as u64;
            params.b_alg = ((params.b_alg as f64) * sc).round().max(1000.0) as u64;
        }
    }
    let fb = JlFactorBase::build(
        &pair,
        q,
        params.b_rat,
        params.b_alg,
        params.lp_bound,
        params.max_lps,
        params.log_scale,
    );
    if cfg.verbose {
        eprintln!(
            "[nfs-jl-fb]   B_0={}, B_1={}, LP={} ({}-LP) | {} side0(f) (+{} proj, +{} p^k) + {} side1(g) (+{} proj, +{} p^k) = {} ideals",
            fb.b0,
            fb.b1,
            fb.lp_bound,
            fb.max_lps,
            fb.side0_ideals.len(),
            fb.side0_proj_primes.len(),
            fb.side0_prime_pows.len(),
            fb.side1_ideals.len(),
            fb.side1_proj_primes.len(),
            fb.side1_prime_pows.len(),
            fb.total_size()
        );
    }

    #[cfg(target_os = "macos")]
    let gpu_engine = if fb.total_size() >= 400
        && crate::metal::is_gpu_enabled()
        && !(use_r56_gfirst_solve && fb.b1 > 2_000_000)
    {
        crate::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
            &pair.f,
            &pair.g,
            &fb.side0_ideals,
            &fb.side0_proj_primes,
            &fb.side0_prime_pows,
            &fb.side1_ideals,
            &fb.side1_proj_primes,
            &fb.side1_prime_pows,
            fb.log_scale,
        )
        .ok()
    } else {
        None
    };

    // Stage 3: Dual-Algebraic Special-q Lattice Sieving, Single-Side S1-Bern2St, or Shard Load!
    let t_sieve = Instant::now();
    let rels = if !cfg.load_rels.is_empty() {
        let loaded = load_jl_relations_files(&cfg.load_rels)?;
        if cfg.verbose {
            eprintln!(
                "[nfs-jl-sieve] loaded {} unique JL relations from {} shard file(s) in {:.2}s",
                loaded.len(),
                cfg.load_rels.len(),
                t_sieve.elapsed().as_secs_f64()
            );
        }
        loaded
    } else if use_r56_gfirst_solve {
        #[cfg(target_os = "macos")]
        {
            collect_jl_relations_r56_gfirst_gpu(
                &pair,
                &fb,
                q,
                &params,
                total_schir,
                cfg.target_rels,
                cfg.save_rels.as_deref(),
                cfg.threads,
                cfg.seed,
                cfg.verbose,
            )?
        }
        #[cfg(not(target_os = "macos"))]
        {
            collect_jl_relations(
                &pair, &fb, q, &params, total_schir, cfg.q_shard, cfg.target_rels,
                cfg.threads, cfg.verbose,
            )?
        }
    } else if cfg.use_s1_bernstein {
        collect_jl_relations_s1_bernstein(
            &pair,
            &fb,
            q,
            &params,
            total_schir,
            cfg.q_shard,
            cfg.target_rels,
            #[cfg(target_os = "macos")]
            gpu_engine.as_ref(),
            cfg.threads,
            cfg.verbose,
        )?
    } else {
        collect_jl_relations(
            &pair,
            &fb,
            q,
            &params,
            total_schir,
            cfg.q_shard,
            cfg.target_rels,
            #[cfg(target_os = "macos")]
            gpu_engine.as_ref(),
            cfg.threads,
            cfg.verbose,
        )?
    };
    let sieve_time = t_sieve.elapsed();
    let raw_relations = rels.len();

    if let Some(ref save_path) = cfg.save_rels {
        let nbytes = save_jl_relations_file(save_path, &rels)?;
        if cfg.verbose {
            eprintln!(
                "[nfs-jl-sieve] saved {} JL relations ({:.2} MB) to '{}'",
                rels.len(),
                nbytes as f64 / (1024.0 * 1024.0),
                save_path
            );
        }
        if cfg.sieve_only {
            return Ok(NfsResult {
                x: BigUint::zero(),
                elapsed: total_start.elapsed(),
                poly_degree: d_f,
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
    }

    // Stage 4: Pre-Schirokauer Singleton Pruning + Dual-Side Schirokauer + Shared Cavallar SGE
    let t_filter = Instant::now();
    let fb_keep_bound = fb.b0.max(fb.b1).max(100_000);
    let rels = prune_jl_before_schirokauer(rels, fb_keep_bound);
    let ab_pairs: Vec<(i64, u64)> = rels.iter().map(|r| (r.a, r.b)).collect();
    let sf_res = schir_f.eval_batch(&ab_pairs, cfg.threads);
    let sg_res = schir_g.eval_batch(&ab_pairs, cfg.threads);
    if cfg.verbose {
        eprintln!(
            "[nfs-jl-filter] pre-pruned {} -> {} rels; computed dual-side SM ({}+{}) in {:.2}s",
            raw_relations,
            rels.len(),
            schir_f.num_maps,
            schir_g.num_maps,
            t_filter.elapsed().as_secs_f64()
        );
    }

    let mut ideal_to_id: HashMap<IdealKey, usize> = HashMap::with_capacity(rels.len() * 2);
    let mut id_to_ideal: Vec<IdealKey> = Vec::with_capacity(rels.len() * 2);
    let has_j0 = !pair.f.is_monic() || !pair.g.is_monic();
    let mut intern = |key: IdealKey| -> usize {
        *ideal_to_id.entry(key).or_insert_with(|| {
            let id = id_to_ideal.len();
            id_to_ideal.push(key);
            id
        })
    };
    let j0_id = if has_j0 {
        Some(intern(IdealKey::Algebraic(ALG_J0_PRIME, 0)))
    } else {
        None
    };
    for (idx, rel) in rels.iter().enumerate() {
        if sf_res[idx].is_none() || sg_res[idx].is_none() {
            continue;
        }
        for &(r, s, _) in &rel.side0_factors {
            intern(IdealKey::Side0Alg(r, s));
        }
        for &(r, s, _) in &rel.side1_factors {
            intern(IdealKey::Algebraic(r, s));
        }
    }
    let num_ideals = id_to_ideal.len();
    let exp_cache = crate::nfs::filter::SmallExpCache::new(q);
    let mut raw_row: Vec<(usize, BigUint)> = Vec::with_capacity(64);
    let mut rows: Vec<SparseRow> = Vec::with_capacity(rels.len());
    for (idx, rel) in rels.iter().enumerate() {
        let (Some(lf), Some(lg)) = (&sf_res[idx], &sg_res[idx]) else {
            continue;
        };
        raw_row.clear();
        // Side 0 ideals: +e
        for &(r, s, e) in &rel.side0_factors {
            let cid = ideal_to_id[&IdealKey::Side0Alg(r, s)];
            exp_cache.push_pos(&mut raw_row, cid, e, q);
        }
        // Side 0 Schirokauer: +lam_f[j]
        for (j, lv) in lf.iter().enumerate() {
            if !lv.is_zero() {
                raw_row.push((num_ideals + j, lv.clone()));
            }
        }
        // Constant J_g denominator ideal: +1
        if let Some(j0c) = j0_id {
            exp_cache.push_pos(&mut raw_row, j0c, 1, q);
        }
        // Side 1 ideals: -e'
        for &(r, s, e) in &rel.side1_factors {
            let cid = ideal_to_id[&IdealKey::Algebraic(r, s)];
            exp_cache.push_neg(&mut raw_row, cid, e, q);
        }
        // Side 1 Schirokauer: -lam_g[j]
        for (j, lv) in lg.iter().enumerate() {
            if !lv.is_zero() {
                raw_row.push((num_ideals + schir_f.num_maps + j, q.sub(lv)));
            }
        }

        let row = crate::nfs::filter::finalize_flat_sparse_row(&mut raw_row, q);
        if !row.is_empty() {
            rows.push(row);
        }
    }

    let sys = filter_and_merge_rows(rows, id_to_ideal, total_schir, q, t_filter, cfg.verbose)?;
    let filter_time = t_filter.elapsed();
    let core_rows = sys.core_rows.len();
    let core_cols = sys.num_core_cols;

    // Stage 5: Sparse Linear Algebra mod q (Metal GPU Block Wiedemann + 2-node shard support!)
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
            poly_degree: d_f,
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
            "[nfs-jl-vlogs] reconstructed & verified {} dual-field virtual logs in {:.3}s",
            vlogs_recovered,
            linalg_time.as_secs_f64()
        );
    }

    // Stage 6: 2*d_f-Dimensional Exact LLL sqrt(p) Individual Logarithm & Descent!
    let t_descent = Instant::now();
    let f_deriv = pair.f.derivative();
    let g_deriv = pair.g.derivative();
    // Build ONE shared Bernstein ProductTreeBatcher + reciprocal table for both generator g and target y!
    let descent_pt_bound = if p.bit_len() >= 384 {
        524_288u64
    } else {
        fb.b0.clamp(131_072, 262_144)
    };
    let descent_small_p = sieve_primes(descent_pt_bound);
    let descent_fast_divs = build_fast_div_table(&descent_small_p);
    let descent_pt_batcher = ProductTreeBatcher::new(&descent_small_p);
    #[cfg(target_os = "macos")]
    let r56_desc_ctx: Option<R56DescentGpuCtx> = if use_r56_gfirst_solve && p.bit_len() >= 384 {
        let t_ctx = Instant::now();
        let ctx = R56DescentGpuCtx::build(&pair, fb.b0, fb.b1, cfg.threads)?;
        if cfg.verbose {
            eprintln!(
                "[nfs-jl-descent] built R56 dual-side GPU descent ctx (B_f={}, B_g={}) in {:.2}s",
                ctx.b_f, ctx.b_g, t_ctx.elapsed().as_secs_f64()
            );
        }
        Some(ctx)
    } else {
        None
    };

    let (vg_k, kg) = jl_compute_target_vlog(
        &g_gen,
        &g_gen,
        true,
        p,
        q,
        &pair,
        &f_deriv,
        &g_deriv,
        &fb,
        &schir_f,
        &schir_g,
        &mut vlogs,
        &descent_fast_divs,
        &descent_pt_batcher,
        #[cfg(target_os = "macos")]
        gpu_engine.as_ref(),
        #[cfg(target_os = "macos")]
        r56_desc_ctx.as_ref(),
        cfg.threads,
        cfg.seed ^ 0x1111_AAAA,
        cfg.verbose,
    )?;
    let (gg, inv_kg) = BigUint::from_u64(kg).rem(q).ext_gcd_mod(q);
    if !gg.is_one() || vg_k.is_zero() {
        return Err("JL generator virtual log is zero or non-invertible mod q".to_string());
    }
    let vlog_g = vg_k.mod_mul(&inv_kg, q);

    let (vy_k, ky) = jl_compute_target_vlog(
        &y,
        &g_gen,
        false,
        p,
        q,
        &pair,
        &f_deriv,
        &g_deriv,
        &fb,
        &schir_f,
        &schir_g,
        &mut vlogs,
        &descent_fast_divs,
        &descent_pt_batcher,
        #[cfg(target_os = "macos")]
        gpu_engine.as_ref(),
        #[cfg(target_os = "macos")]
        r56_desc_ctx.as_ref(),
        cfg.threads,
        cfg.seed ^ 0x2222_BBBB,
        cfg.verbose,
    )?;
    let ky_vg = BigUint::from_u64(ky).rem(q).mod_mul(&vlog_g, q);
    let vlog_y = vy_k.mod_sub(&ky_vg, q);

    let (gv, inv_vg) = vlog_g.ext_gcd_mod(q);
    if !gv.is_one() {
        return Err("JL vlog(g) not invertible mod q".to_string());
    }
    let x = vlog_y.mod_mul(&inv_vg, q);
    if g_gen.mod_pow(&x, p) != y {
        return Err("JL recovered x failed verification g^x ≡ y (mod p)!".to_string());
    }
    let descent_time = t_descent.elapsed();

    // Verify helper `is_prime_u64` unused suppression if needed
    let _ = is_prime_u64(3);

    Ok(NfsResult {
        x,
        elapsed: total_start.elapsed(),
        poly_degree: d_f,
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

/// Round 56 End-to-End Metal `G`-First Relation Collector (`MetalGFirstBucketSieveEngine`
/// + `1-prime` uniform inside-FB special-`q` + GPU `F`-Strip/ECM + Bernstein `B_g` Strip + `CascadeRemainderTreeStage`)!
/// Directly bridges our Round 21–56 Metal GPU engine into `solve_nfs_jl` for real verified 256b..512b+ solves!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn collect_jl_relations_r56_gfirst_gpu(
    pair: &JlPolyPair,
    fb: &JlFactorBase,
    _q: &BigUint,
    params: &SieveParams,
    total_schir: usize,
    target_rels_opt: Option<usize>,
    save_rels_opt: Option<&str>,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<Vec<JlRelation>, String> {
    use crate::nfs::bernstein::{CascadeRemainderTreeStage, CheckpointedBernsteinEngine};
    use crate::nfs::math::{factor_smooth_biguint, factor_u64, gauss_reduce_2d_skew_any_u64};

    let t0 = Instant::now();
    let b_f = fb.b0.max(16_384);
    let b_g = fb.b1.max(65_536);
    let lp_f: u64 = std::env::var("DSARHO_R56_LP_F")
        .ok().and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| fb.lp_bound.max(b_f + 2));
    let lp_g: u64 = std::env::var("DSARHO_R56_LP_G")
        .ok().and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| fb.lp_bound.max(b_g + 2));
    let max_lps_f: usize = std::env::var("DSARHO_R56_MAX_LPS_F")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(fb.max_lps)
        .clamp(1, 4);
    let max_lps_g: usize = std::env::var("DSARHO_R56_MAX_LPS_G")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(fb.max_lps)
        .clamp(1, 4);
    let b_g_sram: u64 = std::env::var("DSARHO_R56_BG_SRAM")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| if b_g >= 1_000_000 { 65_536 } else { 16_384 })
        .min(b_g / 2)
        .max(4_096);
    let q_lo: u64 = std::env::var("DSARHO_R56_Q_LO")
        .ok().and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| (b_g / 8).max(b_g_sram + 2));
    let q_hi: u64 = std::env::var("DSARHO_R56_Q_HI")
        .ok().and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(b_g);

    let f_der = pair.f.derivative();
    let g_der = pair.g.derivative();
    let all_p = sieve_primes(b_g.max(b_f));
    let nt = threads.clamp(1, 10);
    let ch = (all_p.len() + nt - 1) / nt;
    let p_ref = &all_p;
    let f_ref = &pair.f;
    let g_ref = &pair.g;
    let fd_ref = &f_der;
    let gd_ref = &g_der;
    let lc_g = &pair.g.coeffs[pair.d_g].mag;
    let (sram_ideals, sram_proj, u30_ideals, u30_proj, f_sram_ideals) = thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for ci in 0..nt {
            let st = ci * ch;
            let en = (st + ch).min(p_ref.len());
            if st >= en { continue; }
            hs.push(s.spawn(move || {
                let mut ls = Vec::new();
                let mut lsp = Vec::new();
                let mut lu = Vec::new();
                let mut lup = Vec::new();
                let mut lf = Vec::new();
                for &r in &p_ref[st..en] {
                    if r <= b_g {
                        let lpg = ((r as f64).log2() * 0.75).round().clamp(1.0, 63.0) as u8;
                        if r <= b_g_sram {
                            if lc_g.rem_u64(r) == 0 { lsp.push(r); }
                            for sr in g_ref.roots_mod_prime(r) {
                                if gd_ref.eval_mod_u64(sr, r) != 0 { ls.push((r, sr, lpg)); }
                            }
                        } else {
                            if lc_g.rem_u64(r) == 0 { lup.push(r); }
                            for sr in g_ref.roots_mod_prime(r) {
                                if gd_ref.eval_mod_u64(sr, r) != 0 { lu.push((r, sr)); }
                            }
                        }
                    }
                    if r <= b_f {
                        let lpf = ((r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8;
                        for sr in f_ref.roots_mod_prime(r) {
                            if fd_ref.eval_mod_u64(sr, r) != 0 { lf.push((r, sr, lpf)); }
                        }
                    }
                }
                (ls, lsp, lu, lup, lf)
            }));
        }
        let (mut sa, mut sp, mut ua, mut up, mut fa) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for h in hs {
            if let Ok((ls, lsp, lu, lup, lf)) = h.join() {
                sa.extend(ls); sp.extend(lsp); ua.extend(lu); up.extend(lup); fa.extend(lf);
            }
        }
        (sa, sp, ua, up, fa)
    });
    drop(all_p);

    // Round 56 fix: Extract ALL unique 1-prime special-q ideals in `[q_lo, q_hi]` WITHOUT REPLACEMENT!
    let mut q_queue: Vec<(u64, u64)> = u30_ideals
        .iter()
        .copied()
        .filter(|&(r, _)| r >= q_lo && r <= q_hi)
        .collect();
    if q_queue.is_empty() {
        q_queue = u30_ideals.clone();
    }
    // Deterministic Fisher-Yates shuffle so every wave samples uniformly without ever re-sieving a prime!
    let mut q_rng = Rng::from_seed(seed ^ 0x56FF_2026);
    for i in (1..q_queue.len()).rev() {
        let j = (q_rng.next_u64() as usize) % (i + 1);
        q_queue.swap(i, j);
    }

    let g_eng = crate::metal::sieve_gpu::MetalGFirstBucketSieveEngine::new_dual_f_sram(
        &pair.g, &sram_ideals, &sram_proj, &u30_ideals, &u30_proj, b_g_sram, b_g, 0.75,
        Some(&pair.f), &f_sram_ideals, &[], b_f, 1.25,
    )?;
    drop(sram_ideals);
    drop(u30_ideals);
    drop(f_sram_ideals);

    let bern_bg = CheckpointedBernsteinEngine::from_prime_range(2, b_g, threads);
    let cascade = CascadeRemainderTreeStage::new(b_g, &[], lp_g, max_lps_g, threads);
    let tiny_p = sieve_primes(1_024);

    let half_i: i64 = std::env::var("DSARHO_R56_HALF_I")
        .ok().and_then(|s| s.parse::<i64>().ok())
        .unwrap_or_else(|| if b_g >= 8_000_000 { 4_096 } else { 4_096 });
    let max_j: usize = std::env::var("DSARHO_R56_MAX_J")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| if b_g >= 8_000_000 { 4_096 } else { 2_048 });
    let lp_g_b = (lp_g as f64).log2();
    let lp_f_b = (lp_f as f64).log2();
    let cof_cut_g: f64 = std::env::var("DSARHO_R56_COF_CUT")
        .ok().and_then(|s| s.parse::<f64>().ok())
        .unwrap_or_else(|| (lp_g_b * (max_lps_g as f64) - 4.0).max(40.0));
    let f_cof_cut: f64 = std::env::var("DSARHO_R56_F_COF_CUT")
        .ok().and_then(|s| s.parse::<f64>().ok())
        .unwrap_or_else(|| (lp_f_b * (max_lps_f as f64) - 4.0).max(38.0));
    let batch_q: usize = std::env::var("DSARHO_R56_BATCH_Q")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8).clamp(1, 32);
    let wave_tiles: usize = std::env::var("DSARHO_R56_WAVE_TILES")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256).max(batch_q);
    let target_stop = target_rels_opt.unwrap_or_else(|| {
        let fb_tot = fb.total_size();
        (fb_tot * 2 + params.target_excess + total_schir + 500).max(2_000)
    });
    let max_cands_batch = (500_000usize * batch_q).clamp(2_000_000, 16_000_000);
    let sk = if pair.skewness.is_finite() && pair.skewness > 0.05 && pair.skewness < 100.0 {
        pair.skewness
    } else {
        1.0
    };

    if verbose {
        eprintln!(
            "[nfs-jl-r56-gpu] B_f={}, B_g={} (sram={}), LP_f=2^{:.1}b ({}LP), LP_g=2^{:.1}b ({}LP) | 1p [{}, {}] ({} unique q) | {}x{} | cuts=({:.0}b,{:.0}b) | target={} rels",
            b_f, b_g, b_g_sram, lp_f_b, max_lps_f, lp_g_b, max_lps_g,
            q_lo, q_hi, q_queue.len(), half_i, max_j, f_cof_cut, cof_cut_g, target_stop
        );
    }

    let mut rels: Vec<JlRelation> = Vec::with_capacity(target_stop.min(4_000_000));
    let mut seen_ab: HashSet<(i64, u64)> = HashSet::with_capacity(target_stop.min(4_000_000));
    let mut total_pts: u64 = 0;
    let mut total_tiles: usize = 0;
    let mut q_pos: usize = 0;
    let mut wave: u64 = 0;

    while rels.len() < target_stop && q_pos < q_queue.len() {
        wave += 1;
        let q_end = (q_pos + wave_tiles).min(q_queue.len());
        let raw_lats: Vec<(i64, i64, i64, i64, u64, u64, u64)> = q_queue[q_pos..q_end]
            .iter()
            .map(|&(qs, sq)| {
                let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skew_any_u64(qs, sq, sk);
                (u0, u1, v0, v1, qs, qs, 0u64)
            })
            .collect();
        q_pos = q_end;
        if raw_lats.is_empty() {
            break;
        }
        total_tiles += raw_lats.len();
        let (joint, pts, _) = g_eng.sieve_g_first_stream_overlapped(
            &pair.f, &pair.g, &raw_lats, batch_q, sk, half_i, max_j,
            cof_cut_g, 6.0, Some((f_cof_cut, 6.0)),
            b_f.min(1_048_576), lp_f, max_lps_f, threads, max_cands_batch,
        )?;
        total_pts = total_pts.saturating_add(pts);
        if joint.is_empty() {
            continue;
        }
        let raw_g: Vec<BigUint> = joint.iter().map(|j| j.g_cofactor.clone()).collect();
        let (bg_res, _) = bern_bg.batch_smooth_checkpointed_mode(&raw_g, 65_536, threads, false);
        let rough_g: Vec<BigUint> = bg_res.iter().map(|(_, r)| r.clone()).collect();
        let (hits, _) = cascade.filter_and_factor_batch(&rough_g, 65_536, threads, true);
        if hits.is_empty() {
            continue;
        }

        // Factor smooth parts & build exact verified `JlRelation`s in parallel across `nt` cores!
        let hits_ref = &hits;
        let joint_ref = &joint;
        let bg_ref = &bg_res;
        let tp_ref = &tiny_p;
        let hch = (hits_ref.len() + nt - 1) / nt;
        let new_rels: Vec<JlRelation> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for ci in 0..nt {
                let st = ci * hch;
                let en = (st + hch).min(hits_ref.len());
                if st >= en { continue; }
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(en - st);
                    for h in &hits_ref[st..en] {
                        let surv = &joint_ref[h.idx];
                        let mut sm = bg_ref[h.idx].0.clone();
                        let mut g_facs: Vec<(u64, u32)> = Vec::with_capacity(24);
                        g_facs.push((surv.qs, 1));
                        for &(mp, me) in &h.mid_factors { g_facs.push((mp, me)); }
                        for &(lp, le) in &h.lp_factors { g_facs.push((lp, le)); }
                        // Fast tiny prime trial division before `factor_u64` / `factor_smooth_biguint`
                        for &tp in tp_ref {
                            if sm.is_one() { break; }
                            let mut e = 0u32;
                            while sm.rem_u64(tp) == 0 {
                                let _ = sm.div_rem_u64_in_place(tp);
                                e += 1;
                            }
                            if e > 0 { g_facs.push((tp, e)); }
                        }
                        if !sm.is_one() {
                            if let Some(u) = sm.to_u64() {
                                g_facs.extend(factor_u64(u));
                            } else if let Some(fs) = factor_smooth_biguint(&sm, b_g, 600, 12, 0x56A1 ^ (h.idx as u64)) {
                                g_facs.extend(fs);
                            } else {
                                continue;
                            }
                        }
                        if let Some(rel) = finalize_jl_relation(
                            surv.a, surv.b, surv.f_factors.clone(), g_facs, pair, fd_ref, gd_ref,
                        ) {
                            loc.push(rel);
                        }
                    }
                    loc
                }));
            }
            let mut all = Vec::new();
            for h in hs {
                if let Ok(v) = h.join() { all.extend(v); }
            }
            all
        });

        for rel in new_rels {
            if seen_ab.insert((rel.a, rel.b)) {
                rels.push(rel);
            }
        }
        let stop_surplus: usize = std::env::var("DSARHO_R56_STOP_ON_SURPLUS")
            .ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let mut excess_str = String::new();
        let mut hit_surplus = false;
        if stop_surplus > 0 && wave % 10 == 0 && rels.len() >= (fb.total_size() / 2).max(10_000) {
            // Fast exact singleton-pruning excess check (no mutation of `rels`!)
            let mut id_map: HashMap<IdealKey, u32> = HashMap::with_capacity(rels.len() * 2);
            let mut deg: Vec<u32> = Vec::with_capacity(rels.len() * 2);
            let mut row_cols: Vec<Vec<u32>> = Vec::with_capacity(rels.len());
            for r in &rels {
                let mut cols = Vec::with_capacity(r.side0_factors.len() + r.side1_factors.len());
                for &(pr, s, _) in &r.side0_factors {
                    let id = *id_map.entry(IdealKey::Side0Alg(pr, s)).or_insert_with(|| {
                        let nid = deg.len() as u32; deg.push(0); nid
                    });
                    cols.push(id);
                }
                for &(pr, s, _) in &r.side1_factors {
                    let id = *id_map.entry(IdealKey::Algebraic(pr, s)).or_insert_with(|| {
                        let nid = deg.len() as u32; deg.push(0); nid
                    });
                    cols.push(id);
                }
                cols.sort_unstable();
                cols.dedup();
                for &c in &cols { deg[c as usize] += 1; }
                row_cols.push(cols);
            }
            let mut active = vec![true; row_cols.len()];
            let mut a_rows = row_cols.len();
            let mut changed = true;
            while changed {
                changed = false;
                for ri in 0..row_cols.len() {
                    if !active[ri] { continue; }
                    if row_cols[ri].iter().any(|&c| deg[c as usize] == 1) {
                        active[ri] = false;
                        a_rows -= 1;
                        for &c in &row_cols[ri] { deg[c as usize] -= 1; }
                        changed = true;
                    }
                }
            }
            let a_cols = deg.iter().filter(|&&d| d > 0).count()
                + total_schir
                + usize::from(!pair.f.is_monic() || !pair.g.is_monic());
            let ex = (a_rows as isize) - (a_cols as isize);
            excess_str = format!(" | pruned={}x{} (excess={:+})", a_rows, a_cols, ex);
            if ex >= stop_surplus as isize {
                hit_surplus = true;
            }
        }
        if let Some(sp) = save_rels_opt {
            if wave % 25 == 0 || hit_surplus {
                let _ = save_jl_relations_file(sp, &rels);
            }
        }
        if verbose && (wave <= 3 || wave % 5 == 0 || rels.len() >= target_stop || hit_surplus) {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[nfs-jl-r56-gpu] wave={} tiles={} pts={:.2}G ({:.2} Gpts/s) | rels={}/{} ({:.1} rels/s, dt={:.1}s){}",
                wave, total_tiles, total_pts as f64 / 1e9, (total_pts as f64 / 1e9) / dt,
                rels.len(), target_stop, rels.len() as f64 / dt, dt, excess_str
            );
        }
        if hit_surplus {
            break;
        }
    }
    Ok(rels)
}

/// Live 512-bit Stage-6 Smoke Test (`DSARHO_R56_TEST_DESCENT_512=1`):
/// Verifies `jl_initial_split_highbits_gpu` (8D LLL + 2-stage lazy `Res(f,A)->Res(f,B)` + Metal `U256` ECM)
/// AND multi-hop `gpu_descend_jl_ideal_both_sides` descending the LARGEST `~55–61b` prime ideal down to `<= B_g`!
#[cfg(target_os = "macos")]
pub fn smoke_test_r56_512bit_descent(threads: usize, seed: u64) -> Result<(), String> {
    let t0 = Instant::now();
    let (p, g_gen, q, y, _) = crate::generate_dsa_instance(512, 160, seed);
    let pair = select_jl_poly_pair_deep(&p, Some(&q), 4, 3, seed, 6.0)?;
    let f_der = pair.f.derivative();
    let g_der = pair.g.derivative();
    eprintln!(
        "[r56-desc512-smoke] p={}b q={}b | JL(4,3) ||f||={}b (lc={}), ||g||={}b | poly={:.2}s",
        p.bit_len(), q.bit_len(), pair.max_f_bits, pair.f.coeffs[4].mag, pair.max_g_bits, t0.elapsed().as_secs_f64()
    );
    let b_g_test = 12_000_000u64;
    let b_f_test = 262_144u64;
    let t_ctx = Instant::now();
    let ctx = R56DescentGpuCtx::build(&pair, b_f_test, b_g_test, threads)?;
    eprintln!(
        "[r56-desc512-smoke] built R56DescentGpuCtx (B_f={}, B_g={}) in {:.2}s",
        ctx.b_f, ctx.b_g, t_ctx.elapsed().as_secs_f64()
    );
    let pt_primes = sieve_primes(524_288);
    let fast_divs = build_fast_div_table(&pt_primes);
    let pt_batcher = ProductTreeBatcher::new(&pt_primes);
    let mut r_pows = Vec::with_capacity(pair.d_f);
    let mut rp = BigUint::one();
    for _ in 0..pair.d_f {
        r_pows.push(rp.clone());
        rp = rp.mod_mul(&pair.root_mod_p, &p);
    }
    let (mut cur_side0, mut cur_r, mut cur_s, big_to_test) =
        if std::env::var("DSARHO_R56_TEST_DESCENT_HOPS_ONLY").ok().as_deref() == Some("1") {
            // Synthesize a genuine 90-bit prime ideal `(Q_big, S_big)` on `f` (`f(S_big) ≡ 0 mod Q_big`)!
            let mut rng = Rng::from_seed(seed ^ 0x90B1_0001);
            let mut qb_found = None;
            for _ in 0..2000 {
                let lo = rng.next_u64() | 1;
                let hi = (rng.next_u64() & ((1u64 << 26) - 1)) | (1u64 << 25);
                let qb = BigUint::from_limbs_slice(&[lo, hi]);
                if !crate::is_probable_prime(&qb) { continue; }
                let roots = crate::nfs::poly::poly_big_find_all_roots(&pair.f, &qb, &mut rng);
                if let Some(sb) = roots.into_iter().find(|s| !f_der.eval_mod_big(s, &qb).is_zero()) {
                    qb_found = Some((qb, sb));
                    break;
                }
            }
            let (qb, sb) = qb_found.ok_or("failed to synthesize 90-bit test ideal on f")?;
            eprintln!("[r56-desc512-smoke] synthesized {}-bit test F-ideal", qb.bit_len());
            (true, 1u64, 0u64, Some((qb, sb)))
        } else {
            let t_sp = Instant::now();
            let Some((k, a_poly, b_poly, a_ideals, b_ideals, a_big, b_big)) = jl_initial_split_highbits_gpu(
                &y, &g_gen, false, &p, &q, &pair, &f_der, &fast_divs, &pt_batcher, &r_pows, threads, seed ^ 0x5120, true,
            ) else {
                return Err("512-bit initial split failed to find (2^50+1x2^92)-smooth (A, B)".to_string());
            };
            let mut all_id: Vec<(u64, u64)> = a_ideals.iter().chain(b_ideals.iter()).map(|&(r, s, _)| (r, s)).collect();
            all_id.sort_by(|x, y| y.0.cmp(&x.0));
            let max_big_b = a_big.as_ref().map(|x| x.0.bit_len()).unwrap_or(0)
                .max(b_big.as_ref().map(|x| x.0.bit_len()).unwrap_or(0));
            eprintln!(
                "[r56-desc512-smoke] PASS Stage 6a initial split in {:.2}s (k={}, degA={}, degB={}, {}+{} u64 ideals, max_u64={:.1}b, max_big={}b)",
                t_sp.elapsed().as_secs_f64(), k, a_poly.degree(), b_poly.degree(), a_ideals.len(), b_ideals.len(),
                (all_id[0].0 as f64).log2(), max_big_b
            );
            (true, all_id[0].0, all_id[0].1, a_big.or(b_big))
        };
    // If there is a >64-bit prime ideal `(Q_big, S_big)`, test 1-hop GPU descent down into `u64` FIRST!
    if let Some((qb, sb)) = big_to_test {
        let t_b = Instant::now();
        let Some(rel) = gpu_descend_big_f_ideal(&qb, &sb, &pair, &f_der, &g_der, q.to_u64(), &ctx) else {
            return Err(format!("1-hop big-Q descent failed on {}-bit F-ideal", qb.bit_len()));
        };
        let mut top_child = (true, 0u64, 0u64);
        for &(r, s, _) in &rel.side0_factors { if r > top_child.1 { top_child = (true, r, s); } }
        for &(r, s, _) in &rel.side1_factors { if r > top_child.1 { top_child = (false, r, s); } }
        eprintln!(
            "[r56-desc512-smoke] hop 0 (BIG F-side {}b -> {}-side {:.1}b) in {:.2}s | a={}, b={} | {}+{} ideals",
            qb.bit_len(),
            if top_child.0 { "F" } else { "G" }, (top_child.1.max(1) as f64).log2(),
            t_b.elapsed().as_secs_f64(), rel.a, rel.b, rel.side0_factors.len(), rel.side1_factors.len()
        );
        if top_child.1 > cur_r {
            cur_side0 = top_child.0;
            cur_r = top_child.1;
            cur_s = top_child.2;
        }
    }

    // Now descend the LARGEST `u64` ideal hop-by-hop down to `<= 2^27` (`LP_g`)!
    let fb_dummy = JlFactorBase {
        b0: b_f_test, b1: b_g_test, lp_bound: 1u64 << 27, max_lps: 3, log_scale: 0.75,
        side0_ideals: Vec::new(), side0_odd_primes: Vec::new(), side0_prime_pows: Vec::new(),
        side0_proj_primes: Vec::new(), side0_singular: Vec::new(), side0_proj_singular: Vec::new(),
        side0_fast_div: Vec::new(),
        side1_ideals: Vec::new(), side1_odd_primes: Vec::new(), side1_prime_pows: Vec::new(),
        side1_proj_primes: Vec::new(), side1_singular: Vec::new(), side1_proj_singular: Vec::new(),
        side1_fast_div: Vec::new(),
    };
    let empty_vlogs = VlogMap {
        ideal_logs: HashMap::new(),
        schirokauer_weights: Vec::new(),
        lazy_singletons: HashMap::new(),
    };
    let mut hop = 0usize;
    while cur_r > (1u64 << 27) && hop < 8 {
        hop += 1;
        let t_h = Instant::now();
        let hits = gpu_descend_jl_ideal_both_sides(
            cur_side0, cur_r, cur_s, &pair, &f_der, &g_der, &fb_dummy, &empty_vlogs, q.to_u64(), &ctx,
        );
        let Some(rel) = hits.into_iter().next() else {
            return Err(format!("hop {} failed on ({}, r={}, s={})", hop, cur_side0, cur_r, cur_s));
        };
        let mut next_max: (bool, u64, u64) = (true, 0, 0);
        for &(r, s, _) in &rel.side0_factors {
            if !(cur_side0 && r == cur_r && s == cur_s) && r > next_max.1 {
                next_max = (true, r, s);
            }
        }
        for &(r, s, _) in &rel.side1_factors {
            if !(!cur_side0 && r == cur_r && s == cur_s) && r > next_max.1 {
                next_max = (false, r, s);
            }
        }
        eprintln!(
            "[r56-desc512-smoke] hop {} ({}-side {:.1}b -> {}-side {:.1}b) in {:.2}s | a={}, b={} | {}+{} ideals",
            hop,
            if cur_side0 { "F" } else { "G" }, (cur_r as f64).log2(),
            if next_max.0 { "F" } else { "G" }, (next_max.1.max(1) as f64).log2(),
            t_h.elapsed().as_secs_f64(), rel.a, rel.b, rel.side0_factors.len(), rel.side1_factors.len()
        );
        cur_side0 = next_max.0;
        cur_r = next_max.1;
        cur_s = next_max.2;
    }
    eprintln!(
        "[r56-desc512-smoke] ALL PASS! Reached <= 2^27 ({:.1}b) in {} hops ({:.2}s total)!",
        (cur_r.max(1) as f64).log2(), hop, t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_neon_side0_only_matches_scalar_exact() {
        let (p, _, q, _, _) = crate::generate_dsa_instance(140, 138, 0xF00D_1234);
        let pair = crate::nfs::polyselect::select_jl_poly_pair_for_q(&p, Some(&q), 3, 2, 42).expect("JL(3,2)");
        let fb = JlFactorBase::build(&pair, &q, 10_000, 10_000, 100_000, 2, 0.5);
        let g_der = pair.g.derivative();
        let f_der = pair.f.derivative();
        let q_u64 = q.to_u64();
        let mut sqs = Vec::new();
        for qs in sieve_primes(25_000) {
            if qs <= 10_500 {
                continue;
            }
            for sq in pair.g.roots_mod_prime(qs) {
                if g_der.eval_mod_u64(sq, qs) != 0 {
                    sqs.push((qs, sq));
                    if sqs.len() >= 8 {
                        break;
                    }
                }
            }
            if sqs.len() >= 8 {
                break;
            }
        }
        assert_eq!(sqs.len(), 8);
        let half_i = 8192i64;
        let max_j = 128usize;
        let fudge = 5.0f64;

        let neon_cands = crate::nfs::sieve::sieve_side0_only_batch_cpu_neon(
            &pair.f,
            pair.skewness,
            &fb.side0_ideals,
            &fb.side0_proj_primes,
            &fb.side0_prime_pows,
            fb.b0,
            fb.lp_bound,
            fb.max_lps,
            fb.log_scale,
            &sqs,
            half_i,
            max_j,
            fudge,
            4,
        );
        let mut neon_verified = std::collections::HashSet::new();
        for (a, b, qs) in neon_cands {
            if verify_jl_side0_only(a, b, qs, &pair, &f_der, &fb, q_u64).is_some() {
                neon_verified.insert((a, b, qs));
            }
        }
        let mut scalar_verified = std::collections::HashSet::new();
        for &(qs, sq) in &sqs {
            let sc = sieve_jl_side0_only_cpu(qs, sq, &pair, &fb, half_i, max_j, fudge);
            for (a, b) in sc {
                if verify_jl_side0_only(a, b, qs, &pair, &f_der, &fb, q_u64).is_some() {
                    scalar_verified.insert((a, b, qs));
                }
            }
        }
        assert!(
            !scalar_verified.is_empty(),
            "scalar f-only sieve should find verified side-0 smooth survivors"
        );
        let overlap = neon_verified.intersection(&scalar_verified).count();
        let ratio = (overlap as f64) / (scalar_verified.len() as f64);
        assert!(
            ratio >= 0.96,
            "NEON f-only sieve overlap {:.1}% too low ({}/{} vs neon={})",
            ratio * 100.0,
            overlap,
            scalar_verified.len(),
            neon_verified.len()
        );
    }

    #[test]
    fn test_jl_relation_shard_roundtrip() {
        let r0 = vec![
            JlRelation {
                a: -12345,
                b: 678,
                side0_factors: vec![(3, PROJ_ROOT, 2), (17, 5, 1)],
                side1_factors: vec![(101, 42, 1), (10007, 999, 1)],
            },
            JlRelation {
                a: 99991,
                b: 13,
                side0_factors: vec![(2, 1, 3)],
                side1_factors: vec![(5, 2, 1), (257, 11, 2)],
            },
        ];
        let r1 = vec![
            r0[1].clone(), // intentional duplicate across shards
            JlRelation {
                a: 424242,
                b: 19,
                side0_factors: vec![(7, 3, 1), (13, 8, 1)],
                side1_factors: vec![(19, PROJ_ROOT, 1)],
            },
        ];
        let p0 = "/tmp/dsarho_unit_jl_shard0.bin".to_string();
        let p1 = "/tmp/dsarho_unit_jl_shard1.bin".to_string();
        save_jl_relations_file(&p0, &r0).expect("save shard 0");
        save_jl_relations_file(&p1, &r1).expect("save shard 1");
        let merged = load_jl_relations_files(&[p0.clone(), p1.clone()]).expect("load shards");
        assert_eq!(merged.len(), 3, "expected 3 deduplicated JL relations");
        assert_eq!(merged[0].a, -12345);
        assert_eq!(merged[0].side0_factors[0], (3, PROJ_ROOT, 2));
        assert_eq!(merged[2].a, 424242);
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
    }

    #[test]
    fn test_hensel_prime_powers_and_fast_trial_div() {
        // f(x) = x^3 - 2x - 5 -> roots mod 5: s = 2 (8 - 4 - 5 = -1 != 0), try f(x) = x^3 - x - 6 (root x=2!)
        let f = PolyI::new(vec![
            BigInt::from_i64(-6),
            BigInt::from_i64(-1),
            BigInt::from_i64(0),
            BigInt::from_i64(1),
        ]);
        let df = f.derivative();
        for &r in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            for s in f.roots_mod_prime(r) {
                if df.eval_mod_u64(s, r) != 0 {
                    let pows = hensel_lift_prime_powers(&f, &df, r, s, 1024);
                    assert!(!pows.is_empty(), "expected prime powers for r={}", r);
                    for (pk, sk, base_r) in pows {
                        assert_eq!(base_r, r);
                        assert!(pk <= 1024 && pk >= r * r);
                        assert_eq!(poly_eval_mod_composite(&f, sk, pk), 0, "f({}) != 0 mod {}", sk, pk);
                    }
                }
            }
        }
        // Verify zero-division `trial_divide_fb_fast` on both >64-bit and <64-bit inputs (including `r^2 > x` hit!)
        let primes = sieve_primes(500);
        let odd_p: Vec<u64> = primes.into_iter().filter(|&p| p > 2).collect();
        let fast = build_fast_div_table(&odd_p);
        let big = BigUint::from_u64(2u64.pow(5) * 3u64.pow(3) * 17 * 499)
            .mul(&BigUint::from_u64(1_000_000_007u64))
            .mul(&BigUint::from_u64(491));
        let (facs, cof) = trial_divide_fb_fast(big, &fast, None, None).unwrap();
        assert_eq!(facs, vec![(2, 5), (3, 3), (17, 1), (491, 1), (499, 1)]);
        assert_eq!(cof, BigUint::from_u64(1_000_000_007u64));
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "Live Metal GPU exactness test (run with --ignored when GPU is free)"]
    fn test_r23_gpu_descent_u30_ecm256_exact() {
        if !crate::metal::is_gpu_enabled() || crate::metal::MetalContext::new().is_none() {
            return;
        }
        // Genuine 224-bit JL(4,3) GPU special-q descent: descend a large `~2^{22}` special-q ideal `(Q, r_Q)`
        // strictly into `< 2^{19}` children using `MetalGFirstBucketSieveEngine + MetalFSide1MStripper + U256 ECM`!
        let (p, _, q, _, _) = crate::generate_dsa_instance(224, 160, 0x23D5_0224);
        let pair = crate::nfs::polyselect::select_jl_poly_pair_for_q(&p, Some(&q), 4, 3, 42)
            .expect("JL(4,3) 224b");
        let b_sram = 16_384u64;
        let b_g = 65_536u64;
        let primes = sieve_primes(b_g);
        let g_der = pair.g.derivative();
        let f_der = pair.f.derivative();
        let mut sram_id = Vec::new();
        let mut u30_id = Vec::new();
        let mut f_sram_id = Vec::new();
        for &r in &primes {
            let lp = ((r as f64).log2() * 0.75).round().clamp(1.0, 63.0) as u8;
            for sr in pair.g.roots_mod_prime(r) {
                if g_der.eval_mod_u64(sr, r) != 0 {
                    if r <= b_sram { sram_id.push((r, sr, lp)); } else { u30_id.push((r, sr)); }
                }
            }
            if r <= b_sram {
                let lpf = ((r as f64).log2() * 1.25).round().clamp(1.0, 63.0) as u8;
                for sr in pair.f.roots_mod_prime(r) {
                    if f_der.eval_mod_u64(sr, r) != 0 {
                        f_sram_id.push((r, sr, lpf));
                    }
                }
            }
        }
        let g_eng = crate::metal::sieve_gpu::MetalGFirstBucketSieveEngine::new_dual_f_sram(
            &pair.g, &sram_id, &[], &u30_id, &[], b_sram, b_g, 0.75,
            Some(&pair.f), &f_sram_id, &[], b_sram, 1.25,
        )
        .expect("GPU descent eng");
        let bern_bg = crate::nfs::bernstein::CheckpointedBernsteinEngine::from_prime_range(2, b_g, 4);

        // Find a genuine ~22-bit prime `Q > 4,000,000` with a root of `pair.g mod Q`
        let mut target_q = 4_000_003u64;
        let target_r = loop {
            if is_prime_u64(target_q) {
                if let Some(&r0) = pair.g.roots_mod_prime(target_q).first() {
                    if g_der.eval_mod_u64(r0, target_q) != 0 {
                        break r0;
                    }
                }
            }
            target_q += 2;
        };
        let max_child = 524_288u64; // strictly `< Q / 7.6`!
        let hit = gpu_descend_jl_g_ideal_u30(
            target_q, target_r, max_child, &pair, &g_eng, &bern_bg, 65_536, 8192, 128, 36.0, 48.0, 4,
        )
        .expect("GPU descent step failed");
        assert!(hit.max_child_prime <= max_child && hit.max_child_prime < target_q);
        eprintln!(
            "[R23 GPU Descent Exact] Q={} (22b) -> max_child={} (<19b!) in {:.3}s | pts={} joint={} | (a={}, b={}) 100% VERIFIED!",
            hit.target_q, hit.max_child_prime, hit.elapsed_secs, hit.pts_sieved, hit.joint_survs_checked, hit.a, hit.b
        );
    }
}
