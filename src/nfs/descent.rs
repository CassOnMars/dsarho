//! Individual Logarithm computation for NFS-DL:
//! 1. Progressive parallel smoothing via Euclidean rational reconstruction
//!    (`z * v ≡ u mod p`, `|u|, v ≈ sqrt(p)`), preferring small/known primes first.
//! 2. Multi-threaded NEON-accelerated recursive special-q lattice descent (both rational &
//!    algebraic sides) down into the precomputed virtual logarithm table `VlogMap`.
//! 3. Final discrete log recovery `x = vlog(y) * vlog(g)^{-1} mod q` + exact verification.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::bigint::BigUint;
use crate::is_probable_prime;
use crate::mont::{MontCtx, Uint};
use crate::nfs::filter::VlogMap;
use crate::nfs::math::{
    BigInt, ProductTreeBatcher, factor_smooth_biguint, factor_smooth_u64_bounded, factor_u64,
    gauss_reduce_2d_skewed, gcd_u64, is_prime_u64, mod_inv_u64, mod_mul_u64, nth_root_floor,
    rational_reconstruct_u256_to_u128, rational_reconstruct_with_bound, sieve_primes,
};
use crate::nfs::polyselect::PolySelection;
use crate::nfs::schirokauer::SchirokauerCtx;
use crate::nfs::sieve::{
    ALG_J0_PRIME, FactorBase, IdealKey, LatPrime, PROJ_ROOT, mod_mul_fb, rem_i64_mod_u64,
    scan_dual_threshold, sieve_lat_single_seg,
};
use crate::rng::Rng;

/// Packed 64-bit product of consecutive odd small primes for 8x fewer `BigUint::rem_u64` calls!
struct SuperModGroup {
    prod: u64,
    primes: Vec<u64>,
}

fn build_super_moduli(small_primes: &[u64]) -> Vec<SuperModGroup> {
    let mut groups = Vec::new();
    let mut cur_prod = 1u64;
    let mut cur_primes = Vec::new();
    for &p in small_primes {
        if p <= 2 {
            continue;
        }
        if let Some(next) = cur_prod.checked_mul(p) {
            cur_prod = next;
            cur_primes.push(p);
        } else {
            groups.push(SuperModGroup {
                prod: cur_prod,
                primes: std::mem::take(&mut cur_primes),
            });
            cur_prod = p;
            cur_primes.push(p);
        }
    }
    if !cur_primes.is_empty() {
        groups.push(SuperModGroup {
            prod: cur_prod,
            primes: cur_primes,
        });
    }
    groups
}

/// Zero-division 31-bit packed super-modulus for ultra-fast `u128` smoothing (`3 mulhi`, zero `__udivti3`!).
struct FastSuperMod32 {
    prod: u64,
    recip: u64,     // floor(u64::MAX / prod)
    pow64_mod: u64, // 2^64 mod prod
    primes: Vec<u64>,
}

impl FastSuperMod32 {
    #[inline(always)]
    fn rem_u64(&self, x: u64) -> u64 {
        let q = ((x as u128 * self.recip as u128) >> 64) as u64;
        let mut r = x.wrapping_sub(q.wrapping_mul(self.prod));
        if r >= self.prod {
            r -= self.prod;
        }
        if r >= self.prod {
            r -= self.prod;
        }
        r
    }

    #[inline(always)]
    fn rem_u128(&self, x: u128) -> u64 {
        let hi = (x >> 64) as u64;
        let lo = x as u64;
        if hi == 0 {
            return self.rem_u64(lo);
        }
        let r_hi = self.rem_u64(hi);
        let r_lo = self.rem_u64(lo);
        self.rem_u64(r_hi * self.pow64_mod + r_lo)
    }
}

fn build_fast_super_moduli_32(small_primes: &[u64]) -> Vec<FastSuperMod32> {
    const LIMIT: u64 = 1u64 << 31;
    let mut groups = Vec::new();
    let mut cur_prod = 1u64;
    let mut cur_primes = Vec::new();
    let push_grp = |groups: &mut Vec<FastSuperMod32>, prod: u64, primes: Vec<u64>| {
        groups.push(FastSuperMod32 {
            prod,
            recip: u64::MAX / prod,
            pow64_mod: ((1u128 << 64) % (prod as u128)) as u64,
            primes,
        });
    };
    for &p in small_primes {
        if p <= 2 || p >= LIMIT {
            continue;
        }
        if cur_prod.saturating_mul(p) < LIMIT {
            cur_prod *= p;
            cur_primes.push(p);
        } else {
            if !cur_primes.is_empty() {
                push_grp(&mut groups, cur_prod, std::mem::take(&mut cur_primes));
            }
            cur_prod = p;
            cur_primes.push(p);
        }
    }
    if !cur_primes.is_empty() {
        push_grp(&mut groups, cur_prod, cur_primes);
    }
    groups
}

/// Stack-allocated partial factorization after small-prime trial division (ZERO heap allocs!).
struct PartialSmoothU128 {
    factors: [(u64, u32); 48],
    n_f: usize,
    rem: u128,
}

/// Phase 1 of two-phase smoothing: strip all small primes (`<= 4,000`) via zero-division 31-bit
/// Barrett super-moduli and reject oversized cofactors / oversized `u64` primes BEFORE any Rho!
#[inline]
fn strip_small_primes_u128(
    n: u128,
    fast_mods: &[FastSuperMod32],
    smooth_bound: u64,
    max_cof_bits: usize,
    q_u64: Option<u64>,
    q_u128: Option<u128>,
) -> Option<PartialSmoothU128> {
    if n == 0 {
        return None;
    }
    let mut factors = [(0u64, 0u32); 48];
    let mut n_f = 0usize;
    if n == 1 {
        return Some(PartialSmoothU128 {
            factors,
            n_f,
            rem: 1,
        });
    }
    if let Some(qm) = q_u128 {
        if n >= qm && n % qm == 0 {
            return None;
        }
    }

    let tz = n.trailing_zeros();
    if tz > 0 {
        if q_u64 == Some(2) {
            return None;
        }
        factors[n_f] = (2, tz);
        n_f += 1;
    }
    let mut rem = n >> tz;
    if rem == 1 {
        return Some(PartialSmoothU128 {
            factors,
            n_f,
            rem: 1,
        });
    }

    for (g_idx, grp) in fast_mods.iter().enumerate() {
        if rem == 1 {
            break;
        }
        if rem <= smooth_bound as u128 && is_prime_u64(rem as u64) {
            let v = rem as u64;
            if q_u64 == Some(v) {
                return None;
            }
            if n_f < factors.len() {
                factors[n_f] = (v, 1);
                n_f += 1;
            }
            return Some(PartialSmoothU128 {
                factors,
                n_f,
                rem: 1,
            });
        }
        // Early-abort hopeless rough numbers after primes <= ~600 and <= ~1600
        if g_idx == 50 && ((128 - rem.leading_zeros()) as usize) > max_cof_bits + 22 {
            return None;
        }
        if g_idx == 115 && ((128 - rem.leading_zeros()) as usize) > max_cof_bits + 14 {
            return None;
        }
        let r_grp = grp.rem_u128(rem);
        if r_grp == 0 {
            for &p in &grp.primes {
                let p128 = p as u128;
                if rem % p128 == 0 {
                    let mut e = 0u32;
                    while rem % p128 == 0 {
                        rem /= p128;
                        e += 1;
                    }
                    if q_u64 == Some(p) {
                        return None;
                    }
                    if n_f < factors.len() {
                        factors[n_f] = (p, e);
                        n_f += 1;
                    }
                }
            }
        } else {
            for &p in &grp.primes {
                if r_grp % p == 0 {
                    let mut e = 0u32;
                    let p128 = p as u128;
                    while rem % p128 == 0 {
                        rem /= p128;
                        e += 1;
                    }
                    if q_u64 == Some(p) {
                        return None;
                    }
                    if n_f < factors.len() {
                        factors[n_f] = (p, e);
                        n_f += 1;
                    }
                }
            }
        }
    }

    if rem == 1 {
        return Some(PartialSmoothU128 {
            factors,
            n_f,
            rem: 1,
        });
    }
    let rem_bits = (128 - rem.leading_zeros()) as usize;
    if rem_bits > max_cof_bits {
        return None;
    }
    if rem <= u64::MAX as u128 {
        let v = rem as u64;
        if is_prime_u64(v) {
            if v <= smooth_bound && q_u64 != Some(v) {
                if n_f < factors.len() {
                    factors[n_f] = (v, 1);
                    n_f += 1;
                }
                return Some(PartialSmoothU128 {
                    factors,
                    n_f,
                    rem: 1,
                });
            }
            return None;
        }
    }
    Some(PartialSmoothU128 { factors, n_f, rem })
}

/// Phase 2 of two-phase smoothing: factor the remaining composite cofactor (`<= max_cof_bits`).
#[inline]
fn finish_partial_smooth_u128(
    p: PartialSmoothU128,
    smooth_bound: u64,
    q_u64: Option<u64>,
) -> Option<Vec<(u64, u32)>> {
    if p.rem == 1 {
        return Some(p.factors[..p.n_f].to_vec());
    }
    if p.rem <= u64::MAX as u128 {
        let split = factor_smooth_u64_bounded(p.rem as u64, smooth_bound)?;
        let mut out = p.factors[..p.n_f].to_vec();
        for (fp, fe) in split {
            if fp > smooth_bound || q_u64 == Some(fp) {
                return None;
            }
            out.push((fp, fe));
        }
        return Some(out);
    }
    if is_probable_prime(&BigUint::from_u128(p.rem)) {
        return None;
    }
    let split = crate::nfs::math::factor_smooth_u128(p.rem, smooth_bound)?;
    let mut out = p.factors[..p.n_f].to_vec();
    for (fp, fe) in split {
        if fp > smooth_bound || q_u64 == Some(fp) {
            return None;
        }
        out.push((fp, fe));
    }
    Some(out)
}

/// Two-phase zero-allocation smooth pair check for `(u_mag, v_mag)`:
/// 1. Cheap Barrett32 trial-division on BOTH `u_mag` AND `v_mag` requiring ~28 bits of small-prime
///    weight (`max_cof_bits ≈ half_bits - 28`), rejecting ~99.97% BEFORE ANY Pollard's rho!
/// 2. Factor the SMALLER remaining cofactor first (`u64` fails in ~2 us before touching `u128` Rho!).
#[allow(clippy::too_many_arguments)]
fn try_factor_smooth_pair_u128(
    u_mag: u128,
    v_mag: u128,
    fast_mods: &[FastSuperMod32],
    smooth_bound: u64,
    half_bits: usize,
    relax_cof: bool,
    q_u64: Option<u64>,
    q_u128: Option<u128>,
) -> Option<(Vec<(u64, u32)>, Vec<(u64, u32)>)> {
    let smooth_bits = (64 - smooth_bound.leading_zeros()) as usize;
    let target_cof = if half_bits <= 64 {
        56usize
    } else if half_bits <= 92 {
        64usize.min(half_bits.saturating_sub(20))
    } else if relax_cof {
        half_bits.saturating_sub(18).clamp(64, 106)
    } else {
        half_bits.saturating_sub(28).clamp(64, 92)
    };
    let max_cof_bits = target_cof.min((4 * smooth_bits + 4).max(56));
    let pu = strip_small_primes_u128(u_mag, fast_mods, smooth_bound, max_cof_bits, q_u64, q_u128)?;
    let pv = strip_small_primes_u128(v_mag, fast_mods, smooth_bound, max_cof_bits, q_u64, q_u128)?;
    if pu.rem <= pv.rem {
        let uf = finish_partial_smooth_u128(pu, smooth_bound, q_u64)?;
        let vf = finish_partial_smooth_u128(pv, smooth_bound, q_u64)?;
        Some((uf, vf))
    } else {
        let vf = finish_partial_smooth_u128(pv, smooth_bound, q_u64)?;
        let uf = finish_partial_smooth_u128(pu, smooth_bound, q_u64)?;
        Some((uf, vf))
    }
}

/// Score a valid descent relation by `(num_unknown_children, max_unknown_child_r)` (lower is better!).
#[inline]
fn score_descent_rel(rel: &DescentRel, vlogs: &VlogMap) -> (usize, u64) {
    let mut n_unk = 0usize;
    let mut max_unk = 0u64;
    for &(rp, _) in &rel.2 {
        if !vlogs.has_key(&IdealKey::Rational(rp)) {
            n_unk += 1;
            if rp > max_unk {
                max_unk = rp;
            }
        }
    }
    for &(ap, s, _) in &rel.3 {
        if !vlogs.has_key(&IdealKey::Algebraic(ap, s)) {
            n_unk += 1;
            if ap > max_unk {
                max_unk = ap;
            }
        }
    }
    (n_unk, max_unk)
}

#[inline]
fn biguint_trailing_zeros(n: &BigUint) -> u32 {
    for (idx, &limb) in n.limbs().iter().enumerate() {
        if limb != 0 {
            return (idx as u32) * 64 + limb.trailing_zeros();
        }
    }
    0
}

#[inline]
fn eval_poly_f64_descent(coeffs: &[f64], a: f64, b: f64) -> f64 {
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

/// Factor a positive `BigUint` completely if all its prime factors are `<= smooth_bound`,
/// using packed 64-bit super-moduli (`8x` fewer BigUint divides) and optional fast early-abort
/// during individual-log smoothing (`fast_reject = true`).
fn try_factor_smooth(
    n: &BigUint,
    small_primes: &[u64],
    super_mods: &[SuperModGroup],
    smooth_bound: u64,
    q_u64: Option<u64>,
    q: &BigUint,
    fast_reject: bool,
    allow_3lp_u128: bool,
) -> Option<Vec<(u64, u32)>> {
    if n.is_zero() {
        return None;
    }
    if n.is_one() {
        return Some(Vec::new());
    }
    if n >= q && n.rem(q).is_zero() {
        return None;
    }

    let mut factors: Vec<(u64, u32)> = Vec::with_capacity(12);

    // Strip all factors of 2 in O(1)
    let tz = biguint_trailing_zeros(n);
    if tz > 0 {
        if q_u64 == Some(2) {
            return None;
        }
        factors.push((2, tz));
    }
    let mut rem = if tz > 0 { n.shr(tz as usize) } else { n.clone() };
    if rem.is_one() {
        return Some(factors);
    }

    let finish_u64 = |mut v: u64, start_p: u64, factors: &mut Vec<(u64, u32)>| -> Option<()> {
        for &sp in small_primes {
            if sp < start_p || sp <= 2 {
                continue;
            }
            if v == 1 || sp.saturating_mul(sp) > v {
                break;
            }
            if v % sp == 0 {
                let mut e = 0u32;
                while v % sp == 0 {
                    v /= sp;
                    e += 1;
                }
                if q_u64 == Some(sp) {
                    return None;
                }
                factors.push((sp, e));
            }
        }
        if v == 1 {
            return Some(());
        }
        if v <= smooth_bound && is_prime_u64(v) {
            if q_u64 == Some(v) {
                return None;
            }
            factors.push((v, 1));
            return Some(());
        }
        if is_prime_u64(v) {
            return None;
        }
        for (fp, fe) in factor_u64(v) {
            if fp > smooth_bound || q_u64 == Some(fp) {
                return None;
            }
            factors.push((fp, fe));
        }
        Some(())
    };

    if let Some(v) = rem.to_u64() {
        finish_u64(v, 3, &mut factors)?;
        return Some(factors);
    }

    // Multi-limb BigUint trial division via packed 64-bit super-moduli!
    let smooth_bits = (64 - smooth_bound.leading_zeros()) as usize;
    let max_cof_bits = if allow_3lp_u128 {
        if fast_reject {
            (3 * smooth_bits).clamp(78, 96)
        } else {
            (3 * smooth_bits + 4).clamp(78, 112)
        }
    } else {
        (2 * smooth_bits + 4).min(76)
    };
    for (g_idx, grp) in super_mods.iter().enumerate() {
        if let Some(v) = rem.to_u64() {
            let next_p = grp.primes[0];
            finish_u64(v, next_p, &mut factors)?;
            return Some(factors);
        }
        // In smoothing mode, bail early on hopeless huge cofactors after stripping primes <= ~1000!
        if fast_reject && g_idx == 18 && rem.bit_len() > max_cof_bits + 4 {
            return None;
        }
        let r_grp = rem.rem_u64(grp.prod);
        for &p in &grp.primes {
            if r_grp % p == 0 {
                let mut e = 0u32;
                while rem.rem_u64(p) == 0 {
                    rem.div_rem_u64_in_place(p);
                    e += 1;
                }
                if q_u64 == Some(p) {
                    return None;
                }
                factors.push((p, e));
            }
        }
    }

    if rem.is_one() {
        return Some(factors);
    }
    if let Some(v) = rem.to_u64() {
        if v <= smooth_bound && is_prime_u64(v) {
            if q_u64 == Some(v) {
                return None;
            }
            factors.push((v, 1));
            return Some(factors);
        }
        if is_prime_u64(v) {
            return None;
        }
        for (fp, fe) in factor_u64(v) {
            if fp > smooth_bound || q_u64 == Some(fp) {
                return None;
            }
            factors.push((fp, fe));
        }
        return Some(factors);
    }

    // Cofactor still > 2^64: split up to 96-bit 3-prime smooth cofactors via 128-bit Montgomery Rho!
    if rem.bit_len() > max_cof_bits || rem.limbs().len() > 2 || is_probable_prime(&rem) {
        return None;
    }
    let rem_u128 = (rem.limbs()[0] as u128) | ((rem.limbs()[1] as u128) << 64);
    let split = crate::nfs::math::factor_smooth_u128(rem_u128, smooth_bound)?;
    for (fp, fe) in split {
        if fp > smooth_bound || q_u64 == Some(fp) {
            return None;
        }
        factors.push((fp, fe));
    }
    Some(factors)
}

type DescentRel = (
    i64,
    u64,
    Vec<(u64, u32)>,
    Vec<(u64, u64, u32)>,
    Vec<BigUint>,
    u32,
);

/// Precomputed full factor-base prime lists and packed super-moduli for exact descent candidate factoring.
struct DescentTrialFb {
    rat_primes: Vec<u64>,
    rat_super: Vec<SuperModGroup>,
    alg_primes: Vec<u64>,
    alg_super: Vec<SuperModGroup>,
}

/// Test one lattice candidate `(a, b)` for descending `target_r` (on rational or algebraic side).
#[allow(clippy::too_many_arguments)]
fn check_descent_candidate(
    a: i64,
    b: u64,
    target_r: u64,
    is_rat: bool,
    strict_child_bound: u64,
    max_trial_bound: u64,
    require_all_known: bool,
    poly: &PolySelection,
    fb: &FactorBase,
    schir: &SchirokauerCtx,
    vlogs: &VlogMap,
    visiting: &HashSet<IdealKey>,
    trial_fb: &DescentTrialFb,
    q_u64: Option<u64>,
) -> Option<DescentRel> {
    if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
        return None;
    }
    let q = &schir.q;

    // Reject singular roots
    for &(sr, ss) in &fb.alg_singular {
        if rem_i64_mod_u64(a, sr) == mod_mul_fb(b % sr, ss, sr) {
            return None;
        }
    }

    // Rational norm: |rat_c1 * a - b * m|
    let ac1 = if poly.rat_c1 <= 1 {
        BigInt::from_i64(a)
    } else {
        BigInt::from_biguint(BigUint::from_u128(poly.rat_c1)).mul_i64(a)
    };
    let rat_norm = ac1
        .sub(&BigInt::from_biguint(poly.m.mul_u64(b)))
        .mag;
    if rat_norm.is_zero() || (&rat_norm >= q && rat_norm.rem(q).is_zero()) {
        return None;
    }

    // Divide target_r out of rational norm early if is_rat
    let mut rat_rem = rat_norm;
    let mut target_exp = 0u32;
    if is_rat {
        while rat_rem.rem_u64(target_r) == 0 {
            rat_rem.div_rem_u64_in_place(target_r);
            target_exp += 1;
        }
        if target_exp == 0 || (q_u64.is_some() && (target_exp as u64) % q_u64.unwrap() == 0) {
            return None;
        }
    }

    // Factor rational side first (cheaper to reject!) using FULL rational factor base!
    let rat_f = try_factor_smooth(
        &rat_rem,
        &trial_fb.rat_primes,
        &trial_fb.rat_super,
        max_trial_bound,
        q_u64,
        q,
        false,
        true,
    )?;
    for &(rp, _) in &rat_f {
        let k = IdealKey::Rational(rp);
        if vlogs.has_key(&k) {
            continue;
        }
        if require_all_known || rp > strict_child_bound || visiting.contains(&k) {
            return None;
        }
    }

    // Algebraic norm
    let alg_norm = poly.f.eval_homogeneous(a, b).mag;
    if alg_norm.is_zero() || (&alg_norm >= q && alg_norm.rem(q).is_zero()) {
        return None;
    }
    let mut alg_rem = alg_norm;
    if !is_rat {
        while alg_rem.rem_u64(target_r) == 0 {
            alg_rem.div_rem_u64_in_place(target_r);
            target_exp += 1;
        }
        if target_exp == 0 || (q_u64.is_some() && (target_exp as u64) % q_u64.unwrap() == 0) {
            return None;
        }
    }

    // Strip non-monic projective primes `r | a_d` when `r | b` BEFORE affine smooth factoring!
    let mut alg_f = Vec::with_capacity(12);
    for &pr in &fb.alg_proj_primes {
        if b % pr == 0 {
            let mut e = 0u32;
            while alg_rem.rem_u64(pr) == 0 {
                alg_rem.div_rem_u64_in_place(pr);
                e += 1;
            }
            if e > 0 {
                let k = IdealKey::Algebraic(pr, PROJ_ROOT);
                if !vlogs.has_key(&k) {
                    return None;
                }
                alg_f.push((pr, PROJ_ROOT, e));
            }
        }
    }

    // Factor algebraic norm using FULL algebraic factor base (prevents >4000 FB primes inflating cofactor!)
    let alg_f_raw = try_factor_smooth(
        &alg_rem,
        &trial_fb.alg_primes,
        &trial_fb.alg_super,
        max_trial_bound,
        q_u64,
        q,
        false,
        true,
    )?;

    // Map algebraic prime factors to non-singular ideals (r, s)
    for (ap, ae) in alg_f_raw {
        let b_inv = mod_inv_u64(b % ap, ap)?;
        let s = mod_mul_u64(rem_i64_mod_u64(a, ap), b_inv, ap);
        if poly.f.eval_mod_u64(s, ap) != 0 || poly.f_deriv.eval_mod_u64(s, ap) == 0 {
            return None;
        }
        let k = IdealKey::Algebraic(ap, s);
        if !vlogs.has_key(&k)
            && (require_all_known || ap > strict_child_bound || visiting.contains(&k))
        {
            return None;
        }
        alg_f.push((ap, s, ae));
    }

    // Include constant denominator ideal `J_0` whenever algebraic `a_d > 1` OR rational `rat_c1 > 1`
    if !fb.alg_proj_primes.is_empty() || poly.rat_c1 > 1 {
        let k_j0 = IdealKey::Algebraic(ALG_J0_PRIME, PROJ_ROOT);
        if !vlogs.has_key(&k_j0) {
            return None;
        }
        alg_f.push((ALG_J0_PRIME, PROJ_ROOT, 1));
    }

    let maps = schir.eval(a, b)?;
    Some((a, b, rat_f, alg_f, maps, target_exp))
}

/// Recursively descend an unknown rational prime `r` or algebraic ideal `(r, s)`
/// into `vlogs` using a tiny direct check -> Metal GPU special-q sieve (for large primes)
/// -> pure-f64 multi-threaded NEON lattice mini-sieve.
#[allow(clippy::too_many_arguments)]
fn descend_ideal(
    target_key: IdealKey,
    poly: &PolySelection,
    fb: &FactorBase,
    schir: &SchirokauerCtx,
    vlogs: &mut VlogMap,
    trial_fb: &DescentTrialFb,
    m_f64: f64,
    f_coeffs_f64: &[f64],
    #[cfg(target_os = "macos")] gpu_sieve: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    visiting: &mut HashSet<IdealKey>,
    threads: usize,
    depth: usize,
) -> Result<BigUint, String> {
    if let Some(val) = vlogs.resolve_or_lazy(target_key, schir) {
        return Ok(val);
    }
    if depth > 24 {
        return Err(format!("descent exceeded max recursion depth for {:?}", target_key));
    }
    if !visiting.insert(target_key) {
        return Err(format!("descent cycle encountered at {:?}", target_key));
    }

    let q = &schir.q;
    let q_u64 = q.to_u64();

    let (target_r, root_s, is_rat) = match target_key {
        IdealKey::Rational(r) => {
            let s_r = if poly.rat_c1 <= 1 {
                poly.m.rem_u64(r)
            } else if (poly.rat_c1 % (r as u128)) == 0 {
                PROJ_ROOT
            } else {
                let c1_inv = mod_inv_u64((poly.rat_c1 % (r as u128)) as u64, r).unwrap();
                mod_mul_u64(poly.m.rem_u64(r), c1_inv, r)
            };
            (r, s_r, true)
        }
        IdealKey::Algebraic(r, s) | IdealKey::MnfsSide(_, r, s) => (r, s, false),
        IdealKey::Side0Alg(r, s) => (r, s, true),
    };

    let strict_child_bound = if target_r > fb.lp_bound {
        ((target_r * 9) / 10).max(fb.lp_bound).min(target_r - 1)
    } else if target_r > fb.b_rat {
        target_r - 1
    } else {
        fb.b_rat
    };
    let require_all_known = target_r <= fb.b_rat;
    let max_trial_bound = strict_child_bound.max(fb.lp_bound);

    // Skewness-weighted 2D Gauss-reduced lattice for target ideal (or projective `target_r | b`)
    let ((u0, u1), (v0, v1)) = if root_s == PROJ_ROOT {
        ((1i64, 0i64), (0i64, target_r as i64))
    } else {
        gauss_reduce_2d_skewed(target_r, root_s, poly.skewness)
    };

    let mut found_rel: Option<DescentRel> = None;

    // Fast direct check on tiny box (i in [-24, 24], j in 1..=12) — resolves easy primes in < 0.2ms
    'tiny: for j in 1..=12u64 {
        for i_abs in 0..=24i64 {
            for &sign in &[1i64, -1i64] {
                if i_abs == 0 && sign == -1 {
                    continue;
                }
                let i_val = i_abs * sign;
                if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                    continue;
                }
                let mut a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                let mut b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                if b128 == 0 {
                    continue;
                }
                if b128 < 0 {
                    a128 = -a128;
                    b128 = -b128;
                }
                if a128 < i64::MIN as i128 || a128 > i64::MAX as i128 || b128 > u64::MAX as i128 {
                    continue;
                }
                if let Some(rel) = check_descent_candidate(
                    a128 as i64,
                    b128 as u64,
                    target_r,
                    is_rat,
                    strict_child_bound,
                    max_trial_bound,
                    require_all_known,
                    poly,
                    fb,
                    schir,
                    &*vlogs,
                    visiting,
                    trial_fb,
                    q_u64,
                ) {
                    found_rel = Some(rel);
                    break 'tiny;
                }
            }
        }
    }

    // Metal GPU Special-Q Descent for any unknown prime > b_rat (tight 2-LP pass first -> ~2ms!)
    #[cfg(target_os = "macos")]
    if found_rel.is_none() && target_r > fb.b_rat {
        if let Some(engine) = gpu_sieve {
            for &(g_lps, g_half_i, g_max_j) in &[
                (2u32, 8_192i64, 128usize),
                (3u32, 16_384i64, 512usize),
            ] {
                if found_rel.is_some() {
                    break;
                }
                if let Ok(cands) = engine.sieve_single_descent_ideal(
                    target_r,
                    u0,
                    u1,
                    v0,
                    v1,
                    is_rat,
                    max_trial_bound,
                    g_lps,
                    g_half_i,
                    g_max_j,
                ) {
                    if !cands.is_empty() {
                        // Best-Of-N scoring: evaluate up to 64 GPU candidates (or 6 valid rels),
                        // immediately stopping on a 0-unknown-child hit, else picking the relation
                        // with fewest unknown children (tie-broken by smallest max unknown child)!
                        let inspect_limit = cands.len().min(64);
                        let stop_flag = Arc::new(AtomicBool::new(false));
                        let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                        let valid_found = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                        let best_slot: Arc<Mutex<Option<(usize, u64, DescentRel)>>> =
                            Arc::new(Mutex::new(None));
                        let ideal_logs_ref: &VlogMap = &*vlogs;
                        let visiting_ref = &*visiting;
                        let cands_ref = &cands[..inspect_limit];
                        let n_t = threads.min(inspect_limit).max(1);
                        thread::scope(|s| {
                            for _ in 0..n_t {
                                let stop_flag = Arc::clone(&stop_flag);
                                let next_idx = Arc::clone(&next_idx);
                                let valid_found = Arc::clone(&valid_found);
                                let best_slot = Arc::clone(&best_slot);
                                s.spawn(move || {
                                    while !stop_flag.load(Ordering::Relaxed) {
                                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                        if idx >= cands_ref.len() {
                                            break;
                                        }
                                        let (a, b) = cands_ref[idx];
                                        if let Some(rel) = check_descent_candidate(
                                            a,
                                            b,
                                            target_r,
                                            is_rat,
                                            strict_child_bound,
                                            max_trial_bound,
                                            require_all_known,
                                            poly,
                                            fb,
                                            schir,
                                            ideal_logs_ref,
                                            visiting_ref,
                                            trial_fb,
                                            q_u64,
                                        ) {
                                            let (n_unk, max_unk) = score_descent_rel(&rel, ideal_logs_ref);
                                            let mut guard = best_slot.lock().unwrap();
                                            let replace = match guard.as_ref() {
                                                None => true,
                                                Some(&(bn, bm, _)) => (n_unk, max_unk) < (bn, bm),
                                            };
                                            if replace {
                                                *guard = Some((n_unk, max_unk, rel));
                                            }
                                            drop(guard);
                                            let cnt = valid_found.fetch_add(1, Ordering::Relaxed) + 1;
                                            if n_unk == 0 || cnt >= 6 {
                                                stop_flag.store(true, Ordering::Release);
                                                return;
                                            }
                                        }
                                    }
                                });
                            }
                        });
                        found_rel = best_slot.lock().unwrap().take().map(|(_, _, rel)| rel);
                        // If first 64 candidates had no valid hit, scan remaining candidates for first hit
                        if found_rel.is_none() && cands.len() > inspect_limit {
                            let found_flag = Arc::new(AtomicBool::new(false));
                            let next_rem = Arc::new(std::sync::atomic::AtomicUsize::new(inspect_limit));
                            let rem_slot: Arc<Mutex<Option<DescentRel>>> = Arc::new(Mutex::new(None));
                            let all_cands = &cands;
                            let n_t2 = threads.min(cands.len() - inspect_limit).max(1);
                            thread::scope(|s| {
                                for _ in 0..n_t2 {
                                    let found_flag = Arc::clone(&found_flag);
                                    let next_rem = Arc::clone(&next_rem);
                                    let rem_slot = Arc::clone(&rem_slot);
                                    s.spawn(move || {
                                        while !found_flag.load(Ordering::Relaxed) {
                                            let idx = next_rem.fetch_add(1, Ordering::Relaxed);
                                            if idx >= all_cands.len() {
                                                break;
                                            }
                                            let (a, b) = all_cands[idx];
                                            if let Some(rel) = check_descent_candidate(
                                                a,
                                                b,
                                                target_r,
                                                is_rat,
                                                strict_child_bound,
                                                max_trial_bound,
                                                require_all_known,
                                                poly,
                                                fb,
                                                schir,
                                                ideal_logs_ref,
                                                visiting_ref,
                                                trial_fb,
                                                q_u64,
                                            ) {
                                                let mut guard = rem_slot.lock().unwrap();
                                                if guard.is_none() {
                                                    *guard = Some(rel);
                                                    found_flag.store(true, Ordering::Release);
                                                }
                                                return;
                                            }
                                        }
                                    });
                                }
                            });
                            found_rel = rem_slot.lock().unwrap().take();
                        }
                    }
                }
            }
        }
    }

    // If tiny box + GPU descent didn't hit, run multi-threaded pure-f64 NEON lattice mini-sieve!
    if found_rel.is_none() {
        let rat_limit = fb.rat_primes.len().min(1_500);
        let alg_limit = fb.alg_ideals.len().min(1_500);
        let mut rat_base: Vec<(u32, u32, u8)> = Vec::with_capacity(rat_limit);
        for idx in 0..rat_limit {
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
                rat_base.push((r as u32, root_ij as u32, fb.rat_log[idx]));
            }
        }
        let mut alg_base: Vec<(u32, u32, u8)> = Vec::with_capacity(alg_limit);
        for &(r, s, lp) in &fb.alg_ideals[..alg_limit] {
            let cu = (rem_i64_mod_u64(u0, r) + r - mod_mul_fb(rem_i64_mod_u64(u1, r), s, r)) % r;
            if let Some(cu_inv) = mod_inv_u64(cu, r) {
                let cv = (rem_i64_mod_u64(v0, r) + r - mod_mul_fb(rem_i64_mod_u64(v1, r), s, r)) % r;
                let neg_cv = if cv == 0 { 0 } else { r - cv };
                let root_ij = mod_mul_fb(neg_cv, cu_inv, r);
                alg_base.push((r as u32, root_ij as u32, lp));
            }
        }

        let target_log2 = (target_r as f64).log2();
        let allow_bits = (max_trial_bound as f64).log2() * 2.5 + 14.0;
        let u0f = u0 as f64;
        let u1f = u1 as f64;
        let v0f = v0 as f64;
        let v1f = v1 as f64;

        let sieve_boxes: &[(i64, u64)] = &[(512, 64), (2_048, 128), (8_192, 256), (16_384, 512)];
        for &(half_i, max_j) in sieve_boxes {
            if found_rel.is_some() {
                break;
            }
            let buf_len = (2 * half_i) as usize;
            let win_len = (buf_len / 8).max(64) & !63;
            let half_u = half_i as u64;
            let found_flag = Arc::new(AtomicBool::new(false));
            let next_j = Arc::new(AtomicU64::new(1));
            let result_slot: Arc<Mutex<Option<DescentRel>>> = Arc::new(Mutex::new(None));
            let ideal_logs_ref: &VlogMap = &*vlogs;
            let visiting_ref = &*visiting;
            let rat_base_ref = &rat_base;
            let alg_base_ref = &alg_base;
            let n_threads = threads.max(1);

            thread::scope(|s| {
                for _ in 0..n_threads {
                    let found_flag = Arc::clone(&found_flag);
                    let next_j = Arc::clone(&next_j);
                    let result_slot = Arc::clone(&result_slot);

                    s.spawn(move || {
                        let mut rat_sieve = vec![0u8; buf_len];
                        let mut alg_sieve = vec![0u8; buf_len];
                        let mut hits = Vec::with_capacity(256);
                        let mut rat_lat: Vec<LatPrime> = Vec::with_capacity(rat_base_ref.len());
                        let mut alg_lat: Vec<LatPrime> = Vec::with_capacity(alg_base_ref.len());

                        // Pure f64 norm estimation (zero BigInt allocations inside j-loop!)
                        let eval_norms_f64 = |i_sample: i64, j: u64| -> (f64, f64) {
                            let iv = i_sample as f64;
                            let jv = j as f64;
                            let mut af = iv * u0f + jv * v0f;
                            let mut bf = iv * u1f + jv * v1f;
                            if bf < 0.0 {
                                af = -af;
                                bf = -bf;
                            }
                            let bf_safe = bf.max(1.0);
                            let r_est = (af * (poly.rat_c1.max(1) as f64) - bf_safe * m_f64).abs().max(2.0);
                            let a_est = eval_poly_f64_descent(f_coeffs_f64, af, bf_safe);
                            (r_est, a_est)
                        };

                        while !found_flag.load(Ordering::Relaxed) {
                            let j_start = next_j.fetch_add(8, Ordering::Relaxed);
                            if j_start > max_j {
                                break;
                            }
                            let j_end = (j_start + 7).min(max_j);

                            rat_lat.clear();
                            for &(r, root_ij, lp) in rat_base_ref {
                                let ru = r as u64;
                                let cur_pos =
                                    (((j_start % ru) * (root_ij as u64) + (half_u % ru)) % ru) as u32;
                                rat_lat.push(LatPrime { r, root_ij, cur_pos, seg_pos: 0, lp });
                            }
                            alg_lat.clear();
                            for &(r, root_ij, lp) in alg_base_ref {
                                let ru = r as u64;
                                let cur_pos =
                                    (((j_start % ru) * (root_ij as u64) + (half_u % ru)) % ru) as u32;
                                alg_lat.push(LatPrime { r, root_ij, cur_pos, seg_pos: 0, lp });
                            }

                            for j in j_start..=j_end {
                                if found_flag.load(Ordering::Relaxed) {
                                    return;
                                }
                                rat_sieve.fill(0);
                                alg_sieve.fill(0);
                                sieve_lat_single_seg(&mut rat_sieve, &mut rat_lat);
                                sieve_lat_single_seg(&mut alg_sieve, &mut alg_lat);

                                let mut w0 = 0usize;
                                let i_zero = if u0f.abs() > 0.5 {
                                    (-(j as f64) * v0f / u0f).round() as i64
                                } else {
                                    0
                                };
                                while w0 < buf_len {
                                    let w1 = (w0 + win_len).min(buf_len);
                                    let i0 = -half_i + (w0 as i64);
                                    let i1 = -half_i + (w1 as i64) - 1;
                                    let im = (i0 + i1) / 2;
                                    let iz = i_zero.clamp(i0, i1);
                                    let (r0, a0) = eval_norms_f64(i0, j);
                                    let (rm, am) = eval_norms_f64(im, j);
                                    let (r1, a1) = eval_norms_f64(i1, j);
                                    let (rz, az) = eval_norms_f64(iz, j);
                                    let rat_min = r0.min(rm).min(r1).min(rz);
                                    let alg_min = a0.min(am).min(a1).min(az);

                                    let r_bits = (rat_min.log2() - if is_rat { target_log2 } else { 0.0 }).max(1.0);
                                    let a_bits = (alg_min.log2() - if !is_rat { target_log2 } else { 0.0 }).max(1.0);
                                    let r_thresh = ((r_bits - allow_bits).max(0.0) * fb.log_scale)
                                        .floor()
                                        .clamp(0.0, 240.0) as u8;
                                    let a_thresh = ((a_bits - allow_bits).max(0.0) * fb.log_scale)
                                        .floor()
                                        .clamp(0.0, 240.0) as u8;

                                    hits.clear();
                                    scan_dual_threshold(
                                        &rat_sieve[w0..w1],
                                        &alg_sieve[w0..w1],
                                        r_thresh,
                                        a_thresh,
                                        &mut hits,
                                    );

                                    for &rel_pos in &hits {
                                        if found_flag.load(Ordering::Relaxed) {
                                            return;
                                        }
                                        let i_val = -half_i + ((w0 + rel_pos) as i64);
                                        if gcd_u64(i_val.unsigned_abs(), j) != 1 {
                                            continue;
                                        }
                                        let mut a128 = (i_val as i128) * (u0 as i128) + (j as i128) * (v0 as i128);
                                        let mut b128 = (i_val as i128) * (u1 as i128) + (j as i128) * (v1 as i128);
                                        if b128 == 0 {
                                            continue;
                                        }
                                        if b128 < 0 {
                                            a128 = -a128;
                                            b128 = -b128;
                                        }
                                        if a128 < i64::MIN as i128
                                            || a128 > i64::MAX as i128
                                            || b128 > u64::MAX as i128
                                        {
                                            continue;
                                        }
                                        if let Some(rel) = check_descent_candidate(
                                            a128 as i64,
                                            b128 as u64,
                                            target_r,
                                            is_rat,
                                            strict_child_bound,
                                            max_trial_bound,
                                            require_all_known,
                                            poly,
                                            fb,
                                            schir,
                                            ideal_logs_ref,
                                            visiting_ref,
                                            trial_fb,
                                            q_u64,
                                        ) {
                                            let mut guard = result_slot.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(rel);
                                                found_flag.store(true, Ordering::Release);
                                            }
                                            return;
                                        }
                                    }
                                    w0 = w1;
                                }
                            }
                        }
                    });
                }
            });

            found_rel = result_slot.lock().unwrap().take();
        }
    }

    let Some((_a, _b, rat_f, alg_f, maps, target_exp)) = found_rel else {
        visiting.remove(&target_key);
        return Err(format!(
            "failed to find descent relation for {:?}",
            target_key
        ));
    };

    // Recursively descend any remaining unknown children
    let mut rat_sum = BigUint::zero();
    for (rp, re) in rat_f {
        let k = IdealKey::Rational(rp);
        let lv = descend_ideal(
            k,
            poly,
            fb,
            schir,
            vlogs,
            trial_fb,
            m_f64,
            f_coeffs_f64,
            #[cfg(target_os = "macos")]
            gpu_sieve,
            visiting,
            threads,
            depth + 1,
        )?;
        let term = lv.mod_mul(&BigUint::from_u64(re as u64), q);
        rat_sum = rat_sum.mod_add(&term, q);
    }

    let mut alg_sum = BigUint::zero();
    for (ap, s, ae) in alg_f {
        let k = IdealKey::Algebraic(ap, s);
        let lv = descend_ideal(
            k,
            poly,
            fb,
            schir,
            vlogs,
            trial_fb,
            m_f64,
            f_coeffs_f64,
            #[cfg(target_os = "macos")]
            gpu_sieve,
            visiting,
            threads,
            depth + 1,
        )?;
        let term = lv.mod_mul(&BigUint::from_u64(ae as u64), q);
        alg_sum = alg_sum.mod_add(&term, q);
    }

    let mut schir_sum = BigUint::zero();
    for (j, lam) in maps.iter().enumerate() {
        let term = lam.mod_mul(&vlogs.schirokauer_weights[j], q);
        schir_sum = schir_sum.mod_add(&term, q);
    }

    // Equation: rat_total ≡ alg_total + schir_sum (mod q)
    let rhs_minus_lhs = alg_sum.mod_add(&schir_sum, q).mod_sub(&rat_sum, q);
    let target_val_times_e = if is_rat {
        rhs_minus_lhs
    } else {
        rat_sum.mod_sub(&alg_sum.mod_add(&schir_sum, q), q)
    };

    let (g_gcd, e_inv) = BigUint::from_u64(target_exp as u64).ext_gcd_mod(q);
    if !g_gcd.is_one() {
        visiting.remove(&target_key);
        return Err("target exponent not invertible mod q".to_string());
    }
    let val = target_val_times_e.mod_mul(&e_inv, q);
    vlogs.ideal_logs.insert(target_key, val.clone());
    visiting.remove(&target_key);
    Ok(val)
}

/// Compute the virtual logarithm `vlog(target) mod q` for an arbitrary `target in F_p^*`
/// using progressive packed-super-moduli smoothing + Metal GPU / NEON special-q descent.
#[allow(clippy::too_many_arguments)]
pub fn compute_individual_vlog(
    target: &BigUint,
    p: &BigUint,
    q: &BigUint,
    poly: &PolySelection,
    fb: &FactorBase,
    schir: &SchirokauerCtx,
    vlogs: &mut VlogMap,
    #[cfg(target_os = "macos")] gpu_sieve: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<BigUint, String> {
    let start = Instant::now();
    let q_u64 = q.to_u64();

    // Instant fast path: if `target` already fits in u64 and every prime factor is in `vlogs`,
    // return `sum(e * vlog(r)) mod q` in nanoseconds (e.g. small generators like g = 2 or 16)!
    if let Some(t64) = target.to_u64() {
        if t64 > 1 {
            let facs = factor_u64(t64);
            let mut sum = BigUint::zero();
            let mut all_known = true;
            for (r, exp) in facs {
                if let Some(lv) = vlogs.ideal_logs.get(&IdealKey::Rational(r)) {
                    let term = lv.mod_mul(&BigUint::from_u64(exp as u64), q);
                    sum = sum.mod_add(&term, q);
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known {
                if verbose {
                    eprintln!(
                        "[nfs-descent] target {} directly known in vlog table in {:.4}s",
                        t64,
                        start.elapsed().as_secs_f64()
                    );
                }
                return Ok(sum);
            }
        }
    }

    let (r0_prime, r0_vlog) = fb
        .rat_primes
        .iter()
        .find_map(|&r| {
            let v = vlogs.ideal_logs.get(&IdealKey::Rational(r))?;
            if !v.is_zero() {
                Some((r, v.clone()))
            } else {
                None
            }
        })
        .ok_or_else(|| "no non-zero rational prime in virtual log map".to_string())?;

    let half_bits = (p.bit_len() + 1) / 2;
    let wide_bound: u64 = match half_bits {
        0..=48 => fb.lp_bound.max(1 << 16),
        49..=72 => fb.lp_bound.max(1 << 22),
        73..=96 => fb.lp_bound.max(1 << 26),
        97..=112 => fb.lp_bound.max(1 << 29),
        113..=128 => fb.lp_bound.max(1 << 30),
        _ => fb.lp_bound.max(1 << 31),
    };
    let tight_bound: u64 = fb.lp_bound.max(1 << 14).min(wide_bound);
    let mid_bound: u64 = fb.lp_bound.saturating_mul(8).max(1 << 19).min(wide_bound);
    let mid2_bound: u64 = fb.lp_bound.saturating_mul(48).max(1 << 22).min(wide_bound);

    let small_primes: Vec<u64> = fb
        .rat_primes
        .iter()
        .copied()
        .take_while(|&r| r <= 4_000)
        .collect();
    let super_mods = build_super_moduli(&small_primes);
    let fast_mods_32 = build_fast_super_moduli_32(&small_primes);
    let max_bound_big = nth_root_floor(p, 2).shl(3);
    let use_fast_u256 = p.is_odd() && p.bit_len() <= 246 && max_bound_big.bit_len() <= 127;
    let q_u128 = if q.bit_len() <= 128 {
        Some(
            (q.limbs()[0] as u128)
                | ((*q.limbs().get(1).unwrap_or(&0) as u128) << 64),
        )
    } else {
        None
    };
    let fast_p_ctx = if use_fast_u256 {
        let mont = MontCtx::<4>::new(p);
        let r0_mont = mont.to_mont(&Uint { limbs: [r0_prime, 0, 0, 0] });
        let mut p_limbs = [0u64; 4];
        for (i, &l) in p.limbs().iter().enumerate() {
            p_limbs[i] = l;
        }
        let max_b_128 = (max_bound_big.limbs()[0] as u128)
            | ((*max_bound_big.limbs().get(1).unwrap_or(&0) as u128) << 64);
        Some((mont, r0_mont, p_limbs, max_b_128))
    } else {
        None
    };
    let allow_3lp = p.bit_len() >= 150;
    let m_f64 = poly.m.to_f64();
    let f_coeffs_f64: Vec<f64> = poly
        .f
        .coeffs
        .iter()
        .map(|c| {
            let v = c.mag.to_f64();
            if c.neg { -v } else { v }
        })
        .collect();

    let large_batch_primes: Vec<u64> = if !use_fast_u256 {
        let lim = if p.bit_len() > 512 { 65_536 } else { 16_384 };
        sieve_primes(lim)
    } else {
        Vec::new()
    };
    let large_super_mods = if !use_fast_u256 {
        build_super_moduli(&large_batch_primes)
    } else {
        Vec::new()
    };
    let product_tree_batcher = if !use_fast_u256 {
        Some(ProductTreeBatcher::new(&large_batch_primes))
    } else {
        None
    };

    let found_flag = Arc::new(AtomicBool::new(false));
    let result_slot: Arc<Mutex<Option<(BigUint, Vec<(u64, u32)>, Vec<(u64, u32)>)>>> =
        Arc::new(Mutex::new(None));
    let r0_big = BigUint::from_u64(r0_prime);
    let base_rng = Rng::from_seed(seed ^ 0xD35C_E071_9988_7766);

    thread::scope(|s| {
        for tid in 0..threads.max(1) {
            let found_flag = Arc::clone(&found_flag);
            let result_slot = Arc::clone(&result_slot);
            let small_primes = &small_primes;
            let super_mods = &super_mods;
            let fast_mods_32 = &fast_mods_32;
            let large_batch_primes = &large_batch_primes;
            let large_super_mods = &large_super_mods;
            let product_tree_batcher = &product_tree_batcher;
            let max_bound_big = &max_bound_big;
            let fast_p_ctx = &fast_p_ctx;
            let r0_big = &r0_big;
            let mut rng = base_rng.derive(tid as u64 + 1);

            s.spawn(move || {
                let e_init = BigUint::random_below(q, &mut rng);
                let z_init = target.mod_mul(&r0_big.mod_pow(&e_init, p), p);

                if let Some((mont, r0_mont, p_limbs, max_b_128)) = fast_p_ctx {
                    // Ultra-fast 100% ZERO-heap-allocation Lehmer+u128 + MontCtx<4> + Barrett32 smoothing!
                    let mut z_mont = mont.to_mont(&Uint::<4>::from_biguint(&z_init));
                    for step in 0..2_000_000u64 {
                        if found_flag.load(Ordering::Relaxed) {
                            return;
                        }
                        let cur_bound = if step < 3_000 {
                            tight_bound
                        } else if step < 25_000 {
                            mid_bound
                        } else if step < 80_000 {
                            mid2_bound
                        } else {
                            wide_bound
                        };
                        let relax_cof = step >= 80_000;
                        let z_raw = mont.from_mont(&z_mont);
                        let (cands, n_cands) =
                            rational_reconstruct_u256_to_u128(&z_raw.limbs, p_limbs, *max_b_128);
                        for idx in 0..n_cands {
                            let (u_neg, u_mag, v_mag) = cands[idx];
                            if u_mag == 0 || v_mag == 0 {
                                continue;
                            }
                            if let Some((uf, vf)) = try_factor_smooth_pair_u128(
                                u_mag,
                                v_mag,
                                fast_mods_32,
                                cur_bound,
                                half_bits,
                                relax_cof,
                                q_u64,
                                q_u128,
                            ) {
                                // Exact BigUint verification (runs ONCE on winning candidate!)
                                let z_big = z_raw.to_biguint();
                                let v_big = BigUint::from_u128(v_mag);
                                let u_signed = BigInt::from_parts(u_neg, BigUint::from_u128(u_mag));
                                if z_big.mod_mul(&v_big, p) == u_signed.rem_mod(p) {
                                    let e_win = e_init.mod_add(&BigUint::from_u64(step), q);
                                    let mut guard = result_slot.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((e_win, uf, vf));
                                        found_flag.store(true, Ordering::Release);
                                    }
                                    return;
                                }
                            }
                        }
                        z_mont = mont.mont_mul(&z_mont, r0_mont);
                    }
                } else {
                    // 247..1024-bit Initial Splitting via Bernstein Product-Tree Batch Smoothness +
                    // Stage-1 Pollard P-1 + Suyama Montgomery-Curve Stage-1 ECM!
                    let batcher = product_tree_batcher.as_ref().unwrap();
                    let ecm_b1: u64 = if p.bit_len() > 512 { 10_000 } else { 2_500 };
                    let ecm_curves: usize = if p.bit_len() > 512 { 12 } else { 4 };
                    let mut z = z_init;
                    const BATCH_STEPS: u64 = 32;
                    let mut step = 0u64;
                    while step < 500_000u64 {
                        if found_flag.load(Ordering::Relaxed) {
                            return;
                        }
                        let cur_bound = if step < 450 {
                            tight_bound
                        } else if step < 2_200 {
                            mid_bound
                        } else {
                            wide_bound
                        };
                        let max_cof_bits = if allow_3lp {
                            (3 * (64 - cur_bound.leading_zeros() as usize)).min(256)
                        } else {
                            (2 * (64 - cur_bound.leading_zeros() as usize)).min(160)
                        };

                        let mut batch_meta: Vec<(u64, BigUint, BigInt, BigUint)> =
                            Vec::with_capacity((BATCH_STEPS as usize) * 3);
                        let mut u_mags: Vec<BigUint> = Vec::with_capacity((BATCH_STEPS as usize) * 3);
                        let mut v_mags: Vec<BigUint> = Vec::with_capacity((BATCH_STEPS as usize) * 3);

                        for _ in 0..BATCH_STEPS {
                            let cands = rational_reconstruct_with_bound(&z, p, max_bound_big);
                            for (u_signed, v_mag) in cands {
                                if !u_signed.is_zero() && !v_mag.is_zero() {
                                    u_mags.push(u_signed.mag.clone());
                                    v_mags.push(v_mag.clone());
                                    batch_meta.push((step, z.clone(), u_signed, v_mag));
                                }
                            }
                            z = z.mod_mul(r0_big, p);
                            step += 1;
                        }
                        if batch_meta.is_empty() {
                            continue;
                        }

                        // Batch-strip ALL primes <= 16k..65k in O(M log^2 M) using Bernstein's product tree!
                        let u_res = batcher.batch_smooth_residues(&u_mags);
                        let v_res = batcher.batch_smooth_residues(&v_mags);

                        for idx in 0..batch_meta.len() {
                            if found_flag.load(Ordering::Relaxed) {
                                return;
                            }
                            let (u_smooth, u_rough) = &u_res[idx];
                            let (v_smooth, v_rough) = &v_res[idx];
                            if u_rough.bit_len() > max_cof_bits || v_rough.bit_len() > max_cof_bits {
                                continue;
                            }
                            let Some(u_rf) = factor_smooth_biguint(
                                u_rough,
                                cur_bound,
                                ecm_b1,
                                ecm_curves,
                                seed ^ (idx as u64) ^ (step << 16),
                            ) else {
                                continue;
                            };
                            if u_rf.iter().any(|&(fp, _)| q_u64 == Some(fp)) {
                                continue;
                            }
                            let Some(v_rf) = factor_smooth_biguint(
                                v_rough,
                                cur_bound,
                                ecm_b1,
                                ecm_curves,
                                seed ^ ((idx as u64) << 8) ^ (step << 16) ^ 0x55AA,
                            ) else {
                                continue;
                            };
                            if v_rf.iter().any(|&(fp, _)| q_u64 == Some(fp)) {
                                continue;
                            }
                            let Some(mut uf) = try_factor_smooth(
                                u_smooth,
                                large_batch_primes,
                                large_super_mods,
                                cur_bound,
                                q_u64,
                                q,
                                false,
                                false,
                            ) else {
                                continue;
                            };
                            let Some(mut vf) = try_factor_smooth(
                                v_smooth,
                                large_batch_primes,
                                large_super_mods,
                                cur_bound,
                                q_u64,
                                q,
                                false,
                                false,
                            ) else {
                                continue;
                            };
                            uf.extend(u_rf);
                            vf.extend(v_rf);
                            let (win_step, ref win_z, ref u_signed, ref v_mag) = batch_meta[idx];
                            if win_z.mod_mul(v_mag, p) == u_signed.rem_mod(p) {
                                let e_win = e_init.mod_add(&BigUint::from_u64(win_step), q);
                                let mut guard = result_slot.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some((e_win, uf, vf));
                                    found_flag.store(true, Ordering::Release);
                                }
                                return;
                            }
                        }
                    }
                    let _ = (small_primes, super_mods);
                }
            });
        }
    });

    let (e, u_factors, v_factors) = result_slot
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| "individual log smoothing failed to find a smooth rational reconstruction".to_string())?;

    if verbose {
        let max_u = u_factors.iter().map(|&(r, _)| r).max().unwrap_or(1);
        let max_v = v_factors.iter().map(|&(r, _)| r).max().unwrap_or(1);
        eprintln!(
            "[nfs-descent] smoothed target in {:.3}s (max prime: {})",
            start.elapsed().as_secs_f64(),
            max_u.max(max_v)
        );
    }

    let mut alg_primes: Vec<u64> = fb.alg_ideals.iter().map(|&(r, _, _)| r).collect();
    alg_primes.extend_from_slice(&fb.alg_proj_primes);
    alg_primes.sort_unstable();
    alg_primes.dedup();
    let trial_fb = DescentTrialFb {
        rat_super: build_super_moduli(&fb.rat_primes),
        rat_primes: fb.rat_primes.clone(),
        alg_super: build_super_moduli(&alg_primes),
        alg_primes,
    };

    let mut visiting = HashSet::new();
    let mut u_log = BigUint::zero();
    for (r, exp) in u_factors {
        let lv = descend_ideal(
            IdealKey::Rational(r),
            poly,
            fb,
            schir,
            vlogs,
            &trial_fb,
            m_f64,
            &f_coeffs_f64,
            #[cfg(target_os = "macos")]
            gpu_sieve,
            &mut visiting,
            threads,
            0,
        )?;
        let term = lv.mod_mul(&BigUint::from_u64(exp as u64), q);
        u_log = u_log.mod_add(&term, q);
    }

    let mut v_log = BigUint::zero();
    for (r, exp) in v_factors {
        let lv = descend_ideal(
            IdealKey::Rational(r),
            poly,
            fb,
            schir,
            vlogs,
            &trial_fb,
            m_f64,
            &f_coeffs_f64,
            #[cfg(target_os = "macos")]
            gpu_sieve,
            &mut visiting,
            threads,
            0,
        )?;
        let term = lv.mod_mul(&BigUint::from_u64(exp as u64), q);
        v_log = v_log.mod_add(&term, q);
    }

    let e_r0 = e.mod_mul(&r0_vlog, q);
    let target_vlog = u_log.mod_sub(&v_log, q).mod_sub(&e_r0, q);
    Ok(target_vlog)
}

/// Recover `x in [0, q)` with `g^x ≡ y (mod p)` from the virtual log map!
#[allow(clippy::too_many_arguments)]
pub fn solve_individual_dlp(
    p: &BigUint,
    g: &BigUint,
    q: &BigUint,
    y: &BigUint,
    poly: &PolySelection,
    fb: &FactorBase,
    schir: &SchirokauerCtx,
    vlogs: &mut VlogMap,
    #[cfg(target_os = "macos")] gpu_sieve: Option<&crate::metal::sieve_gpu::MetalSieveEngine>,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<BigUint, String> {
    let vg = compute_individual_vlog(
        g,
        p,
        q,
        poly,
        fb,
        schir,
        vlogs,
        #[cfg(target_os = "macos")]
        gpu_sieve,
        threads,
        seed ^ 1,
        verbose,
    )?;
    if vg.is_zero() {
        return Err("virtual logarithm of generator g is 0 mod q (degenerate kernel)".to_string());
    }
    let vy = compute_individual_vlog(
        y,
        p,
        q,
        poly,
        fb,
        schir,
        vlogs,
        #[cfg(target_os = "macos")]
        gpu_sieve,
        threads,
        seed ^ 2,
        verbose,
    )?;

    let (gcd_vg, vg_inv) = vg.ext_gcd_mod(q);
    if !gcd_vg.is_one() {
        return Err("vlog(g) is not invertible mod q".to_string());
    }
    let x = vy.mod_mul(&vg_inv, q);
    if g.mod_pow(&x, p) != *y {
        return Err(format!(
            "individual logarithm verification failed: g^x mod p != y (x = {})",
            x
        ));
    }
    Ok(x)
}
