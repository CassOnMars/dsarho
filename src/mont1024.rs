//! Hyper-optimized 1024-bit (16 x u64 limb) Montgomery multiplication kernels.
//!
//! Provides:
//! - `Mont1024Ctx`: Precomputed 1024-bit Montgomery context with full-width `-p^{-1} mod 2^1024`
//!   and 2-level subtractive Karatsuba factor trees (`KaraFactor16`).
//! - `mont_mul_kara_rust`: Portable 2-level subtractive Karatsuba + 1-step Full-REDC
//!   (408 `64x64->128` muls vs 528 for schoolbook CIOS — primary kernel on non-`aarch64` CPUs).
//! - `mont_mul_cios_reg`: Zero-spill register-resident `aarch64` CIOS (all 16 accumulators
//!   permanently in GPRs, zero stack stores inside the loop).
//! - `neon`: Radix-2^28 (37-limb) 2-way SIMD types (`Radix28x2`) bit-for-bit compatible with
//!   standard `Uint<16>` Montgomery state `x * 2^1024 mod p`, backing `mont1024_asm`.

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint, sub_raw};

/// Precomputed 2-level subtractive Karatsuba tree for a 16-limb operand `b`.
/// Eliminates all operand-side difference/sign computations in the hot loop.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct KaraFactor16 {
    pub limbs: [u64; 16],
    pub lo_diff: [u64; 4],
    pub hi_diff: [u64; 4],
    pub mid: [u64; 8],
    pub mid_diff: [u64; 4],
    pub neg_top: bool,
    pub neg_lo: bool,
    pub neg_hi: bool,
    pub neg_mid: bool,
}

impl KaraFactor16 {
    pub fn new(limbs: [u64; 16]) -> Self {
        let lo0: [u64; 4] = limbs[0..4].try_into().unwrap();
        let lo1: [u64; 4] = limbs[4..8].try_into().unwrap();
        let hi0: [u64; 4] = limbs[8..12].try_into().unwrap();
        let hi1: [u64; 4] = limbs[12..16].try_into().unwrap();
        let lo: [u64; 8] = limbs[0..8].try_into().unwrap();
        let hi: [u64; 8] = limbs[8..16].try_into().unwrap();

        let (lo_diff, neg_lo) = abs_diff_4(&lo0, &lo1);
        let (hi_diff, neg_hi) = abs_diff_4(&hi0, &hi1);
        let (mid, neg_top) = abs_diff_8(&lo, &hi);
        let m0: [u64; 4] = mid[0..4].try_into().unwrap();
        let m1: [u64; 4] = mid[4..8].try_into().unwrap();
        let (mid_diff, neg_mid) = abs_diff_4(&m0, &m1);

        Self {
            limbs,
            lo_diff,
            hi_diff,
            mid,
            mid_diff,
            neg_top,
            neg_lo,
            neg_hi,
            neg_mid,
        }
    }
}

/// Precomputed 1024-bit Montgomery context with full-width inverse and Karatsuba trees.
#[derive(Clone, Debug)]
pub struct Mont1024Ctx {
    pub base: MontCtx<16>,
    pub p_kara: KaraFactor16,
    /// `-p^{-1} mod 2^1024`
    pub p_inv_full: [u64; 16],
    pub p_inv_lo_diff: [u64; 4],
    pub p_inv_lo_neg: bool,
}

impl Mont1024Ctx {
    pub fn new(p_big: &BigUint) -> Self {
        let base = MontCtx::<16>::new(p_big);
        let p_kara = KaraFactor16::new(base.p.limbs);

        let r = BigUint::one().shl(1024);
        let (g, inv) = p_big.ext_gcd_mod(&r);
        debug_assert!(g.is_one());
        let neg_inv = if inv.is_zero() {
            BigUint::zero()
        } else {
            r.sub(&inv)
        };
        let p_inv_full = Uint::<16>::from_biguint(&neg_inv).limbs;
        debug_assert_eq!(p_inv_full[0], base.p_inv);

        let pi0: [u64; 4] = p_inv_full[0..4].try_into().unwrap();
        let pi1: [u64; 4] = p_inv_full[4..8].try_into().unwrap();
        let (p_inv_lo_diff, p_inv_lo_neg) = abs_diff_4(&pi0, &pi1);

        Self {
            base,
            p_kara,
            p_inv_full,
            p_inv_lo_diff,
            p_inv_lo_neg,
        }
    }

    /// Portable 2-level subtractive Karatsuba + 1-step Full-REDC Montgomery multiplication
    /// (408 `64x64->128` muls vs 528 for schoolbook CIOS).
    #[inline(always)]
    pub fn mont_mul_kara_rust(&self, a: &Uint<16>, b: &KaraFactor16) -> Uint<16> {
        let t = mul_16x16_kara_precomp(&a.limbs, b);
        let t_lo: &[u64; 16] = t[0..16].try_into().unwrap();
        let m = mul_lo_16x16_precomp(
            t_lo,
            &self.p_inv_full,
            &self.p_inv_lo_diff,
            self.p_inv_lo_neg,
        );
        let u = mul_16x16_kara_precomp(&m, &self.p_kara);

        let mut or_lo = 0u64;
        let mut i = 0;
        while i < 16 {
            or_lo |= t[i];
            i += 1;
        }
        let mut carry = (or_lo != 0) as u64;
        let mut res = [0u64; 16];
        let mut i = 0;
        while i < 16 {
            let (s1, c1) = t[16 + i].overflowing_add(u[16 + i]);
            let (s2, c2) = s1.overflowing_add(carry);
            res[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        let (diff, borrow) = sub_raw(&res, &self.base.p.limbs);
        let keep_res = (carry == 0) & (borrow != 0);
        let mask = 0u64.wrapping_sub(keep_res as u64);
        let mut out = [0u64; 16];
        let mut j = 0;
        while j < 16 {
            out[j] = (res[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    /// Zero-spill register-resident `aarch64` 16-limb CIOS (all 16 accumulators in GPRs).
    #[inline(always)]
    pub fn mont_mul_cios_reg(&self, a: &Uint<16>, b: &Uint<16>) -> Uint<16> {
        #[cfg(target_arch = "aarch64")]
        {
            mont_mul_cios_16_aarch64_reg(&a.limbs, &b.limbs, &self.base.p.limbs, self.base.p_inv)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.base.mont_mul(a, b)
        }
    }
}

#[inline(always)]
fn abs_diff_4(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let (d_ab, borrow) = sub_raw(a, b);
    let (d_ba, _) = sub_raw(b, a);
    let neg = borrow != 0;
    let mask = 0u64.wrapping_sub(neg as u64);
    (
        [
            (d_ba[0] & mask) | (d_ab[0] & !mask),
            (d_ba[1] & mask) | (d_ab[1] & !mask),
            (d_ba[2] & mask) | (d_ab[2] & !mask),
            (d_ba[3] & mask) | (d_ab[3] & !mask),
        ],
        neg,
    )
}

#[inline(always)]
fn abs_diff_8(a: &[u64; 8], b: &[u64; 8]) -> ([u64; 8], bool) {
    let (d_ab, borrow) = sub_raw(a, b);
    let (d_ba, _) = sub_raw(b, a);
    let neg = borrow != 0;
    let mask = 0u64.wrapping_sub(neg as u64);
    let mut out = [0u64; 8];
    let mut i = 0;
    while i < 8 {
        out[i] = (d_ba[i] & mask) | (d_ab[i] & !mask);
        i += 1;
    }
    (out, neg)
}

#[inline(always)]
fn mul_4x4(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut r = [0u64; 8];

    let a0 = a[0] as u128;
    let p = a0 * (b[0] as u128);
    r[0] = p as u64;
    let c = p >> 64;
    let p = a0 * (b[1] as u128) + c;
    r[1] = p as u64;
    let c = p >> 64;
    let p = a0 * (b[2] as u128) + c;
    r[2] = p as u64;
    let c = p >> 64;
    let p = a0 * (b[3] as u128) + c;
    r[3] = p as u64;
    r[4] = (p >> 64) as u64;

    let a1 = a[1] as u128;
    let p = (r[1] as u128) + a1 * (b[0] as u128);
    r[1] = p as u64;
    let c = p >> 64;
    let p = (r[2] as u128) + a1 * (b[1] as u128) + c;
    r[2] = p as u64;
    let c = p >> 64;
    let p = (r[3] as u128) + a1 * (b[2] as u128) + c;
    r[3] = p as u64;
    let c = p >> 64;
    let p = (r[4] as u128) + a1 * (b[3] as u128) + c;
    r[4] = p as u64;
    r[5] = (p >> 64) as u64;

    let a2 = a[2] as u128;
    let p = (r[2] as u128) + a2 * (b[0] as u128);
    r[2] = p as u64;
    let c = p >> 64;
    let p = (r[3] as u128) + a2 * (b[1] as u128) + c;
    r[3] = p as u64;
    let c = p >> 64;
    let p = (r[4] as u128) + a2 * (b[2] as u128) + c;
    r[4] = p as u64;
    let c = p >> 64;
    let p = (r[5] as u128) + a2 * (b[3] as u128) + c;
    r[5] = p as u64;
    r[6] = (p >> 64) as u64;

    let a3 = a[3] as u128;
    let p = (r[3] as u128) + a3 * (b[0] as u128);
    r[3] = p as u64;
    let c = p >> 64;
    let p = (r[4] as u128) + a3 * (b[1] as u128) + c;
    r[4] = p as u64;
    let c = p >> 64;
    let p = (r[5] as u128) + a3 * (b[2] as u128) + c;
    r[5] = p as u64;
    let c = p >> 64;
    let p = (r[6] as u128) + a3 * (b[3] as u128) + c;
    r[6] = p as u64;
    r[7] = (p >> 64) as u64;

    r
}

#[inline(always)]
fn mul_8x8_kara_precomp(
    a: &[u64; 8],
    b: &[u64; 8],
    b_diff: &[u64; 4],
    neg_b: bool,
) -> [u64; 16] {
    let a0: &[u64; 4] = a[0..4].try_into().unwrap();
    let a1: &[u64; 4] = a[4..8].try_into().unwrap();
    let b0: &[u64; 4] = b[0..4].try_into().unwrap();
    let b1: &[u64; 4] = b[4..8].try_into().unwrap();

    let (a_diff, neg_a) = abs_diff_4(a0, a1);

    let z0 = mul_4x4(a0, b0);
    let z2 = mul_4x4(a1, b1);
    let zm = mul_4x4(&a_diff, b_diff);

    let mut mid = [0u64; 8];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 8 {
        let (s1, c1) = z0[i].overflowing_add(z2[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        mid[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
        i += 1;
    }

    if neg_a == neg_b {
        let mut borrow = 0u64;
        let mut i = 0;
        while i < 8 {
            let (d1, b1) = mid[i].overflowing_sub(zm[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            mid[i] = d2;
            borrow = (b1 as u64) + (b2 as u64);
            i += 1;
        }
        carry -= borrow;
    } else {
        let mut c = 0u64;
        let mut i = 0;
        while i < 8 {
            let (s1, c1) = mid[i].overflowing_add(zm[i]);
            let (s2, c2) = s1.overflowing_add(c);
            mid[i] = s2;
            c = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        carry += c;
    }

    let mut out = [0u64; 16];
    out[0] = z0[0];
    out[1] = z0[1];
    out[2] = z0[2];
    out[3] = z0[3];

    let mut c = 0u64;
    let mut i = 0;
    while i < 4 {
        let (s1, c1) = z0[4 + i].overflowing_add(mid[i]);
        let (s2, c2) = s1.overflowing_add(c);
        out[4 + i] = s2;
        c = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    let mut i = 0;
    while i < 4 {
        let (s1, c1) = z2[i].overflowing_add(mid[4 + i]);
        let (s2, c2) = s1.overflowing_add(c);
        out[8 + i] = s2;
        c = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    c += carry;
    let mut i = 0;
    while i < 4 {
        let (s, c1) = z2[4 + i].overflowing_add(c);
        out[12 + i] = s;
        c = c1 as u64;
        i += 1;
    }

    out
}

#[inline(always)]
fn mul_16x16_kara_precomp(a: &[u64; 16], b: &KaraFactor16) -> [u64; 32] {
    let a_lo: &[u64; 8] = a[0..8].try_into().unwrap();
    let a_hi: &[u64; 8] = a[8..16].try_into().unwrap();
    let b_lo: &[u64; 8] = b.limbs[0..8].try_into().unwrap();
    let b_hi: &[u64; 8] = b.limbs[8..16].try_into().unwrap();

    let (a_diff, neg_a) = abs_diff_8(a_lo, a_hi);

    let z0 = mul_8x8_kara_precomp(a_lo, b_lo, &b.lo_diff, b.neg_lo);
    let z2 = mul_8x8_kara_precomp(a_hi, b_hi, &b.hi_diff, b.neg_hi);
    let zm = mul_8x8_kara_precomp(&a_diff, &b.mid, &b.mid_diff, b.neg_mid);

    let mut mid = [0u64; 16];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 16 {
        let (s1, c1) = z0[i].overflowing_add(z2[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        mid[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
        i += 1;
    }

    if neg_a == b.neg_top {
        let mut borrow = 0u64;
        let mut i = 0;
        while i < 16 {
            let (d1, b1) = mid[i].overflowing_sub(zm[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            mid[i] = d2;
            borrow = (b1 as u64) + (b2 as u64);
            i += 1;
        }
        carry -= borrow;
    } else {
        let mut c = 0u64;
        let mut i = 0;
        while i < 16 {
            let (s1, c1) = mid[i].overflowing_add(zm[i]);
            let (s2, c2) = s1.overflowing_add(c);
            mid[i] = s2;
            c = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        carry += c;
    }

    let mut out = [0u64; 32];
    let mut i = 0;
    while i < 8 {
        out[i] = z0[i];
        i += 1;
    }

    let mut c = 0u64;
    let mut i = 0;
    while i < 8 {
        let (s1, c1) = z0[8 + i].overflowing_add(mid[i]);
        let (s2, c2) = s1.overflowing_add(c);
        out[8 + i] = s2;
        c = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        let (s1, c1) = z2[i].overflowing_add(mid[8 + i]);
        let (s2, c2) = s1.overflowing_add(c);
        out[16 + i] = s2;
        c = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    c += carry;
    let mut i = 0;
    while i < 8 {
        let (s, c1) = z2[8 + i].overflowing_add(c);
        out[24 + i] = s;
        c = c1 as u64;
        i += 1;
    }
    out
}

#[inline(always)]
fn mul_lo_8x8(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
    let mut r = [0u64; 8];
    let mut i = 0;
    while i < 8 {
        let ai = a[i] as u128;
        let mut carry = 0u128;
        let lim = 8 - i;
        let mut j = 0;
        while j < lim {
            let p = (r[i + j] as u128) + ai * (b[j] as u128) + carry;
            r[i + j] = p as u64;
            carry = p >> 64;
            j += 1;
        }
        i += 1;
    }
    r
}

#[inline(always)]
fn mul_lo_16x16_precomp(
    a: &[u64; 16],
    b: &[u64; 16],
    b_lo_diff: &[u64; 4],
    b_lo_neg: bool,
) -> [u64; 16] {
    let a0: &[u64; 8] = a[0..8].try_into().unwrap();
    let a1: &[u64; 8] = a[8..16].try_into().unwrap();
    let b0: &[u64; 8] = b[0..8].try_into().unwrap();
    let b1: &[u64; 8] = b[8..16].try_into().unwrap();

    let mut lo = mul_8x8_kara_precomp(a0, b0, b_lo_diff, b_lo_neg);
    let c1 = mul_lo_8x8(a0, b1);
    let c2 = mul_lo_8x8(a1, b0);

    let mut carry = 0u64;
    let mut i = 0;
    while i < 8 {
        let (s1, k1) = lo[8 + i].overflowing_add(c1[i]);
        let (s2, k2) = s1.overflowing_add(c2[i]);
        let (s3, k3) = s2.overflowing_add(carry);
        lo[8 + i] = s3;
        carry = (k1 as u64) + (k2 as u64) + (k3 as u64);
        i += 1;
    }
    lo
}

/// Zero-spill, register-resident `aarch64` 16-limb CIOS Montgomery multiplication.
/// Holds all 16 accumulator limbs `t0..t15` permanently in GPRs across all 16 iterations.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn mont_mul_cios_16_aarch64_reg(
    a: &[u64; 16],
    b: &[u64; 16],
    p: &[u64; 16],
    p_inv: u64,
) -> Uint<16> {
    use core::arch::asm;

    let mut out = [0u64; 16];
    let t_hi: u64;
    let ap = a.as_ptr();
    let cnt: u64 = 16;

    unsafe {
        asm!(
            "mov {t0}, xzr",  "mov {t1}, xzr",  "mov {t2}, xzr",  "mov {t3}, xzr",
            "mov {t4}, xzr",  "mov {t5}, xzr",  "mov {t6}, xzr",  "mov {t7}, xzr",
            "mov {t8}, xzr",  "mov {t9}, xzr",  "mov {t10}, xzr", "mov {t11}, xzr",
            "mov {t12}, xzr", "mov {t13}, xzr", "mov {t14}, xzr", "mov {t15}, xzr",
            "mov {thi}, xzr",

            "2:",
            "ldr {ai}, [{ap}], #8",

            // Multiply Pass 1: t[0..16] += lo(ai * b[0..16])
            "ldp {b0}, {b1}, [{bp}, #0]",   "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adds {t0}, {t0}, {b0}",  "adcs {t1}, {t1}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #16]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t2}, {t2}, {b0}",  "adcs {t3}, {t3}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #32]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t4}, {t4}, {b0}",  "adcs {t5}, {t5}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #48]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t6}, {t6}, {b0}",  "adcs {t7}, {t7}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #64]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t8}, {t8}, {b0}",  "adcs {t9}, {t9}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #80]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t10}, {t10}, {b0}", "adcs {t11}, {t11}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #96]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t12}, {t12}, {b0}", "adcs {t13}, {t13}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #112]", "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t14}, {t14}, {b0}", "adcs {t15}, {t15}, {b1}",
            "adc  {thi}, {thi}, xzr",

            // Multiply Pass 2: t[1..16], thi += hi(ai * b[0..16])
            "ldp {b0}, {b1}, [{bp}, #0]",   "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adds {t1}, {t1}, {b0}",  "adcs {t2}, {t2}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #16]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t3}, {t3}, {b0}",  "adcs {t4}, {t4}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #32]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t5}, {t5}, {b0}",  "adcs {t6}, {t6}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #48]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t7}, {t7}, {b0}",  "adcs {t8}, {t8}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #64]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t9}, {t9}, {b0}",  "adcs {t10}, {t10}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #80]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t11}, {t11}, {b0}", "adcs {t12}, {t12}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #96]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t13}, {t13}, {b0}", "adcs {t14}, {t14}, {b1}",
            "ldp {b0}, {b1}, [{bp}, #112]", "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t15}, {t15}, {b0}", "adcs {thi}, {thi}, {b1}",
            "adc  {thi2}, xzr, xzr",

            "mul {ai}, {t0}, {pinv}",

            // Reduce Pass 1: t[0..16], thi, thi2 += lo(m * p[0..16])
            "ldp {b0}, {b1}, [{pp}, #0]",   "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "cmn  {t0}, {b0}",        "adcs {t1}, {t1}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #16]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t2}, {t2}, {b0}",  "adcs {t3}, {t3}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #32]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t4}, {t4}, {b0}",  "adcs {t5}, {t5}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #48]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t6}, {t6}, {b0}",  "adcs {t7}, {t7}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #64]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t8}, {t8}, {b0}",  "adcs {t9}, {t9}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #80]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t10}, {t10}, {b0}", "adcs {t11}, {t11}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #96]",  "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t12}, {t12}, {b0}", "adcs {t13}, {t13}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #112]", "mul {b0}, {ai}, {b0}", "mul {b1}, {ai}, {b1}", "adcs {t14}, {t14}, {b0}", "adcs {t15}, {t15}, {b1}",
            "adcs {thi}, {thi}, xzr",
            "adc  {thi2}, {thi2}, xzr",

            // Reduce Pass 2: t[0..16] = (t[1..16], thi) + hi(m * p[0..16])
            "ldp {b0}, {b1}, [{pp}, #0]",   "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adds {t0}, {t1}, {b0}",   "adcs {t1}, {t2}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #16]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t2}, {t3}, {b0}",   "adcs {t3}, {t4}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #32]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t4}, {t5}, {b0}",   "adcs {t5}, {t6}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #48]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t6}, {t7}, {b0}",   "adcs {t7}, {t8}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #64]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t8}, {t9}, {b0}",   "adcs {t9}, {t10}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #80]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t10}, {t11}, {b0}", "adcs {t11}, {t12}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #96]",  "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t12}, {t13}, {b0}", "adcs {t13}, {t14}, {b1}",
            "ldp {b0}, {b1}, [{pp}, #112]", "umulh {b0}, {ai}, {b0}", "umulh {b1}, {ai}, {b1}", "adcs {t14}, {t15}, {b0}", "adcs {t15}, {thi}, {b1}",
            "adc  {thi}, {thi2}, xzr",

            "sub {cnt}, {cnt}, #1",
            "cbnz {cnt}, 2b",

            "stp {t0}, {t1}, [{outp}, #0]",   "stp {t2}, {t3}, [{outp}, #16]",
            "stp {t4}, {t5}, [{outp}, #32]",  "stp {t6}, {t7}, [{outp}, #48]",
            "stp {t8}, {t9}, [{outp}, #64]",  "stp {t10}, {t11}, [{outp}, #80]",
            "stp {t12}, {t13}, [{outp}, #96]", "stp {t14}, {t15}, [{outp}, #112]",

            ap = inout(reg) ap => _,
            bp = in(reg) b.as_ptr(),
            pp = in(reg) p.as_ptr(),
            outp = in(reg) out.as_mut_ptr(),
            pinv = in(reg) p_inv,
            cnt = inout(reg) cnt => _,
            thi = out(reg) t_hi,
            thi2 = out(reg) _,
            ai = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            t4 = out(reg) _,
            t5 = out(reg) _,
            t6 = out(reg) _,
            t7 = out(reg) _,
            t8 = out(reg) _,
            t9 = out(reg) _,
            t10 = out(reg) _,
            t11 = out(reg) _,
            t12 = out(reg) _,
            t13 = out(reg) _,
            t14 = out(reg) _,
            t15 = out(reg) _,
            options(nostack),
        );
    }

    let (diff, borrow) = sub_raw(&out, p);
    let keep_t = (t_hi == 0) & (borrow != 0);
    let mask = 0u64.wrapping_sub(keep_t as u64);
    let mut res = [0u64; 16];
    let mut j = 0;
    while j < 16 {
        res[j] = (out[j] & mask) | (diff[j] & !mask);
        j += 1;
    }
    Uint { limbs: res }
}

/// Radix-2^28 (37-limb) 2-way NEON types for `aarch64`.
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use core::arch::aarch64::*;

    pub const LIMBS_28: usize = 37;
    pub const MASK28: u32 = (1u32 << 28) - 1;

    /// Convert canonical 16 x u64 (1024-bit) integer into 37 x 28-bit limbs.
    #[inline]
    pub fn u64x16_to_r28(x: &[u64; 16]) -> [u32; LIMBS_28] {
        let mut out = [0u32; LIMBS_28];
        for i in 0..LIMBS_28 {
            let bit = i * 28;
            let w = bit / 64;
            let s = bit % 64;
            let lo = x[w] >> s;
            let hi = if s > 36 && w + 1 < 16 {
                x[w + 1] << (64 - s)
            } else {
                0
            };
            out[i] = ((lo | hi) as u32) & MASK28;
        }
        out
    }

    /// Convert canonical 37 x 28-bit limbs back to 16 x u64 (1024-bit).
    #[inline]
    pub fn r28_to_u64x16(r: &[u32; LIMBS_28]) -> [u64; 16] {
        let mut out = [0u64; 16];
        for i in 0..LIMBS_28 {
            let bit = i * 28;
            let w = bit / 64;
            let s = bit % 64;
            let v = r[i] as u64;
            out[w] |= v << s;
            if s > 36 && w + 1 < 16 {
                out[w + 1] |= v >> (64 - s);
            }
        }
        out
    }

    /// 2-way packed radix-2^28 state (lane 0 = walk 0, lane 1 = walk 1).
    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct Radix28x2 {
        pub limbs: [uint32x2_t; LIMBS_28],
    }

    impl Radix28x2 {
        #[inline]
        pub fn pack(a: &[u32; LIMBS_28], b: &[u32; LIMBS_28]) -> Self {
            unsafe {
                let mut limbs = [vdup_n_u32(0); LIMBS_28];
                for i in 0..LIMBS_28 {
                    let arr = [a[i], b[i]];
                    limbs[i] = vld1_u32(arr.as_ptr());
                }
                Self { limbs }
            }
        }

        #[inline]
        pub fn unpack(&self) -> ([u32; LIMBS_28], [u32; LIMBS_28]) {
            unsafe {
                let mut a = [0u32; LIMBS_28];
                let mut b = [0u32; LIMBS_28];
                for i in 0..LIMBS_28 {
                    a[i] = vget_lane_u32::<0>(self.limbs[i]);
                    b[i] = vget_lane_u32::<1>(self.limbs[i]);
                }
                (a, b)
            }
        }

        #[inline(always)]
        pub fn unpack_lane0(&self) -> [u32; LIMBS_28] {
            unsafe {
                let mut a = [0u32; LIMBS_28];
                for i in 0..LIMBS_28 {
                    a[i] = vget_lane_u32::<0>(self.limbs[i]);
                }
                a
            }
        }

        #[inline(always)]
        pub fn unpack_lane1(&self) -> [u32; LIMBS_28] {
            unsafe {
                let mut b = [0u32; LIMBS_28];
                for i in 0..LIMBS_28 {
                    b[i] = vget_lane_u32::<1>(self.limbs[i]);
                }
                b
            }
        }

        #[inline(always)]
        pub fn set_lane0(&mut self, a: &[u32; LIMBS_28]) {
            unsafe {
                for i in 0..LIMBS_28 {
                    self.limbs[i] = vset_lane_u32::<0>(a[i], self.limbs[i]);
                }
            }
        }

        #[inline(always)]
        pub fn set_lane1(&mut self, b: &[u32; LIMBS_28]) {
            unsafe {
                for i in 0..LIMBS_28 {
                    self.limbs[i] = vset_lane_u32::<1>(b[i], self.limbs[i]);
                }
            }
        }

        /// Extract bits 64..69 of each lane (identical to `u64x16.limbs[1] & 31`).
        /// Bit 64 = limb 2, bit 8 (since 2 * 28 = 56, 64 - 56 = 8).
        #[inline(always)]
        pub fn partition_indices(&self) -> (usize, usize) {
            unsafe {
                let l2 = self.limbs[2];
                let k0 = ((vget_lane_u32::<0>(l2) >> 8) & 31) as usize;
                let k1 = ((vget_lane_u32::<1>(l2) >> 8) & 31) as usize;
                (k0, k1)
            }
        }

        /// Extract low 56 bits of each lane (covers DP masks up to 56 bits, identical to `u64x16.limbs[0]`).
        #[inline(always)]
        pub fn low56(&self) -> (u64, u64) {
            unsafe {
                let l0 = self.limbs[0];
                let l1 = self.limbs[1];
                let v0 = (vget_lane_u32::<0>(l0) as u64) | ((vget_lane_u32::<0>(l1) as u64) << 28);
                let v1 = (vget_lane_u32::<1>(l0) as u64) | ((vget_lane_u32::<1>(l1) as u64) << 28);
                (v0, v1)
            }
        }
    }
}
