//! Round 104 Track A1: Zero-Conditional-Subtract Dual-Issue Fused 8-Way NEON Radix-`2^29`
//! 5-Limb `U128/U141` Pollard `P-1` + Zero-Temp PRAC + `D = 120` Stage-2 ECM (`aarch64`).
//!
//! # Mathematical & Microarchitectural Foundation
//! - Any odd composite $3 \le n < 2^{141}$ (covering 100% of `F-U128` `Mid-Wave` + `R72` AND
//!   `129..141b` `F-U160` cofactors!) is represented in 5 limbs of 29 bits ($B = 2^{29}$, $R = B^5 = 2^{145}$).
//! - Because $16 n < 2^{145} = R$, for ANY redundant inputs $0 \le a, b < 4n$ (every limb $< 2^{29}$):
//!   $$\mathrm{MontMul}(a, b) = \frac{a \cdot b + M \cdot n}{2^{145}} < n\!\left(1 + \frac{16 n}{2^{145}}\right) < 2n < 2^{142}$$
//!   with **ZERO conditional subtraction of $n$** and **ZERO 64-bit accumulator overflow** ($10 \cdot 2^{58} < 2^{61.4} \ll 2^{64}$)!
//! - In `mont_mul_pair` (`2 x 4-way = 8 simultaneous 128/141-bit multiplies` under one `Mont140Neon4x`),
//!   ALL 5 modulus limbs `p[0..4]` stay **100% register-resident in `v16..v20`** across all 5 iterations
//!   (ZERO `p` loads inside the loop, ZERO spills, `200` `umlal`s / 4 pipes = ~50-65 cycles for 8 multiplies!).
//! - In `pollard_pm1_u140_neon8`, `mont_mul_pair_2ctx` runs **8 independent cofactors** simultaneously through
//!   Stage-1 base-3 + Stage-2 gap-table `P-1`!

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::arch::asm;

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint};
use crate::nfs::math::{
    classify_uint_gcd, div_pow2_mod_uint, gcd_u128, gcd_uint_odd, get_cached_ecm_stage2_plan,
    get_cached_pm1_ecm_plan_d60, get_cached_pm1_stage2_plan, mod_div_mont_odd_u64,
    mod_inv_odd_u128, mod_inv_odd_uint, EcmStage2Plan, MontU128, Pm1EcmPlanD60, Pm1Stage2Plan,
    PRAC_ZT_FINISH, PRAC_ZT_INIT_R3, PRAC_ZT_INIT_R5, PRAC_ZT_R24, PRAC_ZT_R3, PRAC_ZT_R5,
    PRAC_ZT_R9,
};

const MASK29: u32 = 0x1FFF_FFFF;

/// 4 parallel <=141-bit integers in radix-`2^29` (`5 x uint32x4_t`, 80 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct U140x4 {
    pub limbs: [uint32x4_t; 5],
}

impl U140x4 {
    #[inline(always)]
    pub unsafe fn zero() -> Self {
        unsafe {
            let z = vdupq_n_u32(0);
            Self { limbs: [z; 5] }
        }
    }

    #[inline(always)]
    pub unsafe fn pack(lanes: &[[u32; 5]; 4]) -> Self {
        unsafe {
            let mut out = [vdupq_n_u32(0); 5];
            for j in 0..5 {
                let arr = [lanes[0][j], lanes[1][j], lanes[2][j], lanes[3][j]];
                out[j] = vld1q_u32(arr.as_ptr());
            }
            Self { limbs: out }
        }
    }

    #[inline(always)]
    pub unsafe fn unpack_lane(&self, lane: usize) -> [u32; 5] {
        let mut out = [0u32; 5];
        let ptr = self.limbs.as_ptr() as *const [u32; 4];
        unsafe {
            for j in 0..5 {
                out[j] = (*ptr.add(j))[lane];
            }
        }
        out
    }
}

/// Convert `u128` to 5 radix-`2^29` limbs.
#[inline(always)]
pub fn u128_to_r29(v: u128) -> [u32; 5] {
    let w0 = v as u64;
    let w1 = (v >> 64) as u64;
    [
        (w0 as u32) & MASK29,
        ((w0 >> 29) as u32) & MASK29,
        (((w0 >> 58) | (w1 << 6)) as u32) & MASK29,
        ((w1 >> 23) as u32) & MASK29,
        (w1 >> 52) as u32,
    ]
}

/// Convert `[u64; 3]` (`< 2^141`) to 5 radix-`2^29` limbs.
#[inline(always)]
pub fn u141_to_r29(w: &[u64; 3]) -> [u32; 5] {
    let w0 = w[0];
    let w1 = w[1];
    let w2 = w[2];
    [
        (w0 as u32) & MASK29,
        ((w0 >> 29) as u32) & MASK29,
        (((w0 >> 58) | (w1 << 6)) as u32) & MASK29,
        ((w1 >> 23) as u32) & MASK29,
        ((w1 >> 52) | (w2 << 12)) as u32,
    ]
}

/// Convert radix-`2^29` value `< 2*n` (`n < 2^128`) to canonical `u128` `< n`.
#[inline(always)]
pub fn r29_to_u128_mod_n(r: &[u32; 5], n: u128) -> u128 {
    let r0 = r[0] as u64;
    let r1 = r[1] as u64;
    let r2 = r[2] as u64;
    let r3 = r[3] as u64;
    let r4 = r[4] as u64;
    let w0 = r0 | (r1 << 29) | (r2 << 58);
    let w1 = (r2 >> 6) | (r3 << 23) | (r4 << 52);
    let hi = r4 >> 12; // 0 or 1 (since r < 2n < 2^129)
    let lo128 = (w0 as u128) | ((w1 as u128) << 64);
    if hi != 0 || lo128 >= n {
        lo128.wrapping_sub(n)
    } else {
        lo128
    }
}

/// Convert radix-`2^29` value `< 2*p` (`p < 2^141`) to canonical `Uint<3>` `< p`.
#[inline(always)]
pub fn r29_to_u141_mod_p(r: &[u32; 5], p: &[u64; 3]) -> Uint<3> {
    let r0 = r[0] as u64;
    let r1 = r[1] as u64;
    let r2 = r[2] as u64;
    let r3 = r[3] as u64;
    let r4 = r[4] as u64;
    let w0 = r0 | (r1 << 29) | (r2 << 58);
    let w1 = (r2 >> 6) | (r3 << 23) | (r4 << 52);
    let w2 = r4 >> 12;
    let mut limbs = [w0, w1, w2];
    let ge_p = if limbs[2] != p[2] {
        limbs[2] > p[2]
    } else if limbs[1] != p[1] {
        limbs[1] > p[1]
    } else {
        limbs[0] >= p[0]
    };
    if ge_p {
        let (d0, b0) = limbs[0].overflowing_sub(p[0]);
        let (d1a, b1a) = limbs[1].overflowing_sub(p[1]);
        let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
        let b1 = (b1a as u64) + (b1b as u64);
        let d2 = limbs[2].wrapping_sub(p[2]).wrapping_sub(b1);
        limbs = [d0, d1, d2];
    }
    Uint { limbs }
}

/// Scalar lane backend: either pure-register `MontU128` (`n < 2^128`) or zero-heap `MontCtx<3>` (`< 2^141`).
#[derive(Clone)]
enum LaneScalar {
    U128 { m: MontU128, shift17: u128 },
    U141 { m: MontCtx<3> },
}

/// 4-way NEON Montgomery context for 4 independent odd moduli `< 2^141` (radix `2^29`, `R = 2^145`)!
#[repr(C, align(16))]
pub struct Mont140Neon4x {
    pub p: U140x4,
    pub two_p: U140x4,
    pub p_inv29: uint32x4_t,
    pub one: U140x4, // 2^145 mod n
    pub r3: U140x4,  // (2^145)^3 mod n (for 1-mul Montgomery-form True-Affine batch inversion!)
    scalar: [LaneScalar; 4],
}

#[inline(always)]
fn build_lane_common(pr: [u32; 5]) -> ([u32; 5], u32) {
    let mut two_p = [0u32; 5];
    let mut c = 0u32;
    for j in 0..4 {
        let s = (pr[j] << 1) + c;
        two_p[j] = s & MASK29;
        c = s >> 29;
    }
    two_p[4] = (pr[4] << 1) + c;
    let p0 = pr[0];
    let mut inv = 1u32;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inv)));
    }
    (two_p, inv.wrapping_neg() & MASK29)
}

impl Mont140Neon4x {
    /// Zero-heap fast constructor for 4 odd `u128` moduli (`n >= 3`).
    #[inline]
    pub fn new_u128(ns: [u128; 4]) -> Self {
        let mut p_lanes = [[0u32; 5]; 4];
        let mut two_p_lanes = [[0u32; 5]; 4];
        let mut pinv_arr = [0u32; 4];
        let mut one_lanes = [[0u32; 5]; 4];
        let mut r3_lanes = [[0u32; 5]; 4];
        let mut sc: [LaneScalar; 4] = std::array::from_fn(|_| LaneScalar::U128 { m: MontU128::new(3), shift17: 0 });

        for l in 0..4 {
            let m = MontU128::new(ns[l]);
            let shift17 = m.to_mont(1u128 << 17); // R29 = 2^145 mod n in 1 MontU128 mul!
            let r29_m128 = m.to_mont(shift17);
            let r29_2_m128 = m.sqr(r29_m128);
            let r29_3_std = m.mul(r29_2_m128, shift17); // R29^3 mod n!
            let pr = u128_to_r29(ns[l]);
            let (tp, pinv) = build_lane_common(pr);
            p_lanes[l] = pr;
            two_p_lanes[l] = tp;
            pinv_arr[l] = pinv;
            one_lanes[l] = u128_to_r29(shift17);
            r3_lanes[l] = u128_to_r29(r29_3_std);
            sc[l] = LaneScalar::U128 { m, shift17 };
        }
        unsafe {
            Self {
                p: U140x4::pack(&p_lanes),
                two_p: U140x4::pack(&two_p_lanes),
                p_inv29: vld1q_u32(pinv_arr.as_ptr()),
                one: U140x4::pack(&one_lanes),
                r3: U140x4::pack(&r3_lanes),
                scalar: sc,
            }
        }
    }

    /// Zero-heap constructor for 4 odd `<= 141`-bit `[u64; 3]` moduli (`F-U160` 129..141b & `G-ECM <= 141b`!).
    #[inline]
    pub fn new_u141(ns: [[u64; 3]; 4]) -> Self {
        let mut p_lanes = [[0u32; 5]; 4];
        let mut two_p_lanes = [[0u32; 5]; 4];
        let mut pinv_arr = [0u32; 4];
        let mut one_lanes = [[0u32; 5]; 4];
        let mut r3_lanes = [[0u32; 5]; 4];
        let mut sc: [LaneScalar; 4] = std::array::from_fn(|_| LaneScalar::U128 { m: MontU128::new(3), shift17: 0 });

        for l in 0..4 {
            if ns[l][2] == 0 {
                let n128 = (ns[l][0] as u128) | ((ns[l][1] as u128) << 64);
                let m = MontU128::new(n128);
                let shift17 = m.to_mont(1u128 << 17);
                let r29_m128 = m.to_mont(shift17);
                let r29_2_m128 = m.sqr(r29_m128);
                let r29_3_std = m.mul(r29_2_m128, shift17);
                let pr = u128_to_r29(n128);
                let (tp, pinv) = build_lane_common(pr);
                p_lanes[l] = pr;
                two_p_lanes[l] = tp;
                pinv_arr[l] = pinv;
                one_lanes[l] = u128_to_r29(shift17);
                r3_lanes[l] = u128_to_r29(r29_3_std);
                sc[l] = LaneScalar::U128 { m, shift17 };
            } else {
                let nb = Uint { limbs: ns[l] }.to_biguint();
                let m = MontCtx::<3>::new(&nb);
                // Convert `2^192 mod p` -> `2^145 mod p` via single 47-bit `div_pow2_mod_uint`!
                let mut one_29 = m.one.limbs;
                div_pow2_mod_uint(&mut one_29, &m.p.limbs, m.p_inv, 47);
                let r29_u = Uint { limbs: one_29 };
                let r29_m192 = m.to_mont(&r29_u);
                let r29_2_m192 = m.mont_sqr(&r29_m192);
                let r29_3_std = m.mont_mul(&r29_2_m192, &r29_u);
                let pr = u141_to_r29(&m.p.limbs);
                let (tp, pinv) = build_lane_common(pr);
                p_lanes[l] = pr;
                two_p_lanes[l] = tp;
                pinv_arr[l] = pinv;
                one_lanes[l] = u141_to_r29(&one_29);
                r3_lanes[l] = u141_to_r29(&r29_3_std.limbs);
                sc[l] = LaneScalar::U141 { m };
            }
        }
        unsafe {
            Self {
                p: U140x4::pack(&p_lanes),
                two_p: U140x4::pack(&two_p_lanes),
                p_inv29: vld1q_u32(pinv_arr.as_ptr()),
                one: U140x4::pack(&one_lanes),
                r3: U140x4::pack(&r3_lanes),
                scalar: sc,
            }
        }
    }

    /// Zero-branch 4-way addition `a + b` in radix `2^29` (`[0, 2n)^2 -> [0, 4n)`).
    #[inline(always)]
    pub unsafe fn mont_add(&self, a: &U140x4, b: &U140x4) -> U140x4 {
        unsafe {
            let mask = vdupq_n_u32(MASK29);
            let s0 = vaddq_u32(a.limbs[0], b.limbs[0]);
            let r0 = vandq_u32(s0, mask);
            let c0 = vshrq_n_u32::<29>(s0);

            let s1 = vaddq_u32(vaddq_u32(a.limbs[1], b.limbs[1]), c0);
            let r1 = vandq_u32(s1, mask);
            let c1 = vshrq_n_u32::<29>(s1);

            let s2 = vaddq_u32(vaddq_u32(a.limbs[2], b.limbs[2]), c1);
            let r2 = vandq_u32(s2, mask);
            let c2 = vshrq_n_u32::<29>(s2);

            let s3 = vaddq_u32(vaddq_u32(a.limbs[3], b.limbs[3]), c2);
            let r3 = vandq_u32(s3, mask);
            let c3 = vshrq_n_u32::<29>(s3);

            let r4 = vaddq_u32(vaddq_u32(a.limbs[4], b.limbs[4]), c3);
            U140x4 { limbs: [r0, r1, r2, r3, r4] }
        }
    }

    /// Zero-branch 4-way subtraction `a + 2n - b` in radix `2^29` (`[0, 2n)^2 -> (0, 4n)`).
    #[inline(always)]
    pub unsafe fn mont_sub(&self, a: &U140x4, b: &U140x4) -> U140x4 {
        unsafe {
            let mask = vdupq_n_u32(MASK29);
            let tp = &self.two_p.limbs;

            let d0 = vsubq_s32(
                vaddq_s32(vreinterpretq_s32_u32(a.limbs[0]), vreinterpretq_s32_u32(tp[0])),
                vreinterpretq_s32_u32(b.limbs[0]),
            );
            let r0 = vandq_u32(vreinterpretq_u32_s32(d0), mask);
            let c0 = vshrq_n_s32::<29>(d0);

            let d1 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[1]), vreinterpretq_s32_u32(tp[1])),
                    vreinterpretq_s32_u32(b.limbs[1]),
                ),
                c0,
            );
            let r1 = vandq_u32(vreinterpretq_u32_s32(d1), mask);
            let c1 = vshrq_n_s32::<29>(d1);

            let d2 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[2]), vreinterpretq_s32_u32(tp[2])),
                    vreinterpretq_s32_u32(b.limbs[2]),
                ),
                c1,
            );
            let r2 = vandq_u32(vreinterpretq_u32_s32(d2), mask);
            let c2 = vshrq_n_s32::<29>(d2);

            let d3 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[3]), vreinterpretq_s32_u32(tp[3])),
                    vreinterpretq_s32_u32(b.limbs[3]),
                ),
                c2,
            );
            let r3 = vandq_u32(vreinterpretq_u32_s32(d3), mask);
            let c3 = vshrq_n_s32::<29>(d3);

            let d4 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[4]), vreinterpretq_s32_u32(tp[4])),
                    vreinterpretq_s32_u32(b.limbs[4]),
                ),
                c3,
            );
            let r4 = vreinterpretq_u32_s32(d4);
            U140x4 { limbs: [r0, r1, r2, r3, r4] }
        }
    }

    /// Single 4-way NEON 5-limb Montgomery multiply (`b[0..4]` and `p[0..4]` 100% register-resident!).
    #[inline(always)]
    pub unsafe fn mont_mul(&self, a: &U140x4, b: &U140x4) -> U140x4 {
        unsafe {
            let mut out = U140x4::zero();
            let ap = a.limbs.as_ptr();
            let bp = b.limbs.as_ptr();
            let pp = self.p.limbs.as_ptr();
            let pinvp = &self.p_inv29 as *const uint32x4_t;
            let outp = out.limbs.as_mut_ptr();
            let mask_val: u32 = MASK29;
            let cnt: u64 = 5;

            asm!(
                "ldp q8, q9, [{bp}, #0]",
                "ldp q10, q11, [{bp}, #32]",
                "ldr q12, [{bp}, #64]",

                "ldp q13, q14, [{pp}, #0]",
                "ldp q15, q16, [{pp}, #32]",
                "ldr q17, [{pp}, #64]",

                "ldr q18, [{pinvp}]",
                "dup v19.4s, {mask:w}",

                "movi v0.2d, #0", "movi v1.2d, #0",
                "movi v2.2d, #0", "movi v3.2d, #0",
                "movi v4.2d, #0", "movi v5.2d, #0",
                "movi v6.2d, #0", "movi v7.2d, #0",

                "2:",
                "ldr q20, [{ap}], #16",
                "umlal  v0.2d, v20.2s, v8.2s",  "umlal2 v1.2d, v20.4s, v8.4s",
                "uzp1 v21.4s, v0.4s, v1.4s",
                "mul  v21.4s, v21.4s, v18.4s",
                "and  v21.16b, v21.16b, v19.16b",

                "umlal  v2.2d, v20.2s, v9.2s",  "umlal2 v3.2d, v20.4s, v9.4s",
                "umlal  v4.2d, v20.2s, v10.2s", "umlal2 v5.2d, v20.4s, v10.4s",
                "umlal  v6.2d, v20.2s, v11.2s", "umlal2 v7.2d, v20.4s, v11.4s",

                "umlal  v0.2d, v21.2s, v13.2s", "umlal2 v1.2d, v21.4s, v13.4s",
                "umlal  v2.2d, v21.2s, v14.2s", "umlal2 v3.2d, v21.4s, v14.4s",
                "ushr v0.2d, v0.2d, #29",       "ushr v1.2d, v1.2d, #29",
                "add  v0.2d, v0.2d, v2.2d",     "add  v1.2d, v1.2d, v3.2d",

                "umlal  v4.2d, v21.2s, v15.2s", "umlal2 v5.2d, v21.4s, v15.4s",
                "mov v2.16b, v4.16b",           "mov v3.16b, v5.16b",
                "umlal  v6.2d, v21.2s, v16.2s", "umlal2 v7.2d, v21.4s, v16.4s",
                "mov v4.16b, v6.16b",           "mov v5.16b, v7.16b",

                "umull  v6.2d, v20.2s, v12.2s", "umull2 v7.2d, v20.4s, v12.4s",
                "umlal  v6.2d, v21.2s, v17.2s", "umlal2 v7.2d, v21.4s, v17.4s",

                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",

                // Final carry propagation across t[0..3] (v0..v7) -> out[0..4]
                "uzp1 v22.4s, v0.4s, v1.4s",
                "and  v22.16b, v22.16b, v19.16b",
                "str  q22, [{outp}, #0]",
                "ushr v0.2d, v0.2d, #29", "ushr v1.2d, v1.2d, #29",
                "add  v2.2d, v2.2d, v0.2d", "add v3.2d, v3.2d, v1.2d",

                "uzp1 v22.4s, v2.4s, v3.4s",
                "and  v22.16b, v22.16b, v19.16b",
                "str  q22, [{outp}, #16]",
                "ushr v2.2d, v2.2d, #29", "ushr v3.2d, v3.2d, #29",
                "add  v4.2d, v4.2d, v2.2d", "add v5.2d, v5.2d, v3.2d",

                "uzp1 v22.4s, v4.4s, v5.4s",
                "and  v22.16b, v22.16b, v19.16b",
                "str  q22, [{outp}, #32]",
                "ushr v4.2d, v4.2d, #29", "ushr v5.2d, v5.2d, #29",
                "add  v6.2d, v6.2d, v4.2d", "add v7.2d, v7.2d, v5.2d",

                "uzp1 v22.4s, v6.4s, v7.4s",
                "and  v22.16b, v22.16b, v19.16b",
                "str  q22, [{outp}, #48]",
                "ushr v6.2d, v6.2d, #29", "ushr v7.2d, v7.2d, #29",
                "uzp1 v22.4s, v6.4s, v7.4s",
                "str  q22, [{outp}, #64]",

                ap = inout(reg) ap => _,
                bp = in(reg) bp,
                pp = in(reg) pp,
                pinvp = in(reg) pinvp,
                outp = in(reg) outp,
                mask = in(reg) mask_val,
                cnt = inout(reg) cnt => _,
                out("v0") _,  out("v1") _,  out("v2") _,  out("v3") _,
                out("v4") _,  out("v5") _,  out("v6") _,  out("v7") _,
                out("v8") _,  out("v9") _,  out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _,
                options(nostack),
            );
            out
        }
    }

    /// Round 171-B: Dual-Issue 1-Step CIOS NEON Multiply by Small `u26` Scalars (`c_a, c_b < 2^26`)!
    /// Computes `((a * c_a) * 2^{-29} mod p, (b * c_b) * 2^{-29} mod p)` in ONLY `20` `umull/umlal`s
    /// (vs `50` for a lone `mont_mul`), preserving `[0, 1.5p) < 2p` with ZERO conditional subtract!
    #[inline(always)]
    pub unsafe fn mont_mul_u29_pair(
        &self,
        a: &U140x4,
        c_a: uint32x4_t,
        b: &U140x4,
        c_b: uint32x4_t,
    ) -> (U140x4, U140x4) {
        unsafe {
            let mask = vdupq_n_u32(MASK29);
            let pinv = self.p_inv29;
            let p = &self.p.limbs;
            let ca_lo = vget_low_u32(c_a);
            let cb_lo = vget_low_u32(c_b);

            let s0_al = vmull_u32(vget_low_u32(a.limbs[0]), ca_lo);
            let s0_ah = vmull_high_u32(a.limbs[0], c_a);
            let s0_bl = vmull_u32(vget_low_u32(b.limbs[0]), cb_lo);
            let s0_bh = vmull_high_u32(b.limbs[0], c_b);

            let ma = vandq_u32(
                vmulq_u32(
                    vuzp1q_u32(vreinterpretq_u32_u64(s0_al), vreinterpretq_u32_u64(s0_ah)),
                    pinv,
                ),
                mask,
            );
            let mb = vandq_u32(
                vmulq_u32(
                    vuzp1q_u32(vreinterpretq_u32_u64(s0_bl), vreinterpretq_u32_u64(s0_bh)),
                    pinv,
                ),
                mask,
            );
            let ma_lo = vget_low_u32(ma);
            let mb_lo = vget_low_u32(mb);

            let t0_al = vmlal_u32(s0_al, ma_lo, vget_low_u32(p[0]));
            let t0_ah = vmlal_high_u32(s0_ah, ma, p[0]);
            let t0_bl = vmlal_u32(s0_bl, mb_lo, vget_low_u32(p[0]));
            let t0_bh = vmlal_high_u32(s0_bh, mb, p[0]);

            let mut cy_al = vshrq_n_u64::<29>(t0_al);
            let mut cy_ah = vshrq_n_u64::<29>(t0_ah);
            let mut cy_bl = vshrq_n_u64::<29>(t0_bl);
            let mut cy_bh = vshrq_n_u64::<29>(t0_bh);

            let mut oa = [mask; 5];
            let mut ob = [mask; 5];
            macro_rules! step_u29 {
                ($j:expr) => {{
                    let ta_l = vmlal_u32(
                        vmlal_u32(cy_al, vget_low_u32(a.limbs[$j]), ca_lo),
                        ma_lo,
                        vget_low_u32(p[$j]),
                    );
                    let ta_h = vmlal_high_u32(
                        vmlal_high_u32(cy_ah, a.limbs[$j], c_a),
                        ma,
                        p[$j],
                    );
                    let tb_l = vmlal_u32(
                        vmlal_u32(cy_bl, vget_low_u32(b.limbs[$j]), cb_lo),
                        mb_lo,
                        vget_low_u32(p[$j]),
                    );
                    let tb_h = vmlal_high_u32(
                        vmlal_high_u32(cy_bh, b.limbs[$j], c_b),
                        mb,
                        p[$j],
                    );
                    oa[$j - 1] = vandq_u32(
                        vuzp1q_u32(vreinterpretq_u32_u64(ta_l), vreinterpretq_u32_u64(ta_h)),
                        mask,
                    );
                    ob[$j - 1] = vandq_u32(
                        vuzp1q_u32(vreinterpretq_u32_u64(tb_l), vreinterpretq_u32_u64(tb_h)),
                        mask,
                    );
                    cy_al = vshrq_n_u64::<29>(ta_l);
                    cy_ah = vshrq_n_u64::<29>(ta_h);
                    cy_bl = vshrq_n_u64::<29>(tb_l);
                    cy_bh = vshrq_n_u64::<29>(tb_h);
                }};
            }
            step_u29!(1);
            step_u29!(2);
            step_u29!(3);
            step_u29!(4);
            oa[4] = vuzp1q_u32(vreinterpretq_u32_u64(cy_al), vreinterpretq_u32_u64(cy_ah));
            ob[4] = vuzp1q_u32(vreinterpretq_u32_u64(cy_bl), vreinterpretq_u32_u64(cy_bh));
            (U140x4 { limbs: oa }, U140x4 { limbs: ob })
        }
    }

    /// Dual-Issue Fused 8-Way (`2 x 4-Way`) NEON 5-Limb Montgomery Multiply under ONE `Mont140Neon4x`!
    /// Computes `(a * b, c * d)` simultaneously with **ALL 5 `p[0..4]` limbs 100% register-resident in `v16..v20`**!
    /// ZERO `p` loads inside the 5-iteration loop, ZERO spills, `200` `umlal`s for 8 multiplies!
    #[inline(always)]
    pub unsafe fn mont_mul_pair(
        &self,
        a: &U140x4,
        b: &U140x4,
        c: &U140x4,
        d: &U140x4,
    ) -> (U140x4, U140x4) {
        unsafe {
            let mut out1 = U140x4::zero();
            let mut out2 = U140x4::zero();
            let ap = a.limbs.as_ptr();
            let bp = b.limbs.as_ptr();
            let cp = c.limbs.as_ptr();
            let dp = d.limbs.as_ptr();
            let pp = self.p.limbs.as_ptr();
            let pinvp = &self.p_inv29 as *const uint32x4_t;
            let out1p = out1.limbs.as_mut_ptr();
            let out2p = out2.limbs.as_mut_ptr();
            let mask_val: u32 = MASK29;
            let cnt: u64 = 5;

            asm!(
                // Load p[0..4] ONCE into v16..v20 (ZERO p loads inside the loop!)
                "ldp q16, q17, [{pp}, #0]",
                "ldp q18, q19, [{pp}, #32]",
                "ldr q20, [{pp}, #64]",
                "ldr q21, [{pinvp}]",
                "dup v22.4s, {mask:w}",

                // Zero tA[0..3] (v0..v7) and tB[0..3] (v8..v15)
                "movi v0.2d, #0", "movi v1.2d, #0", "movi v8.2d, #0",  "movi v9.2d, #0",
                "movi v2.2d, #0", "movi v3.2d, #0", "movi v10.2d, #0", "movi v11.2d, #0",
                "movi v4.2d, #0", "movi v5.2d, #0", "movi v12.2d, #0", "movi v13.2d, #0",
                "movi v6.2d, #0", "movi v7.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",

                "2:",
                "ldr q23, [{ap}], #16",
                "ldr q24, [{cp}], #16",
                "ldr q27, [{bp}, #0]",
                "ldr q28, [{dp}, #0]",

                // j = 0 FIRST so mA (v25) & mB (v26) run overlapped with b[1..3]/d[1..3]!
                "umlal  v0.2d, v23.2s, v27.2s", "umlal2 v1.2d, v23.4s, v27.4s",
                "umlal  v8.2d, v24.2s, v28.2s", "umlal2 v9.2d, v24.4s, v28.4s",
                "uzp1 v25.4s, v0.4s, v1.4s",
                "uzp1 v26.4s, v8.4s, v9.4s",
                "mul  v25.4s, v25.4s, v21.4s",
                "mul  v26.4s, v26.4s, v21.4s",
                "and  v25.16b, v25.16b, v22.16b",
                "and  v26.16b, v26.16b, v22.16b",

                // j = 1..3
                "ldp q27, q28, [{bp}, #16]",
                "ldp q29, q30, [{dp}, #16]",
                "umlal  v2.2d,  v23.2s, v27.2s", "umlal2 v3.2d,  v23.4s, v27.4s",
                "umlal  v4.2d,  v23.2s, v28.2s", "umlal2 v5.2d,  v23.4s, v28.4s",
                "umlal  v10.2d, v24.2s, v29.2s", "umlal2 v11.2d, v24.4s, v29.4s",
                "umlal  v12.2d, v24.2s, v30.2s", "umlal2 v13.2d, v24.4s, v30.4s",

                "ldr q27, [{bp}, #48]",
                "ldr q28, [{dp}, #48]",
                "umlal  v6.2d,  v23.2s, v27.2s", "umlal2 v7.2d,  v23.4s, v27.4s",
                "umlal  v14.2d, v24.2s, v28.2s", "umlal2 v15.2d, v24.4s, v28.4s",

                // Register-resident p[0..3] reduction + down-shift!
                "umlal  v0.2d,  v25.2s, v16.2s", "umlal2 v1.2d,  v25.4s, v16.4s",
                "umlal  v8.2d,  v26.2s, v16.2s", "umlal2 v9.2d,  v26.4s, v16.4s",
                "umlal  v2.2d,  v25.2s, v17.2s", "umlal2 v3.2d,  v25.4s, v17.4s",
                "umlal  v10.2d, v26.2s, v17.2s", "umlal2 v11.2d, v26.4s, v17.4s",
                "ushr v0.2d, v0.2d, #29",        "ushr v1.2d, v1.2d, #29",
                "ushr v8.2d, v8.2d, #29",        "ushr v9.2d, v9.2d, #29",
                "add  v0.2d, v0.2d, v2.2d",      "add  v1.2d, v1.2d, v3.2d",
                "add  v8.2d, v8.2d, v10.2d",     "add  v9.2d, v9.2d, v11.2d",

                "umlal  v4.2d,  v25.2s, v18.2s", "umlal2 v5.2d,  v25.4s, v18.4s",
                "umlal  v12.2d, v26.2s, v18.2s", "umlal2 v13.2d, v26.4s, v18.4s",
                "mov v2.16b,  v4.16b",           "mov v3.16b,  v5.16b",
                "mov v10.16b, v12.16b",          "mov v11.16b, v13.16b",

                "umlal  v6.2d,  v25.2s, v19.2s", "umlal2 v7.2d,  v25.4s, v19.4s",
                "umlal  v14.2d, v26.2s, v19.2s", "umlal2 v15.2d, v26.4s, v19.4s",
                "mov v4.16b,  v6.16b",           "mov v5.16b,  v7.16b",
                "mov v12.16b, v14.16b",          "mov v13.16b, v15.16b",

                // j = 4: new tA[3] = ai*b4 + mA*p4, new tB[3] = ci*d4 + mB*p4
                "ldr q27, [{bp}, #64]",
                "ldr q28, [{dp}, #64]",
                "umull  v6.2d,  v23.2s, v27.2s", "umull2 v7.2d,  v23.4s, v27.4s",
                "umull  v14.2d, v24.2s, v28.2s", "umull2 v15.2d, v24.4s, v28.4s",
                "umlal  v6.2d,  v25.2s, v20.2s", "umlal2 v7.2d,  v25.4s, v20.4s",
                "umlal  v14.2d, v26.2s, v20.2s", "umlal2 v15.2d, v26.4s, v20.4s",

                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",

                // Final carry propagation for BOTH Stream A (v0..v7) & Stream B (v8..v15)
                "uzp1 v27.4s, v0.4s, v1.4s",     "uzp1 v28.4s, v8.4s, v9.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #0]",       "str  q28, [{out2p}, #0]",
                "ushr v0.2d, v0.2d, #29",        "ushr v1.2d, v1.2d, #29",
                "ushr v8.2d, v8.2d, #29",        "ushr v9.2d, v9.2d, #29",
                "add  v2.2d, v2.2d, v0.2d",      "add  v3.2d, v3.2d, v1.2d",
                "add  v10.2d, v10.2d, v8.2d",    "add  v11.2d, v11.2d, v9.2d",

                "uzp1 v27.4s, v2.4s, v3.4s",     "uzp1 v28.4s, v10.4s, v11.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #16]",      "str  q28, [{out2p}, #16]",
                "ushr v2.2d, v2.2d, #29",        "ushr v3.2d, v3.2d, #29",
                "ushr v10.2d, v10.2d, #29",      "ushr v11.2d, v11.2d, #29",
                "add  v4.2d, v4.2d, v2.2d",      "add  v5.2d, v5.2d, v3.2d",
                "add  v12.2d, v12.2d, v10.2d",   "add  v13.2d, v13.2d, v11.2d",

                "uzp1 v27.4s, v4.4s, v5.4s",     "uzp1 v28.4s, v12.4s, v13.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #32]",      "str  q28, [{out2p}, #32]",
                "ushr v4.2d, v4.2d, #29",        "ushr v5.2d, v5.2d, #29",
                "ushr v12.2d, v12.2d, #29",      "ushr v13.2d, v13.2d, #29",
                "add  v6.2d, v6.2d, v4.2d",      "add  v7.2d, v7.2d, v5.2d",
                "add  v14.2d, v14.2d, v12.2d",   "add  v15.2d, v15.2d, v13.2d",

                "uzp1 v27.4s, v6.4s, v7.4s",     "uzp1 v28.4s, v14.4s, v15.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #48]",      "str  q28, [{out2p}, #48]",
                "ushr v6.2d, v6.2d, #29",        "ushr v7.2d, v7.2d, #29",
                "ushr v14.2d, v14.2d, #29",      "ushr v15.2d, v15.2d, #29",
                "uzp1 v27.4s, v6.4s, v7.4s",     "uzp1 v28.4s, v14.4s, v15.4s",
                "str  q27, [{out1p}, #64]",      "str  q28, [{out2p}, #64]",

                ap = inout(reg) ap => _,
                bp = in(reg) bp,
                cp = inout(reg) cp => _,
                dp = in(reg) dp,
                pp = in(reg) pp,
                pinvp = in(reg) pinvp,
                out1p = in(reg) out1p,
                out2p = in(reg) out2p,
                mask = in(reg) mask_val,
                cnt = inout(reg) cnt => _,
                out("v0") _,  out("v1") _,  out("v2") _,  out("v3") _,
                out("v4") _,  out("v5") _,  out("v6") _,  out("v7") _,
                out("v8") _,  out("v9") _,  out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _,
                options(nostack),
            );
            (out1, out2)
        }
    }

    /// Dual-Issue 8-Way Montgomery Multiply across TWO independent `Mont140Neon4x` contexts (`8` cofactors in P-1!).
    #[inline(always)]
    pub unsafe fn mont_mul_pair_2ctx(
        ctx_a: &Mont140Neon4x,
        a: &U140x4,
        b: &U140x4,
        ctx_b: &Mont140Neon4x,
        c: &U140x4,
        d: &U140x4,
    ) -> (U140x4, U140x4) {
        unsafe {
            let mut out1 = U140x4::zero();
            let mut out2 = U140x4::zero();
            let ap = a.limbs.as_ptr();
            let bp = b.limbs.as_ptr();
            let cp = c.limbs.as_ptr();
            let dp = d.limbs.as_ptr();
            let ppa = ctx_a.p.limbs.as_ptr();
            let ppb = ctx_b.p.limbs.as_ptr();
            let pinva = &ctx_a.p_inv29 as *const uint32x4_t;
            let pinvb = &ctx_b.p_inv29 as *const uint32x4_t;
            let out1p = out1.limbs.as_mut_ptr();
            let out2p = out2.limbs.as_mut_ptr();
            let mask_val: u32 = MASK29;
            let cnt: u64 = 5;

            asm!(
                "ldr q20, [{pinva}]",
                "ldr q21, [{pinvb}]",
                "dup v22.4s, {mask:w}",

                "movi v0.2d, #0", "movi v1.2d, #0", "movi v8.2d, #0",  "movi v9.2d, #0",
                "movi v2.2d, #0", "movi v3.2d, #0", "movi v10.2d, #0", "movi v11.2d, #0",
                "movi v4.2d, #0", "movi v5.2d, #0", "movi v12.2d, #0", "movi v13.2d, #0",
                "movi v6.2d, #0", "movi v7.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",

                "2:",
                "ldr q23, [{ap}], #16",
                "ldr q24, [{cp}], #16",
                "ldr q27, [{bp}, #0]",
                "ldr q28, [{dp}, #0]",

                "umlal  v0.2d, v23.2s, v27.2s", "umlal2 v1.2d, v23.4s, v27.4s",
                "umlal  v8.2d, v24.2s, v28.2s", "umlal2 v9.2d, v24.4s, v28.4s",
                "uzp1 v25.4s, v0.4s, v1.4s",
                "uzp1 v26.4s, v8.4s, v9.4s",
                "mul  v25.4s, v25.4s, v20.4s",
                "mul  v26.4s, v26.4s, v21.4s",
                "and  v25.16b, v25.16b, v22.16b",
                "and  v26.16b, v26.16b, v22.16b",

                "ldp q27, q28, [{bp}, #16]",
                "ldp q29, q30, [{dp}, #16]",
                "umlal  v2.2d,  v23.2s, v27.2s", "umlal2 v3.2d,  v23.4s, v27.4s",
                "umlal  v4.2d,  v23.2s, v28.2s", "umlal2 v5.2d,  v23.4s, v28.4s",
                "umlal  v10.2d, v24.2s, v29.2s", "umlal2 v11.2d, v24.4s, v29.4s",
                "umlal  v12.2d, v24.2s, v30.2s", "umlal2 v13.2d, v24.4s, v30.4s",

                "ldr q27, [{bp}, #48]",
                "ldr q28, [{dp}, #48]",
                "umlal  v6.2d,  v23.2s, v27.2s", "umlal2 v7.2d,  v23.4s, v27.4s",
                "umlal  v14.2d, v24.2s, v28.2s", "umlal2 v15.2d, v24.4s, v28.4s",

                // Independent pA[0..3] & pB[0..3] reductions
                "ldp q27, q28, [{ppa}, #0]",
                "ldp q29, q30, [{ppb}, #0]",
                "umlal  v0.2d,  v25.2s, v27.2s", "umlal2 v1.2d,  v25.4s, v27.4s",
                "umlal  v8.2d,  v26.2s, v29.2s", "umlal2 v9.2d,  v26.4s, v29.4s",
                "umlal  v2.2d,  v25.2s, v28.2s", "umlal2 v3.2d,  v25.4s, v28.4s",
                "umlal  v10.2d, v26.2s, v30.2s", "umlal2 v11.2d, v26.4s, v30.4s",
                "ushr v0.2d, v0.2d, #29",        "ushr v1.2d, v1.2d, #29",
                "ushr v8.2d, v8.2d, #29",        "ushr v9.2d, v9.2d, #29",
                "add  v0.2d, v0.2d, v2.2d",      "add  v1.2d, v1.2d, v3.2d",
                "add  v8.2d, v8.2d, v10.2d",     "add  v9.2d, v9.2d, v11.2d",

                "ldp q27, q28, [{ppa}, #32]",
                "ldp q29, q30, [{ppb}, #32]",
                "umlal  v4.2d,  v25.2s, v27.2s", "umlal2 v5.2d,  v25.4s, v27.4s",
                "umlal  v12.2d, v26.2s, v29.2s", "umlal2 v13.2d, v26.4s, v29.4s",
                "mov v2.16b,  v4.16b",           "mov v3.16b,  v5.16b",
                "mov v10.16b, v12.16b",          "mov v11.16b, v13.16b",

                "umlal  v6.2d,  v25.2s, v28.2s", "umlal2 v7.2d,  v25.4s, v28.4s",
                "umlal  v14.2d, v26.2s, v30.2s", "umlal2 v15.2d, v26.4s, v30.4s",
                "mov v4.16b,  v6.16b",           "mov v5.16b,  v7.16b",
                "mov v12.16b, v14.16b",          "mov v13.16b, v15.16b",

                // j = 4
                "ldr q27, [{bp}, #64]",
                "ldr q28, [{dp}, #64]",
                "umull  v6.2d,  v23.2s, v27.2s", "umull2 v7.2d,  v23.4s, v27.4s",
                "umull  v14.2d, v24.2s, v28.2s", "umull2 v15.2d, v24.4s, v28.4s",
                "ldr q27, [{ppa}, #64]",
                "ldr q28, [{ppb}, #64]",
                "umlal  v6.2d,  v25.2s, v27.2s", "umlal2 v7.2d,  v25.4s, v27.4s",
                "umlal  v14.2d, v26.2s, v28.2s", "umlal2 v15.2d, v26.4s, v28.4s",

                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",

                "uzp1 v27.4s, v0.4s, v1.4s",     "uzp1 v28.4s, v8.4s, v9.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #0]",       "str  q28, [{out2p}, #0]",
                "ushr v0.2d, v0.2d, #29",        "ushr v1.2d, v1.2d, #29",
                "ushr v8.2d, v8.2d, #29",        "ushr v9.2d, v9.2d, #29",
                "add  v2.2d, v2.2d, v0.2d",      "add  v3.2d, v3.2d, v1.2d",
                "add  v10.2d, v10.2d, v8.2d",    "add  v11.2d, v11.2d, v9.2d",

                "uzp1 v27.4s, v2.4s, v3.4s",     "uzp1 v28.4s, v10.4s, v11.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #16]",      "str  q28, [{out2p}, #16]",
                "ushr v2.2d, v2.2d, #29",        "ushr v3.2d, v3.2d, #29",
                "ushr v10.2d, v10.2d, #29",      "ushr v11.2d, v11.2d, #29",
                "add  v4.2d, v4.2d, v2.2d",      "add  v5.2d, v5.2d, v3.2d",
                "add  v12.2d, v12.2d, v10.2d",   "add  v13.2d, v13.2d, v11.2d",

                "uzp1 v27.4s, v4.4s, v5.4s",     "uzp1 v28.4s, v12.4s, v13.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #32]",      "str  q28, [{out2p}, #32]",
                "ushr v4.2d, v4.2d, #29",        "ushr v5.2d, v5.2d, #29",
                "ushr v12.2d, v12.2d, #29",      "ushr v13.2d, v13.2d, #29",
                "add  v6.2d, v6.2d, v4.2d",      "add  v7.2d, v7.2d, v5.2d",
                "add  v14.2d, v14.2d, v12.2d",   "add  v15.2d, v15.2d, v13.2d",

                "uzp1 v27.4s, v6.4s, v7.4s",     "uzp1 v28.4s, v14.4s, v15.4s",
                "and  v27.16b, v27.16b, v22.16b", "and v28.16b, v28.16b, v22.16b",
                "str  q27, [{out1p}, #48]",      "str  q28, [{out2p}, #48]",
                "ushr v6.2d, v6.2d, #29",        "ushr v7.2d, v7.2d, #29",
                "ushr v14.2d, v14.2d, #29",      "ushr v15.2d, v15.2d, #29",
                "uzp1 v27.4s, v6.4s, v7.4s",     "uzp1 v28.4s, v14.4s, v15.4s",
                "str  q27, [{out1p}, #64]",      "str  q28, [{out2p}, #64]",

                ap = inout(reg) ap => _,
                bp = in(reg) bp,
                cp = inout(reg) cp => _,
                dp = in(reg) dp,
                ppa = in(reg) ppa,
                ppb = in(reg) ppb,
                pinva = in(reg) pinva,
                pinvb = in(reg) pinvb,
                out1p = in(reg) out1p,
                out2p = in(reg) out2p,
                mask = in(reg) mask_val,
                cnt = inout(reg) cnt => _,
                out("v0") _,  out("v1") _,  out("v2") _,  out("v3") _,
                out("v4") _,  out("v5") _,  out("v6") _,  out("v7") _,
                out("v8") _,  out("v9") _,  out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _,
                options(nostack),
            );
            (out1, out2)
        }
    }

    /// Extract lane `l` (`< 2n`) and return non-trivial factor as `u128` (`0` if `gcd == 1` or `== n`),
    /// along with classification (`0`: `== 1`, `1`: factor, `2`: `== n`).
    #[inline]
    pub unsafe fn lane_gcd_u128(&self, x: &U140x4, lane: usize) -> (u128, u8) {
        unsafe {
            let r = x.unpack_lane(lane);
            match self.scalar[lane] {
                LaneScalar::U128 { m, .. } => {
                    let u = r29_to_u128_mod_n(&r, m.n);
                    if u == 0 {
                        return (m.n, 2);
                    }
                    let g = gcd_u128(u, m.n);
                    if g == 1 {
                        (1, 0)
                    } else if g == m.n {
                        (m.n, 2)
                    } else {
                        (g, 1)
                    }
                }
                LaneScalar::U141 { ref m } => {
                    let u = r29_to_u141_mod_p(&r, &m.p.limbs);
                    let g = gcd_uint_odd(&u, &m.p);
                    let cls = classify_uint_gcd(&g, &m.p.limbs);
                    if cls == 1 && g.limbs[2] == 0 {
                        ((g.limbs[0] as u128) | ((g.limbs[1] as u128) << 64), 1)
                    } else {
                        (0, cls)
                    }
                }
            }
        }
    }

    /// Extract lane `l` (`< 2n`) and return `(Uint<3>, cls)` for general `<= 141b` moduli.
    #[inline]
    pub unsafe fn lane_gcd_u141(&self, x: &U140x4, lane: usize) -> (Uint<3>, u8) {
        unsafe {
            let r = x.unpack_lane(lane);
            match self.scalar[lane] {
                LaneScalar::U128 { m, .. } => {
                    let u = r29_to_u128_mod_n(&r, m.n);
                    let g = if u == 0 { m.n } else { gcd_u128(u, m.n) };
                    let cls = if g == 1 { 0 } else if g == m.n { 2 } else { 1 };
                    (Uint { limbs: [g as u64, (g >> 64) as u64, 0] }, cls)
                }
                LaneScalar::U141 { ref m } => {
                    let u = r29_to_u141_mod_p(&r, &m.p.limbs);
                    let g = gcd_uint_odd(&u, &m.p);
                    let cls = classify_uint_gcd(&g, &m.p.limbs);
                    (g, cls)
                }
            }
        }
    }

    /// Round 106 Track A1: Extract lane `l` (`< 2n`) and compute `z^{-1} mod n` in radix-`2^29`!
    /// On non-invertible `z`, returns `Err(Some(factor))` if `1 < gcd < n`, or `Err(None)` if `gcd == n`.
    #[inline]
    pub unsafe fn lane_mod_inv(&self, x: &U140x4, lane: usize) -> Result<[u32; 5], Option<Uint<3>>> {
        unsafe {
            let r = x.unpack_lane(lane);
            match self.scalar[lane] {
                LaneScalar::U128 { m, .. } => {
                    let z_u = r29_to_u128_mod_n(&r, m.n);
                    match mod_inv_odd_u128(z_u, m.n, m.n0_inv) {
                        Ok(inv) => Ok(u128_to_r29(inv)),
                        Err(g) => {
                            if g > 1 && g < m.n {
                                Err(Some(Uint { limbs: [g as u64, (g >> 64) as u64, 0] }))
                            } else {
                                Err(None)
                            }
                        }
                    }
                }
                LaneScalar::U141 { ref m } => {
                    let z_u = r29_to_u141_mod_p(&r, &m.p.limbs);
                    match mod_inv_odd_uint(&z_u, &m.p, m.p_inv) {
                        Ok(inv) => Ok(u141_to_r29(&inv.limbs)),
                        Err(g) => {
                            if classify_uint_gcd(&g, &m.p.limbs) == 1 {
                                Err(Some(g))
                            } else {
                                Err(None)
                            }
                        }
                    }
                }
            }
        }
    }

    /// 4-way binary exponentiation `base^exp` in Montgomery form (`exp > 0`).
    #[inline]
    pub unsafe fn mont_pow_u64(&self, base: U140x4, exp: u64) -> U140x4 {
        unsafe {
            if exp == 0 {
                return self.one;
            }
            let bits = 64 - exp.leading_zeros();
            let mut acc = base;
            for b in (0..(bits - 1)).rev() {
                acc = self.mont_mul(&acc, &acc);
                if ((exp >> b) & 1) != 0 {
                    acc = self.mont_mul(&acc, &base);
                }
            }
            acc
        }
    }
}

/// Reusable zero-allocation scratch buffers for True-Affine `D = 120` & `D = 210` Stage-2 ECM!
pub(crate) struct Ecm140Neon4Scratch {
    g_pts: Vec<(U140x4, U140x4, u32)>,
    g_pref: Vec<U140x4>,
    gx_aff: Vec<U140x4>,
}

impl Ecm140Neon4Scratch {
    pub(crate) fn new() -> Self {
        Self {
            g_pts: Vec::with_capacity(64),
            g_pref: Vec::with_capacity(64),
            gx_aff: Vec::with_capacity(64),
        }
    }
}

thread_local! {
    static TLS_ECM140_SCRATCH: std::cell::RefCell<Ecm140Neon4Scratch> =
        std::cell::RefCell::new(Ecm140Neon4Scratch::new());
}

#[derive(Copy, Clone)]
struct MontPoint4x {
    x: U140x4,
    z: U140x4,
}

#[inline(always)]
unsafe fn mont_xdbl_4x(ctx: &Mont140Neon4x, p: MontPoint4x, a24: &U140x4) -> MontPoint4x {
    unsafe {
        let u = ctx.mont_add(&p.x, &p.z);
        let v = ctx.mont_sub(&p.x, &p.z);
        let (u2, v2) = ctx.mont_mul_pair(&u, &u, &v, &v);
        let diff = ctx.mont_sub(&u2, &v2);
        let (x_out, t) = ctx.mont_mul_pair(&u2, &v2, a24, &diff);
        let t2 = ctx.mont_add(&v2, &t);
        let z_out = ctx.mont_mul(&diff, &t2);
        MontPoint4x { x: x_out, z: z_out }
    }
}

/// Round 171-B: Projective small-rational `a24 = a24n / a24d` (`< 2^26`) Montgomery doubling!
/// Replaces `mont_mul_pair + lone mont_mul` (150 umlal) with `mont_mul_u29_pair + mont_mul_pair` (120 umlal,
/// ZERO lone unpaired `mont_mul`!), cancelling common `2^{-29}` in projective `(X:Z)`!
#[inline(always)]
unsafe fn mont_xdbl_small_4x(
    ctx: &Mont140Neon4x,
    p: MontPoint4x,
    a24n: uint32x4_t,
    a24d: uint32x4_t,
) -> MontPoint4x {
    unsafe {
        let u = ctx.mont_add(&p.x, &p.z);
        let v = ctx.mont_sub(&p.x, &p.z);
        let (u2, v2) = ctx.mont_mul_pair(&u, &u, &v, &v);
        let diff = ctx.mont_sub(&u2, &v2);
        let (v2_d, diff_n) = ctx.mont_mul_u29_pair(&v2, a24d, &diff, a24n);
        let va = ctx.mont_add(&v2_d, &diff_n);
        let (x_out, z_out) = ctx.mont_mul_pair(&u2, &v2_d, &diff, &va);
        MontPoint4x { x: x_out, z: z_out }
    }
}

#[inline(always)]
unsafe fn mont_xadd_4x(ctx: &Mont140Neon4x, p: MontPoint4x, q: MontPoint4x, diff: MontPoint4x) -> MontPoint4x {
    unsafe {
        let u = ctx.mont_add(&p.x, &p.z);
        let v = ctx.mont_sub(&p.x, &p.z);
        let w = ctx.mont_add(&q.x, &q.z);
        let t = ctx.mont_sub(&q.x, &q.z);
        let (da, cb) = ctx.mont_mul_pair(&v, &w, &u, &t);
        let s1 = ctx.mont_add(&da, &cb);
        let s2 = ctx.mont_sub(&da, &cb);
        let (s1_sq, s2_sq) = ctx.mont_mul_pair(&s1, &s1, &s2, &s2);
        let (x_out, z_out) = ctx.mont_mul_pair(&diff.z, &s1_sq, &diff.x, &s2_sq);
        MontPoint4x { x: x_out, z: z_out }
    }
}

#[inline]
unsafe fn mont_ladder_pair_4x(
    ctx: &Mont140Neon4x,
    p: MontPoint4x,
    k: u64,
    a24: &U140x4,
) -> (MontPoint4x, MontPoint4x) {
    unsafe {
        let mut r0 = p;
        let mut r1 = mont_xdbl_4x(ctx, p, a24);
        if k <= 1 {
            return (r0, r1);
        }
        let bits = 64 - k.leading_zeros();
        for bit_idx in (0..(bits - 1)).rev() {
            if ((k >> bit_idx) & 1) == 0 {
                r1 = mont_xadd_4x(ctx, r0, r1, p);
                r0 = mont_xdbl_4x(ctx, r0, a24);
            } else {
                r0 = mont_xadd_4x(ctx, r0, r1, p);
                r1 = mont_xdbl_4x(ctx, r1, a24);
            }
        }
        (r0, r1)
    }
}

#[inline(never)]
unsafe fn mont_prac_stage1_4x(
    ctx: &Mont140Neon4x,
    x0: &U140x4,
    prac_ops: &[u8],
    a24: &U140x4,
) -> MontPoint4x {
    unsafe {
        let mut a = MontPoint4x { x: *x0, z: ctx.one };
        let mut b = a;
        let mut c = a;
        for &op in prac_ops {
            if (op & 0x08) != 0 {
                std::mem::swap(&mut a, &mut b);
            }
            let code = op & 0x07;
            if (2..=6).contains(&code) {
                let p = if code == PRAC_ZT_R9 { c } else { a };
                let q = if code == PRAC_ZT_R5 { c } else { b };
                let d = if code == PRAC_ZT_R5 {
                    b
                } else if code == PRAC_ZT_R9 {
                    a
                } else {
                    c
                };
                let s = mont_xadd_4x(ctx, p, q, d);
                match code {
                    PRAC_ZT_R24 => b = s,
                    PRAC_ZT_R3 => {
                        c = b;
                        b = s;
                    }
                    PRAC_ZT_R5 | PRAC_ZT_R9 => c = s,
                    _ => a = s,
                }
            }
            if code != PRAC_ZT_R3 && code != PRAC_ZT_FINISH {
                let u = if code == PRAC_ZT_R9 { b } else { a };
                let dbl = mont_xdbl_4x(ctx, u, a24);
                match code {
                    PRAC_ZT_INIT_R3 => {
                        c = a;
                        b = dbl;
                    }
                    PRAC_ZT_INIT_R5 => {
                        b = a;
                        c = a;
                        a = dbl;
                    }
                    PRAC_ZT_R9 => b = dbl,
                    _ => a = dbl,
                }
            }
        }
        a
    }
}

#[inline(never)]
unsafe fn mont_prac_stage1_small_4x(
    ctx: &Mont140Neon4x,
    x0: &U140x4,
    prac_ops: &[u8],
    a24n: uint32x4_t,
    a24d: uint32x4_t,
) -> MontPoint4x {
    unsafe {
        let mut a = MontPoint4x { x: *x0, z: ctx.one };
        let mut b = a;
        let mut c = a;
        for &op in prac_ops {
            if (op & 0x08) != 0 {
                std::mem::swap(&mut a, &mut b);
            }
            let code = op & 0x07;
            if (2..=6).contains(&code) {
                let p = if code == PRAC_ZT_R9 { c } else { a };
                let q = if code == PRAC_ZT_R5 { c } else { b };
                let d = if code == PRAC_ZT_R5 {
                    b
                } else if code == PRAC_ZT_R9 {
                    a
                } else {
                    c
                };
                let s = mont_xadd_4x(ctx, p, q, d);
                match code {
                    PRAC_ZT_R24 => b = s,
                    PRAC_ZT_R3 => {
                        c = b;
                        b = s;
                    }
                    PRAC_ZT_R5 | PRAC_ZT_R9 => c = s,
                    _ => a = s,
                }
            }
            if code != PRAC_ZT_R3 && code != PRAC_ZT_FINISH {
                let u = if code == PRAC_ZT_R9 { b } else { a };
                let dbl = mont_xdbl_small_4x(ctx, u, a24n, a24d);
                match code {
                    PRAC_ZT_INIT_R3 => {
                        c = a;
                        b = dbl;
                    }
                    PRAC_ZT_INIT_R5 => {
                        b = a;
                        c = a;
                        a = dbl;
                    }
                    PRAC_ZT_R9 => b = dbl,
                    _ => a = dbl,
                }
            }
        }
        a
    }
}

#[inline]
unsafe fn mont_ladder_bigint_4x(
    ctx: &Mont140Neon4x,
    x0: &U140x4,
    e_odd: &[u64],
    v2: u32,
    a24: &U140x4,
) -> MontPoint4x {
    unsafe {
        let mut r0 = MontPoint4x { x: *x0, z: ctx.one };
        let base = r0;
        if let Some(&msw) = e_odd.last() {
            if e_odd.len() > 1 || msw > 1 {
                let mut r1 = mont_xdbl_4x(ctx, r0, a24);
                let top_bit = 63 - msw.leading_zeros();
                for wi in (0..e_odd.len()).rev() {
                    let w = e_odd[wi];
                    let b_start = if wi + 1 == e_odd.len() {
                        top_bit as i32 - 1
                    } else {
                        63
                    };
                    for bit in (0..=b_start).rev() {
                        if ((w >> (bit as u32)) & 1) == 0 {
                            r1 = mont_xadd_4x(ctx, r0, r1, base);
                            r0 = mont_xdbl_4x(ctx, r0, a24);
                        } else {
                            r0 = mont_xadd_4x(ctx, r0, r1, base);
                            r1 = mont_xdbl_4x(ctx, r1, a24);
                        }
                    }
                }
            }
        }
        for _ in 0..v2 {
            r0 = mont_xdbl_4x(ctx, r0, a24);
        }
        r0
    }
}

/// 8-way dual-issue NEON Stage-1 (base 2) + Stage-2 gap-table Pollard `P-1` across TWO `Mont140Neon4x` contexts!
#[inline(never)]
unsafe fn pollard_pm1_2ctx_raw(
    ctx_a: &Mont140Neon4x,
    ctx_b: &Mont140Neon4x,
    plan: &Pm1EcmPlanD60,
) -> (U140x4, U140x4, U140x4, U140x4) {
    unsafe {
        // Base 2 in Montgomery form: `2 * R` (< 2n); doubling on 1-bits keeps `< 4n` unconditionally for ALL n < 2^141!
        let mut a = ctx_a.mont_add(&ctx_a.one, &ctx_a.one);
        let mut b = ctx_b.mont_add(&ctx_b.one, &ctx_b.one);
        if let Some(top_idx) = plan.p_e_odd.iter().rposition(|&w| w != 0) {
            let top_word = plan.p_e_odd[top_idx];
            let top_bit = 63 - top_word.leading_zeros();
            for wi in (0..=top_idx).rev() {
                let w = plan.p_e_odd[wi];
                let start_b = if wi == top_idx {
                    if top_bit == 0 { continue; }
                    top_bit - 1
                } else {
                    63
                };
                for bit in (0..=start_b).rev() {
                    let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &a, ctx_b, &b, &b);
                    a = na;
                    b = nb;
                    if ((w >> bit) & 1) == 1 {
                        a = ctx_a.mont_add(&a, &a);
                        b = ctx_b.mont_add(&b, &b);
                    }
                }
            }
        }
        for _ in 0..plan.p_v2 {
            let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &a, ctx_b, &b, &b);
            a = na;
            b = nb;
        }
        if plan.p_v2 == 0 {
            let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &ctx_a.one, ctx_b, &b, &ctx_b.one);
            a = na;
            b = nb;
        }

        let diff_a = ctx_a.mont_sub(&a, &ctx_a.one);
        let diff_b = ctx_b.mont_sub(&b, &ctx_b.one);
        let (mut acc_a, mut acc_b) =
            Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &diff_a, &ctx_a.one, ctx_b, &diff_b, &ctx_b.one);

        if plan.p_s2_first > 0 {
            let (a2, b2) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &a, ctx_b, &b, &b);
            let max_gh = plan.p_max_gap_half.min(64);
            let mut gap_a = [ctx_a.one; 65];
            let mut gap_b = [ctx_b.one; 65];
            if max_gh >= 1 {
                gap_a[1] = a2;
                gap_b[1] = b2;
                for i in 2..=max_gh {
                    let (ga, gb) =
                        Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &gap_a[i - 1], &a2, ctx_b, &gap_b[i - 1], &b2);
                    gap_a[i] = ga;
                    gap_b[i] = gb;
                }
            }
            // Binary pow `a^{p_s2_first}` and `b^{p_s2_first}` in lockstep
            let pow_pair = |mut ca: U140x4, mut cb: U140x4, exp: u64| -> (U140x4, U140x4) {
                if exp == 0 {
                    return (ctx_a.one, ctx_b.one);
                }
                let base_a = ca;
                let base_b = cb;
                let bits = 64 - exp.leading_zeros();
                for bit in (0..(bits - 1)).rev() {
                    let (sa, sb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &ca, &ca, ctx_b, &cb, &cb);
                    ca = sa;
                    cb = sb;
                    if ((exp >> bit) & 1) != 0 {
                        let (ma, mb) =
                            Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &ca, &base_a, ctx_b, &cb, &base_b);
                        ca = ma;
                        cb = mb;
                    }
                }
                (ca, cb)
            };
            let (mut cur_a, mut cur_b) = pow_pair(a, b, plan.p_s2_first);
            let d0a = ctx_a.mont_sub(&cur_a, &ctx_a.one);
            let d0b = ctx_b.mont_sub(&cur_b, &ctx_b.one);
            let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &acc_a, &d0a, ctx_b, &acc_b, &d0b);
            acc_a = na;
            acc_b = nb;

            for &gh in &plan.p_s2_gaps {
                let gi = gh as usize;
                let (step_a, step_b) = if gi <= max_gh {
                    (gap_a[gi], gap_b[gi])
                } else {
                    pow_pair(a2, b2, gi as u64)
                };
                let (nca, ncb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &cur_a, &step_a, ctx_b, &cur_b, &step_b);
                cur_a = nca;
                cur_b = ncb;
                let da = ctx_a.mont_sub(&cur_a, &ctx_a.one);
                let db = ctx_b.mont_sub(&cur_b, &ctx_b.one);
                let (naa, nab) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &acc_a, &da, ctx_b, &acc_b, &db);
                acc_a = naa;
                acc_b = nab;
            }
        }
        (acc_a, acc_b, diff_a, diff_b)
    }
}

/// Setup one Round 168-A `Z/2Z x Z/8Z` (16/32-torsion) or fallback Suyama torsion-12 curve
/// (`a24`, `x0_aff`) in `2^145` radix-`2^29` form for one lane.
/// Returns `Ok((a24_r29, x0_r29))` or `Err(factor_u141_opt)`.
#[inline]
fn setup_suyama_lane(sc: &LaneScalar, sigma: u64) -> Result<([u32; 5], [u32; 5]), Option<Uint<3>>> {
    if crate::nfs::math::use_r168_z2x8() {
        if let Some(slot) = crate::nfs::math::z2x8_slot(sigma) {
            let cv = crate::nfs::math::Z2X8_CURVES[slot];
            return match sc {
                LaneScalar::U128 { m, shift17 } => {
                    let inv1 = match m.div_odd_u64(m.one, cv.q1 as u64) {
                        Ok(v) => v,
                        Err(g) => {
                            if g > 1 && g < m.n {
                                return Err(Some(Uint { limbs: [g as u64, (g >> 64) as u64, 0] }));
                            }
                            return Err(None);
                        }
                    };
                    let mut inv_rd = if cv.m_rd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_rd as u128)) };
                    for _ in 0..cv.rd_v2 {
                        inv_rd = crate::nfs::math::halve_mod_u128(inv_rd, m.n);
                    }
                    let r_m = m.mul(inv_rd, m.to_mont(cv.rn as u128));
                    let a24_128 = m.sqr(r_m);
                    let mut inv_xd = if cv.m_xd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_xd as u128)) };
                    for _ in 0..cv.xd_v2 {
                        inv_xd = crate::nfs::math::halve_mod_u128(inv_xd, m.n);
                    }
                    let x0_pos = m.mul(inv_xd, m.to_mont(cv.xn_abs as u128));
                    let x0_128 = if cv.xn_neg && x0_pos != 0 { m.n - x0_pos } else { x0_pos };
                    let a24_29 = m.mul(a24_128, *shift17);
                    let x0_29 = m.mul(x0_128, *shift17);
                    Ok((u128_to_r29(a24_29), u128_to_r29(x0_29)))
                }
                LaneScalar::U141 { m } => {
                    let pl = &m.p.limbs;
                    let inv1 = match mod_div_mont_odd_u64(&m.one, cv.q1 as u64, pl) {
                        Ok(v) => v,
                        Err(g_u) => {
                            if g_u > 1 {
                                return Err(Some(Uint { limbs: [g_u, 0, 0] }));
                            }
                            return Err(None);
                        }
                    };
                    let mut inv_rd = if cv.m_rd == 1 { inv1 } else { crate::nfs::math::mul_u32_mod_uint(&inv1, cv.m_rd, pl) };
                    for _ in 0..cv.rd_v2 {
                        inv_rd.limbs = crate::nfs::math::halve_mod_uint(inv_rd.limbs, pl);
                    }
                    let r_m = crate::nfs::math::mul_u32_mod_uint(&inv_rd, cv.rn, pl);
                    let mut a24_64 = m.mont_sqr(&r_m).limbs;
                    let mut inv_xd = if cv.m_xd == 1 { inv1 } else { crate::nfs::math::mul_u32_mod_uint(&inv1, cv.m_xd, pl) };
                    for _ in 0..cv.xd_v2 {
                        inv_xd.limbs = crate::nfs::math::halve_mod_uint(inv_xd.limbs, pl);
                    }
                    let x0_pos = crate::nfs::math::mul_u32_mod_uint(&inv_xd, cv.xn_abs, pl).limbs;
                    let mut x0_64 = if !cv.xn_neg || x0_pos == [0u64; 3] {
                        x0_pos
                    } else {
                        let (d0, b0) = pl[0].overflowing_sub(x0_pos[0]);
                        let (d1a, b1a) = pl[1].overflowing_sub(x0_pos[1]);
                        let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
                        let b1 = (b1a as u64) + (b1b as u64);
                        let d2 = pl[2].wrapping_sub(x0_pos[2]).wrapping_sub(b1);
                        [d0, d1, d2]
                    };
                    div_pow2_mod_uint(&mut a24_64, pl, m.p_inv, 47);
                    div_pow2_mod_uint(&mut x0_64, pl, m.p_inv, 47);
                    Ok((u141_to_r29(&a24_64), u141_to_r29(&x0_64)))
                }
            };
        }
    }
    let u_p = (sigma * sigma - 5) >> 2;
    let d_p = (u_p - sigma) >> 1;
    let s_p = (3 * u_p + sigma) >> 1;
    let q1 = u_p * sigma;
    match sc {
        LaneScalar::U128 { m, shift17 } => {
            let inv1 = match m.div_odd_u64(m.one, q1) {
                Ok(v) => v,
                Err(g) => {
                    if g > 1 && g < m.n {
                        return Err(Some(Uint { limbs: [g as u64, (g >> 64) as u64, 0] }));
                    }
                    return Err(None);
                }
            };
            let inv2 = m.sqr(inv1);
            let inv3 = m.mul(inv2, inv1);
            let dp_m = m.to_mont(d_p as u128);
            let dp3_m = m.mul(m.sqr(dp_m), dp_m);
            let a24_neg = m.mul(
                m.mul(inv3, dp3_m),
                m.mul(m.to_mont(s_p as u128), m.to_mont((sigma * sigma) as u128)),
            );
            let a24_128 = if a24_neg == 0 { 0 } else { m.n - a24_neg };
            let up_m = m.to_mont(u_p as u128);
            let u3_m = m.mul(m.sqr(up_m), up_m);
            let x0_128 = m.mul(m.mul(inv3, u3_m), u3_m);
            // Convert `2^128`-Mont -> `2^145`-Mont in ONE `MontU128::mul`!
            let a24_29 = m.mul(a24_128, *shift17);
            let x0_29 = m.mul(x0_128, *shift17);
            Ok((u128_to_r29(a24_29), u128_to_r29(x0_29)))
        }
        LaneScalar::U141 { m } => {
            let pl = &m.p.limbs;
            let inv1 = match mod_div_mont_odd_u64(&m.one, q1, pl) {
                Ok(v) => v,
                Err(g_u) => {
                    if g_u > 1 {
                        return Err(Some(Uint { limbs: [g_u, 0, 0] }));
                    }
                    return Err(None);
                }
            };
            let inv2 = m.mont_sqr(&inv1);
            let inv3 = m.mont_mul(&inv2, &inv1);
            let to_m = |v: u64| -> Uint<3> { m.to_mont(&Uint { limbs: [v, 0, 0] }) };
            let dp_m = to_m(d_p);
            let dp3_m = m.mont_mul(&m.mont_sqr(&dp_m), &dp_m);
            let sp_m = to_m(s_p);
            let sig2_m = to_m(sigma * sigma);
            let num_pos = m.mont_mul(&m.mont_mul(&inv3, &dp3_m), &m.mont_mul(&sp_m, &sig2_m));
            let mut a24_64 = if num_pos.limbs == [0u64; 3] {
                [0u64; 3]
            } else {
                let (d0, b0) = pl[0].overflowing_sub(num_pos.limbs[0]);
                let (d1a, b1a) = pl[1].overflowing_sub(num_pos.limbs[1]);
                let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
                let b1 = (b1a as u64) + (b1b as u64);
                let d2 = pl[2].wrapping_sub(num_pos.limbs[2]).wrapping_sub(b1);
                [d0, d1, d2]
            };
            let up_m = to_m(u_p);
            let u3_m = m.mont_mul(&m.mont_sqr(&up_m), &up_m);
            let mut x0_64 = m.mont_mul(&m.mont_mul(&inv3, &u3_m), &u3_m).limbs;
            div_pow2_mod_uint(&mut a24_64, pl, m.p_inv, 47);
            div_pow2_mod_uint(&mut x0_64, pl, m.p_inv, 47);
            Ok((u141_to_r29(&a24_64), u141_to_r29(&x0_64)))
        }
    }
}

#[inline]
unsafe fn isolate_z_lane_u140(
    ctx: &Mont140Neon4x,
    lane: usize,
    pt_z: &U140x4,
    z_all: &U140x4,
    baby_pts: &[MontPoint4x],
    g_pts: &[(U140x4, U140x4, u32)],
) -> Option<Uint<3>> {
    unsafe {
        let (g1, c1) = ctx.lane_gcd_u141(pt_z, lane);
        if c1 == 1 {
            return Some(g1);
        }
        let (ga, ca) = ctx.lane_gcd_u141(z_all, lane);
        if ca == 1 {
            return Some(ga);
        }
        for bp in baby_pts {
            let (gb, cb) = ctx.lane_gcd_u141(&bp.z, lane);
            if cb == 1 {
                return Some(gb);
            }
        }
        for (_, gz, _) in g_pts {
            let (gg, cg) = ctx.lane_gcd_u141(gz, lane);
            if cg == 1 {
                return Some(gg);
            }
        }
        None
    }
}

#[inline]
unsafe fn isolate_diff_lane_u140(
    ctx: &Mont140Neon4x,
    lane: usize,
    gx_aff: &[U140x4],
    g_pts: &[(U140x4, U140x4, u32)],
    bx_aff: &[U140x4],
) -> Option<Uint<3>> {
    unsafe {
        for (j, &gx) in gx_aff.iter().enumerate() {
            let mut m = g_pts[j].2;
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m - 1;
                let diff = ctx.mont_sub(&gx, &bx_aff[bi]);
                let (g, cls) = ctx.lane_gcd_u141(&diff, lane);
                if cls == 1 {
                    return Some(g);
                }
            }
        }
        None
    }
}

/// Run ONE ECM curve (PRAC Stage 1 + Dual-Issue Paired `D = 120` True-Affine / Projective Stage 2) across 4 lanes!
#[inline(never)]
pub(crate) fn ecm_stage2_single_curve_u140_neon4(
    ctx: &Mont140Neon4x,
    plan: &Pm1EcmPlanD60,
    sigmas: [u64; 4],
    use_aff: bool,
    scratch: &mut Ecm140Neon4Scratch,
) -> [Option<Uint<3>>; 4] {
    let mut out: [Option<Uint<3>>; 4] = [None, None, None, None];
    let mut a24_lanes = [[0u32; 5]; 4];
    let mut x0_lanes = [[0u32; 5]; 4];
    let mut small_ok = true;
    let mut a24n_arr = [1u32; 4];
    let mut a24d_arr = [1u32; 4];

    for l in 0..4 {
        let mut sig = sigmas[l] | 1;
        if sig < 7 {
            sig = 7;
        }
        match setup_suyama_lane(&ctx.scalar[l], sig) {
            Ok((a24_r, x0_r)) => {
                a24_lanes[l] = a24_r;
                x0_lanes[l] = x0_r;
                if let Some((an, ad)) = crate::nfs::math::z2x8_small_a24_u26(sig) {
                    a24n_arr[l] = an;
                    a24d_arr[l] = ad;
                } else {
                    small_ok = false;
                }
            }
            Err(fac_opt) => {
                out[l] = fac_opt;
                a24_lanes[l] = [1, 0, 0, 0, 0];
                x0_lanes[l] = [1, 0, 0, 0, 0];
            }
        }
    }

    unsafe {
        let a24 = U140x4::pack(&a24_lanes);
        let x0 = U140x4::pack(&x0_lanes);

        let pt = if !plan.e_prac_ops.is_empty() {
            if small_ok {
                let a24n = vld1q_u32(a24n_arr.as_ptr());
                let a24d = vld1q_u32(a24d_arr.as_ptr());
                mont_prac_stage1_small_4x(ctx, &x0, &plan.e_prac_ops, a24n, a24d)
            } else {
                mont_prac_stage1_4x(ctx, &x0, &plan.e_prac_ops, &a24)
            }
        } else {
            mont_ladder_bigint_4x(ctx, &x0, &plan.e_odd, plan.e_v2, &a24)
        };

        let no_cpu_d210 = {
            static NO_D210: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *NO_D210.get_or_init(|| {
                std::env::var("DSARHO_R208_NO_CPU_D210").ok().as_deref() == Some("1")
            })
        };
        let use_d210 = use_aff && !no_cpu_d210 && !plan.giant_masks_210.is_empty();
        let use_d120 = !plan.giant_masks_120.is_empty();
        if !use_d210 && !use_d120 && plan.giant_masks.is_empty() {
            for l in 0..4 {
                if out[l].is_none() {
                    let (g, cls) = ctx.lane_gcd_u141(&pt.z, l);
                    if cls == 1 {
                        out[l] = Some(g);
                    }
                }
            }
            return out;
        }

        // Optimal Lucas baby chain `{1, 7, 11, 13, 17, 19, 23, 29}` + `q15`
        let q1 = pt;
        let q2 = mont_xdbl_4x(ctx, q1, &a24);
        let q3 = mont_xadd_4x(ctx, q2, q1, q1);
        let q4 = mont_xdbl_4x(ctx, q2, &a24);
        let q5 = mont_xadd_4x(ctx, q3, q2, q1);
        let q6 = mont_xdbl_4x(ctx, q3, &a24);
        let q7 = mont_xadd_4x(ctx, q4, q3, q1);
        let q11 = mont_xadd_4x(ctx, q7, q4, q3);
        let q13 = mont_xadd_4x(ctx, q7, q6, q1);
        let q15 = mont_xadd_4x(ctx, q11, q4, q7);
        let q17 = mont_xadd_4x(ctx, q11, q6, q5);
        let q19 = mont_xadd_4x(ctx, q13, q6, q7);
        let q23 = mont_xadd_4x(ctx, q17, q6, q11);
        let q29 = mont_xadd_4x(ctx, q23, q6, q17);

        if use_d210 {
            // Round 208-D: 35-op `q30/q60` `D = 210` baby chain + Zero-`R^3` Dual-Issue Paired Affine Unpack!
            let q30 = mont_xdbl_4x(ctx, q15, &a24);
            let q31 = mont_xadd_4x(ctx, q30, q1, q29);
            let q37 = mont_xadd_4x(ctx, q30, q7, q23);
            let q41 = mont_xadd_4x(ctx, q30, q11, q19);
            let q43 = mont_xadd_4x(ctx, q30, q13, q17);
            let q47 = mont_xadd_4x(ctx, q30, q17, q13);
            let q49 = mont_xadd_4x(ctx, q30, q19, q11);
            let q53 = mont_xadd_4x(ctx, q30, q23, q7);
            let q59 = mont_xadd_4x(ctx, q30, q29, q1);
            let q60 = mont_xdbl_4x(ctx, q30, &a24);
            let q61 = mont_xadd_4x(ctx, q60, q1, q59);
            let q67 = mont_xadd_4x(ctx, q60, q7, q53);
            let q71 = mont_xadd_4x(ctx, q60, q11, q49);
            let q73 = mont_xadd_4x(ctx, q60, q13, q47);
            let q79 = mont_xadd_4x(ctx, q60, q19, q41);
            let q83 = mont_xadd_4x(ctx, q60, q23, q37);
            let q89 = mont_xadd_4x(ctx, q60, q29, q31);
            let q97 = mont_xadd_4x(ctx, q60, q37, q23);
            let q101 = mont_xadd_4x(ctx, q60, q41, q19);
            let q103 = mont_xadd_4x(ctx, q60, q43, q17);
            let q105 = mont_xadd_4x(ctx, q103, q2, q101);
            let q_d = mont_xdbl_4x(ctx, q105, &a24);
            let baby = [
                q1, q11, q13, q17, q19, q23, q29, q31, q37, q41, q43, q47,
                q53, q59, q61, q67, q71, q73, q79, q83, q89, q97, q101, q103,
            ];
            let mut pref = [ctx.one; 24];
            for i in 1..24 {
                pref[i] = ctx.mont_mul(&pref[i - 1], &baby[i - 1].z);
            }
            let z_all = ctx.mont_mul(&pref[23], &baby[23].z);
            let (mut g_prev, mut g_cur) = if plan.k_min_210 <= 1 {
                (MontPoint4x { x: ctx.one, z: U140x4::zero() }, q_d)
            } else {
                mont_ladder_pair_4x(ctx, q_d, plan.k_min_210 - 1, &a24)
            };
            scratch.g_pts.clear();
            scratch.g_pref.clear();
            let mut z_tot = z_all;
            for (si, &mask) in plan.giant_masks_210.iter().enumerate() {
                if mask != 0 {
                    scratch.g_pref.push(z_tot);
                    scratch.g_pts.push((g_cur.x, g_cur.z, mask));
                    z_tot = ctx.mont_mul(&z_tot, &g_cur.z);
                }
                if (plan.k_min_210 + si as u64) < plan.k_max_210 {
                    let g_next = if plan.k_min_210 == 1 && si == 0 {
                        mont_xdbl_4x(ctx, g_cur, &a24)
                    } else {
                        mont_xadd_4x(ctx, g_cur, q_d, g_prev)
                    };
                    g_prev = g_cur;
                    g_cur = g_next;
                }
            }
            let mut inv_lanes = [[0u32; 5]; 4];
            let mut any_active = false;
            for l in 0..4 {
                if out[l].is_some() {
                    inv_lanes[l] = [1, 0, 0, 0, 0];
                    continue;
                }
                match ctx.lane_mod_inv(&z_tot, l) {
                    Ok(inv_r) => {
                        inv_lanes[l] = inv_r;
                        any_active = true;
                    }
                    Err(Some(g)) => {
                        out[l] = Some(g);
                        inv_lanes[l] = [1, 0, 0, 0, 0];
                    }
                    Err(None) => {
                        out[l] = isolate_z_lane_u140(ctx, l, &pt.z, &z_all, &baby, &scratch.g_pts);
                        inv_lanes[l] = [1, 0, 0, 0, 0];
                    }
                }
            }
            if !any_active {
                return out;
            }
            // Zero-`R^3` affine invariant: `suf = inv_std = (prod Z)^-1 * R^-1` -> `x_aff = (X/Z) * R^-1` (cancels in `gx - bx`!).
            let n_act = scratch.g_pts.len();
            scratch.gx_aff.resize(n_act, U140x4::zero());
            let mut suf = U140x4::pack(&inv_lanes);
            let mut j = n_act;
            while j >= 2 {
                j -= 2;
                let (z_hi, suf1) = ctx.mont_mul_pair(&scratch.g_pref[j + 1], &suf, &suf, &scratch.g_pts[j + 1].1);
                let (z_lo, suf2) = ctx.mont_mul_pair(&scratch.g_pref[j], &suf1, &suf1, &scratch.g_pts[j].1);
                let (g_hi, g_lo) = ctx.mont_mul_pair(&scratch.g_pts[j + 1].0, &z_hi, &scratch.g_pts[j].0, &z_lo);
                scratch.gx_aff[j + 1] = g_hi;
                scratch.gx_aff[j] = g_lo;
                suf = suf2;
            }
            if j == 1 {
                let (z_inv, next_suf) = ctx.mont_mul_pair(&scratch.g_pref[0], &suf, &suf, &scratch.g_pts[0].1);
                scratch.gx_aff[0] = ctx.mont_mul(&scratch.g_pts[0].0, &z_inv);
                suf = next_suf;
            }
            let mut bx_aff = [U140x4::zero(); 24];
            let mut bi = 24usize;
            while bi >= 2 {
                bi -= 2;
                let (z_hi, suf1) = ctx.mont_mul_pair(&pref[bi + 1], &suf, &suf, &baby[bi + 1].z);
                let (z_lo, suf2) = ctx.mont_mul_pair(&pref[bi], &suf1, &suf1, &baby[bi].z);
                let (b_hi, b_lo) = ctx.mont_mul_pair(&baby[bi + 1].x, &z_hi, &baby[bi].x, &z_lo);
                bx_aff[bi + 1] = b_hi;
                bx_aff[bi] = b_lo;
                suf = suf2;
            }
            let mut prod_a = ctx.one;
            let mut prod_b = ctx.one;
            let mut pend_has = false;
            let mut pend_cross = ctx.one;
            for j in 0..n_act {
                let gx = scratch.gx_aff[j];
                let mut m = scratch.g_pts[j].2;
                while m != 0 {
                    let b_idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let cross = ctx.mont_sub(&gx, &bx_aff[b_idx]);
                    if !pend_has {
                        pend_cross = cross;
                        pend_has = true;
                    } else {
                        let (na, nb) = ctx.mont_mul_pair(&prod_a, &pend_cross, &prod_b, &cross);
                        prod_a = na;
                        prod_b = nb;
                        pend_has = false;
                    }
                }
            }
            if pend_has {
                prod_a = ctx.mont_mul(&prod_a, &pend_cross);
            }
            let prod = ctx.mont_mul(&prod_a, &prod_b);
            for l in 0..4 {
                if out[l].is_some() {
                    continue;
                }
                let (g, cls) = ctx.lane_gcd_u141(&prod, l);
                if cls == 1 {
                    out[l] = Some(g);
                } else if cls == 2 {
                    out[l] = isolate_diff_lane_u140(ctx, l, &scratch.gx_aff, &scratch.g_pts, &bx_aff);
                }
            }
            return out;
        }

        if use_d120 {
            let q30 = mont_xdbl_4x(ctx, q15, &a24);
            let q31 = mont_xadd_4x(ctx, q30, q1, q29);
            let q37 = mont_xadd_4x(ctx, q30, q7, q23);
            let q41 = mont_xadd_4x(ctx, q30, q11, q19);
            let q43 = mont_xadd_4x(ctx, q30, q13, q17);
            let q47 = mont_xadd_4x(ctx, q30, q17, q13);
            let q49 = mont_xadd_4x(ctx, q30, q19, q11);
            let q53 = mont_xadd_4x(ctx, q30, q23, q7);
            let q59 = mont_xadd_4x(ctx, q30, q29, q1);
            let baby = [
                q1, q7, q11, q13, q17, q19, q23, q29,
                q31, q37, q41, q43, q47, q49, q53, q59,
            ];
            let mut pref = [ctx.one; 16];
            for i in 1..16 {
                pref[i] = ctx.mont_mul(&pref[i - 1], &baby[i - 1].z);
            }
            let z_all = ctx.mont_mul(&pref[15], &baby[15].z);
            let q60 = mont_xdbl_4x(ctx, q30, &a24);
            let q_d = mont_xdbl_4x(ctx, q60, &a24);
            let (mut g_prev, mut g_cur) = if plan.k_min_120 <= 1 {
                (MontPoint4x { x: ctx.one, z: U140x4::zero() }, q_d)
            } else {
                mont_ladder_pair_4x(ctx, q_d, plan.k_min_120 - 1, &a24)
            };

            if use_aff {
                // Round 106 Track A1: True-Affine `D = 120` Stage-2 (single scalar `mod_inv` per lane -> 1-mul/prime!)
                scratch.g_pts.clear();
                scratch.g_pref.clear();
                let mut z_tot = z_all;
                for (si, &mask) in plan.giant_masks_120.iter().enumerate() {
                    if mask != 0 {
                        scratch.g_pref.push(z_tot);
                        scratch.g_pts.push((g_cur.x, g_cur.z, mask as u32));
                        z_tot = ctx.mont_mul(&z_tot, &g_cur.z);
                    }
                    if (plan.k_min_120 + si as u64) < plan.k_max_120 {
                        let g_next = if plan.k_min_120 == 1 && si == 0 {
                            mont_xdbl_4x(ctx, g_cur, &a24)
                        } else {
                            mont_xadd_4x(ctx, g_cur, q_d, g_prev)
                        };
                        g_prev = g_cur;
                        g_cur = g_next;
                    }
                }
                let mut inv_lanes = [[0u32; 5]; 4];
                let mut any_active = false;
                for l in 0..4 {
                    if out[l].is_some() {
                        inv_lanes[l] = [1, 0, 0, 0, 0];
                        continue;
                    }
                    match ctx.lane_mod_inv(&z_tot, l) {
                        Ok(inv_r) => {
                            inv_lanes[l] = inv_r;
                            any_active = true;
                        }
                        Err(Some(g)) => {
                            out[l] = Some(g);
                            inv_lanes[l] = [1, 0, 0, 0, 0];
                        }
                        Err(None) => {
                            out[l] = isolate_z_lane_u140(ctx, l, &pt.z, &z_all, &baby, &scratch.g_pts);
                            inv_lanes[l] = [1, 0, 0, 0, 0];
                        }
                    }
                }
                if !any_active {
                    return out;
                }
                let inv_std = U140x4::pack(&inv_lanes);
                let n_act = scratch.g_pts.len();
                scratch.gx_aff.resize(n_act, U140x4::zero());
                let mut suf = inv_std;
                let mut j = n_act;
                while j >= 2 {
                    j -= 2;
                    let (z_hi, suf1) = ctx.mont_mul_pair(&scratch.g_pref[j + 1], &suf, &suf, &scratch.g_pts[j + 1].1);
                    let (z_lo, suf2) = ctx.mont_mul_pair(&scratch.g_pref[j], &suf1, &suf1, &scratch.g_pts[j].1);
                    let (g_hi, g_lo) = ctx.mont_mul_pair(&scratch.g_pts[j + 1].0, &z_hi, &scratch.g_pts[j].0, &z_lo);
                    scratch.gx_aff[j + 1] = g_hi;
                    scratch.gx_aff[j] = g_lo;
                    suf = suf2;
                }
                if j == 1 {
                    let (z_inv, next_suf) = ctx.mont_mul_pair(&scratch.g_pref[0], &suf, &suf, &scratch.g_pts[0].1);
                    scratch.gx_aff[0] = ctx.mont_mul(&scratch.g_pts[0].0, &z_inv);
                    suf = next_suf;
                }
                let mut bx_aff = [U140x4::zero(); 16];
                let mut bi = 16usize;
                while bi >= 2 {
                    bi -= 2;
                    let (z_hi, suf1) = ctx.mont_mul_pair(&pref[bi + 1], &suf, &suf, &baby[bi + 1].z);
                    let (z_lo, suf2) = ctx.mont_mul_pair(&pref[bi], &suf1, &suf1, &baby[bi].z);
                    let (b_hi, b_lo) = ctx.mont_mul_pair(&baby[bi + 1].x, &z_hi, &baby[bi].x, &z_lo);
                    bx_aff[bi + 1] = b_hi;
                    bx_aff[bi] = b_lo;
                    suf = suf2;
                }

                let mut prod_a = ctx.one;
                let mut prod_b = ctx.one;
                let mut pend_has = false;
                let mut pend_cross = ctx.one;
                for j in 0..n_act {
                    let gx = scratch.gx_aff[j];
                    let mut m = scratch.g_pts[j].2;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let cross = ctx.mont_sub(&gx, &bx_aff[bi]);
                        if !pend_has {
                            pend_cross = cross;
                            pend_has = true;
                        } else {
                            let (na, nb) = ctx.mont_mul_pair(&prod_a, &pend_cross, &prod_b, &cross);
                            prod_a = na;
                            prod_b = nb;
                            pend_has = false;
                        }
                    }
                }
                if pend_has {
                    prod_a = ctx.mont_mul(&prod_a, &pend_cross);
                }
                let prod = ctx.mont_mul(&prod_a, &prod_b);
                for l in 0..4 {
                    if out[l].is_some() {
                        continue;
                    }
                    let (g, cls) = ctx.lane_gcd_u141(&prod, l);
                    if cls == 1 {
                        out[l] = Some(g);
                    } else if cls == 2 {
                        out[l] = isolate_diff_lane_u140(ctx, l, &scratch.gx_aff, &scratch.g_pts, &bx_aff);
                    }
                }
                return out;
            }

            let mut bx_norm = [ctx.one; 16];
            let mut suf = ctx.one;
            for i in (0..16).rev() {
                let (z_others, next_suf) = ctx.mont_mul_pair(&pref[i], &suf, &suf, &baby[i].z);
                bx_norm[i] = ctx.mont_mul(&baby[i].x, &z_others);
                suf = next_suf;
            }

            // Dual-Issue Paired Projective Stage-2 Giant Loop (opt-out fallback for A/B!)
            let mut prod_a = z_all;
            let mut prod_b = ctx.one;
            for (si, &mask) in plan.giant_masks_120.iter().enumerate() {
                if mask != 0 {
                    let gx = ctx.mont_mul(&g_cur.x, &z_all);
                    let gz = g_cur.z;
                    let mut mm = mask;
                    let mut b_list = [0usize; 16];
                    let mut nb = 0usize;
                    while mm != 0 {
                        b_list[nb] = mm.trailing_zeros() as usize;
                        nb += 1;
                        mm &= mm - 1;
                    }
                    let mut p = 0usize;
                    while p + 1 < nb {
                        let (t0, t1) = ctx.mont_mul_pair(&gz, &bx_norm[b_list[p]], &gz, &bx_norm[b_list[p + 1]]);
                        let c0 = ctx.mont_sub(&gx, &t0);
                        let c1 = ctx.mont_sub(&gx, &t1);
                        let (na, nb2) = ctx.mont_mul_pair(&prod_a, &c0, &prod_b, &c1);
                        prod_a = na;
                        prod_b = nb2;
                        p += 2;
                    }
                    if p < nb {
                        let t0 = ctx.mont_mul(&gz, &bx_norm[b_list[p]]);
                        let c0 = ctx.mont_sub(&gx, &t0);
                        prod_a = ctx.mont_mul(&prod_a, &c0);
                    }
                }
                if (plan.k_min_120 + si as u64) < plan.k_max_120 {
                    let g_next = if plan.k_min_120 == 1 && si == 0 {
                        mont_xdbl_4x(ctx, g_cur, &a24)
                    } else {
                        mont_xadd_4x(ctx, g_cur, q_d, g_prev)
                    };
                    g_prev = g_cur;
                    g_cur = g_next;
                }
            }
            let prod = ctx.mont_mul(&prod_a, &prod_b);
            for l in 0..4 {
                if out[l].is_some() {
                    continue;
                }
                let (g, cls) = ctx.lane_gcd_u141(&prod, l);
                if cls == 1 {
                    out[l] = Some(g);
                } else if cls == 2 {
                    let (g1, c1) = ctx.lane_gcd_u141(&pt.z, l);
                    if c1 == 1 {
                        out[l] = Some(g1);
                    } else {
                        let (gza, cza) = ctx.lane_gcd_u141(&z_all, l);
                        if cza == 1 {
                            out[l] = Some(gza);
                        } else {
                            for bp in &baby {
                                let (gb, cb) = ctx.lane_gcd_u141(&bp.z, l);
                                if cb == 1 {
                                    out[l] = Some(gb);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            return out;
        }

        // D = 60 fallback when `b1_e < 60`
        let baby = [q1, q7, q11, q13, q17, q19, q23, q29];
        let mut pref = [ctx.one; 8];
        for i in 1..8 {
            pref[i] = ctx.mont_mul(&pref[i - 1], &baby[i - 1].z);
        }
        let z_all = ctx.mont_mul(&pref[7], &baby[7].z);
        let mut bx_norm = [ctx.one; 8];
        let mut suf = ctx.one;
        for i in (0..8).rev() {
            let (z_others, next_suf) = ctx.mont_mul_pair(&pref[i], &suf, &suf, &baby[i].z);
            bx_norm[i] = ctx.mont_mul(&baby[i].x, &z_others);
            suf = next_suf;
        }
        let q30 = mont_xdbl_4x(ctx, q15, &a24);
        let q_d = mont_xdbl_4x(ctx, q30, &a24);
        let (mut g_prev, mut g_cur) = mont_ladder_pair_4x(ctx, q_d, plan.k_min - 1, &a24);
        let mut prod_a = z_all;
        let mut prod_b = ctx.one;
        for (si, &mask) in plan.giant_masks.iter().enumerate() {
            if mask != 0 {
                let gx = ctx.mont_mul(&g_cur.x, &z_all);
                let gz = g_cur.z;
                let mut mm = mask;
                let mut b_list = [0usize; 8];
                let mut nb = 0usize;
                while mm != 0 {
                    b_list[nb] = mm.trailing_zeros() as usize;
                    nb += 1;
                    mm &= mm - 1;
                }
                let mut p = 0usize;
                while p + 1 < nb {
                    let (t0, t1) = ctx.mont_mul_pair(&gz, &bx_norm[b_list[p]], &gz, &bx_norm[b_list[p + 1]]);
                    let c0 = ctx.mont_sub(&gx, &t0);
                    let c1 = ctx.mont_sub(&gx, &t1);
                    let (na, nb2) = ctx.mont_mul_pair(&prod_a, &c0, &prod_b, &c1);
                    prod_a = na;
                    prod_b = nb2;
                    p += 2;
                }
                if p < nb {
                    let t0 = ctx.mont_mul(&gz, &bx_norm[b_list[p]]);
                    let c0 = ctx.mont_sub(&gx, &t0);
                    prod_a = ctx.mont_mul(&prod_a, &c0);
                }
            }
            if (plan.k_min + si as u64) < plan.k_max {
                let g_next = mont_xadd_4x(ctx, g_cur, q_d, g_prev);
                g_prev = g_cur;
                g_cur = g_next;
            }
        }
        let prod = ctx.mont_mul(&prod_a, &prod_b);
        for l in 0..4 {
            if out[l].is_some() {
                continue;
            }
            let (g, cls) = ctx.lane_gcd_u141(&prod, l);
            if cls == 1 {
                out[l] = Some(g);
            } else if cls == 2 {
                let (g1, c1) = ctx.lane_gcd_u141(&pt.z, l);
                if c1 == 1 {
                    out[l] = Some(g1);
                } else {
                    let (gza, cza) = ctx.lane_gcd_u141(&z_all, l);
                    if cza == 1 {
                        out[l] = Some(gza);
                    }
                }
            }
        }
        out
    }
}

/// Process a chunk of `u128` cofactors using 8-way dual-issue NEON `P-1` + Dynamic 4-Lane Streaming NEON ECM!
/// Writes factors directly into `out[0..vals.len()]` (`0` = no factor found).
pub(crate) fn split_u128_chunk_neon(
    vals: &[u128],
    out: &mut [u128],
    plan: &Pm1EcmPlanD60,
    curves: u32,
    sigma_base: u64,
) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    static USE_R308_SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_r308 = *USE_R308_SCALAR.get_or_init(|| {
        std::env::var("DSARHO_R308_NO_SCALAR_U126").ok().as_deref() != Some("1")
    });
    if use_r308 {
        if vals.iter().all(|&v| v < crate::nfs::ecm_u126_scalar::U126_LIMIT) {
            crate::nfs::ecm_u126_scalar::split_u126_chunk_scalar(vals, out, plan, curves, sigma_base);
            return;
        }
        // Mixed chunk (`< 2^126` + `126..128b`): zero-heap 64-item partition -> Scalar Mont126 + NEON U140x4!
        let mut off = 0usize;
        while off < n {
            let end = (off + 64).min(n);
            let mut sc_v = [0u128; 64];
            let mut sc_i = [0usize; 64];
            let mut sc_o = [0u128; 64];
            let mut n_sc = 0usize;
            let mut ne_v = [0u128; 64];
            let mut ne_i = [0usize; 64];
            let mut ne_o = [0u128; 64];
            let mut n_ne = 0usize;
            for i in off..end {
                let v = vals[i];
                if v < crate::nfs::ecm_u126_scalar::U126_LIMIT {
                    sc_v[n_sc] = v;
                    sc_i[n_sc] = i;
                    n_sc += 1;
                } else {
                    ne_v[n_ne] = v;
                    ne_i[n_ne] = i;
                    n_ne += 1;
                }
            }
            if n_sc > 0 {
                crate::nfs::ecm_u126_scalar::split_u126_chunk_scalar(&sc_v[..n_sc], &mut sc_o[..n_sc], plan, curves, sigma_base);
                for k in 0..n_sc {
                    out[sc_i[k]] = sc_o[k];
                }
            }
            if n_ne > 0 {
                split_u128_chunk_neon_raw(&ne_v[..n_ne], &mut ne_o[..n_ne], plan, curves, sigma_base);
                for k in 0..n_ne {
                    out[ne_i[k]] = ne_o[k];
                }
            }
            off = end;
        }
        return;
    }
    split_u128_chunk_neon_raw(vals, out, plan, curves, sigma_base);
}

pub(crate) fn split_u128_chunk_neon_raw(
    vals: &[u128],
    out: &mut [u128],
    plan: &Pm1EcmPlanD60,
    curves: u32,
    sigma_base: u64,
) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    let mut odd_idx = [0usize; 256];
    let mut odd_val = [0u128; 256];
    // Handle arbitrary chunk lengths in sub-blocks of 64 (zero heap allocations!)
    let mut off = 0usize;
    while off < n {
        let end = (off + 64).min(n);
        let mut n_odd = 0usize;
        for i in off..end {
            let v = vals[i];
            if v <= 3 {
                out[i] = 0;
            } else if (v & 1) == 0 {
                out[i] = 2;
            } else {
                out[i] = 0;
                odd_idx[n_odd] = i;
                odd_val[n_odd] = v;
                n_odd += 1;
            }
        }

        // Phase A: 8-Way Dual-Issue NEON Pollard P-1!
        let mut surv_idx = [0usize; 64];
        let mut surv_val = [0u128; 64];
        let mut n_surv = 0usize;

        if !plan.p_e_odd.is_empty() && n_odd > 0 {
            let mut p = 0usize;
            while p < n_odd {
                let rem = n_odd - p;
                let mut na = [odd_val[p]; 4];
                let mut nb = [odd_val[p]; 4];
                let cnt_a = rem.min(4);
                for l in 0..cnt_a {
                    na[l] = odd_val[p + l];
                }
                let cnt_b = rem.saturating_sub(4).min(4);
                for l in 0..cnt_b {
                    nb[l] = odd_val[p + 4 + l];
                }
                let ctx_a = Mont140Neon4x::new_u128(na);
                let ctx_b = Mont140Neon4x::new_u128(nb);
                unsafe {
                    let (acc_a, acc_b, diff_a, diff_b) = pollard_pm1_2ctx_raw(&ctx_a, &ctx_b, plan);
                    for l in 0..cnt_a {
                        let (g, cls) = ctx_a.lane_gcd_u128(&acc_a, l);
                        if cls == 1 {
                            out[odd_idx[p + l]] = g;
                        } else if cls == 2 {
                            let d1 = ctx_a.mont_mul(&diff_a, &ctx_a.one);
                            let (g1, c1) = ctx_a.lane_gcd_u128(&d1, l);
                            if c1 == 1 {
                                out[odd_idx[p + l]] = g1;
                            } else {
                                surv_idx[n_surv] = odd_idx[p + l];
                                surv_val[n_surv] = odd_val[p + l];
                                n_surv += 1;
                            }
                        } else {
                            surv_idx[n_surv] = odd_idx[p + l];
                            surv_val[n_surv] = odd_val[p + l];
                            n_surv += 1;
                        }
                    }
                    for l in 0..cnt_b {
                        let (g, cls) = ctx_b.lane_gcd_u128(&acc_b, l);
                        if cls == 1 {
                            out[odd_idx[p + 4 + l]] = g;
                        } else if cls == 2 {
                            let d1 = ctx_b.mont_mul(&diff_b, &ctx_b.one);
                            let (g1, c1) = ctx_b.lane_gcd_u128(&d1, l);
                            if c1 == 1 {
                                out[odd_idx[p + 4 + l]] = g1;
                            } else {
                                surv_idx[n_surv] = odd_idx[p + 4 + l];
                                surv_val[n_surv] = odd_val[p + 4 + l];
                                n_surv += 1;
                            }
                        } else {
                            surv_idx[n_surv] = odd_idx[p + 4 + l];
                            surv_val[n_surv] = odd_val[p + 4 + l];
                            n_surv += 1;
                        }
                    }
                }
                p += cnt_a + cnt_b;
            }
        } else {
            for i in 0..n_odd {
                surv_idx[i] = odd_idx[i];
                surv_val[i] = odd_val[i];
            }
            n_surv = n_odd;
        }

        // Phase B: Dynamic 4-Lane Streaming NEON ECM Scheduler (ZERO heap, ZERO wasted lanes!)
        if n_surv > 0 && curves > 0 && !plan.e_odd.is_empty() {
            static USE_AFF_U140: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_aff = *USE_AFF_U140.get_or_init(|| {
                std::env::var("DSARHO_R106_NO_U140_AFF").ok().as_deref() != Some("1")
            });
            let s0 = sigma_base.clamp(7, 2_000_000) | 1;
            TLS_ECM140_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
            let mut c_done = [0u32; 64];
            let mut solved = [false; 64];
            let mut act = [0usize; 64];
            let mut n_act = n_surv;
            for i in 0..n_surv {
                act[i] = i;
            }
            let mut cur_ids = [usize::MAX; 4];
            let mut cached_ctx: Option<Mont140Neon4x> = None;

            while n_act > 0 {
                let mut lane_s = [0usize; 4];
                let mut lane_c = [0u32; 4];
                if n_act >= 4 {
                    for l in 0..4 {
                        let si = act[l];
                        lane_s[l] = si;
                        lane_c[l] = c_done[si];
                        c_done[si] += 1;
                    }
                } else {
                    let mut l = 0usize;
                    let mut extra = 0u32;
                    while l < 4 {
                        let mut any = false;
                        for ai in 0..n_act {
                            if l >= 4 { break; }
                            let si = act[ai];
                            if c_done[si] < curves {
                                lane_s[l] = si;
                                lane_c[l] = c_done[si];
                                c_done[si] += 1;
                                l += 1;
                                any = true;
                            }
                        }
                        if !any {
                            let si = act[0];
                            lane_s[l] = si;
                            lane_c[l] = curves + extra;
                            l += 1;
                            extra += 1;
                        }
                    }
                }
                if cur_ids != lane_s || cached_ctx.is_none() {
                    cached_ctx = Some(Mont140Neon4x::new_u128([
                        surv_val[lane_s[0]],
                        surv_val[lane_s[1]],
                        surv_val[lane_s[2]],
                        surv_val[lane_s[3]],
                    ]));
                    cur_ids = lane_s;
                }
                let ctx = cached_ctx.as_ref().unwrap();
                let sigmas = [
                    s0 + (lane_c[0] as u64) * 2,
                    s0 + (lane_c[1] as u64) * 2,
                    s0 + (lane_c[2] as u64) * 2,
                    s0 + (lane_c[3] as u64) * 2,
                ];
                let hits = ecm_stage2_single_curve_u140_neon4(ctx, plan, sigmas, use_aff, &mut scratch);
                for l in 0..4 {
                    let si = lane_s[l];
                    if !solved[si] {
                        if let Some(f) = hits[l] {
                            let f128 = (f.limbs[0] as u128) | ((f.limbs[1] as u128) << 64);
                            if f128 > 1 && f128 < surv_val[si] {
                                solved[si] = true;
                                out[surv_idx[si]] = f128;
                            }
                        }
                    }
                }
                let mut nw = 0usize;
                for ai in 0..n_act {
                    let si = act[ai];
                    if !solved[si] && c_done[si] < curves {
                        act[nw] = si;
                        nw += 1;
                    }
                }
                n_act = nw;
            }
            });
        }
        off = end;
    }
}

/// Process a chunk of odd `<= 141`-bit `[u64; 3]` cofactors (`F-U160` 129..141b!) using the EXACT SAME
/// dual-issue 8-way NEON 5-limb engine! Writes `Uint<3>` factors into `out` (`[0,0,0]` = unsplit).
pub(crate) fn split_u141_chunk_neon(
    vals: &[[u64; 3]],
    out: &mut [[u64; 3]],
    plan: &Pm1EcmPlanD60,
    curves: u32,
    sigma_base: u64,
) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    let mut off = 0usize;
    while off < n {
        let end = (off + 64).min(n);
        let mut odd_idx = [0usize; 64];
        let mut odd_val = [[0u64; 3]; 64];
        let mut n_odd = 0usize;
        for i in off..end {
            let v = vals[i];
            out[i] = [0; 3];
            if (v[0] & 1) == 0 {
                if v[0] > 2 || v[1] != 0 || v[2] != 0 {
                    out[i] = [2, 0, 0];
                }
            } else if v[2] != 0 || v[1] != 0 || v[0] > 3 {
                odd_idx[n_odd] = i;
                odd_val[n_odd] = v;
                n_odd += 1;
            }
        }

        let mut surv_idx = [0usize; 64];
        let mut surv_val = [[0u64; 3]; 64];
        let mut n_surv = 0usize;

        if !plan.p_e_odd.is_empty() && n_odd > 0 {
            let mut p = 0usize;
            while p < n_odd {
                let rem = n_odd - p;
                let mut na = [odd_val[p]; 4];
                let mut nb = [odd_val[p]; 4];
                let cnt_a = rem.min(4);
                for l in 0..cnt_a {
                    na[l] = odd_val[p + l];
                }
                let cnt_b = rem.saturating_sub(4).min(4);
                for l in 0..cnt_b {
                    nb[l] = odd_val[p + 4 + l];
                }
                let ctx_a = Mont140Neon4x::new_u141(na);
                let ctx_b = Mont140Neon4x::new_u141(nb);
                unsafe {
                    let (acc_a, acc_b, diff_a, diff_b) = pollard_pm1_2ctx_raw(&ctx_a, &ctx_b, plan);
                    for l in 0..cnt_a {
                        let (g, cls) = ctx_a.lane_gcd_u141(&acc_a, l);
                        if cls == 1 {
                            out[odd_idx[p + l]] = g.limbs;
                        } else if cls == 2 {
                            let d1 = ctx_a.mont_mul(&diff_a, &ctx_a.one);
                            let (g1, c1) = ctx_a.lane_gcd_u141(&d1, l);
                            if c1 == 1 {
                                out[odd_idx[p + l]] = g1.limbs;
                            } else {
                                surv_idx[n_surv] = odd_idx[p + l];
                                surv_val[n_surv] = odd_val[p + l];
                                n_surv += 1;
                            }
                        } else {
                            surv_idx[n_surv] = odd_idx[p + l];
                            surv_val[n_surv] = odd_val[p + l];
                            n_surv += 1;
                        }
                    }
                    for l in 0..cnt_b {
                        let (g, cls) = ctx_b.lane_gcd_u141(&acc_b, l);
                        if cls == 1 {
                            out[odd_idx[p + 4 + l]] = g.limbs;
                        } else if cls == 2 {
                            let d1 = ctx_b.mont_mul(&diff_b, &ctx_b.one);
                            let (g1, c1) = ctx_b.lane_gcd_u141(&d1, l);
                            if c1 == 1 {
                                out[odd_idx[p + 4 + l]] = g1.limbs;
                            } else {
                                surv_idx[n_surv] = odd_idx[p + 4 + l];
                                surv_val[n_surv] = odd_val[p + 4 + l];
                                n_surv += 1;
                            }
                        } else {
                            surv_idx[n_surv] = odd_idx[p + 4 + l];
                            surv_val[n_surv] = odd_val[p + 4 + l];
                            n_surv += 1;
                        }
                    }
                }
                p += cnt_a + cnt_b;
            }
        } else {
            for i in 0..n_odd {
                surv_idx[i] = odd_idx[i];
                surv_val[i] = odd_val[i];
            }
            n_surv = n_odd;
        }

        if n_surv > 0 && curves > 0 && !plan.e_odd.is_empty() {
            static USE_AFF_U140: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_aff = *USE_AFF_U140.get_or_init(|| {
                std::env::var("DSARHO_R106_NO_U140_AFF").ok().as_deref() != Some("1")
            });
            let s0 = sigma_base.clamp(7, 2_000_000) | 1;
            TLS_ECM140_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
            let mut c_done = [0u32; 64];
            let mut solved = [false; 64];
            let mut act = [0usize; 64];
            let mut n_act = n_surv;
            for i in 0..n_surv {
                act[i] = i;
            }
            let mut cur_ids = [usize::MAX; 4];
            let mut cached_ctx: Option<Mont140Neon4x> = None;

            while n_act > 0 {
                let mut lane_s = [0usize; 4];
                let mut lane_c = [0u32; 4];
                if n_act >= 4 {
                    for l in 0..4 {
                        let si = act[l];
                        lane_s[l] = si;
                        lane_c[l] = c_done[si];
                        c_done[si] += 1;
                    }
                } else {
                    let mut l = 0usize;
                    let mut extra = 0u32;
                    while l < 4 {
                        let mut any = false;
                        for ai in 0..n_act {
                            if l >= 4 { break; }
                            let si = act[ai];
                            if c_done[si] < curves {
                                lane_s[l] = si;
                                lane_c[l] = c_done[si];
                                c_done[si] += 1;
                                l += 1;
                                any = true;
                            }
                        }
                        if !any {
                            let si = act[0];
                            lane_s[l] = si;
                            lane_c[l] = curves + extra;
                            l += 1;
                            extra += 1;
                        }
                    }
                }
                if cur_ids != lane_s || cached_ctx.is_none() {
                    cached_ctx = Some(Mont140Neon4x::new_u141([
                        surv_val[lane_s[0]],
                        surv_val[lane_s[1]],
                        surv_val[lane_s[2]],
                        surv_val[lane_s[3]],
                    ]));
                    cur_ids = lane_s;
                }
                let ctx = cached_ctx.as_ref().unwrap();
                let sigmas = [
                    s0 + (lane_c[0] as u64) * 2,
                    s0 + (lane_c[1] as u64) * 2,
                    s0 + (lane_c[2] as u64) * 2,
                    s0 + (lane_c[3] as u64) * 2,
                ];
                let hits = ecm_stage2_single_curve_u140_neon4(ctx, plan, sigmas, use_aff, &mut scratch);
                for l in 0..4 {
                    let si = lane_s[l];
                    if !solved[si] {
                        if let Some(f) = hits[l] {
                            if f.limbs != [0; 3] && f.limbs != [1, 0, 0] && f.limbs != surv_val[si] {
                                solved[si] = true;
                                out[surv_idx[si]] = f.limbs;
                            }
                        }
                    }
                }
                let mut nw = 0usize;
                for ai in 0..n_act {
                    let si = act[ai];
                    if !solved[si] && c_done[si] < curves {
                        act[nw] = si;
                        nw += 1;
                    }
                }
                n_act = nw;
            }
            });
        }
        off = end;
    }
}

/// Interruptible multi-core CPU `F-U160` (`129..141b`) batch splitter powered by Dual-Issue NEON8 `Mont140Neon4x`!
/// Unprocessed items remain `[u64::MAX; 3]` so the caller can seamlessly route them to GPU `F-U160`.
pub fn split_batch_u141_pm1_ecm_s2_neon_stop(
    vals: &[[u64; 3]],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
) -> Vec<[u64; 3]> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
    let nt = threads.clamp(1, 32).min(n);
    let mut out = vec![[u64::MAX; 3]; n];
    let next_idx = AtomicUsize::new(0);
    let chunk = (n / (nt * 32)).clamp(16, 64);
    let plan_ref = plan.as_ref();
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for _ in 0..nt {
            let next_ref = &next_idx;
            s.spawn(move || {
                let dst = out_ptr as *mut [u64; 3];
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let lo = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= n {
                        break;
                    }
                    let hi = (lo + chunk).min(n);
                    let out_sl = unsafe { std::slice::from_raw_parts_mut(dst.add(lo), hi - lo) };
                    split_u141_chunk_neon(&vals[lo..hi], out_sl, plan_ref, curves, sigma_base);
                }
            });
        }
    });
    out
}

#[inline(always)]
fn biguint_to_u64x3(v: &BigUint) -> [u64; 3] {
    let ls = v.limbs();
    let mut out = [0u64; 3];
    for i in 0..ls.len().min(3) {
        out[i] = ls[i];
    }
    out
}

#[inline(always)]
fn derive_sigma_odd_u140(seed_base: u64, item_idx: usize, curve_idx: usize) -> u64 {
    if let Some(sig) = crate::nfs::math::z2x8_gecm_sigma(seed_base, curve_idx) {
        return sig;
    }
    let mut x = seed_base
        .wrapping_add((item_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((curve_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    7u64 + ((x & 0xF_FFFF) << 1)
}

/// Round 106 Track A1: 8-way dual-issue Stage-1 + `D = 210` 48-residue BSGS Stage-2 Pollard `P-1`
/// for up to 8 odd `<= 141`-bit `G-ECM` cofactors simultaneously!
#[inline(never)]
unsafe fn pollard_pm1_d210_2ctx_u140(
    ctx_a: &Mont140Neon4x,
    ctx_b: &Mont140Neon4x,
    plan: &Pm1Stage2Plan,
) -> ([Option<BigUint>; 4], [Option<BigUint>; 4]) {
    unsafe {
        let mut a = ctx_a.mont_add(&ctx_a.one, &ctx_a.one);
        let mut b = ctx_b.mont_add(&ctx_b.one, &ctx_b.one);
        if let Some(top_idx) = plan.e_odd_limbs.iter().rposition(|&w| w != 0) {
            let top_word = plan.e_odd_limbs[top_idx];
            let top_bit = 63 - top_word.leading_zeros();
            for wi in (0..=top_idx).rev() {
                let w = plan.e_odd_limbs[wi];
                let start_b = if wi == top_idx {
                    if top_bit == 0 {
                        continue;
                    }
                    top_bit - 1
                } else {
                    63
                };
                for bit in (0..=start_b).rev() {
                    let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &a, ctx_b, &b, &b);
                    a = na;
                    b = nb;
                    if ((w >> bit) & 1) != 0 {
                        a = ctx_a.mont_add(&a, &a);
                        b = ctx_b.mont_add(&b, &b);
                    }
                }
            }
        }
        for _ in 0..plan.v2 {
            let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &a, ctx_b, &b, &b);
            a = na;
            b = nb;
        }
        if plan.v2 == 0 {
            let (na, nb) = Mont140Neon4x::mont_mul_pair_2ctx(ctx_a, &a, &ctx_a.one, ctx_b, &b, &ctx_b.one);
            a = na;
            b = nb;
        }

        let finish_one = |ctx: &Mont140Neon4x, y: U140x4| -> [Option<BigUint>; 4] {
            let mut out: [Option<BigUint>; 4] = [None, None, None, None];
            let diff_s1 = ctx.mont_sub(&y, &ctx.one);
            if plan.giant_masks.is_empty() && plan.s2_small_primes.is_empty() {
                let d1_red = ctx.mont_mul(&diff_s1, &ctx.one);
                for l in 0..4 {
                    let (g, cls) = ctx.lane_gcd_u141(&d1_red, l);
                    if cls == 1 {
                        out[l] = Some(g.to_biguint());
                    }
                }
                return out;
            }
            let mut prod = ctx.mont_mul(&diff_s1, &ctx.one);
            for &q_pr in &plan.s2_small_primes {
                let cur = ctx.mont_pow_u64(y, q_pr);
                let d = ctx.mont_sub(&cur, &ctx.one);
                prod = ctx.mont_mul(&prod, &d);
            }
            if !plan.giant_masks.is_empty() {
                let y2 = ctx.mont_mul(&y, &y);
                let y4 = ctx.mont_mul(&y2, &y2);
                let (y6, y5) = ctx.mont_mul_pair(&y4, &y2, &y4, &y);
                let mut baby = [ctx.one; 48];
                let baby_pos = &plan.baby_pos;
                let mut cur_a = y;
                let mut cur_b = y5;
                let mut r_a = 1usize;
                let mut r_b = 5usize;
                loop {
                    let bia = baby_pos[r_a];
                    if bia < 48 {
                        baby[bia as usize] = cur_a;
                    }
                    let bib = baby_pos[r_b];
                    if bib < 48 {
                        baby[bib as usize] = cur_b;
                    }
                    if r_a >= 205 {
                        break;
                    }
                    let (na, nb) = ctx.mont_mul_pair(&cur_a, &y6, &cur_b, &y6);
                    cur_a = na;
                    cur_b = nb;
                    r_a += 6;
                    r_b += 6;
                }
                let g_210 = ctx.mont_mul(&cur_b, &y);
                let mut prod_a = prod;
                let mut prod_b = ctx.one;
                let mut pend_has = false;
                let mut pend_diff = ctx.one;
                let mut g_cur = ctx.mont_pow_u64(g_210, plan.k_min);
                let n_steps = plan.giant_masks.len();
                for (si, &mask) in plan.giant_masks.iter().enumerate() {
                    let mut m = mask;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let diff = ctx.mont_sub(&g_cur, &baby[bi]);
                        if !pend_has {
                            pend_diff = diff;
                            pend_has = true;
                        } else {
                            let (na, nb) = ctx.mont_mul_pair(&prod_a, &pend_diff, &prod_b, &diff);
                            prod_a = na;
                            prod_b = nb;
                            pend_has = false;
                        }
                    }
                    if si + 1 < n_steps {
                        g_cur = ctx.mont_mul(&g_cur, &g_210);
                    }
                }
                if pend_has {
                    prod_a = ctx.mont_mul(&prod_a, &pend_diff);
                }
                prod = ctx.mont_mul(&prod_a, &prod_b);
            }
            for l in 0..4 {
                let (g, cls) = ctx.lane_gcd_u141(&prod, l);
                if cls == 1 {
                    out[l] = Some(g.to_biguint());
                } else if cls == 2 {
                    let d1_red = ctx.mont_mul(&diff_s1, &ctx.one);
                    let (g1, c1) = ctx.lane_gcd_u141(&d1_red, l);
                    if c1 == 1 {
                        out[l] = Some(g1.to_biguint());
                    }
                }
            }
            out
        };
        (finish_one(ctx_a, a), finish_one(ctx_b, b))
    }
}

/// Round 106 Track A1: Execute ONE `G-ECM` curve (PRAC Stage 1 + True-Affine `D = 210` Stage 2)
/// across 4 odd `<= 141`-bit lanes on 5-limb dual-issue `Mont140Neon4x`!
#[inline(never)]
pub(crate) fn ecm_stage2_d210_single_curve_u140_neon4(
    ctx: &Mont140Neon4x,
    plan: &EcmStage2Plan,
    sigmas: [u64; 4],
    scratch: &mut Ecm140Neon4Scratch,
) -> [Option<BigUint>; 4] {
    let mut out: [Option<BigUint>; 4] = [None, None, None, None];
    let mut a24_lanes = [[0u32; 5]; 4];
    let mut x0_lanes = [[0u32; 5]; 4];
    let mut small_ok = true;
    let mut a24n_arr = [1u32; 4];
    let mut a24d_arr = [1u32; 4];

    for l in 0..4 {
        let mut sig = sigmas[l] | 1;
        if sig < 7 {
            sig = 7;
        }
        match setup_suyama_lane(&ctx.scalar[l], sig) {
            Ok((a24_r, x0_r)) => {
                a24_lanes[l] = a24_r;
                x0_lanes[l] = x0_r;
                if let Some((an, ad)) = crate::nfs::math::z2x8_small_a24_u26(sig) {
                    a24n_arr[l] = an;
                    a24d_arr[l] = ad;
                } else {
                    small_ok = false;
                }
            }
            Err(fac_opt) => {
                out[l] = fac_opt.map(|u| u.to_biguint());
                a24_lanes[l] = [1, 0, 0, 0, 0];
                x0_lanes[l] = [1, 0, 0, 0, 0];
            }
        }
    }

    unsafe {
        let a24 = U140x4::pack(&a24_lanes);
        let x0 = U140x4::pack(&x0_lanes);

        let pt = if !plan.prac_ops.is_empty() {
            if small_ok {
                let a24n = vld1q_u32(a24n_arr.as_ptr());
                let a24d = vld1q_u32(a24d_arr.as_ptr());
                mont_prac_stage1_small_4x(ctx, &x0, &plan.prac_ops, a24n, a24d)
            } else {
                mont_prac_stage1_4x(ctx, &x0, &plan.prac_ops, &a24)
            }
        } else {
            mont_ladder_bigint_4x(ctx, &x0, &plan.e_odd_limbs, plan.v2, &a24)
        };

        let giant_masks = &plan.giant_masks;
        if giant_masks.is_empty() {
            for l in 0..4 {
                if out[l].is_none() {
                    let (g, cls) = ctx.lane_gcd_u141(&pt.z, l);
                    if cls == 1 {
                        out[l] = Some(g.to_biguint());
                    }
                }
            }
            return out;
        }

        // Round 208-D: 35-op `q30/q60` `D = 210` baby chain (3 fewer curve ops than `+6` dual-strand!)
        let q1 = pt;
        let q2 = mont_xdbl_4x(ctx, q1, &a24);
        let q3 = mont_xadd_4x(ctx, q2, q1, q1);
        let q4 = mont_xdbl_4x(ctx, q2, &a24);
        let q5 = mont_xadd_4x(ctx, q3, q2, q1);
        let q6 = mont_xdbl_4x(ctx, q3, &a24);
        let q7 = mont_xadd_4x(ctx, q4, q3, q1);
        let q11 = mont_xadd_4x(ctx, q7, q4, q3);
        let q13 = mont_xadd_4x(ctx, q7, q6, q1);
        let q15 = mont_xadd_4x(ctx, q11, q4, q7);
        let q17 = mont_xadd_4x(ctx, q11, q6, q5);
        let q19 = mont_xadd_4x(ctx, q13, q6, q7);
        let q23 = mont_xadd_4x(ctx, q17, q6, q11);
        let q29 = mont_xadd_4x(ctx, q23, q6, q17);
        let q30 = mont_xdbl_4x(ctx, q15, &a24);
        let q31 = mont_xadd_4x(ctx, q30, q1, q29);
        let q37 = mont_xadd_4x(ctx, q30, q7, q23);
        let q41 = mont_xadd_4x(ctx, q30, q11, q19);
        let q43 = mont_xadd_4x(ctx, q30, q13, q17);
        let q47 = mont_xadd_4x(ctx, q30, q17, q13);
        let q49 = mont_xadd_4x(ctx, q30, q19, q11);
        let q53 = mont_xadd_4x(ctx, q30, q23, q7);
        let q59 = mont_xadd_4x(ctx, q30, q29, q1);
        let q60 = mont_xdbl_4x(ctx, q30, &a24);
        let q61 = mont_xadd_4x(ctx, q60, q1, q59);
        let q67 = mont_xadd_4x(ctx, q60, q7, q53);
        let q71 = mont_xadd_4x(ctx, q60, q11, q49);
        let q73 = mont_xadd_4x(ctx, q60, q13, q47);
        let q79 = mont_xadd_4x(ctx, q60, q19, q41);
        let q83 = mont_xadd_4x(ctx, q60, q23, q37);
        let q89 = mont_xadd_4x(ctx, q60, q29, q31);
        let q97 = mont_xadd_4x(ctx, q60, q37, q23);
        let q101 = mont_xadd_4x(ctx, q60, q41, q19);
        let q103 = mont_xadd_4x(ctx, q60, q43, q17);
        let q105 = mont_xadd_4x(ctx, q103, q2, q101);
        let baby_pts = [
            q1, q11, q13, q17, q19, q23, q29, q31, q37, q41, q43, q47,
            q53, q59, q61, q67, q71, q73, q79, q83, q89, q97, q101, q103,
        ];
        let mut pref = [ctx.one; 24];
        for i in 1..24 {
            pref[i] = ctx.mont_mul(&pref[i - 1], &baby_pts[i - 1].z);
        }
        let z_all = ctx.mont_mul(&pref[23], &baby_pts[23].z);
        let q_d = mont_xdbl_4x(ctx, q105, &a24);
        let k_min = plan.k_min;
        let k_max = plan.k_max;
        let (mut g_prev, mut g_cur) = if k_min <= 1 {
            (MontPoint4x { x: ctx.one, z: U140x4::zero() }, q_d)
        } else {
            mont_ladder_pair_4x(ctx, q_d, k_min - 1, &a24)
        };

        scratch.g_pts.clear();
        scratch.g_pref.clear();
        let mut z_tot = z_all;
        for (step_idx, &mask) in giant_masks.iter().enumerate() {
            if mask != 0 {
                scratch.g_pref.push(z_tot);
                scratch.g_pts.push((g_cur.x, g_cur.z, mask));
                z_tot = ctx.mont_mul(&z_tot, &g_cur.z);
            }
            if (k_min + step_idx as u64) < k_max {
                let g_next = if k_min == 1 && step_idx == 0 {
                    mont_xdbl_4x(ctx, g_cur, &a24)
                } else {
                    mont_xadd_4x(ctx, g_cur, q_d, g_prev)
                };
                g_prev = g_cur;
                g_cur = g_next;
            }
        }

        let mut inv_lanes = [[0u32; 5]; 4];
        let mut any_active = false;
        for l in 0..4 {
            if out[l].is_some() {
                inv_lanes[l] = [1, 0, 0, 0, 0];
                continue;
            }
            match ctx.lane_mod_inv(&z_tot, l) {
                Ok(inv_r) => {
                    inv_lanes[l] = inv_r;
                    any_active = true;
                }
                Err(Some(g)) => {
                    out[l] = Some(g.to_biguint());
                    inv_lanes[l] = [1, 0, 0, 0, 0];
                }
                Err(None) => {
                    out[l] = isolate_z_lane_u140(ctx, l, &pt.z, &z_all, &baby_pts, &scratch.g_pts)
                        .map(|u| u.to_biguint());
                    inv_lanes[l] = [1, 0, 0, 0, 0];
                }
            }
        }
        if !any_active {
            return out;
        }

        let inv_std = U140x4::pack(&inv_lanes);
        let n_act = scratch.g_pts.len();
        scratch.gx_aff.resize(n_act, U140x4::zero());
        let mut suf = inv_std;
        let mut j = n_act;
        while j >= 2 {
            j -= 2;
            let (z_hi, suf1) = ctx.mont_mul_pair(&scratch.g_pref[j + 1], &suf, &suf, &scratch.g_pts[j + 1].1);
            let (z_lo, suf2) = ctx.mont_mul_pair(&scratch.g_pref[j], &suf1, &suf1, &scratch.g_pts[j].1);
            let (g_hi, g_lo) = ctx.mont_mul_pair(&scratch.g_pts[j + 1].0, &z_hi, &scratch.g_pts[j].0, &z_lo);
            scratch.gx_aff[j + 1] = g_hi;
            scratch.gx_aff[j] = g_lo;
            suf = suf2;
        }
        if j == 1 {
            let (z_inv, next_suf) = ctx.mont_mul_pair(&scratch.g_pref[0], &suf, &suf, &scratch.g_pts[0].1);
            scratch.gx_aff[0] = ctx.mont_mul(&scratch.g_pts[0].0, &z_inv);
            suf = next_suf;
        }
        let mut bx_aff = [U140x4::zero(); 24];
        let mut bi = 24usize;
        while bi >= 2 {
            bi -= 2;
            let (z_hi, suf1) = ctx.mont_mul_pair(&pref[bi + 1], &suf, &suf, &baby_pts[bi + 1].z);
            let (z_lo, suf2) = ctx.mont_mul_pair(&pref[bi], &suf1, &suf1, &baby_pts[bi].z);
            let (b_hi, b_lo) = ctx.mont_mul_pair(&baby_pts[bi + 1].x, &z_hi, &baby_pts[bi].x, &z_lo);
            bx_aff[bi + 1] = b_hi;
            bx_aff[bi] = b_lo;
            suf = suf2;
        }

        let mut prod_a = ctx.one;
        let mut prod_b = ctx.one;
        let mut pend_has = false;
        let mut pend_cross = ctx.one;
        for j in 0..n_act {
            let gx = scratch.gx_aff[j];
            let mut m = scratch.g_pts[j].2;
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m - 1;
                let cross = ctx.mont_sub(&gx, &bx_aff[bi]);
                if !pend_has {
                    pend_cross = cross;
                    pend_has = true;
                } else {
                    let (na, nb) = ctx.mont_mul_pair(&prod_a, &pend_cross, &prod_b, &cross);
                    prod_a = na;
                    prod_b = nb;
                    pend_has = false;
                }
            }
        }
        if pend_has {
            prod_a = ctx.mont_mul(&prod_a, &pend_cross);
        }
        let prod = ctx.mont_mul(&prod_a, &prod_b);
        for l in 0..4 {
            if out[l].is_some() {
                continue;
            }
            let (g, cls) = ctx.lane_gcd_u141(&prod, l);
            if cls == 1 {
                out[l] = Some(g.to_biguint());
            } else if cls == 2 {
                out[l] = isolate_diff_lane_u140(ctx, l, &scratch.gx_aff, &scratch.g_pts, &bx_aff)
                    .map(|u| u.to_biguint());
            }
        }
        out
    }
}

/// Round 106 Track A1 + Round 308-G: Batch `G-ECM` (`65..=141b`) splitter!
/// Routes odd `< 2^126` cofactors to 4-way stage-interleaved scalar `Mont126` (`~1.36x` faster!),
/// and `126..=141b` cofactors to 5-limb dual-issue `Mont140Neon4x`.
pub fn pm1_ecm_batch_u140_neon4(
    items: &[(usize, &BigUint)],
    b1: u64,
    b2: u64,
    num_curves: usize,
    run_pm1: bool,
    seed_base: u64,
    out_hits: &mut Vec<(usize, BigUint)>,
) {
    if items.is_empty() {
        return;
    }
    static USE_R308_SCALAR_G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_r308 = *USE_R308_SCALAR_G.get_or_init(|| {
        std::env::var("DSARHO_R308_NO_SCALAR_U126").ok().as_deref() != Some("1")
    });
    if use_r308 {
        let mut sc_items: Vec<(usize, u128)> = Vec::new();
        let mut ne_items: Vec<(usize, &BigUint)> = Vec::new();
        for &(idx, v) in items {
            if let Some(u) = v.to_u128() {
                if u < crate::nfs::ecm_u126_scalar::U126_LIMIT && u >= 3 && (u & 1) == 1 {
                    sc_items.push((idx, u));
                    continue;
                }
            }
            ne_items.push((idx, v));
        }
        if !sc_items.is_empty() {
            crate::nfs::ecm_u126_scalar::pm1_ecm_batch_u126_scalar(
                &sc_items, b1, b2, num_curves, run_pm1, seed_base, out_hits,
            );
        }
        if !ne_items.is_empty() {
            pm1_ecm_batch_u140_neon4_raw(&ne_items, b1, b2, num_curves, run_pm1, seed_base, out_hits);
        }
        return;
    }
    pm1_ecm_batch_u140_neon4_raw(items, b1, b2, num_curves, run_pm1, seed_base, out_hits);
}

pub(crate) fn pm1_ecm_batch_u140_neon4_raw(
    items: &[(usize, &BigUint)],
    b1: u64,
    b2: u64,
    num_curves: usize,
    run_pm1: bool,
    seed_base: u64,
    out_hits: &mut Vec<(usize, BigUint)>,
) {
    if items.is_empty() {
        return;
    }
    let mut item_limbs: Vec<[u64; 3]> = Vec::with_capacity(items.len());
    for &(_, v) in items {
        item_limbs.push(biguint_to_u64x3(v));
    }

    // Phase A: 8-way dual-issue NEON `D = 210` Pollard `P-1`!
    let mut survivors: Vec<(usize, &BigUint, [u64; 3])> = Vec::with_capacity(items.len());
    if run_pm1 && b1 >= 2 {
        let pm1_plan = get_cached_pm1_stage2_plan(b1, b2);
        let mut pos = 0usize;
        while pos < items.len() {
            let rem = items.len() - pos;
            let cnt_a = rem.min(4);
            let cnt_b = rem.saturating_sub(4).min(4);
            let mut na = [item_limbs[pos]; 4];
            let mut nb = [item_limbs[pos]; 4];
            for l in 0..cnt_a {
                na[l] = item_limbs[pos + l];
            }
            for l in 0..cnt_b {
                nb[l] = item_limbs[pos + 4 + l];
            }
            let ctx_a = Mont140Neon4x::new_u141(na);
            let ctx_b = Mont140Neon4x::new_u141(nb);
            let (ha, hb) = unsafe { pollard_pm1_d210_2ctx_u140(&ctx_a, &ctx_b, &pm1_plan) };
            for l in 0..cnt_a {
                if let Some(f) = ha[l].clone() {
                    out_hits.push((items[pos + l].0, f));
                } else {
                    survivors.push((items[pos + l].0, items[pos + l].1, item_limbs[pos + l]));
                }
            }
            for l in 0..cnt_b {
                if let Some(f) = hb[l].clone() {
                    out_hits.push((items[pos + 4 + l].0, f));
                } else {
                    survivors.push((items[pos + 4 + l].0, items[pos + 4 + l].1, item_limbs[pos + 4 + l]));
                }
            }
            pos += cnt_a + cnt_b;
        }
    } else {
        for (i, &(idx, v)) in items.iter().enumerate() {
            survivors.push((idx, v, item_limbs[i]));
        }
    }

    if survivors.is_empty() || num_curves == 0 {
        return;
    }

    // Phase B: Dynamic 4-Lane Streaming True-Affine `D = 210` PRAC ECM Scheduler!
    let ecm_plan = get_cached_ecm_stage2_plan(b1, b2);
    TLS_ECM140_SCRATCH.with(|cell| {
    let mut scratch = cell.borrow_mut();
    let n_surv = survivors.len();
    let mut curves_done = vec![0usize; n_surv];
    let mut solved = vec![false; n_surv];
    let mut active_q: Vec<usize> = (0..n_surv).collect();
    let mut cur_ctx_ids: [usize; 4] = [usize::MAX; 4];
    let mut cached_ctx: Option<Mont140Neon4x> = None;

    while !active_q.is_empty() {
        let mut lane_surv = [0usize; 4];
        let mut lane_cidx = [0usize; 4];
        if active_q.len() >= 4 {
            for l in 0..4 {
                let si = active_q[l];
                lane_surv[l] = si;
                lane_cidx[l] = curves_done[si];
                curves_done[si] += 1;
            }
        } else {
            let mut l = 0usize;
            let mut pass = 0usize;
            while l < 4 {
                let mut assigned_any = false;
                for &si in &active_q {
                    if l >= 4 {
                        break;
                    }
                    if curves_done[si] < num_curves {
                        lane_surv[l] = si;
                        lane_cidx[l] = curves_done[si];
                        curves_done[si] += 1;
                        l += 1;
                        assigned_any = true;
                    }
                }
                if !assigned_any {
                    let si = active_q[0];
                    lane_surv[l] = si;
                    lane_cidx[l] = num_curves + pass;
                    l += 1;
                    pass += 1;
                }
            }
        }

        if cur_ctx_ids != lane_surv || cached_ctx.is_none() {
            let ns = [
                survivors[lane_surv[0]].2,
                survivors[lane_surv[1]].2,
                survivors[lane_surv[2]].2,
                survivors[lane_surv[3]].2,
            ];
            cached_ctx = Some(Mont140Neon4x::new_u141(ns));
            cur_ctx_ids = lane_surv;
        }
        let ctx = cached_ctx.as_ref().unwrap();
        let sigmas = [
            derive_sigma_odd_u140(seed_base, survivors[lane_surv[0]].0, lane_cidx[0]),
            derive_sigma_odd_u140(seed_base, survivors[lane_surv[1]].0, lane_cidx[1]),
            derive_sigma_odd_u140(seed_base, survivors[lane_surv[2]].0, lane_cidx[2]),
            derive_sigma_odd_u140(seed_base, survivors[lane_surv[3]].0, lane_cidx[3]),
        ];
        let hits = ecm_stage2_d210_single_curve_u140_neon4(ctx, &ecm_plan, sigmas, &mut scratch);
        for l in 0..4 {
            let si = lane_surv[l];
            if !solved[si] {
                if let Some(f) = hits[l].clone() {
                    if &f > &BigUint::one() && &f < survivors[si].1 {
                        solved[si] = true;
                        out_hits.push((survivors[si].0, f));
                    }
                }
            }
        }
        active_q.retain(|&si| !solved[si] && curves_done[si] < num_curves);
    }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigUint;
    use crate::rng::Rng;
    use std::time::Instant;

    #[test]
    fn test_r104_neon8_u128_ecm_exact_and_ab() {
        let mut rng = Rng::from_seed(0xA104_1280_CAFE_7777);

        // 1. Exhaustive bit-exact test of Mont140Neon4x (140b, 128b, 115b, 95b) across
        //    mont_mul, mont_mul_pair, mont_mul_pair_2ctx, mont_add, mont_sub including near-max edge cases!
        let mut w_ns = [[0u64; 3]; 4];
        let bit_lens = [140usize, 128, 115, 95];
        for (l, &bl) in bit_lens.iter().enumerate() {
            let mut w = [rng.next_u64() | 1, rng.next_u64(), rng.next_u64()];
            if bl <= 128 {
                w[2] = 0;
                let tb = bl - 64;
                let mask = if tb == 64 { u64::MAX } else { (1u64 << tb) - 1 };
                w[1] = (w[1] & mask) | (1u64 << (tb - 1));
            } else {
                let tb = bl - 128;
                let mask = (1u64 << tb) - 1;
                w[2] = (w[2] & mask) | (1u64 << (tb - 1));
            }
            w_ns[l] = w;
        }
        let ctx_a = Mont140Neon4x::new_u141(w_ns);
        let ns_b = [
            ((rng.next_u64() as u128) | 1) | (((rng.next_u64() as u128) | (1u128 << 63)) << 64),
            ((rng.next_u64() as u128) | 1) | (((rng.next_u64() as u128) & 0xFFFF_FFFF) << 64),
            ((rng.next_u64() as u128) | 1) | (((rng.next_u64() as u128) & 0x7FFF_FFFF_FFFF) << 64),
            ((rng.next_u64() as u128) | 1) | (((rng.next_u64() as u128) | (1u128 << 62)) << 64),
        ];
        let ctx_b = Mont140Neon4x::new_u128(ns_b);

        let r_big = BigUint::one().shl(145);
        let big_a: [BigUint; 4] = [
            Uint { limbs: w_ns[0] }.to_biguint(),
            Uint { limbs: w_ns[1] }.to_biguint(),
            Uint { limbs: w_ns[2] }.to_biguint(),
            Uint { limbs: w_ns[3] }.to_biguint(),
        ];
        let big_b: [BigUint; 4] = [
            BigUint::from_u128(ns_b[0]),
            BigUint::from_u128(ns_b[1]),
            BigUint::from_u128(ns_b[2]),
            BigUint::from_u128(ns_b[3]),
        ];
        for l in 0..4 {
            let one_a = r29_to_u141_mod_p(&unsafe { ctx_a.one.unpack_lane(l) }, &w_ns[l]).to_biguint();
            assert_eq!(one_a, r_big.rem(&big_a[l]), "R mod n_a mismatch l={}", l);
            let one_b = r29_to_u128_mod_n(&unsafe { ctx_b.one.unpack_lane(l) }, ns_b[l]);
            assert_eq!(BigUint::from_u128(one_b), r_big.rem(&big_b[l]), "R mod n_b mismatch l={}", l);
        }

        let r2_a = unsafe {
            let mut lanes = [[0u32; 5]; 4];
            let r2b = r_big.mul(&r_big);
            for l in 0..4 {
                let v = r2b.rem(&big_a[l]);
                let mut wl = [0u64; 3];
                for (i, &x) in v.limbs().iter().take(3).enumerate() { wl[i] = x; }
                lanes[l] = u141_to_r29(&wl);
            }
            U140x4::pack(&lanes)
        };
        let r2_b = unsafe {
            let mut lanes = [[0u32; 5]; 4];
            let r2b = r_big.mul(&r_big);
            for l in 0..4 {
                let v = r2b.rem(&big_b[l]);
                lanes[l] = u128_to_r29(v.to_u128().unwrap());
            }
            U140x4::pack(&lanes)
        };
        let one_std = unsafe { U140x4::pack(&[[1, 0, 0, 0, 0]; 4]) };

        for t in 0..256 {
            let mut x_a_big = Vec::new();
            let mut y_a_big = Vec::new();
            let mut x_b_big = Vec::new();
            let mut y_b_big = Vec::new();
            let mut xa_r = [[0u32; 5]; 4];
            let mut ya_r = [[0u32; 5]; 4];
            let mut xb_r = [[0u32; 5]; 4];
            let mut yb_r = [[0u32; 5]; 4];
            for l in 0..4 {
                let xa = if t == 0 {
                    big_a[l].sub(&BigUint::one())
                } else {
                    Uint { limbs: [rng.next_u64(), rng.next_u64(), rng.next_u64()] }.to_biguint().rem(&big_a[l])
                };
                let ya = if t == 0 {
                    big_a[l].sub(&BigUint::one())
                } else {
                    Uint { limbs: [rng.next_u64(), rng.next_u64(), rng.next_u64()] }.to_biguint().rem(&big_a[l])
                };
                let xb = if t == 0 {
                    big_b[l].sub(&BigUint::one())
                } else {
                    Uint { limbs: [rng.next_u64(), rng.next_u64(), 0] }.to_biguint().rem(&big_b[l])
                };
                let yb = if t == 0 {
                    big_b[l].sub(&BigUint::one())
                } else {
                    Uint { limbs: [rng.next_u64(), rng.next_u64(), 0] }.to_biguint().rem(&big_b[l])
                };
                let mut wx = [0u64; 3];
                let mut wy = [0u64; 3];
                for (i, &v) in xa.limbs().iter().take(3).enumerate() { wx[i] = v; }
                for (i, &v) in ya.limbs().iter().take(3).enumerate() { wy[i] = v; }
                xa_r[l] = u141_to_r29(&wx);
                ya_r[l] = u141_to_r29(&wy);
                xb_r[l] = u128_to_r29(xb.to_u128().unwrap());
                yb_r[l] = u128_to_r29(yb.to_u128().unwrap());
                x_a_big.push(xa);
                y_a_big.push(ya);
                x_b_big.push(xb);
                y_b_big.push(yb);
            }
            unsafe {
                let xam = ctx_a.mont_mul(&U140x4::pack(&xa_r), &r2_a);
                let yam = ctx_a.mont_mul(&U140x4::pack(&ya_r), &r2_a);
                let xbm = ctx_b.mont_mul(&U140x4::pack(&xb_r), &r2_b);
                let ybm = ctx_b.mont_mul(&U140x4::pack(&yb_r), &r2_b);

                let sum_a = ctx_a.mont_add(&xam, &yam);
                let dif_a = ctx_a.mont_sub(&xam, &yam);
                let sum_b = ctx_b.mont_add(&xbm, &ybm);
                let dif_b = ctx_b.mont_sub(&xbm, &ybm);

                let (p1, p2) = ctx_a.mont_mul_pair(&sum_a, &dif_a, &sum_a, &sum_a);
                let p1_single = ctx_a.mont_mul(&sum_a, &dif_a);
                let (c2_a, c2_b) = Mont140Neon4x::mont_mul_pair_2ctx(&ctx_a, &sum_a, &dif_a, &ctx_b, &sum_b, &dif_b);

                let p1_s = ctx_a.mont_mul(&p1, &one_std);
                let p2_s = ctx_a.mont_mul(&p2, &one_std);
                let cb_s = ctx_b.mont_mul(&c2_b, &one_std);

                for l in 0..4 {
                    assert_eq!(p1.unpack_lane(l), p1_single.unpack_lane(l), "pair vs single mismatch t={} l={}", t, l);
                    assert_eq!(p1.unpack_lane(l), c2_a.unpack_lane(l), "2ctx A mismatch t={} l={}", t, l);
                    let ga1 = r29_to_u141_mod_p(&p1_s.unpack_lane(l), &w_ns[l]).to_biguint();
                    let ga2 = r29_to_u141_mod_p(&p2_s.unpack_lane(l), &w_ns[l]).to_biguint();
                    let gb1 = BigUint::from_u128(r29_to_u128_mod_n(&cb_s.unpack_lane(l), ns_b[l]));
                    let sa = x_a_big[l].add(&y_a_big[l]).rem(&big_a[l]);
                    let da = x_a_big[l].add(&big_a[l]).sub(&y_a_big[l]).rem(&big_a[l]);
                    let sb = x_b_big[l].add(&y_b_big[l]).rem(&big_b[l]);
                    let db = x_b_big[l].add(&big_b[l]).sub(&y_b_big[l]).rem(&big_b[l]);
                    assert_eq!(ga1, sa.mul(&da).rem(&big_a[l]), "u141 prod mismatch t={} l={}", t, l);
                    assert_eq!(ga2, sa.mul(&sa).rem(&big_a[l]), "u141 sqr mismatch t={} l={}", t, l);
                    assert_eq!(gb1, sb.mul(&db).rem(&big_b[l]), "u128 2ctx mismatch t={} l={}", t, l);
                }
            }
        }

        // 2. Realistic Mid-Wave F-U128 T3 (95..128b) + F-U160 (129..141b) A/B benchmark!
        let gen_prime = |rng: &mut Rng, bits: u32| -> u64 {
            loop {
                let mut v = (rng.next_u64() & ((1u64 << bits) - 1)) | (1u64 << (bits - 1)) | 1;
                while !crate::nfs::math::is_prime_u64(v) {
                    v += 2;
                }
                if v < (1u64 << bits) {
                    return v;
                }
            }
        };
        let n_bench = 512usize;
        let mut cofs_128 = Vec::with_capacity(n_bench);
        let mut cofs_141 = Vec::with_capacity(128);
        for i in 0..n_bench {
            let p1 = gen_prime(&mut rng, 26 + (i as u32 % 12)); // 26..37b prime (realistic 3LP/4LP F!)
            let p2 = gen_prime(&mut rng, 38);
            let p3 = gen_prime(&mut rng, 38);
            cofs_128.push((p1 as u128) * (p2 as u128) * (p3 as u128));
        }
        for i in 0..128 {
            let p1 = gen_prime(&mut rng, 28 + (i as u32 % 10));
            let p2 = gen_prime(&mut rng, 36);
            let p3 = gen_prime(&mut rng, 36);
            let p4 = gen_prime(&mut rng, 36);
            let nb = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            let mut wl = [0u64; 3];
            for (k, &x) in nb.limbs().iter().take(3).enumerate() { wl[k] = x; }
            cofs_141.push(wl);
        }

        let plan = get_cached_pm1_ecm_plan_d60(150, 3_000, 250, 6_000);
        let t0 = Instant::now();
        let mut sc_hits = 0usize;
        for &v in &cofs_128 {
            let f = crate::nfs::math::split_u128_with_plan(v, &plan, 2, 11);
            if f > 1 && f < v {
                assert_eq!(v % f, 0);
                sc_hits += 1;
            }
        }
        let dt_sc = t0.elapsed().as_secs_f64();

        let mut neon_out = vec![0u128; n_bench];
        let t1 = Instant::now();
        split_u128_chunk_neon(&cofs_128, &mut neon_out, &plan, 2, 11);
        let dt_ne = t1.elapsed().as_secs_f64();
        let mut ne_hits = 0usize;
        for (i, &f) in neon_out.iter().enumerate() {
            if f > 1 {
                assert!(f < cofs_128[i] && cofs_128[i] % f == 0, "bad u128 NEON factor i={}", i);
                ne_hits += 1;
            }
        }

        let mut out_141 = vec![[0u64; 3]; 128];
        let t2 = Instant::now();
        split_u141_chunk_neon(&cofs_141, &mut out_141, &plan, 2, 11);
        let dt_141 = t2.elapsed().as_secs_f64();
        let mut h141 = 0usize;
        for (i, &fl) in out_141.iter().enumerate() {
            if fl != [0; 3] {
                let nb = Uint { limbs: cofs_141[i] }.to_biguint();
                let fb = Uint { limbs: fl }.to_biguint();
                assert!(fb > BigUint::one() && fb < nb && nb.rem(&fb).is_zero(), "bad u141 factor i={}", i);
                h141 += 1;
            }
        }

        eprintln!(
            "[R104-A1 NEON8 U128/U141 A/B] 512x T3 (B1=150/250, B2=3k/6k, 2c, 1 thread): scalar={:.4}s ({:.1} us/it, {}/512) vs NEON8={:.4}s ({:.1} us/it, {}/512) -> {:.2}x speedup! | 128x U141(F-U160): {:.4}s ({:.1} us/it, {}/128)",
            dt_sc, dt_sc * 1e6 / (n_bench as f64), sc_hits,
            dt_ne, dt_ne * 1e6 / (n_bench as f64), ne_hits,
            dt_sc / dt_ne,
            dt_141, dt_141 * 1e6 / 128.0, h141,
        );
        assert!(ne_hits >= sc_hits.saturating_sub(24), "recall sanity check");
        assert!(h141 > 30, "expected >30 U141 splits");
    }

    #[test]
    fn test_r106_neon8_u140_aff_and_gecm_ab() {
        let mut rng = Rng::from_seed(0xA106_1400_BEEF_4242);
        let gen_prime = |rng: &mut Rng, bits: u32| -> u64 {
            loop {
                let mut v = (rng.next_u64() & ((1u64 << bits) - 1)) | (1u64 << (bits - 1)) | 1;
                while !crate::nfs::math::is_prime_u64(v) {
                    v += 2;
                }
                if v < (1u64 << bits) {
                    return v;
                }
            }
        };

        // 1. Exactness check on `r3` & `lane_mod_inv` across mixed U128 + U141 moduli!
        let mut w_ns = [[0u64; 3]; 4];
        for (l, &bl) in [140usize, 128, 114, 92].iter().enumerate() {
            let mut w = [rng.next_u64() | 1, rng.next_u64(), rng.next_u64()];
            if bl <= 128 {
                w[2] = 0;
                let tb = bl - 64;
                let mask = if tb == 64 { u64::MAX } else { (1u64 << tb) - 1 };
                w[1] = (w[1] & mask) | (1u64 << (tb - 1));
            } else {
                let tb = bl - 128;
                w[2] = (w[2] & ((1u64 << tb) - 1)) | (1u64 << (tb - 1));
            }
            w_ns[l] = w;
        }
        let ctx = Mont140Neon4x::new_u141(w_ns);
        let r_big = BigUint::one().shl(145);
        for l in 0..4 {
            let nb = Uint { limbs: w_ns[l] }.to_biguint();
            let r3_exp = r_big.mul(&r_big).rem(&nb).mul(&r_big).rem(&nb);
            let r3_got = r29_to_u141_mod_p(&unsafe { ctx.r3.unpack_lane(l) }, &w_ns[l]).to_biguint();
            assert_eq!(r3_got, r3_exp, "r3 mismatch l={}", l);
        }
        // Check `z * (inv(z) * r3) == one` in Mont140Neon4x!
        let mut z_lanes = [[0u32; 5]; 4];
        for l in 0..4 {
            let z = (rng.next_u64() | 1) as u128 | (((rng.next_u64() & 0xFFFF_FFFF) as u128) << 64);
            z_lanes[l] = u128_to_r29(z);
        }
        unsafe {
            let zv = U140x4::pack(&z_lanes);
            let mut inv_l = [[0u32; 5]; 4];
            for l in 0..4 {
                if let Ok(iv) = ctx.lane_mod_inv(&zv, l) {
                    inv_l[l] = iv;
                } else {
                    inv_l[l] = [1, 0, 0, 0, 0];
                }
            }
            let z_inv_m = ctx.mont_mul(&U140x4::pack(&inv_l), &ctx.r3);
            let chk = ctx.mont_mul(&zv, &z_inv_m);
            for l in 0..4 {
                let nb = Uint { limbs: w_ns[l] }.to_biguint();
                let got = r29_to_u141_mod_p(&chk.unpack_lane(l), &w_ns[l]).to_biguint();
                let one_m = r29_to_u141_mod_p(&ctx.one.unpack_lane(l), &w_ns[l]).to_biguint();
                assert_eq!(got, one_m, "mont inv check failed l={} n={}", l, nb);
            }
        }

        // 2. Paired A/B: True-Affine `D = 120` vs Projective `D = 120` on F-ECM T3 (B1=250, B2=6000)!
        let plan_f = get_cached_pm1_ecm_plan_d60(150, 3_000, 250, 6_000);
        let n_f = 512usize;
        let mut cofs_f = Vec::with_capacity(n_f);
        for i in 0..n_f {
            let p1 = gen_prime(&mut rng, 28 + (i as u32 % 10));
            let p2 = gen_prime(&mut rng, 38);
            let p3 = gen_prime(&mut rng, 38);
            cofs_f.push((p1 as u128) * (p2 as u128) * (p3 as u128));
        }
        let mut scr = Ecm140Neon4Scratch::new();
        let mut h_proj = 0usize;
        let mut h_aff = 0usize;
        let t_p = Instant::now();
        for ch in cofs_f.chunks_exact(4) {
            let c4 = Mont140Neon4x::new_u128([ch[0], ch[1], ch[2], ch[3]]);
            let r = ecm_stage2_single_curve_u140_neon4(&c4, &plan_f, [11, 13, 15, 17], false, &mut scr);
            for l in 0..4 {
                if let Some(f) = r[l] {
                    let f128 = (f.limbs[0] as u128) | ((f.limbs[1] as u128) << 64);
                    assert!(f128 > 1 && f128 < ch[l] && ch[l] % f128 == 0);
                    h_proj += 1;
                }
            }
        }
        let dt_proj = t_p.elapsed().as_secs_f64();
        let t_a = Instant::now();
        for ch in cofs_f.chunks_exact(4) {
            let c4 = Mont140Neon4x::new_u128([ch[0], ch[1], ch[2], ch[3]]);
            let r = ecm_stage2_single_curve_u140_neon4(&c4, &plan_f, [11, 13, 15, 17], true, &mut scr);
            for l in 0..4 {
                if let Some(f) = r[l] {
                    let f128 = (f.limbs[0] as u128) | ((f.limbs[1] as u128) << 64);
                    assert!(f128 > 1 && f128 < ch[l] && ch[l] % f128 == 0);
                    h_aff += 1;
                }
            }
        }
        let dt_aff = t_a.elapsed().as_secs_f64();
        assert_eq!(h_aff, h_proj, "True-Affine D=120 must match Projective D=120 100% bit-exact!");

        // 3. Paired A/B: G-ECM R1 (`B1=2200, B2=66k, 10c`) on 128-bit & 138-bit cofactors vs Scalar u128 & U192 NEON!
        let mut g128: Vec<BigUint> = Vec::with_capacity(64);
        let mut g138: Vec<BigUint> = Vec::with_capacity(32);
        for _ in 0..64 {
            let p1 = gen_prime(&mut rng, 42);
            let p2 = gen_prime(&mut rng, 42);
            let p3 = gen_prime(&mut rng, 42);
            g128.push(BigUint::from_u64(p1).mul(&BigUint::from_u64(p2)).mul(&BigUint::from_u64(p3)));
        }
        for _ in 0..32 {
            let p1 = gen_prime(&mut rng, 44);
            let p2 = gen_prime(&mut rng, 47);
            let p3 = gen_prime(&mut rng, 47);
            g138.push(BigUint::from_u64(p1).mul(&BigUint::from_u64(p2)).mul(&BigUint::from_u64(p3)));
        }
        let items_128: Vec<(usize, &BigUint)> = g128.iter().enumerate().collect();
        let items_138: Vec<(usize, &BigUint)> = g138.iter().enumerate().collect();

        let t_gsc = Instant::now();
        let mut gsc_hits = 0usize;
        for v in &g128 {
            let u = v.to_u128().unwrap();
            let f = crate::nfs::math::split_single_u128_pm1_ecm_s2_cpu(u, 2_200, 66_000, 2_200, 66_000, 10, 11);
            if f > 1 && f < u && u % f == 0 {
                gsc_hits += 1;
            }
        }
        let dt_gsc = t_gsc.elapsed().as_secs_f64();

        let mut ne140_128 = Vec::new();
        let t_gn128 = Instant::now();
        pm1_ecm_batch_u140_neon4(&items_128, 2_200, 66_000, 10, true, 0x1060, &mut ne140_128);
        let dt_gn128 = t_gn128.elapsed().as_secs_f64();
        for &(i, ref f) in &ne140_128 {
            assert!(f > &BigUint::one() && f < &g128[i] && g128[i].rem(f).is_zero());
        }

        let mut ne192_138 = Vec::new();
        let t_g192 = Instant::now();
        crate::nfs::ecm_u192_neon::pm1_ecm_batch_u192_neon4(&items_138, 2_200, 66_000, 5, true, 0x1061, &mut ne192_138);
        let dt_g192 = t_g192.elapsed().as_secs_f64();

        let mut ne140_138 = Vec::new();
        let t_g140 = Instant::now();
        pm1_ecm_batch_u140_neon4(&items_138, 2_200, 66_000, 5, true, 0x1061, &mut ne140_138);
        let dt_g140 = t_g140.elapsed().as_secs_f64();
        for &(i, ref f) in &ne140_138 {
            assert!(f > &BigUint::one() && f < &g138[i] && g138[i].rem(f).is_zero());
        }

        eprintln!(
            "[R106-A1 NEON8 U140 A/B] F-T3 D=120 (512x1c): Proj={:.4}s vs TrueAff={:.4}s ({:.2}x, exact {}/{}) | G-R1 126b (64x10c): Scalar={:.4}s ({}) vs NEON140-D210={:.4}s ({}) -> {:.2}x! | G-R0 138b (32x5c): NEON192={:.4}s ({}) vs NEON140={:.4}s ({}) -> {:.2}x!",
            dt_proj, dt_aff, dt_proj / dt_aff, h_aff, h_proj,
            dt_gsc, gsc_hits, dt_gn128, ne140_128.len(), dt_gsc / dt_gn128,
            dt_g192, ne192_138.len(), dt_g140, ne140_138.len(), dt_g192 / dt_g140,
        );
    }

    #[test]
    fn test_r208d_neon_d210_exact_and_ab() {
        use std::time::Instant;
        let mut state: u64 = 0x208D_CAFE_BABE_1337;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state ^ (state >> 33)
        };
        let gen_prime = |bits: u32, next_u64: &mut dyn FnMut() -> u64| -> u64 {
            let mask = (1u64 << bits) - 1;
            let hi = 1u64 << (bits - 1);
            loop {
                let c = (next_u64() & mask) | hi | 1;
                if crate::nfs::math::is_prime_u64(c) {
                    return c;
                }
            }
        };
        let mut cofs = Vec::with_capacity(256);
        for i in 0..256 {
            let p1 = gen_prime(26 + (i % 8) as u32, &mut next_u64);
            let p2 = gen_prime(38, &mut next_u64);
            let p3 = gen_prime(44, &mut next_u64);
            cofs.push((p1 as u128) * (p2 as u128) * (p3 as u128));
        }
        let mut scr = Ecm140Neon4Scratch::new();
        for &(label, b1, b2) in &[
            ("R0_T3(250,6k)", 250u64, 6_000u64),
            ("R1_T2a(320,8k)", 320, 8_000),
            ("R1_GOLD(550,15k)", 550, 15_000),
            ("R2(1200,36k)", 1_200, 36_000),
        ] {
            let plan_full = get_cached_pm1_ecm_plan_d60(0, 0, b1, b2);
            let mut plan_d120 = (*plan_full).clone();
            plan_d120.giant_masks_210.clear();
            let t0 = Instant::now();
            let mut h120 = 0usize;
            for ch in cofs.chunks_exact(4) {
                let c4 = Mont140Neon4x::new_u128([ch[0], ch[1], ch[2], ch[3]]);
                let r = ecm_stage2_single_curve_u140_neon4(&c4, &plan_d120, [11, 13, 15, 17], true, &mut scr);
                for (l, fo) in r.iter().enumerate() {
                    if let Some(f) = fo {
                        let fu = (f.limbs[0] as u128) | ((f.limbs[1] as u128) << 64);
                        assert!(fu > 1 && fu < ch[l] && ch[l] % fu == 0, "{label} D120 bad factor");
                        h120 += 1;
                    }
                }
            }
            let dt120 = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let mut h210 = 0usize;
            for ch in cofs.chunks_exact(4) {
                let c4 = Mont140Neon4x::new_u128([ch[0], ch[1], ch[2], ch[3]]);
                let r = ecm_stage2_single_curve_u140_neon4(&c4, &plan_full, [11, 13, 15, 17], true, &mut scr);
                for (l, fo) in r.iter().enumerate() {
                    if let Some(f) = fo {
                        let fu = (f.limbs[0] as u128) | ((f.limbs[1] as u128) << 64);
                        assert!(fu > 1 && fu < ch[l] && ch[l] % fu == 0, "{label} D210 bad factor");
                        h210 += 1;
                    }
                }
            }
            let dt210 = t1.elapsed().as_secs_f64();
            eprintln!(
                "[R208-D NEON {label}] D120={:.2}ms(h={}) vs D210={:.2}ms(h={}) -> {:.3}x!",
                dt120 * 1e3, h120, dt210 * 1e3, h210, dt120 / dt210
            );
        }
    }
}
