//! Round 103 Track A2: Zero-Conditional-Subtract 4-Way Lockstep NEON Radix-`2^28` `U192`
//! Pollard `P-1` + Zero-Temp PRAC + Dual-Strand `D = 210` True-Affine Stage-2 ECM (`aarch64`).
//!
//! # Mathematical Foundation
//! - Any odd composite $n < 2^{192}$ is represented in 7 limbs of 28 bits ($B = 2^{28}$, $R = B^7 = 2^{196}$).
//! - Because $16 n < 2^{196} = R$, for ANY redundant inputs $0 \le a, b < 4n$ (all 7 limbs $< 2^{28}$):
//!   $$\mathrm{MontMul}(a, b) = \frac{a \cdot b + M \cdot n}{2^{196}} < n\!\left(1 + \frac{16 n}{2^{196}}\right) < 2n < 2^{193}$$
//!   so EVERY `mont_mul_4x` and `mont_sqr_4x` output is strictly $< 2n$ with **ZERO conditional subtraction of $n$**!
//! - Addition `mont_add_4x(a, b)` maps $[0, 2n)^2 \to [0, 4n)$ and subtraction `mont_sub_4x(a, b) = a + 2n - b`
//!   uses signed arithmetic right-shift `vshrq_n_s32::<28>` to map $[0, 2n)^2 \to (0, 4n)$ with **ZERO branches**.
//! - All 4 lanes carry independent moduli `[n0, n1, n2, n3]` at zero extra cost, enabling BOTH:
//!   1. 4 different cofactors in lockstep via a dynamic 4-lane streaming scheduler (zero wasted lanes on early split!),
//!   2. 4 curves on a single remaining tail cofactor (`[n, n, n, n]`).

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::arch::asm;

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint};
use crate::nfs::math::{
    classify_uint_gcd, gcd_uint_odd, get_cached_ecm_stage2_plan, get_cached_pm1_stage2_plan,
    mod_div_mont_odd_u64, mod_inv_odd_uint, EcmStage2Plan, Pm1Stage2Plan, PRAC_ZT_FINISH,
    PRAC_ZT_INIT_R3, PRAC_ZT_INIT_R5, PRAC_ZT_R24, PRAC_ZT_R3, PRAC_ZT_R5, PRAC_ZT_R9,
};

const MASK28: u32 = 0x0FFF_FFFF;

/// 4 parallel 192-bit integers in radix-`2^28` (`7 x uint32x4_t`, 112 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub struct U192x4 {
    pub limbs: [uint32x4_t; 7],
}

impl U192x4 {
    #[inline(always)]
    pub unsafe fn zero() -> Self {
        unsafe {
            let z = vdupq_n_u32(0);
            Self { limbs: [z; 7] }
        }
    }

    /// Pack 4 radix-`2^28` limb arrays `[u32; 7]` (one per lane) into 7 `uint32x4_t` vectors.
    #[inline(always)]
    pub unsafe fn pack(lanes: &[[u32; 7]; 4]) -> Self {
        unsafe {
            let mut out = [vdupq_n_u32(0); 7];
            for j in 0..7 {
                let arr = [lanes[0][j], lanes[1][j], lanes[2][j], lanes[3][j]];
                out[j] = vld1q_u32(arr.as_ptr());
            }
            Self { limbs: out }
        }
    }

    /// Unpack lane `l in 0..4` as a `[u32; 7]` radix-`2^28` array.
    #[inline(always)]
    pub unsafe fn unpack_lane(&self, lane: usize) -> [u32; 7] {
        let mut out = [0u32; 7];
        let ptr = self.limbs.as_ptr() as *const [u32; 4];
        unsafe {
            for j in 0..7 {
                out[j] = (*ptr.add(j))[lane];
            }
        }
        out
    }
}

/// Convert `Uint<3>` (`< 2^192`) to 7 radix-`2^28` limbs.
#[inline(always)]
pub fn uint3_to_r28(u: &[u64; 3]) -> [u32; 7] {
    let w0 = u[0];
    let w1 = u[1];
    let w2 = u[2];
    [
        (w0 as u32) & MASK28,
        ((w0 >> 28) as u32) & MASK28,
        (((w0 >> 56) | (w1 << 8)) as u32) & MASK28,
        ((w1 >> 20) as u32) & MASK28,
        (((w1 >> 48) | (w2 << 16)) as u32) & MASK28,
        ((w2 >> 12) as u32) & MASK28,
        (w2 >> 40) as u32,
    ]
}

/// Convert a radix-`2^28` value `< 2*p` (with `p < 2^192`) to canonical `Uint<3>` `< p`.
#[inline(always)]
pub fn r28_to_uint3_mod_p(r: &[u32; 7], p: &[u64; 3]) -> Uint<3> {
    let r0 = r[0] as u64;
    let r1 = r[1] as u64;
    let r2 = r[2] as u64;
    let r3 = r[3] as u64;
    let r4 = r[4] as u64;
    let r5 = r[5] as u64;
    let r6 = r[6] as u64;

    let w0 = r0 | (r1 << 28) | (r2 << 56);
    let w1 = (r2 >> 8) | (r3 << 20) | (r4 << 48);
    let w2 = (r4 >> 16) | (r5 << 12) | (r6 << 40);
    let hi = r6 >> 24; // 0 or 1 (since r < 2n < 2^193)

    let mut limbs = [w0, w1, w2];
    let ge_p = if hi != 0 {
        true
    } else if limbs[2] != p[2] {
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

/// Double `[u64; 3]` modulo `p` (where input `< p`).
#[inline(always)]
fn mod_double_u3(a: &[u64; 3], p: &[u64; 3]) -> [u64; 3] {
    let w0 = a[0] << 1;
    let w1 = (a[1] << 1) | (a[0] >> 63);
    let w2 = (a[2] << 1) | (a[1] >> 63);
    let hi = a[2] >> 63;
    let ge = if hi != 0 {
        true
    } else if w2 != p[2] {
        w2 > p[2]
    } else if w1 != p[1] {
        w1 > p[1]
    } else {
        w0 >= p[0]
    };
    if ge {
        let (d0, b0) = w0.overflowing_sub(p[0]);
        let (d1a, b1a) = w1.overflowing_sub(p[1]);
        let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
        let b1 = (b1a as u64) + (b1b as u64);
        let d2 = w2.wrapping_sub(p[2]).wrapping_sub(b1);
        [d0, d1, d2]
    } else {
        [w0, w1, w2]
    }
}

/// Multiply a `Uint<3>` residue mod `p` by `16 = 2^4` (converts `2^192`-Mont to `2^196`-Mont!).
#[inline(always)]
fn shift4_mod_p(mut a: [u64; 3], p: &[u64; 3]) -> [u64; 3] {
    for _ in 0..4 {
        a = mod_double_u3(&a, p);
    }
    a
}

/// 4-way NEON Montgomery context supporting 4 independent odd 192-bit moduli simultaneously!
#[repr(C, align(16))]
pub struct Mont192Neon4x {
    pub p: U192x4,
    pub two_p: U192x4,
    pub p_inv28: uint32x4_t,
    pub one: U192x4, // 2^196 mod n
    pub r2: U192x4,  // 2^392 mod n
    pub r3: U192x4,  // 2^588 mod n (for true-affine Stage 2)
    pub scalar: [MontCtx<3>; 4],
}

impl Mont192Neon4x {
    /// Construct a 4-way context from 4 odd `BigUint` moduli (`< 2^192`).
    pub fn new(ns: [&BigUint; 4]) -> Self {
        let scalar = [
            MontCtx::<3>::new(ns[0]),
            MontCtx::<3>::new(ns[1]),
            MontCtx::<3>::new(ns[2]),
            MontCtx::<3>::new(ns[3]),
        ];
        let mut p_lanes = [[0u32; 7]; 4];
        let mut two_p_lanes = [[0u32; 7]; 4];
        let mut pinv_arr = [0u32; 4];
        let mut one_lanes = [[0u32; 7]; 4];
        let mut r2_lanes = [[0u32; 7]; 4];

        for l in 0..4 {
            let pl = &scalar[l].p.limbs;
            let pr = uint3_to_r28(pl);
            p_lanes[l] = pr;

            let mut c = 0u32;
            for j in 0..6 {
                let s = (pr[j] << 1) + c;
                two_p_lanes[l][j] = s & MASK28;
                c = s >> 28;
            }
            two_p_lanes[l][6] = (pr[6] << 1) + c;

            // -p0^{-1} mod 2^28 via 5 Newton iterations mod 2^32
            let p0 = pr[0];
            let mut inv = 1u32;
            for _ in 0..5 {
                inv = inv.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inv)));
            }
            pinv_arr[l] = inv.wrapping_neg() & MASK28;

            // R_28 mod p = 2^196 mod p = 16 * (2^192 mod p)
            let one_28 = shift4_mod_p(scalar[l].one.limbs, pl);
            one_lanes[l] = uint3_to_r28(&one_28);

            // R_28^2 mod p = 2^392 mod p = 256 * (2^384 mod p)
            let r2_28 = shift4_mod_p(shift4_mod_p(scalar[l].r2.limbs, pl), pl);
            r2_lanes[l] = uint3_to_r28(&r2_28);
        }

        unsafe {
            let p = U192x4::pack(&p_lanes);
            let two_p = U192x4::pack(&two_p_lanes);
            let p_inv28 = vld1q_u32(pinv_arr.as_ptr());
            let one = U192x4::pack(&one_lanes);
            let r2 = U192x4::pack(&r2_lanes);
            let mut ctx = Self {
                p,
                two_p,
                p_inv28,
                one,
                r2,
                r3: U192x4::zero(),
                scalar,
            };
            ctx.r3 = ctx.mont_mul(&r2, &r2);
            ctx
        }
    }

    /// Zero-branch 4-way addition `a + b` in radix `2^28` (`[0, 2n)^2 -> [0, 4n)`).
    #[inline(always)]
    pub unsafe fn mont_add(&self, a: &U192x4, b: &U192x4) -> U192x4 {
        unsafe {
            let mask = vdupq_n_u32(MASK28);
            let s0 = vaddq_u32(a.limbs[0], b.limbs[0]);
            let r0 = vandq_u32(s0, mask);
            let c0 = vshrq_n_u32::<28>(s0);

            let s1 = vaddq_u32(vaddq_u32(a.limbs[1], b.limbs[1]), c0);
            let r1 = vandq_u32(s1, mask);
            let c1 = vshrq_n_u32::<28>(s1);

            let s2 = vaddq_u32(vaddq_u32(a.limbs[2], b.limbs[2]), c1);
            let r2 = vandq_u32(s2, mask);
            let c2 = vshrq_n_u32::<28>(s2);

            let s3 = vaddq_u32(vaddq_u32(a.limbs[3], b.limbs[3]), c2);
            let r3 = vandq_u32(s3, mask);
            let c3 = vshrq_n_u32::<28>(s3);

            let s4 = vaddq_u32(vaddq_u32(a.limbs[4], b.limbs[4]), c3);
            let r4 = vandq_u32(s4, mask);
            let c4 = vshrq_n_u32::<28>(s4);

            let s5 = vaddq_u32(vaddq_u32(a.limbs[5], b.limbs[5]), c4);
            let r5 = vandq_u32(s5, mask);
            let c5 = vshrq_n_u32::<28>(s5);

            let r6 = vaddq_u32(vaddq_u32(a.limbs[6], b.limbs[6]), c5);
            U192x4 { limbs: [r0, r1, r2, r3, r4, r5, r6] }
        }
    }

    /// Zero-branch 4-way subtraction `a + 2n - b` in radix `2^28` (`[0, 2n)^2 -> (0, 4n)`).
    #[inline(always)]
    pub unsafe fn mont_sub(&self, a: &U192x4, b: &U192x4) -> U192x4 {
        unsafe {
            let mask = vdupq_n_u32(MASK28);
            let tp = &self.two_p.limbs;

            let d0 = vsubq_s32(
                vaddq_s32(vreinterpretq_s32_u32(a.limbs[0]), vreinterpretq_s32_u32(tp[0])),
                vreinterpretq_s32_u32(b.limbs[0]),
            );
            let r0 = vandq_u32(vreinterpretq_u32_s32(d0), mask);
            let c0 = vshrq_n_s32::<28>(d0);

            let d1 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[1]), vreinterpretq_s32_u32(tp[1])),
                    vreinterpretq_s32_u32(b.limbs[1]),
                ),
                c0,
            );
            let r1 = vandq_u32(vreinterpretq_u32_s32(d1), mask);
            let c1 = vshrq_n_s32::<28>(d1);

            let d2 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[2]), vreinterpretq_s32_u32(tp[2])),
                    vreinterpretq_s32_u32(b.limbs[2]),
                ),
                c1,
            );
            let r2 = vandq_u32(vreinterpretq_u32_s32(d2), mask);
            let c2 = vshrq_n_s32::<28>(d2);

            let d3 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[3]), vreinterpretq_s32_u32(tp[3])),
                    vreinterpretq_s32_u32(b.limbs[3]),
                ),
                c2,
            );
            let r3 = vandq_u32(vreinterpretq_u32_s32(d3), mask);
            let c3 = vshrq_n_s32::<28>(d3);

            let d4 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[4]), vreinterpretq_s32_u32(tp[4])),
                    vreinterpretq_s32_u32(b.limbs[4]),
                ),
                c3,
            );
            let r4 = vandq_u32(vreinterpretq_u32_s32(d4), mask);
            let c4 = vshrq_n_s32::<28>(d4);

            let d5 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[5]), vreinterpretq_s32_u32(tp[5])),
                    vreinterpretq_s32_u32(b.limbs[5]),
                ),
                c4,
            );
            let r5 = vandq_u32(vreinterpretq_u32_s32(d5), mask);
            let c5 = vshrq_n_s32::<28>(d5);

            let d6 = vaddq_s32(
                vsubq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(a.limbs[6]), vreinterpretq_s32_u32(tp[6])),
                    vreinterpretq_s32_u32(b.limbs[6]),
                ),
                c5,
            );
            let r6 = vreinterpretq_u32_s32(d6);
            U192x4 { limbs: [r0, r1, r2, r3, r4, r5, r6] }
        }
    }

    /// Zero-spill, zero-conditional-subtract 4-way NEON AArch64 CIOS Montgomery multiply!
    /// Maps ANY `0 <= a, b < 4n` to `r = a * b * 2^{-196} mod n` with `0 <= r < 2n` (`r[6] < 2^25`).
    /// Register map: ALL 32 NEON regs live simultaneously (`v0..v11` accumulators, `v12..v18` `b[0..6]`,
    /// `v19..v25` `p[0..6]`, `v26` `p_inv28`, `v27` `mask28`, `v28` `ai`/`m`, `v29..v30` `u6`, `v31` scratch).
    #[inline(always)]
    pub unsafe fn mont_mul(&self, a: &U192x4, b: &U192x4) -> U192x4 {
        unsafe {
            let mut out = U192x4::zero();
            let ap = a.limbs.as_ptr();
            let bp = b.limbs.as_ptr();
            let pp = self.p.limbs.as_ptr();
            let pinvp = &self.p_inv28 as *const uint32x4_t;
            let outp = out.limbs.as_mut_ptr();
            let mask_val: u32 = MASK28;
            let cnt: u64 = 7;

            asm!(
                // Load b[0..6] -> v12..v18 and p[0..6] -> v19..v25 ONCE
                "ldp q12, q13, [{bp}, #0]",
                "ldp q14, q15, [{bp}, #32]",
                "ldp q16, q17, [{bp}, #64]",
                "ldr q18, [{bp}, #96]",

                "ldp q19, q20, [{pp}, #0]",
                "ldp q21, q22, [{pp}, #32]",
                "ldp q23, q24, [{pp}, #64]",
                "ldr q25, [{pp}, #96]",

                "ldr q26, [{pinvp}]",
                "dup v27.4s, {mask:w}",

                // Zero accumulators t[0..5] -> v0..v11
                "movi v0.2d, #0",  "movi v1.2d, #0",
                "movi v2.2d, #0",  "movi v3.2d, #0",
                "movi v4.2d, #0",  "movi v5.2d, #0",
                "movi v6.2d, #0",  "movi v7.2d, #0",
                "movi v8.2d, #0",  "movi v9.2d, #0",
                "movi v10.2d, #0", "movi v11.2d, #0",

                "2:",
                "ldr q28, [{ap}], #16",

                // u[j] = t[j] + a[i] * b[j] (j = 0..6, u[6] in v29, v30)
                "umlal  v0.2d,  v28.2s, v12.2s",
                "umlal2 v1.2d,  v28.4s, v12.4s",
                "umlal  v2.2d,  v28.2s, v13.2s",
                "umlal2 v3.2d,  v28.4s, v13.4s",
                "umlal  v4.2d,  v28.2s, v14.2s",
                "umlal2 v5.2d,  v28.4s, v14.4s",
                "umlal  v6.2d,  v28.2s, v15.2s",
                "umlal2 v7.2d,  v28.4s, v15.4s",
                "umlal  v8.2d,  v28.2s, v16.2s",
                "umlal2 v9.2d,  v28.4s, v16.4s",
                "umlal  v10.2d, v28.2s, v17.2s",
                "umlal2 v11.2d, v28.4s, v17.4s",
                "umull  v29.2d, v28.2s, v18.2s",
                "umull2 v30.2d, v28.4s, v18.4s",

                // m = (u0_lo32 * p_inv28) & MASK28
                "uzp1 v28.4s, v0.4s, v1.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",

                // t[j] += m * p[j] (j = 0..6)
                "umlal  v0.2d,  v28.2s, v19.2s",
                "umlal2 v1.2d,  v28.4s, v19.4s",
                "umlal  v2.2d,  v28.2s, v20.2s",
                "umlal2 v3.2d,  v28.4s, v20.4s",
                "umlal  v4.2d,  v28.2s, v21.2s",
                "umlal2 v5.2d,  v28.4s, v21.4s",
                "umlal  v6.2d,  v28.2s, v22.2s",
                "umlal2 v7.2d,  v28.4s, v22.4s",
                "umlal  v8.2d,  v28.2s, v23.2s",
                "umlal2 v9.2d,  v28.4s, v23.4s",
                "umlal  v10.2d, v28.2s, v24.2s",
                "umlal2 v11.2d, v28.4s, v24.4s",
                "umlal  v29.2d, v28.2s, v25.2s",
                "umlal2 v30.2d, v28.4s, v25.4s",

                // Carry c = t[0] >> 28 into t[1] and shift down t[0..5] <- t[1..6]
                "ushr v0.2d, v0.2d, #28",
                "ushr v1.2d, v1.2d, #28",
                "add  v0.2d, v0.2d, v2.2d",
                "add  v1.2d, v1.2d, v3.2d",
                "mov  v2.16b, v4.16b",
                "mov  v3.16b, v5.16b",
                "mov  v4.16b, v6.16b",
                "mov  v5.16b, v7.16b",
                "mov  v6.16b, v8.16b",
                "mov  v7.16b, v9.16b",
                "mov  v8.16b, v10.16b",
                "mov  v9.16b, v11.16b",
                "mov  v10.16b, v29.16b",
                "mov  v11.16b, v30.16b",

                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",

                // Final carry propagation across t[0..5] -> r[0..6]
                "uzp1 v31.4s, v0.4s, v1.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #0]",
                "ushr v0.2d, v0.2d, #28",
                "ushr v1.2d, v1.2d, #28",
                "add  v2.2d, v2.2d, v0.2d",
                "add  v3.2d, v3.2d, v1.2d",

                "uzp1 v31.4s, v2.4s, v3.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #16]",
                "ushr v2.2d, v2.2d, #28",
                "ushr v3.2d, v3.2d, #28",
                "add  v4.2d, v4.2d, v2.2d",
                "add  v5.2d, v5.2d, v3.2d",

                "uzp1 v31.4s, v4.4s, v5.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #32]",
                "ushr v4.2d, v4.2d, #28",
                "ushr v5.2d, v5.2d, #28",
                "add  v6.2d, v6.2d, v4.2d",
                "add  v7.2d, v7.2d, v5.2d",

                "uzp1 v31.4s, v6.4s, v7.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #48]",
                "ushr v6.2d, v6.2d, #28",
                "ushr v7.2d, v7.2d, #28",
                "add  v8.2d, v8.2d, v6.2d",
                "add  v9.2d, v9.2d, v7.2d",

                "uzp1 v31.4s, v8.4s, v9.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #64]",
                "ushr v8.2d, v8.2d, #28",
                "ushr v9.2d, v9.2d, #28",
                "add  v10.2d, v10.2d, v8.2d",
                "add  v11.2d, v11.2d, v9.2d",

                "uzp1 v31.4s, v10.4s, v11.4s",
                "and  v31.16b, v31.16b, v27.16b",
                "str  q31, [{outp}, #80]",
                "ushr v10.2d, v10.2d, #28",
                "ushr v11.2d, v11.2d, #28",
                "uzp1 v31.4s, v10.4s, v11.4s",
                "str  q31, [{outp}, #96]",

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
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
            out
        }
    }

    /// Zero-spill, zero-`mov`, zero-conditional-subtract 4-way NEON AArch64 SOS Montgomery square!
    /// Uses ONLY `154` `umlal`/`umlal2` ops (`-21.4%` vs `196` in `mont_mul`) with ALL 13 product limbs
    /// resident in `v0..v25` and in-place unrolled 7-step Montgomery reduction!
    #[inline(always)]
    pub unsafe fn mont_sqr(&self, a: &U192x4) -> U192x4 {
        unsafe {
            let mut out = U192x4::zero();
            let ap = a.limbs.as_ptr();
            let pp = self.p.limbs.as_ptr();
            let pinvp = &self.p_inv28 as *const uint32x4_t;
            let outp = out.limbs.as_mut_ptr();
            let mask_val: u32 = MASK28;

            asm!(
                // Phase 1: Off-diagonal products a[i]*a[j] (0 <= i < j <= 6) into s[1..11] = v2..v23
                // i = 0: a0 * a1..a6 -> s[1..6] (umull)
                "ldr q28, [{ap}, #0]",
                "ldp q29, q30, [{ap}, #16]",
                "umull  v2.2d,  v28.2s, v29.2s", "umull2 v3.2d,  v28.4s, v29.4s",
                "umull  v4.2d,  v28.2s, v30.2s", "umull2 v5.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{ap}, #48]",
                "umull  v6.2d,  v28.2s, v29.2s", "umull2 v7.2d,  v28.4s, v29.4s",
                "umull  v8.2d,  v28.2s, v30.2s", "umull2 v9.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{ap}, #80]",
                "umull  v10.2d, v28.2s, v29.2s", "umull2 v11.2d, v28.4s, v29.4s",
                "umull  v12.2d, v28.2s, v30.2s", "umull2 v13.2d, v28.4s, v30.4s",
                // Diagonal a0^2 -> s[0] = v0,v1 while a0 is hot in v28!
                "umull  v0.2d,  v28.2s, v28.2s", "umull2 v1.2d,  v28.4s, v28.4s",

                // i = 1: a1 * a2..a5 -> s[3..6], a1 * a6 -> s[7] (umull)
                "ldr q28, [{ap}, #16]",
                "ldp q29, q30, [{ap}, #32]",
                "umlal  v6.2d,  v28.2s, v29.2s", "umlal2 v7.2d,  v28.4s, v29.4s",
                "umlal  v8.2d,  v28.2s, v30.2s", "umlal2 v9.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{ap}, #64]",
                "umlal  v10.2d, v28.2s, v29.2s", "umlal2 v11.2d, v28.4s, v29.4s",
                "umlal  v12.2d, v28.2s, v30.2s", "umlal2 v13.2d, v28.4s, v30.4s",
                "ldr q31, [{ap}, #96]",
                "umull  v14.2d, v28.2s, v31.2s", "umull2 v15.2d, v28.4s, v31.4s",

                // i = 2: a2 * a3..a5 -> s[5..7], a2 * a6 -> s[8] (umull); a6 stays in q31!
                "ldr q28, [{ap}, #32]",
                "ldp q29, q30, [{ap}, #48]",
                "umlal  v10.2d, v28.2s, v29.2s", "umlal2 v11.2d, v28.4s, v29.4s",
                "umlal  v12.2d, v28.2s, v30.2s", "umlal2 v13.2d, v28.4s, v30.4s",
                "ldr q29, [{ap}, #80]",
                "umlal  v14.2d, v28.2s, v29.2s", "umlal2 v15.2d, v28.4s, v29.4s",
                "umull  v16.2d, v28.2s, v31.2s", "umull2 v17.2d, v28.4s, v31.4s",

                // i = 3: a3 * a4..a5 -> s[7..8], a3 * a6 -> s[9] (umull); a5 in q29, a6 in q31!
                "ldr q28, [{ap}, #48]",
                "ldr q30, [{ap}, #64]",
                "umlal  v14.2d, v28.2s, v30.2s", "umlal2 v15.2d, v28.4s, v30.4s",
                "umlal  v16.2d, v28.2s, v29.2s", "umlal2 v17.2d, v28.4s, v29.4s",
                "umull  v18.2d, v28.2s, v31.2s", "umull2 v19.2d, v28.4s, v31.4s",

                // i = 4: a4 * a5 -> s[9], a4 * a6 -> s[10] (umull); a4 in q30, a5 in q29, a6 in q31!
                "umlal  v18.2d, v30.2s, v29.2s", "umlal2 v19.2d, v30.4s, v29.4s",
                "umull  v20.2d, v30.2s, v31.2s", "umull2 v21.2d, v30.4s, v31.4s",

                // i = 5: a5 * a6 -> s[11] (umull)
                "umull  v22.2d, v29.2s, v31.2s", "umull2 v23.2d, v29.4s, v31.4s",

                // Double off-diagonal s[1..11] = v2..v23
                "shl v2.2d,  v2.2d,  #1", "shl v3.2d,  v3.2d,  #1",
                "shl v4.2d,  v4.2d,  #1", "shl v5.2d,  v5.2d,  #1",
                "shl v6.2d,  v6.2d,  #1", "shl v7.2d,  v7.2d,  #1",
                "shl v8.2d,  v8.2d,  #1", "shl v9.2d,  v9.2d,  #1",
                "shl v10.2d, v10.2d, #1", "shl v11.2d, v11.2d, #1",
                "shl v12.2d, v12.2d, #1", "shl v13.2d, v13.2d, #1",
                "shl v14.2d, v14.2d, #1", "shl v15.2d, v15.2d, #1",
                "shl v16.2d, v16.2d, #1", "shl v17.2d, v17.2d, #1",
                "shl v18.2d, v18.2d, #1", "shl v19.2d, v19.2d, #1",
                "shl v20.2d, v20.2d, #1", "shl v21.2d, v21.2d, #1",
                "shl v22.2d, v22.2d, #1", "shl v23.2d, v23.2d, #1",

                // Remaining diagonals: a6^2 (v31), a5^2 (v29), a4^2 (v30), a3^2 (v28), a1^2, a2^2
                "umull  v24.2d, v31.2s, v31.2s", "umull2 v25.2d, v31.4s, v31.4s",
                "umlal  v20.2d, v29.2s, v29.2s", "umlal2 v21.2d, v29.4s, v29.4s",
                "umlal  v16.2d, v30.2s, v30.2s", "umlal2 v17.2d, v30.4s, v30.4s",
                "umlal  v12.2d, v28.2s, v28.2s", "umlal2 v13.2d, v28.4s, v28.4s",
                "ldp q28, q29, [{ap}, #16]",
                "umlal  v4.2d,  v28.2s, v28.2s", "umlal2 v5.2d,  v28.4s, v28.4s",
                "umlal  v8.2d,  v29.2s, v29.2s", "umlal2 v9.2d,  v29.4s, v29.4s",

                // Phase 2: In-place 7-step Montgomery reduction on s[0..12] = v0..v25!
                "ldr q26, [{pinvp}]",
                "dup v27.4s, {mask:w}",

                // Step i = 0: reduce s[0] (v0,v1) into s[1..6] (v2..v13)
                "uzp1 v28.4s, v0.4s, v1.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "ldp q29, q30, [{pp}, #0]",
                "umlal  v0.2d,  v28.2s, v29.2s", "umlal2 v1.2d,  v28.4s, v29.4s",
                "umlal  v2.2d,  v28.2s, v30.2s", "umlal2 v3.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{pp}, #32]",
                "umlal  v4.2d,  v28.2s, v29.2s", "umlal2 v5.2d,  v28.4s, v29.4s",
                "umlal  v6.2d,  v28.2s, v30.2s", "umlal2 v7.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{pp}, #64]",
                "umlal  v8.2d,  v28.2s, v29.2s", "umlal2 v9.2d,  v28.4s, v29.4s",
                "umlal  v10.2d, v28.2s, v30.2s", "umlal2 v11.2d, v28.4s, v30.4s",
                "ldr q31, [{pp}, #96]",
                "umlal  v12.2d, v28.2s, v31.2s", "umlal2 v13.2d, v28.4s, v31.4s",
                "ushr v0.2d, v0.2d, #28", "ushr v1.2d, v1.2d, #28",
                "add  v2.2d, v2.2d, v0.2d", "add v3.2d, v3.2d, v1.2d",

                // Step i = 1: reduce s[1] (v2,v3) into s[2..7] (v4..v15); p[6] cached in q31!
                "uzp1 v28.4s, v2.4s, v3.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "ldp q29, q30, [{pp}, #0]",
                "umlal  v2.2d,  v28.2s, v29.2s", "umlal2 v3.2d,  v28.4s, v29.4s",
                "umlal  v4.2d,  v28.2s, v30.2s", "umlal2 v5.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{pp}, #32]",
                "umlal  v6.2d,  v28.2s, v29.2s", "umlal2 v7.2d,  v28.4s, v29.4s",
                "umlal  v8.2d,  v28.2s, v30.2s", "umlal2 v9.2d,  v28.4s, v30.4s",
                "ldp q29, q30, [{pp}, #64]",
                "umlal  v10.2d, v28.2s, v29.2s", "umlal2 v11.2d, v28.4s, v29.4s",
                "umlal  v12.2d, v28.2s, v30.2s", "umlal2 v13.2d, v28.4s, v30.4s",
                "umlal  v14.2d, v28.2s, v31.2s", "umlal2 v15.2d, v28.4s, v31.4s",
                "ushr v2.2d, v2.2d, #28", "ushr v3.2d, v3.2d, #28",
                "add  v4.2d, v4.2d, v2.2d", "add v5.2d, v5.2d, v3.2d",

                // Step i = 2: reduce s[2] (v4,v5) into s[3..8] (v6..v17)
                // Also load p[0..3] permanently into freed v0..v3! (p[4..6] stay in q29, q30, q31!)
                "ldp q0, q1, [{pp}, #0]",
                "ldp q2, q3, [{pp}, #32]",
                "uzp1 v28.4s, v4.4s, v5.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "umlal  v4.2d,  v28.2s, v0.2s",  "umlal2 v5.2d,  v28.4s, v0.4s",
                "umlal  v6.2d,  v28.2s, v1.2s",  "umlal2 v7.2d,  v28.4s, v1.4s",
                "umlal  v8.2d,  v28.2s, v2.2s",  "umlal2 v9.2d,  v28.4s, v2.4s",
                "umlal  v10.2d, v28.2s, v3.2s",  "umlal2 v11.2d, v28.4s, v3.4s",
                "umlal  v12.2d, v28.2s, v29.2s", "umlal2 v13.2d, v28.4s, v29.4s",
                "umlal  v14.2d, v28.2s, v30.2s", "umlal2 v15.2d, v28.4s, v30.4s",
                "umlal  v16.2d, v28.2s, v31.2s", "umlal2 v17.2d, v28.4s, v31.4s",
                "ushr v4.2d, v4.2d, #28", "ushr v5.2d, v5.2d, #28",
                "add  v6.2d, v6.2d, v4.2d", "add v7.2d, v7.2d, v5.2d",

                // Step i = 3: ALL p[0..6] now 100% register-resident in v0,v1,v2,v3,v29,v30,v31!
                "uzp1 v28.4s, v6.4s, v7.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "umlal  v6.2d,  v28.2s, v0.2s",  "umlal2 v7.2d,  v28.4s, v0.4s",
                "umlal  v8.2d,  v28.2s, v1.2s",  "umlal2 v9.2d,  v28.4s, v1.4s",
                "umlal  v10.2d, v28.2s, v2.2s",  "umlal2 v11.2d, v28.4s, v2.4s",
                "umlal  v12.2d, v28.2s, v3.2s",  "umlal2 v13.2d, v28.4s, v3.4s",
                "umlal  v14.2d, v28.2s, v29.2s", "umlal2 v15.2d, v28.4s, v29.4s",
                "umlal  v16.2d, v28.2s, v30.2s", "umlal2 v17.2d, v28.4s, v30.4s",
                "umlal  v18.2d, v28.2s, v31.2s", "umlal2 v19.2d, v28.4s, v31.4s",
                "ushr v6.2d, v6.2d, #28", "ushr v7.2d, v7.2d, #28",
                "add  v8.2d, v8.2d, v6.2d", "add v9.2d, v9.2d, v7.2d",

                // Step i = 4: reduce s[4] (v8,v9) into s[5..10] (v10..v21)
                "uzp1 v28.4s, v8.4s, v9.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "umlal  v8.2d,  v28.2s, v0.2s",  "umlal2 v9.2d,  v28.4s, v0.4s",
                "umlal  v10.2d, v28.2s, v1.2s",  "umlal2 v11.2d, v28.4s, v1.4s",
                "umlal  v12.2d, v28.2s, v2.2s",  "umlal2 v13.2d, v28.4s, v2.4s",
                "umlal  v14.2d, v28.2s, v3.2s",  "umlal2 v15.2d, v28.4s, v3.4s",
                "umlal  v16.2d, v28.2s, v29.2s", "umlal2 v17.2d, v28.4s, v29.4s",
                "umlal  v18.2d, v28.2s, v30.2s", "umlal2 v19.2d, v28.4s, v30.4s",
                "umlal  v20.2d, v28.2s, v31.2s", "umlal2 v21.2d, v28.4s, v31.4s",
                "ushr v8.2d, v8.2d, #28", "ushr v9.2d, v9.2d, #28",
                "add  v10.2d, v10.2d, v8.2d", "add v11.2d, v11.2d, v9.2d",

                // Step i = 5: reduce s[5] (v10,v11) into s[6..11] (v12..v23)
                "uzp1 v28.4s, v10.4s, v11.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "umlal  v10.2d, v28.2s, v0.2s",  "umlal2 v11.2d, v28.4s, v0.4s",
                "umlal  v12.2d, v28.2s, v1.2s",  "umlal2 v13.2d, v28.4s, v1.4s",
                "umlal  v14.2d, v28.2s, v2.2s",  "umlal2 v15.2d, v28.4s, v2.4s",
                "umlal  v16.2d, v28.2s, v3.2s",  "umlal2 v17.2d, v28.4s, v3.4s",
                "umlal  v18.2d, v28.2s, v29.2s", "umlal2 v19.2d, v28.4s, v29.4s",
                "umlal  v20.2d, v28.2s, v30.2s", "umlal2 v21.2d, v28.4s, v30.4s",
                "umlal  v22.2d, v28.2s, v31.2s", "umlal2 v23.2d, v28.4s, v31.4s",
                "ushr v10.2d, v10.2d, #28", "ushr v11.2d, v11.2d, #28",
                "add  v12.2d, v12.2d, v10.2d", "add v13.2d, v13.2d, v11.2d",

                // Step i = 6: reduce s[6] (v12,v13) into s[7..12] (v14..v25)
                "uzp1 v28.4s, v12.4s, v13.4s",
                "mul  v28.4s, v28.4s, v26.4s",
                "and  v28.16b, v28.16b, v27.16b",
                "umlal  v12.2d, v28.2s, v0.2s",  "umlal2 v13.2d, v28.4s, v0.4s",
                "umlal  v14.2d, v28.2s, v1.2s",  "umlal2 v15.2d, v28.4s, v1.4s",
                "umlal  v16.2d, v28.2s, v2.2s",  "umlal2 v17.2d, v28.4s, v2.4s",
                "umlal  v18.2d, v28.2s, v3.2s",  "umlal2 v19.2d, v28.4s, v3.4s",
                "umlal  v20.2d, v28.2s, v29.2s", "umlal2 v21.2d, v28.4s, v29.4s",
                "umlal  v22.2d, v28.2s, v30.2s", "umlal2 v23.2d, v28.4s, v30.4s",
                "umlal  v24.2d, v28.2s, v31.2s", "umlal2 v25.2d, v28.4s, v31.4s",
                "ushr v12.2d, v12.2d, #28", "ushr v13.2d, v13.2d, #28",
                "add  v14.2d, v14.2d, v12.2d", "add v15.2d, v15.2d, v13.2d",

                // Final carry propagation across s[7..12] (v14..v25) -> r[0..6]
                "uzp1 v0.4s, v14.4s, v15.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #0]",
                "ushr v14.2d, v14.2d, #28", "ushr v15.2d, v15.2d, #28",
                "add  v16.2d, v16.2d, v14.2d", "add v17.2d, v17.2d, v15.2d",

                "uzp1 v0.4s, v16.4s, v17.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #16]",
                "ushr v16.2d, v16.2d, #28", "ushr v17.2d, v17.2d, #28",
                "add  v18.2d, v18.2d, v16.2d", "add v19.2d, v19.2d, v17.2d",

                "uzp1 v0.4s, v18.4s, v19.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #32]",
                "ushr v18.2d, v18.2d, #28", "ushr v19.2d, v19.2d, #28",
                "add  v20.2d, v20.2d, v18.2d", "add v21.2d, v21.2d, v19.2d",

                "uzp1 v0.4s, v20.4s, v21.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #48]",
                "ushr v20.2d, v20.2d, #28", "ushr v21.2d, v21.2d, #28",
                "add  v22.2d, v22.2d, v20.2d", "add v23.2d, v23.2d, v21.2d",

                "uzp1 v0.4s, v22.4s, v23.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #64]",
                "ushr v22.2d, v22.2d, #28", "ushr v23.2d, v23.2d, #28",
                "add  v24.2d, v24.2d, v22.2d", "add v25.2d, v25.2d, v23.2d",

                "uzp1 v0.4s, v24.4s, v25.4s",
                "and  v0.16b, v0.16b, v27.16b",
                "str  q0, [{outp}, #80]",
                "ushr v24.2d, v24.2d, #28", "ushr v25.2d, v25.2d, #28",
                "uzp1 v0.4s, v24.4s, v25.4s",
                "str  q0, [{outp}, #96]",

                ap = in(reg) ap,
                pp = in(reg) pp,
                pinvp = in(reg) pinvp,
                outp = in(reg) outp,
                mask = in(reg) mask_val,
                out("v0") _,  out("v1") _,  out("v2") _,  out("v3") _,
                out("v4") _,  out("v5") _,  out("v6") _,  out("v7") _,
                out("v8") _,  out("v9") _,  out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
            out
        }
    }

    /// Round 103 Track A2+: Dual-Issue Fused 8-Way (`2 x 4-Way`) NEON AArch64 Montgomery Multiply!
    /// Computes `(a * b, c * d)` simultaneously under the SAME `self.p`/`p_inv28` in ONE zero-spill loop:
    ///   - `v0..v11` = Stream A (`tA[0..5]`), `v12..v23` = Stream B (`tB[0..5]`)
    ///   - Computes `mA, mB` right after `j=0` while `b[1..5]/d[1..5]` run (100% hides `uzp1+mul+and`!)
    ///   - Shares every `p[0..6]` L1D load across BOTH streams & hides the 17-cycle serial chain!
    /// Cuts `xadd_4x`, `xdbl_4x`, and Stage-2 pairing latency nearly in HALF!
    /// Round 173-B: Dual-Issue 1-step radix-`2^28` CIOS `(a * c_a * 2^-28, b * c_b * 2^-28) mod p` for `c_a, c_b < 2^26`!
    /// Uses only `28` `umull/umlal` (vs `98` for a lone `mont_mul` = `3.5x` fewer muls!), preserving `< 2p` with zero subtract!
    #[inline(always)]
    pub unsafe fn mont_mul_u28_pair(
        &self,
        a: &U192x4,
        c_a: uint32x4_t,
        b: &U192x4,
        c_b: uint32x4_t,
    ) -> (U192x4, U192x4) {
        unsafe {
            let mask = vdupq_n_u32(MASK28);
            let pinv = self.p_inv28;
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

            let mut cy_al = vshrq_n_u64::<28>(t0_al);
            let mut cy_ah = vshrq_n_u64::<28>(t0_ah);
            let mut cy_bl = vshrq_n_u64::<28>(t0_bl);
            let mut cy_bh = vshrq_n_u64::<28>(t0_bh);

            let mut oa = [mask; 7];
            let mut ob = [mask; 7];
            macro_rules! step_u28 {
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
                    cy_al = vshrq_n_u64::<28>(ta_l);
                    cy_ah = vshrq_n_u64::<28>(ta_h);
                    cy_bl = vshrq_n_u64::<28>(tb_l);
                    cy_bh = vshrq_n_u64::<28>(tb_h);
                }};
            }
            step_u28!(1);
            step_u28!(2);
            step_u28!(3);
            step_u28!(4);
            step_u28!(5);
            step_u28!(6);
            oa[6] = vuzp1q_u32(vreinterpretq_u32_u64(cy_al), vreinterpretq_u32_u64(cy_ah));
            ob[6] = vuzp1q_u32(vreinterpretq_u32_u64(cy_bl), vreinterpretq_u32_u64(cy_bh));
            (U192x4 { limbs: oa }, U192x4 { limbs: ob })
        }
    }

    #[inline(always)]
    pub unsafe fn mont_mul_pair(
        &self,
        a: &U192x4,
        b: &U192x4,
        c: &U192x4,
        d: &U192x4,
    ) -> (U192x4, U192x4) {
        unsafe {
            let mut out1 = U192x4::zero();
            let mut out2 = U192x4::zero();
            let ap = a.limbs.as_ptr();
            let bp = b.limbs.as_ptr();
            let cp = c.limbs.as_ptr();
            let dp = d.limbs.as_ptr();
            let pp = self.p.limbs.as_ptr();
            let pinvp = &self.p_inv28 as *const uint32x4_t;
            let out1p = out1.limbs.as_mut_ptr();
            let out2p = out2.limbs.as_mut_ptr();
            let mask_val: u32 = MASK28;
            let cnt: u64 = 7;

            asm!(
                "ldr q24, [{pinvp}]",
                "dup v25.4s, {mask:w}",

                // Zero tA[0..5] (v0..v11) and tB[0..5] (v12..v23)
                "movi v0.2d, #0",  "movi v1.2d, #0",  "movi v12.2d, #0", "movi v13.2d, #0",
                "movi v2.2d, #0",  "movi v3.2d, #0",  "movi v14.2d, #0", "movi v15.2d, #0",
                "movi v4.2d, #0",  "movi v5.2d, #0",  "movi v16.2d, #0", "movi v17.2d, #0",
                "movi v6.2d, #0",  "movi v7.2d, #0",  "movi v18.2d, #0", "movi v19.2d, #0",
                "movi v8.2d, #0",  "movi v9.2d, #0",  "movi v20.2d, #0", "movi v21.2d, #0",
                "movi v10.2d, #0", "movi v11.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",

                "2:",
                "ldr q26, [{ap}], #16",
                "ldr q27, [{cp}], #16",
                "ldr q28, [{bp}, #0]",
                "ldr q29, [{dp}, #0]",

                // j = 0 FIRST so mA (v30) & mB (v31) start computing immediately!
                "umlal  v0.2d,  v26.2s, v28.2s", "umlal2 v1.2d,  v26.4s, v28.4s",
                "umlal  v12.2d, v27.2s, v29.2s", "umlal2 v13.2d, v27.4s, v29.4s",
                "uzp1 v30.4s, v0.4s, v1.4s",
                "uzp1 v31.4s, v12.4s, v13.4s",
                "mul  v30.4s, v30.4s, v24.4s",
                "mul  v31.4s, v31.4s, v24.4s",
                "and  v30.16b, v30.16b, v25.16b",
                "and  v31.16b, v31.16b, v25.16b",

                // j = 1..5 overlapped with mA/mB dependency chain!
                "ldp q28, q29, [{bp}, #16]",
                "umlal  v2.2d,  v26.2s, v28.2s", "umlal2 v3.2d,  v26.4s, v28.4s",
                "umlal  v4.2d,  v26.2s, v29.2s", "umlal2 v5.2d,  v26.4s, v29.4s",
                "ldp q28, q29, [{dp}, #16]",
                "umlal  v14.2d, v27.2s, v28.2s", "umlal2 v15.2d, v27.4s, v28.4s",
                "umlal  v16.2d, v27.2s, v29.2s", "umlal2 v17.2d, v27.4s, v29.4s",

                "ldp q28, q29, [{bp}, #48]",
                "umlal  v6.2d,  v26.2s, v28.2s", "umlal2 v7.2d,  v26.4s, v28.4s",
                "umlal  v8.2d,  v26.2s, v29.2s", "umlal2 v9.2d,  v26.4s, v29.4s",
                "ldp q28, q29, [{dp}, #48]",
                "umlal  v18.2d, v27.2s, v28.2s", "umlal2 v19.2d, v27.4s, v28.4s",
                "umlal  v20.2d, v27.2s, v29.2s", "umlal2 v21.2d, v27.4s, v29.4s",

                "ldr q28, [{bp}, #80]",
                "ldr q29, [{dp}, #80]",
                "umlal  v10.2d, v26.2s, v28.2s", "umlal2 v11.2d, v26.4s, v28.4s",
                "umlal  v22.2d, v27.2s, v29.2s", "umlal2 v23.2d, v27.4s, v29.4s",

                // Shared p[0..5] reduction + fused down-shift!
                "ldp q28, q29, [{pp}, #0]",
                "umlal  v0.2d,  v30.2s, v28.2s", "umlal2 v1.2d,  v30.4s, v28.4s",
                "umlal  v12.2d, v31.2s, v28.2s", "umlal2 v13.2d, v31.4s, v28.4s",
                "umlal  v2.2d,  v30.2s, v29.2s", "umlal2 v3.2d,  v30.4s, v29.4s",
                "umlal  v14.2d, v31.2s, v29.2s", "umlal2 v15.2d, v31.4s, v29.4s",
                "ushr v0.2d,  v0.2d,  #28", "ushr v1.2d,  v1.2d,  #28",
                "ushr v12.2d, v12.2d, #28", "ushr v13.2d, v13.2d, #28",
                "add  v0.2d,  v0.2d,  v2.2d",  "add v1.2d,  v1.2d,  v3.2d",
                "add  v12.2d, v12.2d, v14.2d", "add v13.2d, v13.2d, v15.2d",

                "ldp q28, q29, [{pp}, #32]",
                "umlal  v4.2d,  v30.2s, v28.2s", "umlal2 v5.2d,  v30.4s, v28.4s",
                "umlal  v16.2d, v31.2s, v28.2s", "umlal2 v17.2d, v31.4s, v28.4s",
                "mov v2.16b,  v4.16b",  "mov v3.16b,  v5.16b",
                "mov v14.16b, v16.16b", "mov v15.16b, v17.16b",
                "umlal  v6.2d,  v30.2s, v29.2s", "umlal2 v7.2d,  v30.4s, v29.4s",
                "umlal  v18.2d, v31.2s, v29.2s", "umlal2 v19.2d, v31.4s, v29.4s",
                "mov v4.16b,  v6.16b",  "mov v5.16b,  v7.16b",
                "mov v16.16b, v18.16b", "mov v17.16b, v19.16b",

                "ldp q28, q29, [{pp}, #64]",
                "umlal  v8.2d,  v30.2s, v28.2s", "umlal2 v9.2d,  v30.4s, v28.4s",
                "umlal  v20.2d, v31.2s, v28.2s", "umlal2 v21.2d, v31.4s, v28.4s",
                "mov v6.16b,  v8.16b",  "mov v7.16b,  v9.16b",
                "mov v18.16b, v20.16b", "mov v19.16b, v21.16b",
                "umlal  v10.2d, v30.2s, v29.2s", "umlal2 v11.2d, v30.4s, v29.4s",
                "umlal  v22.2d, v31.2s, v29.2s", "umlal2 v23.2d, v31.4s, v29.4s",
                "mov v8.16b,  v10.16b", "mov v9.16b,  v11.16b",
                "mov v20.16b, v22.16b", "mov v21.16b, v23.16b",

                // j = 6: new tA[5] (v10,v11) = ai*b[6] + mA*p[6], new tB[5] (v22,v23) = ci*d[6] + mB*p[6]
                "ldr q28, [{bp}, #96]",
                "ldr q29, [{dp}, #96]",
                "umull  v10.2d, v26.2s, v28.2s", "umull2 v11.2d, v26.4s, v28.4s",
                "umull  v22.2d, v27.2s, v29.2s", "umull2 v23.2d, v27.4s, v29.4s",
                "ldr q28, [{pp}, #96]",
                "umlal  v10.2d, v30.2s, v28.2s", "umlal2 v11.2d, v30.4s, v28.4s",
                "umlal  v22.2d, v31.2s, v28.2s", "umlal2 v23.2d, v31.4s, v28.4s",

                "subs {cnt}, {cnt}, #1",
                "b.ne 2b",

                // Final carry propagation for BOTH Stream A (v0..v11 -> out1p) & Stream B (v12..v23 -> out2p)
                "uzp1 v28.4s, v0.4s, v1.4s",   "uzp1 v29.4s, v12.4s, v13.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #0]",     "str  q29, [{out2p}, #0]",
                "ushr v0.2d, v0.2d, #28",      "ushr v1.2d, v1.2d, #28",
                "ushr v12.2d, v12.2d, #28",    "ushr v13.2d, v13.2d, #28",
                "add  v2.2d, v2.2d, v0.2d",    "add  v3.2d, v3.2d, v1.2d",
                "add  v14.2d, v14.2d, v12.2d", "add  v15.2d, v15.2d, v13.2d",

                "uzp1 v28.4s, v2.4s, v3.4s",   "uzp1 v29.4s, v14.4s, v15.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #16]",    "str  q29, [{out2p}, #16]",
                "ushr v2.2d, v2.2d, #28",      "ushr v3.2d, v3.2d, #28",
                "ushr v14.2d, v14.2d, #28",    "ushr v15.2d, v15.2d, #28",
                "add  v4.2d, v4.2d, v2.2d",    "add  v5.2d, v5.2d, v3.2d",
                "add  v16.2d, v16.2d, v14.2d", "add  v17.2d, v17.2d, v15.2d",

                "uzp1 v28.4s, v4.4s, v5.4s",   "uzp1 v29.4s, v16.4s, v17.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #32]",    "str  q29, [{out2p}, #32]",
                "ushr v4.2d, v4.2d, #28",      "ushr v5.2d, v5.2d, #28",
                "ushr v16.2d, v16.2d, #28",    "ushr v17.2d, v17.2d, #28",
                "add  v6.2d, v6.2d, v4.2d",    "add  v7.2d, v7.2d, v5.2d",
                "add  v18.2d, v18.2d, v16.2d", "add  v19.2d, v19.2d, v17.2d",

                "uzp1 v28.4s, v6.4s, v7.4s",   "uzp1 v29.4s, v18.4s, v19.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #48]",    "str  q29, [{out2p}, #48]",
                "ushr v6.2d, v6.2d, #28",      "ushr v7.2d, v7.2d, #28",
                "ushr v18.2d, v18.2d, #28",    "ushr v19.2d, v19.2d, #28",
                "add  v8.2d, v8.2d, v6.2d",    "add  v9.2d, v9.2d, v7.2d",
                "add  v20.2d, v20.2d, v18.2d", "add  v21.2d, v21.2d, v19.2d",

                "uzp1 v28.4s, v8.4s, v9.4s",   "uzp1 v29.4s, v20.4s, v21.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #64]",    "str  q29, [{out2p}, #64]",
                "ushr v8.2d, v8.2d, #28",      "ushr v9.2d, v9.2d, #28",
                "ushr v20.2d, v20.2d, #28",    "ushr v21.2d, v21.2d, #28",
                "add  v10.2d, v10.2d, v8.2d",  "add  v11.2d, v11.2d, v9.2d",
                "add  v22.2d, v22.2d, v20.2d", "add  v23.2d, v23.2d, v21.2d",

                "uzp1 v28.4s, v10.4s, v11.4s", "uzp1 v29.4s, v22.4s, v23.4s",
                "and  v28.16b, v28.16b, v25.16b", "and v29.16b, v29.16b, v25.16b",
                "str  q28, [{out1p}, #80]",    "str  q29, [{out2p}, #80]",
                "ushr v10.2d, v10.2d, #28",    "ushr v11.2d, v11.2d, #28",
                "ushr v22.2d, v22.2d, #28",    "ushr v23.2d, v23.2d, #28",
                "uzp1 v28.4s, v10.4s, v11.4s", "uzp1 v29.4s, v22.4s, v23.4s",
                "str  q28, [{out1p}, #96]",    "str  q29, [{out2p}, #96]",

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
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
            (out1, out2)
        }
    }

    /// 4-way binary exponentiation `base^exp` in Montgomery form (`exp > 0`).
    #[inline]
    pub unsafe fn mont_pow_u64(&self, base: U192x4, exp: u64) -> U192x4 {
        unsafe {
            if exp == 0 {
                return self.one;
            }
            let bits = 64 - exp.leading_zeros();
            let mut acc = base;
            for b in (0..(bits - 1)).rev() {
                acc = self.mont_sqr(&acc);
                if ((exp >> b) & 1) != 0 {
                    acc = self.mont_mul(&acc, &base);
                }
            }
            acc
        }
    }

    /// Extract lane `l` from a redundant `< 2n` Montgomery value and compute `gcd(lane, n_l)`.
    #[inline]
    pub unsafe fn lane_gcd(&self, x: &U192x4, lane: usize) -> (Uint<3>, u8) {
        unsafe {
            let r = x.unpack_lane(lane);
            let pl = &self.scalar[lane].p.limbs;
            let u = r28_to_uint3_mod_p(&r, pl);
            let g = gcd_uint_odd(&u, &self.scalar[lane].p);
            let cls = classify_uint_gcd(&g, pl);
            (g, cls)
        }
    }
}

#[derive(Copy, Clone)]
struct MontPoint4x {
    x: U192x4,
    z: U192x4,
}

#[inline(always)]
unsafe fn mont_xdbl_4x(ctx: &Mont192Neon4x, p: MontPoint4x, a24: &U192x4) -> MontPoint4x {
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

/// Round 173-B: Projective small-rational `a24 = a24n / a24d` (`< 2^26`) Montgomery doubling on `Mont192Neon4x`!
/// Eliminates the unpaired lone `mont_mul` (`294 -> 224` umlals, `-24%` muls & zero lone-mul stall!).
#[inline(always)]
unsafe fn mont_xdbl_small_4x(
    ctx: &Mont192Neon4x,
    p: MontPoint4x,
    a24n: uint32x4_t,
    a24d: uint32x4_t,
) -> MontPoint4x {
    unsafe {
        let u = ctx.mont_add(&p.x, &p.z);
        let v = ctx.mont_sub(&p.x, &p.z);
        let (u2, v2) = ctx.mont_mul_pair(&u, &u, &v, &v);
        let diff = ctx.mont_sub(&u2, &v2);
        let (v2_d, diff_n) = ctx.mont_mul_u28_pair(&v2, a24d, &diff, a24n);
        let va = ctx.mont_add(&v2_d, &diff_n);
        let (x_out, z_out) = ctx.mont_mul_pair(&u2, &v2_d, &diff, &va);
        MontPoint4x { x: x_out, z: z_out }
    }
}

#[inline(always)]
unsafe fn mont_xadd_4x(ctx: &Mont192Neon4x, p: MontPoint4x, q: MontPoint4x, diff: MontPoint4x) -> MontPoint4x {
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
    ctx: &Mont192Neon4x,
    p: MontPoint4x,
    k: u64,
    a24: &U192x4,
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
    ctx: &Mont192Neon4x,
    x0: &U192x4,
    prac_ops: &[u8],
    a24: &U192x4,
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
    ctx: &Mont192Neon4x,
    x0: &U192x4,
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
    ctx: &Mont192Neon4x,
    x0: &U192x4,
    e_odd_limbs: &[u64],
    v2: u32,
    a24: &U192x4,
) -> MontPoint4x {
    unsafe {
        let mut r0 = MontPoint4x { x: *x0, z: ctx.one };
        let base = r0;
        if let Some(&msw) = e_odd_limbs.last() {
            if e_odd_limbs.len() > 1 || msw > 1 {
                let mut r1 = mont_xdbl_4x(ctx, r0, a24);
                let top_bit = 63 - msw.leading_zeros();
                for wi in (0..e_odd_limbs.len()).rev() {
                    let w = e_odd_limbs[wi];
                    let b_start = if wi + 1 == e_odd_limbs.len() {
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

/// 4-way lockstep NEON Stage-1 + `D = 210` 48-residue BSGS Stage-2 Pollard `P-1` for 4 odd `U192` cofactors!
#[inline(never)]
pub(crate) fn pollard_pm1_stage2_u192_neon4(
    ns: [&BigUint; 4],
    plan: &Pm1Stage2Plan,
) -> [Option<BigUint>; 4] {
    let ctx = Mont192Neon4x::new(ns);
    unsafe {
        // Stage 1: Left-to-right base-2 `a = 2^{E_odd * 2^{v2}} mod n` using ONLY `mont_sqr` + `mont_add`!
        let mut a = ctx.mont_add(&ctx.one, &ctx.one); // 2 * R mod n (< 2n; if 2n-boundary, handled cleanly: one < n => 2*one < 2n!)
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
                for b in (0..=start_b).rev() {
                    a = ctx.mont_sqr(&a);
                    if ((w >> b) & 1) != 0 {
                        a = ctx.mont_add(&a, &a);
                    }
                }
            }
        }
        for _ in 0..plan.v2 {
            a = ctx.mont_sqr(&a);
        }
        // If `v2 == 0` and last bit was 1, `a` could be in `[2n, 4n)`; multiply by `1` to clamp `< 2n`!
        if plan.v2 == 0 {
            a = ctx.mont_mul(&a, &ctx.one);
        }

        let diff_s1 = ctx.mont_sub(&a, &ctx.one); // in (0, 4n)
        let mut out: [Option<BigUint>; 4] = [None, None, None, None];

        if plan.giant_masks.is_empty() && plan.s2_small_primes.is_empty() {
            // Clamp `diff_s1` to `< 2n` via `mont_mul(..., one)` before `lane_gcd`
            let d1_red = ctx.mont_mul(&diff_s1, &ctx.one);
            for l in 0..4 {
                let (g, cls) = ctx.lane_gcd(&d1_red, l);
                if cls == 1 {
                    out[l] = Some(g.to_biguint());
                }
            }
            return out;
        }

        // Start fused S1+S2 accumulator at `diff_s1 * 1` (`< 2n`)
        let mut prod = ctx.mont_mul(&diff_s1, &ctx.one);
        for &q_pr in &plan.s2_small_primes {
            let cur = ctx.mont_pow_u64(a, q_pr);
            let d = ctx.mont_sub(&cur, &ctx.one);
            prod = ctx.mont_mul(&prod, &d);
        }

        if !plan.giant_masks.is_empty() {
            let y2 = ctx.mont_sqr(&a);
            let y4 = ctx.mont_sqr(&y2);
            let y6 = ctx.mont_mul(&y4, &y2);
            let y5 = ctx.mont_mul(&y4, &a);
            let mut baby = [ctx.one; 48];
            let baby_pos = &plan.baby_pos;

            let mut cur_a = a;
            let mut r_a = 1usize;
            loop {
                let bi = baby_pos[r_a];
                if bi < 48 {
                    baby[bi as usize] = cur_a;
                }
                if r_a >= 205 {
                    break;
                }
                cur_a = ctx.mont_mul(&cur_a, &y6);
                r_a += 6;
            }
            let mut cur_b = y5;
            let mut r_b = 5usize;
            loop {
                let bi = baby_pos[r_b];
                if bi < 48 {
                    baby[bi as usize] = cur_b;
                }
                if r_b >= 209 {
                    break;
                }
                cur_b = ctx.mont_mul(&cur_b, &y6);
                r_b += 6;
            }
            let g_210 = ctx.mont_mul(&cur_b, &a);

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

        let mut need_d1_red = false;
        let mut cls_arr = [0u8; 4];
        for l in 0..4 {
            let (g, cls) = ctx.lane_gcd(&prod, l);
            cls_arr[l] = cls;
            if cls == 1 {
                out[l] = Some(g.to_biguint());
            } else if cls == 2 {
                need_d1_red = true;
            }
        }
        if need_d1_red {
            let d1_red = ctx.mont_mul(&diff_s1, &ctx.one);
            for l in 0..4 {
                if cls_arr[l] == 2 {
                    let (g1, c1) = ctx.lane_gcd(&d1_red, l);
                    if c1 == 1 {
                        out[l] = Some(g1.to_biguint());
                    } else if c1 == 0 {
                        // Ultra-rare simultaneous Stage-2 double hit: recover cleanly via scalar fallback!
                        out[l] = crate::nfs::math::pollard_pm1_stage2_biguint(ns[l], plan.b1, plan.b2);
                    }
                }
            }
        }
        out
    }
}

/// Reusable scratch buffers for 4-way NEON ECM True-Affine Stage 2 (ZERO per-curve heap allocations!).
pub struct EcmNeon4Scratch {
    g_pts: Vec<(U192x4, U192x4, u32)>,
    g_pref: Vec<U192x4>,
    gx_aff: Vec<U192x4>,
}

impl EcmNeon4Scratch {
    pub fn new() -> Self {
        Self {
            g_pts: Vec::with_capacity(512),
            g_pref: Vec::with_capacity(512),
            gx_aff: Vec::with_capacity(512),
        }
    }
}

/// Setup one Suyama torsion-12 curve (`a24`, `x0_aff`) in `2^196` radix-`2^28` form for one lane.
/// Returns `Ok((a24_r28, x0_r28))` or `Err(factor_biguint)` if `gcd(q1, n) > 1` splits immediately!
#[inline]
fn setup_suyama_lane(
    mont: &MontCtx<3>,
    n: &BigUint,
    cand_odd: u64,
) -> Result<([u32; 7], [u32; 7]), Option<BigUint>> {
    let pl = &mont.p.limbs;
    if crate::nfs::math::use_r168_z2x8() {
        if let Some(slot) = crate::nfs::math::z2x8_slot(cand_odd) {
            let cv = crate::nfs::math::Z2X8_CURVES[slot];
            let inv1 = match mod_div_mont_odd_u64(&mont.one, cv.q1 as u64, pl) {
                Ok(v) => v,
                Err(g_u) => {
                    let gb = BigUint::from_u64(g_u);
                    if &gb > &BigUint::one() && &gb < n {
                        return Err(Some(gb));
                    }
                    return Err(None);
                }
            };
            let mut inv_rd = if cv.m_rd == 1 {
                inv1
            } else {
                crate::nfs::math::mul_u32_mod_uint(&inv1, cv.m_rd, pl)
            };
            for _ in 0..cv.rd_v2 {
                inv_rd.limbs = crate::nfs::math::halve_mod_uint(inv_rd.limbs, pl);
            }
            let r_m = crate::nfs::math::mul_u32_mod_uint(&inv_rd, cv.rn, pl);
            let a24_64 = mont.mont_sqr(&r_m).limbs;
            let mut inv_xd = if cv.m_xd == 1 {
                inv1
            } else {
                crate::nfs::math::mul_u32_mod_uint(&inv1, cv.m_xd, pl)
            };
            for _ in 0..cv.xd_v2 {
                inv_xd.limbs = crate::nfs::math::halve_mod_uint(inv_xd.limbs, pl);
            }
            let x0_pos = crate::nfs::math::mul_u32_mod_uint(&inv_xd, cv.xn_abs, pl).limbs;
            let x0_64 = if !cv.xn_neg || x0_pos == [0u64; 3] {
                x0_pos
            } else {
                let (d0, b0) = pl[0].overflowing_sub(x0_pos[0]);
                let (d1a, b1a) = pl[1].overflowing_sub(x0_pos[1]);
                let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
                let b1 = (b1a as u64) + (b1b as u64);
                let d2 = pl[2].wrapping_sub(x0_pos[2]).wrapping_sub(b1);
                [d0, d1, d2]
            };
            let a24_28 = shift4_mod_p(a24_64, pl);
            let x0_28 = shift4_mod_p(x0_64, pl);
            return Ok((uint3_to_r28(&a24_28), uint3_to_r28(&x0_28)));
        }
    }
    let u_p = (cand_odd * cand_odd - 5) >> 2;
    let d_p = (u_p - cand_odd) >> 1;
    let s_p = (3 * u_p + cand_odd) >> 1;
    let q1 = u_p * cand_odd;
    let inv1 = match mod_div_mont_odd_u64(&mont.one, q1, pl) {
        Ok(v) => v,
        Err(g_u) => {
            let gb = BigUint::from_u64(g_u);
            if &gb > &BigUint::one() && &gb < n {
                return Err(Some(gb));
            }
            return Err(None);
        }
    };
    let inv2 = mont.mont_sqr(&inv1);
    let inv3 = mont.mont_mul(&inv2, &inv1);
    let to_m = |v: u64| -> Uint<3> { mont.to_mont(&Uint { limbs: [v, 0, 0] }) };
    let dp_m = to_m(d_p);
    let dp3_m = mont.mont_mul(&mont.mont_sqr(&dp_m), &dp_m);
    let sp_m = to_m(s_p);
    let sig2_m = to_m(cand_odd * cand_odd);
    let num_pos = mont.mont_mul(&mont.mont_mul(&inv3, &dp3_m), &mont.mont_mul(&sp_m, &sig2_m));
    // a24 = -num_pos mod p
    let a24_64 = if num_pos.limbs == [0u64; 3] {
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
    let u3_m = mont.mont_mul(&mont.mont_sqr(&up_m), &up_m);
    let x0_64 = mont.mont_mul(&mont.mont_mul(&inv3, &u3_m), &u3_m).limbs;

    // Convert 2^192-Montgomery -> 2^196-Montgomery via 4 modular doublings!
    let a24_28 = shift4_mod_p(a24_64, pl);
    let x0_28 = shift4_mod_p(x0_64, pl);
    Ok((uint3_to_r28(&a24_28), uint3_to_r28(&x0_28)))
}

/// Isolate a factor from a lane whose Stage-2 `z_tot` hit `gcd == n` (`classify == 2`).
#[inline]
unsafe fn isolate_z_lane(
    ctx: &Mont192Neon4x,
    lane: usize,
    pt_z: &U192x4,
    z_all: &U192x4,
    baby_pts: &[MontPoint4x; 24],
    g_pts: &[(U192x4, U192x4, u32)],
) -> Option<BigUint> {
    unsafe {
        let (g1, c1) = ctx.lane_gcd(pt_z, lane);
        if c1 == 1 {
            return Some(g1.to_biguint());
        }
        let (ga, ca) = ctx.lane_gcd(z_all, lane);
        if ca == 1 {
            return Some(ga.to_biguint());
        }
        for bp in baby_pts {
            let (gb, cb) = ctx.lane_gcd(&bp.z, lane);
            if cb == 1 {
                return Some(gb.to_biguint());
            }
        }
        for (_, gz, _) in g_pts {
            let (gg, cg) = ctx.lane_gcd(gz, lane);
            if cg == 1 {
                return Some(gg.to_biguint());
            }
        }
        None
    }
}

/// Execute ONE ECM curve (Stage 1 PRAC + Dual-Strand `D = 210` Stage 2) simultaneously on 4 lanes!
/// Supports BOTH True-Affine Stage 2 (`use_aff = true`, default) and Projective Stage 2 (`use_aff = false`).
#[inline(never)]
pub(crate) fn ecm_stage2_single_curve_u192_neon4(
    ctx: &Mont192Neon4x,
    ns: [&BigUint; 4],
    plan: &EcmStage2Plan,
    sigmas: [u64; 4],
    use_aff: bool,
    scratch: &mut EcmNeon4Scratch,
) -> [Option<BigUint>; 4] {
    let mut out: [Option<BigUint>; 4] = [None, None, None, None];
    let mut a24_lanes = [[0u32; 7]; 4];
    let mut x0_lanes = [[0u32; 7]; 4];
    let mut small_ok = true;
    let mut a24n_arr = [1u32; 4];
    let mut a24d_arr = [1u32; 4];

    for l in 0..4 {
        let mut sig = sigmas[l] | 1;
        if sig < 7 {
            sig = 7;
        }
        match setup_suyama_lane(&ctx.scalar[l], ns[l], sig) {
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
                // Put harmless dummy values into this lane so the other 3 lanes finish cleanly
                a24_lanes[l] = uint3_to_r28(&ctx.scalar[l].one.limbs);
                x0_lanes[l] = a24_lanes[l];
            }
        }
    }

    unsafe {
        let a24 = U192x4::pack(&a24_lanes);
        let x0 = U192x4::pack(&x0_lanes);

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
                    let (g, cls) = ctx.lane_gcd(&pt.z, l);
                    if cls == 1 {
                        out[l] = Some(g.to_biguint());
                    }
                }
            }
            return out;
        }

        // Dual-Strand `+6` `D = 210` baby chain (identical to scalar `ecm_stage2_mont_ex`)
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
        let (mut g_prev, mut g_cur) = mont_ladder_pair_4x(ctx, q_d, k_min - 1, &a24);

        if use_aff {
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
                    let g_next = mont_xadd_4x(ctx, g_cur, q_d, g_prev);
                    g_prev = g_cur;
                    g_cur = g_next;
                }
            }

            // Single scalar `mod_inv_odd_uint` per active lane!
            let mut inv_lanes = [[0u32; 7]; 4];
            let mut any_active = false;
            for l in 0..4 {
                if out[l].is_some() {
                    inv_lanes[l] = [1, 0, 0, 0, 0, 0, 0];
                    continue;
                }
                let r = z_tot.unpack_lane(l);
                let sc = &ctx.scalar[l];
                let z_u = r28_to_uint3_mod_p(&r, &sc.p.limbs);
                match mod_inv_odd_uint(&z_u, &sc.p, sc.p_inv) {
                    Ok(inv_u) => {
                        inv_lanes[l] = uint3_to_r28(&inv_u.limbs);
                        any_active = true;
                    }
                    Err(g) => {
                        match classify_uint_gcd(&g, &sc.p.limbs) {
                            1 => out[l] = Some(g.to_biguint()),
                            _ => {
                                out[l] = isolate_z_lane(
                                    ctx,
                                    l,
                                    &pt.z,
                                    &z_all,
                                    &baby_pts,
                                    &scratch.g_pts,
                                );
                            }
                        }
                        inv_lanes[l] = [1, 0, 0, 0, 0, 0, 0];
                    }
                }
            }
            if !any_active {
                return out;
            }

            let inv_std = U192x4::pack(&inv_lanes);
            let n_act = scratch.g_pts.len();
            scratch.gx_aff.resize(n_act, U192x4::zero());
            // Round 208-D: Zero-`R^3` Dual-Issue Paired Affine Unpack (`x_aff = (X/Z) * R^-1`, exact in `gx - bx`!)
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
            let mut bx_aff = [U192x4::zero(); 24];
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

            // Straight-line dual-accumulator 2x-paired 1-mul/prime Stage-2 pairing!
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
                let (g, cls) = ctx.lane_gcd(&prod, l);
                match cls {
                    1 => out[l] = Some(g.to_biguint()),
                    2 => {
                        // Ultra-rare double-hit inside diff loop: isolate step-by-step for this lane!
                        let sc = &ctx.scalar[l];
                        let pl = &sc.p.limbs;
                        let mut bx_l = [Uint::<3> { limbs: [0; 3] }; 24];
                        for i in 0..24 {
                            bx_l[i] = r28_to_uint3_mod_p(&bx_aff[i].unpack_lane(l), pl);
                        }
                        for j in 0..n_act {
                            let gx_l = r28_to_uint3_mod_p(&scratch.gx_aff[j].unpack_lane(l), pl);
                            let mut m = scratch.g_pts[j].2;
                            let mut sp = sc.one;
                            while m != 0 {
                                let bi = m.trailing_zeros() as usize;
                                m &= m - 1;
                                // cross = gx_l - bx_l[bi] mod p
                                let diff_u = sub_mod_u3(&gx_l.limbs, &bx_l[bi].limbs, pl);
                                if diff_u != [0u64; 3] {
                                    sp = sc.mont_mul(&sp, &Uint { limbs: diff_u });
                                }
                            }
                            let gs = gcd_uint_odd(&sp, &sc.p);
                            if classify_uint_gcd(&gs, pl) == 1 {
                                out[l] = Some(gs.to_biguint());
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
            return out;
        }

        // Projective Stage-2 path (`use_aff = false`, for A/B comparison!)
        let mut bx_norm = [ctx.one; 24];
        let mut suf = ctx.one;
        for i in (0..24).rev() {
            let z_others = ctx.mont_mul(&pref[i], &suf);
            bx_norm[i] = ctx.mont_mul(&baby_pts[i].x, &z_others);
            suf = ctx.mont_mul(&suf, &baby_pts[i].z);
        }
        let mut prod = z_all;
        for (step_idx, &mask) in giant_masks.iter().enumerate() {
            if mask != 0 {
                let gx = ctx.mont_mul(&g_cur.x, &z_all);
                let gz = g_cur.z;
                let mut m = mask;
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let prod_b = ctx.mont_mul(&gz, &bx_norm[bi]);
                    let cross = ctx.mont_sub(&gx, &prod_b);
                    prod = ctx.mont_mul(&prod, &cross);
                }
            }
            if (k_min + step_idx as u64) < k_max {
                let g_next = mont_xadd_4x(ctx, g_cur, q_d, g_prev);
                g_prev = g_cur;
                g_cur = g_next;
            }
        }
        for l in 0..4 {
            if out[l].is_some() {
                continue;
            }
            let (g, cls) = ctx.lane_gcd(&prod, l);
            match cls {
                1 => out[l] = Some(g.to_biguint()),
                2 => {
                    out[l] = isolate_z_lane(ctx, l, &pt.z, &z_all, &baby_pts, &[]);
                }
                _ => {}
            }
        }
        out
    }
}

#[inline(always)]
fn sub_mod_u3(a: &[u64; 3], b: &[u64; 3], p: &[u64; 3]) -> [u64; 3] {
    let (d0, b0) = a[0].overflowing_sub(b[0]);
    let (d1a, b1a) = a[1].overflowing_sub(b[1]);
    let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
    let b1 = (b1a as u64) + (b1b as u64);
    let (d2a, b2a) = a[2].overflowing_sub(b[2]);
    let (d2, b2b) = d2a.overflowing_sub(b1);
    if b2a || b2b {
        let (s0, c0) = d0.overflowing_add(p[0]);
        let (s1a, c1a) = d1.overflowing_add(p[1]);
        let (s1, c1b) = s1a.overflowing_add(c0 as u64);
        let c1 = (c1a as u64) + (c1b as u64);
        let s2 = d2.wrapping_add(p[2]).wrapping_add(c1);
        [s0, s1, s2]
    } else {
        [d0, d1, d2]
    }
}

/// Deterministic Suyama odd sigma generator matching `ecm_stage2_mont_ex`.
#[inline(always)]
fn make_suyama_sigma(seed: u64, curve_idx: usize) -> u64 {
    let mut x = seed ^ 0xEC31_507A_1234_5678 ^ (curve_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    7u64 + ((x & 0xF_FFFF) << 1)
}

/// Process a batch of odd `129..192`-bit cofactors sharing `(b1, b2, num_curves, run_pm1)`
/// using 4-way NEON `P-1` followed by a **Dynamic 4-Lane Streaming ECM Scheduler**!
/// Zero wasted lanes on early splits AND zero wasted lanes at tails (1-3 remaining items run
/// multiple curves simultaneously across all 4 NEON lanes!).
pub fn pm1_ecm_batch_u192_neon4(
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
    static USE_R309_SCALAR_U190: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_r309 = *USE_R309_SCALAR_U190.get_or_init(|| {
        std::env::var("DSARHO_R309_SCALAR_U190").ok().as_deref() == Some("1")
    });
    if use_r309 {
        let mut sc_items: Vec<(usize, &BigUint)> = Vec::new();
        let mut ne_items: Vec<(usize, &BigUint)> = Vec::new();
        for &(idx, v) in items {
            let limbs = v.limbs();
            let lt_2_190 = limbs.len() < 3 || (limbs.len() == 3 && limbs[2] < (1u64 << 62));
            if lt_2_190 && !limbs.is_empty() && (limbs[0] & 1) == 1 && v > &BigUint::from_u64(3) {
                sc_items.push((idx, v));
            } else {
                ne_items.push((idx, v));
            }
        }
        if !sc_items.is_empty() {
            crate::nfs::ecm_u190_scalar::pm1_ecm_batch_u190_scalar(
                &sc_items, b1, b2, num_curves, run_pm1, seed_base, out_hits,
            );
        }
        if !ne_items.is_empty() {
            pm1_ecm_batch_u192_neon4_raw(&ne_items, b1, b2, num_curves, run_pm1, seed_base, out_hits);
        }
        return;
    }
    pm1_ecm_batch_u192_neon4_raw(items, b1, b2, num_curves, run_pm1, seed_base, out_hits);
}

pub(crate) fn pm1_ecm_batch_u192_neon4_raw(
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
    static USE_AFF_NEON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_aff = *USE_AFF_NEON.get_or_init(|| {
        std::env::var("DSARHO_R103_NEON_AFF_S2").ok().as_deref() != Some("0")
    });

    // Phase A: 4-way NEON Pollard P-1 on chunks of 4 (filter out instant P-1 hits!)
    let mut survivors: Vec<(usize, &BigUint)> = Vec::with_capacity(items.len());
    if run_pm1 && b1 >= 2 {
        let pm1_plan = get_cached_pm1_stage2_plan(b1, b2);
        let mut pos = 0usize;
        while pos < items.len() {
            let rem = items.len() - pos;
            if rem >= 4 {
                let ns = [
                    items[pos].1,
                    items[pos + 1].1,
                    items[pos + 2].1,
                    items[pos + 3].1,
                ];
                let hits = pollard_pm1_stage2_u192_neon4(ns, &pm1_plan);
                for l in 0..4 {
                    if let Some(f) = hits[l].clone() {
                        out_hits.push((items[pos + l].0, f));
                    } else {
                        survivors.push(items[pos + l]);
                    }
                }
                pos += 4;
            } else {
                // Pad tail with item[pos] (1..3 items) — same runtime as 1 lane!
                let mut ns = [items[pos].1; 4];
                for l in 0..rem {
                    ns[l] = items[pos + l].1;
                }
                let hits = pollard_pm1_stage2_u192_neon4(ns, &pm1_plan);
                for l in 0..rem {
                    if let Some(f) = hits[l].clone() {
                        out_hits.push((items[pos + l].0, f));
                    } else {
                        survivors.push(items[pos + l]);
                    }
                }
                pos += rem;
            }
        }
    } else {
        survivors.extend_from_slice(items);
    }

    if survivors.is_empty() || num_curves == 0 {
        return;
    }

    // Phase B: Dynamic 4-Lane Streaming ECM Scheduler!
    let ecm_plan = get_cached_ecm_stage2_plan(b1, b2);
    let mut scratch = EcmNeon4Scratch::new();
    let n_surv = survivors.len();
    let mut curves_done = vec![0usize; n_surv];
    let mut solved = vec![false; n_surv];

    // Active pool of unfinished survivor indices
    let mut active_q: Vec<usize> = (0..n_surv).collect();
    let mut cur_ctx_ids: [usize; 4] = [usize::MAX; 4];
    let mut cached_ctx: Option<Mont192Neon4x> = None;

    while !active_q.is_empty() {
        // Assign 4 lanes from the front of active_q, reusing items with multiple remaining curves on tail!
        let mut lane_surv = [0usize; 4];
        let mut lane_cidx = [0usize; 4];
        let mut lane_real = [false; 4];

        if active_q.len() >= 4 {
            for l in 0..4 {
                let si = active_q[l];
                lane_surv[l] = si;
                lane_cidx[l] = curves_done[si];
                curves_done[si] += 1;
                lane_real[l] = true;
            }
        } else {
            // Tail packing (1..3 remaining items): distribute remaining curves across all 4 NEON lanes!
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
                        lane_real[l] = true;
                        l += 1;
                        assigned_any = true;
                    }
                }
                if !assigned_any {
                    // Pad remaining lanes with last active item (extra free curves!)
                    let si = active_q[0];
                    lane_surv[l] = si;
                    lane_cidx[l] = num_curves + pass;
                    lane_real[l] = false;
                    l += 1;
                    pass += 1;
                }
            }
        }

        let ns = [
            survivors[lane_surv[0]].1,
            survivors[lane_surv[1]].1,
            survivors[lane_surv[2]].1,
            survivors[lane_surv[3]].1,
        ];
        if cur_ctx_ids != lane_surv || cached_ctx.is_none() {
            cached_ctx = Some(Mont192Neon4x::new(ns));
            cur_ctx_ids = lane_surv;
        }
        let ctx = cached_ctx.as_ref().unwrap();

        let mut sigmas = [7u64; 4];
        for l in 0..4 {
            if let Some(sig) = crate::nfs::math::z2x8_gecm_sigma(seed_base, lane_cidx[l]) {
                sigmas[l] = sig;
            } else {
                let orig_idx = survivors[lane_surv[l]].0;
                sigmas[l] = make_suyama_sigma(
                    seed_base.wrapping_add((orig_idx as u64) << 4),
                    lane_cidx[l],
                );
            }
        }

        let hits = ecm_stage2_single_curve_u192_neon4(ctx, ns, &ecm_plan, sigmas, use_aff, &mut scratch);
        for l in 0..4 {
            let si = lane_surv[l];
            if !solved[si] {
                if let Some(fac) = hits[l].clone() {
                    solved[si] = true;
                    out_hits.push((survivors[si].0, fac));
                }
            }
            let _ = lane_real[l];
        }

        active_q.retain(|&si| !solved[si] && curves_done[si] < num_curves);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use std::time::Instant;

    #[test]
    fn test_r103_neon4_u192_ecm_exact_and_ab() {
        let mut rng = Rng::from_seed(0xA103_4E01_9922_7711);

        // 1. Exhaustive bit-exact verification of mont_mul, mont_sqr, mont_add, mont_sub across
        //    near-2^192, 190-bit, 160-bit, and 129-bit odd moduli!
        let bit_lens = [191usize, 189, 160, 129];
        let mut ns_vec = Vec::new();
        for &bl in &bit_lens {
            let mut w = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
            if bl <= 128 {
                w[2] = 0;
            } else {
                let top_bits = bl - 128;
                let mask = if top_bits == 64 { u64::MAX } else { (1u64 << top_bits) - 1 };
                w[2] = (w[2] & mask) | (1u64 << (top_bits - 1));
            }
            w[0] |= 1;
            ns_vec.push(Uint { limbs: w }.to_biguint());
        }
        let ns = [&ns_vec[0], &ns_vec[1], &ns_vec[2], &ns_vec[3]];
        let ctx = Mont192Neon4x::new(ns);

        // Verify R = 2^196 mod n, R^2 = 2^392 mod n, R^3 = 2^588 mod n
        let r_big = BigUint::one().shl(196);
        for l in 0..4 {
            let one_u = r28_to_uint3_mod_p(&unsafe { ctx.one.unpack_lane(l) }, &ctx.scalar[l].p.limbs);
            assert_eq!(one_u.to_biguint(), r_big.rem(ns[l]), "R mod n mismatch lane {}", l);
            let r2_u = r28_to_uint3_mod_p(&unsafe { ctx.r2.unpack_lane(l) }, &ctx.scalar[l].p.limbs);
            assert_eq!(r2_u.to_biguint(), r_big.mul(&r_big).rem(ns[l]), "R^2 mod n mismatch lane {}", l);
            let r3_u = r28_to_uint3_mod_p(&unsafe { ctx.r3.unpack_lane(l) }, &ctx.scalar[l].p.limbs);
            assert_eq!(
                r3_u.to_biguint(),
                r_big.mul(&r_big).mul(&r_big).rem(ns[l]),
                "R^3 mod n mismatch lane {}",
                l
            );
        }

        // 256 random + edge-case tests of mont_mul, mont_sqr, mont_add, mont_sub including redundant [2n, 4n) inputs!
        for t in 0..256 {
            let mut a_big = Vec::new();
            let mut b_big = Vec::new();
            let mut a_r = [[0u32; 7]; 4];
            let mut b_r = [[0u32; 7]; 4];
            for l in 0..4 {
                let mut av = Uint { limbs: [rng.next_u64(), rng.next_u64(), rng.next_u64()] }.to_biguint().rem(ns[l]);
                let mut bv = Uint { limbs: [rng.next_u64(), rng.next_u64(), rng.next_u64()] }.to_biguint().rem(ns[l]);
                if t == 0 {
                    // Edge case: near-max (n - 1)
                    av = ns[l].sub(&BigUint::one());
                    bv = ns[l].sub(&BigUint::one());
                } else if t == 1 {
                    av = BigUint::zero();
                    bv = ns[l].sub(&BigUint::one());
                }
                let mut al = [0u64; 3];
                let mut bl = [0u64; 3];
                for (i, &w) in av.limbs().iter().take(3).enumerate() {
                    al[i] = w;
                }
                for (i, &w) in bv.limbs().iter().take(3).enumerate() {
                    bl[i] = w;
                }
                a_r[l] = uint3_to_r28(&al);
                b_r[l] = uint3_to_r28(&bl);
                a_big.push(av);
                b_big.push(bv);
            }
            unsafe {
                let av = U192x4::pack(&a_r);
                let bv = U192x4::pack(&b_r);
                // Convert into Montgomery form
                let am = ctx.mont_mul(&av, &ctx.r2);
                let bm = ctx.mont_mul(&bv, &ctx.r2);
                // Test redundant add/sub -> mul/sqr chain!
                let sum = ctx.mont_add(&am, &bm);
                let diff = ctx.mont_sub(&am, &bm);
                let one_std = U192x4::pack(&[[1, 0, 0, 0, 0, 0, 0]; 4]);
                let prod_m = ctx.mont_mul(&sum, &diff); // (a+b)(a-b) = a^2 - b^2
                let sq_s_m = ctx.mont_sqr(&sum);        // (a+b)^2
                let sq_d_m = ctx.mont_sqr(&diff);       // (a-b)^2
                let (pair_sq_s, pair_sq_d) = ctx.mont_mul_pair(&sum, &sum, &diff, &diff);
                for l in 0..4 {
                    assert_eq!(pair_sq_s.unpack_lane(l), sq_s_m.unpack_lane(l), "pair A mismatch t={} l={}", t, l);
                    assert_eq!(pair_sq_d.unpack_lane(l), sq_d_m.unpack_lane(l), "pair B mismatch t={} l={}", t, l);
                }
                let prod_std = ctx.mont_mul(&prod_m, &one_std);
                let sq_s_std = ctx.mont_mul(&sq_s_m, &one_std);
                let sq_d_std = ctx.mont_mul(&sq_d_m, &one_std);

                for l in 0..4 {
                    let pl = &ctx.scalar[l].p.limbs;
                    let got_prod = r28_to_uint3_mod_p(&prod_std.unpack_lane(l), pl).to_biguint();
                    let got_sqs = r28_to_uint3_mod_p(&sq_s_std.unpack_lane(l), pl).to_biguint();
                    let got_sqd = r28_to_uint3_mod_p(&sq_d_std.unpack_lane(l), pl).to_biguint();

                    let s_ab = a_big[l].add(&b_big[l]).rem(ns[l]);
                    let d_ab = a_big[l].add(ns[l]).sub(&b_big[l]).rem(ns[l]);
                    assert_eq!(got_prod, s_ab.mul(&d_ab).rem(ns[l]), "mul mismatch t={} l={}", t, l);
                    assert_eq!(got_sqs, s_ab.mul(&s_ab).rem(ns[l]), "sqr(sum) mismatch t={} l={}", t, l);
                    assert_eq!(got_sqd, d_ab.mul(&d_ab).rem(ns[l]), "sqr(diff) mismatch t={} l={}", t, l);
                }
            }
        }

        // 2. Functional + A/B timing benchmark on 64 realistic 160..185-bit 4LP/5LP composites!
        let mut composites: Vec<BigUint> = Vec::with_capacity(64);
        let mut p_factors: Vec<u64> = Vec::with_capacity(64);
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
        // First 4 are crafted P-1 smooth primes to explicitly test NEON P-1 exact recovery!
        let pm1_primes = [2u64 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * 29 * 31 * 1009 + 1];
        for i in 0..64 {
            let p1 = if i == 0 && crate::nfs::math::is_prime_u64(pm1_primes[0]) {
                pm1_primes[0]
            } else {
                gen_prime(&mut rng, 34 + (i as u32 % 8)) // 34..41-bit prime (like 4LP/5LP G-cofactors!)
            };
            let p2 = gen_prime(&mut rng, 44);
            let p3 = gen_prime(&mut rng, 44);
            let p4 = gen_prime(&mut rng, 44);
            let n = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            composites.push(n);
            p_factors.push(p1);
        }

        let b1 = 1_400u64;
        let b2 = 42_000u64;
        let curves = 6usize;

        // Baseline: Scalar MontCtx::<3> P-1 + ECM
        let t0 = Instant::now();
        let mut sc_hits = 0usize;
        for (i, n) in composites.iter().enumerate() {
            let f = crate::nfs::math::pollard_pm1_stage2_biguint(n, b1, b2).or_else(|| {
                crate::nfs::math::ecm_stage2_biguint(n, b1, b2, curves, 0x1030 + (i as u64) * 16)
            });
            if let Some(d) = f {
                assert!(d > BigUint::one() && &d < n && n.rem(&d).is_zero());
                sc_hits += 1;
            }
        }
        let dt_scalar = t0.elapsed().as_secs_f64();

        // Candidate: 4-way NEON P-1 + Dynamic 4-Lane Streaming True-Affine ECM
        let items: Vec<(usize, &BigUint)> = composites.iter().enumerate().collect();
        let t1 = Instant::now();
        let mut neon_hits = Vec::new();
        pm1_ecm_batch_u192_neon4(&items, b1, b2, curves, true, 0x1030, &mut neon_hits);
        let dt_neon_aff = t1.elapsed().as_secs_f64();
        for &(idx, ref d) in &neon_hits {
            assert!(
                d > &BigUint::one() && d < &composites[idx] && composites[idx].rem(d).is_zero(),
                "invalid NEON factor on idx={}",
                idx
            );
        }

        // Also benchmark pure single-curve throughput: True-Affine vs Projective vs Scalar!
        let ecm_plan = get_cached_ecm_stage2_plan(b1, b2);
        let mut scr = EcmNeon4Scratch::new();
        let ctx_b = Mont192Neon4x::new([&composites[0], &composites[1], &composites[2], &composites[3]]);
        let ns_b = [&composites[0], &composites[1], &composites[2], &composites[3]];
        let t_aff = Instant::now();
        for c in 0..24 {
            let _ = ecm_stage2_single_curve_u192_neon4(
                &ctx_b,
                ns_b,
                &ecm_plan,
                [11 + c * 8, 13 + c * 8, 15 + c * 8, 17 + c * 8],
                true,
                &mut scr,
            );
        }
        let dt_96_aff = t_aff.elapsed().as_secs_f64();

        let t_prj = Instant::now();
        for c in 0..24 {
            let _ = ecm_stage2_single_curve_u192_neon4(
                &ctx_b,
                ns_b,
                &ecm_plan,
                [11 + c * 8, 13 + c * 8, 15 + c * 8, 17 + c * 8],
                false,
                &mut scr,
            );
        }
        let dt_96_prj = t_prj.elapsed().as_secs_f64();

        eprintln!(
            "[R103-A2 NEON4 U192 A/B] 64x(166..174b, B1={}/B2={}, {}c): scalar={:.4}s ({}/64) vs NEON4-Aff={:.4}s ({}/64) -> {:.2}x speedup! | 96 curves: Aff={:.4}s ({:.1} us/c) vs Proj={:.4}s ({:.1} us/c)",
            b1, b2, curves, dt_scalar, sc_hits, dt_neon_aff, neon_hits.len(),
            dt_scalar / dt_neon_aff,
            dt_96_aff, dt_96_aff * 1e6 / 96.0,
            dt_96_prj, dt_96_prj * 1e6 / 96.0,
        );
        assert!(neon_hits.len() >= sc_hits.saturating_sub(8), "recall sanity check");

        // 3. Round 173-B: Bit-exact projective identity proof `mont_prac_stage1_small_4x == mont_prac_stage1_4x`
        //    across all 5 `< 2^26` Z/2Z x Z/8Z curves (`sigma = 7, 11, 13, 15, 17`) on 4 distinct 166..174b moduli!
        let small_sigs = [[7u64, 11, 13, 15], [17u64, 7, 11, 13]];
        for sigs in small_sigs {
            let mut a24_l = [[0u32; 7]; 4];
            let mut x0_l = [[0u32; 7]; 4];
            let mut an_a = [1u32; 4];
            let mut ad_a = [1u32; 4];
            for l in 0..4 {
                let (a24_r, x0_r) = setup_suyama_lane(&ctx_b.scalar[l], ns_b[l], sigs[l]).expect("setup small z2x8");
                let (an, ad) = crate::nfs::math::z2x8_small_a24_u26(sigs[l]).expect("small a24");
                a24_l[l] = a24_r;
                x0_l[l] = x0_r;
                an_a[l] = an;
                ad_a[l] = ad;
            }
            unsafe {
                let a24 = U192x4::pack(&a24_l);
                let x0 = U192x4::pack(&x0_l);
                let a24n = vld1q_u32(an_a.as_ptr());
                let a24d = vld1q_u32(ad_a.as_ptr());
                let pt_std = mont_prac_stage1_4x(&ctx_b, &x0, &ecm_plan.prac_ops, &a24);
                let pt_sm = mont_prac_stage1_small_4x(&ctx_b, &x0, &ecm_plan.prac_ops, a24n, a24d);
                let lhs = ctx_b.mont_mul(&pt_std.x, &pt_sm.z);
                let rhs = ctx_b.mont_mul(&pt_sm.x, &pt_std.z);
                for l in 0..4 {
                    let pl = &ctx_b.scalar[l].p.limbs;
                    let lv = r28_to_uint3_mod_p(&lhs.unpack_lane(l), pl);
                    let rv = r28_to_uint3_mod_p(&rhs.unpack_lane(l), pl);
                    assert_eq!(lv, rv, "R173-B projective xDBL mismatch lane {} sig={}", l, sigs[l]);
                }
            }
        }
    }
}
