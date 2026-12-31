//! Ultimate `aarch64` inline-assembly 1024-bit Montgomery kernels:
//! 1. `Mont1024NeonAsmCtx`: 2-way NEON radix-2^28 CIOS with `v4..v31` holding 28 of 37
//!    accumulators permanently in SIMD registers + `ldp q` / `umlal` / `umlal2` (4 MACs/load).
//! 2. `mont_mul_hybrid_4way_asm`: Fused 4-way step (2 register-resident scalar CIOS walks on
//!    GPRs `x0..x28` + 2 register-resident NEON CIOS walks on SIMD `v0..v31`) interleaved
//!    inside a SINGLE `asm!` loop so Apple M1/M2/M3/M4 scalar and ASIMD pipes run at 100%
//!    simultaneous hardware parallelism!

#![cfg(target_arch = "aarch64")]

use core::arch::aarch64::*;
use core::arch::asm;

use crate::bigint::BigUint;
use crate::mont::{Uint, sub_raw};
use crate::mont1024::Mont1024Ctx;
use crate::mont1024::neon::{LIMBS_28, MASK28, Radix28x2, u64x16_to_r28};

#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct NeonMultQ {
    /// Padded to 40 u32s for safe 4-wide SIMD loads.
    pub limbs: [u32; 40],
}

#[derive(Clone)]
#[repr(C, align(64))]
pub struct Mont1024NeonAsmCtx {
    /// `p` packed as 19 x 128-bit `[p[2k], p[2k], p[2k+1], p[2k+1]]` for `umlal`/`umlal2`.
    pub p_q: [[u32; 4]; 19],
    /// `p` as duplicated signed 32-bit pairs for final conditional subtraction.
    pub p_s32: [int32x2_t; LIMBS_28],
    /// `[p_inv28, p_inv28, MASK28, MASK28]` for single `ldp d` load inside asm.
    pub pinv_mask: [u32; 4],
    /// `2^1036 mod p` in standard 64-bit form for preparing compatible multipliers.
    pub shift12_mont: Uint<16>,
}

impl Mont1024NeonAsmCtx {
    pub fn new(ctx: &Mont1024Ctx, p_big: &BigUint) -> Self {
        let p_r28 = u64x16_to_r28(&ctx.base.p.limbs);
        let p_inv28 = (ctx.base.p_inv as u32) & MASK28;
        let shift12_big = BigUint::pow2_mod(1036, p_big);
        let shift12_mont = Uint::<16>::from_biguint(&shift12_big);

        let mut p_q = [[0u32; 4]; 19];
        for k in 0..18 {
            let a = p_r28[2 * k];
            let b = p_r28[2 * k + 1];
            p_q[k] = [a, a, b, b];
        }
        p_q[18] = [p_r28[36], p_r28[36], 0, 0];

        unsafe {
            let mut p_s32 = [vdup_n_s32(0); LIMBS_28];
            for i in 0..LIMBS_28 {
                p_s32[i] = vdup_n_s32(p_r28[i] as i32);
            }
            Self {
                p_q,
                p_s32,
                pinv_mask: [p_inv28, p_inv28, MASK28, MASK28],
                shift12_mont,
            }
        }
    }

    pub fn prep_mult_from_mont64(&self, ctx: &Mont1024Ctx, m_mont64: &Uint<16>) -> NeonMultQ {
        let m_shifted = ctx.base.mont_mul(m_mont64, &self.shift12_mont);
        let r28 = u64x16_to_r28(&m_shifted.limbs);
        let mut limbs = [0u32; 40];
        limbs[..LIMBS_28].copy_from_slice(&r28);
        NeonMultQ { limbs }
    }

    /// Zip two multipliers `b0` and `b1` into 19 x 128-bit `[b0[2k], b1[2k], b0[2k+1], b1[2k+1]]`.
    #[inline(always)]
    unsafe fn zip_mults(b0: &NeonMultQ, b1: &NeonMultQ) -> [[u32; 4]; 19] {
        unsafe {
            let mut out = [[0u32; 4]; 19];
            let p0 = b0.limbs.as_ptr();
            let p1 = b1.limbs.as_ptr();
            let dst = out.as_mut_ptr() as *mut u32;
            let mut idx = 0;
            while idx < 36 {
                let v0 = vld1q_u32(p0.add(idx));
                let v1 = vld1q_u32(p1.add(idx));
                let z0 = vzip1q_u32(v0, v1);
                let z1 = vzip2q_u32(v0, v1);
                vst1q_u32(dst.add(idx * 2), z0);
                vst1q_u32(dst.add(idx * 2 + 4), z1);
                idx += 4;
            }
            out[18] = [b0.limbs[36], b1.limbs[36], 0, 0];
            out
        }
    }

    /// Carry-propagate 37 x `uint64x2_t` accumulators and branchlessly subtract `p` in both lanes.
    #[inline(always)]
    unsafe fn finalize_neon(&self, t_all: &[uint64x2_t; LIMBS_28]) -> Radix28x2 {
        unsafe {
            let mask28_u = vdup_n_u32(MASK28);
            let mask28_s = vdup_n_s32(MASK28 as i32);
            let mut out = [vdup_n_u32(0); LIMBS_28];
            let mut carry = vdupq_n_u64(0);
            let mut j = 0;
            while j < LIMBS_28 {
                let sum = vaddq_u64(t_all[j], carry);
                out[j] = vand_u32(vmovn_u64(sum), mask28_u);
                carry = vshrq_n_u64::<28>(sum);
                j += 1;
            }

            let mut diff = [vdup_n_u32(0); LIMBS_28];
            let mut borrow = vdup_n_s32(0);
            let mut j = 0;
            while j < LIMBS_28 {
                let d = vsub_s32(
                    vadd_s32(vreinterpret_s32_u32(out[j]), borrow),
                    self.p_s32[j],
                );
                diff[j] = vreinterpret_u32_s32(vand_s32(d, mask28_s));
                borrow = vshr_n_s32::<31>(d);
                j += 1;
            }
            let keep_mask = vreinterpret_u32_s32(borrow);
            let mut res = [vdup_n_u32(0); LIMBS_28];
            let mut j = 0;
            while j < LIMBS_28 {
                res[j] = vbsl_u32(keep_mask, out[j], diff[j]);
                j += 1;
            }
            Radix28x2 { limbs: res }
        }
    }

    /// Pure register-resident `aarch64` NEON 2-way radix-2^28 CIOS (`v4..v31` hold `t0..t27`!).
    #[inline(always)]
    pub fn mont_mul_2way_asm(
        &self,
        a: &Radix28x2,
        b0: &NeonMultQ,
        b1: &NeonMultQ,
    ) -> Radix28x2 {
        unsafe {
            let b_q = Self::zip_mults(b0, b1);

            #[repr(C, align(64))]
            struct TAll([uint64x2_t; LIMBS_28]);
            let mut t_all = TAll([vdupq_n_u64(0); LIMBS_28]);

            let ap = a.limbs.as_ptr();
            let bp = b_q.as_ptr();
            let pp = self.p_q.as_ptr();
            let nth = t_all.0.as_mut_ptr().add(28);
            let pm = self.pinv_mask.as_ptr();
            let cnt: u64 = LIMBS_28 as u64;

            asm!(
                // Zero v4..v31 (t0..t27)
                "movi v4.2d, #0",  "movi v5.2d, #0",  "movi v6.2d, #0",  "movi v7.2d, #0",
                "movi v8.2d, #0",  "movi v9.2d, #0",  "movi v10.2d, #0", "movi v11.2d, #0",
                "movi v12.2d, #0", "movi v13.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",
                "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
                "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
                "movi v24.2d, #0", "movi v25.2d, #0", "movi v26.2d, #0", "movi v27.2d, #0",
                "movi v28.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",

                "2:",
                // Load ai = a[i] (8 bytes) and duplicate to [a0, a1, a0, a1] in v0
                "ldr d0, [{ap}], #8",
                "dup v0.2d, v0.d[0]",

                // === Multiply: t[0..28] += ai * b[0..28] (4 umlal per ldp q!) ===
                "ldp q1, q2, [{bp}, #0]",
                "umlal  v4.2d, v0.2s, v1.2s", "umlal2 v5.2d, v0.4s, v1.4s",
                "umlal  v6.2d, v0.2s, v2.2s", "umlal2 v7.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #32]",
                "umlal  v8.2d, v0.2s, v1.2s",  "umlal2 v9.2d, v0.4s, v1.4s",
                "umlal  v10.2d, v0.2s, v2.2s", "umlal2 v11.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #64]",
                "umlal  v12.2d, v0.2s, v1.2s", "umlal2 v13.2d, v0.4s, v1.4s",
                "umlal  v14.2d, v0.2s, v2.2s", "umlal2 v15.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #96]",
                "umlal  v16.2d, v0.2s, v1.2s", "umlal2 v17.2d, v0.4s, v1.4s",
                "umlal  v18.2d, v0.2s, v2.2s", "umlal2 v19.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #128]",
                "umlal  v20.2d, v0.2s, v1.2s", "umlal2 v21.2d, v0.4s, v1.4s",
                "umlal  v22.2d, v0.2s, v2.2s", "umlal2 v23.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #160]",
                "umlal  v24.2d, v0.2s, v1.2s", "umlal2 v25.2d, v0.4s, v1.4s",
                "umlal  v26.2d, v0.2s, v2.2s", "umlal2 v27.2d, v0.4s, v2.4s",

                "ldp q1, q2, [{bp}, #192]",
                "umlal  v28.2d, v0.2s, v1.2s", "umlal2 v29.2d, v0.4s, v1.4s",
                "umlal  v30.2d, v0.2s, v2.2s", "umlal2 v31.2d, v0.4s, v2.4s",

                // Multiply stack limbs t[28..37] (only 9 limbs = 5 aligned ldp/stp pairs!)
                "ldr q1, [{bp}, #224]",
                "ldp q2, q3, [{nth}, #0]",
                "umlal  v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #0]",

                "ldr q1, [{bp}, #240]",
                "ldp q2, q3, [{nth}, #32]",
                "umlal  v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #32]",

                "ldr q1, [{bp}, #256]",
                "ldp q2, q3, [{nth}, #64]",
                "umlal  v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #64]",

                "ldr q1, [{bp}, #272]",
                "ldp q2, q3, [{nth}, #96]",
                "umlal  v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #96]",

                "ldr q1, [{bp}, #288]",
                "ldr q2, [{nth}, #128]",
                "umlal  v2.2d, v0.2s, v1.2s",
                "str q2, [{nth}, #128]",

                // === Compute m = ((t0 as u32) * p_inv28) & MASK28, broadcast to v0.4s ===
                "ldp d1, d2, [{pm}]",
                "xtn v0.2s, v4.2d",
                "mul v0.2s, v0.2s, v1.2s",
                "and v0.8b, v0.8b, v2.8b",
                "dup v0.2d, v0.d[0]",

                // === Reduce & Shift: t[j-1] = t[j] + m * p[j] ===
                "ldp q1, q2, [{pp}, #0]",
                "umlal  v4.2d, v0.2s, v1.2s",
                "ushr   v3.2d, v4.2d, #28",
                "umlal2 v5.2d, v0.4s, v1.4s",
                "add    v4.2d, v5.2d, v3.2d",
                "umlal  v6.2d, v0.2s, v2.2s", "mov v5.16b, v6.16b",
                "umlal2 v7.2d, v0.4s, v2.4s", "mov v6.16b, v7.16b",

                "ldp q1, q2, [{pp}, #32]",
                "umlal  v8.2d, v0.2s, v1.2s",  "mov v7.16b, v8.16b",
                "umlal2 v9.2d, v0.4s, v1.4s",  "mov v8.16b, v9.16b",
                "umlal  v10.2d, v0.2s, v2.2s", "mov v9.16b, v10.16b",
                "umlal2 v11.2d, v0.4s, v2.4s", "mov v10.16b, v11.16b",

                "ldp q1, q2, [{pp}, #64]",
                "umlal  v12.2d, v0.2s, v1.2s", "mov v11.16b, v12.16b",
                "umlal2 v13.2d, v0.4s, v1.4s", "mov v12.16b, v13.16b",
                "umlal  v14.2d, v0.2s, v2.2s", "mov v13.16b, v14.16b",
                "umlal2 v15.2d, v0.4s, v2.4s", "mov v14.16b, v15.16b",

                "ldp q1, q2, [{pp}, #96]",
                "umlal  v16.2d, v0.2s, v1.2s", "mov v15.16b, v16.16b",
                "umlal2 v17.2d, v0.4s, v1.4s", "mov v16.16b, v17.16b",
                "umlal  v18.2d, v0.2s, v2.2s", "mov v17.16b, v18.16b",
                "umlal2 v19.2d, v0.4s, v2.4s", "mov v18.16b, v19.16b",

                "ldp q1, q2, [{pp}, #128]",
                "umlal  v20.2d, v0.2s, v1.2s", "mov v19.16b, v20.16b",
                "umlal2 v21.2d, v0.4s, v1.4s", "mov v20.16b, v21.16b",
                "umlal  v22.2d, v0.2s, v2.2s", "mov v21.16b, v22.16b",
                "umlal2 v23.2d, v0.4s, v2.4s", "mov v22.16b, v23.16b",

                "ldp q1, q2, [{pp}, #160]",
                "umlal  v24.2d, v0.2s, v1.2s", "mov v23.16b, v24.16b",
                "umlal2 v25.2d, v0.4s, v1.4s", "mov v24.16b, v25.16b",
                "umlal  v26.2d, v0.2s, v2.2s", "mov v25.16b, v26.16b",
                "umlal2 v27.2d, v0.4s, v2.4s", "mov v26.16b, v27.16b",

                "ldp q1, q2, [{pp}, #192]",
                "umlal  v28.2d, v0.2s, v1.2s", "mov v27.16b, v28.16b",
                "umlal2 v29.2d, v0.4s, v1.4s", "mov v28.16b, v29.16b",
                "umlal  v30.2d, v0.2s, v2.2s", "mov v29.16b, v30.16b",
                "umlal2 v31.2d, v0.4s, v2.4s", "mov v30.16b, v31.16b",

                // Reduce & Shift stack limbs t[28..37] -> v31 and nth[0..9]
                "ldr q1, [{pp}, #224]",
                "ldp q31, q3, [{nth}, #0]",
                "umlal  v31.2d, v0.2s, v1.2s",
                "umlal2 v3.2d,  v0.4s, v1.4s",
                "str q3, [{nth}, #0]",

                "ldr q1, [{pp}, #240]",
                "ldp q2, q3, [{nth}, #32]",
                "umlal  v2.2d, v0.2s, v1.2s",
                "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #16]",

                "ldr q1, [{pp}, #256]",
                "ldp q2, q3, [{nth}, #64]",
                "umlal  v2.2d, v0.2s, v1.2s",
                "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #48]",

                "ldr q1, [{pp}, #272]",
                "ldp q2, q3, [{nth}, #96]",
                "umlal  v2.2d, v0.2s, v1.2s",
                "umlal2 v3.2d, v0.4s, v1.4s",
                "stp q2, q3, [{nth}, #80]",

                "ldr q1, [{pp}, #288]",
                "ldr q2, [{nth}, #128]",
                "movi v3.2d, #0",
                "umlal  v2.2d, v0.2s, v1.2s",
                "stp q2, q3, [{nth}, #112]",

                "sub {cnt}, {cnt}, #1",
                "cbnz {cnt}, 2b",

                // Store v4..v31 into t_all[0..28] (nth - 448 = t_all[0])
                "sub {nth}, {nth}, #448",
                "stp q4, q5, [{nth}, #0]",    "stp q6, q7, [{nth}, #32]",
                "stp q8, q9, [{nth}, #64]",   "stp q10, q11, [{nth}, #96]",
                "stp q12, q13, [{nth}, #128]", "stp q14, q15, [{nth}, #160]",
                "stp q16, q17, [{nth}, #192]", "stp q18, q19, [{nth}, #224]",
                "stp q20, q21, [{nth}, #256]", "stp q22, q23, [{nth}, #288]",
                "stp q24, q25, [{nth}, #320]", "stp q26, q27, [{nth}, #352]",
                "stp q28, q29, [{nth}, #384]", "stp q30, q31, [{nth}, #416]",

                ap = inout(reg) ap => _,
                bp = in(reg) bp,
                pp = in(reg) pp,
                nth = inout(reg) nth => _,
                pm = in(reg) pm,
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

            self.finalize_neon(&t_all.0)
        }
    }
}

/// TRUE FUSED 4-WAY HYBRID 1024-BIT MONTGOMERY MULTIPLY (`aarch64`)!
/// Executes BOTH:
///   - 2 scalar walks (`sa0 * sb0`, `sa1 * sb1`) in GPRs `t0..t15` (ZERO stack stores!)
///   - 2 NEON walks (`na * (nb0, nb1)`) in SIMD `v4..v31` (28 of 37 limbs in registers!)
/// INTERLEAVED INSTRUCTION-BY-INSTRUCTION INSIDE ONE SINGLE `asm!` LOOP so Apple Silicon's
/// scalar (`mul`/`umulh`) and ASIMD (`umlal`/`umlal2`) execution pipelines saturate at ~100%
/// simultaneously!
#[inline(always)]
pub fn mont_mul_hybrid_4way_asm(
    sctx: &Mont1024Ctx,
    nctx: &Mont1024NeonAsmCtx,
    sa0: &Uint<16>,
    sb0: &Uint<16>,
    sa1: &Uint<16>,
    sb1: &Uint<16>,
    na: &Radix28x2,
    nb0: &NeonMultQ,
    nb1: &NeonMultQ,
) -> (Uint<16>, Uint<16>, Radix28x2) {
    unsafe {
        let nb_q = Mont1024NeonAsmCtx::zip_mults(nb0, nb1);
        mont_mul_hybrid_4way_core(sctx, nctx, sa0, sb0, sa1, sb1, na, &nb_q)
    }
}

/// Round 102 Track A1: Zero-unzip 4-way hybrid 1024-bit Montgomery multiply taking `nb: &Radix28x2`
/// directly (for lockstep 4-way `Tonelli-Shanks` modular exponentiation in $2^{1036}$ NEON form!).
#[inline(always)]
pub fn mont_mul_hybrid_4way_r28_asm(
    sctx: &Mont1024Ctx,
    nctx: &Mont1024NeonAsmCtx,
    sa0: &Uint<16>,
    sb0: &Uint<16>,
    sa1: &Uint<16>,
    sb1: &Uint<16>,
    na: &Radix28x2,
    nb: &Radix28x2,
) -> (Uint<16>, Uint<16>, Radix28x2) {
    unsafe {
        let mut nb_q = [[0u32; 4]; 19];
        let src = nb.limbs.as_ptr() as *const u32;
        let dst = nb_q.as_mut_ptr() as *mut u32;
        let mut k = 0;
        while k < 18 {
            let v = vld1q_u32(src.add(k * 4));
            vst1q_u32(dst.add(k * 4), v);
            k += 1;
        }
        let l36 = nb.limbs[36];
        nb_q[18] = [vget_lane_u32::<0>(l36), vget_lane_u32::<1>(l36), 0, 0];
        mont_mul_hybrid_4way_core(sctx, nctx, sa0, sb0, sa1, sb1, na, &nb_q)
    }
}

#[inline(always)]
unsafe fn mont_mul_hybrid_4way_core(
    sctx: &Mont1024Ctx,
    nctx: &Mont1024NeonAsmCtx,
    sa0: &Uint<16>,
    sb0: &Uint<16>,
    sa1: &Uint<16>,
    sb1: &Uint<16>,
    na: &Radix28x2,
    nb_q: &[[u32; 4]; 19],
) -> (Uint<16>, Uint<16>, Radix28x2) {
    unsafe {

        #[repr(C, align(64))]
        struct TAll([uint64x2_t; LIMBS_28]);
        let mut nt_all = TAll([vdupq_n_u64(0); LIMBS_28]);

        let mut sout0 = [0u64; 16];
        let mut sout1 = [0u64; 16];
        let sthi0: u64;
        let sthi1: u64;

        // Pack all pointers & constants in a single hot 128-byte struct accessed via 1 GPR (`{args}`)!
        #[repr(C, align(64))]
        struct HybridArgs {
            sa0: *const u64,   // #0
            sb0: *const u64,   // #8
            sa1: *const u64,   // #16
            sb1: *const u64,   // #24
            sp: *const u64,    // #32
            sout0: *mut u64,   // #40
            sout1: *mut u64,   // #48
            spinv: u64,        // #56
            na: *const u64,    // #64
            nb: *const u32,    // #72
            np: *const u32,    // #80
            nth: *mut u64,     // #88  (&mut nt_all.0[28])
            npm: *const u32,   // #96
            cnt: u64,          // #104
            sthi0: u64,        // #112
            sthi1: u64,        // #120
        }

        let mut hargs = HybridArgs {
            sa0: sa0.limbs.as_ptr(),
            sb0: sb0.limbs.as_ptr(),
            sa1: sa1.limbs.as_ptr(),
            sb1: sb1.limbs.as_ptr(),
            sp: sctx.base.p.limbs.as_ptr(),
            sout0: sout0.as_mut_ptr(),
            sout1: sout1.as_mut_ptr(),
            spinv: sctx.base.p_inv,
            na: na.limbs.as_ptr() as *const u64,
            nb: nb_q.as_ptr() as *const u32,
            np: nctx.p_q.as_ptr() as *const u32,
            nth: nt_all.0.as_mut_ptr().add(28) as *mut u64,
            npm: nctx.pinv_mask.as_ptr(),
            cnt: 16,
            sthi0: 0,
            sthi1: 0,
        };

        // Notice: ONLY 24 GPRs used total!
        // t0..t15 (16) + args (1) + ps (1) + pn (1) + nth (1) + thi (1) + thi2 (1) + ai (1) + b0 (1) + b1 (1) = 25 GPRs!
        macro_rules! fused_half_body {
            ($sa_off:literal, $sb_off:literal, $out_off:literal, $thi_off:literal, $lbl:literal) => {
                concat!(
                    // Zero scalar accumulators t0..t15, thi; reset cnt = 16
                    "mov {t0}, xzr\n",  "mov {t1}, xzr\n",  "mov {t2}, xzr\n",  "mov {t3}, xzr\n",
                    "mov {t4}, xzr\n",  "mov {t5}, xzr\n",  "mov {t6}, xzr\n",  "mov {t7}, xzr\n",
                    "mov {t8}, xzr\n",  "mov {t9}, xzr\n",  "mov {t10}, xzr\n", "mov {t11}, xzr\n",
                    "mov {t12}, xzr\n", "mov {t13}, xzr\n", "mov {t14}, xzr\n", "mov {t15}, xzr\n",
                    "mov {thi}, xzr\n",
                    "mov {b0}, #16\n",
                    "str {b0}, [{args}, #104]\n",

                    $lbl, ":\n",
                    // Load scalar a[i] (advancing ptr in args) AND NEON a[i] (advancing ptr in args)
                    "ldr {b0}, [{args}, #", $sa_off, "]\n",
                    "ldr {ai}, [{b0}], #8\n",
                    "str {b0}, [{args}, #", $sa_off, "]\n",
                    "ldr {b0}, [{args}, #64]\n",
                    "ldr d0, [{b0}], #8\n",
                    "str {b0}, [{args}, #64]\n",
                    "dup v0.2d, v0.d[0]\n",

                    // Load ps = sb, pn = nb
                    "ldr {ps}, [{args}, #", $sb_off, "]\n",
                    "ldr {pn}, [{args}, #72]\n",

                    // === INTERLEAVED MULTIPLY PASS 1 (16 scalar mul + 16 NEON umlal: v4..v19) ===
                    "ldp {b0}, {b1}, [{ps}, #0]\n",
                    "ldp q1, q2, [{pn}, #0]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v4.2d, v0.2s, v1.2s\n", "umlal2 v5.2d, v0.4s, v1.4s\n",
                    "adds {t0}, {t0}, {b0}\n", "adcs {t1}, {t1}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #16]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v6.2d, v0.2s, v2.2s\n", "umlal2 v7.2d, v0.4s, v2.4s\n",
                    "adcs {t2}, {t2}, {b0}\n", "adcs {t3}, {t3}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #32]\n",
                    "ldp q1, q2, [{pn}, #32]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v8.2d, v0.2s, v1.2s\n", "umlal2 v9.2d, v0.4s, v1.4s\n",
                    "adcs {t4}, {t4}, {b0}\n", "adcs {t5}, {t5}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #48]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v10.2d, v0.2s, v2.2s\n", "umlal2 v11.2d, v0.4s, v2.4s\n",
                    "adcs {t6}, {t6}, {b0}\n", "adcs {t7}, {t7}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #64]\n",
                    "ldp q1, q2, [{pn}, #64]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v12.2d, v0.2s, v1.2s\n", "umlal2 v13.2d, v0.4s, v1.4s\n",
                    "adcs {t8}, {t8}, {b0}\n", "adcs {t9}, {t9}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #80]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v14.2d, v0.2s, v2.2s\n", "umlal2 v15.2d, v0.4s, v2.4s\n",
                    "adcs {t10}, {t10}, {b0}\n", "adcs {t11}, {t11}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #96]\n",
                    "ldp q1, q2, [{pn}, #96]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v16.2d, v0.2s, v1.2s\n", "umlal2 v17.2d, v0.4s, v1.4s\n",
                    "adcs {t12}, {t12}, {b0}\n", "adcs {t13}, {t13}, {b1}\n",

                    "ldp {b0}, {b1}, [{ps}, #112]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v18.2d, v0.2s, v2.2s\n", "umlal2 v19.2d, v0.4s, v2.4s\n",
                    "adcs {t14}, {t14}, {b0}\n", "adcs {t15}, {t15}, {b1}\n",
                    "adc {thi}, {thi}, xzr\n",

                    // === INTERLEAVED MULTIPLY PASS 2 (16 scalar umulh + 21 NEON umlal: v20..v31 + stack) ===
                    "ldp {b0}, {b1}, [{ps}, #0]\n",
                    "ldp q1, q2, [{pn}, #128]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v20.2d, v0.2s, v1.2s\n", "umlal2 v21.2d, v0.4s, v1.4s\n",
                    "adds {t1}, {t1}, {b0}\n", "adcs {t2}, {t2}, {b1}\n",
                    "umlal v22.2d, v0.2s, v2.2s\n", "umlal2 v23.2d, v0.4s, v2.4s\n",

                    "ldp {b0}, {b1}, [{ps}, #16]\n",
                    "ldp q1, q2, [{pn}, #160]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v24.2d, v0.2s, v1.2s\n", "umlal2 v25.2d, v0.4s, v1.4s\n",
                    "adcs {t3}, {t3}, {b0}\n", "adcs {t4}, {t4}, {b1}\n",
                    "umlal v26.2d, v0.2s, v2.2s\n", "umlal2 v27.2d, v0.4s, v2.4s\n",

                    "ldp {b0}, {b1}, [{ps}, #32]\n",
                    "ldp q1, q2, [{pn}, #192]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v28.2d, v0.2s, v1.2s\n", "umlal2 v29.2d, v0.4s, v1.4s\n",
                    "adcs {t5}, {t5}, {b0}\n", "adcs {t6}, {t6}, {b1}\n",
                    "umlal v30.2d, v0.2s, v2.2s\n", "umlal2 v31.2d, v0.4s, v2.4s\n",

                    "ldp {b0}, {b1}, [{ps}, #48]\n",
                    "ldr q1, [{pn}, #224]\n", "ldp q2, q3, [{nth}, #0]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t7}, {t7}, {b0}\n", "adcs {t8}, {t8}, {b1}\n",
                    "stp q2, q3, [{nth}, #0]\n",

                    "ldp {b0}, {b1}, [{ps}, #64]\n",
                    "ldr q1, [{pn}, #240]\n", "ldp q2, q3, [{nth}, #32]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t9}, {t9}, {b0}\n", "adcs {t10}, {t10}, {b1}\n",
                    "stp q2, q3, [{nth}, #32]\n",

                    "ldp {b0}, {b1}, [{ps}, #80]\n",
                    "ldr q1, [{pn}, #256]\n", "ldp q2, q3, [{nth}, #64]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t11}, {t11}, {b0}\n", "adcs {t12}, {t12}, {b1}\n",
                    "stp q2, q3, [{nth}, #64]\n",

                    "ldp {b0}, {b1}, [{ps}, #96]\n",
                    "ldr q1, [{pn}, #272]\n", "ldp q2, q3, [{nth}, #96]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t13}, {t13}, {b0}\n", "adcs {t14}, {t14}, {b1}\n",
                    "stp q2, q3, [{nth}, #96]\n",

                    "ldp {b0}, {b1}, [{ps}, #112]\n",
                    "ldr q1, [{pn}, #288]\n", "ldr q2, [{nth}, #128]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n",
                    "adcs {t15}, {t15}, {b0}\n", "adcs {thi}, {thi}, {b1}\n",
                    "adc {thi2}, xzr, xzr\n",
                    "str q2, [{nth}, #128]\n",

                    // Compute BOTH scalar m and NEON m in parallel!
                    "ldr {b0}, [{args}, #56]\n",
                    "ldr {pn}, [{args}, #96]\n",
                    "mul {ai}, {t0}, {b0}\n",
                    "ldp d1, d2, [{pn}]\n",
                    "ldr {ps}, [{args}, #32]\n",
                    "xtn v0.2s, v4.2d\n",
                    "ldr {pn}, [{args}, #80]\n",
                    "mul v0.2s, v0.2s, v1.2s\n",
                    "and v0.8b, v0.8b, v2.8b\n",
                    "dup v0.2d, v0.d[0]\n",

                    // === INTERLEAVED REDUCE PASS 1 (16 scalar mul + 16 NEON reduce: v4..v19) ===
                    "ldp {b0}, {b1}, [{ps}, #0]\n",
                    "ldp q1, q2, [{pn}, #0]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v4.2d, v0.2s, v1.2s\n", "ushr v3.2d, v4.2d, #28\n",
                    "cmn {t0}, {b0}\n", "adcs {t1}, {t1}, {b1}\n",
                    "umlal2 v5.2d, v0.4s, v1.4s\n", "add v4.2d, v5.2d, v3.2d\n",

                    "ldp {b0}, {b1}, [{ps}, #16]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v6.2d, v0.2s, v2.2s\n", "mov v5.16b, v6.16b\n",
                    "adcs {t2}, {t2}, {b0}\n", "adcs {t3}, {t3}, {b1}\n",
                    "umlal2 v7.2d, v0.4s, v2.4s\n", "mov v6.16b, v7.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #32]\n",
                    "ldp q1, q2, [{pn}, #32]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v8.2d, v0.2s, v1.2s\n", "mov v7.16b, v8.16b\n",
                    "adcs {t4}, {t4}, {b0}\n", "adcs {t5}, {t5}, {b1}\n",
                    "umlal2 v9.2d, v0.4s, v1.4s\n", "mov v8.16b, v9.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #48]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v10.2d, v0.2s, v2.2s\n", "mov v9.16b, v10.16b\n",
                    "adcs {t6}, {t6}, {b0}\n", "adcs {t7}, {t7}, {b1}\n",
                    "umlal2 v11.2d, v0.4s, v2.4s\n", "mov v10.16b, v11.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #64]\n",
                    "ldp q1, q2, [{pn}, #64]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v12.2d, v0.2s, v1.2s\n", "mov v11.16b, v12.16b\n",
                    "adcs {t8}, {t8}, {b0}\n", "adcs {t9}, {t9}, {b1}\n",
                    "umlal2 v13.2d, v0.4s, v1.4s\n", "mov v12.16b, v13.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #80]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v14.2d, v0.2s, v2.2s\n", "mov v13.16b, v14.16b\n",
                    "adcs {t10}, {t10}, {b0}\n", "adcs {t11}, {t11}, {b1}\n",
                    "umlal2 v15.2d, v0.4s, v2.4s\n", "mov v14.16b, v15.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #96]\n",
                    "ldp q1, q2, [{pn}, #96]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v16.2d, v0.2s, v1.2s\n", "mov v15.16b, v16.16b\n",
                    "adcs {t12}, {t12}, {b0}\n", "adcs {t13}, {t13}, {b1}\n",
                    "umlal2 v17.2d, v0.4s, v1.4s\n", "mov v16.16b, v17.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #112]\n",
                    "mul {b0}, {ai}, {b0}\n", "mul {b1}, {ai}, {b1}\n",
                    "umlal v18.2d, v0.2s, v2.2s\n", "mov v17.16b, v18.16b\n",
                    "adcs {t14}, {t14}, {b0}\n", "adcs {t15}, {t15}, {b1}\n",
                    "umlal2 v19.2d, v0.4s, v2.4s\n", "mov v18.16b, v19.16b\n",
                    "adcs {thi}, {thi}, xzr\n", "adc {thi2}, {thi2}, xzr\n",

                    // === INTERLEAVED REDUCE PASS 2 (16 scalar umulh + 21 NEON reduce: v20..v31 + stack) ===
                    "ldp {b0}, {b1}, [{ps}, #0]\n",
                    "ldp q1, q2, [{pn}, #128]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v20.2d, v0.2s, v1.2s\n", "mov v19.16b, v20.16b\n",
                    "adds {t0}, {t1}, {b0}\n", "adcs {t1}, {t2}, {b1}\n",
                    "umlal2 v21.2d, v0.4s, v1.4s\n", "mov v20.16b, v21.16b\n",
                    "umlal v22.2d, v0.2s, v2.2s\n", "mov v21.16b, v22.16b\n",
                    "umlal2 v23.2d, v0.4s, v2.4s\n", "mov v22.16b, v23.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #16]\n",
                    "ldp q1, q2, [{pn}, #160]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v24.2d, v0.2s, v1.2s\n", "mov v23.16b, v24.16b\n",
                    "adcs {t2}, {t3}, {b0}\n", "adcs {t3}, {t4}, {b1}\n",
                    "umlal2 v25.2d, v0.4s, v1.4s\n", "mov v24.16b, v25.16b\n",
                    "umlal v26.2d, v0.2s, v2.2s\n", "mov v25.16b, v26.16b\n",
                    "umlal2 v27.2d, v0.4s, v2.4s\n", "mov v26.16b, v27.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #32]\n",
                    "ldp q1, q2, [{pn}, #192]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v28.2d, v0.2s, v1.2s\n", "mov v27.16b, v28.16b\n",
                    "adcs {t4}, {t5}, {b0}\n", "adcs {t5}, {t6}, {b1}\n",
                    "umlal2 v29.2d, v0.4s, v1.4s\n", "mov v28.16b, v29.16b\n",
                    "umlal v30.2d, v0.2s, v2.2s\n", "mov v29.16b, v30.16b\n",
                    "umlal2 v31.2d, v0.4s, v2.4s\n", "mov v30.16b, v31.16b\n",

                    "ldp {b0}, {b1}, [{ps}, #48]\n",
                    "ldr q1, [{pn}, #224]\n", "ldp q31, q3, [{nth}, #0]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v31.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t6}, {t7}, {b0}\n", "adcs {t7}, {t8}, {b1}\n",
                    "str q3, [{nth}, #0]\n",

                    "ldp {b0}, {b1}, [{ps}, #64]\n",
                    "ldr q1, [{pn}, #240]\n", "ldp q2, q3, [{nth}, #32]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t8}, {t9}, {b0}\n", "adcs {t9}, {t10}, {b1}\n",
                    "stp q2, q3, [{nth}, #16]\n",

                    "ldp {b0}, {b1}, [{ps}, #80]\n",
                    "ldr q1, [{pn}, #256]\n", "ldp q2, q3, [{nth}, #64]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t10}, {t11}, {b0}\n", "adcs {t11}, {t12}, {b1}\n",
                    "stp q2, q3, [{nth}, #48]\n",

                    "ldp {b0}, {b1}, [{ps}, #96]\n",
                    "ldr q1, [{pn}, #272]\n", "ldp q2, q3, [{nth}, #96]\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n", "umlal2 v3.2d, v0.4s, v1.4s\n",
                    "adcs {t12}, {t13}, {b0}\n", "adcs {t13}, {t14}, {b1}\n",
                    "stp q2, q3, [{nth}, #80]\n",

                    "ldp {b0}, {b1}, [{ps}, #112]\n",
                    "ldr q1, [{pn}, #288]\n", "ldr q2, [{nth}, #128]\n", "movi v3.2d, #0\n",
                    "umulh {b0}, {ai}, {b0}\n", "umulh {b1}, {ai}, {b1}\n",
                    "umlal v2.2d, v0.2s, v1.2s\n",
                    "adcs {t14}, {t15}, {b0}\n", "adcs {t15}, {thi}, {b1}\n",
                    "adc {thi}, {thi2}, xzr\n",
                    "stp q2, q3, [{nth}, #112]\n",

                    // Decrement loop counter in args[#104]
                    "ldr {b0}, [{args}, #104]\n",
                    "sub {b0}, {b0}, #1\n",
                    "str {b0}, [{args}, #104]\n",
                    "cbnz {b0}, ", $lbl, "b\n",

                    // Store scalar result & t_hi
                    "ldr {ps}, [{args}, #", $out_off, "]\n",
                    "str {thi}, [{args}, #", $thi_off, "]\n",
                    "stp {t0}, {t1}, [{ps}, #0]\n",   "stp {t2}, {t3}, [{ps}, #16]\n",
                    "stp {t4}, {t5}, [{ps}, #32]\n",  "stp {t6}, {t7}, [{ps}, #48]\n",
                    "stp {t8}, {t9}, [{ps}, #64]\n",  "stp {t10}, {t11}, [{ps}, #80]\n",
                    "stp {t12}, {t13}, [{ps}, #96]\n", "stp {t14}, {t15}, [{ps}, #112]\n",
                )
            };
        }

        let nth_ptr = hargs.nth;
        asm!(
            // Zero NEON accumulators v4..v31
            "movi v4.2d, #0",  "movi v5.2d, #0",  "movi v6.2d, #0",  "movi v7.2d, #0",
            "movi v8.2d, #0",  "movi v9.2d, #0",  "movi v10.2d, #0", "movi v11.2d, #0",
            "movi v12.2d, #0", "movi v13.2d, #0", "movi v14.2d, #0", "movi v15.2d, #0",
            "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
            "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
            "movi v24.2d, #0", "movi v25.2d, #0", "movi v26.2d, #0", "movi v27.2d, #0",
            "movi v28.2d, #0", "movi v29.2d, #0", "movi v30.2d, #0", "movi v31.2d, #0",

            // Half 1: Scalar walk 0 (16 rows) interleaved with NEON rows 0..16
            fused_half_body!("0", "8", "40", "112", "2"),

            // Half 2: Scalar walk 1 (16 rows) interleaved with NEON rows 16..32
            fused_half_body!("16", "24", "48", "120", "3"),

            // Tail: remaining 5 NEON rows (32..37)
            "ldr {ps}, [{args}, #64]", // na ptr
            "ldr {pn}, [{args}, #72]", // nb ptr
            "ldr {b1}, [{args}, #80]", // np ptr
            "ldr {ai}, [{args}, #96]", // npm ptr
            "mov {b0}, #5",

            "4:",
            "ldr d0, [{ps}], #8",
            "dup v0.2d, v0.d[0]",

            "ldp q1, q2, [{pn}, #0]",
            "umlal  v4.2d, v0.2s, v1.2s",  "umlal2 v5.2d, v0.4s, v1.4s",
            "umlal  v6.2d, v0.2s, v2.2s",  "umlal2 v7.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #32]",
            "umlal  v8.2d, v0.2s, v1.2s",  "umlal2 v9.2d, v0.4s, v1.4s",
            "umlal  v10.2d, v0.2s, v2.2s", "umlal2 v11.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #64]",
            "umlal  v12.2d, v0.2s, v1.2s", "umlal2 v13.2d, v0.4s, v1.4s",
            "umlal  v14.2d, v0.2s, v2.2s", "umlal2 v15.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #96]",
            "umlal  v16.2d, v0.2s, v1.2s", "umlal2 v17.2d, v0.4s, v1.4s",
            "umlal  v18.2d, v0.2s, v2.2s", "umlal2 v19.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #128]",
            "umlal  v20.2d, v0.2s, v1.2s", "umlal2 v21.2d, v0.4s, v1.4s",
            "umlal  v22.2d, v0.2s, v2.2s", "umlal2 v23.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #160]",
            "umlal  v24.2d, v0.2s, v1.2s", "umlal2 v25.2d, v0.4s, v1.4s",
            "umlal  v26.2d, v0.2s, v2.2s", "umlal2 v27.2d, v0.4s, v2.4s",
            "ldp q1, q2, [{pn}, #192]",
            "umlal  v28.2d, v0.2s, v1.2s", "umlal2 v29.2d, v0.4s, v1.4s",
            "umlal  v30.2d, v0.2s, v2.2s", "umlal2 v31.2d, v0.4s, v2.4s",

            "ldr q1, [{pn}, #224]", "ldp q2, q3, [{nth}, #0]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #0]",
            "ldr q1, [{pn}, #240]", "ldp q2, q3, [{nth}, #32]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #32]",
            "ldr q1, [{pn}, #256]", "ldp q2, q3, [{nth}, #64]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #64]",
            "ldr q1, [{pn}, #272]", "ldp q2, q3, [{nth}, #96]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #96]",
            "ldr q1, [{pn}, #288]", "ldr q2, [{nth}, #128]",
            "umlal v2.2d, v0.2s, v1.2s", "str q2, [{nth}, #128]",

            "ldp d1, d2, [{ai}]",
            "xtn v0.2s, v4.2d", "mul v0.2s, v0.2s, v1.2s", "and v0.8b, v0.8b, v2.8b", "dup v0.2d, v0.d[0]",

            "ldp q1, q2, [{b1}, #0]",
            "umlal v4.2d, v0.2s, v1.2s", "ushr v3.2d, v4.2d, #28",
            "umlal2 v5.2d, v0.4s, v1.4s", "add v4.2d, v5.2d, v3.2d",
            "umlal v6.2d, v0.2s, v2.2s", "mov v5.16b, v6.16b",
            "umlal2 v7.2d, v0.4s, v2.4s", "mov v6.16b, v7.16b",
            "ldp q1, q2, [{b1}, #32]",
            "umlal v8.2d, v0.2s, v1.2s",  "mov v7.16b, v8.16b",
            "umlal2 v9.2d, v0.4s, v1.4s", "mov v8.16b, v9.16b",
            "umlal v10.2d, v0.2s, v2.2s", "mov v9.16b, v10.16b",
            "umlal2 v11.2d, v0.4s, v2.4s", "mov v10.16b, v11.16b",
            "ldp q1, q2, [{b1}, #64]",
            "umlal v12.2d, v0.2s, v1.2s", "mov v11.16b, v12.16b",
            "umlal2 v13.2d, v0.4s, v1.4s", "mov v12.16b, v13.16b",
            "umlal v14.2d, v0.2s, v2.2s", "mov v13.16b, v14.16b",
            "umlal2 v15.2d, v0.4s, v2.4s", "mov v14.16b, v15.16b",
            "ldp q1, q2, [{b1}, #96]",
            "umlal v16.2d, v0.2s, v1.2s", "mov v15.16b, v16.16b",
            "umlal2 v17.2d, v0.4s, v1.4s", "mov v16.16b, v17.16b",
            "umlal v18.2d, v0.2s, v2.2s", "mov v17.16b, v18.16b",
            "umlal2 v19.2d, v0.4s, v2.4s", "mov v18.16b, v19.16b",
            "ldp q1, q2, [{b1}, #128]",
            "umlal v20.2d, v0.2s, v1.2s", "mov v19.16b, v20.16b",
            "umlal2 v21.2d, v0.4s, v1.4s", "mov v20.16b, v21.16b",
            "umlal v22.2d, v0.2s, v2.2s", "mov v21.16b, v22.16b",
            "umlal2 v23.2d, v0.4s, v2.4s", "mov v22.16b, v23.16b",
            "ldp q1, q2, [{b1}, #160]",
            "umlal v24.2d, v0.2s, v1.2s", "mov v23.16b, v24.16b",
            "umlal2 v25.2d, v0.4s, v1.4s", "mov v24.16b, v25.16b",
            "umlal v26.2d, v0.2s, v2.2s", "mov v25.16b, v26.16b",
            "umlal2 v27.2d, v0.4s, v2.4s", "mov v26.16b, v27.16b",
            "ldp q1, q2, [{b1}, #192]",
            "umlal v28.2d, v0.2s, v1.2s", "mov v27.16b, v28.16b",
            "umlal2 v29.2d, v0.4s, v1.4s", "mov v28.16b, v29.16b",
            "umlal v30.2d, v0.2s, v2.2s", "mov v29.16b, v30.16b",
            "umlal2 v31.2d, v0.4s, v2.4s", "mov v30.16b, v31.16b",

            "ldr q1, [{b1}, #224]", "ldp q31, q3, [{nth}, #0]",
            "umlal v31.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "str q3, [{nth}, #0]",
            "ldr q1, [{b1}, #240]", "ldp q2, q3, [{nth}, #32]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #16]",
            "ldr q1, [{b1}, #256]", "ldp q2, q3, [{nth}, #64]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #48]",
            "ldr q1, [{b1}, #272]", "ldp q2, q3, [{nth}, #96]",
            "umlal v2.2d, v0.2s, v1.2s", "umlal2 v3.2d, v0.4s, v1.4s", "stp q2, q3, [{nth}, #80]",
            "ldr q1, [{b1}, #288]", "ldr q2, [{nth}, #128]", "movi v3.2d, #0",
            "umlal v2.2d, v0.2s, v1.2s", "stp q2, q3, [{nth}, #112]",

            "sub {b0}, {b0}, #1",
            "cbnz {b0}, 4b",

            // Store v4..v31 into nt_all[0..28]
            "sub {nth}, {nth}, #448",
            "stp q4, q5, [{nth}, #0]",     "stp q6, q7, [{nth}, #32]",
            "stp q8, q9, [{nth}, #64]",    "stp q10, q11, [{nth}, #96]",
            "stp q12, q13, [{nth}, #128]", "stp q14, q15, [{nth}, #160]",
            "stp q16, q17, [{nth}, #192]", "stp q18, q19, [{nth}, #224]",
            "stp q20, q21, [{nth}, #256]", "stp q22, q23, [{nth}, #288]",
            "stp q24, q25, [{nth}, #320]", "stp q26, q27, [{nth}, #352]",
            "stp q28, q29, [{nth}, #384]", "stp q30, q31, [{nth}, #416]",

            args = in(reg) &mut hargs as *mut HybridArgs,
            nth = inout(reg) nth_ptr => _,
            ps = out(reg) _,
            pn = out(reg) _,
            thi = out(reg) _,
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

        sthi0 = hargs.sthi0;
        sthi1 = hargs.sthi1;

        #[inline(always)]
        fn finalize_s(out: &[u64; 16], t_hi: u64, p: &[u64; 16]) -> Uint<16> {
            let (diff, borrow) = sub_raw(out, p);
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

        let p = &sctx.base.p.limbs;
        let sr0 = finalize_s(&sout0, sthi0, p);
        let sr1 = finalize_s(&sout1, sthi1, p);
        let nres = nctx.finalize_neon(&nt_all.0);
        (sr0, sr1, nres)
    }
}
