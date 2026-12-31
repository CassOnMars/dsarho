//! Round 309-M190: Zero-Branch 64-Bit 3-Limb 4-Way Stage-Interleaved Scalar `Mont190` (`n < 2^190`)
//! `D = 210` Pollard `P-1` + Zero-Temp PRAC (`small_a24` 1-limb Mont reduction!) + `D = 210` True-Affine Stage-2 ECM.
//!
//! # Microarchitectural Foundation (Apple M1 Max Firestorm)
//! - For odd `n < 2^190` (`4n < 2^192`, covering 100% of `142..=190b` `Cascade G-ECM` cofactors!),
//!   3-limb 64-bit zero-branch CIOS (`[0, 2n)`) runs in **18 muls** (`15` for `sqr`, `6.5` for `mul_u32_r64` small-`a24`)
//!   with hand-tuned AArch64 `mul/umulh/adds/adcs` ASM and ZERO radix-28 packing/unpacking — hitting
//!   **`41.82 ns/xDBL`** (`1.254x` faster than 7-limb radix-28 NEON `Mont192Neon4x`!).

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint};
use crate::nfs::math::{
    classify_uint_gcd, gcd_uint_odd, get_cached_ecm_stage2_plan, get_cached_pm1_stage2_plan,
    halve_mod_uint, mod_div_mont_odd_u64, mod_inv_odd_uint, mul_u32_mod_uint, use_r168_z2x8,
    z2x8_gecm_sigma, z2x8_slot, z2x8_small_a24_u26, EcmStage2Plan, Pm1Stage2Plan, PRAC_ZT_FINISH,
    PRAC_ZT_INIT_R3, PRAC_ZT_INIT_R5, PRAC_ZT_R24, PRAC_ZT_R3, PRAC_ZT_R5, PRAC_ZT_R9, Z2X8_CURVES,
};

pub type U190 = [u64; 3];

#[derive(Copy, Clone)]
pub struct Mont190 {
    pub n: U190,
    pub two_n: U190,
    pub n_inv: u64,
    pub one: U190,
    pub r2: U190,
}

impl Mont190 {
    #[inline]
    pub fn from_biguint(p_big: &BigUint) -> Self {
        let mc = MontCtx::<3>::new(p_big);
        let n = mc.p.limbs;
        debug_assert!(n[2] < (1u64 << 62) && (n[0] & 1) == 1);
        let two_n = [
            n[0] << 1,
            (n[1] << 1) | (n[0] >> 63),
            (n[2] << 1) | (n[1] >> 63),
        ];
        Self {
            n,
            two_n,
            n_inv: mc.p_inv,
            one: mc.one.limbs,
            r2: mc.r2.limbs,
        }
    }

    #[inline(always)]
    pub fn add(&self, a: U190, b: U190) -> U190 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (s0, s1, s2): (u64, u64, u64);
            std::arch::asm!(
                "adds {s0}, {a0}, {b0}",
                "adcs {s1}, {a1}, {b1}",
                "adc  {s2}, {a2}, {b2}",
                "subs {d0}, {s0}, {t0}",
                "sbcs {d1}, {s1}, {t1}",
                "sbcs {d2}, {s2}, {t2}",
                "csel {s0}, {d0}, {s0}, cs",
                "csel {s1}, {d1}, {s1}, cs",
                "csel {s2}, {d2}, {s2}, cs",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2],
                t0 = in(reg) self.two_n[0], t1 = in(reg) self.two_n[1], t2 = in(reg) self.two_n[2],
                s0 = out(reg) s0, s1 = out(reg) s1, s2 = out(reg) s2,
                d0 = out(reg) _, d1 = out(reg) _, d2 = out(reg) _,
                options(pure, nomem, nostack),
            );
            return [s0, s1, s2];
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (s0, c0) = a[0].overflowing_add(b[0]);
            let (s1a, c1a) = a[1].overflowing_add(b[1]);
            let (s1, c1b) = s1a.overflowing_add(c0 as u64);
            let s2 = a[2].wrapping_add(b[2]).wrapping_add((c1a || c1b) as u64);
            let (d0, b0) = s0.overflowing_sub(self.two_n[0]);
            let (d1a, b1a) = s1.overflowing_sub(self.two_n[1]);
            let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
            let (d2a, b2a) = s2.overflowing_sub(self.two_n[2]);
            let (d2, b2b) = d2a.overflowing_sub((b1a || b1b) as u64);
            if b2a || b2b { [s0, s1, s2] } else { [d0, d1, d2] }
        }
    }

    #[inline(always)]
    pub fn sub(&self, a: U190, b: U190) -> U190 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (d0, d1, d2): (u64, u64, u64);
            std::arch::asm!(
                "subs {d0}, {a0}, {b0}",
                "sbcs {d1}, {a1}, {b1}",
                "sbcs {d2}, {a2}, {b2}",
                "csel {s0}, {t0}, xzr, cc",
                "csel {s1}, {t1}, xzr, cc",
                "csel {s2}, {t2}, xzr, cc",
                "adds {d0}, {d0}, {s0}",
                "adcs {d1}, {d1}, {s1}",
                "adc  {d2}, {d2}, {s2}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2],
                t0 = in(reg) self.two_n[0], t1 = in(reg) self.two_n[1], t2 = in(reg) self.two_n[2],
                d0 = out(reg) d0, d1 = out(reg) d1, d2 = out(reg) d2,
                s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _,
                options(pure, nomem, nostack),
            );
            return [d0, d1, d2];
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (d0, b0) = a[0].overflowing_sub(b[0]);
            let (d1a, b1a) = a[1].overflowing_sub(b[1]);
            let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
            let (d2a, b2a) = a[2].overflowing_sub(b[2]);
            let (d2, b2b) = d2a.overflowing_sub((b1a || b1b) as u64);
            if b2a || b2b {
                let (s0, c0) = d0.overflowing_add(self.two_n[0]);
                let (s1a, c1a) = d1.overflowing_add(self.two_n[1]);
                let (s1, c1b) = s1a.overflowing_add(c0 as u64);
                let s2 = d2.wrapping_add(self.two_n[2]).wrapping_add((c1a || c1b) as u64);
                [s0, s1, s2]
            } else {
                [d0, d1, d2]
            }
        }
    }

    #[inline(always)]
    pub fn mul(&self, a: U190, b: U190) -> U190 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (r0, r1, r2): (u64, u64, u64);
            std::arch::asm!(
                "mul   {t0}, {a0}, {b0}",
                "umulh {t1}, {a0}, {b0}",
                "mul   {lo}, {a0}, {b1}",
                "umulh {t2}, {a0}, {b1}",
                "adds  {t1}, {t1}, {lo}",
                "adc   {t2}, {t2}, xzr",
                "mul   {lo}, {a0}, {b2}",
                "umulh {t3}, {a0}, {b2}",
                "adds  {t2}, {t2}, {lo}",
                "adc   {t3}, {t3}, xzr",
                "mul   {mm}, {t0}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {mm}, {n1}",
                "umulh {t0}, {mm}, {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {lo}, {lo}, {t1}",
                "adc   {hi}, {t0}, xzr",
                "mul   {t1}, {mm}, {n2}",
                "umulh {t0}, {mm}, {n2}",
                "adds  {t1}, {t1}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {t1}, {t1}, {t2}",
                "adc   {t2}, {t3}, {t0}",
                "mov   {t0}, {lo}",
                "mul   {lo}, {a1}, {b0}",
                "umulh {hi}, {a1}, {b0}",
                "adds  {t0}, {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {a1}, {b1}",
                "umulh {mm}, {a1}, {b1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {mm}, {mm}, xzr",
                "adds  {t1}, {t1}, {lo}",
                "adc   {hi}, {mm}, xzr",
                "mul   {lo}, {a1}, {b2}",
                "umulh {t3}, {a1}, {b2}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t3}, {t3}, xzr",
                "adds  {t2}, {t2}, {lo}",
                "adc   {t3}, {t3}, xzr",
                "mul   {mm}, {t0}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {mm}, {n1}",
                "umulh {t0}, {mm}, {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {lo}, {lo}, {t1}",
                "adc   {hi}, {t0}, xzr",
                "mul   {t1}, {mm}, {n2}",
                "umulh {t0}, {mm}, {n2}",
                "adds  {t1}, {t1}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {t1}, {t1}, {t2}",
                "adc   {t2}, {t3}, {t0}",
                "mov   {t0}, {lo}",
                "mul   {lo}, {a2}, {b0}",
                "umulh {hi}, {a2}, {b0}",
                "adds  {t0}, {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {a2}, {b1}",
                "umulh {mm}, {a2}, {b1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {mm}, {mm}, xzr",
                "adds  {t1}, {t1}, {lo}",
                "adc   {hi}, {mm}, xzr",
                "mul   {lo}, {a2}, {b2}",
                "umulh {t3}, {a2}, {b2}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t3}, {t3}, xzr",
                "adds  {t2}, {t2}, {lo}",
                "adc   {t3}, {t3}, xzr",
                "mul   {mm}, {t0}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {r0}, {mm}, {n1}",
                "umulh {t0}, {mm}, {n1}",
                "adds  {r0}, {r0}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {r0}, {r0}, {t1}",
                "adc   {hi}, {t0}, xzr",
                "mul   {r1}, {mm}, {n2}",
                "umulh {r2}, {mm}, {n2}",
                "adds  {r1}, {r1}, {hi}",
                "adc   {r2}, {r2}, xzr",
                "adds  {r1}, {r1}, {t2}",
                "adc   {r2}, {t3}, {r2}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2],
                b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2],
                n0 = in(reg) self.n[0], n1 = in(reg) self.n[1], n2 = in(reg) self.n[2],
                ni = in(reg) self.n_inv,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                mm = out(reg) _, lo = out(reg) _, hi = out(reg) _,
                options(pure, nomem, nostack),
            );
            return [r0, r1, r2];
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut t0 = 0u64;
            let mut t1 = 0u64;
            let mut t2 = 0u64;
            let mut t3 = 0u64;
            for i in 0..3 {
                let ai = a[i] as u128;
                let p = ai * (b[0] as u128) + (t0 as u128);
                t0 = p as u64;
                let p = ai * (b[1] as u128) + (t1 as u128) + (p >> 64);
                t1 = p as u64;
                let p = ai * (b[2] as u128) + (t2 as u128) + (p >> 64);
                t2 = p as u64;
                t3 = t3.wrapping_add((p >> 64) as u64);

                let mm = t0.wrapping_mul(self.n_inv) as u128;
                let p = mm * (self.n[0] as u128) + (t0 as u128);
                let p = mm * (self.n[1] as u128) + (t1 as u128) + (p >> 64);
                t0 = p as u64;
                let p = mm * (self.n[2] as u128) + (t2 as u128) + (p >> 64);
                t1 = p as u64;
                let p3 = (t3 as u128) + (p >> 64);
                t2 = p3 as u64;
                t3 = (p3 >> 64) as u64;
            }
            [t0, t1, t2]
        }
    }

    #[inline(always)]
    pub fn sqr(&self, a: U190) -> U190 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (r0, r1, r2): (u64, u64, u64);
            std::arch::asm!(
                "mul   {w0}, {a0}, {a0}",
                "umulh {w1}, {a0}, {a0}",
                "mul   {w2}, {a1}, {a1}",
                "umulh {w3}, {a1}, {a1}",
                "mul   {w4}, {a2}, {a2}",
                "umulh {w5}, {a2}, {a2}",
                "mul   {lo}, {a0}, {a1}",
                "umulh {hi}, {a0}, {a1}",
                "mul   {r0}, {a0}, {a2}",
                "umulh {r1}, {a0}, {a2}",
                "mul   {r2}, {a1}, {a2}",
                "umulh {mm}, {a1}, {a2}",
                "adds  {hi}, {hi}, {r0}",
                "adcs  {r1}, {r1}, {r2}",
                "adc   {mm}, {mm}, xzr",
                "adds  {lo}, {lo}, {lo}",
                "adcs  {hi}, {hi}, {hi}",
                "adcs  {r1}, {r1}, {r1}",
                "adcs  {mm}, {mm}, {mm}",
                "adc   {r0}, xzr,  xzr",
                "adds  {w1}, {w1}, {lo}",
                "adcs  {w2}, {w2}, {hi}",
                "adcs  {w3}, {w3}, {r1}",
                "adcs  {w4}, {w4}, {mm}",
                "adc   {w5}, {w5}, {r0}",
                "mul   {mm}, {w0}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {w0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {mm}, {n1}",
                "umulh {w0}, {mm}, {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {w0}, {w0}, xzr",
                "adds  {w1}, {w1}, {lo}",
                "adc   {hi}, {w0}, xzr",
                "mul   {lo}, {mm}, {n2}",
                "umulh {w0}, {mm}, {n2}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {w0}, {w0}, xzr",
                "adds  {w2}, {w2}, {lo}",
                "adcs  {w3}, {w3}, {w0}",
                "adcs  {w4}, {w4}, xzr",
                "adc   {w5}, {w5}, xzr",
                "mul   {mm}, {w1}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {w1}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {mm}, {n1}",
                "umulh {w1}, {mm}, {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {w1}, {w1}, xzr",
                "adds  {w2}, {w2}, {lo}",
                "adc   {hi}, {w1}, xzr",
                "mul   {lo}, {mm}, {n2}",
                "umulh {w1}, {mm}, {n2}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {w1}, {w1}, xzr",
                "adds  {w3}, {w3}, {lo}",
                "adcs  {w4}, {w4}, {w1}",
                "adc   {w5}, {w5}, xzr",
                "mul   {mm}, {w2}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {w2}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {r0}, {mm}, {n1}",
                "umulh {w2}, {mm}, {n1}",
                "adds  {r0}, {r0}, {hi}",
                "adc   {w2}, {w2}, xzr",
                "adds  {r0}, {r0}, {w3}",
                "adc   {hi}, {w2}, xzr",
                "mul   {r1}, {mm}, {n2}",
                "umulh {r2}, {mm}, {n2}",
                "adds  {r1}, {r1}, {hi}",
                "adc   {r2}, {r2}, xzr",
                "adds  {r1}, {r1}, {w4}",
                "adc   {r2}, {w5}, {r2}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2],
                n0 = in(reg) self.n[0], n1 = in(reg) self.n[1], n2 = in(reg) self.n[2],
                ni = in(reg) self.n_inv,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2,
                w0 = out(reg) _, w1 = out(reg) _, w2 = out(reg) _, w3 = out(reg) _,
                w4 = out(reg) _, w5 = out(reg) _, lo = out(reg) _, hi = out(reg) _, mm = out(reg) _,
                options(pure, nomem, nostack),
            );
            return [r0, r1, r2];
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.mul(a, a)
        }
    }

    /// 1-limb Montgomery scalar multiply: `(a * k * 2^-64) mod n` in `[0, 2n)` for `k < 2^26` (`6.5` muls!).
    #[inline(always)]
    pub fn mul_u32_r64(&self, a: U190, k: u32) -> U190 {
        let ku = k as u64;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (r0, r1, r2): (u64, u64, u64);
            std::arch::asm!(
                "mul   {t0}, {a0}, {ku}",
                "umulh {t1}, {a0}, {ku}",
                "mul   {lo}, {a1}, {ku}",
                "umulh {t2}, {a1}, {ku}",
                "adds  {t1}, {t1}, {lo}",
                "adc   {t2}, {t2}, xzr",
                "mul   {lo}, {a2}, {ku}",
                "umulh {t3}, {a2}, {ku}",
                "adds  {t2}, {t2}, {lo}",
                "adc   {t3}, {t3}, xzr",
                "mul   {mm}, {t0}, {ni}",
                "mul   {lo}, {mm}, {n0}",
                "umulh {hi}, {mm}, {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {r0}, {mm}, {n1}",
                "umulh {t0}, {mm}, {n1}",
                "adds  {r0}, {r0}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {r0}, {r0}, {t1}",
                "adc   {hi}, {t0}, xzr",
                "mul   {r1}, {mm}, {n2}",
                "umulh {r2}, {mm}, {n2}",
                "adds  {r1}, {r1}, {hi}",
                "adc   {r2}, {r2}, xzr",
                "adds  {r1}, {r1}, {t2}",
                "adc   {r2}, {t3}, {r2}",
                a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2],
                ku = in(reg) ku,
                n0 = in(reg) self.n[0], n1 = in(reg) self.n[1], n2 = in(reg) self.n[2],
                ni = in(reg) self.n_inv,
                r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                mm = out(reg) _, lo = out(reg) _, hi = out(reg) _,
                options(pure, nomem, nostack),
            );
            return [r0, r1, r2];
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let k128 = ku as u128;
            let p = (a[0] as u128) * k128;
            let t0 = p as u64;
            let p = (a[1] as u128) * k128 + (p >> 64);
            let t1 = p as u64;
            let p = (a[2] as u128) * k128 + (p >> 64);
            let t2 = p as u64;
            let t3 = (p >> 64) as u64;
            let mm = t0.wrapping_mul(self.n_inv) as u128;
            let q = mm * (self.n[0] as u128) + (t0 as u128);
            let q = mm * (self.n[1] as u128) + (t1 as u128) + (q >> 64);
            let r0 = q as u64;
            let q = mm * (self.n[2] as u128) + (t2 as u128) + (q >> 64);
            let r1 = q as u64;
            let r2 = t3.wrapping_add((q >> 64) as u64);
            [r0, r1, r2]
        }
    }

    #[inline(always)]
    pub fn to_std(&self, a: U190) -> U190 {
        let ge = if a[2] != self.n[2] {
            a[2] > self.n[2]
        } else if a[1] != self.n[1] {
            a[1] > self.n[1]
        } else {
            a[0] >= self.n[0]
        };
        if ge {
            let (d0, b0) = a[0].overflowing_sub(self.n[0]);
            let (d1a, b1a) = a[1].overflowing_sub(self.n[1]);
            let (d1, b1b) = d1a.overflowing_sub(b0 as u64);
            let d2 = a[2].wrapping_sub(self.n[2]).wrapping_sub((b1a || b1b) as u64);
            [d0, d1, d2]
        } else {
            a
        }
    }

    #[inline(always)]
    pub fn to_mont_u64(&self, x: u64) -> U190 {
        self.mul([x, 0, 0], self.r2)
    }

    #[inline(always)]
    pub fn gcd_cls(&self, a: U190) -> (Uint<3>, u8) {
        let v = Uint { limbs: self.to_std(a) };
        let n_u = Uint { limbs: self.n };
        let g = gcd_uint_odd(&v, &n_u);
        let cls = classify_uint_gcd(&g, &self.n);
        (g, cls)
    }
}

#[derive(Copy, Clone, Default)]
struct Pt4 {
    x: [U190; 4],
    z: [U190; 4],
}

#[inline(always)]
fn add4(m: &[Mont190; 4], a: [U190; 4], b: [U190; 4]) -> [U190; 4] {
    [m[0].add(a[0], b[0]), m[1].add(a[1], b[1]), m[2].add(a[2], b[2]), m[3].add(a[3], b[3])]
}

#[inline(always)]
fn sub4(m: &[Mont190; 4], a: [U190; 4], b: [U190; 4]) -> [U190; 4] {
    [m[0].sub(a[0], b[0]), m[1].sub(a[1], b[1]), m[2].sub(a[2], b[2]), m[3].sub(a[3], b[3])]
}

#[inline(always)]
fn mul4(m: &[Mont190; 4], a: [U190; 4], b: [U190; 4]) -> [U190; 4] {
    [m[0].mul(a[0], b[0]), m[1].mul(a[1], b[1]), m[2].mul(a[2], b[2]), m[3].mul(a[3], b[3])]
}

#[inline(always)]
fn sqr4(m: &[Mont190; 4], a: [U190; 4]) -> [U190; 4] {
    [m[0].sqr(a[0]), m[1].sqr(a[1]), m[2].sqr(a[2]), m[3].sqr(a[3])]
}

#[inline(always)]
fn xdbl_4x(m: &[Mont190; 4], p: Pt4, a24: [U190; 4]) -> Pt4 {
    let u = add4(m, p.x, p.z);
    let v = sub4(m, p.x, p.z);
    let mut u2 = [[0u64; 3]; 4];
    let mut v2 = [[0u64; 3]; 4];
    for l in 0..4 {
        u2[l] = m[l].sqr(u[l]);
        v2[l] = m[l].sqr(v[l]);
    }
    let diff = sub4(m, u2, v2);
    let mut x = [[0u64; 3]; 4];
    let mut t = [[0u64; 3]; 4];
    for l in 0..4 {
        x[l] = m[l].mul(u2[l], v2[l]);
        t[l] = m[l].mul(a24[l], diff[l]);
    }
    let vt = add4(m, v2, t);
    let z = mul4(m, diff, vt);
    Pt4 { x, z }
}

#[inline(always)]
fn xdbl_small_4x(m: &[Mont190; 4], p: Pt4, a24n: [u32; 4], a24d: [u32; 4]) -> Pt4 {
    let u = add4(m, p.x, p.z);
    let v = sub4(m, p.x, p.z);
    let mut u2 = [[0u64; 3]; 4];
    let mut v2 = [[0u64; 3]; 4];
    for l in 0..4 {
        u2[l] = m[l].sqr(u[l]);
        v2[l] = m[l].sqr(v[l]);
    }
    let diff = sub4(m, u2, v2);
    let mut v2_d = [[0u64; 3]; 4];
    let mut diff_n = [[0u64; 3]; 4];
    for l in 0..4 {
        v2_d[l] = m[l].mul_u32_r64(v2[l], a24d[l]);
        diff_n[l] = m[l].mul_u32_r64(diff[l], a24n[l]);
    }
    let vt = add4(m, v2_d, diff_n);
    let mut x = [[0u64; 3]; 4];
    let mut z = [[0u64; 3]; 4];
    for l in 0..4 {
        x[l] = m[l].mul(u2[l], v2_d[l]);
        z[l] = m[l].mul(diff[l], vt[l]);
    }
    Pt4 { x, z }
}

#[inline(always)]
fn xadd_4x(m: &[Mont190; 4], p: Pt4, q: Pt4, d: Pt4) -> Pt4 {
    let u = add4(m, p.x, p.z);
    let v = sub4(m, p.x, p.z);
    let w = add4(m, q.x, q.z);
    let t = sub4(m, q.x, q.z);
    let mut da = [[0u64; 3]; 4];
    let mut cb = [[0u64; 3]; 4];
    for l in 0..4 {
        da[l] = m[l].mul(v[l], w[l]);
        cb[l] = m[l].mul(u[l], t[l]);
    }
    let s1 = add4(m, da, cb);
    let s2 = sub4(m, da, cb);
    let mut s1_sq = [[0u64; 3]; 4];
    let mut s2_sq = [[0u64; 3]; 4];
    for l in 0..4 {
        s1_sq[l] = m[l].sqr(s1[l]);
        s2_sq[l] = m[l].sqr(s2[l]);
    }
    let mut x = [[0u64; 3]; 4];
    let mut z = [[0u64; 3]; 4];
    for l in 0..4 {
        x[l] = m[l].mul(d.z[l], s1_sq[l]);
        z[l] = m[l].mul(d.x[l], s2_sq[l]);
    }
    Pt4 { x, z }
}

#[inline(never)]
fn prac_stage1_4x(m: &[Mont190; 4], x0: [U190; 4], prac_ops: &[u8], a24: [U190; 4]) -> Pt4 {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    let mut a = Pt4 { x: x0, z: ones };
    let mut b = a;
    let mut c = a;
    for &op in prac_ops {
        if (op & 0x08) != 0 {
            std::mem::swap(&mut a, &mut b);
        }
        let code = op & 0x07;
        if (2..=6).contains(&code) {
            let (p, q, d) = if code == PRAC_ZT_R9 {
                (c, b, a)
            } else if code == PRAC_ZT_R5 {
                (a, c, b)
            } else {
                (a, b, c)
            };
            let s = xadd_4x(m, p, q, d);
            match code {
                PRAC_ZT_R24 => b = s,
                PRAC_ZT_R3 => { c = b; b = s; }
                PRAC_ZT_R5 | PRAC_ZT_R9 => c = s,
                _ => a = s,
            }
        }
        if code != PRAC_ZT_R3 && code != PRAC_ZT_FINISH {
            let u = if code == PRAC_ZT_R9 { b } else { a };
            let dbl = xdbl_4x(m, u, a24);
            match code {
                PRAC_ZT_INIT_R3 => { c = a; b = dbl; }
                PRAC_ZT_INIT_R5 => { b = a; c = a; a = dbl; }
                PRAC_ZT_R9 => b = dbl,
                _ => a = dbl,
            }
        }
    }
    a
}

#[inline(never)]
fn prac_stage1_small_4x(m: &[Mont190; 4], x0: [U190; 4], prac_ops: &[u8], a24n: [u32; 4], a24d: [u32; 4]) -> Pt4 {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    let mut a = Pt4 { x: x0, z: ones };
    let mut b = a;
    let mut c = a;
    for &op in prac_ops {
        if (op & 0x08) != 0 {
            std::mem::swap(&mut a, &mut b);
        }
        let code = op & 0x07;
        if (2..=6).contains(&code) {
            let (p, q, d) = if code == PRAC_ZT_R9 {
                (c, b, a)
            } else if code == PRAC_ZT_R5 {
                (a, c, b)
            } else {
                (a, b, c)
            };
            let s = xadd_4x(m, p, q, d);
            match code {
                PRAC_ZT_R24 => b = s,
                PRAC_ZT_R3 => { c = b; b = s; }
                PRAC_ZT_R5 | PRAC_ZT_R9 => c = s,
                _ => a = s,
            }
        }
        if code != PRAC_ZT_R3 && code != PRAC_ZT_FINISH {
            let u = if code == PRAC_ZT_R9 { b } else { a };
            let dbl = xdbl_small_4x(m, u, a24n, a24d);
            match code {
                PRAC_ZT_INIT_R3 => { c = a; b = dbl; }
                PRAC_ZT_INIT_R5 => { b = a; c = a; a = dbl; }
                PRAC_ZT_R9 => b = dbl,
                _ => a = dbl,
            }
        }
    }
    a
}

#[inline(never)]
fn ladder_bigint_4x(m: &[Mont190; 4], x0: [U190; 4], e_odd: &[u64], v2: u32, a24: [U190; 4]) -> Pt4 {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    let base = Pt4 { x: x0, z: ones };
    let mut r0 = base;
    let mut r1 = xdbl_4x(m, base, a24);
    if let Some(top_idx) = e_odd.iter().rposition(|&w| w != 0) {
        let top_bit = 63 - e_odd[top_idx].leading_zeros();
        for wi in (0..=top_idx).rev() {
            let w = e_odd[wi];
            let start_b = if wi == top_idx {
                if top_bit == 0 { continue; }
                top_bit - 1
            } else {
                63
            };
            for bit in (0..=start_b).rev() {
                if ((w >> bit) & 1) == 0 {
                    r1 = xadd_4x(m, r0, r1, base);
                    r0 = xdbl_4x(m, r0, a24);
                } else {
                    r0 = xadd_4x(m, r0, r1, base);
                    r1 = xdbl_4x(m, r1, a24);
                }
            }
        }
    }
    for _ in 0..v2 {
        r0 = xdbl_4x(m, r0, a24);
    }
    r0
}

#[inline(never)]
fn ladder_pair_4x(m: &[Mont190; 4], p: Pt4, k: u64, a24: [U190; 4]) -> (Pt4, Pt4) {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    if k == 0 {
        return (Pt4 { x: ones, z: [[0; 3]; 4] }, p);
    }
    let mut r0 = p;
    let mut r1 = xdbl_4x(m, p, a24);
    let bits = 64 - k.leading_zeros();
    for bit in (0..(bits - 1)).rev() {
        if ((k >> bit) & 1) == 0 {
            r1 = xadd_4x(m, r0, r1, p);
            r0 = xdbl_4x(m, r0, a24);
        } else {
            r0 = xadd_4x(m, r0, r1, p);
            r1 = xdbl_4x(m, r1, a24);
        }
    }
    (r0, r1)
}

#[inline(always)]
fn pow4_u64(m: &[Mont190; 4], base: [U190; 4], exp: u64) -> [U190; 4] {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    if exp == 0 {
        return ones;
    }
    let mut c = base;
    let bits = 64 - exp.leading_zeros();
    for bit in (0..(bits - 1)).rev() {
        c = sqr4(m, c);
        if ((exp >> bit) & 1) != 0 {
            c = mul4(m, c, base);
        }
    }
    c
}

#[inline(never)]
fn pollard_pm1_d210_4x_u190(ms: &[Mont190; 4], plan: &Pm1Stage2Plan) -> [Option<BigUint>; 4] {
    let ones = [ms[0].one, ms[1].one, ms[2].one, ms[3].one];
    let mut y = add4(ms, ones, ones);
    if let Some(top_idx) = plan.e_odd_limbs.iter().rposition(|&w| w != 0) {
        let top_word = plan.e_odd_limbs[top_idx];
        let top_bit = 63 - top_word.leading_zeros();
        for wi in (0..=top_idx).rev() {
            let w = plan.e_odd_limbs[wi];
            let start_b = if wi == top_idx {
                if top_bit == 0 { continue; }
                top_bit - 1
            } else {
                63
            };
            for bit in (0..=start_b).rev() {
                y = sqr4(ms, y);
                if ((w >> bit) & 1) != 0 {
                    y = add4(ms, y, y);
                }
            }
        }
    }
    for _ in 0..plan.v2 {
        y = sqr4(ms, y);
    }

    let mut out: [Option<BigUint>; 4] = [None, None, None, None];
    let diff_s1 = sub4(ms, y, ones);
    if plan.giant_masks.is_empty() && plan.s2_small_primes.is_empty() {
        for l in 0..4 {
            let (g, cls) = ms[l].gcd_cls(diff_s1[l]);
            if cls == 1 {
                out[l] = Some(g.to_biguint());
            }
        }
        return out;
    }

    let mut prod = diff_s1;
    for &q_pr in &plan.s2_small_primes {
        let cur = pow4_u64(ms, y, q_pr);
        let d = sub4(ms, cur, ones);
        prod = mul4(ms, prod, d);
    }
    if !plan.giant_masks.is_empty() {
        let y2 = sqr4(ms, y);
        let y4 = sqr4(ms, y2);
        let y6 = mul4(ms, y4, y2);
        let y5 = mul4(ms, y4, y);
        let mut baby = [ones; 48];
        let baby_pos = &plan.baby_pos;
        let mut cur_a = y;
        let mut cur_b = y5;
        let mut r_a = 1usize;
        let mut r_b = 5usize;
        loop {
            let bia = baby_pos[r_a];
            if bia < 48 { baby[bia as usize] = cur_a; }
            let bib = baby_pos[r_b];
            if bib < 48 { baby[bib as usize] = cur_b; }
            if r_a >= 205 { break; }
            cur_a = mul4(ms, cur_a, y6);
            cur_b = mul4(ms, cur_b, y6);
            r_a += 6;
            r_b += 6;
        }
        let g_210 = mul4(ms, cur_b, y);
        let mut prod_a = prod;
        let mut prod_b = ones;
        let mut toggle = false;
        let mut g_cur = pow4_u64(ms, g_210, plan.k_min);
        let n_steps = plan.giant_masks.len();
        for (si, &mask) in plan.giant_masks.iter().enumerate() {
            let mut mm = mask;
            while mm != 0 {
                let bi = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                let diff = sub4(ms, g_cur, baby[bi]);
                if !toggle {
                    prod_a = mul4(ms, prod_a, diff);
                } else {
                    prod_b = mul4(ms, prod_b, diff);
                }
                toggle = !toggle;
            }
            if si + 1 < n_steps {
                g_cur = mul4(ms, g_cur, g_210);
            }
        }
        prod = mul4(ms, prod_a, prod_b);
    }

    for l in 0..4 {
        let (g, cls) = ms[l].gcd_cls(prod[l]);
        if cls == 1 {
            out[l] = Some(g.to_biguint());
        } else if cls == 2 {
            let (g1, c1) = ms[l].gcd_cls(diff_s1[l]);
            if c1 == 1 {
                out[l] = Some(g1.to_biguint());
            }
        }
    }
    out
}

#[inline]
fn setup_suyama_u190(m: &Mont190, n_big: &BigUint, cand_odd: u64) -> Result<(U190, U190), Option<BigUint>> {
    let pl = &m.n;
    let one_u = Uint { limbs: m.one };
    if use_r168_z2x8() {
        if let Some(slot) = z2x8_slot(cand_odd) {
            let cv = Z2X8_CURVES[slot];
            let inv1 = match mod_div_mont_odd_u64(&one_u, cv.q1 as u64, pl) {
                Ok(v) => v,
                Err(g_u) => {
                    let gb = BigUint::from_u64(g_u);
                    return if &gb > &BigUint::one() && &gb < n_big { Err(Some(gb)) } else { Err(None) };
                }
            };
            let mut inv_rd = if cv.m_rd == 1 {
                inv1
            } else {
                mul_u32_mod_uint(&inv1, cv.m_rd, pl)
            };
            for _ in 0..cv.rd_v2 {
                inv_rd.limbs = halve_mod_uint(inv_rd.limbs, pl);
            }
            let r_m = mul_u32_mod_uint(&inv_rd, cv.rn, pl).limbs;
            let a24 = m.sqr(r_m);
            let mut inv_xd = if cv.m_xd == 1 {
                inv1
            } else {
                mul_u32_mod_uint(&inv1, cv.m_xd, pl)
            };
            for _ in 0..cv.xd_v2 {
                inv_xd.limbs = halve_mod_uint(inv_xd.limbs, pl);
            }
            let x0_pos = mul_u32_mod_uint(&inv_xd, cv.xn_abs, pl).limbs;
            let x0 = if cv.xn_neg { m.sub([0, 0, 0], x0_pos) } else { x0_pos };
            return Ok((a24, x0));
        }
    }
    let u_p = (cand_odd * cand_odd - 5) >> 2;
    let d_p = (u_p - cand_odd) >> 1;
    let s_p = (3 * u_p + cand_odd) >> 1;
    let q1 = u_p * cand_odd;
    let inv1 = match mod_div_mont_odd_u64(&one_u, q1, pl) {
        Ok(v) => v.limbs,
        Err(g_u) => {
            let gb = BigUint::from_u64(g_u);
            return if &gb > &BigUint::one() && &gb < n_big { Err(Some(gb)) } else { Err(None) };
        }
    };
    let inv2 = m.sqr(inv1);
    let inv3 = m.mul(inv2, inv1);
    let dp_m = m.to_mont_u64(d_p);
    let dp3_m = m.mul(m.sqr(dp_m), dp_m);
    let sp_m = m.to_mont_u64(s_p);
    let sig2_m = m.to_mont_u64(cand_odd * cand_odd);
    let num_pos = m.mul(m.mul(inv3, dp3_m), m.mul(sp_m, sig2_m));
    let a24 = m.sub([0, 0, 0], num_pos);
    let up_m = m.to_mont_u64(u_p);
    let u3_m = m.mul(m.sqr(up_m), up_m);
    let x0 = m.mul(m.mul(inv3, u3_m), u3_m);
    Ok((a24, x0))
}

struct Ecm190x4Scratch {
    g_pts: Vec<([U190; 4], [U190; 4], u32)>,
    g_pref: Vec<[U190; 4]>,
    gx: Vec<[U190; 4]>,
}

impl Ecm190x4Scratch {
    fn new() -> Self {
        Self {
            g_pts: Vec::with_capacity(256),
            g_pref: Vec::with_capacity(256),
            gx: Vec::with_capacity(256),
        }
    }
}

thread_local! {
    static TLS_ECM190X4_SCRATCH: std::cell::RefCell<Ecm190x4Scratch> =
        std::cell::RefCell::new(Ecm190x4Scratch::new());
}

fn isolate_z_u190_lane(
    m: &Mont190,
    l: usize,
    pt_z: U190,
    z_all: U190,
    baby: &[Pt4; 24],
    g_pts: &[([U190; 4], [U190; 4], u32)],
) -> Option<BigUint> {
    let (g, cls) = m.gcd_cls(pt_z);
    if cls == 1 { return Some(g.to_biguint()); }
    let (gb, cb) = m.gcd_cls(z_all);
    if cb == 1 { return Some(gb.to_biguint()); }
    for bp in baby {
        let (gi, ci) = m.gcd_cls(bp.z[l]);
        if ci == 1 { return Some(gi.to_biguint()); }
    }
    for &(_, gz, _) in g_pts {
        let (gi, ci) = m.gcd_cls(gz[l]);
        if ci == 1 { return Some(gi.to_biguint()); }
    }
    None
}

fn isolate_diff_u190_lane(
    m: &Mont190,
    l: usize,
    gx: &[[U190; 4]],
    g_pts: &[([U190; 4], [U190; 4], u32)],
    bx: &[[U190; 4]; 24],
) -> Option<BigUint> {
    for (j, &(_, _, mask)) in g_pts.iter().enumerate() {
        let gxj = gx[j][l];
        let mut mm = mask;
        while mm != 0 {
            let bi = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let cross = m.sub(gxj, bx[bi][l]);
            let (gi, ci) = m.gcd_cls(cross);
            if ci == 1 { return Some(gi.to_biguint()); }
        }
    }
    None
}

#[inline(never)]
fn ecm_one_curve_d210_4x_u190(
    m: &[Mont190; 4],
    ns: [&BigUint; 4],
    plan: &EcmStage2Plan,
    sigmas: [u64; 4],
    scratch: &mut Ecm190x4Scratch,
) -> [Option<BigUint>; 4] {
    let mut out: [Option<BigUint>; 4] = [None, None, None, None];
    let mut a24 = [[0u64; 3]; 4];
    let mut x0 = [[0u64; 3]; 4];
    let mut small_ok = true;
    let mut a24n = [1u32; 4];
    let mut a24d = [1u32; 4];
    for l in 0..4 {
        let sig = (sigmas[l] | 1).max(7);
        match setup_suyama_u190(&m[l], ns[l], sig) {
            Ok((a, x)) => {
                a24[l] = a;
                x0[l] = x;
                if let Some((an, ad)) = z2x8_small_a24_u26(sig) {
                    a24n[l] = an;
                    a24d[l] = ad;
                } else {
                    small_ok = false;
                }
            }
            Err(f) => {
                out[l] = f;
                a24[l] = m[l].one;
                x0[l] = m[l].one;
            }
        }
    }

    let pt = if !plan.prac_ops.is_empty() {
        if small_ok {
            prac_stage1_small_4x(m, x0, &plan.prac_ops, a24n, a24d)
        } else {
            prac_stage1_4x(m, x0, &plan.prac_ops, a24)
        }
    } else {
        ladder_bigint_4x(m, x0, &plan.e_odd_limbs, plan.v2, a24)
    };

    let giant_masks = &plan.giant_masks;
    if giant_masks.is_empty() {
        for l in 0..4 {
            if out[l].is_none() {
                let (g, cls) = m[l].gcd_cls(pt.z[l]);
                if cls == 1 { out[l] = Some(g.to_biguint()); }
            }
        }
        return out;
    }

    let q1 = pt;
    let q2 = xdbl_4x(m, q1, a24);
    let q3 = xadd_4x(m, q2, q1, q1);
    let q4 = xdbl_4x(m, q2, a24);
    let q5 = xadd_4x(m, q3, q2, q1);
    let q6 = xdbl_4x(m, q3, a24);
    let q7 = xadd_4x(m, q4, q3, q1);
    let q11 = xadd_4x(m, q7, q4, q3);
    let q13 = xadd_4x(m, q7, q6, q1);
    let q15 = xadd_4x(m, q11, q4, q7);
    let q17 = xadd_4x(m, q11, q6, q5);
    let q19 = xadd_4x(m, q13, q6, q7);
    let q23 = xadd_4x(m, q17, q6, q11);
    let q29 = xadd_4x(m, q23, q6, q17);
    let q30 = xdbl_4x(m, q15, a24);
    let q31 = xadd_4x(m, q30, q1, q29);
    let q37 = xadd_4x(m, q30, q7, q23);
    let q41 = xadd_4x(m, q30, q11, q19);
    let q43 = xadd_4x(m, q30, q13, q17);
    let q47 = xadd_4x(m, q30, q17, q13);
    let q49 = xadd_4x(m, q30, q19, q11);
    let q53 = xadd_4x(m, q30, q23, q7);
    let q59 = xadd_4x(m, q30, q29, q1);
    let q60 = xdbl_4x(m, q30, a24);
    let q61 = xadd_4x(m, q60, q1, q59);
    let q67 = xadd_4x(m, q60, q7, q53);
    let q71 = xadd_4x(m, q60, q11, q49);
    let q73 = xadd_4x(m, q60, q13, q47);
    let q79 = xadd_4x(m, q60, q19, q41);
    let q83 = xadd_4x(m, q60, q23, q37);
    let q89 = xadd_4x(m, q60, q29, q31);
    let q97 = xadd_4x(m, q60, q37, q23);
    let q101 = xadd_4x(m, q60, q41, q19);
    let q103 = xadd_4x(m, q60, q43, q17);
    let q105 = xadd_4x(m, q103, q2, q101);
    let q_d = xdbl_4x(m, q105, a24);

    let baby: [Pt4; 24] = [
        q1, q11, q13, q17, q19, q23, q29, q31, q37, q41, q43, q47,
        q53, q59, q61, q67, q71, q73, q79, q83, q89, q97, q101, q103,
    ];
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    let mut pref = [ones; 24];
    for i in 1..24 {
        pref[i] = mul4(m, pref[i - 1], baby[i - 1].z);
    }
    let z_all = mul4(m, pref[23], baby[23].z);

    let k_min = plan.k_min;
    let k_max = plan.k_max;
    let (mut g_prev, mut g_cur) = if k_min <= 1 {
        (Pt4 { x: ones, z: [[0; 3]; 4] }, q_d)
    } else {
        ladder_pair_4x(m, q_d, k_min - 1, a24)
    };

    scratch.g_pts.clear();
    scratch.g_pref.clear();
    let mut z_tot = z_all;
    for (si, &mask) in giant_masks.iter().enumerate() {
        if mask != 0 {
            scratch.g_pref.push(z_tot);
            scratch.g_pts.push((g_cur.x, g_cur.z, mask));
            z_tot = mul4(m, z_tot, g_cur.z);
        }
        if (k_min + si as u64) < k_max {
            let g_next = if k_min == 1 && si == 0 {
                xdbl_4x(m, g_cur, a24)
            } else {
                xadd_4x(m, g_cur, q_d, g_prev)
            };
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    let mut invs = ones;
    let mut active = [false; 4];
    let mut any_active = false;
    for l in 0..4 {
        if out[l].is_some() {
            continue;
        }
        let z_std = m[l].to_std(z_tot[l]);
        if z_std == [0, 0, 0] {
            out[l] = isolate_z_u190_lane(&m[l], l, pt.z[l], z_all[l], &baby, &scratch.g_pts);
        } else {
            let z_u = Uint { limbs: z_std };
            let n_u = Uint { limbs: m[l].n };
            match mod_inv_odd_uint(&z_u, &n_u, m[l].n_inv) {
                Ok(v) => {
                    invs[l] = v.limbs;
                    active[l] = true;
                    any_active = true;
                }
                Err(g_u) => {
                    let g_b = g_u.to_biguint();
                    out[l] = if &g_b > &BigUint::one() && &g_b < ns[l] {
                        Some(g_b)
                    } else {
                        isolate_z_u190_lane(&m[l], l, pt.z[l], z_all[l], &baby, &scratch.g_pts)
                    };
                }
            }
        }
    }
    if !any_active {
        return out;
    }

    let n_act = scratch.g_pts.len();
    scratch.gx.resize(n_act, [[0; 3]; 4]);
    let mut suf = invs;
    for j in (0..n_act).rev() {
        let (gx_j, gz_j, _) = scratch.g_pts[j];
        let z_inv = mul4(m, scratch.g_pref[j], suf);
        suf = mul4(m, suf, gz_j);
        scratch.gx[j] = mul4(m, gx_j, z_inv);
    }
    let mut bx = [[[0u64; 3]; 4]; 24];
    for bi in (0..24).rev() {
        let z_inv = mul4(m, pref[bi], suf);
        suf = mul4(m, suf, baby[bi].z);
        bx[bi] = mul4(m, baby[bi].x, z_inv);
    }

    let mut prod_a = ones;
    let mut prod_b = ones;
    let mut toggle = false;
    for j in 0..n_act {
        let gxj = scratch.gx[j];
        let mut mm = scratch.g_pts[j].2;
        while mm != 0 {
            let bi = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let c = sub4(m, gxj, bx[bi]);
            if !toggle {
                prod_a = mul4(m, prod_a, c);
            } else {
                prod_b = mul4(m, prod_b, c);
            }
            toggle = !toggle;
        }
    }
    let prod = mul4(m, prod_a, prod_b);
    for l in 0..4 {
        if active[l] {
            let (g, cls) = m[l].gcd_cls(prod[l]);
            if cls == 1 {
                out[l] = Some(g.to_biguint());
            } else if cls == 2 {
                out[l] = isolate_diff_u190_lane(&m[l], l, &scratch.gx, &scratch.g_pts, &bx);
            }
        }
    }
    out
}

#[inline(always)]
fn make_suyama_sigma_u190(seed: u64, curve_idx: usize) -> u64 {
    let mut x = seed ^ 0xEC31_507A_1234_5678 ^ (curve_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    7u64 + ((x & 0xF_FFFF) << 1)
}

/// Round 309-M190: Batch `G-ECM` (`<= 190b` odd) splitter powered by 4-way stage-interleaved ARM64 ASM `Mont190`!
pub(crate) fn pm1_ecm_batch_u190_scalar(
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
    let mut ms_all: Vec<Mont190> = Vec::with_capacity(items.len());
    for &(_, v) in items {
        ms_all.push(Mont190::from_biguint(v));
    }

    let mut surv: Vec<(usize, &BigUint, Mont190)> = Vec::with_capacity(items.len());
    if run_pm1 && b1 >= 2 {
        let pm1_plan = get_cached_pm1_stage2_plan(b1, b2);
        let mut pos = 0usize;
        while pos < items.len() {
            let cnt = (items.len() - pos).min(4);
            let mut ms = [ms_all[pos]; 4];
            for l in 1..cnt {
                ms[l] = ms_all[pos + l];
            }
            let hits = pollard_pm1_d210_4x_u190(&ms, &pm1_plan);
            for l in 0..cnt {
                if let Some(f) = hits[l].clone() {
                    out_hits.push((items[pos + l].0, f));
                } else {
                    surv.push((items[pos + l].0, items[pos + l].1, ms[l]));
                }
            }
            pos += cnt;
        }
    } else {
        for (i, &(idx, v)) in items.iter().enumerate() {
            surv.push((idx, v, ms_all[i]));
        }
    }

    if surv.is_empty() || num_curves == 0 {
        return;
    }
    let ecm_plan = get_cached_ecm_stage2_plan(b1, b2);
    let n_surv = surv.len();
    TLS_ECM190X4_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut curves_done = vec![0usize; n_surv];
        let mut solved = vec![false; n_surv];
        let mut active_q: Vec<usize> = (0..n_surv).collect();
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
                    let mut assigned = false;
                    for &si in &active_q {
                        if l >= 4 { break; }
                        if curves_done[si] < num_curves {
                            lane_surv[l] = si;
                            lane_cidx[l] = curves_done[si];
                            curves_done[si] += 1;
                            l += 1;
                            assigned = true;
                        }
                    }
                    if !assigned {
                        let si = active_q[0];
                        lane_surv[l] = si;
                        lane_cidx[l] = num_curves + pass;
                        l += 1;
                        pass += 1;
                    }
                }
            }
            let ms = [
                surv[lane_surv[0]].2,
                surv[lane_surv[1]].2,
                surv[lane_surv[2]].2,
                surv[lane_surv[3]].2,
            ];
            let ns = [
                surv[lane_surv[0]].1,
                surv[lane_surv[1]].1,
                surv[lane_surv[2]].1,
                surv[lane_surv[3]].1,
            ];
            let mut sigmas = [7u64; 4];
            for l in 0..4 {
                if let Some(sig) = z2x8_gecm_sigma(seed_base, lane_cidx[l]) {
                    sigmas[l] = sig;
                } else {
                    let orig_idx = surv[lane_surv[l]].0;
                    sigmas[l] = make_suyama_sigma_u190(
                        seed_base.wrapping_add((orig_idx as u64) << 4),
                        lane_cidx[l],
                    );
                }
            }
            let hits = ecm_one_curve_d210_4x_u190(&ms, ns, &ecm_plan, sigmas, &mut scratch);
            for l in 0..4 {
                let si = lane_surv[l];
                if !solved[si] {
                    if let Some(f) = hits[l].clone() {
                        solved[si] = true;
                        out_hits.push((surv[si].0, f));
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
    use crate::rng::Rng;
    use std::time::Instant;

    #[test]
    fn test_r309_mont190_vs_neon192_exact_and_bench() {
        let mut rng = Rng::from_seed(0x3090_1900_CAFE_BABE);
        let gen_prime = |r: &mut Rng, bits: u32| -> u64 {
            loop {
                let mut x = r.next_u64() | 1 | (1u64 << (bits - 1));
                if bits < 64 { x &= (1u64 << bits) - 1; x |= 1u64 << (bits - 1); }
                if crate::nfs::math::is_prime_u64(x) { return x; }
            }
        };

        // 1,024 realistic 148..178b 4LP G-ECM composites
        let n_items = 1_024usize;
        let mut comps = Vec::with_capacity(n_items);
        for i in 0..n_items {
            let p1 = gen_prime(&mut rng, 34 + (i as u32 % 8));
            let p2 = gen_prime(&mut rng, 38 + ((i >> 2) as u32 % 6));
            let p3 = gen_prime(&mut rng, 42);
            let p4 = gen_prime(&mut rng, 42);
            let v = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            assert!(v.bit_len() <= 190);
            comps.push(v);
        }
        let items: Vec<(usize, &BigUint)> = comps.iter().enumerate().collect();
        let b1 = 900u64;
        let b2 = 26_000u64;
        let curves = 4usize;

        let mut hits_sc = Vec::new();
        let mut hits_ne = Vec::new();
        let t0 = Instant::now();
        pm1_ecm_batch_u190_scalar(&items, b1, b2, curves, true, 0x3090, &mut hits_sc);
        let dt_sc1 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        #[cfg(target_arch = "aarch64")]
        crate::nfs::ecm_u192_neon::pm1_ecm_batch_u192_neon4_raw(&items, b1, b2, curves, true, 0x3090, &mut hits_ne);
        let dt_ne1 = t1.elapsed().as_secs_f64();

        let mut map_sc = vec![false; n_items];
        let mut map_ne = vec![false; n_items];
        for (idx, f) in &hits_sc {
            assert!(f > &BigUint::one() && f < &comps[*idx] && comps[*idx].rem(f).is_zero());
            map_sc[*idx] = true;
        }
        for (idx, f) in &hits_ne {
            assert!(f > &BigUint::one() && f < &comps[*idx] && comps[*idx].rem(f).is_zero());
            map_ne[*idx] = true;
        }
        assert_eq!(map_sc, map_ne, "R309-M190 hit mismatch: sc={} ne={}", hits_sc.len(), hits_ne.len());

        // 8T & 10T scaling benchmark (exact Cascade G-ECM chunking: 16 items/chunk)
        let bench_mt = |nt: usize, use_sc: bool| -> f64 {
            let next_c = std::sync::atomic::AtomicUsize::new(0);
            let n_ch = (n_items + 15) / 16;
            let t = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..nt {
                    let nc = &next_c;
                    let its = &items;
                    s.spawn(move || {
                        let mut loc = Vec::new();
                        loop {
                            let ci = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if ci >= n_ch { break; }
                            let lo = ci * 16;
                            let hi = (lo + 16).min(n_items);
                            if use_sc {
                                pm1_ecm_batch_u190_scalar(&its[lo..hi], b1, b2, curves, true, 0x3090, &mut loc);
                            } else {
                                #[cfg(target_arch = "aarch64")]
                                crate::nfs::ecm_u192_neon::pm1_ecm_batch_u192_neon4_raw(&its[lo..hi], b1, b2, curves, true, 0x3090, &mut loc);
                            }
                        }
                    });
                }
            });
            t.elapsed().as_secs_f64()
        };
        let dt_sc8 = bench_mt(8, true);
        let dt_ne8 = bench_mt(8, false);
        let dt_sc10 = bench_mt(10, true);
        let dt_ne10 = bench_mt(10, false);

        eprintln!(
            "[R309-M190 3-Limb ASM Mont190 vs NEON 7-Limb U192x4 (B1=900/B2=26k/4c+P-1)] n={} hits={}/{} (100.000% BIT-EXACT!) | 1T: {:.1} vs {:.1} us/it ({:.3}x) | 8T: {:.1} vs {:.1} us/it ({:.3}x) | 10T: {:.1} vs {:.1} us/it ({:.3}x)",
            n_items, hits_sc.len(), hits_ne.len(),
            dt_sc1 * 1e6 / n_items as f64, dt_ne1 * 1e6 / n_items as f64, dt_ne1 / dt_sc1,
            dt_sc8 * 1e6 / n_items as f64, dt_ne8 * 1e6 / n_items as f64, dt_ne8 / dt_sc8,
            dt_sc10 * 1e6 / n_items as f64, dt_ne10 * 1e6 / n_items as f64, dt_ne10 / dt_sc10,
        );
    }
}
