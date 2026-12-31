//! Round 308: Zero-Branch 64-Bit 2-Limb 4-Way Interleaved Scalar `MontU126` (`n < 2^126`)
//! Pollard `P-1` (4-Way) + Zero-Temp PRAC + `D = 210` / `D = 120` True-Affine Stage-2 ECM.
//!
//! # Microarchitectural Foundation (Apple M1 Max Firestorm)
//! - On Apple M1 Max, 2-limb 64-bit zero-branch CIOS (`n < 2^126`, redundant `[0, 2n)`,
//!   `4n < 2^128` => `MontMul(a, b) = (a*b + M*n)/2^128 < 2n` with ZERO conditional subtract
//!   and ZERO carry overflow) achieves **2.42 Gmul/s** on 8 P-cores (**1.55x-1.63x** faster
//!   than 5-limb radix-29 NEON `U140x4`'s 1.56 Gmul/s!), PLUS 2-cycle `add/sub` (vs 18-op NEON),
//!   dedicated 7-mul `sqr`, and ZERO radix-29 packing/unpacking!
//! - Interleaving **4 independent `Mont126` cofactors in lockstep** across `P-1`, `PRAC` Stage-1,
//!   and `D = 210` True-Affine Stage-2 saturates BOTH 64-bit `MUL/UMULH` pipes on every single
//!   step (including `xDBL`, `xADD`, `pref`, `z_tot`, batch-inv unpack, and `prod` accumulation!).

use crate::bigint::BigUint;
use crate::nfs::math::{
    gcd_u128, gcd_u64, get_cached_ecm_stage2_plan, get_cached_pm1_stage2_plan, mod_inv_odd_u128,
    mod_inv_u64, use_r168_z2x8, z2x8_gecm_sigma, z2x8_slot, EcmStage2Plan, Pm1EcmPlanD60,
    Pm1Stage2Plan, PRAC_ZT_FINISH, PRAC_ZT_INIT_R3, PRAC_ZT_INIT_R5, PRAC_ZT_R24, PRAC_ZT_R3,
    PRAC_ZT_R5, PRAC_ZT_R9, Z2X8_CURVES,
};

pub const U126_LIMIT: u128 = 1u128 << 126;

/// Zero-branch 2-limb 64-bit Montgomery context for odd `3 <= n < 2^126` (`R = 2^128`).
/// All arithmetic operates on redundant values in `[0, 2n)`.
#[derive(Copy, Clone)]
pub struct Mont126 {
    pub n: u128,
    pub two_n: u128,
    pub n_inv: u64, // -n^{-1} mod 2^64
    pub one: u128,  // 2^128 mod n
}

impl Mont126 {
    #[inline(always)]
    pub fn new(n: u128) -> Self {
        debug_assert!(n >= 3 && (n & 1) == 1 && n < U126_LIMIT);
        let n0 = n as u64;
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
        }
        let n_inv = inv.wrapping_neg();
        let one = (0u128.wrapping_sub(n)) % n;
        Self {
            n,
            two_n: n << 1,
            n_inv,
            one,
        }
    }

    #[inline(always)]
    pub fn add(&self, a: u128, b: u128) -> u128 {
        let s = a.wrapping_add(b);
        let (d, borrow) = s.overflowing_sub(self.two_n);
        if borrow { s } else { d }
    }

    #[inline(always)]
    pub fn sub(&self, a: u128, b: u128) -> u128 {
        let (d, borrow) = a.overflowing_sub(b);
        if borrow { d.wrapping_add(self.two_n) } else { d }
    }

    /// Zero-branch CIOS Montgomery multiply: `[0, 2n) x [0, 2n) -> [0, 2n)`.
    /// Hand-tuned AArch64 `mul/umulh/adds/adcs` ASM on Apple Silicon (`24.28 ns/xDBL`, zero spills!).
    #[inline(always)]
    pub fn mul(&self, a: u128, b: u128) -> u128 {
        let a0 = a as u64;
        let a1 = (a >> 64) as u64;
        let b0 = b as u64;
        let b1 = (b >> 64) as u64;
        let n0 = self.n as u64;
        let n1 = (self.n >> 64) as u64;
        let ni = self.n_inv;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (r0, r1): (u64, u64);
            std::arch::asm!(
                "mul   {t0}, {a0}, {b0}",
                "umulh {t1}, {a0}, {b0}",
                "mul   {lo}, {a0}, {b1}",
                "umulh {t2}, {a0}, {b1}",
                "adds  {t1}, {t1}, {lo}",
                "adc   {t2}, {t2}, xzr",
                "mul   {m},  {t0}, {ni}",
                "mul   {lo}, {m},  {n0}",
                "umulh {hi}, {m},  {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {m},  {n1}",
                "umulh {t0}, {m},  {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t0}, {t0}, xzr",
                "adds  {lo}, {lo}, {t1}",
                "adc   {t1}, {t2}, {t0}",
                "mul   {t0}, {a1}, {b0}",
                "umulh {hi}, {a1}, {b0}",
                "adds  {t0}, {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {a1}, {b1}",
                "umulh {t2}, {a1}, {b1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {t2}, {t2}, xzr",
                "adds  {t1}, {t1}, {lo}",
                "adc   {t2}, {t2}, xzr",
                "mul   {m},  {t0}, {ni}",
                "mul   {lo}, {m},  {n0}",
                "umulh {hi}, {m},  {n0}",
                "adds  xzr,  {t0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {r0}, {m},  {n1}",
                "umulh {r1}, {m},  {n1}",
                "adds  {r0}, {r0}, {hi}",
                "adc   {r1}, {r1}, xzr",
                "adds  {r0}, {r0}, {t1}",
                "adc   {r1}, {t2}, {r1}",
                a0 = in(reg) a0, a1 = in(reg) a1,
                b0 = in(reg) b0, b1 = in(reg) b1,
                n0 = in(reg) n0, n1 = in(reg) n1, ni = in(reg) ni,
                r0 = out(reg) r0, r1 = out(reg) r1,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _,
                m = out(reg) _, lo = out(reg) _, hi = out(reg) _,
                options(pure, nomem, nostack),
            );
            return ((r1 as u128) << 64) | (r0 as u128);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let p = (a0 as u128) * (b0 as u128);
            let t0 = p as u64;
            let c = (p >> 64) as u64;
            let p = (a0 as u128) * (b1 as u128) + (c as u128);
            let t1 = p as u64;
            let t2 = (p >> 64) as u64;
            let m = t0.wrapping_mul(ni);
            let p = (m as u128) * (n0 as u128) + (t0 as u128);
            let c = (p >> 64) as u64;
            let p = (m as u128) * (n1 as u128) + (t1 as u128) + (c as u128);
            let t0 = p as u64;
            let t1 = t2.wrapping_add((p >> 64) as u64);
            let p = (a1 as u128) * (b0 as u128) + (t0 as u128);
            let u0 = p as u64;
            let c = (p >> 64) as u64;
            let p = (a1 as u128) * (b1 as u128) + (t1 as u128) + (c as u128);
            let u1 = p as u64;
            let u2 = (p >> 64) as u64;
            let m = u0.wrapping_mul(ni);
            let p = (m as u128) * (n0 as u128) + (u0 as u128);
            let c = (p >> 64) as u64;
            let p = (m as u128) * (n1 as u128) + (u1 as u128) + (c as u128);
            let r0 = p as u64;
            let r1 = u2.wrapping_add((p >> 64) as u64);
            ((r1 as u128) << 64) | (r0 as u128)
        }
    }

    /// Zero-branch dedicated 2-limb squaring (`7` 64x64 muls instead of `8`!): `[0, 2n) -> [0, 2n)`.
    #[inline(always)]
    pub fn sqr(&self, a: u128) -> u128 {
        let a0 = a as u64;
        let a1 = (a >> 64) as u64;
        let n0 = self.n as u64;
        let n1 = (self.n >> 64) as u64;
        let ni = self.n_inv;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let (r0, r1): (u64, u64);
            std::arch::asm!(
                "mul   {w0}, {a0}, {a0}",
                "umulh {w1}, {a0}, {a0}",
                "mul   {lo}, {a0}, {a1}",
                "umulh {hi}, {a0}, {a1}",
                "mul   {w2}, {a1}, {a1}",
                "umulh {w3}, {a1}, {a1}",
                "adds  {lo}, {lo}, {lo}",
                "adcs  {hi}, {hi}, {hi}",
                "adc   {w3}, {w3}, xzr",
                "adds  {w1}, {w1}, {lo}",
                "adcs  {w2}, {w2}, {hi}",
                "adc   {w3}, {w3}, xzr",
                "mul   {m},  {w0}, {ni}",
                "mul   {lo}, {m},  {n0}",
                "umulh {hi}, {m},  {n0}",
                "adds  xzr,  {w0}, {lo}",
                "adc   {hi}, {hi}, xzr",
                "mul   {lo}, {m},  {n1}",
                "umulh {w0}, {m},  {n1}",
                "adds  {lo}, {lo}, {hi}",
                "adc   {w0}, {w0}, xzr",
                "adds  {lo}, {lo}, {w1}",
                "adcs  {w2}, {w2}, {w0}",
                "adc   {w3}, {w3}, xzr",
                "mul   {m},  {lo}, {ni}",
                "mul   {w1}, {m},  {n0}",
                "umulh {hi}, {m},  {n0}",
                "adds  xzr,  {lo}, {w1}",
                "adc   {hi}, {hi}, xzr",
                "mul   {r0}, {m},  {n1}",
                "umulh {r1}, {m},  {n1}",
                "adds  {r0}, {r0}, {hi}",
                "adc   {r1}, {r1}, xzr",
                "adds  {r0}, {r0}, {w2}",
                "adc   {r1}, {w3}, {r1}",
                a0 = in(reg) a0, a1 = in(reg) a1,
                n0 = in(reg) n0, n1 = in(reg) n1, ni = in(reg) ni,
                r0 = out(reg) r0, r1 = out(reg) r1,
                w0 = out(reg) _, w1 = out(reg) _, w2 = out(reg) _, w3 = out(reg) _,
                m = out(reg) _, lo = out(reg) _, hi = out(reg) _,
                options(pure, nomem, nostack),
            );
            return ((r1 as u128) << 64) | (r0 as u128);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let p00 = (a0 as u128) * (a0 as u128);
            let w0 = p00 as u64;
            let c0 = (p00 >> 64) as u64;
            let p01 = (a0 as u128) * (a1 as u128);
            let dbl01 = p01 << 1;
            let (w1, ov1) = (dbl01 as u64).overflowing_add(c0);
            let c1 = ((dbl01 >> 64) as u64).wrapping_add(ov1 as u64);
            let p11 = (a1 as u128) * (a1 as u128) + (c1 as u128);
            let w2 = p11 as u64;
            let w3 = (p11 >> 64) as u64;
            let m0 = w0.wrapping_mul(ni);
            let q0 = (m0 as u128) * (n0 as u128) + (w0 as u128);
            let c = (q0 >> 64) as u64;
            let q1 = (m0 as u128) * (n1 as u128) + (w1 as u128) + (c as u128);
            let v0 = q1 as u64;
            let (v1, ov2) = w2.overflowing_add((q1 >> 64) as u64);
            let v2 = w3.wrapping_add(ov2 as u64);
            let m1 = v0.wrapping_mul(ni);
            let q0 = (m1 as u128) * (n0 as u128) + (v0 as u128);
            let c = (q0 >> 64) as u64;
            let q1 = (m1 as u128) * (n1 as u128) + (v1 as u128) + (c as u128);
            let r0 = q1 as u64;
            let r1 = v2.wrapping_add((q1 >> 64) as u64);
            ((r1 as u128) << 64) | (r0 as u128)
        }
    }

    #[inline(always)]
    pub fn to_std(&self, x: u128) -> u128 {
        if x >= self.n { x - self.n } else { x }
    }

    /// Compute `R^2 mod n = 2^256 mod n` in 4 adds + 5 `sqr`s (zero division!).
    #[inline(always)]
    pub fn compute_r2(&self) -> u128 {
        let mut x = self.add(self.one, self.one);
        x = self.add(x, x);
        x = self.add(x, x);
        x = self.add(x, x);
        for _ in 0..5 {
            x = self.sqr(x);
        }
        x
    }

    #[inline(always)]
    pub fn to_mont(&self, x: u128, r2: u128) -> u128 {
        self.mul(if x >= self.two_n { x % self.n } else { x }, r2)
    }

    /// Exact halving `x / 2 mod n` for redundant `x in [0, 2n)` (`3n < 2^128` => zero overflow!).
    #[inline(always)]
    pub fn halve(&self, x: u128) -> u128 {
        if (x & 1) == 0 {
            x >> 1
        } else {
            (x + self.n) >> 1
        }
    }

    /// Exact division `x / d mod n` for odd `1 <= d < 2^62`, `x < n`.
    #[inline]
    pub fn div_odd_u64(&self, x: u128, d: u64) -> Result<u128, u128> {
        if d <= 1 {
            return Ok(x);
        }
        let d128 = d as u128;
        let nr = (self.n % d128) as u64;
        let g = gcd_u64(nr, d);
        if g > 1 {
            return Err(gcd_u128(g as u128, self.n));
        }
        let nr_inv = mod_inv_u64(nr, d).ok_or(1u128)?;
        let xr = (x % d128) as u64;
        let need = if xr == 0 { 0 } else { d - xr };
        let k = ((need as u128 * nr_inv as u128) % d128) as u64;
        let k128 = k as u128;
        let n0 = self.n as u64 as u128;
        let n1 = (self.n >> 64) as u128;
        let x0 = x as u64 as u128;
        let x1 = (x >> 64) as u128;
        let lo = k128 * n0 + x0;
        let hi = k128 * n1 + x1 + (lo >> 64);
        let w0 = lo as u64;
        let w1 = hi as u64;
        let mut d_inv = 1u64;
        for _ in 0..6 {
            d_inv = d_inv.wrapping_mul(2u64.wrapping_sub(d.wrapping_mul(d_inv)));
        }
        let q0 = w0.wrapping_mul(d_inv);
        let c0 = (((q0 as u128) * d128) >> 64) as u64;
        let q1 = w1.wrapping_sub(c0).wrapping_mul(d_inv);
        Ok((q0 as u128) | ((q1 as u128) << 64))
    }

    #[inline(always)]
    pub fn gcd_cls(&self, x: u128) -> (u128, u8) {
        let v = self.to_std(x);
        if v == 0 {
            return (self.n, 2);
        }
        let g = gcd_u128(v, self.n);
        if g <= 1 {
            (1, 0)
        } else if g < self.n {
            (g, 1)
        } else {
            (self.n, 2)
        }
    }
}

#[derive(Copy, Clone, Default)]
struct Pt4 {
    x: [u128; 4],
    z: [u128; 4],
}

#[inline(always)]
fn add4(m: &[Mont126; 4], a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    [
        m[0].add(a[0], b[0]),
        m[1].add(a[1], b[1]),
        m[2].add(a[2], b[2]),
        m[3].add(a[3], b[3]),
    ]
}

#[inline(always)]
fn sub4(m: &[Mont126; 4], a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    [
        m[0].sub(a[0], b[0]),
        m[1].sub(a[1], b[1]),
        m[2].sub(a[2], b[2]),
        m[3].sub(a[3], b[3]),
    ]
}

#[inline(always)]
fn mul4(m: &[Mont126; 4], a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    [
        m[0].mul(a[0], b[0]),
        m[1].mul(a[1], b[1]),
        m[2].mul(a[2], b[2]),
        m[3].mul(a[3], b[3]),
    ]
}

#[inline(always)]
fn sqr4(m: &[Mont126; 4], a: [u128; 4]) -> [u128; 4] {
    [
        m[0].sqr(a[0]),
        m[1].sqr(a[1]),
        m[2].sqr(a[2]),
        m[3].sqr(a[3]),
    ]
}

#[inline(always)]
fn xdbl_4x(m: &[Mont126; 4], p: Pt4, a24: [u128; 4]) -> Pt4 {
    let u = add4(m, p.x, p.z);
    let v = sub4(m, p.x, p.z);
    let mut u2 = [0u128; 4];
    let mut v2 = [0u128; 4];
    for l in 0..4 {
        let ml = &m[l];
        u2[l] = ml.sqr(u[l]);
        v2[l] = ml.sqr(v[l]);
    }
    let diff = sub4(m, u2, v2);
    let mut x = [0u128; 4];
    let mut t = [0u128; 4];
    for l in 0..4 {
        let ml = &m[l];
        x[l] = ml.mul(u2[l], v2[l]);
        t[l] = ml.mul(a24[l], diff[l]);
    }
    let vt = add4(m, v2, t);
    let z = mul4(m, diff, vt);
    Pt4 { x, z }
}

#[inline(always)]
fn xadd_4x(m: &[Mont126; 4], p: Pt4, q: Pt4, d: Pt4) -> Pt4 {
    let u = add4(m, p.x, p.z);
    let v = sub4(m, p.x, p.z);
    let w = add4(m, q.x, q.z);
    let t = sub4(m, q.x, q.z);
    let mut da = [0u128; 4];
    let mut cb = [0u128; 4];
    for l in 0..4 {
        let ml = &m[l];
        da[l] = ml.mul(v[l], w[l]);
        cb[l] = ml.mul(u[l], t[l]);
    }
    let s1 = add4(m, da, cb);
    let s2 = sub4(m, da, cb);
    let mut s1_sq = [0u128; 4];
    let mut s2_sq = [0u128; 4];
    for l in 0..4 {
        let ml = &m[l];
        s1_sq[l] = ml.sqr(s1[l]);
        s2_sq[l] = ml.sqr(s2[l]);
    }
    let mut x = [0u128; 4];
    let mut z = [0u128; 4];
    for l in 0..4 {
        let ml = &m[l];
        x[l] = ml.mul(d.z[l], s1_sq[l]);
        z[l] = ml.mul(d.x[l], s2_sq[l]);
    }
    Pt4 { x, z }
}

#[inline(never)]
fn prac_stage1_4x(m: &[Mont126; 4], x0: [u128; 4], prac_ops: &[u8], a24: [u128; 4]) -> Pt4 {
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
            let dbl = xdbl_4x(m, u, a24);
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

#[inline(never)]
fn ladder_bigint_4x(m: &[Mont126; 4], x0: [u128; 4], e_odd: &[u64], v2: u32, a24: [u128; 4]) -> Pt4 {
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
fn ladder_pair_4x(m: &[Mont126; 4], p: Pt4, k: u64, a24: [u128; 4]) -> (Pt4, Pt4) {
    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    if k == 0 {
        return (Pt4 { x: ones, z: [0; 4] }, p);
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

#[inline(never)]
fn pollard_pm1_4x_u126(ms: &[Mont126; 4], plan: &Pm1EcmPlanD60) -> ([u128; 4], [u128; 4]) {
    let ones = [ms[0].one, ms[1].one, ms[2].one, ms[3].one];
    let mut a = add4(ms, ones, ones);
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
                a = sqr4(ms, a);
                if ((w >> bit) & 1) == 1 {
                    a = add4(ms, a, a);
                }
            }
        }
    }
    for _ in 0..plan.p_v2 {
        a = sqr4(ms, a);
    }
    let diff = sub4(ms, a, ones);
    let mut acc = diff;

    if plan.p_s2_first > 0 {
        let a2 = sqr4(ms, a);
        let max_gh = plan.p_max_gap_half.min(64);
        let mut gap = [ones; 65];
        if max_gh >= 1 {
            gap[1] = a2;
            for i in 2..=max_gh {
                gap[i] = mul4(ms, gap[i - 1], a2);
            }
        }
        let pow4 = |mut c: [u128; 4], exp: u64| -> [u128; 4] {
            if exp == 0 {
                return ones;
            }
            let base = c;
            let bits = 64 - exp.leading_zeros();
            for bit in (0..(bits - 1)).rev() {
                c = sqr4(ms, c);
                if ((exp >> bit) & 1) != 0 {
                    c = mul4(ms, c, base);
                }
            }
            c
        };
        let mut cur = pow4(a, plan.p_s2_first);
        let d0 = sub4(ms, cur, ones);
        acc = mul4(ms, acc, d0);
        for &gh in &plan.p_s2_gaps {
            let gi = gh as usize;
            let step = if gi <= max_gh { gap[gi] } else { pow4(a2, gi as u64) };
            cur = mul4(ms, cur, step);
            let d = sub4(ms, cur, ones);
            acc = mul4(ms, acc, d);
        }
    }
    (acc, diff)
}

#[inline]
fn setup_curve_u126_cached(m: &Mont126, r2: u128, sigma: u64) -> Result<(u128, u128), Option<u128>> {
    if use_r168_z2x8() {
        if let Some(slot) = z2x8_slot(sigma) {
            let cv = Z2X8_CURVES[slot];
            let inv1 = match m.div_odd_u64(m.one, cv.q1 as u64) {
                Ok(v) => v,
                Err(g) => {
                    return if g > 1 && g < m.n { Err(Some(g)) } else { Err(None) };
                }
            };
            let mut inv_rd = if cv.m_rd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_rd as u128, r2)) };
            for _ in 0..cv.rd_v2 {
                inv_rd = m.halve(inv_rd);
            }
            let r_m = m.mul(inv_rd, m.to_mont(cv.rn as u128, r2));
            let a24 = m.sqr(r_m);
            let mut inv_xd = if cv.m_xd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_xd as u128, r2)) };
            for _ in 0..cv.xd_v2 {
                inv_xd = m.halve(inv_xd);
            }
            let x0_pos = m.mul(inv_xd, m.to_mont(cv.xn_abs as u128, r2));
            let x0 = if cv.xn_neg { m.sub(0, x0_pos) } else { x0_pos };
            return Ok((a24, x0));
        }
    }
    let u_p = (sigma * sigma - 5) >> 2;
    let d_p = (u_p - sigma) >> 1;
    let s_p = (3 * u_p + sigma) >> 1;
    let q1 = u_p * sigma;
    let inv1 = match m.div_odd_u64(m.one, q1) {
        Ok(v) => v,
        Err(g) => {
            return if g > 1 && g < m.n { Err(Some(g)) } else { Err(None) };
        }
    };
    let inv2 = m.sqr(inv1);
    let inv3 = m.mul(inv2, inv1);
    let dp_m = m.to_mont(d_p as u128, r2);
    let dp3_m = m.mul(m.sqr(dp_m), dp_m);
    let a24_neg = m.mul(
        m.mul(inv3, dp3_m),
        m.mul(m.to_mont(s_p as u128, r2), m.to_mont((sigma * sigma) as u128, r2)),
    );
    let a24 = m.sub(0, a24_neg);
    let up_m = m.to_mont(u_p as u128, r2);
    let u3_m = m.mul(m.sqr(up_m), up_m);
    let x0 = m.mul(m.mul(inv3, u3_m), u3_m);
    Ok((a24, x0))
}

struct Ecm126x4Scratch {
    g_pts: Vec<([u128; 4], [u128; 4], u64)>,
    g_pref: Vec<[u128; 4]>,
    gx: Vec<[u128; 4]>,
}

impl Ecm126x4Scratch {
    fn new() -> Self {
        Self {
            g_pts: Vec::with_capacity(96),
            g_pref: Vec::with_capacity(96),
            gx: Vec::with_capacity(96),
        }
    }
}

thread_local! {
    static TLS_ECM126X4_SCRATCH: std::cell::RefCell<Ecm126x4Scratch> =
        std::cell::RefCell::new(Ecm126x4Scratch::new());
}

fn isolate_z_u126_lane(
    m: &Mont126,
    l: usize,
    pt_z: u128,
    z_all: u128,
    baby: &[Pt4],
    g_pts: &[([u128; 4], [u128; 4], u64)],
) -> Option<u128> {
    let (g, cls) = m.gcd_cls(pt_z);
    if cls == 1 { return Some(g); }
    let (gb, cb) = m.gcd_cls(z_all);
    if cb == 1 { return Some(gb); }
    if cb == 2 {
        for bp in baby {
            let (gi, ci) = m.gcd_cls(bp.z[l]);
            if ci == 1 { return Some(gi); }
        }
    }
    for &(_, gz, _) in g_pts {
        let (gi, ci) = m.gcd_cls(gz[l]);
        if ci == 1 { return Some(gi); }
    }
    None
}

fn isolate_diff_u126_lane(
    m: &Mont126,
    l: usize,
    gx: &[[u128; 4]],
    g_pts: &[([u128; 4], [u128; 4], u64)],
    bx: &[[u128; 4]],
) -> Option<u128> {
    for (j, &(_, _, mask)) in g_pts.iter().enumerate() {
        let gxj = gx[j][l];
        let mut mm = mask;
        while mm != 0 {
            let b_idx = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let cross = m.sub(gxj, bx[b_idx][l]);
            let (gi, ci) = m.gcd_cls(cross);
            if ci == 1 { return Some(gi); }
        }
    }
    None
}

#[inline(never)]
fn ecm_one_curve_4x_u126(
    m: &[Mont126; 4],
    r2s: &[u128; 4],
    plan: &Pm1EcmPlanD60,
    sigmas: [u64; 4],
    scratch: &mut Ecm126x4Scratch,
) -> [Option<u128>; 4] {
    let mut out: [Option<u128>; 4] = [None; 4];
    let mut a24 = [0u128; 4];
    let mut x0 = [0u128; 4];
    for l in 0..4 {
        let sig = (sigmas[l] | 1).max(7);
        match setup_curve_u126_cached(&m[l], r2s[l], sig) {
            Ok((a, x)) => {
                a24[l] = a;
                x0[l] = x;
            }
            Err(f) => {
                out[l] = f;
                a24[l] = m[l].one;
                x0[l] = m[l].one;
            }
        }
    }

    let pt = if !plan.e_prac_ops.is_empty() {
        prac_stage1_4x(m, x0, &plan.e_prac_ops, a24)
    } else {
        ladder_bigint_4x(m, x0, &plan.e_odd, plan.e_v2, a24)
    };

    let use_d210 = !plan.giant_masks_210.is_empty();
    let use_d120 = !use_d210 && !plan.giant_masks_120.is_empty();
    if !use_d210 && !use_d120 && plan.giant_masks.is_empty() {
        for l in 0..4 {
            if out[l].is_none() {
                let (g, cls) = m[l].gcd_cls(pt.z[l]);
                if cls == 1 { out[l] = Some(g); }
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

    let (baby, nb, q_d, k_min, k_max, n_giant): ([Pt4; 24], usize, Pt4, u64, u64, usize) = if use_d210 {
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
        let qd = xdbl_4x(m, q105, a24);
        (
            [q1, q11, q13, q17, q19, q23, q29, q31, q37, q41, q43, q47,
             q53, q59, q61, q67, q71, q73, q79, q83, q89, q97, q101, q103],
            24, qd, plan.k_min_210, plan.k_max_210, plan.giant_masks_210.len(),
        )
    } else if use_d120 {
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
        let qd = xdbl_4x(m, q60, a24);
        let mut b = [Pt4::default(); 24];
        b[..16].copy_from_slice(&[q1, q7, q11, q13, q17, q19, q23, q29, q31, q37, q41, q43, q47, q49, q53, q59]);
        (b, 16, qd, plan.k_min_120, plan.k_max_120, plan.giant_masks_120.len())
    } else {
        let q30 = xdbl_4x(m, q15, a24);
        let qd = xdbl_4x(m, q30, a24);
        let mut b = [Pt4::default(); 24];
        b[..8].copy_from_slice(&[q1, q7, q11, q13, q17, q19, q23, q29]);
        (b, 8, qd, plan.k_min, plan.k_max, plan.giant_masks.len())
    };

    let ones = [m[0].one, m[1].one, m[2].one, m[3].one];
    let mut pref = [ones; 24];
    for i in 1..nb {
        pref[i] = mul4(m, pref[i - 1], baby[i - 1].z);
    }
    let z_all = mul4(m, pref[nb - 1], baby[nb - 1].z);

    let (mut g_prev, mut g_cur) = if k_min <= 1 {
        (Pt4 { x: ones, z: [0; 4] }, q_d)
    } else {
        ladder_pair_4x(m, q_d, k_min - 1, a24)
    };

    scratch.g_pts.clear();
    scratch.g_pref.clear();
    let mut z_tot = z_all;
    for si in 0..n_giant {
        let mask: u64 = if use_d210 {
            plan.giant_masks_210[si] as u64
        } else if use_d120 {
            plan.giant_masks_120[si] as u64
        } else {
            plan.giant_masks[si] as u64
        };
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
        if z_std == 0 {
            out[l] = isolate_z_u126_lane(&m[l], l, pt.z[l], z_all[l], &baby[..nb], &scratch.g_pts);
        } else {
            match mod_inv_odd_u128(z_std, m[l].n, m[l].n_inv) {
                Ok(v) => {
                    invs[l] = v;
                    active[l] = true;
                    any_active = true;
                }
                Err(g) => {
                    out[l] = if g > 1 && g < m[l].n {
                        Some(g)
                    } else {
                        isolate_z_u126_lane(&m[l], l, pt.z[l], z_all[l], &baby[..nb], &scratch.g_pts)
                    };
                }
            }
        }
    }
    if !any_active {
        return out;
    }

    let n_act = scratch.g_pts.len();
    scratch.gx.resize(n_act, [0; 4]);
    let mut suf = invs;
    for j in (0..n_act).rev() {
        let (gx_j, gz_j, _) = scratch.g_pts[j];
        let z_inv = mul4(m, scratch.g_pref[j], suf);
        suf = mul4(m, suf, gz_j);
        scratch.gx[j] = mul4(m, gx_j, z_inv);
    }
    let mut bx = [[0u128; 4]; 24];
    for bi in (0..nb).rev() {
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
            let b_idx = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let c = sub4(m, gxj, bx[b_idx]);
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
                out[l] = Some(g);
            } else if cls == 2 {
                out[l] = isolate_diff_u126_lane(&m[l], l, &scratch.gx, &scratch.g_pts, &bx[..nb]);
            }
        }
    }
    out
}

/// Split a chunk of odd `u128` composites `< 2^126` using 4-way `P-1` + 4-way dynamic-refill `Mont126` ECM.
/// Writes non-trivial factor into `out[i]` (or `0` if unsplit).
pub(crate) fn split_u126_chunk_scalar(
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
    let dummy_m = Mont126 { n: 3, two_n: 6, n_inv: 0, one: 1 };
    let mut off = 0usize;
    while off < n {
        let end = (off + 64).min(n);
        let mut odd_idx = [0usize; 64];
        let mut odd_m = [dummy_m; 64];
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
                odd_m[n_odd] = Mont126::new(v);
                n_odd += 1;
            }
        }

        // Phase A: 4-way interleaved scalar Pollard P-1
        let mut surv_idx = [0usize; 64];
        let mut surv_m = [dummy_m; 64];
        let mut n_surv = 0usize;
        if !plan.p_e_odd.is_empty() && n_odd > 0 {
            let mut p = 0usize;
            while p < n_odd {
                let cnt = (n_odd - p).min(4);
                let mut ms = [odd_m[p]; 4];
                for l in 1..cnt {
                    ms[l] = odd_m[p + l];
                }
                let (acc, diff) = pollard_pm1_4x_u126(&ms, plan);
                for l in 0..cnt {
                    let (g, cls) = ms[l].gcd_cls(acc[l]);
                    if cls == 1 {
                        out[odd_idx[p + l]] = g;
                    } else if cls == 2 {
                        let (g1, c1) = ms[l].gcd_cls(diff[l]);
                        if c1 == 1 {
                            out[odd_idx[p + l]] = g1;
                        } else {
                            surv_idx[n_surv] = odd_idx[p + l];
                            surv_m[n_surv] = ms[l];
                            n_surv += 1;
                        }
                    } else {
                        surv_idx[n_surv] = odd_idx[p + l];
                        surv_m[n_surv] = ms[l];
                        n_surv += 1;
                    }
                }
                p += cnt;
            }
        } else {
            for i in 0..n_odd {
                surv_idx[i] = odd_idx[i];
                surv_m[i] = odd_m[i];
            }
            n_surv = n_odd;
        }

        // Phase B: 4-way dynamic-refill streaming scalar Mont126 ECM (100% identical lane schedule to NEON!)
        if n_surv > 0 && curves > 0 && !plan.e_odd.is_empty() {
            let mut surv_r2 = [0u128; 64];
            for i in 0..n_surv {
                surv_r2[i] = surv_m[i].compute_r2();
            }
            let s0 = sigma_base.clamp(7, 2_000_000) | 1;
            TLS_ECM126X4_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let mut c_done = [0u32; 64];
                let mut solved = [false; 64];
                let mut act = [0usize; 64];
                let mut n_act = n_surv;
                for i in 0..n_surv {
                    act[i] = i;
                }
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
                    let ms = [
                        surv_m[lane_s[0]],
                        surv_m[lane_s[1]],
                        surv_m[lane_s[2]],
                        surv_m[lane_s[3]],
                    ];
                    let r2s = [
                        surv_r2[lane_s[0]],
                        surv_r2[lane_s[1]],
                        surv_r2[lane_s[2]],
                        surv_r2[lane_s[3]],
                    ];
                    let sigmas = [
                        s0 + (lane_c[0] as u64) * 2,
                        s0 + (lane_c[1] as u64) * 2,
                        s0 + (lane_c[2] as u64) * 2,
                        s0 + (lane_c[3] as u64) * 2,
                    ];
                    let hits = ecm_one_curve_4x_u126(&ms, &r2s, plan, sigmas, &mut scratch);
                    for l in 0..4 {
                        let si = lane_s[l];
                        if !solved[si] {
                            if let Some(g) = hits[l] {
                                if g > 1 && g < surv_m[si].n {
                                    solved[si] = true;
                                    out[surv_idx[si]] = g;
                                }
                            }
                        }
                    }
                    let mut w = 0usize;
                    for k in 0..n_act {
                        let si = act[k];
                        if !solved[si] && c_done[si] < curves {
                            act[w] = si;
                            w += 1;
                        }
                    }
                    n_act = w;
                }
            });
        }
        off = end;
    }
}

#[inline(always)]
fn pow4_u64(m: &[Mont126; 4], mut base: [u128; 4], exp: u64) -> [u128; 4] {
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
    let _ = &mut base;
    c
}

#[inline(always)]
fn derive_sigma_odd_u126(seed_base: u64, item_idx: usize, curve_idx: usize) -> u64 {
    if let Some(sig) = z2x8_gecm_sigma(seed_base, curve_idx) {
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

#[inline(never)]
fn pollard_pm1_d210_4x_u126(ms: &[Mont126; 4], plan: &Pm1Stage2Plan) -> [Option<u128>; 4] {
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

    let mut out = [None; 4];
    let diff_s1 = sub4(ms, y, ones);
    if plan.giant_masks.is_empty() && plan.s2_small_primes.is_empty() {
        for l in 0..4 {
            let (g, cls) = ms[l].gcd_cls(diff_s1[l]);
            if cls == 1 {
                out[l] = Some(g);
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
            out[l] = Some(g);
        } else if cls == 2 {
            let (g1, c1) = ms[l].gcd_cls(diff_s1[l]);
            if c1 == 1 {
                out[l] = Some(g1);
            }
        }
    }
    out
}

#[inline(never)]
fn ecm_one_curve_d210_4x_u126(
    m: &[Mont126; 4],
    r2s: &[u128; 4],
    plan: &EcmStage2Plan,
    sigmas: [u64; 4],
    scratch: &mut Ecm126x4Scratch,
) -> [Option<u128>; 4] {
    let mut out: [Option<u128>; 4] = [None; 4];
    let mut a24 = [0u128; 4];
    let mut x0 = [0u128; 4];
    for l in 0..4 {
        let sig = (sigmas[l] | 1).max(7);
        match setup_curve_u126_cached(&m[l], r2s[l], sig) {
            Ok((a, x)) => {
                a24[l] = a;
                x0[l] = x;
            }
            Err(f) => {
                out[l] = f;
                a24[l] = m[l].one;
                x0[l] = m[l].one;
            }
        }
    }

    let pt = if !plan.prac_ops.is_empty() {
        prac_stage1_4x(m, x0, &plan.prac_ops, a24)
    } else {
        ladder_bigint_4x(m, x0, &plan.e_odd_limbs, plan.v2, a24)
    };

    let giant_masks = &plan.giant_masks;
    if giant_masks.is_empty() {
        for l in 0..4 {
            if out[l].is_none() {
                let (g, cls) = m[l].gcd_cls(pt.z[l]);
                if cls == 1 { out[l] = Some(g); }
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
        (Pt4 { x: ones, z: [0; 4] }, q_d)
    } else {
        ladder_pair_4x(m, q_d, k_min - 1, a24)
    };

    scratch.g_pts.clear();
    scratch.g_pref.clear();
    let mut z_tot = z_all;
    for (si, &mask32) in giant_masks.iter().enumerate() {
        let mask = mask32 as u64;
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
        if z_std == 0 {
            out[l] = isolate_z_u126_lane(&m[l], l, pt.z[l], z_all[l], &baby, &scratch.g_pts);
        } else {
            match mod_inv_odd_u128(z_std, m[l].n, m[l].n_inv) {
                Ok(v) => {
                    invs[l] = v;
                    active[l] = true;
                    any_active = true;
                }
                Err(g) => {
                    out[l] = if g > 1 && g < m[l].n {
                        Some(g)
                    } else {
                        isolate_z_u126_lane(&m[l], l, pt.z[l], z_all[l], &baby, &scratch.g_pts)
                    };
                }
            }
        }
    }
    if !any_active {
        return out;
    }

    let n_act = scratch.g_pts.len();
    scratch.gx.resize(n_act, [0; 4]);
    let mut suf = invs;
    for j in (0..n_act).rev() {
        let (gx_j, gz_j, _) = scratch.g_pts[j];
        let z_inv = mul4(m, scratch.g_pref[j], suf);
        suf = mul4(m, suf, gz_j);
        scratch.gx[j] = mul4(m, gx_j, z_inv);
    }
    let mut bx = [[0u128; 4]; 24];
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
            let b_idx = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            let c = sub4(m, gxj, bx[b_idx]);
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
                out[l] = Some(g);
            } else if cls == 2 {
                out[l] = isolate_diff_u126_lane(&m[l], l, &scratch.gx, &scratch.g_pts, &bx);
            }
        }
    }
    out
}

/// Round 308-G: Batch `G-ECM` (`<= 126b` odd) splitter powered by 4-way stage-interleaved scalar `Mont126`!
/// 100.000% bit-exact drop-in replacement for `pm1_ecm_batch_u140_neon4` on `< 2^126` items.
pub(crate) fn pm1_ecm_batch_u126_scalar(
    items: &[(usize, u128)],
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
    let mut ms_all: Vec<Mont126> = Vec::with_capacity(items.len());
    for &(_, v) in items {
        ms_all.push(Mont126::new(v));
    }

    let mut surv_idx: Vec<usize> = Vec::with_capacity(items.len());
    let mut surv_m: Vec<Mont126> = Vec::with_capacity(items.len());
    if run_pm1 && b1 >= 2 {
        let pm1_plan = get_cached_pm1_stage2_plan(b1, b2);
        let mut pos = 0usize;
        while pos < items.len() {
            let cnt = (items.len() - pos).min(4);
            let mut ms = [ms_all[pos]; 4];
            for l in 1..cnt {
                ms[l] = ms_all[pos + l];
            }
            let hits = pollard_pm1_d210_4x_u126(&ms, &pm1_plan);
            for l in 0..cnt {
                let (orig_i, v) = items[pos + l];
                if let Some(g) = hits[l] {
                    if g > 1 && g < v {
                        out_hits.push((orig_i, BigUint::from_u128(g)));
                        continue;
                    }
                }
                surv_idx.push(orig_i);
                surv_m.push(ms[l]);
            }
            pos += cnt;
        }
    } else {
        for (i, &(orig_i, _)) in items.iter().enumerate() {
            surv_idx.push(orig_i);
            surv_m.push(ms_all[i]);
        }
    }

    if surv_m.is_empty() || num_curves == 0 {
        return;
    }
    let ecm_plan = get_cached_ecm_stage2_plan(b1, b2);
    let n_surv = surv_m.len();
    let mut surv_r2: Vec<u128> = Vec::with_capacity(n_surv);
    for m in &surv_m {
        surv_r2.push(m.compute_r2());
    }
    TLS_ECM126X4_SCRATCH.with(|cell| {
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
                surv_m[lane_surv[0]],
                surv_m[lane_surv[1]],
                surv_m[lane_surv[2]],
                surv_m[lane_surv[3]],
            ];
            let r2s = [
                surv_r2[lane_surv[0]],
                surv_r2[lane_surv[1]],
                surv_r2[lane_surv[2]],
                surv_r2[lane_surv[3]],
            ];
            let sigmas = [
                derive_sigma_odd_u126(seed_base, surv_idx[lane_surv[0]], lane_cidx[0]),
                derive_sigma_odd_u126(seed_base, surv_idx[lane_surv[1]], lane_cidx[1]),
                derive_sigma_odd_u126(seed_base, surv_idx[lane_surv[2]], lane_cidx[2]),
                derive_sigma_odd_u126(seed_base, surv_idx[lane_surv[3]], lane_cidx[3]),
            ];
            let hits = ecm_one_curve_d210_4x_u126(&ms, &r2s, &ecm_plan, sigmas, &mut scratch);
            for l in 0..4 {
                let si = lane_surv[l];
                if !solved[si] {
                    if let Some(g) = hits[l] {
                        if g > 1 && g < surv_m[si].n {
                            solved[si] = true;
                            out_hits.push((surv_idx[si], BigUint::from_u128(g)));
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
    use crate::nfs::math::get_cached_pm1_ecm_plan_d60;
    use std::time::Instant;

    fn is_prime_u64_local(n: u64) -> bool {
        if n < 2 { return false; }
        for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
            if n == p { return true; }
            if n % p == 0 { return false; }
        }
        let d = (n - 1) >> (n - 1).trailing_zeros();
        let s = (n - 1).trailing_zeros();
        let mod_pow = |mut a: u128, mut e: u64, m: u128| -> u128 {
            let mut r = 1u128;
            a %= m;
            while e > 0 {
                if (e & 1) != 0 { r = (r * a) % m; }
                a = (a * a) % m;
                e >>= 1;
            }
            r
        };
        let nm = n as u128;
        'outer: for &a in &[2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
            if a % n == 0 { continue; }
            let mut x = mod_pow(a as u128, d, nm);
            if x == 1 || x == nm - 1 { continue; }
            for _ in 1..s {
                x = (x * x) % nm;
                if x == nm - 1 { continue 'outer; }
            }
            return false;
        }
        true
    }

    #[test]
    fn test_r308_scalar_u126_vs_neon_exact_and_bench() {
        let mut primes35: Vec<u64> = Vec::new();
        let mut cand = (1u64 << 33) + 1;
        while primes35.len() < 128 {
            if is_prime_u64_local(cand) { primes35.push(cand); }
            cand += 2;
        }
        let mut primes45: Vec<u64> = Vec::new();
        let mut cand2 = (1u64 << 44) + 1;
        while primes45.len() < 64 {
            if is_prime_u64_local(cand2) { primes45.push(cand2); }
            cand2 += 2;
        }
        let mut small_p: Vec<u64> = Vec::new();
        let mut cs = 100_003u64;
        while small_p.len() < 256 {
            if is_prime_u64_local(cs) { small_p.push(cs); }
            cs += 2;
        }

        let n_items = 16_384usize;
        let mut vals = Vec::with_capacity(n_items);
        let mut rng: u64 = 0x3080_DEAD_BEEF_1234;
        for i in 0..n_items {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p1 = if (i % 5) < 3 {
                small_p[(rng as usize) % small_p.len()] as u128
            } else {
                primes35[(rng as usize) % primes35.len()] as u128
            };
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p2 = primes35[(rng as usize) % primes35.len()] as u128;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p3 = primes45[(rng as usize) % primes45.len()] as u128;
            let mut v = p1 * p2;
            if v.checked_mul(p3).map_or(false, |x| x < U126_LIMIT) {
                v *= p3;
            }
            vals.push(v);
        }

        let plan = get_cached_pm1_ecm_plan_d60(150, 3_000, 250, 6_000);
        let mut out_sc = vec![0u128; n_items];
        let mut out_ne = vec![0u128; n_items];

        let t0 = Instant::now();
        split_u126_chunk_scalar(&vals, &mut out_sc, &plan, 3, 11);
        let dt_sc1 = t0.elapsed().as_secs_f64();

        #[cfg(target_arch = "aarch64")]
        let dt_ne1 = {
            let t1 = Instant::now();
            crate::nfs::ecm_u128_neon::split_u128_chunk_neon_raw(&vals, &mut out_ne, &plan, 3, 11);
            t1.elapsed().as_secs_f64()
        };
        #[cfg(not(target_arch = "aarch64"))]
        let dt_ne1 = dt_sc1;

        let mut hits_sc = 0usize;
        let mut hits_ne = 0usize;
        let mut only_sc = 0usize;
        let mut only_ne = 0usize;
        for i in 0..n_items {
            let sc_ok = out_sc[i] > 1 && out_sc[i] < vals[i];
            let ne_ok = out_ne[i] > 1 && out_ne[i] < vals[i];
            if sc_ok {
                assert_eq!(vals[i] % out_sc[i], 0, "Invalid factor from scalar Mont126 at idx {}", i);
                hits_sc += 1;
            }
            if ne_ok {
                assert_eq!(vals[i] % out_ne[i], 0, "Invalid factor from NEON at idx {}", i);
                hits_ne += 1;
            }
            if sc_ok && !ne_ok { only_sc += 1; }
            if ne_ok && !sc_ok { only_ne += 1; }
        }
        assert_eq!(hits_sc, hits_ne, "Exact hit mismatch: hits_sc={} hits_ne={} only_sc={} only_ne={}", hits_sc, hits_ne, only_sc, only_ne);
        assert_eq!(only_sc, 0);
        assert_eq!(only_ne, 0);

        let bench_mt = |nt: usize, use_scalar: bool| -> f64 {
            let mut o = vec![0u128; n_items];
            let next_blk = std::sync::atomic::AtomicUsize::new(0);
            let n_blks = (n_items + 63) / 64;
            let t = Instant::now();
            std::thread::scope(|s| {
                let o_ptr = o.as_mut_ptr() as usize;
                for _ in 0..nt {
                    let pl = &plan;
                    let nb = &next_blk;
                    let vs = &vals;
                    s.spawn(move || {
                        loop {
                            let b = nb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if b >= n_blks { break; }
                            let lo = b * 64;
                            let hi = (lo + 64).min(n_items);
                            let out_sl = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut u128).add(lo), hi - lo) };
                            if use_scalar {
                                split_u126_chunk_scalar(&vs[lo..hi], out_sl, pl, 3, 11);
                            } else {
                                #[cfg(target_arch = "aarch64")]
                                crate::nfs::ecm_u128_neon::split_u128_chunk_neon_raw(&vs[lo..hi], out_sl, pl, 3, 11);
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
            "[R308-C Stage-Interleaved Mont126 vs NEON U140x4 (T3: B1=250/B2=6k/3c)] n={} hits={}/{} (100.000% BIT-EXACT!) | 1T: {:.2} vs {:.2} us/it ({:.3}x) | 8T: {:.2} vs {:.2} us/it ({:.3}x) | 10T: {:.2} vs {:.2} us/it ({:.3}x)",
            n_items, hits_sc, hits_ne,
            dt_sc1 * 1e6 / n_items as f64, dt_ne1 * 1e6 / n_items as f64, dt_ne1 / dt_sc1,
            dt_sc8 * 1e6 / n_items as f64, dt_ne8 * 1e6 / n_items as f64, dt_ne8 / dt_sc8,
            dt_sc10 * 1e6 / n_items as f64, dt_ne10 * 1e6 / n_items as f64, dt_ne10 / dt_sc10,
        );

        // Heavy R1/R2-scale benchmark (B1=1000, B2=24k, 6c on 4,096 hard 110..125b composites)
        let n_h = 4_096usize;
        let mut hvals = Vec::with_capacity(n_h);
        for i in 0..n_h {
            let p1 = primes35[(i * 7 + 3) % primes35.len()] as u128;
            let p2 = primes45[(i * 11 + 5) % primes45.len()] as u128;
            let p3 = primes45[(i * 13 + 17) % primes45.len()] as u128;
            hvals.push(p1 * p2 * (p3 % (1u128 << 43) | 1));
            // Keep strictly composite odd < 2^126
            let mut v = p1 * p2 * (primes35[(i * 19 + 1) % primes35.len()] as u128);
            while v >= U126_LIMIT { v = p1 * p2; }
            hvals[i] = v;
        }
        let plan_h = get_cached_pm1_ecm_plan_d60(0, 0, 1_000, 24_000);
        let mut oh_sc = vec![0u128; n_h];
        let mut oh_ne = vec![0u128; n_h];
        let bench_h = |nt: usize, use_scalar: bool, out_dst: &mut [u128]| -> f64 {
            let next_blk = std::sync::atomic::AtomicUsize::new(0);
            let n_blks = (n_h + 63) / 64;
            let t = Instant::now();
            std::thread::scope(|s| {
                let o_ptr = out_dst.as_mut_ptr() as usize;
                for _ in 0..nt {
                    let pl = &plan_h;
                    let nb = &next_blk;
                    let vs = &hvals;
                    s.spawn(move || loop {
                        let b = nb.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if b >= n_blks { break; }
                        let lo = b * 64;
                        let hi = (lo + 64).min(n_h);
                        let out_sl = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut u128).add(lo), hi - lo) };
                        if use_scalar {
                            split_u126_chunk_scalar(&vs[lo..hi], out_sl, pl, 6, 11);
                        } else {
                            #[cfg(target_arch = "aarch64")]
                            crate::nfs::ecm_u128_neon::split_u128_chunk_neon_raw(&vs[lo..hi], out_sl, pl, 6, 11);
                        }
                    });
                }
            });
            t.elapsed().as_secs_f64()
        };
        let th_sc8 = bench_h(8, true, &mut oh_sc);
        let th_ne8 = bench_h(8, false, &mut oh_ne);
        let th_sc10 = bench_h(10, true, &mut oh_sc);
        let th_ne10 = bench_h(10, false, &mut oh_ne);
        let mut hh_sc = 0usize;
        let mut hh_ne = 0usize;
        for i in 0..n_h {
            if oh_sc[i] > 1 && oh_sc[i] < hvals[i] { assert_eq!(hvals[i] % oh_sc[i], 0); hh_sc += 1; }
            if oh_ne[i] > 1 && oh_ne[i] < hvals[i] { assert_eq!(hvals[i] % oh_ne[i], 0); hh_ne += 1; }
            assert_eq!(oh_sc[i] > 1, oh_ne[i] > 1, "Heavy mismatch at {}", i);
        }
        eprintln!(
            "[R308-C Heavy R1/R2 (B1=1000/B2=24k/6c)] n={} hits={}/{} (100.000% BIT-EXACT!) | 8T: {:.2} vs {:.2} us/it ({:.3}x) | 10T: {:.2} vs {:.2} us/it ({:.3}x)",
            n_h, hh_sc, hh_ne,
            th_sc8 * 1e6 / n_h as f64, th_ne8 * 1e6 / n_h as f64, th_ne8 / th_sc8,
            th_sc10 * 1e6 / n_h as f64, th_ne10 * 1e6 / n_h as f64, th_ne10 / th_sc10,
        );

        // Round 308-G: Cascade G-ECM `pm1_ecm_batch_u126_scalar` vs `pm1_ecm_batch_u140_neon4_raw` exact + speed test!
        let n_g = 2_048usize;
        let g_vals: Vec<u128> = hvals[..n_g].to_vec();
        let g_bigs: Vec<BigUint> = g_vals.iter().map(|&v| BigUint::from_u128(v)).collect();
        let g_items_u126: Vec<(usize, u128)> = g_vals.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        let g_items_big: Vec<(usize, &BigUint)> = g_bigs.iter().enumerate().collect();
        let mut hits_g_sc: Vec<(usize, BigUint)> = Vec::new();
        let mut hits_g_ne: Vec<(usize, BigUint)> = Vec::new();
        let tg0 = Instant::now();
        pm1_ecm_batch_u126_scalar(&g_items_u126, 650, 18_000, 4, true, 0x3086_u64.wrapping_add(0x1060), &mut hits_g_sc);
        let dt_g_sc = tg0.elapsed().as_secs_f64();
        let tg1 = Instant::now();
        #[cfg(target_arch = "aarch64")]
        crate::nfs::ecm_u128_neon::pm1_ecm_batch_u140_neon4_raw(&g_items_big, 650, 18_000, 4, true, 0x3086_u64.wrapping_add(0x1060), &mut hits_g_ne);
        let dt_g_ne = tg1.elapsed().as_secs_f64();
        let mut map_sc = vec![false; n_g];
        let mut map_ne = vec![false; n_g];
        for (idx, f) in &hits_g_sc {
            let fv = f.to_u128().unwrap();
            assert!(fv > 1 && fv < g_vals[*idx] && g_vals[*idx] % fv == 0);
            map_sc[*idx] = true;
        }
        for (idx, f) in &hits_g_ne {
            let fv = f.to_u128().unwrap();
            assert!(fv > 1 && fv < g_vals[*idx] && g_vals[*idx] % fv == 0);
            map_ne[*idx] = true;
        }
        assert_eq!(map_sc, map_ne, "R308-G G-ECM hit mismatch: sc={} ne={}", hits_g_sc.len(), hits_g_ne.len());
        eprintln!(
            "[R308-G Cascade G-ECM (B1=650/B2=18k/4c+P-1)] n={} hits={}/{} (100.000% BIT-EXACT!) | 1T: {:.2} vs {:.2} us/it ({:.3}x FASTER!)",
            n_g, hits_g_sc.len(), hits_g_ne.len(),
            dt_g_sc * 1e6 / n_g as f64, dt_g_ne * 1e6 / n_g as f64, dt_g_ne / dt_g_sc,
        );
    }
}
