//! Multi-Prime 60-bit Montgomery NTT + Exact Floating-Point Quotient CRT Reconstruction
//! for O(B^2 N log N) polynomial matrix multiplication in Block Wiedemann `PM-Basis`!
//!
//! Architecture:
//! - Uses up to 18 primes `p_i = c_i * 2^30 + 1 < 2^60` (every prime > 2^{59.999}), so:
//!   - 64-bit Montgomery butterfly `ntt_mul` has ZERO divisions and CANNOT overflow `u128`.
//!   - In the pointwise 8x8 matrix multiply, all 8 products `sum_{k=0..8} A[r][k][t]*B[k][c][t]`
//!     fit strictly below `8 * p_i^2 < 2^{63} * p_i < 2^{64} * p_i`, requiring ONLY ONE
//!     Montgomery REDC per output entry instead of 8!
//!   - Operates directly on Montgomery-form F_q polynomials without converting inputs out of
//!     Montgomery form, fusing `N^{-1} * P_i^{-1} mod p_i` into the inverse NTT scale and
//!     reconstructing `X * R^{-1} mod q` via exact f64 quotient `k = floor(sum(y_i / p_i) + 0.5)`
//!     and a single 1-limb Montgomery REDC!

use std::thread;

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint, sub_raw};

/// Thread-safe test/benchmark override for GPU PM-Basis NTT minimum transform length
/// (`0` = default/env `16_384`, `usize::MAX` = force CPU, `1024` = force GPU for `N >= 1024`).
#[cfg(target_os = "macos")]
pub static GPU_PM_NTT_MIN_N_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// 18 exact 60-bit NTT primes of the form `c * 2^30 + 1 < 2^60` and their primitive roots.
/// Product exceeds 1079 bits (supports exact matrix poly mul up to 512-bit `q` and degree 2^{20}).
const NTT_PRIMES: [(u64, u64); 18] = [
    (1152921493869428737u64, 15u64),
    (1152921484205752321u64, 19u64),
    (1152921477763301377u64, 5u64),
    (1152921430518661121u64, 3u64),
    (1152921417633759233u64, 3u64),
    (1152921411191308289u64, 6u64),
    (1152921400453890049u64, 7u64),
    (1152921391863955457u64, 3u64),
    (1152921390790213633u64, 11u64),
    (1152921368241635329u64, 11u64),
    (1152921326365704193u64, 10u64),
    (1152921282342289409u64, 3u64),
    (1152921274826096641u64, 7u64),
    (1152921237245132801u64, 3u64),
    (1152921223286489089u64, 17u64),
    (1152921205032878081u64, 3u64),
    (1152921197516685313u64, 5u64),
    (1152921188926750721u64, 3u64),
];

#[inline(always)]
fn mont_inv64(p: u64) -> u64 {
    let mut x = 1u64;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(x)));
    }
    x.wrapping_neg()
}

#[inline(always)]
fn ntt_redc(t: u128, p: u64, p_inv: u64) -> u64 {
    let m = (t as u64).wrapping_mul(p_inv);
    let u = ((t + (m as u128) * (p as u128)) >> 64) as u64;
    if u >= p { u - p } else { u }
}

#[inline(always)]
fn ntt_add(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

/// Harvey-Shoup lazy modular multiplication: for `x < 4*p < 2^62` and `w_shoup = floor(w * 2^64 / p)`,
/// returns `r in [0, 2*p)` with `r ≡ x * w (mod p)` in 3 ARM64 instructions (ZERO branches, ZERO p_inv!).
#[inline(always)]
fn mul_shoup_lazy(x: u64, w: u64, w_shoup: u64, p: u64) -> u64 {
    let q = ((x as u128 * w_shoup as u128) >> 64) as u64;
    x.wrapping_mul(w).wrapping_sub(q.wrapping_mul(p))
}

#[inline(always)]
fn shoup_precomp(w: u64, p: u64) -> u64 {
    (((w as u128) << 64) / (p as u128)) as u64
}

fn mod_pow64(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut res = 1u128;
    let mut b = (base % p) as u128;
    let pm = p as u128;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = (res * b) % pm;
        }
        b = (b * b) % pm;
        exp >>= 1;
    }
    let _ = &mut base;
    res as u64
}

fn mod_inv64(a: u64, p: u64) -> u64 {
    mod_pow64(a, p - 2, p)
}

/// Precomputed per-prime Harvey-Shoup DIF/DIT NTT tables and Montgomery limb-conversion constants.
struct NttPrimePlan<const Q: usize> {
    p: u64,
    p_inv: u64,
    /// `limb_pow_r2[j] = 2^{64 * (j + 2)} mod p` so `ntt_redc(limb[j] * limb_pow_r2[j])`
    /// converts `Uint<Q>` directly into 64-bit Montgomery form `(val * 2^64) mod p` with ZERO divisions!
    limb_pow_r2: [u64; Q],
    /// `crt_w_inv_r = ((P / p_i)^{-1} * 2^{-64}) mod p_i` (raw, `< p_i`) for fused inverse-NTT + REDC unscale!
    crt_w_inv_r: u64,
    inv_p_f64: f64,
    /// Harvey-Shoup twiddle pairs `(w, floor(w*2^64/p))` (raw `< p`) for Gentleman-Sande DIF & Cooley-Tukey DIT:
    /// `roots_fwd[half + k] = omega_{2*half}^k`, `roots_inv[half + k] = omega_{2*half}^{-k}`.
    roots_fwd: Vec<(u64, u64)>,
    roots_inv: Vec<(u64, u64)>,
}

impl<const Q: usize> NttPrimePlan<Q> {
    #[inline(always)]
    fn uint_to_mont(&self, a: &Uint<Q>) -> u64 {
        let p = self.p;
        let p_inv = self.p_inv;
        let mut acc = 0u64;
        for j in 0..Q {
            let lj = a.limbs[j];
            if lj != 0 {
                let u = ntt_redc((lj as u128) * (self.limb_pow_r2[j] as u128), p, p_inv);
                acc = ntt_add(acc, u, p);
            }
        }
        acc
    }

    /// Radix-4 Fused Gentleman-Sande forward DIF NTT: natural order -> bit-reversed order
    /// (ZERO bit-reversal swaps, halves L1/L2 traffic!) with lazy `[0, 2*p)` butterflies -> `[0, p)` exit.
    #[inline]
    fn ntt_dif(&self, a: &mut [u64]) {
        let n = a.len();
        debug_assert!(n.is_power_of_two() && n <= self.roots_fwd.len());
        let p = self.p;
        let p2 = p << 1;

        #[inline(always)]
        fn r2p(x: u64, p2: u64) -> u64 {
            if x >= p2 { x - p2 } else { x }
        }

        let mut half = n >> 1;
        while half >= 4 {
            let q = half >> 1;
            let step = half << 1;
            let tw_2q = &self.roots_fwd[half..step];
            let tw_q = &self.roots_fwd[q..half];
            let mut i = 0usize;
            while i < n {
                unsafe {
                    for k in 0..q {
                        let x0 = *a.get_unchecked(i + k);
                        let x1 = *a.get_unchecked(i + k + q);
                        let x2 = *a.get_unchecked(i + k + half);
                        let x3 = *a.get_unchecked(i + k + half + q);
                        let (w1, w1s) = *tw_2q.get_unchecked(k);
                        let (w2, w2s) = *tw_2q.get_unchecked(k + q);
                        let (w0, w0s) = *tw_q.get_unchecked(k);

                        let t0 = r2p(x0 + x2, p2);
                        let t2 = mul_shoup_lazy(x0 + p2 - x2, w1, w1s, p);
                        let t1 = r2p(x1 + x3, p2);
                        let t3 = mul_shoup_lazy(x1 + p2 - x3, w2, w2s, p);

                        *a.get_unchecked_mut(i + k) = r2p(t0 + t1, p2);
                        *a.get_unchecked_mut(i + k + q) = mul_shoup_lazy(t0 + p2 - t1, w0, w0s, p);
                        *a.get_unchecked_mut(i + k + half) = r2p(t2 + t3, p2);
                        *a.get_unchecked_mut(i + k + half + q) =
                            mul_shoup_lazy(t2 + p2 - t3, w0, w0s, p);
                    }
                }
                i += step;
            }
            half >>= 2;
        }
        if half == 2 {
            let (w4, w4s) = self.roots_fwd[3];
            let mut i = 0usize;
            while i < n {
                unsafe {
                    let x0 = *a.get_unchecked(i);
                    let x1 = *a.get_unchecked(i + 1);
                    let x2 = *a.get_unchecked(i + 2);
                    let x3 = *a.get_unchecked(i + 3);
                    let t0 = r2p(x0 + x2, p2);
                    let t2 = r2p(x0 + p2 - x2, p2);
                    let t1 = r2p(x1 + x3, p2);
                    let t3 = mul_shoup_lazy(x1 + p2 - x3, w4, w4s, p);
                    let mut y0 = r2p(t0 + t1, p2);
                    if y0 >= p { y0 -= p; }
                    let mut y1 = r2p(t0 + p2 - t1, p2);
                    if y1 >= p { y1 -= p; }
                    let mut y2 = r2p(t2 + t3, p2);
                    if y2 >= p { y2 -= p; }
                    let mut y3 = r2p(t2 + p2 - t3, p2);
                    if y3 >= p { y3 -= p; }
                    *a.get_unchecked_mut(i) = y0;
                    *a.get_unchecked_mut(i + 1) = y1;
                    *a.get_unchecked_mut(i + 2) = y2;
                    *a.get_unchecked_mut(i + 3) = y3;
                }
                i += 4;
            }
        } else if half == 1 {
            let mut i = 0usize;
            while i < n {
                unsafe {
                    let u = *a.get_unchecked(i);
                    let v = *a.get_unchecked(i + 1);
                    let mut s = r2p(u + v, p2);
                    if s >= p { s -= p; }
                    let mut d = r2p(u + p2 - v, p2);
                    if d >= p { d -= p; }
                    *a.get_unchecked_mut(i) = s;
                    *a.get_unchecked_mut(i + 1) = d;
                }
                i += 2;
            }
        } else if n == 1 && a[0] >= p {
            a[0] -= p;
        }
    }

    /// Radix-4 Fused Cooley-Tukey inverse DIT NTT: bit-reversed order -> natural order
    /// (ZERO bit-reversal swaps, halves L1/L2 traffic!), keeping values lazily in `[0, 2*p)`!
    #[inline]
    fn ntt_dit(&self, a: &mut [u64]) {
        let n = a.len();
        debug_assert!(n.is_power_of_two() && n <= self.roots_inv.len());
        if n <= 1 {
            return;
        }
        let p = self.p;
        let p2 = p << 1;

        #[inline(always)]
        fn r2p(x: u64, p2: u64) -> u64 {
            if x >= p2 { x - p2 } else { x }
        }

        let mut half;
        if (n.trailing_zeros() & 1) == 1 {
            let mut i = 0usize;
            while i < n {
                unsafe {
                    let u = *a.get_unchecked(i);
                    let v = *a.get_unchecked(i + 1);
                    *a.get_unchecked_mut(i) = r2p(u + v, p2);
                    *a.get_unchecked_mut(i + 1) = r2p(u + p2 - v, p2);
                }
                i += 2;
            }
            half = 2;
        } else {
            let (w4i, w4is) = self.roots_inv[3];
            let mut i = 0usize;
            while i < n {
                unsafe {
                    let x0 = *a.get_unchecked(i);
                    let x1 = *a.get_unchecked(i + 1);
                    let x2 = *a.get_unchecked(i + 2);
                    let x3 = *a.get_unchecked(i + 3);
                    let t0 = r2p(x0 + x1, p2);
                    let t1 = r2p(x0 + p2 - x1, p2);
                    let t2 = r2p(x2 + x3, p2);
                    let t3 = r2p(x2 + p2 - x3, p2);
                    let v3 = mul_shoup_lazy(t3, w4i, w4is, p);
                    *a.get_unchecked_mut(i) = r2p(t0 + t2, p2);
                    *a.get_unchecked_mut(i + 2) = r2p(t0 + p2 - t2, p2);
                    *a.get_unchecked_mut(i + 1) = r2p(t1 + v3, p2);
                    *a.get_unchecked_mut(i + 3) = r2p(t1 + p2 - v3, p2);
                }
                i += 4;
            }
            half = 4;
        }

        while half < n {
            let q = half;
            let step2 = q << 1;
            let step4 = q << 2;
            let tw_q = &self.roots_inv[q..step2];
            let tw_2q = &self.roots_inv[step2..step4];
            let mut i = 0usize;
            while i < n {
                unsafe {
                    for k in 0..q {
                        let x0 = *a.get_unchecked(i + k);
                        let x1 = *a.get_unchecked(i + k + q);
                        let x2 = *a.get_unchecked(i + k + step2);
                        let x3 = *a.get_unchecked(i + k + step2 + q);
                        let (w0, w0s) = *tw_q.get_unchecked(k);
                        let (w1, w1s) = *tw_2q.get_unchecked(k);
                        let (w2, w2s) = *tw_2q.get_unchecked(k + q);

                        let u1 = mul_shoup_lazy(x1, w0, w0s, p);
                        let u3 = mul_shoup_lazy(x3, w0, w0s, p);
                        let t0 = r2p(x0 + u1, p2);
                        let t1 = r2p(x0 + p2 - u1, p2);
                        let t2 = r2p(x2 + u3, p2);
                        let t3 = r2p(x2 + p2 - u3, p2);

                        let v2 = mul_shoup_lazy(t2, w1, w1s, p);
                        let v3 = mul_shoup_lazy(t3, w2, w2s, p);
                        *a.get_unchecked_mut(i + k) = r2p(t0 + v2, p2);
                        *a.get_unchecked_mut(i + k + step2) = r2p(t0 + p2 - v2, p2);
                        *a.get_unchecked_mut(i + k + q) = r2p(t1 + v3, p2);
                        *a.get_unchecked_mut(i + k + step2 + q) = r2p(t1 + p2 - v3, p2);
                    }
                }
                i += step4;
            }
            half = step4;
        }
    }
}

/// Multi-prime NTT + Floating-Point Quotient CRT engine for Montgomery polynomials over `F_q`.
pub struct NttCrtCtx<const Q: usize> {
    mont_p: [u64; Q],
    mont_p_inv: u64,
    primes: Vec<NttPrimePlan<Q>>,
    /// `c_i_b1[i] = ((P / p_i) * 2^64 * R^{-1}) mod q` for 1-limb Montgomery REDC reconstruction!
    c_i_b1: Vec<Uint<Q>>,
    /// `kp_table[k] = (k * P * R^{-1}) mod q` for `k = 0..=num_primes`
    kp_table: Vec<Uint<Q>>,
}

impl<const Q: usize> NttCrtCtx<Q> {
    /// Build a multi-prime NTT + CRT context sufficient for exact `inner_k`-term inner-product
    /// polynomial matrix multiplication (`inner_k <= 1024`) up to order `max_d` over `F_q`.
    pub fn new(mont: &MontCtx<Q>, q_big: &BigUint, max_d: usize, inner_k: usize) -> Option<Self> {
        debug_assert!(inner_k <= 1024);
        // Max exact integer coeff <= inner_k * max_d * q^2; need P > 16 * X_max (extra margin).
        let q_bits = q_big.bit_len();
        let len_bits = (inner_k.max(8) * max_d.max(64)).ilog2() as usize + 1;
        let need_bits = 2 * q_bits + len_bits + 10;
        let num_primes = ((need_bits + 58) / 59).max(1);
        if num_primes > NTT_PRIMES.len() {
            return None;
        }
        let max_ntt_len = (2 * max_d.max(32)).next_power_of_two();
        if max_ntt_len > (1 << 28) {
            return None;
        }

        // Exact product P = prod_{i=0..num_primes} p_i
        let mut p_prod = BigUint::one();
        for &(p, _) in &NTT_PRIMES[..num_primes] {
            p_prod = p_prod.mul(&BigUint::from_u64(p));
        }

        // Precompute R^{-1} mod q and 2^64 * R^{-1} mod q where R = 2^{64 * Q}
        let r_mod_q = BigUint::one().shl(64 * Q).rem(q_big);
        let (g, r_inv_q) = r_mod_q.ext_gcd_mod(q_big);
        if !g.is_one() {
            return None;
        }
        let b64_mod_q = BigUint::one().shl(64).rem(q_big);
        let scale_b1 = b64_mod_q.mod_mul(&r_inv_q, q_big);

        let mut primes = Vec::with_capacity(num_primes);
        let mut c_i_b1 = Vec::with_capacity(num_primes);

        for &(p, prim_root) in &NTT_PRIMES[..num_primes] {
            let p_inv = mont_inv64(p);
            let p_big = BigUint::from_u64(p);
            let (p_i_quot, rem) = p_prod.div_rem(&p_big);
            debug_assert!(rem.is_zero());

            let p_i_mod_p = p_i_quot.rem(&p_big).to_u64().unwrap();
            let crt_w = mod_inv64(p_i_mod_p, p);

            let c_big = p_i_quot.rem(q_big).mod_mul(&scale_b1, q_big);
            c_i_b1.push(Uint::<Q>::from_biguint(&c_big));

            // limb_pow_r2[j] = 2^{64 * (j + 2)} mod p
            let r64_mod_p = ((1u128 << 64) % (p as u128)) as u64;
            let inv_r64_mod_p = mod_inv64(r64_mod_p, p);
            let crt_w_inv_r = (((crt_w as u128) * (inv_r64_mod_p as u128)) % (p as u128)) as u64;
            let mut cur = (((r64_mod_p as u128) * (r64_mod_p as u128)) % (p as u128)) as u64;
            let mut limb_pow_r2 = [0u64; Q];
            for j in 0..Q {
                limb_pow_r2[j] = cur;
                cur = (((cur as u128) * (r64_mod_p as u128)) % (p as u128)) as u64;
            }

            // Build Harvey-Shoup twiddle tables `(w, shoup(w))` (raw `< p`)!
            let mut roots_fwd = vec![(0u64, 0u64); max_ntt_len];
            let mut roots_inv = vec![(0u64, 0u64); max_ntt_len];
            let mut half = 1usize;
            while half < max_ntt_len {
                let step = (half << 1) as u64;
                let w_step = mod_pow64(prim_root, (p - 1) / step, p);
                let w_step_inv = mod_inv64(w_step, p);
                let mut wf = 1u64;
                let mut wi = 1u64;
                for k in 0..half {
                    roots_fwd[half + k] = (wf, shoup_precomp(wf, p));
                    roots_inv[half + k] = (wi, shoup_precomp(wi, p));
                    wf = (((wf as u128) * (w_step as u128)) % (p as u128)) as u64;
                    wi = (((wi as u128) * (w_step_inv as u128)) % (p as u128)) as u64;
                }
                half <<= 1;
            }

            primes.push(NttPrimePlan {
                p,
                p_inv,
                limb_pow_r2,
                crt_w_inv_r,
                inv_p_f64: 1.0 / (p as f64),
                roots_fwd,
                roots_inv,
            });
        }

        let p_mod_q = p_prod.rem(q_big);
        let p_rinv_q = p_mod_q.mod_mul(&r_inv_q, q_big);
        let mut kp_table = Vec::with_capacity(num_primes + 2);
        let mut cur_kp = BigUint::zero();
        for _ in 0..=(num_primes + 1) {
            kp_table.push(Uint::<Q>::from_biguint(&cur_kp));
            cur_kp = cur_kp.mod_add(&p_rinv_q, q_big);
        }

        Some(Self {
            mont_p: mont.p.limbs,
            mont_p_inv: mont.p_inv,
            primes,
            c_i_b1,
            kp_table,
        })
    }

    /// Reconstruct `X * R^{-1} mod q` from `y_i = (X * P_i^{-1}) mod p_i` via exact f64 quotient
    /// and a single 1-limb Montgomery REDC!
    #[inline(always)]
    fn crt_reconstruct(&self, y_vals: &[u64]) -> Uint<Q> {
        let m = self.primes.len();
        let mut acc = [0u64; 10];
        let mut f_sum = 0.0f64;

        for i in 0..m {
            let yi = y_vals[i];
            if yi == 0 {
                continue;
            }
            f_sum += (yi as f64) * self.primes[i].inv_p_f64;
            let yi128 = yi as u128;
            let c = &self.c_i_b1[i].limbs;
            let mut carry = 0u128;
            for j in 0..Q {
                let prod = yi128 * (c[j] as u128) + (acc[j] as u128) + carry;
                acc[j] = prod as u64;
                carry = prod >> 64;
            }
            let s = (acc[Q] as u128) + carry;
            acc[Q] = s as u64;
            acc[Q + 1] += (s >> 64) as u64;
        }

        // Keep `acc < 2^64 * q` (always already true when m <= 16; at most 1 sub for m = 17..18)
        let qm = &self.mont_p;
        if m >= 16 {
            loop {
                let ge_q = if acc[Q + 1] != 0 {
                    true
                } else {
                    let mut ge = true;
                    for j in (0..Q).rev() {
                        if acc[1 + j] != qm[j] {
                            ge = acc[1 + j] > qm[j];
                            break;
                        }
                    }
                    ge
                };
                if !ge_q {
                    break;
                }
                let mut borrow = 0u128;
                for j in 0..Q {
                    let lhs = acc[1 + j] as u128;
                    let rhs = (qm[j] as u128) + borrow;
                    if lhs < rhs {
                        acc[1 + j] = ((1u128 << 64) + lhs - rhs) as u64;
                        borrow = 1;
                    } else {
                        acc[1 + j] = (lhs - rhs) as u64;
                        borrow = 0;
                    }
                }
                acc[Q + 1] -= borrow as u64;
            }
        }

        // Single 1-limb Montgomery REDC: divides `acc` by 2^64 mod q
        let u = acc[0].wrapping_mul(self.mont_p_inv) as u128;
        let mut carry = ((acc[0] as u128) + u * (qm[0] as u128)) >> 64;
        let mut res = [0u64; Q];
        for j in 1..Q {
            let s = (acc[j] as u128) + u * (qm[j] as u128) + carry;
            res[j - 1] = s as u64;
            carry = s >> 64;
        }
        let top = (acc[Q] as u128) + carry;
        res[Q - 1] = top as u64;
        let hi_carry = (top >> 64) as u64;

        let (diff, borrow) = sub_raw(&res, qm);
        let red = if hi_carry != 0 || borrow == 0 {
            Uint { limbs: diff }
        } else {
            Uint { limbs: res }
        };

        // Subtract exact quotient term `k * P * R^{-1} mod q`
        let k = (f_sum + 0.5) as usize;
        let kp = &self.kp_table[k];
        let (sub_d, sub_b) = sub_raw(&red.limbs, &kp.limbs);
        if sub_b != 0 {
            let mut added = [0u64; Q];
            let mut c = 0u64;
            for j in 0..Q {
                let (x1, c1) = sub_d[j].overflowing_add(qm[j]);
                let (x2, c2) = x1.overflowing_add(c);
                added[j] = x2;
                c = (c1 as u64) + (c2 as u64);
            }
            Uint { limbs: added }
        } else {
            Uint { limbs: sub_d }
        }
    }

    /// Multiply an `R x K` polynomial matrix `A` (sliced to `[a_lo..a_hi)`) by a `K x K`
    /// polynomial matrix `B` (`K <= 16`), returning coefficients `[out_lo..out_hi)` of `(A_sub * B)[r][c]`!
    /// Uses middle-product circular convolution whenever `out_lo >= max_b_len - 1` to halve NTT size,
    /// and a SINGLE `ntt_redc` per `K`-term inner product (`K * p^2 < 16 * 2^60 * p = 2^64 * p`)!
    pub fn mat_mul<const R: usize, const K: usize>(
        &self,
        a: &[[Vec<Uint<Q>>; K]; R],
        a_lo: usize,
        a_hi: usize,
        b: &[[Vec<Uint<Q>>; K]; K],
        out_lo: usize,
        out_hi: usize,
        threads: usize,
    ) -> [[Vec<Uint<Q>>; K]; R] {
        debug_assert!(K <= 16);
        let mut max_a_len = 0usize;
        for r in 0..R {
            for k in 0..K {
                let end = a[r][k].len().min(a_hi);
                if end > a_lo {
                    max_a_len = max_a_len.max(end - a_lo);
                }
            }
        }
        let mut max_b_len = 0usize;
        for k in 0..K {
            for c in 0..K {
                max_b_len = max_b_len.max(b[k][c].len());
            }
        }
        let out_count = out_hi.saturating_sub(out_lo);
        if max_a_len == 0 || max_b_len == 0 || out_count == 0 {
            return std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        }

        // Exact non-aliasing NTT length (middle-product optimization when out_lo >= max_b_len - 1!)
        let full_len = max_a_len + max_b_len - 1;
        let ntt_len = if out_lo >= max_b_len - 1 {
            max_a_len.max(out_hi).next_power_of_two().max(2)
        } else {
            full_len.max(out_hi).next_power_of_two().max(2)
        };
        let actual_out = out_count.min(full_len.saturating_sub(out_lo));
        if actual_out == 0 {
            return std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        }

        let m = self.primes.len();
        // When `m < threads` (e.g. 6 primes on 10 M1 Max cores for 160-bit q!), flatten `(pi, k)`
        // for B and `(pi, r)` for A -> MatMul -> C across ALL `threads` cores (100% CPU utilization
        // AND zero `a_t` heap allocation since each row `r` stays hot in per-core L2 cache!).
        if threads > m && ntt_len >= 512 && R >= 4 {
            let total_bk = m * K;
            let mut b_k_all: Vec<(bool, Vec<u64>)> = (0..total_bk).map(|_| (false, Vec::new())).collect();
            let w_b = threads.min(total_bk);
            let chunk_b = (total_bk + w_b - 1) / w_b;
            thread::scope(|s| {
                for (tid, slot_chunk) in b_k_all.chunks_mut(chunk_b).enumerate() {
                    let start_idx = tid * chunk_b;
                    s.spawn(move || {
                        let mut tmp = vec![0u64; ntt_len];
                        for (off, slot) in slot_chunk.iter_mut().enumerate() {
                            let idx = start_idx + off;
                            let pi = idx / K;
                            let k = idx % K;
                            let plan = &self.primes[pi];
                            let mut any_nz = false;
                            for c in 0..K {
                                if !b[k][c].is_empty() {
                                    any_nz = true;
                                    break;
                                }
                            }
                            if !any_nz {
                                continue;
                            }
                            let mut bk_buf = vec![0u64; ntt_len * K];
                            for c in 0..K {
                                if !b[k][c].is_empty() {
                                    tmp.fill(0);
                                    for (t, v) in b[k][c].iter().enumerate() {
                                        if !v.is_zero() {
                                            tmp[t] = plan.uint_to_mont(v);
                                        }
                                    }
                                    plan.ntt_dif(&mut tmp);
                                    for t in 0..ntt_len {
                                        bk_buf[t * K + c] = tmp[t];
                                    }
                                }
                            }
                            *slot = (true, bk_buf);
                        }
                    });
                }
            });

            let scale_params: Vec<(u64, u64)> = self
                .primes
                .iter()
                .map(|plan| {
                    let inv_n = mod_inv64(ntt_len as u64, plan.p);
                    let sf = (((inv_n as u128) * (plan.crt_w_inv_r as u128)) % (plan.p as u128)) as u64;
                    (sf, shoup_precomp(sf, plan.p))
                })
                .collect();

            let total_mr = m * R;
            let mut y_rows: Vec<Vec<u64>> = (0..total_mr).map(|_| Vec::new()).collect();
            let w_r = threads.min(total_mr);
            let chunk_r = (total_mr + w_r - 1) / w_r;
            let b_k_ref = &b_k_all;
            let sp_ref = &scale_params;
            thread::scope(|s| {
                for (tid, y_chunk) in y_rows.chunks_mut(chunk_r).enumerate() {
                    let start_idx = tid * chunk_r;
                    s.spawn(move || {
                        let mut tmp = vec![0u64; ntt_len];
                        let mut a_t = vec![0u64; ntt_len * K];
                        let c_stride = ntt_len + 8;
                        let mut c_row = vec![0u64; K * c_stride];
                        const TILE: usize = 64;
                        let mut acc = [[0u128; K]; TILE];

                        for (off, y_slot) in y_chunk.iter_mut().enumerate() {
                            let idx = start_idx + off;
                            let pi = idx / R;
                            let r = idx % R;
                            let plan = &self.primes[pi];
                            let p = plan.p;
                            let p_inv = plan.p_inv;
                            let (scale_final, scale_shoup) = sp_ref[pi];

                            let mut row_nz = false;
                            for k in 0..K {
                                if a[r][k].len().min(a_hi) > a_lo {
                                    row_nz = true;
                                    break;
                                }
                            }
                            let mut row_out = vec![0u64; K * actual_out];
                            if !row_nz {
                                *y_slot = row_out;
                                continue;
                            }
                            a_t.fill(0);
                            for k in 0..K {
                                let end = a[r][k].len().min(a_hi);
                                if end > a_lo {
                                    tmp.fill(0);
                                    for (t, v) in a[r][k][a_lo..end].iter().enumerate() {
                                        if !v.is_zero() {
                                            tmp[t] = plan.uint_to_mont(v);
                                        }
                                    }
                                    plan.ntt_dif(&mut tmp);
                                    for t in 0..ntt_len {
                                        a_t[t * K + k] = tmp[t];
                                    }
                                }
                            }

                            let mut t0 = 0usize;
                            while t0 < ntt_len {
                                let t_end = (t0 + TILE).min(ntt_len);
                                let t_cnt = t_end - t0;
                                for dt in 0..t_cnt {
                                    acc[dt] = [0u128; K];
                                }
                                for k in 0..K {
                                    let (knz, ref bk_buf) = b_k_ref[pi * K + k];
                                    if !knz {
                                        continue;
                                    }
                                    for dt in 0..t_cnt {
                                        let ak = a_t[(t0 + dt) * K + k];
                                        if ak == 0 {
                                            continue;
                                        }
                                        let ak128 = ak as u128;
                                        let b_row = &bk_buf[(t0 + dt) * K..(t0 + dt + 1) * K];
                                        for c in 0..K {
                                            acc[dt][c] += ak128 * (b_row[c] as u128);
                                        }
                                    }
                                }
                                for c in 0..K {
                                    let dst = &mut c_row[c * c_stride + t0..c * c_stride + t_end];
                                    for dt in 0..t_cnt {
                                        dst[dt] = ntt_redc(acc[dt][c], p, p_inv);
                                    }
                                }
                                t0 = t_end;
                            }

                            for c in 0..K {
                                let col_buf = &mut c_row[c * c_stride..c * c_stride + ntt_len];
                                plan.ntt_dit(col_buf);
                                let dst = &mut row_out[c * actual_out..(c + 1) * actual_out];
                                for t in 0..actual_out {
                                    let mut v = mul_shoup_lazy(
                                        col_buf[out_lo + t],
                                        scale_final,
                                        scale_shoup,
                                        p,
                                    );
                                    if v >= p {
                                        v -= p;
                                    }
                                    dst[t] = v;
                                }
                            }
                            *y_slot = row_out;
                        }
                    });
                }
            });

            // 4. Parallel CRT reconstruction mod q directly from `y_rows[pi * R + r]`!
            let total_cells = R * K;
            let n_workers = threads.min(total_cells).max(1);
            let mut flat = vec![Vec::new(); total_cells];
            let chunk = (total_cells + n_workers - 1) / n_workers;
            let y_ref = &y_rows;
            thread::scope(|s| {
                for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
                    let base_cell = tid * chunk;
                    s.spawn(move || {
                        let mut y_buf = [0u64; 18];
                        for (off, dst) in out_chunk.iter_mut().enumerate() {
                            let cell = base_cell + off;
                            let r = cell / K;
                            let c = cell % K;
                            let col_off = c * actual_out;
                            let mut poly = Vec::with_capacity(actual_out);
                            for t in 0..actual_out {
                                let mut any_nz = false;
                                for pi in 0..m {
                                    let y = y_ref[pi * R + r][col_off + t];
                                    y_buf[pi] = y;
                                    if y != 0 {
                                        any_nz = true;
                                    }
                                }
                                if any_nz {
                                    poly.push(self.crt_reconstruct(&y_buf[..m]));
                                } else {
                                    poly.push(Uint::<Q>::ZERO);
                                }
                            }
                            while let Some(last) = poly.last() {
                                if last.is_zero() {
                                    poly.pop();
                                } else {
                                    break;
                                }
                            }
                            *dst = poly;
                        }
                    });
                }
            });

            let mut iter = flat.into_iter();
            return std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()));
        }

        let run_prime = |pi: usize| -> Vec<u64> {
            let plan = &self.primes[pi];
            let p = plan.p;
            let p_inv = plan.p_inv;

            // 1. Forward DIF NTT of all R*K entries of A_sub + transpose into L1-friendly a_t[(r*ntt_len + t)*K + k]!
            let mut a_t = vec![0u64; R * ntt_len * K];
            let mut a_row_nz = [false; R];
            let mut tmp = vec![0u64; ntt_len];
            for r in 0..R {
                for k in 0..K {
                    let end = a[r][k].len().min(a_hi);
                    if end > a_lo {
                        a_row_nz[r] = true;
                        tmp.fill(0);
                        for (t, v) in a[r][k][a_lo..end].iter().enumerate() {
                            if !v.is_zero() {
                                tmp[t] = plan.uint_to_mont(v);
                            }
                        }
                        plan.ntt_dif(&mut tmp);
                        let r_base = r * ntt_len * K;
                        for t in 0..ntt_len {
                            a_t[r_base + t * K + k] = tmp[t];
                        }
                    }
                }
            }

            // 2. Forward DIF NTT of all K*K entries of B + transpose into contiguous b_t[(t*K + k)*K + c]!
            let mut b_t = vec![0u64; ntt_len * K * K];
            let mut b_k_nz = [false; K];
            for k in 0..K {
                for c in 0..K {
                    if !b[k][c].is_empty() {
                        b_k_nz[k] = true;
                        tmp.fill(0);
                        for (t, v) in b[k][c].iter().enumerate() {
                            if !v.is_zero() {
                                tmp[t] = plan.uint_to_mont(v);
                            }
                        }
                        plan.ntt_dif(&mut tmp);
                        let kc = k * K + c;
                        for t in 0..ntt_len {
                            b_t[t * (K * K) + kc] = tmp[t];
                        }
                    }
                }
            }

            // 3. L1-Cache-Local Pointwise R x K * K x K MatMul (ZERO TLB/cache thrashing,
            //    1 single REDC per K-term inner product!) + Inverse DIT NTT + Shoup unscale!
            let inv_n = mod_inv64(ntt_len as u64, p);
            let scale_final = (((inv_n as u128) * (plan.crt_w_inv_r as u128)) % (p as u128)) as u64;
            let scale_shoup = shoup_precomp(scale_final, p);
            let mut y_out = vec![0u64; R * K * actual_out];
            // Pad stride by +8 to eliminate power-of-2 L1 cache-set aliasing across K streams!
            let c_stride = ntt_len + 8;
            let mut c_row = vec![0u64; K * c_stride];
            const TILE: usize = 64;
            let mut c_tile = [[0u64; K]; TILE];

            for r in 0..R {
                if !a_row_nz[r] {
                    continue;
                }
                let r_base = r * ntt_len * K;
                let mut t0 = 0usize;
                while t0 < ntt_len {
                    let t_end = (t0 + TILE).min(ntt_len);
                    let t_cnt = t_end - t0;
                    for dt in 0..t_cnt {
                        let t = t0 + dt;
                        let mut acc = [0u128; K];
                        let a_rt = &a_t[r_base + t * K..r_base + (t + 1) * K];
                        let b_base = t * (K * K);
                        for k in 0..K {
                            if !b_k_nz[k] {
                                continue;
                            }
                            let ak = a_rt[k];
                            if ak == 0 {
                                continue;
                            }
                            let ak128 = ak as u128;
                            let b_row = &b_t[b_base + k * K..b_base + (k + 1) * K];
                            for c in 0..K {
                                acc[c] += ak128 * (b_row[c] as u128);
                            }
                        }
                        for c in 0..K {
                            c_tile[dt][c] = ntt_redc(acc[c], p, p_inv);
                        }
                    }
                    // Burst-copy L1 tile into per-column NTT buffers (zero cache-set conflict!)
                    for c in 0..K {
                        let dst = &mut c_row[c * c_stride + t0..c * c_stride + t_end];
                        for dt in 0..t_cnt {
                            dst[dt] = c_tile[dt][c];
                        }
                    }
                    t0 = t_end;
                }

                for c in 0..K {
                    let col_buf = &mut c_row[c * c_stride..c * c_stride + ntt_len];
                    plan.ntt_dit(col_buf);
                    let dst = &mut y_out[(r * K + c) * actual_out..(r * K + c + 1) * actual_out];
                    for t in 0..actual_out {
                        let mut v = mul_shoup_lazy(col_buf[out_lo + t], scale_final, scale_shoup, p);
                        if v >= p {
                            v -= p;
                        }
                        dst[t] = v;
                    }
                }
            }
            y_out
        };

        // Run all `m` primes in parallel whenever `ntt_len >= 128`!
        let prime_results: Vec<Vec<u64>> = if threads > 1 && ntt_len >= 128 && m > 1 {
            let mut slots: Vec<Vec<u64>> = (0..m).map(|_| Vec::new()).collect();
            thread::scope(|s| {
                for (pi, slot) in slots.iter_mut().enumerate() {
                    s.spawn(move || {
                        *slot = run_prime(pi);
                    });
                }
            });
            slots
        } else {
            (0..m).map(run_prime).collect()
        };

        // 4. Parallel CRT reconstruction mod q across R*K output polynomials!
        let total_cells = R * K;
        let reconstruct_cell = |cell: usize| -> Vec<Uint<Q>> {
            let base = cell * actual_out;
            let mut poly = Vec::with_capacity(actual_out);
            let mut y_buf = [0u64; 18];
            for t in 0..actual_out {
                let mut any_nz = false;
                for pi in 0..m {
                    let y = prime_results[pi][base + t];
                    y_buf[pi] = y;
                    if y != 0 {
                        any_nz = true;
                    }
                }
                if any_nz {
                    poly.push(self.crt_reconstruct(&y_buf[..m]));
                } else {
                    poly.push(Uint::<Q>::ZERO);
                }
            }
            while let Some(last) = poly.last() {
                if last.is_zero() {
                    poly.pop();
                } else {
                    break;
                }
            }
            poly
        };

        let cells: Vec<Vec<Uint<Q>>> = if threads > 1 && ntt_len >= 512 {
            let n_workers = threads.min(total_cells).max(1);
            let mut flat = vec![Vec::new(); total_cells];
            let chunk = (total_cells + n_workers - 1) / n_workers;
            thread::scope(|s| {
                for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
                    let base = tid * chunk;
                    s.spawn(move || {
                        for (off, dst) in out_chunk.iter_mut().enumerate() {
                            *dst = reconstruct_cell(base + off);
                        }
                    });
                }
            });
            flat
        } else {
            (0..total_cells).map(reconstruct_cell).collect()
        };

        let mut iter = cells.into_iter();
        std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
    }

    /// Dynamic-dimension multi-prime Harvey-Shoup NTT + CRT polynomial matrix multiply:
    /// multiplies flat row-major `A` (`r_rows x k_inner`, sliced to `[a_lo..a_hi)`) by
    /// `B` (`k_inner x c_cols`), returning flat row-major `r_rows x c_cols` coefficients
    /// `[out_lo..out_hi)`!
    ///
    /// Supports arbitrary `r_rows`, `k_inner <= 256`, `c_cols` (for Coppersmith Asymmetric
    /// `(M > B)` `PM-Basis`!), computing ONLY ONE forward NTT on `A`, ONE on `B`, ONE inverse
    /// NTT on `C`, and chunking `ntt_redc` every 16 inner terms (zero `u128` overflow!).
    #[allow(clippy::too_many_arguments)]
    pub fn mat_mul_dyn(
        &self,
        a: &[Vec<Uint<Q>>],
        r_rows: usize,
        k_inner: usize,
        a_lo: usize,
        a_hi: usize,
        b: &[Vec<Uint<Q>>],
        c_cols: usize,
        out_lo: usize,
        out_hi: usize,
        threads: usize,
    ) -> Vec<Vec<Uint<Q>>> {
        debug_assert_eq!(a.len(), r_rows * k_inner);
        debug_assert_eq!(b.len(), k_inner * c_cols);
        let total_cells = r_rows * c_cols;
        let out_count = out_hi.saturating_sub(out_lo);
        if total_cells == 0 || k_inner == 0 || out_count == 0 {
            return vec![Vec::new(); total_cells];
        }

        let mut max_a_len = 0usize;
        for p in a {
            let end = p.len().min(a_hi);
            if end > a_lo {
                max_a_len = max_a_len.max(end - a_lo);
            }
        }
        let mut max_b_len = 0usize;
        for p in b {
            max_b_len = max_b_len.max(p.len());
        }
        if max_a_len == 0 || max_b_len == 0 {
            return vec![Vec::new(); total_cells];
        }

        // Exact non-aliasing NTT length (middle-product circular convolution when out_lo >= max_b_len - 1)
        let full_len = max_a_len + max_b_len - 1;
        let ntt_len = if out_lo >= max_b_len - 1 {
            max_a_len.max(out_hi).next_power_of_two().max(2)
        } else {
            full_len.max(out_hi).next_power_of_two().max(2)
        };
        let actual_out = out_count.min(full_len.saturating_sub(out_lo));
        if actual_out == 0 {
            return vec![Vec::new(); total_cells];
        }

        // Large-degree Metal GPU PM-Basis NTT offload (Q=3, ntt_len >= 16384, >= 16 matrix cells):
        // Streams 12..14 exact 31-bit NTT primes inside ONE Metal command buffer with on-GPU 2x2
        // register-tiled GEMM + Q8.56 fixed-point CRT + single 1-limb Montgomery REDC!
        #[cfg(target_os = "macos")]
        {
            let ov = GPU_PM_NTT_MIN_N_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
            let gpu_min_n = if ov != 0 {
                ov
            } else {
                std::env::var("DSARHO_GPU_PM_NTT_MIN_N")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(16_384)
            };
            if Q == 3
                && ntt_len >= gpu_min_n
                && ntt_len <= (1 << 23)
                && total_cells >= 16
                && std::env::var_os("DSARHO_NO_GPU_PM_NTT").is_none()
            {
                let q_big = BigUint::from_limbs_slice(&self.mont_p);
                // SAFETY: Q == 3 guarantees `Vec<Uint<Q>>` has identical layout to `Vec<Uint<3>>`.
                let a_q3: &[Vec<Uint<3>>] = unsafe {
                    std::slice::from_raw_parts(a.as_ptr() as *const Vec<Uint<3>>, a.len())
                };
                let b_q3: &[Vec<Uint<3>>] = unsafe {
                    std::slice::from_raw_parts(b.as_ptr() as *const Vec<Uint<3>>, b.len())
                };
                if let Some(gpu_flat) = crate::metal::ntt_gpu::try_pm_ntt_mat_mul_q3(
                    &q_big,
                    self.mont_p_inv,
                    a_q3,
                    r_rows,
                    k_inner,
                    a_lo,
                    a_hi,
                    b_q3,
                    c_cols,
                    out_lo,
                    out_hi,
                    threads,
                ) {
                    // SAFETY: Q == 3 guarantees identical memory layout for Vec<Vec<Uint<Q>>>.
                    let mut md = std::mem::ManuallyDrop::new(gpu_flat);
                    return unsafe {
                        Vec::from_raw_parts(md.as_mut_ptr() as *mut Vec<Uint<Q>>, md.len(), md.capacity())
                    };
                }
            }
        }

        let m = self.primes.len();
        let scale_params: Vec<(u64, u64)> = self
            .primes
            .iter()
            .map(|plan| {
                let inv_n = mod_inv64(ntt_len as u64, plan.p);
                let sf = (((inv_n as u128) * (plan.crt_w_inv_r as u128)) % (plan.p as u128)) as u64;
                (sf, shoup_precomp(sf, plan.p))
            })
            .collect();

        // 1. Forward DIF NTT of B across `(pi, k)` on ALL `threads` cores -> `b_k_all[pi * k_inner + k]`
        //    layout per `(pi, k)`: `[t * c_cols + c]` (contiguous inner c-vector for SIMD/L1!)
        let total_bk = m * k_inner;
        let mut b_k_all: Vec<(bool, Vec<u64>)> = (0..total_bk).map(|_| (false, Vec::new())).collect();
        let w_b = if threads > 1 && ntt_len >= 64 {
            threads.min(total_bk).max(1)
        } else {
            1
        };
        let fill_bk_slot = |idx: usize, slot: &mut (bool, Vec<u64>), tmp: &mut [u64]| {
            let pi = idx / k_inner;
            let k = idx % k_inner;
            let plan = &self.primes[pi];
            let b_row = &b[k * c_cols..(k + 1) * c_cols];
            if !b_row.iter().any(|p| !p.is_empty()) {
                return;
            }
            let mut bk_buf = vec![0u64; ntt_len * c_cols];
            for (c, poly) in b_row.iter().enumerate() {
                if !poly.is_empty() {
                    tmp.fill(0);
                    for (t, v) in poly.iter().enumerate() {
                        if !v.is_zero() {
                            tmp[t] = plan.uint_to_mont(v);
                        }
                    }
                    plan.ntt_dif(tmp);
                    for t in 0..ntt_len {
                        bk_buf[t * c_cols + c] = tmp[t];
                    }
                }
            }
            *slot = (true, bk_buf);
        };
        if w_b > 1 {
            let chunk_b = (total_bk + w_b - 1) / w_b;
            thread::scope(|s| {
                for (tid, slot_chunk) in b_k_all.chunks_mut(chunk_b).enumerate() {
                    let start_idx = tid * chunk_b;
                    s.spawn(move || {
                        let mut tmp = vec![0u64; ntt_len];
                        for (off, slot) in slot_chunk.iter_mut().enumerate() {
                            fill_bk_slot(start_idx + off, slot, &mut tmp);
                        }
                    });
                }
            });
        } else {
            let mut tmp = vec![0u64; ntt_len];
            for (idx, slot) in b_k_all.iter_mut().enumerate() {
                fill_bk_slot(idx, slot, &mut tmp);
            }
        }

        // 2. Forward DIF NTT of A + 16-term chunked single-REDC MatMul + Inverse DIT NTT across `(pi, r)`!
        let total_mr = m * r_rows;
        let mut y_rows: Vec<Vec<u64>> = (0..total_mr).map(|_| Vec::new()).collect();
        let w_r = if threads > 1 && ntt_len >= 64 {
            threads.min(total_mr).max(1)
        } else {
            1
        };
        let b_k_ref = &b_k_all;
        let sp_ref = &scale_params;
        const TILE: usize = 64;

        let run_mr_chunk = |start_idx: usize, y_chunk: &mut [Vec<u64>]| {
            let mut tmp = vec![0u64; ntt_len];
            let mut a_t = vec![0u64; ntt_len * k_inner];
            let mut a_k_nz = vec![false; k_inner];
            let c_stride = ntt_len + 8;
            let mut c_row = vec![0u64; c_cols * c_stride];
            let mut acc = vec![0u128; TILE * c_cols];

            for (off, y_slot) in y_chunk.iter_mut().enumerate() {
                let idx = start_idx + off;
                let pi = idx / r_rows;
                let r = idx % r_rows;
                let plan = &self.primes[pi];
                let p = plan.p;
                let p_inv = plan.p_inv;
                let (scale_final, scale_shoup) = sp_ref[pi];

                let a_row = &a[r * k_inner..(r + 1) * k_inner];
                let row_nz = a_row.iter().any(|poly| poly.len().min(a_hi) > a_lo);
                let mut row_out = vec![0u64; c_cols * actual_out];
                if !row_nz {
                    *y_slot = row_out;
                    continue;
                }

                a_t.fill(0);
                a_k_nz.fill(false);
                for (k, poly) in a_row.iter().enumerate() {
                    let end = poly.len().min(a_hi);
                    if end > a_lo {
                        a_k_nz[k] = true;
                        tmp.fill(0);
                        for (t, v) in poly[a_lo..end].iter().enumerate() {
                            if !v.is_zero() {
                                tmp[t] = plan.uint_to_mont(v);
                            }
                        }
                        plan.ntt_dif(&mut tmp);
                        for t in 0..ntt_len {
                            a_t[t * k_inner + k] = tmp[t];
                        }
                    }
                }

                let mut t0 = 0usize;
                while t0 < ntt_len {
                    let t_end = (t0 + TILE).min(ntt_len);
                    let t_cnt = t_end - t0;
                    // Flush ntt_redc every 16 inner terms so acc < 16 * p^2 < 2^64 * p ALWAYS!
                    let mut k0 = 0usize;
                    while k0 < k_inner {
                        let k_end = (k0 + 16).min(k_inner);
                        acc[..t_cnt * c_cols].fill(0);
                        for k in k0..k_end {
                            if !a_k_nz[k] {
                                continue;
                            }
                            let (knz, ref bk_buf) = b_k_ref[pi * k_inner + k];
                            if !knz {
                                continue;
                            }
                            for dt in 0..t_cnt {
                                let ak = a_t[(t0 + dt) * k_inner + k];
                                if ak == 0 {
                                    continue;
                                }
                                let ak128 = ak as u128;
                                let b_slice = &bk_buf[(t0 + dt) * c_cols..(t0 + dt + 1) * c_cols];
                                let acc_slice = &mut acc[dt * c_cols..(dt + 1) * c_cols];
                                for c in 0..c_cols {
                                    acc_slice[c] += ak128 * (b_slice[c] as u128);
                                }
                            }
                        }
                        if k0 == 0 {
                            for c in 0..c_cols {
                                let dst = &mut c_row[c * c_stride + t0..c * c_stride + t_end];
                                for dt in 0..t_cnt {
                                    dst[dt] = ntt_redc(acc[dt * c_cols + c], p, p_inv);
                                }
                            }
                        } else {
                            for c in 0..c_cols {
                                let dst = &mut c_row[c * c_stride + t0..c * c_stride + t_end];
                                for dt in 0..t_cnt {
                                    let red = ntt_redc(acc[dt * c_cols + c], p, p_inv);
                                    dst[dt] = ntt_add(dst[dt], red, p);
                                }
                            }
                        }
                        k0 = k_end;
                    }
                    t0 = t_end;
                }

                for c in 0..c_cols {
                    let col_buf = &mut c_row[c * c_stride..c * c_stride + ntt_len];
                    plan.ntt_dit(col_buf);
                    let dst = &mut row_out[c * actual_out..(c + 1) * actual_out];
                    for t in 0..actual_out {
                        let mut v = mul_shoup_lazy(col_buf[out_lo + t], scale_final, scale_shoup, p);
                        if v >= p {
                            v -= p;
                        }
                        dst[t] = v;
                    }
                }
                *y_slot = row_out;
            }
        };

        if w_r > 1 {
            let chunk_r = (total_mr + w_r - 1) / w_r;
            thread::scope(|s| {
                for (tid, y_chunk) in y_rows.chunks_mut(chunk_r).enumerate() {
                    let start_idx = tid * chunk_r;
                    s.spawn(move || run_mr_chunk(start_idx, y_chunk));
                }
            });
        } else {
            run_mr_chunk(0, &mut y_rows);
        }

        // 3. Parallel CRT reconstruction mod q across all `r_rows * c_cols` output polynomials!
        let mut flat = vec![Vec::new(); total_cells];
        let y_ref = &y_rows;
        let reconstruct_chunk = |base_cell: usize, out_chunk: &mut [Vec<Uint<Q>>]| {
            let mut y_buf = [0u64; 18];
            for (off, dst) in out_chunk.iter_mut().enumerate() {
                let cell = base_cell + off;
                let r = cell / c_cols;
                let c = cell % c_cols;
                let col_off = c * actual_out;
                let mut poly = Vec::with_capacity(actual_out);
                for t in 0..actual_out {
                    let mut any_nz = false;
                    for pi in 0..m {
                        let y = y_ref[pi * r_rows + r][col_off + t];
                        y_buf[pi] = y;
                        if y != 0 {
                            any_nz = true;
                        }
                    }
                    if any_nz {
                        poly.push(self.crt_reconstruct(&y_buf[..m]));
                    } else {
                        poly.push(Uint::<Q>::ZERO);
                    }
                }
                while let Some(last) = poly.last() {
                    if last.is_zero() {
                        poly.pop();
                    } else {
                        break;
                    }
                }
                *dst = poly;
            }
        };

        if threads > 1 && total_cells >= 4 && actual_out >= 32 {
            let n_workers = threads.min(total_cells).max(1);
            let chunk = (total_cells + n_workers - 1) / n_workers;
            thread::scope(|s| {
                for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
                    let base = tid * chunk;
                    s.spawn(move || reconstruct_chunk(base, out_chunk));
                }
            });
        } else {
            reconstruct_chunk(0, &mut flat);
        }

        flat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn test_ntt_for_q<const Q: usize>(q_str: &str) {
        let q = BigUint::parse(q_str).unwrap();
        let mont = MontCtx::<Q>::new(&q);
        let ctx = NttCrtCtx::<Q>::new(&mont, &q, 128, 8).expect("NttCrtCtx::new failed");
        let mut rng = Rng::from_seed(0x977_C87 ^ (Q as u64));

        // Random 4x8 A (len 95) and 8x8 B (len 41)
        let a: [[Vec<Uint<Q>>; 8]; 4] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                (0..95)
                    .map(|_| mont.to_mont(&Uint::<Q>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
        });
        let b: [[Vec<Uint<Q>>; 8]; 8] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                (0..41)
                    .map(|_| mont.to_mont(&Uint::<Q>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
        });

        // 1. Test full multiply [0..135)
        let got_full = ctx.mat_mul::<4, 8>(&a, 0, 95, &b, 0, 135, 4);
        for r in 0..4 {
            for c in 0..8 {
                let mut expected = vec![BigUint::zero(); 135];
                for k in 0..8 {
                    for (i, av) in a[r][k].iter().enumerate() {
                        let ab = mont.from_mont(av).to_biguint();
                        for (j, bv) in b[k][c].iter().enumerate() {
                            let bb = mont.from_mont(bv).to_biguint();
                            expected[i + j] = expected[i + j].mod_add(&ab.mod_mul(&bb, &q), &q);
                        }
                    }
                }
                while expected.last().map_or(false, |v| v.is_zero()) {
                    expected.pop();
                }
                let got_big: Vec<BigUint> = got_full[r][c]
                    .iter()
                    .map(|v| mont.from_mont(v).to_biguint())
                    .collect();
                assert_eq!(got_big, expected, "full NTT mismatch for Q={}, cell=({},{})", Q, r, c);
            }
        }

        // 2. Test middle-product sliced multiply (d1 = 48, d = 95, i_min = 48 - 40 = 8, shift = 40, d2 = 47)
        let got_mid = ctx.mat_mul::<4, 8>(&a, 8, 95, &b, 40, 40 + 47, 4);
        for r in 0..4 {
            for c in 0..8 {
                let full_slice: Vec<Uint<Q>> = (48..95)
                    .map(|t| got_full[r][c].get(t).copied().unwrap_or(Uint::<Q>::ZERO))
                    .collect();
                let mut trimmed = full_slice;
                while trimmed.last().map_or(false, |v| v.is_zero()) {
                    trimmed.pop();
                }
                assert_eq!(got_mid[r][c], trimmed, "middle-product NTT mismatch for Q={}", Q);
            }
        }
    }

    #[test]
    fn test_ntt_crt_all_limb_widths() {
        // Q = 1 (61-bit prime), Q = 2 (118-bit prime), Q = 3 (160-bit prime), Q = 4 (255-bit prime)
        test_ntt_for_q::<1>("2305843009213693951");
        test_ntt_for_q::<2>("332306998946228968225951765070086139");
        test_ntt_for_q::<3>("1461501637330902918203684832716283019655932542983");
        test_ntt_for_q::<4>("57896044618658097711785492504343953926634992332820282019728792003956564819949");
    }

    #[test]
    fn test_ntt_mat_mul_dyn_exact_large_k() {
        // Test K = 36 (> 16, forces 3-chunk ntt_redc flush!) over 160-bit prime q (Q = 3)
        let q = BigUint::parse("1461501637330902918203684832716283019655932542983").unwrap();
        let mont = MontCtx::<3>::new(&q);
        let ctx = NttCrtCtx::<3>::new(&mont, &q, 128, 36).expect("NttCrtCtx::new(K=36) failed");
        let mut rng = Rng::from_seed(0xD74_3636);

        let r_rows = 6usize;
        let k_inner = 36usize;
        let c_cols = 8usize;
        let a: Vec<Vec<Uint<3>>> = (0..r_rows * k_inner)
            .map(|_| {
                (0..65)
                    .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
            .collect();
        let b: Vec<Vec<Uint<3>>> = (0..k_inner * c_cols)
            .map(|_| {
                (0..29)
                    .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
            .collect();

        let got_full = ctx.mat_mul_dyn(&a, r_rows, k_inner, 0, 65, &b, c_cols, 0, 93, 4);
        for r in 0..r_rows {
            for c in 0..c_cols {
                let mut exp = vec![BigUint::zero(); 93];
                for k in 0..k_inner {
                    for (i, av) in a[r * k_inner + k].iter().enumerate() {
                        let ab = mont.from_mont(av).to_biguint();
                        for (j, bv) in b[k * c_cols + c].iter().enumerate() {
                            let bb = mont.from_mont(bv).to_biguint();
                            exp[i + j] = exp[i + j].mod_add(&ab.mod_mul(&bb, &q), &q);
                        }
                    }
                }
                while exp.last().map_or(false, |v| v.is_zero()) {
                    exp.pop();
                }
                let got_big: Vec<BigUint> = got_full[r * c_cols + c]
                    .iter()
                    .map(|v| mont.from_mont(v).to_biguint())
                    .collect();
                assert_eq!(got_big, exp, "mat_mul_dyn full mismatch at ({},{})", r, c);
            }
        }

        // Verify middle-product circular convolution slice [d1=32..65), i_min=32-28=4, shift=28, d2=33
        let got_mid = ctx.mat_mul_dyn(&a, r_rows, k_inner, 4, 65, &b, c_cols, 28, 28 + 33, 4);
        for r in 0..r_rows {
            for c in 0..c_cols {
                let mut exp_slice: Vec<Uint<3>> = (32..65)
                    .map(|t| got_full[r * c_cols + c].get(t).copied().unwrap_or(Uint::<3>::ZERO))
                    .collect();
                while exp_slice.last().map_or(false, |v| v.is_zero()) {
                    exp_slice.pop();
                }
                assert_eq!(got_mid[r * c_cols + c], exp_slice, "mat_mul_dyn mid mismatch at ({},{})", r, c);
            }
        }

        // Verify K = 288 (> 256, for Deep Asymmetric Coppersmith DSABW3 M=256, B=32 -> s_tot=288!)
        let ctx288 = NttCrtCtx::<3>::new(&mont, &q, 32, 288).expect("NttCrtCtx::new(K=288) failed");
        let a288: Vec<Vec<Uint<3>>> = (0..2 * 288)
            .map(|_| {
                (0..12)
                    .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
            .collect();
        let b288: Vec<Vec<Uint<3>>> = (0..288 * 2)
            .map(|_| {
                (0..9)
                    .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_nonzero_below(&q, &mut rng))))
                    .collect()
            })
            .collect();
        let got288 = ctx288.mat_mul_dyn(&a288, 2, 288, 0, 12, &b288, 2, 0, 20, 4);
        for r in 0..2 {
            for c in 0..2 {
                let mut exp = vec![BigUint::zero(); 20];
                for k in 0..288 {
                    for (i, av) in a288[r * 288 + k].iter().enumerate() {
                        let ab = mont.from_mont(av).to_biguint();
                        for (j, bv) in b288[k * 2 + c].iter().enumerate() {
                            let bb = mont.from_mont(bv).to_biguint();
                            exp[i + j] = exp[i + j].mod_add(&ab.mod_mul(&bb, &q), &q);
                        }
                    }
                }
                while exp.last().map_or(false, |v| v.is_zero()) {
                    exp.pop();
                }
                let got_big: Vec<BigUint> = got288[r * 2 + c]
                    .iter()
                    .map(|v| mont.from_mont(v).to_biguint())
                    .collect();
                assert_eq!(got_big, exp, "mat_mul_dyn K=288 mismatch at ({},{})", r, c);
            }
        }
    }
}
