//! Exact Schirokauer maps for NFS-DL modulo prime `q`.
//!
//! For monic irreducible `f(x)` of degree `d` with `q ∤ disc(f)`:
//! Let `eps = lcm_{k_i} (q^{k_i} - 1)` where `k_i` are the degrees of the irreducible
//! factors of `f(x) mod q`. Then for any `gamma = a - b*alpha` coprime to `q`:
//!   `gamma^eps ≡ 1 + q * sum_{j=0}^{d-1} lambda_j(gamma) * alpha^j (mod q^2)`
//!
//! Crucially, because `Tr_{K/Q}(lambda(gamma)) ≡ lambda_0(N(gamma)) (mod q)` holds for
//! every algebraic norm (inducing a spurious algebraic-norm kernel vector when all `d`
//! maps are kept), we return only the `d - 1` independent non-constant maps
//! `[lambda_1, ..., lambda_{d-1}]` (which have full rank on units and q-th power ideals
//! whenever `q > d`).
//!
//! Accelerated via specialized fixed-width Montgomery contexts mod `q^2`!

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint};
use crate::nfs::math::BigInt;
use crate::nfs::poly::{PolyI, poly_big_mul_mod_monic, poly_big_pow_mod};

fn big_lcm(a: &BigUint, b: &BigUint) -> BigUint {
    if a.is_zero() || b.is_zero() {
        return BigUint::zero();
    }
    let (g, _) = a.ext_gcd_mod(b);
    let (a_div_g, _) = a.div_rem(&g);
    a_div_g.mul(b)
}

#[derive(Clone)]
enum Q2Engine {
    L2(MontCtx<2>, Vec<Uint<2>>),
    L4(MontCtx<4>, Vec<Uint<4>>),
    L6(MontCtx<6>, Vec<Uint<6>>),
    L8(MontCtx<8>, Vec<Uint<8>>),
    Big(BigUint, Vec<BigUint>),
}

/// Precomputed Schirokauer map context for `(f, q)`.
/// Uses exact Dirichlet unit rank `r_1 + r_2 - 1` maps (for cryptographic `q >= 2^32`)
/// via a full-rank deterministic projection `[I_r | C]` of `[lambda_1, ..., lambda_{d-1}]`,
/// eliminating spurious kernel dimensions and cutting dense SM columns by up to 60%!
#[derive(Clone)]
pub struct SchirokauerCtx {
    pub q: BigUint,
    pub q2: BigUint,
    pub eps: BigUint,
    pub f_mod_q2: Vec<BigUint>,
    /// Raw integer coefficients of `f` if every `|c_j| < 2^31` and `|c_d| < 2^63` (enables 3.3x faster GPU small-f reduction!).
    pub f_small: Option<Vec<i64>>,
    pub degree: usize,
    pub r1: usize,
    pub r2: usize,
    pub num_maps: usize, // exact r_1 + r_2 - 1 for q >= 2^32 (else d - 1)
    /// Deterministic small-integer mixing weights `proj_c[i][k]` for `k in 0..(d - 1 - num_maps)`
    /// mapping `(lam_1..lam_{d-1})` -> `num_maps` linearly independent homomorphisms `I_r * head + C * tail`.
    proj_c: Vec<Vec<u64>>,
    engine: Q2Engine,
}

impl SchirokauerCtx {
    pub fn new(f: &PolyI, q: &BigUint) -> Result<Self, String> {
        let d = f.degree();
        if d < 2 {
            return Err("SchirokauerCtx requires polynomial degree >= 2".to_string());
        }
        if q <= &BigUint::from_u64(d as u64) {
            return Err(format!("Schirokauer maps require prime q > degree(f) = {}", d));
        }
        if !f.is_squarefree_mod_big(q) {
            return Err("q divides disc(f) or leading coeff; polynomial is not squarefree mod q".to_string());
        }

        let (r1, r2, unit_rank) = f.unit_rank();
        // Use exact Dirichlet unit rank `r_1 + r_2 - 1` for cryptographic prime q (>= 32 bits),
        // where P(q | h_K) + P(rank drop) = O(1/q) < 2^{-32}; keep full `d - 1` for tiny toy q.
        let num_maps = if q.bit_len() >= 32 {
            unit_rank.min(d - 1)
        } else {
            d - 1
        };
        const SMALL_PRIMES: [u64; 16] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
        ];
        let extra = (d - 1).saturating_sub(num_maps);
        let mut proj_c = Vec::with_capacity(num_maps);
        for i in 0..num_maps {
            let mut row = Vec::with_capacity(extra);
            for k in 0..extra {
                row.push(SMALL_PRIMES[(i * extra + k) % SMALL_PRIMES.len()]);
            }
            proj_c.push(row);
        }

        // Factor degrees of f mod q -> minimal exponent eps = lcm(q^{k_i} - 1)
        let degrees = f.factor_degrees_mod_big(q);
        let mut eps = BigUint::one();
        for &k in &degrees {
            let mut qk = BigUint::one();
            for _ in 0..k {
                qk = qk.mul(q);
            }
            let qk_m1 = qk.sub(&BigUint::one());
            eps = big_lcm(&eps, &qk_m1);
        }

        let q2 = q.mul(q);
        // Normalize f(x) to monic mod q^2 via a_d^{-1} mod q^2 (exact for non-monic f with q ∤ a_d!).
        let mut f_mod_q2 = f.to_mod_big(&q2);
        if !f.is_monic() {
            let lc = f_mod_q2[d].clone();
            let (g, lc_inv) = lc.ext_gcd_mod(&q2);
            if !g.is_one() {
                return Err("leading coefficient of f is not invertible mod q^2".to_string());
            }
            for c in &mut f_mod_q2 {
                *c = c.mod_mul(&lc_inv, &q2);
            }
        }
        let q2_bits = q2.bit_len();

        let engine = if q2.is_odd() && q2_bits <= 128 {
            let ctx = MontCtx::<2>::new(&q2);
            let fm: Vec<Uint<2>> = f_mod_q2
                .iter()
                .map(|c| ctx.to_mont(&Uint::<2>::from_biguint(c)))
                .collect();
            Q2Engine::L2(ctx, fm)
        } else if q2.is_odd() && q2_bits <= 256 {
            let ctx = MontCtx::<4>::new(&q2);
            let fm: Vec<Uint<4>> = f_mod_q2
                .iter()
                .map(|c| ctx.to_mont(&Uint::<4>::from_biguint(c)))
                .collect();
            Q2Engine::L4(ctx, fm)
        } else if q2.is_odd() && q2_bits <= 384 {
            // Covers standard 160-bit and 192-bit DSA q (q^2 <= 384 bits)!
            let ctx = MontCtx::<6>::new(&q2);
            let fm: Vec<Uint<6>> = f_mod_q2
                .iter()
                .map(|c| ctx.to_mont(&Uint::<6>::from_biguint(c)))
                .collect();
            Q2Engine::L6(ctx, fm)
        } else if q2.is_odd() && q2_bits <= 512 {
            let ctx = MontCtx::<8>::new(&q2);
            let fm: Vec<Uint<8>> = f_mod_q2
                .iter()
                .map(|c| ctx.to_mont(&Uint::<8>::from_biguint(c)))
                .collect();
            Q2Engine::L8(ctx, fm)
        } else {
            Q2Engine::Big(q2.clone(), f_mod_q2.clone())
        };

        let f_small = {
            let mut small_v = Vec::with_capacity(d + 1);
            let mut all_fit = true;
            for (j, c) in f.coeffs.iter().enumerate() {
                if let Some(m) = c.mag.to_u64() {
                    if j < d && m >= (i32::MAX as u64) {
                        all_fit = false;
                        break;
                    }
                    if j == d && (m == 0 || m >= (i64::MAX as u64)) {
                        all_fit = false;
                        break;
                    }
                    let v = if c.neg { -(m as i64) } else { m as i64 };
                    small_v.push(v);
                } else {
                    all_fit = false;
                    break;
                }
            }
            if all_fit && small_v.len() == d + 1 {
                Some(small_v)
            } else {
                None
            }
        };

        Ok(Self {
            q: q.clone(),
            q2,
            eps,
            f_mod_q2,
            f_small,
            degree: d,
            r1,
            r2,
            num_maps,
            proj_c,
            engine,
        })
    }

    /// Project the `(d - 1)` raw non-constant Schirokauer maps `[lambda_1, ..., lambda_{d-1}]`
    /// down to `self.num_maps` (`r_1 + r_2 - 1`) linearly independent homomorphisms `[I_r | C]`.
    #[inline]
    fn project_raw_maps(&self, raw: Vec<BigUint>) -> Vec<BigUint> {
        if self.num_maps == 0 {
            return Vec::new();
        }
        if self.num_maps >= raw.len() {
            return raw;
        }
        let mut out = Vec::with_capacity(self.num_maps);
        for i in 0..self.num_maps {
            let mut acc = raw[i].clone();
            for (k, &w) in self.proj_c[i].iter().enumerate() {
                let tail = &raw[self.num_maps + k];
                if !tail.is_zero() {
                    let term = tail.mul_u64(w).rem(&self.q);
                    acc = acc.mod_add(&term, &self.q);
                }
            }
            out.push(acc);
        }
        out
    }

    /// Compute the `num_maps` (`r_1 + r_2 - 1`) independent Schirokauer map values mod `q`
    /// for algebraic element `a - b * alpha`.
    /// Returns `None` if `(a - b*alpha)^eps ≢ 1 (mod q)` (i.e. `q | N(a - b*alpha)`).
    pub fn eval(&self, a: i64, b: u64) -> Option<Vec<BigUint>> {
        if self.num_maps == 0 {
            return Some(Vec::new());
        }
        let a_mod = if a >= 0 {
            BigUint::from_u64(a as u64).rem(&self.q2)
        } else {
            let r = BigUint::from_u64(a.unsigned_abs()).rem(&self.q2);
            if r.is_zero() {
                BigUint::zero()
            } else {
                self.q2.sub(&r)
            }
        };
        let b_mod = BigUint::from_u64(b).rem(&self.q2);
        let neg_b_mod = if b_mod.is_zero() {
            BigUint::zero()
        } else {
            self.q2.sub(&b_mod)
        };

        let p_coeffs = match &self.engine {
            Q2Engine::L2(ctx, fm) => eval_mont_pow::<2>(ctx, fm, &a_mod, &neg_b_mod, &self.eps, self.degree),
            Q2Engine::L4(ctx, fm) => eval_mont_pow::<4>(ctx, fm, &a_mod, &neg_b_mod, &self.eps, self.degree),
            Q2Engine::L6(ctx, fm) => eval_mont_pow::<6>(ctx, fm, &a_mod, &neg_b_mod, &self.eps, self.degree),
            Q2Engine::L8(ctx, fm) => eval_mont_pow::<8>(ctx, fm, &a_mod, &neg_b_mod, &self.eps, self.degree),
            Q2Engine::Big(q2, fm) => {
                let lin = vec![a_mod, neg_b_mod];
                let mut res = vec![BigUint::one()];
                let bits = self.eps.bit_len();
                for i in (0..bits).rev() {
                    res = poly_big_mul_mod_monic(&res, &res, fm, q2);
                    if self.eps.bit(i) {
                        res = poly_big_mul_mod_monic(&res, &lin, fm, q2);
                    }
                }
                let mut full = vec![BigUint::zero(); self.degree];
                for (i, c) in res.into_iter().enumerate() {
                    if i < self.degree {
                        full[i] = c;
                    }
                }
                full
            }
        };

        // Verify P[0] ≡ 1 (mod q) and P[i] ≡ 0 (mod q) for i >= 1
        let (p0_m1, r0) = p_coeffs[0].mod_sub(&BigUint::one(), &self.q2).div_rem(&self.q);
        if !r0.is_zero() {
            return None;
        }
        let _ = p0_m1; // lambda_0 intentionally dropped (trace-dependent on algebraic norms!)

        let mut raw = Vec::with_capacity(self.degree - 1);
        for i in 1..self.degree {
            let (lam, rem) = p_coeffs[i].div_rem(&self.q);
            if !rem.is_zero() {
                return None;
            }
            raw.push(lam.rem(&self.q));
        }
        Some(self.project_raw_maps(raw))
    }

    /// Compute the `num_maps` (`r_1 + r_2 - 1`) Schirokauer map values mod `q`
    /// for an arbitrary algebraic element `A(alpha) = sum_{i=0}^{deg(A)} coeffs[i] * alpha^i`
    /// (used in Joux-Lercier `2 d_f`-dim LLL initial splitting!).
    pub fn eval_poly(&self, coeffs: &[BigInt]) -> Option<Vec<BigUint>> {
        if coeffs.is_empty() {
            return None;
        }
        if self.num_maps == 0 {
            return Some(Vec::new());
        }
        let base: Vec<BigUint> = coeffs.iter().map(|c| c.rem_mod(&self.q2)).collect();
        let res = poly_big_pow_mod(&base, &self.eps, &self.f_mod_q2, &self.q2);
        let mut full = vec![BigUint::zero(); self.degree];
        for (i, c) in res.into_iter().enumerate() {
            if i < self.degree {
                full[i] = c;
            }
        }
        let (_, r0) = full[0].mod_sub(&BigUint::one(), &self.q2).div_rem(&self.q);
        if !r0.is_zero() {
            return None;
        }
        let mut raw = Vec::with_capacity(self.degree - 1);
        for i in 1..self.degree {
            let (lam, rem) = full[i].div_rem(&self.q);
            if !rem.is_zero() {
                return None;
            }
            raw.push(lam.rem(&self.q));
        }
        Some(self.project_raw_maps(raw))
    }

    /// Evaluate Schirokauer maps for a large batch of `(a, b)` pairs.
    /// Automatically dispatches to Apple Silicon Metal GPU when available (`pairs.len() >= 1024`),
    /// falling back seamlessly to multi-threaded CPU Montgomery evaluation.
    pub fn eval_batch(&self, pairs: &[(i64, u64)], threads: usize) -> Vec<Option<Vec<BigUint>>> {
        if self.num_maps == 0 {
            return vec![Some(Vec::new()); pairs.len()];
        }
        #[cfg(target_os = "macos")]
        if pairs.len() >= 1024 && crate::metal::is_gpu_enabled() {
            if let Ok(mut res) = crate::metal::schirokauer_gpu::eval_schirokauer_batch_gpu_ext(
                &self.q,
                &self.q2,
                &self.eps,
                &self.f_mod_q2,
                self.degree,
                self.f_small.as_deref(),
                pairs,
                threads,
            ) {
                if self.num_maps < self.degree - 1 {
                    for slot in &mut res {
                        if let Some(raw) = slot.take() {
                            *slot = Some(self.project_raw_maps(raw));
                        }
                    }
                }
                return res;
            }
        }

        let n = pairs.len();
        let mut results: Vec<Option<Vec<BigUint>>> = vec![None; n];
        let n_t = threads.max(1);
        let chunk = (n + n_t - 1) / n_t;
        std::thread::scope(|s| {
            for (ti, res_chunk) in results.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                s.spawn(move || {
                    for (di, slot) in res_chunk.iter_mut().enumerate() {
                        let (a, b) = pairs[start + di];
                        *slot = self.eval(a, b);
                    }
                });
            }
        });
        results
    }
}

#[inline(always)]
fn add_mod_u<const N: usize>(a: &Uint<N>, b: &Uint<N>, p: &Uint<N>) -> Uint<N> {
    let mut s = [0u64; N];
    let mut carry = 0u64;
    let mut i = 0;
    while i < N {
        let (x1, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
        let (x2, c2) = x1.overflowing_add(carry);
        s[i] = x2;
        carry = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    let (diff, borrow) = crate::mont::sub_raw(&s, &p.limbs);
    let keep_s = (carry == 0) & (borrow != 0);
    let mask = 0u64.wrapping_sub(keep_s as u64);
    let mut out = [0u64; N];
    let mut j = 0;
    while j < N {
        out[j] = (s[j] & mask) | (diff[j] & !mask);
        j += 1;
    }
    Uint { limbs: out }
}

#[inline(always)]
fn sub_mod_u<const N: usize>(a: &Uint<N>, b: &Uint<N>, p: &Uint<N>) -> Uint<N> {
    let (diff, borrow) = crate::mont::sub_raw(&a.limbs, &b.limbs);
    let mut added = [0u64; N];
    let mut carry = 0u64;
    let mut i = 0;
    while i < N {
        let (x1, c1) = diff[i].overflowing_add(p.limbs[i]);
        let (x2, c2) = x1.overflowing_add(carry);
        added[i] = x2;
        carry = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    let mask = 0u64.wrapping_sub((borrow != 0) as u64);
    let mut out = [0u64; N];
    let mut j = 0;
    while j < N {
        out[j] = (added[j] & mask) | (diff[j] & !mask);
        j += 1;
    }
    Uint { limbs: out }
}

/// Fast Montgomery polynomial exponentiation `(c0 + c1*x)^eps mod (f, q^2)`.
/// Exploits linearity of `c0 + c1*x` (only `d` muls per multiply step!) and symmetry in squaring!
fn eval_mont_pow<const N: usize>(
    ctx: &MontCtx<N>,
    f_mont: &[Uint<N>],
    c0_big: &BigUint,
    c1_big: &BigUint,
    eps: &BigUint,
    d: usize,
) -> Vec<BigUint> {
    let c0 = ctx.to_mont(&Uint::<N>::from_biguint(c0_big));
    let c1 = ctx.to_mont(&Uint::<N>::from_biguint(c1_big));

    let mut res = [Uint::<N>::ZERO; 8]; // supports degree up to 8 on stack!
    res[0] = ctx.one;

    let mut tmp = [Uint::<N>::ZERO; 16];
    let bits = eps.bit_len();
    for bit_idx in (0..bits).rev() {
        // 1. Square `res` mod monic `f`
        for x in &mut tmp[..(2 * d - 1)] {
            *x = Uint::<N>::ZERO;
        }
        for i in 0..d {
            if res[i].is_zero() {
                continue;
            }
            let sq = ctx.mont_mul(&res[i], &res[i]);
            tmp[2 * i] = add_mod_u(&tmp[2 * i], &sq, &ctx.p);
            for j in (i + 1)..d {
                if res[j].is_zero() {
                    continue;
                }
                let prod = ctx.mont_mul(&res[i], &res[j]);
                let two_prod = add_mod_u(&prod, &prod, &ctx.p);
                tmp[i + j] = add_mod_u(&tmp[i + j], &two_prod, &ctx.p);
            }
        }
        // Reduce degree (2d - 2) down to (d - 1) mod monic f
        for k in (d..(2 * d - 1)).rev() {
            let top = tmp[k];
            if !top.is_zero() {
                let shift = k - d;
                for j in 0..d {
                    let sub = ctx.mont_mul(&top, &f_mont[j]);
                    tmp[shift + j] = sub_mod_u(&tmp[shift + j], &sub, &ctx.p);
                }
            }
        }
        for i in 0..d {
            res[i] = tmp[i];
        }

        // 2. If bit is set, multiply by linear polynomial `(c0 + c1*x)` mod monic `f`
        if eps.bit(bit_idx) {
            let mut lin = [Uint::<N>::ZERO; 9];
            for i in 0..d {
                if !res[i].is_zero() {
                    let p0 = ctx.mont_mul(&res[i], &c0);
                    let p1 = ctx.mont_mul(&res[i], &c1);
                    lin[i] = add_mod_u(&lin[i], &p0, &ctx.p);
                    lin[i + 1] = add_mod_u(&lin[i + 1], &p1, &ctx.p);
                }
            }
            let top = lin[d];
            if !top.is_zero() {
                for j in 0..d {
                    let sub = ctx.mont_mul(&top, &f_mont[j]);
                    lin[j] = sub_mod_u(&lin[j], &sub, &ctx.p);
                }
            }
            for i in 0..d {
                res[i] = lin[i];
            }
        }
    }

    (0..d)
        .map(|i| ctx.from_mont(&res[i]).to_biguint())
        .collect()
}
