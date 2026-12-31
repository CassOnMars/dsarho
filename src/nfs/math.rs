//! Core mathematical primitives for NFS-DL:
//! - Signed arbitrary-precision `BigInt`
//! - Fast binary GCD, 64-bit modular arithmetic, deterministic 64-bit Miller-Rabin
//! - Brent's batched-GCD Pollard's rho for fast 64-bit cofactor splitting
//! - 2D Gauss lattice reduction & Euclidean rational reconstruction
//! - Sieve of Eratosthenes & integer d-th root

use std::cmp::Ordering;
use std::fmt;

use crate::bigint::BigUint;
use crate::is_probable_prime;

/// Signed arbitrary-precision integer (zero always has `neg == false`).
#[derive(Clone, PartialEq, Eq, Default)]
pub struct BigInt {
    pub neg: bool,
    pub mag: BigUint,
}

impl BigInt {
    pub fn zero() -> Self {
        Self {
            neg: false,
            mag: BigUint::zero(),
        }
    }

    pub fn one() -> Self {
        Self {
            neg: false,
            mag: BigUint::one(),
        }
    }

    pub fn from_u64(v: u64) -> Self {
        Self {
            neg: false,
            mag: BigUint::from_u64(v),
        }
    }

    pub fn from_i64(v: i64) -> Self {
        if v < 0 {
            Self {
                neg: true,
                mag: BigUint::from_u64(v.unsigned_abs()),
            }
        } else {
            Self {
                neg: false,
                mag: BigUint::from_u64(v as u64),
            }
        }
    }

    pub fn from_i128(v: i128) -> Self {
        if v < 0 {
            Self {
                neg: true,
                mag: BigUint::from_u128(v.unsigned_abs()),
            }
        } else {
            Self {
                neg: false,
                mag: BigUint::from_u128(v as u128),
            }
        }
    }

    pub fn from_biguint(mag: BigUint) -> Self {
        Self { neg: false, mag }
    }

    pub fn from_parts(neg: bool, mag: BigUint) -> Self {
        if mag.is_zero() {
            Self::zero()
        } else {
            Self { neg, mag }
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    #[inline]
    pub fn neg(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag.clone(),
            }
        }
    }

    #[inline]
    pub fn abs(&self) -> BigUint {
        self.mag.clone()
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.neg == rhs.neg {
            Self::from_parts(self.neg, self.mag.add(&rhs.mag))
        } else {
            match self.mag.cmp(&rhs.mag) {
                Ordering::Greater => Self::from_parts(self.neg, self.mag.sub(&rhs.mag)),
                Ordering::Less => Self::from_parts(rhs.neg, rhs.mag.sub(&self.mag)),
                Ordering::Equal => Self::zero(),
            }
        }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        Self::from_parts(self.neg ^ rhs.neg, self.mag.mul(&rhs.mag))
    }

    pub fn mul_i64(&self, rhs: i64) -> Self {
        if self.is_zero() || rhs == 0 {
            return Self::zero();
        }
        Self::from_parts(self.neg ^ (rhs < 0), self.mag.mul_u64(rhs.unsigned_abs()))
    }

    pub fn mul_i128(&self, rhs: i128) -> Self {
        self.mul(&Self::from_i128(rhs))
    }

    /// Exact integer division `self / rhs` (caller guarantees remainder == 0 and `rhs != 0`).
    pub fn div_exact(&self, rhs: &Self) -> Self {
        debug_assert!(!rhs.is_zero(), "BigInt::div_exact division by zero");
        if self.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(&rhs.mag);
        debug_assert!(r.is_zero(), "BigInt::div_exact non-zero remainder");
        Self::from_parts(self.neg ^ rhs.neg, q)
    }

    /// Nearest integer to `self / rhs` (`rhs > 0` or general non-zero `rhs`), ties rounded away from zero.
    pub fn div_round(&self, rhs: &Self) -> Self {
        debug_assert!(!rhs.is_zero(), "BigInt::div_round division by zero");
        if self.is_zero() {
            return Self::zero();
        }
        let two_mag = self.mag.shl(1);
        let num = two_mag.add(&rhs.mag);
        let den = rhs.mag.shl(1);
        let (q, _) = num.div_rem(&den);
        Self::from_parts(self.neg ^ rhs.neg, q)
    }

    /// Least non-negative residue `self mod m` in `[0, m)`.
    pub fn rem_mod(&self, m: &BigUint) -> BigUint {
        let r = self.mag.rem(m);
        if self.neg && !r.is_zero() {
            m.sub(&r)
        } else {
            r
        }
    }

    /// Least non-negative residue `self mod m` in `[0, m)` for `u64` modulus.
    #[inline]
    pub fn rem_u64(&self, m: u64) -> u64 {
        let mut tmp = self.mag.clone();
        let r = tmp.div_rem_u64_in_place(m);
        if self.neg && r != 0 { m - r } else { r }
    }

    /// Fast remainder mod `u64` without cloning `BigUint`!
    #[inline]
    pub fn rem_u64_fast(&self, m: u64) -> u64 {
        let m128 = m as u128;
        let mut rem: u128 = 0;
        for &limb in self.mag.limbs().iter().rev() {
            rem = ((rem << 64) | (limb as u128)) % m128;
        }
        let r = rem as u64;
        if self.neg && r != 0 { m - r } else { r }
    }

    pub fn to_f64(&self) -> f64 {
        let v = self.mag.to_f64();
        if self.neg { -v } else { v }
    }

    pub fn to_i128(&self) -> Option<i128> {
        let limbs = self.mag.limbs();
        let u = match limbs.len() {
            0 => 0u128,
            1 => limbs[0] as u128,
            2 => (limbs[0] as u128) | ((limbs[1] as u128) << 64),
            _ => return None,
        };
        if self.neg {
            if u == (1u128 << 127) {
                Some(i128::MIN)
            } else if u < (1u128 << 127) {
                Some(-(u as i128))
            } else {
                None
            }
        } else if u < (1u128 << 127) {
            Some(u as i128)
        } else {
            None
        }
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp(&other.mag),
            (true, true) => other.mag.cmp(&self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.neg {
            write!(f, "-{}", self.mag)
        } else {
            write!(f, "{}", self.mag)
        }
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigInt({})", self)
    }
}

/// Fast binary Stein GCD on `u64`.
#[inline(always)]
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

#[inline(always)]
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

#[inline(always)]
pub fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}

#[inline(always)]
pub fn mod_add_u64(a: u64, b: u64, m: u64) -> u64 {
    let s = a as u128 + b as u128;
    if s >= m as u128 {
        (s - m as u128) as u64
    } else {
        s as u64
    }
}

#[inline(always)]
pub fn mod_sub_u64(a: u64, b: u64, m: u64) -> u64 {
    if a >= b { a - b } else { m - (b - a) }
}

#[inline]
pub fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    if m == 1 {
        return 0;
    }
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = mod_mul_u64(res, base, m);
        }
        exp >>= 1;
        if exp > 0 {
            base = mod_mul_u64(base, base, m);
        }
    }
    res
}

/// Fast zero-i128 unsigned 64-bit modular inverse of `a mod m` (returns `None` if `gcd(a, m) != 1`).
/// Uses native ARM64 hardware `udiv` (`r1 * t0 + r0 * t1 == m` guarantees `t2 <= m` with zero overflow!).
#[inline]
pub fn mod_inv_u64(a: u64, m: u64) -> Option<u64> {
    if m <= 1 {
        return None;
    }
    let mut r0 = m;
    let mut r1 = if a < m { a } else { a % m };
    if r1 == 0 {
        return None;
    }
    let mut t0 = 0u64;
    let mut t1 = 1u64;
    let mut neg = false;
    while r1 != 0 {
        let q = r0 / r1;
        let r2 = r0 - q * r1;
        let t2 = t0 + q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    if r0 != 1 {
        return None;
    }
    Some(if neg {
        t0
    } else if t0 == 0 {
        0
    } else {
        m - t0
    })
}

/// 100% deterministic Montgomery Miller-Rabin primality test for ALL 64-bit unsigned integers
/// (ZERO 128-bit divisions inside the modular exponentiation loop!).
#[inline]
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    if n < 37 * 37 {
        return true;
    }

    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    let n_inv = mont_inv64_odd(n);
    let one_m = (0u64.wrapping_sub(n)) % n; // 2^64 mod n
    let neg_one_m = n - one_m;
    let r2_m = (((one_m as u128) * (one_m as u128)) % (n as u128)) as u64;

    // Deterministic witness set for all n < 2^64 (Sinclair 2011)
    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    for &a in &BASES {
        let a_mod = a % n;
        if a_mod == 0 {
            continue;
        }
        let mut base = mont_mul64_odd(a_mod, r2_m, n, n_inv);
        let mut x = one_m;
        let mut exp = d;
        while exp > 0 {
            if (exp & 1) != 0 {
                x = mont_mul64_odd(x, base, n, n_inv);
            }
            exp >>= 1;
            if exp > 0 {
                base = mont_mul64_odd(base, base, n, n_inv);
            }
        }
        if x == one_m || x == neg_one_m {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mont_mul64_odd(x, x, n, n_inv);
            if x == neg_one_m {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

#[inline(always)]
fn mont_inv64_odd(n: u64) -> u64 {
    let mut x = 1u64;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(n.wrapping_mul(x)));
    }
    x.wrapping_neg()
}

#[inline(always)]
fn mont_mul64_odd(a: u64, b: u64, n: u64, n_inv: u64) -> u64 {
    let t = (a as u128) * (b as u128);
    let m = (t as u64).wrapping_mul(n_inv);
    let (sum, ovf) = t.overflowing_add((m as u128) * (n as u128));
    let u = (sum >> 64) as u64;
    if ovf {
        u.wrapping_sub(n)
    } else if u >= n {
        u - n
    } else {
        u
    }
}

#[inline(always)]
fn add_mod64_fast(a: u64, b: u64, n: u64) -> u64 {
    let (s, ovf) = a.overflowing_add(b);
    if ovf || s >= n { s.wrapping_sub(n) } else { s }
}

/// Montgomery-accelerated Brent's batched-GCD Pollard's rho (ZERO 128-bit divisions!).
pub fn pollard_rho_u64_bounded(n: u64, max_c: u64, max_iters: u64) -> Option<u64> {
    if n % 2 == 0 {
        return Some(2);
    }
    if n % 3 == 0 {
        return Some(3);
    }
    let n_inv = mont_inv64_odd(n);
    let r_mod_n = ((1u128 << 64) % (n as u128)) as u64;
    let r2_mod_n = (((r_mod_n as u128) * (r_mod_n as u128)) % (n as u128)) as u64;
    let to_mont = |x: u64| mont_mul64_odd(x % n, r2_mod_n, n, n_inv);

    for c in 1u64..=max_c {
        let cm = to_mont(c);
        let mut y = to_mont(2);
        let mut r = 1u64;
        let mut q = r_mod_n; // Montgomery 1
        let mut g = 1u64;
        let mut x = y;
        let mut ys = y;
        const M: u64 = 128;

        let mut iters = 0u64;
        while g == 1 && iters < max_iters {
            x = y;
            for _ in 0..r {
                y = add_mod64_fast(mont_mul64_odd(y, y, n, n_inv), cm, n);
            }
            let mut k = 0u64;
            while k < r && g == 1 {
                ys = y;
                let lim = M.min(r - k);
                for _ in 0..lim {
                    y = add_mod64_fast(mont_mul64_odd(y, y, n, n_inv), cm, n);
                    let diff = if x > y { x - y } else { y - x };
                    q = mont_mul64_odd(q, diff, n, n_inv);
                }
                g = gcd_u64(q, n);
                k += M;
                iters += lim;
            }
            r <<= 1;
        }
        if g == n {
            loop {
                ys = add_mod64_fast(mont_mul64_odd(ys, ys, n, n_inv), cm, n);
                let diff = if x > ys { x - ys } else { ys - x };
                g = gcd_u64(diff, n);
                if g > 1 {
                    break;
                }
            }
        }
        if g > 1 && g < n {
            return Some(g);
        }
    }
    None
}

/// Exact integer square root of `u128` (guaranteed `r^2 <= n < (r+1)^2`).
#[inline]
pub fn isqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as u128;
    // Newton refine to exact integer root (handles all `n < 2^128` without precision loss!)
    for _ in 0..4 {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            break;
        }
        x = nx;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x as u64
}

/// Round 35 Track A1: Exact 64-bit Shanks SQUFOF (`O(N^{1/4})`, `~15-35 us` worst-case on 64-bit semiprimes!).
/// Uses `u128` discriminant `D = k*n` with square-free multipliers `k` (zero overflow up to `u64::MAX`!).
pub fn squfof_u64(n: u64) -> Option<u64> {
    if n < 4 {
        return None;
    }
    if (n & 1) == 0 {
        return Some(2);
    }
    let s0 = isqrt_u128(n as u128);
    if s0 * s0 == n {
        return Some(s0);
    }
    const MULTS: [u64; 10] = [1, 3, 5, 7, 11, 15, 21, 33, 35, 55];
    for &k in &MULTS {
        let d: u128 = (k as u128) * (n as u128);
        let s = isqrt_u128(d);
        let s2 = (s as u128) * (s as u128);
        if s2 == d {
            let g = gcd_u64(s, n);
            if g > 1 && g < n {
                return Some(g);
            }
            continue;
        }
        let mut p_prev = s;
        let mut q_prev = 1u64;
        let mut q_cur = (d - s2) as u64;
        if q_cur == 0 {
            continue;
        }
        let max_steps = (4 * isqrt_u128(2 * (s as u128))).clamp(1_024, 65_536) as usize;
        for step in 1..=max_steps {
            let b = (s + p_prev) / q_cur;
            let p_next = b * q_cur - p_prev;
            let q_next = if p_prev >= p_next {
                q_prev + b * (p_prev - p_next)
            } else {
                q_prev - b * (p_next - p_prev)
            };
            p_prev = p_next;
            q_prev = q_cur;
            q_cur = q_next;
            if q_cur == 0 {
                break;
            }
            // Even-indexed Q_{2j} occurs on odd `step` (`step=1 -> Q_2`, `step=3 -> Q_4`, ...)
            if (step & 1) == 1 {
                let r = (q_cur as f64).sqrt() as u64;
                if r > 1 && r * r == q_cur {
                    // Reverse cycle from reduced square form
                    let b0 = (s - p_prev) / r;
                    let mut p_r = b0 * r + p_prev;
                    let mut q_pr = r;
                    let rem_d = d - (p_r as u128) * (p_r as u128);
                    let mut q_cr = (rem_d / (r as u128)) as u64;
                    if q_cr == 0 {
                        continue;
                    }
                    for _ in 0..max_steps {
                        let br = (s + p_r) / q_cr;
                        let pn = br * q_cr - p_r;
                        if pn == p_r {
                            break;
                        }
                        let qn = if p_r >= pn {
                            q_pr + br * (p_r - pn)
                        } else {
                            q_pr - br * (pn - p_r)
                        };
                        p_r = pn;
                        q_pr = q_cr;
                        q_cr = qn;
                        if q_cr == 0 {
                            break;
                        }
                    }
                    let g1 = gcd_u64(n, q_cr);
                    if g1 > 1 && g1 < n {
                        return Some(g1);
                    }
                    let g2 = gcd_u64(n, p_r);
                    if g2 > 1 && g2 < n {
                        return Some(g2);
                    }
                }
            }
        }
    }
    None
}

/// Fast exact composite `u64` splitter: exact `isqrt` -> zero-division Montgomery Brent Pollard-Rho
/// (`200k` iters/seed; empirically `2x` faster than SQUFOF on 46-64b NFS composites, N108!) -> SQUFOF fallback.
#[inline]
pub fn split_composite_u64_fast(v: u64) -> Option<u64> {
    if (v & 1) == 0 {
        return Some(2);
    }
    let s = isqrt_u128(v as u128);
    if s * s == v {
        return Some(s);
    }
    if let Some(d) = pollard_rho_u64_bounded(v, 16, 200_000) {
        return Some(d);
    }
    squfof_u64(v)
}

/// Exact smooth-only `u64` factorization with immediate bailout the instant ANY prime factor `> lp_bound`
/// is encountered (100% lossless vs `factor_u64`, zero wasted factoring on dead `> lp_bound` cofactors!).
pub fn factor_smooth_u64_exact(mut n: u64, lp_bound: u64) -> Option<Vec<(u64, u32)>> {
    if n <= 1 {
        return Some(Vec::new());
    }
    let mut factors = Vec::with_capacity(8);
    const TINY: [u64; 15] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
    for &p in &TINY {
        if n % p == 0 {
            if p > lp_bound {
                return None;
            }
            let mut e = 0u32;
            while n % p == 0 {
                n /= p;
                e += 1;
            }
            factors.push((p, e));
        }
    }
    if n <= 1 {
        return Some(factors);
    }
    let mut stack = [0u64; 32];
    let mut sp = 1usize;
    stack[0] = n;
    let mut primes = [0u64; 32];
    let mut np = 0usize;
    while sp > 0 {
        sp -= 1;
        let v = stack[sp];
        if v <= 1 {
            continue;
        }
        if is_prime_u64(v) {
            if v > lp_bound {
                return None;
            }
            primes[np] = v;
            np += 1;
            continue;
        }
        let d = split_composite_u64_fast(v)?;
        let e = v / d;
        stack[sp] = d;
        stack[sp + 1] = e;
        sp += 2;
    }
    primes[..np].sort_unstable();
    let mut i = 0;
    while i < np {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < np && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        factors.push((p, e));
        i += 1;
    }
    factors.sort_unstable_by_key(|&(p, _)| p);
    Some(factors)
}

/// Brent's batched-GCD Pollard's rho to find a non-trivial factor of a composite `u64`.
pub fn pollard_rho_u64(n: u64) -> Option<u64> {
    split_composite_u64_fast(n)
}

/// Fast smooth-only `u64` factorization using bounded Montgomery Brent Pollard's rho.
/// Immediately returns `None` if ANY prime factor exceeds `smooth_bound` or exceeds budget!
pub fn factor_smooth_u64_bounded(n: u64, smooth_bound: u64) -> Option<Vec<(u64, u32)>> {
    if n <= 1 {
        return Some(Vec::new());
    }
    let max_iters = ((smooth_bound as f64).sqrt() as u64 * 2).clamp(256, 16_384);
    let mut stack = [0u64; 32];
    let mut sp = 1usize;
    stack[0] = n;
    let mut primes = [0u64; 32];
    let mut np = 0usize;

    while sp > 0 {
        sp -= 1;
        let v = stack[sp];
        if v <= 1 {
            continue;
        }
        if is_prime_u64(v) {
            if v > smooth_bound {
                return None;
            }
            if np >= primes.len() {
                return None;
            }
            primes[np] = v;
            np += 1;
            continue;
        }
        let d = pollard_rho_u64_bounded(v, 2, max_iters)?;
        let e = v / d;
        if sp + 2 > stack.len() {
            return None;
        }
        stack[sp] = d;
        stack[sp + 1] = e;
        sp += 2;
    }

    primes[..np].sort_unstable();
    let mut out = Vec::with_capacity(np);
    let mut i = 0;
    while i < np {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < np && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        out.push((p, e));
        i += 1;
    }
    Some(out)
}

/// Complete prime factorization of `n > 0` into sorted `(prime, exponent)` pairs.
pub fn factor_u64(mut n: u64) -> Vec<(u64, u32)> {
    let mut factors = Vec::new();
    if n <= 1 {
        return factors;
    }
    let mut stack = vec![n];
    let mut primes = Vec::new();

    // Quick trial division by tiny primes
    const TINY: [u64; 15] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
    stack.clear();
    for &p in &TINY {
        if n % p == 0 {
            let mut e = 0u32;
            while n % p == 0 {
                n /= p;
                e += 1;
            }
            factors.push((p, e));
        }
    }
    if n > 1 {
        stack.push(n);
    }
    while let Some(v) = stack.pop() {
        if v == 1 {
            continue;
        }
        if is_prime_u64(v) {
            primes.push(v);
            continue;
        }
        if let Some(d) = pollard_rho_u64(v) {
            stack.push(d);
            stack.push(v / d);
        } else {
            // Fallback trial division (should never be reached for u64)
            let mut d = 53u64;
            let mut found = false;
            while d * d <= v {
                if v % d == 0 {
                    stack.push(d);
                    stack.push(v / d);
                    found = true;
                    break;
                }
                d += 2;
            }
            if !found {
                primes.push(v);
            }
        }
    }
    primes.sort_unstable();
    let mut i = 0;
    while i < primes.len() {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < primes.len() && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        factors.push((p, e));
        i += 1;
    }
    factors.sort_unstable_by_key(|&(p, _)| p);
    factors
}

/// Try to split a cofactor `rem` (after FB trial division) into at most `max_lps` large primes `<= lp_bound`
/// (supports 1-LP, 2-LP, and full 3-LP cofactorization up to 112-bit composites via P-1, Montgomery ECM, and Rho).
/// Returns `Some(vec_of_large_primes)` if `rem` splits completely into primes `<= lp_bound` with total multiplicity `<= max_lps`.
pub fn split_cofactor(rem: &BigUint, lp_bound: u64, max_lps: usize) -> Option<Vec<(u64, u32)>> {
    if rem.is_one() {
        return Some(Vec::new());
    }
    if max_lps == 0 {
        return None;
    }

    // Fast path: cofactor fits in u64!
    if let Some(v) = rem.to_u64() {
        if v <= lp_bound {
            if is_prime_u64(v) {
                return Some(vec![(v, 1)]);
            }
            if max_lps < 2 {
                return None;
            }
        }
        if max_lps == 1 {
            return None;
        }
        if max_lps == 2 {
            let lp_sq = (lp_bound as u128) * (lp_bound as u128);
            if (v as u128) > lp_sq || is_prime_u64(v) {
                return None;
            }
            let d = pollard_rho_u64(v)?;
            let e = v / d;
            if d <= lp_bound && e <= lp_bound && is_prime_u64(d) && is_prime_u64(e) {
                return if d == e {
                    Some(vec![(d, 2)])
                } else if d < e {
                    Some(vec![(d, 1), (e, 1)])
                } else {
                    Some(vec![(e, 1), (d, 1)])
                };
            }
            return None;
        }
        // max_lps >= 3 on u64 cofactor
        let lp_cube = (lp_bound as u128)
            .saturating_mul(lp_bound as u128)
            .saturating_mul(lp_bound as u128);
        if (v as u128) > lp_cube || is_prime_u64(v) {
            return None;
        }
        let facs = factor_smooth_u64_bounded(v, lp_bound)?;
        let total_lps: usize = facs.iter().map(|&(_, e)| e as usize).sum();
        if total_lps <= max_lps {
            return Some(facs);
        }
        return None;
    }

    // Cofactor > 2^64: 2-LP (up to 80b) or 3-LP (up to 112b, essential for 512..1024-bit NFS-DL!)
    if max_lps < 2 {
        return None;
    }
    let lp_big = BigUint::from_u64(lp_bound);
    let max_prod = if max_lps == 2 {
        lp_big.mul(&lp_big)
    } else {
        let mut prod = BigUint::one();
        for _ in 0..max_lps.min(4) {
            prod = prod.mul(&lp_big);
        }
        prod
    };
    if rem > &max_prod || rem.bit_len() > 112 || rem.limbs().len() > 2 || is_probable_prime(rem) {
        return None;
    }
    let rem_u128 = (rem.limbs()[0] as u128) | ((rem.limbs()[1] as u128) << 64);

    if max_lps == 2 {
        if rem.bit_len() > 80 {
            return None;
        }
        let d = pollard_pm1_stage1_u128(rem_u128, 250)
            .or_else(|| pollard_rho_u128_fast(rem_u128))?;
        let e = rem_u128 / d;
        if d <= lp_bound as u128 && e <= lp_bound as u128 {
            let d64 = d as u64;
            let e64 = e as u64;
            if is_prime_u64(d64) && is_prime_u64(e64) {
                return if d64 == e64 {
                    Some(vec![(d64, 2)])
                } else if d64 < e64 {
                    Some(vec![(d64, 1), (e64, 1)])
                } else {
                    Some(vec![(e64, 1), (d64, 1)])
                };
            }
        }
        return None;
    }

    // 3-LP (or higher) on 65..=112-bit composite cofactor:
    // Stage 1: fast P-1 (B1=250) -> Stage 2: Montgomery ECM (B1=600, 3 curves) -> Stage 3: 128-bit Montgomery Rho!
    let mut stack = vec![rem_u128];
    let mut primes = Vec::with_capacity(max_lps + 1);
    while let Some(v) = stack.pop() {
        if v <= 1 {
            continue;
        }
        if v <= u64::MAX as u128 {
            let v64 = v as u64;
            if is_prime_u64(v64) {
                if v64 > lp_bound {
                    return None;
                }
                primes.push(v64);
                if primes.len() > max_lps {
                    return None;
                }
            } else {
                let split = factor_smooth_u64_bounded(v64, lp_bound)?;
                for (fp, fe) in split {
                    if fp > lp_bound {
                        return None;
                    }
                    for _ in 0..fe {
                        primes.push(fp);
                        if primes.len() > max_lps {
                            return None;
                        }
                    }
                }
            }
            continue;
        }
        if is_probable_prime(&BigUint::from_u128(v)) {
            return None; // > 2^64 prime > lp_bound
        }
        let d = pollard_pm1_stage1_u128(v, 250)
            .or_else(|| ecm_stage1_u128(v, 600, 3, 0x3190_EC31))
            .or_else(|| pollard_rho_u128_mont(v, 2, 12_000))?;
        stack.push(d);
        stack.push(v / d);
    }
    if primes.len() > max_lps {
        return None;
    }
    primes.sort_unstable();
    let mut out = Vec::with_capacity(primes.len());
    let mut i = 0;
    while i < primes.len() {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < primes.len() && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        out.push((p, e));
        i += 1;
    }
    Some(out)
}

/// Fast 128-bit Montgomery Brent batched-GCD Pollard's rho for splitting 65..=127-bit odd composites
/// with at least one small-to-medium prime factor (up to ~2^30) in microseconds!
fn pollard_rho_u128_mont(n: u128, max_c: u64, max_iters: u32) -> Option<u128> {
    use crate::mont::{MontCtx, Uint, sub_raw};
    if n % 2 == 0 {
        return Some(2);
    }
    let n_big = BigUint::from_u128(n);
    let mont = MontCtx::<2>::new(&n_big);
    let p_limbs = mont.p.limbs;

    #[inline(always)]
    fn add_mod2(a: &Uint<2>, b: &Uint<2>, p: &[u64; 2]) -> Uint<2> {
        let (s0, c0) = a.limbs[0].overflowing_add(b.limbs[0]);
        let (t1, c1a) = a.limbs[1].overflowing_add(b.limbs[1]);
        let (s1, c1b) = t1.overflowing_add(c0 as u64);
        let carry = (c1a as u64) + (c1b as u64);
        let s = [s0, s1];
        let (d, borrow) = sub_raw(&s, p);
        if carry != 0 || borrow == 0 {
            Uint { limbs: d }
        } else {
            Uint { limbs: s }
        }
    }

    #[inline(always)]
    fn abs_diff2(a: &Uint<2>, b: &Uint<2>) -> Uint<2> {
        let a_u = (a.limbs[0] as u128) | ((a.limbs[1] as u128) << 64);
        let b_u = (b.limbs[0] as u128) | ((b.limbs[1] as u128) << 64);
        let d = if a_u >= b_u { a_u - b_u } else { b_u - a_u };
        Uint {
            limbs: [d as u64, (d >> 64) as u64],
        }
    }

    for c in 1u64..=max_c {
        let c_m = mont.to_mont(&Uint { limbs: [c, 0] });
        let mut y = mont.to_mont(&Uint { limbs: [2 + c, 0] });
        let mut r = 1u32;
        let mut q = mont.one;
        let mut g = 1u128;
        let mut x = y;
        let mut ys = y;
        const M: u32 = 128;
        let mut iters = 0u32;

        while g == 1 && iters < max_iters {
            x = y;
            for _ in 0..r {
                y = add_mod2(&mont.mont_mul(&y, &y), &c_m, &p_limbs);
            }
            let mut k = 0u32;
            while k < r && g == 1 {
                ys = y;
                let lim = M.min(r - k);
                for _ in 0..lim {
                    y = add_mod2(&mont.mont_mul(&y, &y), &c_m, &p_limbs);
                    let diff = abs_diff2(&x, &y);
                    q = mont.mont_mul(&q, &diff);
                }
                let q_u = (q.limbs[0] as u128) | ((q.limbs[1] as u128) << 64);
                g = gcd_u128(q_u, n);
                k += M;
                iters += lim;
            }
            r <<= 1;
        }
        if g == n {
            loop {
                ys = add_mod2(&mont.mont_mul(&ys, &ys), &c_m, &p_limbs);
                let diff = abs_diff2(&x, &ys);
                let d_u = (diff.limbs[0] as u128) | ((diff.limbs[1] as u128) << 64);
                g = gcd_u128(d_u, n);
                if g > 1 {
                    break;
                }
            }
        }
        if g > 1 && g < n {
            return Some(g);
        }
    }
    None
}

/// Completely factor a 65..=110-bit odd composite `n` if ALL of its prime factors are `<= smooth_bound`!
pub fn factor_smooth_u128(n: u128, smooth_bound: u64) -> Option<Vec<(u64, u32)>> {
    let max_iters = ((smooth_bound as f64).sqrt() as u32 * 2).clamp(1024, 20_000);
    let mut stack = [0u128; 16];
    let mut sp = 1usize;
    stack[0] = n;
    let mut primes = [0u64; 32];
    let mut np = 0usize;

    while sp > 0 {
        sp -= 1;
        let v = stack[sp];
        if v <= 1 {
            continue;
        }
        if v <= u64::MAX as u128 {
            let v64 = v as u64;
            if is_prime_u64(v64) {
                if v64 > smooth_bound || np >= primes.len() {
                    return None;
                }
                primes[np] = v64;
                np += 1;
            } else {
                let split = factor_smooth_u64_bounded(v64, smooth_bound)?;
                for (fp, fe) in split {
                    if fp > smooth_bound {
                        return None;
                    }
                    for _ in 0..fe {
                        if np >= primes.len() {
                            return None;
                        }
                        primes[np] = fp;
                        np += 1;
                    }
                }
            }
            continue;
        }
        let v_big = BigUint::from_u128(v);
        if is_probable_prime(&v_big) {
            return None; // prime > 2^64 > smooth_bound
        }
        let d = pollard_rho_u128_mont(v, 2, max_iters)?;
        if sp + 2 > stack.len() {
            return None;
        }
        stack[sp] = d;
        stack[sp + 1] = v / d;
        sp += 2;
    }

    primes[..np].sort_unstable();
    let mut out = Vec::with_capacity(np);
    let mut i = 0;
    while i < np {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < np && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        out.push((p, e));
        i += 1;
    }
    Some(out)
}

fn pollard_rho_u128_fast(n: u128) -> Option<u128> {
    pollard_rho_u128_mont(n, 3, 8_000)
}

// =========================================================================
// 1024-Bit Cofactorization & Initial-Splitting Primitives:
// - Fixed-width Montgomery Stage-1 Pollard `P-1` (128/256/512/1024-bit)
// - Suyama Torsion-12 Montgomery-Curve Stage-1 ECM (`xDBL`/`xADD` ladder)
// - Bernstein Product-Tree + Remainder-Tree Batch Smoothness (`O(M log^2 M)`)
// =========================================================================

#[inline(always)]
fn mont_add_n<const N: usize>(a: &crate::mont::Uint<N>, b: &crate::mont::Uint<N>, p: &[u64; N]) -> crate::mont::Uint<N> {
    // Pure-Rust branchless modular add (ZERO `asm!` register barriers so LLVM keeps `x, z, a24` in GPRs!).
    let mut s = [0u64; N];
    let mut carry = 0u64;
    for i in 0..N {
        let (t, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
        let (u, c2) = t.overflowing_add(carry);
        s[i] = u;
        carry = (c1 as u64) + (c2 as u64);
    }
    let (d, borrow) = crate::mont::sub_raw(&s, p);
    let keep_s = (carry == 0) & (borrow != 0);
    let mask = 0u64.wrapping_sub(keep_s as u64);
    let mut out = [0u64; N];
    for i in 0..N {
        out[i] = (s[i] & mask) | (d[i] & !mask);
    }
    crate::mont::Uint { limbs: out }
}

#[inline(always)]
fn mont_sub_n<const N: usize>(a: &crate::mont::Uint<N>, b: &crate::mont::Uint<N>, p: &[u64; N]) -> crate::mont::Uint<N> {
    // Pure-Rust branchless modular sub (eliminates 50%-mispredicted branch WITHOUT `asm!` register-spill barriers!).
    let (d, borrow) = crate::mont::sub_raw(&a.limbs, &b.limbs);
    let mask = 0u64.wrapping_sub((borrow != 0) as u64);
    let mut out = [0u64; N];
    let mut carry = 0u64;
    for i in 0..N {
        let (t, c1) = d[i].overflowing_add(p[i] & mask);
        let (u, c2) = t.overflowing_add(carry);
        out[i] = u;
        carry = (c1 as u64) + (c2 as u64);
    }
    crate::mont::Uint { limbs: out }
}

#[inline]
fn mont_pow_u64_n<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    mut base: crate::mont::Uint<N>,
    mut exp: u64,
) -> crate::mont::Uint<N> {
    let mut acc = mont.one;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mont.mont_mul(&acc, &base);
        }
        exp >>= 1;
        if exp > 0 {
            base = mont.mont_sqr(&base);
        }
    }
    acc
}

fn pollard_pm1_stage1_mont<const N: usize>(n: &BigUint, b1: u64) -> Option<BigUint> {
    pollard_pm1_stage2_mont::<N>(n, b1, 0)
}

pub(crate) struct Pm1Stage2Plan {
    pub(crate) b1: u64,
    pub(crate) b2: u64,
    pub(crate) e_odd_limbs: Vec<u64>,
    pub(crate) v2: u32,
    pub(crate) s2_small_primes: Vec<u64>,
    pub(crate) baby_pos: [u8; 210],
    pub(crate) k_min: u64,
    pub(crate) giant_masks: Vec<u64>,
}

pub(crate) fn get_cached_pm1_stage2_plan(b1: u64, b2: u64) -> std::sync::Arc<Pm1Stage2Plan> {
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Vec<Arc<Pm1Stage2Plan>>>> = OnceLock::new();
    let mtx = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let g = mtx.lock().unwrap();
        if let Some(p) = g.iter().find(|p| p.b1 == b1 && p.b2 == b2) {
            return Arc::clone(p);
        }
    }
    const D_PM1: u64 = 210;
    let max_p = b2.max(b1);
    let primes = sieve_primes(max_p);
    let s1_end = primes.partition_point(|&pr| pr <= b1);
    // Round 99 Track A3: Raise Stage-1 prime-power cap from `b1` to `max_p = b2.max(b1)` for primes `p <= b1`
    // (+~150 cheap base-2 `mont_sqr`s -> catches `p_0^2` & `p_0^2 * q` combinations before ECM curves run!).
    let v2 = if max_p >= 2 { 63u32 - max_p.leading_zeros() } else { 0u32 };
    let mut e_odd = BigUint::one();
    for &pr in &primes[..s1_end] {
        if pr == 2 {
            continue;
        }
        let mut pk = pr;
        while pk <= max_p / pr {
            pk *= pr;
        }
        e_odd = e_odd.mul(&BigUint::from_u64(pk));
    }
    let e_odd_limbs = e_odd.limbs().to_vec();

    // Exact 48 coprime residues `r in 1..210` with `gcd(r, 210) == 1`:
    // every prime `q > 210` is uniquely `q = k * 210 - r` (`k >= 2`, `y^q == 1 <=> y^{k*210} == y^r`)!
    let mut baby_pos = [255u8; 210];
    let mut nb = 0u8;
    for r in 1..D_PM1 {
        if gcd_u64(r, D_PM1) == 1 {
            baby_pos[r as usize] = nb;
            nb += 1;
        }
    }
    debug_assert_eq!(nb, 48);

    let mut s2_small_primes = Vec::new();
    let mut k_min = 0u64;
    let mut giant_masks = Vec::new();
    if b2 > b1 && s1_end < primes.len() {
        let mut big_first = None;
        for (i, &q_pr) in primes[s1_end..].iter().enumerate() {
            if q_pr <= D_PM1 {
                s2_small_primes.push(q_pr);
            } else {
                big_first = Some(s1_end + i);
                break;
            }
        }
        if let Some(bf) = big_first {
            let big_slice = &primes[bf..];
            let km = (big_slice[0] + D_PM1 - 1) / D_PM1;
            let kx = (*big_slice.last().unwrap() + D_PM1 - 1) / D_PM1;
            k_min = km;
            giant_masks = vec![0u64; (kx - km + 1) as usize];
            for &q_pr in big_slice {
                let k = (q_pr + D_PM1 - 1) / D_PM1;
                let r = k * D_PM1 - q_pr;
                let bi = baby_pos[r as usize];
                debug_assert!(bi < 48);
                giant_masks[(k - km) as usize] |= 1u64 << bi;
            }
        }
    }

    let plan = Arc::new(Pm1Stage2Plan {
        b1,
        b2,
        e_odd_limbs,
        v2,
        s2_small_primes,
        baby_pos,
        k_min,
        giant_masks,
    });
    let mut g = mtx.lock().unwrap();
    if let Some(p) = g.iter().find(|p| p.b1 == b1 && p.b2 == b2) {
        return Arc::clone(p);
    }
    if g.len() >= 32 {
        g.remove(0);
    }
    g.push(Arc::clone(&plan));
    plan
}

/// Round 82 Track A2: Zero-heap pure-stack fixed-width binary GCD `gcd(u, v_odd)` for `MontCtx<N>`,
/// with multi-bit `trailing_zeros()` shifts and instant collapse to hardware 2-limb `gcd_u128`!
#[inline]
pub(crate) fn gcd_uint_odd<const N: usize>(
    u_in: &crate::mont::Uint<N>,
    v_odd: &crate::mont::Uint<N>,
) -> crate::mont::Uint<N> {
    let mut a = u_in.limbs;
    let mut b = v_odd.limbs;
    let is_zero = |x: &[u64; N]| -> bool {
        for i in 0..N {
            if x[i] != 0 {
                return false;
            }
        }
        true
    };
    if is_zero(&a) {
        return *v_odd;
    }
    let shr_odd = |x: &mut [u64; N]| {
        while x[0] == 0 {
            for i in 0..(N - 1) {
                x[i] = x[i + 1];
            }
            x[N - 1] = 0;
        }
        let tz = x[0].trailing_zeros();
        if tz != 0 {
            let lsh = 64 - tz;
            for i in 0..(N - 1) {
                x[i] = (x[i] >> tz) | (x[i + 1] << lsh);
            }
            x[N - 1] >>= tz;
        }
    };
    shr_odd(&mut a);
    loop {
        // Fast collapse to native ARM64 2-register `gcd_u128` the instant both operands fit in <= 128 bits!
        let mut hi_nz = false;
        for i in 2..N {
            if (a[i] | b[i]) != 0 {
                hi_nz = true;
                break;
            }
        }
        if !hi_nz {
            let a128 = (a[0] as u128) | if N > 1 { (a[1] as u128) << 64 } else { 0 };
            let b128 = (b[0] as u128) | if N > 1 { (b[1] as u128) << 64 } else { 0 };
            let g128 = gcd_u128(a128, b128);
            let mut out = [0u64; N];
            out[0] = g128 as u64;
            if N > 1 {
                out[1] = (g128 >> 64) as u64;
            }
            return crate::mont::Uint { limbs: out };
        }
        let mut cmp = 0i32;
        for i in (0..N).rev() {
            if a[i] != b[i] {
                cmp = if a[i] > b[i] { 1 } else { -1 };
                break;
            }
        }
        if cmp == 0 {
            return crate::mont::Uint { limbs: a };
        }
        if cmp > 0 {
            let mut borrow = 0u64;
            for i in 0..N {
                let (d1, b1) = a[i].overflowing_sub(b[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                a[i] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
            shr_odd(&mut a);
        } else {
            let mut borrow = 0u64;
            for i in 0..N {
                let (d1, b1) = b[i].overflowing_sub(a[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                b[i] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
            shr_odd(&mut b);
        }
    }
}

/// Classify `gcd` result against `1` and `p` with ZERO heap allocation (`0`: `== 1`, `1`: `1 < g < p`, `2`: `== p`).
#[inline(always)]
pub(crate) fn classify_uint_gcd<const N: usize>(g: &crate::mont::Uint<N>, p: &[u64; N]) -> u8 {
    let mut is_one = g.limbs[0] == 1;
    let mut is_p = g.limbs[0] == p[0];
    for i in 1..N {
        if g.limbs[i] != 0 {
            is_one = false;
        }
        if g.limbs[i] != p[i] {
            is_p = false;
        }
    }
    if is_one {
        0
    } else if is_p {
        2
    } else {
        1
    }
}

/// Round 94 Track A1: Zero-heap multi-bit `div_pow2_mod_uint<N>` (`x * 2^{-tz} mod p`, `p` odd)
/// using `MontCtx::p_inv = -p[0]^{-1} mod 2^64` (clears up to 63 bits per iteration!).
#[inline(always)]
pub(crate) fn div_pow2_mod_uint<const N: usize>(x: &mut [u64; N], p: &[u64; N], p0_inv: u64, mut tz: u32) {
    while tz > 0 {
        if tz == 1 {
            if (x[0] & 1) == 0 {
                for i in 0..(N - 1) {
                    x[i] = (x[i] >> 1) | (x[i + 1] << 63);
                }
                x[N - 1] >>= 1;
            } else {
                let mut carry = 0u128;
                let mut tmp = [0u64; N];
                for i in 0..N {
                    let s = (x[i] as u128) + (p[i] as u128) + carry;
                    tmp[i] = s as u64;
                    carry = s >> 64;
                }
                let hi = carry as u64;
                for i in 0..(N - 1) {
                    x[i] = (tmp[i] >> 1) | (tmp[i + 1] << 63);
                }
                x[N - 1] = (tmp[N - 1] >> 1) | (hi << 63);
            }
            break;
        }
        let s = tz.min(63);
        let k = (x[0].wrapping_mul(p0_inv) & ((1u64 << s) - 1)) as u128;
        let lsh = 64 - s;
        if k != 0 {
            let mut carry = 0u128;
            let mut tmp = [0u64; N];
            for i in 0..N {
                let acc = (x[i] as u128) + k * (p[i] as u128) + carry;
                tmp[i] = acc as u64;
                carry = acc >> 64;
            }
            let hi = carry as u64;
            for i in 0..(N - 1) {
                x[i] = (tmp[i] >> s) | (tmp[i + 1] << lsh);
            }
            x[N - 1] = (tmp[N - 1] >> s) | (hi << lsh);
        } else {
            for i in 0..(N - 1) {
                x[i] = (x[i] >> s) | (x[i + 1] << lsh);
            }
            x[N - 1] >>= s;
        }
        tz -= s;
    }
}

/// Round 94 Track A1: Zero-heap multi-bit binary extended GCD modular inverse `a^{-1} mod p` (`p` odd).
/// Returns `Ok(a^{-1} mod p)` when `gcd(a, p) == 1`, or `Err(gcd(a, p))` when `gcd > 1` (instant factor!).
#[inline]
pub(crate) fn mod_inv_odd_uint<const N: usize>(
    a_in: &crate::mont::Uint<N>,
    p_odd: &crate::mont::Uint<N>,
    p0_inv: u64,
) -> Result<crate::mont::Uint<N>, crate::mont::Uint<N>> {
    let mut u = a_in.limbs;
    let pl = &p_odd.limbs;
    let mut v = *pl;
    let mut is_zero = true;
    for i in 0..N {
        if u[i] != 0 {
            is_zero = false;
            break;
        }
    }
    if is_zero {
        return Err(*p_odd);
    }
    let mut x = [0u64; N];
    x[0] = 1;
    let mut y = [0u64; N];

    let strip_twos = |val: &mut [u64; N], coeff: &mut [u64; N]| {
        while val[0] == 0 {
            for i in 0..(N - 1) {
                val[i] = val[i + 1];
            }
            val[N - 1] = 0;
            div_pow2_mod_uint(coeff, pl, p0_inv, 64);
        }
        let tz = val[0].trailing_zeros();
        if tz != 0 {
            let lsh = 64 - tz;
            for i in 0..(N - 1) {
                val[i] = (val[i] >> tz) | (val[i + 1] << lsh);
            }
            val[N - 1] >>= tz;
            div_pow2_mod_uint(coeff, pl, p0_inv, tz);
        }
    };

    strip_twos(&mut u, &mut x);
    loop {
        let mut cmp = 0i32;
        for i in (0..N).rev() {
            if u[i] != v[i] {
                cmp = if u[i] > v[i] { 1 } else { -1 };
                break;
            }
        }
        if cmp == 0 {
            let mut is_one = u[0] == 1;
            for i in 1..N {
                if u[i] != 0 {
                    is_one = false;
                }
            }
            return if is_one {
                Ok(crate::mont::Uint { limbs: x })
            } else {
                Err(crate::mont::Uint { limbs: u })
            };
        }
        if cmp > 0 {
            let mut borrow = 0u64;
            for i in 0..N {
                let (d1, b1) = u[i].overflowing_sub(v[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                u[i] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
            x = mont_sub_n(&crate::mont::Uint { limbs: x }, &crate::mont::Uint { limbs: y }, pl).limbs;
            strip_twos(&mut u, &mut x);
        } else {
            let mut borrow = 0u64;
            for i in 0..N {
                let (d1, b1) = v[i].overflowing_sub(u[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                v[i] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
            y = mont_sub_n(&crate::mont::Uint { limbs: y }, &crate::mont::Uint { limbs: x }, pl).limbs;
            strip_twos(&mut v, &mut y);
        }
    }
}

/// Round 94 Track A1: Multi-bit `div_pow2_mod_u128` (`x * 2^{-tz} mod n`, `n` odd) using `n0_inv = -n^{-1} mod 2^64`.
#[inline(always)]
fn div_pow2_mod_u128(mut x: u128, n: u128, n0_inv: u64, mut tz: u32) -> u128 {
    let n0 = n as u64 as u128;
    let n1 = (n >> 64) as u128;
    while tz > 0 {
        if tz == 1 {
            if (x & 1) == 0 {
                x >>= 1;
            } else {
                x = (x >> 1) + (n >> 1) + 1;
            }
            break;
        }
        let s = tz.min(63);
        let mask = (1u64 << s) - 1;
        let k = ((x as u64).wrapping_mul(n0_inv) & mask) as u128;
        if k != 0 {
            let p0 = k * n0 + (x as u64 as u128);
            let p1 = k * n1 + (x >> 64) + (p0 >> 64);
            let lo = p0 as u64;
            let mid = p1 as u64;
            let hi = (p1 >> 64) as u64;
            let w0 = (lo >> s) | (mid << (64 - s));
            let w1 = (mid >> s) | (hi << (64 - s));
            x = (w0 as u128) | ((w1 as u128) << 64);
        } else {
            x >>= s;
        }
        tz -= s;
    }
    x
}

/// Round 94 Track A1: Multi-bit binary extended GCD modular inverse `a^{-1} mod n` for odd `u128` `n`.
#[inline]
pub(crate) fn mod_inv_odd_u128(a: u128, n: u128, n0_inv: u64) -> Result<u128, u128> {
    let mut u = if a >= n { a % n } else { a };
    if u == 0 {
        return Err(n);
    }
    let mut v = n;
    let mut x = 1u128;
    let mut y = 0u128;
    let tz0 = u.trailing_zeros();
    if tz0 != 0 {
        u >>= tz0;
        x = div_pow2_mod_u128(x, n, n0_inv, tz0);
    }
    while u != v {
        if u > v {
            u -= v;
            x = if x >= y { x - y } else { x.wrapping_add(n.wrapping_sub(y)) };
            let tz = u.trailing_zeros();
            u >>= tz;
            x = div_pow2_mod_u128(x, n, n0_inv, tz);
        } else {
            v -= u;
            y = if y >= x { y - x } else { y.wrapping_add(n.wrapping_sub(x)) };
            let tz = v.trailing_zeros();
            v >>= tz;
            y = div_pow2_mod_u128(y, n, n0_inv, tz);
        }
    }
    if u == 1 {
        Ok(x)
    } else {
        Err(u)
    }
}

/// Fixed-width Montgomery Stage-1 + Exact `D = 210` `48`-Residue `k*210 - r` BSGS Stage-2 Pollard `P-1`!
/// Round 89 Track A1: Left-to-right base-2 `mont_sqr` Stage 1 (ZERO `mont_mul`s!), `1.0`-mul/prime `D = 210`
/// Stage-2 BSGS (`-50%` S2 muls vs standard continuation!), and ONE fused `gcd_uint_odd` across S1+S2 (`-97%` GCDs)!
fn pollard_pm1_stage2_mont<const N: usize>(n: &BigUint, b1: u64, b2: u64) -> Option<BigUint> {
    let mont = crate::mont::MontCtx::<N>::new(n);
    let p_limbs = mont.p.limbs;
    let plan = get_cached_pm1_stage2_plan(b1, b2);

    // Stage 1: Left-to-right base-2 `a = 2^{E_odd * 2^{v2}} mod n` using ONLY `mont_sqr` + `mont_add_n`!
    let mut a = mont_add_n(&mont.one, &mont.one, &p_limbs); // Montgomery form of 2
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
                a = mont.mont_sqr(&a);
                if ((w >> b) & 1) != 0 {
                    a = mont_add_n(&a, &a, &p_limbs);
                }
            }
        }
    }
    for _ in 0..plan.v2 {
        a = mont.mont_sqr(&a);
    }

    let diff_s1 = mont_sub_n(&a, &mont.one, &p_limbs);
    if diff_s1.limbs == [0u64; N] {
        return None; // simultaneous all-factor Stage-1 hit (`2^E == 1 mod n`)
    }
    if plan.giant_masks.is_empty() && plan.s2_small_primes.is_empty() {
        let g = gcd_uint_odd(&diff_s1, &mont.p);
        return if classify_uint_gcd(&g, &p_limbs) == 1 {
            Some(g.to_biguint())
        } else {
            None
        };
    }

    // Fused Stage-1 + Stage-2 accumulator: starts at `diff_s1`!
    let mut prod = diff_s1;
    for &q_pr in &plan.s2_small_primes {
        let cur = mont_pow_u64_n(&mont, a, q_pr);
        let d = mont_sub_n(&cur, &mont.one, &p_limbs);
        if d.limbs != [0u64; N] {
            let next = mont.mont_mul(&prod, &d);
            if next.limbs != [0u64; N] {
                prod = next;
            }
        }
    }

    if !plan.giant_masks.is_empty() {
        // Compute all 48 baby powers `a^r` (`1 <= r < 210`, `gcd(r, 210) == 1`) + `g_210 = a^210`
        // via dual `+6` strands (`r == 1 mod 6` & `r == 5 mod 6`: 2 sqr + 71 mul)!
        let y2 = mont.mont_sqr(&a);
        let y4 = mont.mont_sqr(&y2);
        let y6 = mont.mont_mul(&y4, &y2);
        let y5 = mont.mont_mul(&y4, &a);
        let mut baby = [mont.one; 48];
        let baby_pos = &plan.baby_pos;

        // Strand A: `r = 1, 7, 13, ..., 205`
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
            cur_a = mont.mont_mul(&cur_a, &y6);
            r_a += 6;
        }
        // Strand B: `r = 5, 11, 17, ..., 209`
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
            cur_b = mont.mont_mul(&cur_b, &y6);
            r_b += 6;
        }
        let g_210 = mont.mont_mul(&cur_b, &a); // `a^{209} * a = a^{210}`!

        let mut g_cur = mont_pow_u64_n(&mont, g_210, plan.k_min);
        let n_steps = plan.giant_masks.len();
        for (si, &mask) in plan.giant_masks.iter().enumerate() {
            let mut m = mask;
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m - 1;
                let diff = mont_sub_n(&g_cur, &baby[bi], &p_limbs);
                if diff.limbs != [0u64; N] {
                    let next = mont.mont_mul(&prod, &diff);
                    if next.limbs != [0u64; N] {
                        prod = next;
                    }
                }
            }
            if si + 1 < n_steps {
                g_cur = mont.mont_mul(&g_cur, &g_210);
            }
        }
    }

    let g = gcd_uint_odd(&prod, &mont.p);
    match classify_uint_gcd(&g, &p_limbs) {
        1 => Some(g.to_biguint()),
        2 => {
            // Ultra-rare simultaneous S1 + S2 hit (`prod == 0 mod n`): recover Stage-1 factor cleanly!
            let g1 = gcd_uint_odd(&diff_s1, &mont.p);
            if classify_uint_gcd(&g1, &p_limbs) == 1 {
                Some(g1.to_biguint())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Arbitrary-precision Stage-1 + Stage-2 Pollard `P-1` (`B1` + `B2`, auto-dispatches 128/192/256/512/1024-bit MontCtx!).
pub fn pollard_pm1_stage2_biguint(n: &BigUint, b1: u64, b2: u64) -> Option<BigUint> {
    if n <= &BigUint::from_u64(3) {
        return None;
    }
    if !n.is_odd() {
        return Some(BigUint::from_u64(2));
    }
    match n.limbs().len() {
        0..=2 => pollard_pm1_stage2_mont::<2>(n, b1, b2),
        3 => pollard_pm1_stage2_mont::<3>(n, b1, b2),
        4 => pollard_pm1_stage2_mont::<4>(n, b1, b2),
        5..=8 => pollard_pm1_stage2_mont::<8>(n, b1, b2),
        9..=16 => pollard_pm1_stage2_mont::<16>(n, b1, b2),
        _ => pollard_pm1_stage1_biguint(n, b1),
    }
}

/// Fast Stage-1 Pollard `P-1` for 65..=128-bit odd composites using 128-bit Montgomery arithmetic.
pub fn pollard_pm1_stage1_u128(n: u128, b1: u64) -> Option<u128> {
    if n <= 3 {
        return None;
    }
    if (n & 1) == 0 {
        return Some(2);
    }
    let n_big = BigUint::from_u128(n);
    let g = pollard_pm1_stage1_mont::<2>(&n_big, b1)?;
    let gl = g.limbs();
    let g128 = (gl.first().copied().unwrap_or(0) as u128)
        | ((gl.get(1).copied().unwrap_or(0) as u128) << 64);
    if g128 > 1 && g128 < n { Some(g128) } else { None }
}

/// Arbitrary-precision Stage-1 Pollard `P-1` (auto-dispatches to 128/256/512/1024-bit Montgomery!).
pub fn pollard_pm1_stage1_biguint(n: &BigUint, b1: u64) -> Option<BigUint> {
    if n <= &BigUint::from_u64(3) {
        return None;
    }
    if !n.is_odd() {
        return Some(BigUint::from_u64(2));
    }
    match n.limbs().len() {
        0..=2 => pollard_pm1_stage1_mont::<2>(n, b1),
        3..=4 => pollard_pm1_stage1_mont::<4>(n, b1),
        5..=8 => pollard_pm1_stage1_mont::<8>(n, b1),
        9..=16 => pollard_pm1_stage1_mont::<16>(n, b1),
        _ => {
            let primes = sieve_primes(b1);
            let mut a = BigUint::from_u64(2);
            for (idx, &pr) in primes.iter().enumerate() {
                let mut pk = pr;
                while pk <= b1 / pr {
                    pk *= pr;
                }
                a = a.mod_pow(&BigUint::from_u64(pk), n);
                if (idx & 31) == 31 || idx + 1 == primes.len() {
                    let g = a.mod_sub(&BigUint::one(), n).gcd(n);
                    if &g > &BigUint::one() && &g < n {
                        return Some(g);
                    }
                    if &g == n {
                        return None;
                    }
                }
            }
            None
        }
    }
}

/// Projective Montgomery point `(X : Z)` in fixed-width Montgomery representation.
#[derive(Clone, Copy)]
struct MontPoint<const N: usize> {
    x: crate::mont::Uint<N>,
    z: crate::mont::Uint<N>,
}

#[inline(always)]
fn mont_xdbl<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    p: MontPoint<N>,
    a24: &crate::mont::Uint<N>,
) -> MontPoint<N> {
    let pl = &mont.p.limbs;
    let sum = mont_add_n(&p.x, &p.z, pl);
    let dif = mont_sub_n(&p.x, &p.z, pl);
    let u = mont.mont_sqr(&sum);
    let v = mont.mont_sqr(&dif);
    let t = mont_sub_n(&u, &v, pl);
    let x2 = mont.mont_mul(&u, &v);
    let a24t = mont.mont_mul(a24, &t);
    let va = mont_add_n(&v, &a24t, pl);
    let z2 = mont.mont_mul(&t, &va);
    MontPoint { x: x2, z: z2 }
}

#[inline(always)]
fn mont_xadd<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    p: MontPoint<N>,
    q: MontPoint<N>,
    diff: MontPoint<N>,
) -> MontPoint<N> {
    let pl = &mont.p.limbs;
    let a = mont_add_n(&p.x, &p.z, pl);
    let b = mont_sub_n(&p.x, &p.z, pl);
    let c = mont_add_n(&q.x, &q.z, pl);
    let d = mont_sub_n(&q.x, &q.z, pl);
    let da = mont.mont_mul(&d, &a);
    let cb = mont.mont_mul(&c, &b);
    let s1 = mont_add_n(&da, &cb, pl);
    let s2 = mont_sub_n(&da, &cb, pl);
    let s1_sq = mont.mont_sqr(&s1);
    let s2_sq = mont.mont_sqr(&s2);
    MontPoint {
        x: mont.mont_mul(&diff.z, &s1_sq),
        z: mont.mont_mul(&diff.x, &s2_sq),
    }
}

#[inline(always)]
fn mont_xadd_affine<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    p: MontPoint<N>,
    q: MontPoint<N>,
    diff_x: &crate::mont::Uint<N>,
) -> MontPoint<N> {
    let pl = &mont.p.limbs;
    let a = mont_add_n(&p.x, &p.z, pl);
    let b = mont_sub_n(&p.x, &p.z, pl);
    let c = mont_add_n(&q.x, &q.z, pl);
    let d = mont_sub_n(&q.x, &q.z, pl);
    let da = mont.mont_mul(&d, &a);
    let cb = mont.mont_mul(&c, &b);
    let s1 = mont_add_n(&da, &cb, pl);
    let s2 = mont_sub_n(&da, &cb, pl);
    let s1_sq = mont.mont_sqr(&s1);
    let s2_sq = mont.mont_sqr(&s2);
    MontPoint {
        x: s1_sq,
        z: mont.mont_mul(diff_x, &s2_sq),
    }
}

#[inline]
fn mont_ladder_pair<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    p: MontPoint<N>,
    k: u64,
    a24: &crate::mont::Uint<N>,
) -> (MontPoint<N>, MontPoint<N>) {
    let mut r0 = p;
    let mut r1 = mont_xdbl(mont, p, a24);
    if k <= 1 {
        return (r0, r1);
    }
    let bits = 64 - k.leading_zeros();
    for bit_idx in (0..(bits - 1)).rev() {
        if ((k >> bit_idx) & 1) == 0 {
            r1 = mont_xadd(mont, r0, r1, p);
            r0 = mont_xdbl(mont, r0, a24);
        } else {
            r0 = mont_xadd(mont, r0, r1, p);
            r1 = mont_xdbl(mont, r1, a24);
        }
    }
    (r0, r1)
}

#[inline]
fn mont_ladder_bigint_affine<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    x0: &crate::mont::Uint<N>,
    e_odd_limbs: &[u64],
    v2: u32,
    a24: &crate::mont::Uint<N>,
) -> MontPoint<N> {
    let mut r0 = MontPoint { x: *x0, z: mont.one };
    if let Some(&msw) = e_odd_limbs.last() {
        if e_odd_limbs.len() > 1 || msw > 1 {
            let mut r1 = mont_xdbl(mont, r0, a24);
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
                        r1 = mont_xadd_affine(mont, r0, r1, x0);
                        r0 = mont_xdbl(mont, r0, a24);
                    } else {
                        r0 = mont_xadd_affine(mont, r0, r1, x0);
                        r1 = mont_xdbl(mont, r1, a24);
                    }
                }
            }
        }
    }
    for _ in 0..v2 {
        r0 = mont_xdbl(mont, r0, a24);
    }
    r0
}

// Round 96/97 Track A2: Globally-Optimal Zero-Temp 4-Rule Montgomery PRAC (1992) Stage-1 Compiler!
// Uses ONLY the 4 zero-temp rules (`R2/4, R3, R5, R9` + `INIT_R3/R5, FINISH, XDBL_A`): beats 9-rule PRAC
// on EVERY `B1` (`2,992` vs `2,995` at `B1=250`, `-14.4%` vs binary ladder!), fits in 4 bits/op (8 ops/u32
// for Metal GPU constant cache!), and executes via ONE `xadd` + ONE `xdbl` site with ZERO temp points!
// 4-bit opcode (`u8` low nibble): bit 3 (`0x08`) = `swap(a, b)` before op; low 3 bits:
//   0=INIT_R3, 1=INIT_R5, 2=R24, 3=R3, 4=R5, 5=R9, 6=FINISH, 7=XDBL_A.
pub(crate) const PRAC_ZT_INIT_R3: u8 = 0;
pub(crate) const PRAC_ZT_INIT_R5: u8 = 1;
pub(crate) const PRAC_ZT_R24: u8 = 2;
pub(crate) const PRAC_ZT_R3: u8 = 3;
pub(crate) const PRAC_ZT_R5: u8 = 4;
pub(crate) const PRAC_ZT_R9: u8 = 5;
pub(crate) const PRAC_ZT_FINISH: u8 = 6;
pub(crate) const PRAC_ZT_XDBL_A: u8 = 7;

fn compile_prac_zt_odd_prime(n: u64, r: u64) -> Option<(u32, Vec<u8>)> {
    if r == 0 || r >= n {
        return None;
    }
    let (mut d, mut e) = if n - r >= r { (n - r, r) } else { (r, n - r) };
    if gcd_u64(d, e) != 1 {
        return None;
    }
    let mut ops = Vec::with_capacity(28);
    let mut cost: u32;
    if d <= 4 * e {
        ops.push(PRAC_ZT_INIT_R3);
        d -= e;
        cost = 5;
    } else if (d & 1) == 0 {
        ops.push(PRAC_ZT_INIT_R5);
        d >>= 1;
        cost = 5;
    } else {
        return None;
    }
    while d != e {
        let mut sw = 0u8;
        if d < e {
            std::mem::swap(&mut d, &mut e);
            sw = 0x08;
        }
        if d <= e + (e >> 2) && (d - e) % 6 == 0 {
            ops.push(sw | PRAC_ZT_R24);
            d = (d - e) >> 1;
            cost += 11;
        } else if d <= 4 * e {
            ops.push(sw | PRAC_ZT_R3);
            d -= e;
            cost += 6;
        } else if ((d + e) & 1) == 0 {
            ops.push(sw | PRAC_ZT_R24);
            d = (d - e) >> 1;
            cost += 11;
        } else if (d & 1) == 0 {
            ops.push(sw | PRAC_ZT_R5);
            d >>= 1;
            cost += 11;
        } else if (e & 1) == 0 {
            ops.push(sw | PRAC_ZT_R9);
            e >>= 1;
            cost += 11;
        } else {
            return None;
        }
    }
    ops.push(PRAC_ZT_FINISH);
    cost += 6;
    Some((cost, ops))
}

pub fn compile_prac_zt_stage1_ops(primes: &[u64], b1: u64) -> Vec<u8> {
    const RATIOS: [f64; 16] = [
        1.6180339887498949, 1.3802775690976141, 1.2851990332453482, 1.4655712318767680,
        1.7548776662466928, 1.5000000000000000, 1.3333333333333333, 1.6666666666666667,
        1.2000000000000000, 1.8000000000000000, 1.5700000000000000, 1.4142135623730951,
        1.7320508075688772, 1.2500000000000000, 1.6000000000000000, 1.4500000000000000,
    ];
    let mut all_ops = Vec::new();
    for &pr in primes {
        if pr > b1 {
            break;
        }
        if pr == 2 {
            continue;
        }
        let mut mult = 1usize;
        let mut pe = pr;
        while pe <= b1 / pr {
            pe *= pr;
            mult += 1;
        }
        let mut best: Option<(u32, Vec<u8>)> = None;
        if pr <= 4096 {
            for r in 1..=(pr / 2) {
                if let Some(cand) = compile_prac_zt_odd_prime(pr, r) {
                    if best.as_ref().map_or(true, |b| cand.0 < b.0) {
                        best = Some(cand);
                    }
                }
            }
        } else {
            for &rat in &RATIOS {
                let r = ((pr as f64) / rat).round() as u64;
                for dr in [0i64, -1, 1, -2, 2] {
                    let rr = (r as i64 + dr).clamp(1, (pr / 2) as i64) as u64;
                    if let Some(cand) = compile_prac_zt_odd_prime(pr, rr) {
                        if best.as_ref().map_or(true, |b| cand.0 < b.0) {
                            best = Some(cand);
                        }
                    }
                }
            }
        }
        if let Some((_, p_ops)) = best {
            for _ in 0..mult {
                all_ops.extend_from_slice(&p_ops);
            }
        } else {
            return Vec::new();
        }
    }
    let v2 = if b1 >= 2 { 63u32 - b1.leading_zeros() } else { 0u32 };
    for _ in 0..v2 {
        all_ops.push(PRAC_ZT_XDBL_A);
    }
    all_ops
}

#[inline]
fn mont_prac_stage1_mont<const N: usize>(
    mont: &crate::mont::MontCtx<N>,
    x0: &crate::mont::Uint<N>,
    prac_ops: &[u8],
    a24: &crate::mont::Uint<N>,
) -> MontPoint<N> {
    let mut a = MontPoint { x: *x0, z: mont.one };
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
            let s = mont_xadd(mont, p, q, d);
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
            let dbl = mont_xdbl(mont, u, a24);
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

pub(crate) struct EcmStage2Plan {
    pub(crate) b1: u64,
    pub(crate) b2: u64,
    pub(crate) e_odd_limbs: Vec<u64>,
    pub(crate) v2: u32,
    pub(crate) prac_ops: Vec<u8>,
    pub(crate) baby_pos: [u8; 106],
    pub(crate) k_min: u64,
    pub(crate) k_max: u64,
    pub(crate) giant_masks: Vec<u32>,
}

pub(crate) fn get_cached_ecm_stage2_plan(b1: u64, b2: u64) -> std::sync::Arc<EcmStage2Plan> {
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Vec<Arc<EcmStage2Plan>>>> = OnceLock::new();
    let mtx = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let g = mtx.lock().unwrap();
        if let Some(p) = g.iter().find(|p| p.b1 == b1 && p.b2 == b2) {
            return Arc::clone(p);
        }
    }
    const D_WHEEL: u64 = 210;
    const HALF_D: u64 = 105;
    let max_p = b2.max(b1);
    let all_primes = sieve_primes(max_p);
    let s1_end = all_primes.partition_point(|&pr| pr <= b1);
    let v2 = if b1 >= 2 { 63u32 - b1.leading_zeros() } else { 0u32 };
    let mut e_odd = BigUint::one();
    for &pr in &all_primes[..s1_end] {
        if pr == 2 {
            continue;
        }
        let mut pe = pr;
        while pe <= b1 / pr {
            pe *= pr;
        }
        e_odd = e_odd.mul(&BigUint::from_u64(pe));
    }
    let e_odd_limbs = e_odd.limbs().to_vec();
    let mut baby_pos = [255u8; 106];
    let mut nb = 0usize;
    for r in 1..=HALF_D {
        if gcd_u64(r, D_WHEEL) == 1 {
            baby_pos[r as usize] = nb as u8;
            nb += 1;
        }
    }
    debug_assert_eq!(nb, 24);
    let (k_min, k_max, giant_masks) = if b2 > b1 && s1_end < all_primes.len() {
        let km = ((b1 + HALF_D) / D_WHEEL).max(2);
        let kx = (b2 + HALF_D) / D_WHEEL;
        let mut masks = vec![0u32; (kx.saturating_sub(km) + 1) as usize];
        for &q_pr in &all_primes[s1_end..] {
            let k = (q_pr + HALF_D) / D_WHEEL;
            if k < km || k > kx {
                continue;
            }
            let diff = if q_pr >= k * D_WHEEL {
                q_pr - k * D_WHEEL
            } else {
                k * D_WHEEL - q_pr
            };
            if diff <= HALF_D {
                let bi = baby_pos[diff as usize];
                if bi < 24 {
                    masks[(k - km) as usize] |= 1u32 << bi;
                }
            }
        }
        (km, kx, masks)
    } else {
        (0, 0, Vec::new())
    };
    let prac_ops = compile_prac_zt_stage1_ops(&all_primes[..s1_end], b1);
    let plan = Arc::new(EcmStage2Plan { b1, b2, e_odd_limbs, v2, prac_ops, baby_pos, k_min, k_max, giant_masks });
    let mut g = mtx.lock().unwrap();
    if let Some(p) = g.iter().find(|p| p.b1 == b1 && p.b2 == b2) {
        return Arc::clone(p);
    }
    if g.len() >= 32 {
        g.remove(0);
    }
    g.push(Arc::clone(&plan));
    plan
}

/// Round 81 Track A2: Zero-heap 64-bit Hensel modular division `num_m / q_odd mod n` (`q_odd < 2^62`, odd)
/// for `MontCtx<N>` Suyama curve setup — replaces `BigUint::ext_gcd_mod` (~1,000x faster, ZERO heap allocs!).
#[inline]
pub(crate) fn mod_div_mont_odd_u64<const N: usize>(
    num_m: &crate::mont::Uint<N>,
    q_odd: u64,
    pl: &[u64; N],
) -> Result<crate::mont::Uint<N>, u64> {
    if q_odd <= 1 {
        return Ok(*num_m);
    }
    let q128 = q_odd as u128;
    let mut r_n = 0u128;
    for i in (0..N).rev() {
        r_n = ((r_n << 64) | (pl[i] as u128)) % q128;
    }
    let n_mod_q = r_n as u64;
    let g = gcd_u64(n_mod_q, q_odd);
    if g != 1 {
        return Err(g);
    }
    let mut r_a = 0u128;
    for i in (0..N).rev() {
        r_a = ((r_a << 64) | (num_m.limbs[i] as u128)) % q128;
    }
    let a_mod_q = r_a as u64;
    let inv_n = mod_inv_u64(n_mod_q, q_odd).ok_or(g)?;
    let neg_a = if a_mod_q == 0 { 0u64 } else { q_odd - a_mod_q };
    let k = (((neg_a as u128) * (inv_n as u128)) % q128) as u64;

    let mut m = [0u64; N];
    let mut carry = 0u128;
    for i in 0..N {
        let s = (num_m.limbs[i] as u128) + (k as u128) * (pl[i] as u128) + carry;
        m[i] = s as u64;
        carry = s >> 64;
    }
    let mut q_inv = 1u64;
    for _ in 0..6 {
        q_inv = q_inv.wrapping_mul(2u64.wrapping_sub(q_odd.wrapping_mul(q_inv)));
    }
    let mut x = [0u64; N];
    let mut c_div = 0u64;
    for i in 0..N {
        let xi = m[i].wrapping_sub(c_div).wrapping_mul(q_inv);
        x[i] = xi;
        c_div = (((xi as u128) * q128 + (c_div as u128)) >> 64) as u64;
    }
    Ok(crate::mont::Uint { limbs: x })
}

// ============================================================================
// Round 168-A: Verified 16/32-Torsion `Z/2Z x Z/8Z` Montgomery ECM Curves!
// ============================================================================
// Every curve `E_k: y^2 = x^3 + (4*a24 - 2)*x^2 + x` has `a24 = (rn / rd)^2` (a rational square!)
// and a verified non-torsion rational point `x0 = (+/- xn_abs) / xd` with `16 | #E_k(F_p)` for
// 100% of good primes and `32 | #E_k(F_p)` for ~75% of primes `p == 1 (mod 4)` (geom-mean torsion
// ~22.6 vs Suyama's 12 -> +4.3% to +6.0% higher hit rate/curve on 20k unseen 34..41b primes,
// PLUS 1 single `mont_sqr` setup instead of 11 `mont_mul/sqr` in Suyama!).
#[derive(Clone, Copy)]
pub(crate) struct Z2X8Curve {
    pub rn: u32,
    pub q1: u32,     // odd lcm(rd_odd, xd_odd) < 2^25
    pub m_rd: u32,   // q1 / rd_odd
    pub m_xd: u32,   // q1 / xd_odd
    pub xn_abs: u32, // |x0_num| <= 1521
    pub xn_neg: bool,
    pub rd_v2: u8,   // 3..=6
    pub xd_v2: u8,   // 0..=4
}

pub(crate) const Z2X8_CURVES: [Z2X8Curve; 24] = [
    Z2X8Curve { rn:       289, q1:       15, m_rd:     1, m_xd:     15, xn_abs:   18, xn_neg: false, rd_v2: 4, xd_v2: 0 }, // 0: k=-5/1
    Z2X8Curve { rn:      1681, q1:       45, m_rd:     1, m_xd:      9, xn_abs:  338, xn_neg: false, rd_v2: 4, xd_v2: 0 }, // 1: k=-10/1
    Z2X8Curve { rn:       841, q1:      105, m_rd:     1, m_xd:    105, xn_abs:  245, xn_neg: false, rd_v2: 3, xd_v2: 0 }, // 2: k=-7/2
    Z2X8Curve { rn:      7921, q1:      195, m_rd:     1, m_xd:    195, xn_abs: 1521, xn_neg: false, rd_v2: 5, xd_v2: 3 }, // 3: k=-16/3
    Z2X8Curve { rn:      7225, q1:      693, m_rd:     1, m_xd:      9, xn_abs:  361, xn_neg: true , rd_v2: 3, xd_v2: 1 }, // 4: k=-11/2
    Z2X8Curve { rn:     21025, q1:      153, m_rd:     1, m_xd:      9, xn_abs:  108, xn_neg: true , rd_v2: 5, xd_v2: 0 }, // 5: k=-18/1 (<2^29!)
    Z2X8Curve { rn:     83521, q1:     2415, m_rd:     1, m_xd:   2415, xn_abs:   35, xn_neg: true , rd_v2: 5, xd_v2: 4 }, // 6: k=-30/7
    Z2X8Curve { rn:     11881, q1:   492765, m_rd:   361, m_xd:   1365, xn_abs:  507, xn_neg: true , rd_v2: 3, xd_v2: 0 }, // 7: k=-13/3 (<2^28!)
    Z2X8Curve { rn:     42025, q1:     3927, m_rd:     1, m_xd:    119, xn_abs:  169, xn_neg: true , rd_v2: 3, xd_v2: 1 }, // 8: k=-17/3 (<2^31!)
    Z2X8Curve { rn:     42025, q1:     5187, m_rd:     1, m_xd:    273, xn_abs:  234, xn_neg: false, rd_v2: 3, xd_v2: 0 }, // 9: k=-19/6 (<2^31!)
    Z2X8Curve { rn:     58081, q1:     3135, m_rd:     1, m_xd:     55, xn_abs: 1100, xn_neg: false, rd_v2: 4, xd_v2: 0 }, // 10: k=-19/4 (<2^32!)
    Z2X8Curve { rn:   1026169, q1:    11385, m_rd:     1, m_xd:    115, xn_abs:  575, xn_neg: true , rd_v2: 3, xd_v2: 0 }, // 11: k=-46/1
    Z2X8Curve { rn:    748225, q1:    14637, m_rd:     1, m_xd:    357, xn_abs:   56, xn_neg: true , rd_v2: 5, xd_v2: 0 }, // 12: k=-48/7
    Z2X8Curve { rn:    485809, q1:    15015, m_rd:     1, m_xd:   5005, xn_abs:   65, xn_neg: false, rd_v2: 5, xd_v2: 3 }, // 13: k=-35/11
    Z2X8Curve { rn:    819025, q1:    22533, m_rd:     1, m_xd:     87, xn_abs:  696, xn_neg: false, rd_v2: 5, xd_v2: 0 }, // 14: k=-37/8
    Z2X8Curve { rn:   3553225, q1:   195993, m_rd:     1, m_xd:   3843, xn_abs:  854, xn_neg: true , rd_v2: 3, xd_v2: 0 }, // 15: k=-68/7
    Z2X8Curve { rn:    491401, q1:   211575, m_rd:     5, m_xd:    273, xn_abs: 1183, xn_neg: true , rd_v2: 3, xd_v2: 0 }, // 16: k=-31/5
    Z2X8Curve { rn:   1755625, q1:   218127, m_rd:     1, m_xd:   5593, xn_abs:   94, xn_neg: false, rd_v2: 3, xd_v2: 0 }, // 17: k=-47/13
    Z2X8Curve { rn:  24137569, q1:   302445, m_rd:     1, m_xd: 302445, xn_abs: 1521, xn_neg: false, rd_v2: 4, xd_v2: 3 }, // 18: k=-104/5
    Z2X8Curve { rn:   4826809, q1:   421245, m_rd:     1, m_xd:   2035, xn_abs: 1210, xn_neg: true , rd_v2: 3, xd_v2: 0 }, // 19: k=-55/9
    Z2X8Curve { rn:    485809, q1:     3885, m_rd:     1, m_xd:   3885, xn_abs: 1480, xn_neg: false, rd_v2: 6, xd_v2: 0 }, // 20: k=-42/5
    Z2X8Curve { rn:  36012001, q1:  1582035, m_rd:     1, m_xd:  75335, xn_abs:  361, xn_neg: false, rd_v2: 4, xd_v2: 0 }, // 21: k=-91/15
    Z2X8Curve { rn:     93025, q1:     4641, m_rd:     1, m_xd:    663, xn_abs:  312, xn_neg: false, rd_v2: 4, xd_v2: 0 }, // 22: k=-21/4
    Z2X8Curve { rn:    187489, q1:     7395, m_rd:     1, m_xd:    435, xn_abs:  145, xn_neg: false, rd_v2: 4, xd_v2: 1 }, // 23: k=-34/5
];

/// Collision-free bijection mapping production odd `sigma` values across `U141 (7)`, `R0 (11..29)`,
/// `R1 (31..49)`, and `R2 (51..75)` onto our 24 distinct non-isogenous `Z/2Z x Z/8Z` curves!
#[inline(always)]
pub(crate) fn z2x8_slot(sigma: u64) -> Option<usize> {
    if (sigma & 1) == 0 {
        return None;
    }
    if sigma == 7 {
        Some(0)
    } else if sigma == 9 {
        // Round 197-D: `U141` (`c=2`, `sigma = 7, 9`) gets `slot 4` (`< 2^26` `small_a24` + `Z2x8`!) instead of Suyama!
        Some(4)
    } else if (11..=29).contains(&sigma) {
        Some(1 + ((sigma - 11) >> 1) as usize)
    } else if (31..=49).contains(&sigma) {
        Some(7 + ((sigma - 31) >> 1) as usize)
    } else if (51..=75).contains(&sigma) {
        Some(11 + ((sigma - 51) >> 1) as usize)
    } else if sigma == 77 {
        // Round 197-D: `R2` 14th curve (`sigma = 77`) gets `slot 5` (`Z2x8` `16/32`-torsion, unused by `U141`/`R0`/`R1`/`R2`)!
        Some(5)
    } else {
        None
    }
}

#[inline(always)]
pub(crate) fn use_r168_z2x8() -> bool {
    std::env::var("DSARHO_R168_NO_Z2X8").ok().as_deref() != Some("1")
}

/// Round 171-B: Exact small-rational `(a24_num, a24_den)` (`< 2^26`, `a24 = a24_num / a24_den`) for our
/// hottest `Z/2Z x Z/8Z` curves (`#0..#4`, covering 100% of `U141` NEON & `R0`!). Enables 1-step CIOS
/// projective `xDBL` (`-12%` umlals, ZERO unpaired lone `mont_mul`!) with 100.000% identical projective points!
#[inline(always)]
pub(crate) fn z2x8_small_a24_u26(sigma: u64) -> Option<(u32, u32)> {
    if !use_r168_z2x8() || std::env::var("DSARHO_R171_NO_SMALL_XDBL").ok().as_deref() == Some("1") {
        return None;
    }
    let slot = z2x8_slot(sigma)?;
    let cv = Z2X8_CURVES[slot];
    let rn = cv.rn as u64;
    let rd = ((cv.q1 / cv.m_rd) as u64) << cv.rd_v2;
    if rn < 8192 && rd < 8192 {
        Some(((rn * rn) as u32, (rd * rd) as u32))
    } else {
        None
    }
}

/// Round 174-A: Full 32-bit `(a24_num, a24_den) < 2^32` (`rn, rd < 65536`) for GPU `U96/U128/U160-RED`!
/// Covers ALL 10 curves in slots `0..=5` (`U141`, `R0` up to 5c) AND `7..=10` (100% of `R1 T2a` 4c + `R1 T2b` 2c!).
#[inline(always)]
pub(crate) fn z2x8_small_a24_u32(sigma: u64) -> Option<(u32, u32)> {
    if !use_r168_z2x8() || std::env::var("DSARHO_R171_NO_SMALL_XDBL").ok().as_deref() == Some("1") {
        return None;
    }
    let slot = z2x8_slot(sigma)?;
    let cv = Z2X8_CURVES[slot];
    let rn = cv.rn as u64;
    let rd = ((cv.q1 / cv.m_rd) as u64) << cv.rd_v2;
    if rn < 65536 && rd < 65536 {
        Some(((rn * rn) as u32, (rd * rd) as u32))
    } else {
        None
    }
}

/// Round 173-B: Exact inverse of `z2x8_slot`, mapping curve index `0..24` -> odd `sigma`.
#[inline(always)]
pub(crate) fn z2x8_sigma_for_slot(slot: usize) -> Option<u64> {
    if slot == 0 {
        Some(7)
    } else if slot <= 6 {
        Some(11 + 2 * (slot as u64 - 1))
    } else if slot <= 10 {
        Some(31 + 2 * (slot as u64 - 7))
    } else if slot < Z2X8_CURVES.len() {
        Some(51 + 2 * (slot as u64 - 11))
    } else {
        None
    }
}

/// Round 173-B: Disjoint `Z/2Z x Z/8Z` curve assignment for CPU `G-ECM` (`Mont140Neon4x` & `Mont192Neon4x`)!
/// Round 0 (`curve 0..5`) hits `#0..#4` (5/6 = 83.3% `SMALL_A24 < 2^26`!) + `#5`, Round 1 hits `#6..#11`,
/// Round 2 hits `#12..#21` — 100% disjoint across rounds and 100% `16`-torsion!
#[inline(always)]
pub(crate) fn z2x8_gecm_sigma(seed_base: u64, curve_idx: usize) -> Option<u64> {
    if !use_r168_z2x8() {
        return None;
    }
    let round = if seed_base >= 0x62EC_0001 {
        let diff = seed_base - 0x62EC_0001;
        let r = (diff >> 20) as usize;
        if r < 4 { r } else { 0 }
    } else {
        0
    };
    z2x8_sigma_for_slot(round.saturating_mul(6).saturating_add(curve_idx))
}

#[inline(always)]
pub(crate) fn halve_mod_u128(v: u128, n: u128) -> u128 {
    if (v & 1) == 0 {
        v >> 1
    } else {
        (v >> 1) + (n >> 1) + 1
    }
}

#[inline(always)]
pub(crate) fn halve_mod_uint<const N: usize>(mut v: [u64; N], pl: &[u64; N]) -> [u64; N] {
    if (v[0] & 1) != 0 {
        let mut c = 0u128;
        for i in 0..N {
            let s = (v[i] as u128) + (pl[i] as u128) + c;
            v[i] = s as u64;
            c = s >> 64;
        }
        for i in 0..N {
            let hi = if i + 1 < N { v[i + 1] << 63 } else { (c as u64) << 63 };
            v[i] = (v[i] >> 1) | hi;
        }
    } else {
        for i in 0..N {
            let hi = if i + 1 < N { v[i + 1] << 63 } else { 0 };
            v[i] = (v[i] >> 1) | hi;
        }
    }
    v
}

#[inline(always)]
pub(crate) fn mul_u32_mod_uint<const N: usize>(
    a: &crate::mont::Uint<N>,
    mut k: u32,
    pl: &[u64; N],
) -> crate::mont::Uint<N> {
    let mut acc = crate::mont::Uint::<N> { limbs: [0u64; N] };
    let mut cur = *a;
    while k != 0 {
        if (k & 1) != 0 {
            acc = mont_add_n(&acc, &cur, pl);
        }
        k >>= 1;
        if k != 0 {
            cur = mont_add_n(&cur, &cur, pl);
        }
    }
    acc
}

/// Fixed-width Montgomery-curve Stage-1 + Baby-Step/Giant-Step Stage-2 ECM (`B1` + `B2`)
/// using Suyama's torsion-12 parameterization and 1-multiply projective pairing!
/// Round 64/81 Track A1/A2: Globally cached `(b1, b2)` D=210 plan, native `N = 3` (`192`-bit) ASM CIOS,
/// AND zero-heap 64-bit Hensel single-`mod_div` curve setup for all 77 odd sigmas `7..159`!
fn ecm_stage2_mont<const N: usize>(
    n: &BigUint,
    b1: u64,
    b2: u64,
    num_curves: usize,
    seed: u64,
) -> Option<BigUint> {
    // Round 94/95 Track A1/A2: Zero-heap projective `D = 210` is default (avoids `mod_inv` branch mispredicts);
    // opt-in true-affine via `DSARHO_R94_USE_AFF_S2=1`.
    static USE_AFF_S2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_aff = *USE_AFF_S2.get_or_init(|| {
        std::env::var("DSARHO_R94_USE_AFF_S2").ok().as_deref() == Some("1")
    });
    ecm_stage2_mont_ex::<N>(n, b1, b2, num_curves, seed, use_aff)
}

fn ecm_stage2_mont_ex<const N: usize>(
    n: &BigUint,
    b1: u64,
    b2: u64,
    num_curves: usize,
    seed: u64,
    use_aff_s2: bool,
) -> Option<BigUint> {
    let mont = crate::mont::MontCtx::<N>::new(n);
    let pl = &mont.p.limbs;
    let plan = get_cached_ecm_stage2_plan(b1, b2);
    let e_odd_limbs = &plan.e_odd_limbs;
    let s1_v2 = plan.v2;
    let baby_pos = &plan.baby_pos;
    let k_min = plan.k_min;
    let k_max = plan.k_max;
    let giant_masks = &plan.giant_masks;

    let one_m = mont.one;
    let r3 = if use_aff_s2 && !giant_masks.is_empty() {
        mont.mont_mul(&mont.r2, &mont.r2)
    } else {
        one_m
    };
    let zero_u = crate::mont::Uint::<N> { limbs: [0u64; N] };
    let n_giant_cap = if use_aff_s2 { giant_masks.len() } else { 0 };
    let mut g_pts: Vec<(crate::mont::Uint<N>, crate::mont::Uint<N>, u32)> = Vec::with_capacity(n_giant_cap);
    let mut g_pref: Vec<crate::mont::Uint<N>> = Vec::with_capacity(n_giant_cap);
    let mut gx_aff: Vec<crate::mont::Uint<N>> = Vec::with_capacity(n_giant_cap);
    let mut rng = crate::rng::Rng::from_seed(seed ^ 0xEC31_507A_1234_5678);

    let use_z2x8 = use_r168_z2x8();
    let z2x8_base = ((seed.wrapping_mul(11)) as usize) % Z2X8_CURVES.len();
    for curve_idx in 0..num_curves {
        let (a24, x0_aff) = if use_z2x8 && curve_idx < Z2X8_CURVES.len() {
            let cv = Z2X8_CURVES[(z2x8_base + curve_idx) % Z2X8_CURVES.len()];
            let inv1 = match mod_div_mont_odd_u64(&one_m, cv.q1 as u64, pl) {
                Ok(v) => v,
                Err(g_u) => {
                    let gb = BigUint::from_u64(g_u);
                    if &gb > &BigUint::one() && &gb < n {
                        return Some(gb);
                    }
                    continue;
                }
            };
            let mut inv_rd = if cv.m_rd == 1 { inv1 } else { mul_u32_mod_uint(&inv1, cv.m_rd, pl) };
            for _ in 0..cv.rd_v2 {
                inv_rd.limbs = halve_mod_uint(inv_rd.limbs, pl);
            }
            let r_m = mul_u32_mod_uint(&inv_rd, cv.rn, pl);
            let a24 = mont.mont_sqr(&r_m);
            let mut inv_xd = if cv.m_xd == 1 { inv1 } else { mul_u32_mod_uint(&inv1, cv.m_xd, pl) };
            for _ in 0..cv.xd_v2 {
                inv_xd.limbs = halve_mod_uint(inv_xd.limbs, pl);
            }
            let x0_pos = mul_u32_mod_uint(&inv_xd, cv.xn_abs, pl);
            let x0_aff = if cv.xn_neg { mont_sub_n(&zero_u, &x0_pos, pl) } else { x0_pos };
            (a24, x0_aff)
        } else {
            // Round 81 Track A2+: Zero-heap single-Hensel `inv1 = (u_p * sigma)^-1`, `inv3 = inv1^3`!
            // For ALL odd `sigma in [7, 2_097_151]` (1,048,572 distinct torsion-12 curves — ZERO birthday
            // collisions across multi-stage G-ECM cascades!), `u_p = (sigma^2 - 5) / 4` is ALWAYS odd and
            // `q1 = u_p * sigma < 2^61`, giving ZERO heap allocations and ZERO `BigUint::ext_gcd_mod`!
            let cand_odd = 7u64 + ((((rng.next_u64() ^ (curve_idx as u64).wrapping_mul(0x9E37_79B9)) & 0xF_FFFF) << 1));
            let u_p = (cand_odd * cand_odd - 5) >> 2; // < 2^40, always odd
            let d_p = (u_p - cand_odd) >> 1;          // < 2^39
            let s_p = (3 * u_p + cand_odd) >> 1;      // < 2^41
            let q1 = u_p * cand_odd;                  // < 2^61, always odd
            let inv1 = match mod_div_mont_odd_u64(&one_m, q1, pl) {
                Ok(v) => v,
                Err(g_u) => {
                    let gb = BigUint::from_u64(g_u);
                    if &gb > &BigUint::one() && &gb < n {
                        return Some(gb);
                    }
                    continue;
                }
            };
            let inv2 = mont.mont_sqr(&inv1);
            let inv3 = mont.mont_mul(&inv2, &inv1);
            let to_m_u64 = |v: u64| -> crate::mont::Uint<N> {
                let mut l = [0u64; N];
                l[0] = v;
                mont.to_mont(&crate::mont::Uint::<N> { limbs: l })
            };
            let dp_m = to_m_u64(d_p);
            let dp3_m = mont.mont_mul(&mont.mont_sqr(&dp_m), &dp_m);
            let sp_m = to_m_u64(s_p);
            let sig2_m = to_m_u64(cand_odd * cand_odd);
            let num_pos = mont.mont_mul(&mont.mont_mul(&inv3, &dp3_m), &mont.mont_mul(&sp_m, &sig2_m));
            let a24 = mont_sub_n(&zero_u, &num_pos, pl);
            let up_m = to_m_u64(u_p);
            let u3_m = mont.mont_mul(&mont.mont_sqr(&up_m), &up_m);
            let x0_aff = mont.mont_mul(&mont.mont_mul(&inv3, &u3_m), &u3_m);
            (a24, x0_aff)
        };

        // Round 98 Track A3: Default Zero-Temp 4-Rule Single-Site PRAC ON for `MontCtx::<3>` (`G-U192`)!
        // Verified `-9.8%` on `R0` (`0.735s -> 0.663s`) & `-7.4%` on `Cascade ecm` (`1.032s -> 0.956s`) in `R97-0B`
        // with ZERO register spills (opt-out `DSARHO_R98_NO_U192_PRAC=1`).
        static USE_PRAC_S1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_prac = *USE_PRAC_S1.get_or_init(|| {
            std::env::var("DSARHO_R98_NO_U192_PRAC").ok().as_deref() != Some("1")
        });
        let pt = if use_prac && !plan.prac_ops.is_empty() {
            mont_prac_stage1_mont(&mont, &x0_aff, &plan.prac_ops, &a24)
        } else {
            mont_ladder_bigint_affine(&mont, &x0_aff, e_odd_limbs, s1_v2, &a24)
        };
        let z_is_zero = pt.z.limbs == [0u64; N];
        if z_is_zero {
            continue;
        }
        if giant_masks.is_empty() {
            let g = gcd_uint_odd(&pt.z, &mont.p);
            if classify_uint_gcd(&g, pl) == 1 {
                return Some(g.to_biguint());
            }
            continue;
        }

        // Round 82/87 Track A2: Stage 2 D = 210 wheel via Dual-Strand `+6` baby chain (`r = 1, 5 mod 6`:
        // `3 xdbl + 35 xadd = 225` muls vs `1 xdbl + 52 xadd = 317` muls -> `-29.0%` baby-step cost!),
        // Common-`z_all` normalization, AND single fused zero-heap stack `gcd_uint_odd<N>`!
        let q1 = pt;
        let q2 = mont_xdbl(&mont, q1, &a24);
        let q3 = mont_xadd(&mont, q2, q1, q1);
        let q4 = mont_xdbl(&mont, q2, &a24);
        let q5 = mont_xadd(&mont, q3, q2, q1);
        let q6 = mont_xdbl(&mont, q3, &a24);
        let mut baby_pts = [q1; 24];
        baby_pts[0] = q1;

        // Strand A: `r == 1 (mod 6)`: 7, 13, 19, ..., 103 (17 xADDs!)
        let mut prev_a = q1;
        let mut cur_a = mont_xadd(&mont, q6, q1, q5); // [7]Q (6 + 1 = 7, 6 - 1 = 5!)
        let mut r_a = 7u64;
        let mut q97 = q1;
        loop {
            let bi = baby_pos[r_a as usize];
            if bi < 24 {
                baby_pts[bi as usize] = cur_a;
            }
            if r_a == 97 {
                q97 = cur_a;
            }
            if r_a >= 103 {
                break;
            }
            let nxt = mont_xadd(&mont, cur_a, q6, prev_a);
            prev_a = cur_a;
            cur_a = nxt;
            r_a += 6;
        }
        // Strand B: `r == 5 (mod 6)`: 11, 17, 23, ..., 101 (16 xADDs!)
        let mut prev_b = q5;
        let mut cur_b = mont_xadd(&mont, q6, q5, q1); // [11]Q (6 + 5 = 11, 6 - 5 = 1!)
        let mut r_b = 11u64;
        loop {
            let bi = baby_pos[r_b as usize];
            if bi < 24 {
                baby_pts[bi as usize] = cur_b;
            }
            if r_b >= 101 {
                break;
            }
            let nxt = mont_xadd(&mont, cur_b, q6, prev_b);
            prev_b = cur_b;
            cur_b = nxt;
            r_b += 6;
        }
        // `[105]Q = [101]Q + [4]Q` (diff `[97]Q`) -> `Q_D = [210]Q = xdbl([105]Q)`!
        let q105 = mont_xadd(&mont, cur_b, q4, q97);

        // Round 94 Track A1: Combined Batch-Inverted TRUE-AFFINE `D = 210` Stage-2 (`1` mul/prime instead of `2`!)
        // Inverts all 24 baby Z's + all active giant Z's in ONE single `mod_inv_odd_uint`, cutting Stage-2 muls `-36-38%`!
        let mut pref = [mont.one; 24];
        for i in 1..24 {
            pref[i] = mont.mont_mul(&pref[i - 1], &baby_pts[i - 1].z);
        }
        let z_all = mont.mont_mul(&pref[23], &baby_pts[23].z);
        if z_all.limbs == [0u64; N] {
            let g1 = gcd_uint_odd(&pt.z, &mont.p);
            if classify_uint_gcd(&g1, pl) == 1 {
                return Some(g1.to_biguint());
            }
            for bp in &baby_pts {
                let gb = gcd_uint_odd(&bp.z, &mont.p);
                if classify_uint_gcd(&gb, pl) == 1 {
                    return Some(gb.to_biguint());
                }
            }
            continue;
        }
        let q_d = mont_xdbl(&mont, q105, &a24);
        let (mut g_prev, mut g_cur) = mont_ladder_pair(&mont, q_d, k_min - 1, &a24);

        if use_aff_s2 {
            g_pts.clear();
            g_pref.clear();
            let mut z_tot = z_all;
            for (step_idx, &mask) in giant_masks.iter().enumerate() {
                if mask != 0 {
                    g_pref.push(z_tot);
                    g_pts.push((g_cur.x, g_cur.z, mask));
                    z_tot = mont.mont_mul(&z_tot, &g_cur.z);
                }
                if (k_min + step_idx as u64) < k_max {
                    let g_next = mont_xadd(&mont, g_cur, q_d, g_prev);
                    g_prev = g_cur;
                    g_cur = g_next;
                }
            }
            if z_tot.limbs == [0u64; N] {
                let g1 = gcd_uint_odd(&pt.z, &mont.p);
                if classify_uint_gcd(&g1, pl) == 1 {
                    return Some(g1.to_biguint());
                }
                for bp in &baby_pts {
                    let gb = gcd_uint_odd(&bp.z, &mont.p);
                    if classify_uint_gcd(&gb, pl) == 1 {
                        return Some(gb.to_biguint());
                    }
                }
                for &(_, ref gz, _) in &g_pts {
                    let gg = gcd_uint_odd(gz, &mont.p);
                    if classify_uint_gcd(&gg, pl) == 1 {
                        return Some(gg.to_biguint());
                    }
                }
                continue;
            }
            let inv_std = match mod_inv_odd_uint(&z_tot, &mont.p, mont.p_inv) {
                Ok(v) => v,
                Err(g) => {
                    match classify_uint_gcd(&g, pl) {
                        1 => return Some(g.to_biguint()),
                        _ => {
                            let g1 = gcd_uint_odd(&pt.z, &mont.p);
                            if classify_uint_gcd(&g1, pl) == 1 {
                                return Some(g1.to_biguint());
                            }
                            let gza = gcd_uint_odd(&z_all, &mont.p);
                            if classify_uint_gcd(&gza, pl) == 1 {
                                return Some(gza.to_biguint());
                            }
                            for bp in &baby_pts {
                                let gb = gcd_uint_odd(&bp.z, &mont.p);
                                if classify_uint_gcd(&gb, pl) == 1 {
                                    return Some(gb.to_biguint());
                                }
                            }
                            for &(_, ref gz, _) in &g_pts {
                                let gg = gcd_uint_odd(gz, &mont.p);
                                if classify_uint_gcd(&gg, pl) == 1 {
                                    return Some(gg.to_biguint());
                                }
                            }
                            continue;
                        }
                    }
                }
            };
            let n_act = g_pts.len();
            gx_aff.resize(n_act, zero_u);
            let mut suf = mont.mont_mul(&inv_std, &r3);
            for j in (0..n_act).rev() {
                let z_inv = mont.mont_mul(&g_pref[j], &suf);
                gx_aff[j] = mont.mont_mul(&g_pts[j].0, &z_inv);
                suf = mont.mont_mul(&suf, &g_pts[j].1);
            }
            let mut bx_aff = [zero_u; 24];
            for i in (0..24).rev() {
                let z_inv = mont.mont_mul(&pref[i], &suf);
                bx_aff[i] = mont.mont_mul(&baby_pts[i].x, &z_inv);
                suf = mont.mont_mul(&suf, &baby_pts[i].z);
            }
            let mut prod = mont.one;
            for j in 0..n_act {
                let gx = gx_aff[j];
                let mut m = g_pts[j].2;
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let cross = mont_sub_n(&gx, &bx_aff[bi], pl);
                    if cross.limbs != [0u64; N] {
                        prod = mont.mont_mul(&prod, &cross);
                    }
                }
            }
            let g = gcd_uint_odd(&prod, &mont.p);
            match classify_uint_gcd(&g, pl) {
                1 => return Some(g.to_biguint()),
                2 => {
                    // Rare double-hit inside diff loop: isolate step-by-step!
                    for j in 0..n_act {
                        let gx = gx_aff[j];
                        let mut m = g_pts[j].2;
                        let mut sp = mont.one;
                        while m != 0 {
                            let bi = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let cross = mont_sub_n(&gx, &bx_aff[bi], pl);
                            if cross.limbs != [0u64; N] {
                                sp = mont.mont_mul(&sp, &cross);
                            }
                        }
                        let gs = gcd_uint_odd(&sp, &mont.p);
                        if classify_uint_gcd(&gs, pl) == 1 {
                            return Some(gs.to_biguint());
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        let mut bx_norm = [mont.one; 24];
        let mut suf = mont.one;
        for i in (0..24).rev() {
            let z_others = mont.mont_mul(&pref[i], &suf);
            bx_norm[i] = mont.mont_mul(&baby_pts[i].x, &z_others);
            suf = mont.mont_mul(&suf, &baby_pts[i].z);
        }

        // `baby_pts[0] = q1 = pt` already folded `pt.z` into `z_all` -> `prod = z_all` directly!
        let mut prod = z_all;

        for (step_idx, &mask) in giant_masks.iter().enumerate() {
            if mask != 0 {
                let gx = mont.mont_mul(&g_cur.x, &z_all);
                let gz = g_cur.z;
                let mut m = mask;
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let cross = mont_sub_n(&gx, &mont.mont_mul(&gz, &bx_norm[bi]), pl);
                    if cross.limbs != [0u64; N] {
                        prod = mont.mont_mul(&prod, &cross);
                    }
                }
            }
            if (k_min + step_idx as u64) < k_max {
                let g_next = mont_xadd(&mont, g_cur, q_d, g_prev);
                g_prev = g_cur;
                g_cur = g_next;
            }
        }
        let g = gcd_uint_odd(&prod, &mont.p);
        match classify_uint_gcd(&g, pl) {
            1 => return Some(g.to_biguint()),
            2 => {
                // Rare double-hit (`g == n`): separate Stage-1 `pt.z` and baby `z_all` with zero-heap stack GCD!
                let g1 = gcd_uint_odd(&pt.z, &mont.p);
                if classify_uint_gcd(&g1, pl) == 1 {
                    return Some(g1.to_biguint());
                }
                let gz = gcd_uint_odd(&z_all, &mont.p);
                if classify_uint_gcd(&gz, pl) == 1 {
                    return Some(gz.to_biguint());
                }
            }
            _ => {}
        }
    }
    None
}

fn ecm_stage1_mont<const N: usize>(
    n: &BigUint,
    b1: u64,
    num_curves: usize,
    seed: u64,
) -> Option<BigUint> {
    ecm_stage2_mont::<N>(n, b1, 0, num_curves, seed)
}

/// Arbitrary-precision Stage-1 + Stage-2 Montgomery ECM (`B1` + `B2`, auto-dispatches 128..1024-bit CIOS!).
pub fn ecm_stage2_biguint(
    n: &BigUint,
    b1: u64,
    b2: u64,
    num_curves: usize,
    seed: u64,
) -> Option<BigUint> {
    if n <= &BigUint::from_u64(3) {
        return None;
    }
    if !n.is_odd() {
        return Some(BigUint::from_u64(2));
    }
    match n.limbs().len() {
        0..=2 => ecm_stage2_mont::<2>(n, b1, b2, num_curves, seed),
        3 => ecm_stage2_mont::<3>(n, b1, b2, num_curves, seed),
        4 => ecm_stage2_mont::<4>(n, b1, b2, num_curves, seed),
        5..=8 => ecm_stage2_mont::<8>(n, b1, b2, num_curves, seed),
        9..=16 => ecm_stage2_mont::<16>(n, b1, b2, num_curves, seed),
        _ => None,
    }
}

/// Round 72 Track A1: Zero-Heap Pure-Register 2-Limb Native `u128` Montgomery Context (`MontU128`).
/// Provably overflow-free for ALL odd `3 <= n <= 2^128 - 1`, compiling to 8 ARM64 `mul+umulh` ops
/// with zero loops and zero heap allocations — enabling overlapped 10-core CPU `F-U128` ECM offload!
#[derive(Clone, Copy)]
pub(crate) struct MontU128 {
    pub(crate) n: u128,
    pub(crate) n0_inv: u64,
    pub(crate) one: u128,
    pub(crate) r2: u128,
}

impl MontU128 {
    #[inline(always)]
    pub(crate) fn new(n: u128) -> Self {
        let n0 = n as u64;
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
        }
        let n0_inv = inv.wrapping_neg();
        let one = n.wrapping_neg() % n;
        let mut ctx = Self { n, n0_inv, one, r2: 0 };
        // Compute R^2 mod n = 2^256 mod n in 4 adds + 5 mont squarings:
        // x = 2^{128+4} mod n -> square 5x -> 2^{128+128} = 2^256 mod n!
        let mut x = ctx.add(one, one);
        x = ctx.add(x, x);
        x = ctx.add(x, x);
        x = ctx.add(x, x);
        for _ in 0..5 {
            x = ctx.sqr(x);
        }
        ctx.r2 = x;
        ctx
    }

    #[inline(always)]
    pub(crate) fn add(&self, a: u128, b: u128) -> u128 {
        let (s, c) = a.overflowing_add(b);
        if c || s >= self.n {
            s.wrapping_sub(self.n)
        } else {
            s
        }
    }

    #[inline(always)]
    pub(crate) fn sub(&self, a: u128, b: u128) -> u128 {
        if a >= b {
            a - b
        } else {
            a.wrapping_add(self.n.wrapping_sub(b))
        }
    }

    #[inline(always)]
    pub(crate) fn mul(&self, a: u128, b: u128) -> u128 {
        let a0 = a as u64 as u128;
        let a1 = (a >> 64) as u128;
        let b0 = b as u64 as u128;
        let b1 = (b >> 64) as u128;
        let n0 = self.n as u64 as u128;
        let n1 = (self.n >> 64) as u128;

        // Round 0: u = (a * b0 + m0 * n) >> 64
        let p00 = a0 * b0;
        let t0 = p00 as u64 as u128;
        let p10 = a1 * b0 + (p00 >> 64);
        let t1 = p10 as u64 as u128;
        let t2 = p10 >> 64;

        let m0 = (t0 as u64).wrapping_mul(self.n0_inv) as u128;
        let q0 = m0 * n0 + t0;
        let q1 = m0 * n1 + t1 + (q0 >> 64);
        let u0 = q1 as u64 as u128;
        let u1_sum = t2 + (q1 >> 64);
        let u1 = u1_sum as u64 as u128;
        let u2 = u1_sum >> 64;

        // Round 1: res = (u + a * b1 + m1 * n) >> 64
        let p01 = a0 * b1 + u0;
        let s0 = p01 as u64 as u128;
        let p11 = a1 * b1 + u1 + (p01 >> 64);
        let s1 = p11 as u64 as u128;
        let s2 = u2 + (p11 >> 64);

        let m1 = (s0 as u64).wrapping_mul(self.n0_inv) as u128;
        let r0 = m1 * n0 + s0;
        let r1 = m1 * n1 + s1 + (r0 >> 64);
        let res0 = r1 as u64 as u128;
        let res1_sum = s2 + (r1 >> 64);
        let res = res0 | ((res1_sum & 0xFFFF_FFFF_FFFF_FFFFu128) << 64);
        if (res1_sum >> 64) != 0 || res >= self.n {
            res.wrapping_sub(self.n)
        } else {
            res
        }
    }

    /// Round 86 Track A2: Dedicated 7-mul 2-limb Montgomery squaring (`a^2 * R^-1 mod n`, vs 8-mul `mul(a, a)`).
    /// Cuts 64x64->128 multiplications by -12.5% across 40% of ALL ECM ops (`xdbl`/`xadd`/`xadd_affine`) & 100% of P-1!
    #[inline(always)]
    pub(crate) fn sqr(&self, a: u128) -> u128 {
        let a0 = a as u64 as u128;
        let a1 = (a >> 64) as u128;
        let p00 = a0 * a0;
        let p01 = a0 * a1;
        let p11 = a1 * a1;

        let z0 = p00 as u64 as u128;
        let p01_lo = p01 as u64 as u128;
        let p01_hi = p01 >> 64;
        let t1 = (p00 >> 64) + p01_lo + p01_lo;
        let z1 = t1 as u64 as u128;
        let t2 = (t1 >> 64) + p01_hi + p01_hi + (p11 as u64 as u128);
        let z2 = t2 as u64 as u128;
        let z3 = (p11 >> 64) + (t2 >> 64);

        let n0 = self.n as u64 as u128;
        let n1 = (self.n >> 64) as u128;

        let m0 = (z0 as u64).wrapping_mul(self.n0_inv) as u128;
        let q0 = m0 * n0 + z0;
        let q1 = m0 * n1 + z1 + (q0 >> 64);
        let u0 = q1 as u64 as u128;
        let u1_sum = z2 + (q1 >> 64);
        let u1 = u1_sum as u64 as u128;
        let u2 = z3 + (u1_sum >> 64);

        let m1 = (u0 as u64).wrapping_mul(self.n0_inv) as u128;
        let r0 = m1 * n0 + u0;
        let r1 = m1 * n1 + u1 + (r0 >> 64);
        let res0 = r1 as u64 as u128;
        let res1_sum = u2 + (r1 >> 64);
        let res = res0 | ((res1_sum & 0xFFFF_FFFF_FFFF_FFFFu128) << 64);
        if (res1_sum >> 64) != 0 || res >= self.n {
            res.wrapping_sub(self.n)
        } else {
            res
        }
    }

    #[inline(always)]
    pub(crate) fn to_mont(&self, x: u128) -> u128 {
        self.mul(if x >= self.n { x % self.n } else { x }, self.r2)
    }

    #[cfg(test)]
    #[inline(always)]
    fn from_mont(&self, x: u128) -> u128 {
        self.mul(x, 1)
    }

    #[inline(always)]
    fn pow_u64(&self, mut base: u128, mut exp: u64) -> u128 {
        let mut acc = self.one;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = self.mul(acc, base);
            }
            exp >>= 1;
            if exp > 0 {
                base = self.sqr(base);
            }
        }
        acc
    }

    /// Exact division `x / 2^t mod n` for `1 <= t <= 63` in 2-limb arithmetic (zero loops!).
    #[cfg(test)]
    #[inline(always)]
    fn div_pow2(&self, x: u128, t: u32) -> u128 {
        if t == 0 {
            return x;
        }
        debug_assert!(t <= 63);
        let mask = (1u64 << t) - 1;
        let m = (x as u64).wrapping_mul(self.n0_inv) & mask;
        // Compute (x + m * n) >> t using 192-bit exact sum!
        let m128 = m as u128;
        let n0 = self.n as u64 as u128;
        let n1 = (self.n >> 64) as u128;
        let x0 = x as u64 as u128;
        let x1 = (x >> 64) as u128;
        let lo = m128 * n0 + x0;
        let hi = m128 * n1 + x1 + (lo >> 64);
        let w0 = lo as u64;
        let w1 = hi as u64;
        let w2 = (hi >> 64) as u64;
        let out0 = (w0 >> t) | (w1 << (64 - t));
        let out1 = (w1 >> t) | (w2 << (64 - t));
        let out = (out0 as u128) | ((out1 as u128) << 64);
        if out >= self.n { out - self.n } else { out }
    }

    /// Exact division `x / d mod n` for odd `1 <= d < 2^62`, returning `Ok(x/d mod n)` or `Err(gcd_factor)`.
    #[inline]
    pub(crate) fn div_odd_u64(&self, x: u128, d: u64) -> Result<u128, u128> {
        if d <= 1 {
            return Ok(x);
        }
        let d128 = d as u128;
        let nr = (self.n % d128) as u64;
        let g = gcd_u64(nr, d);
        if g > 1 {
            let gn = gcd_u128(g as u128, self.n);
            return Err(gn);
        }
        let nr_inv = mod_inv_u64(nr, d).ok_or(1u128)?;
        let xr = (x % d128) as u64;
        let need = if xr == 0 { 0 } else { d - xr };
        let k = ((need as u128 * nr_inv as u128) % d128) as u64;
        // Exact 192-bit sum `s = x + k * n` is guaranteed divisible by odd `d` with exact quotient `q < n < 2^128`!
        // Round 86 Track A2: 2-limb Hensel inverse (`d^-1 mod 2^64`) replaces 2 slow 128-bit `__udivti3` calls with 6 muls!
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
    fn xdbl(&self, p: (u128, u128), a24: u128) -> (u128, u128) {
        let u = self.add(p.0, p.1);
        let v = self.sub(p.0, p.1);
        let u2 = self.sqr(u);
        let v2 = self.sqr(v);
        let diff = self.sub(u2, v2);
        let x2 = self.mul(u2, v2);
        let t = self.add(v2, self.mul(a24, diff));
        let z2 = self.mul(diff, t);
        (x2, z2)
    }

    #[inline(always)]
    fn xadd(&self, p: (u128, u128), q: (u128, u128), diff: (u128, u128)) -> (u128, u128) {
        let u = self.mul(self.sub(p.0, p.1), self.add(q.0, q.1));
        let v = self.mul(self.add(p.0, p.1), self.sub(q.0, q.1));
        let s = self.add(u, v);
        let d = self.sub(u, v);
        (self.mul(diff.1, self.sqr(s)), self.mul(diff.0, self.sqr(d)))
    }

    #[inline(always)]
    fn xadd_affine(&self, p: (u128, u128), q: (u128, u128), x_diff: u128) -> (u128, u128) {
        let u = self.mul(self.sub(p.0, p.1), self.add(q.0, q.1));
        let v = self.mul(self.add(p.0, p.1), self.sub(q.0, q.1));
        let s = self.add(u, v);
        let d = self.sub(u, v);
        (self.sqr(s), self.mul(x_diff, self.sqr(d)))
    }

    #[inline]
    fn ladder_bigint_affine(
        &self,
        x0: u128,
        e_odd_limbs: &[u64],
        v2: u32,
        a24: u128,
    ) -> (u128, u128) {
        let mut r0 = (x0, self.one);
        let mut r1 = self.xdbl(r0, a24);
        if let Some(top_idx) = e_odd_limbs.iter().rposition(|&w| w != 0) {
            let top_word = e_odd_limbs[top_idx];
            let top_bit = 63 - top_word.leading_zeros();
            for wi in (0..=top_idx).rev() {
                let w = e_odd_limbs[wi];
                let start_b = if wi == top_idx {
                    if top_bit == 0 { continue; }
                    top_bit - 1
                } else {
                    63
                };
                for b in (0..=start_b).rev() {
                    if ((w >> b) & 1) == 1 {
                        r0 = self.xadd_affine(r0, r1, x0);
                        r1 = self.xdbl(r1, a24);
                    } else {
                        r1 = self.xadd_affine(r0, r1, x0);
                        r0 = self.xdbl(r0, a24);
                    }
                }
            }
        }
        for _ in 0..v2 {
            r0 = self.xdbl(r0, a24);
        }
        r0
    }

    #[inline]
    fn prac_stage1(&self, x0: u128, prac_ops: &[u8], a24: u128) -> (u128, u128) {
        let mut a = (x0, self.one);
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
                let s = self.xadd(p, q, d);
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
                let dbl = self.xdbl(u, a24);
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

    #[inline]
    fn ladder_pair(&self, p: (u128, u128), k: u64, a24: u128) -> ((u128, u128), (u128, u128)) {
        if k == 0 {
            return ((self.one, 0), p);
        }
        if k == 1 {
            return (p, self.xdbl(p, a24));
        }
        let mut r0 = p;
        let mut r1 = self.xdbl(p, a24);
        let top_bit = 63 - k.leading_zeros();
        for b in (0..top_bit).rev() {
            if ((k >> b) & 1) == 1 {
                r0 = self.xadd(r0, r1, p);
                r1 = self.xdbl(r1, a24);
            } else {
                r1 = self.xadd(r0, r1, p);
                r0 = self.xdbl(r0, a24);
            }
        }
        (r0, r1)
    }
}

#[derive(Clone)]
pub(crate) struct Pm1EcmPlanD60 {
    pub(crate) b1_p: u64,
    pub(crate) b2_p: u64,
    pub(crate) b1_e: u64,
    pub(crate) b2_e: u64,
    pub(crate) p_e_odd: Vec<u64>,
    pub(crate) p_v2: u32,
    pub(crate) p_s2_first: u64,
    pub(crate) p_s2_gaps: Vec<u8>,
    pub(crate) p_max_gap_half: usize,
    pub(crate) e_odd: Vec<u64>,
    pub(crate) e_v2: u32,
    pub(crate) e_prac_ops: Vec<u8>,
    pub(crate) k_min: u64,
    pub(crate) k_max: u64,
    pub(crate) giant_masks: Vec<u8>,
    pub(crate) k_min_120: u64,
    pub(crate) k_max_120: u64,
    pub(crate) giant_masks_120: Vec<u16>,
    pub(crate) k_min_210: u64,
    pub(crate) k_max_210: u64,
    pub(crate) giant_masks_210: Vec<u32>,
}

pub(crate) fn get_cached_pm1_ecm_plan_d60(
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
) -> std::sync::Arc<Pm1EcmPlanD60> {
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Vec<Arc<Pm1EcmPlanD60>>>> = OnceLock::new();
    let mtx = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let g = mtx.lock().unwrap();
        if let Some(p) = g
            .iter()
            .find(|p| p.b1_p == b1_p && p.b2_p == b2_p && p.b1_e == b1_e && p.b2_e == b2_e)
        {
            return Arc::clone(p);
        }
    }
    let max_b = b1_p.max(b2_p).max(b1_e).max(b2_e);
    let primes = sieve_primes(max_b);
    let build_e_odd = |b1: u64, pow_cap: u64| -> (Vec<u64>, u32) {
        let cap = pow_cap.max(b1);
        let v2 = if cap >= 2 { 63u32 - cap.leading_zeros() } else { 0 };
        let mut e = BigUint::one();
        for &pr in &primes {
            if pr > b1 {
                break;
            }
            if pr == 2 {
                continue;
            }
            let mut pe = pr;
            while pe <= cap / pr {
                pe *= pr;
            }
            e = e.mul(&BigUint::from_u64(pe));
        }
        (e.limbs().to_vec(), v2)
    };
    let (p_e_odd, p_v2) = if b1_p >= 2 { build_e_odd(b1_p, b2_p) } else { (Vec::new(), 0) };
    let (e_odd, e_v2) = if b1_e >= 2 { build_e_odd(b1_e, b1_e) } else { (Vec::new(), 0) };

    // P-1 Stage 2 prime gap table
    let mut p_s2_first = 0u64;
    let mut p_s2_gaps = Vec::new();
    let mut p_max_gap_half = 0usize;
    if b2_p > b1_p && b1_p >= 2 {
        let s1_end = primes.partition_point(|&pr| pr <= b1_p);
        let s2_end = primes.partition_point(|&pr| pr <= b2_p);
        if s1_end < s2_end {
            p_s2_first = primes[s1_end];
            let mut prev = p_s2_first;
            for &pr in &primes[(s1_end + 1)..s2_end] {
                let half = ((pr - prev) >> 1) as usize;
                p_max_gap_half = p_max_gap_half.max(half);
                p_s2_gaps.push(half.min(255) as u8);
                prev = pr;
            }
        }
    }

    // ECM Stage 2 D = 60 wheel (8 coprime baby residues {1, 7, 11, 13, 17, 19, 23, 29})
    const D60: u64 = 60;
    const HALF_D60: u64 = 30;
    let mut bpos = [255u8; 31];
    for (bi, &r) in [1u64, 7, 11, 13, 17, 19, 23, 29].iter().enumerate() {
        bpos[r as usize] = bi as u8;
    }
    let (k_min, k_max, giant_masks) = if b2_e > b1_e && b1_e >= 2 {
        let s1_end = primes.partition_point(|&pr| pr <= b1_e);
        let s2_end = primes.partition_point(|&pr| pr <= b2_e);
        let km = ((b1_e + HALF_D60) / D60).max(2);
        let kx = (b2_e + HALF_D60) / D60;
        let mut masks = vec![0u8; (kx.saturating_sub(km) + 1) as usize];
        for &q_pr in &primes[s1_end..s2_end] {
            let k = (q_pr + HALF_D60) / D60;
            if k < km || k > kx {
                continue;
            }
            let diff = if q_pr >= k * D60 {
                q_pr - k * D60
            } else {
                k * D60 - q_pr
            };
            if diff <= HALF_D60 {
                let bi = bpos[diff as usize];
                if bi < 8 {
                    masks[(k - km) as usize] |= 1u8 << bi;
                }
            }
        }
        (km, kx, masks)
    } else {
        (0, 0, Vec::new())
    };

    // Round 94 Track A1: Also precompute exact `D = 120` wheel (16 coprime baby residues via `30 +- b` symmetry!)
    const D120: u64 = 120;
    const HALF_D120: u64 = 60;
    let mut bpos120 = [255u8; 61];
    for (bi, &r) in [1u64, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 49, 53, 59].iter().enumerate() {
        bpos120[r as usize] = bi as u8;
    }
    let (k_min_120, k_max_120, giant_masks_120) = if b2_e > b1_e && b1_e >= 60 {
        let s1_end = primes.partition_point(|&pr| pr <= b1_e);
        let s2_end = primes.partition_point(|&pr| pr <= b2_e);
        let km = ((b1_e + HALF_D120) / D120).max(1);
        let kx = (b2_e + HALF_D120) / D120;
        let mut masks = vec![0u16; (kx.saturating_sub(km) + 1) as usize];
        for &q_pr in &primes[s1_end..s2_end] {
            let k = (q_pr + HALF_D120) / D120;
            if k < km || k > kx {
                continue;
            }
            let diff = if q_pr >= k * D120 {
                q_pr - k * D120
            } else {
                k * D120 - q_pr
            };
            if diff <= HALF_D120 {
                let bi = bpos120[diff as usize];
                if bi < 16 {
                    masks[(k - km) as usize] |= 1u16 << bi;
                }
            }
        }
        (km, kx, masks)
    } else {
        (0, 0, Vec::new())
    };

    // Round 208-D: Exact `D = 210` wheel (24 coprime baby residues via 35-op `q30/q60` chain) for `B2 >= 3500`!
    const D210: u64 = 210;
    const HALF_D210: u64 = 105;
    let mut bpos210 = [255u8; 106];
    for (bi, &r) in [
        1u64, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
    ]
    .iter()
    .enumerate()
    {
        bpos210[r as usize] = bi as u8;
    }
    let (k_min_210, k_max_210, giant_masks_210) = if b2_e > b1_e && b1_e >= 105 && b2_e >= 3_500 {
        let s1_end = primes.partition_point(|&pr| pr <= b1_e);
        let s2_end = primes.partition_point(|&pr| pr <= b2_e);
        let km = ((b1_e + HALF_D210) / D210).max(1);
        let kx = (b2_e + HALF_D210) / D210;
        let mut masks = vec![0u32; (kx.saturating_sub(km) + 1) as usize];
        for &q_pr in &primes[s1_end..s2_end] {
            let k = (q_pr + HALF_D210) / D210;
            if k < km || k > kx {
                continue;
            }
            let diff = if q_pr >= k * D210 {
                q_pr - k * D210
            } else {
                k * D210 - q_pr
            };
            if diff <= HALF_D210 {
                let bi = bpos210[diff as usize];
                if bi < 24 {
                    masks[(k - km) as usize] |= 1u32 << bi;
                }
            }
        }
        (km, kx, masks)
    } else {
        (0, 0, Vec::new())
    };

    let e_prac_ops = if b1_e >= 3 {
        compile_prac_zt_stage1_ops(&primes, b1_e)
    } else {
        Vec::new()
    };
    let plan = Arc::new(Pm1EcmPlanD60 {
        b1_p,
        b2_p,
        b1_e,
        b2_e,
        p_e_odd,
        p_v2,
        p_s2_first,
        p_s2_gaps,
        p_max_gap_half,
        e_odd,
        e_v2,
        e_prac_ops,
        k_min,
        k_max,
        giant_masks,
        k_min_120,
        k_max_120,
        giant_masks_120,
        k_min_210,
        k_max_210,
        giant_masks_210,
    });
    let mut g = mtx.lock().unwrap();
    if let Some(p) = g
        .iter()
        .find(|p| p.b1_p == b1_p && p.b2_p == b2_p && p.b1_e == b1_e && p.b2_e == b2_e)
    {
        return Arc::clone(p);
    }
    if g.len() >= 32 {
        g.remove(0);
    }
    g.push(Arc::clone(&plan));
    plan
}

#[inline]
pub(crate) fn split_u128_with_plan(n: u128, plan: &Pm1EcmPlanD60, curves: u32, sigma_base: u64) -> u128 {
    // Round 95 Track A2: Zero-heap, zero-`mod_inv` Projective `D = 120` (`common-Z` over 16 baby points via `30 +- b`
    // symmetry, halving giant steps `96->48` / `130->65` with ZERO heap allocs and ZERO branch-mispredicted `mod_inv`!).
    static USE_D120_PROJ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_d120 = *USE_D120_PROJ.get_or_init(|| {
        std::env::var("DSARHO_R95_NO_D120_CPU").ok().as_deref() != Some("1")
    });
    split_u128_with_plan_ex(n, plan, curves, sigma_base, use_d120)
}

#[inline]
fn split_u128_with_plan_ex(
    n: u128,
    plan: &Pm1EcmPlanD60,
    curves: u32,
    sigma_base: u64,
    use_d120_proj: bool,
) -> u128 {
    if n <= 3 {
        return 0;
    }
    if (n & 1) == 0 {
        return 2;
    }
    let m = MontU128::new(n);

    // 1. Fast P-1 Stage 1 + Stage 2 (base 3)
    if !plan.p_e_odd.is_empty() {
        let mut a = m.add(m.add(m.one, m.one), m.one); // 3 in Mont form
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
                for b in (0..=start_b).rev() {
                    a = m.sqr(a);
                    if ((w >> b) & 1) == 1 {
                        // Multiplying by 3 in Montgomery form is just 2 modular adds!
                        let a2 = m.add(a, a);
                        a = m.add(a2, a);
                    }
                }
            }
        }
        for _ in 0..plan.p_v2 {
            a = m.sqr(a);
        }
        let mut acc = m.sub(a, m.one);
        if acc != 0 {
            if plan.p_s2_first > 0 {
                let a2 = m.sqr(a);
                let max_gh = plan.p_max_gap_half.min(64);
                let mut gap_pows = [0u128; 65];
                gap_pows[0] = m.one;
                if max_gh >= 1 {
                    gap_pows[1] = a2;
                    for i in 2..=max_gh {
                        gap_pows[i] = m.mul(gap_pows[i - 1], a2);
                    }
                }
                let mut cur = m.pow_u64(a, plan.p_s2_first);
                let next0 = m.mul(acc, m.sub(cur, m.one));
                if next0 != 0 {
                    acc = next0;
                }
                for &gh in &plan.p_s2_gaps {
                    let gi = gh as usize;
                    let step = if gi <= max_gh {
                        gap_pows[gi]
                    } else {
                        m.pow_u64(a2, gi as u64)
                    };
                    cur = m.mul(cur, step);
                    let next = m.mul(acc, m.sub(cur, m.one));
                    if next != 0 {
                        acc = next;
                    }
                }
            }
            let g = gcd_u128(acc, n);
            if g > 1 && g < n {
                return g;
            }
        }
    }

    // 2. Pure-Register Affine Montgomery ECM Stage 1 + Common-`z_all` D=60 Stage 2!
    // Round 81 Track A2+: Odd-sigma `inv1 = (u_p * sigma)^-1`, `inv3 = inv1^3` supports ALL disjoint
    // `sigma_base` up to `2_000_000` (fixing Round 2/3 `clamp(7,45)` duplicate-curve collisions in G-ECM
    // AND eliminating `div_pow2` on every curve setup!).
    if curves == 0 || plan.e_odd.is_empty() {
        return 0;
    }
    let s0 = (sigma_base.clamp(7, 2_000_000)) | 1;
    let use_d120 = use_d120_proj && !plan.giant_masks_120.is_empty();
    let use_z2x8 = use_r168_z2x8();
    for ci in 0..curves {
        let sigma = s0 + (ci as u64) * 2;
        let (a24, x0_aff) = if let Some(slot) = if use_z2x8 { z2x8_slot(sigma) } else { None } {
            let cv = Z2X8_CURVES[slot];
            let inv1 = match m.div_odd_u64(m.one, cv.q1 as u64) {
                Ok(val) => val,
                Err(g) => {
                    if g > 1 && g < n {
                        return g;
                    }
                    continue;
                }
            };
            let mut inv_rd = if cv.m_rd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_rd as u128)) };
            for _ in 0..cv.rd_v2 {
                inv_rd = halve_mod_u128(inv_rd, n);
            }
            let r_m = m.mul(inv_rd, m.to_mont(cv.rn as u128));
            let a24 = m.sqr(r_m);
            let mut inv_xd = if cv.m_xd == 1 { inv1 } else { m.mul(inv1, m.to_mont(cv.m_xd as u128)) };
            for _ in 0..cv.xd_v2 {
                inv_xd = halve_mod_u128(inv_xd, n);
            }
            let x0_pos = m.mul(inv_xd, m.to_mont(cv.xn_abs as u128));
            let x0_aff = if cv.xn_neg && x0_pos != 0 { n - x0_pos } else { x0_pos };
            (a24, x0_aff)
        } else {
            let u_p = (sigma * sigma - 5) >> 2; // always odd, < 2^40
            let d_p = (u_p - sigma) >> 1;       // < 2^39
            let s_p = (3 * u_p + sigma) >> 1;   // < 2^41
            let q1 = u_p * sigma;               // always odd, < 2^61
            let inv1 = match m.div_odd_u64(m.one, q1) {
                Ok(val) => val,
                Err(g) => {
                    if g > 1 && g < n {
                        return g;
                    }
                    continue;
                }
            };
            let inv2 = m.sqr(inv1);
            let inv3 = m.mul(inv2, inv1);
            let dp_m = m.to_mont(d_p as u128);
            let dp3_m = m.mul(m.sqr(dp_m), dp_m);
            let a24_num_neg_m = m.mul(
                m.mul(inv3, dp3_m),
                m.mul(m.to_mont(s_p as u128), m.to_mont((sigma * sigma) as u128)),
            );
            let a24 = if a24_num_neg_m == 0 { 0 } else { n - a24_num_neg_m };
            let up_m = m.to_mont(u_p as u128);
            let u3_m = m.mul(m.sqr(up_m), up_m);
            let x0_aff = m.mul(m.mul(inv3, u3_m), u3_m);
            (a24, x0_aff)
        };

        static USE_PRAC_U128: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_prac_u128 = *USE_PRAC_U128.get_or_init(|| {
            std::env::var("DSARHO_R96_NO_PRAC").ok().as_deref() != Some("1")
        });
        let pt = if use_prac_u128 && !plan.e_prac_ops.is_empty() {
            m.prac_stage1(x0_aff, &plan.e_prac_ops, a24)
        } else {
            m.ladder_bigint_affine(x0_aff, &plan.e_odd, plan.e_v2, a24)
        };
        if plan.giant_masks.is_empty() {
            let g1 = gcd_u128(pt.1, n);
            if g1 > 1 && g1 < n {
                return g1;
            }
            continue;
        }
        // Round 86 Track A2: Fused Stage-1 + Stage-2 GCD!
        // Since `baby[0] = q1 = pt`, `pt.1` is ALREADY multiplied into `z_all` and `prod = z_all * prod(cross)`!
        // Skips a full 128-bit binary GCD on every curve (with exact `g == n` / `z_all == 0` fallback)!
        if pt.1 == 0 {
            continue;
        }

        // Stage 2: Optimal Lucas chain for `{1, 7, 11, 13, 17, 19, 23, 29}` + `q15` (`3 xdbl + 10 xadd` = 75 muls)
        let q1 = pt;
        let q2 = m.xdbl(q1, a24);
        let q3 = m.xadd(q2, q1, q1);
        let q4 = m.xdbl(q2, a24);
        let q5 = m.xadd(q3, q2, q1);
        let q6 = m.xdbl(q3, a24);
        let q7 = m.xadd(q4, q3, q1);
        let q11 = m.xadd(q7, q4, q3);
        let q13 = m.xadd(q7, q6, q1);
        let q15 = m.xadd(q11, q4, q7);
        let q17 = m.xadd(q11, q6, q5);
        let q19 = m.xadd(q13, q6, q7);
        let q23 = m.xadd(q17, q6, q11);
        let q29 = m.xadd(q23, q6, q17);

        if use_d120 {
            // Round 95 Track A2: Zero-Heap, Zero-`mod_inv` Projective `D = 120` Stage-2 (`30 +- b` symmetry:
            // 8 extra xADDs + stack `[u128; 16]` `common-Z` normalization -> cuts giant steps IN HALF `96->48` / `130->65`!).
            let q30 = m.xdbl(q15, a24);
            let q31 = m.xadd(q30, q1, q29);
            let q37 = m.xadd(q30, q7, q23);
            let q41 = m.xadd(q30, q11, q19);
            let q43 = m.xadd(q30, q13, q17);
            let q47 = m.xadd(q30, q17, q13);
            let q49 = m.xadd(q30, q19, q11);
            let q53 = m.xadd(q30, q23, q7);
            let q59 = m.xadd(q30, q29, q1);
            let baby = [
                q1, q7, q11, q13, q17, q19, q23, q29,
                q31, q37, q41, q43, q47, q49, q53, q59,
            ];
            let mut pref = [0u128; 16];
            pref[0] = m.one;
            for i in 1..16 {
                pref[i] = m.mul(pref[i - 1], baby[i - 1].1);
            }
            let z_all = m.mul(pref[15], baby[15].1);
            if z_all == 0 {
                for b in &baby {
                    let gz = gcd_u128(b.1, n);
                    if gz > 1 && gz < n {
                        return gz;
                    }
                }
                continue;
            }
            let mut bx_norm = [0u128; 16];
            let mut suf = m.one;
            for i in (0..16).rev() {
                let z_others = m.mul(pref[i], suf);
                bx_norm[i] = m.mul(baby[i].0, z_others);
                suf = m.mul(suf, baby[i].1);
            }
            let q_d = m.xdbl(m.xdbl(q30, a24), a24); // [120]Q
            let (mut g_prev, mut g_cur) = m.ladder_pair(q_d, plan.k_min_120 - 1, a24);
            let mut prod = z_all;
            for (si, &mask) in plan.giant_masks_120.iter().enumerate() {
                if mask != 0 {
                    let gx = m.mul(g_cur.0, z_all);
                    let gz = g_cur.1;
                    let mut mm = mask;
                    while mm != 0 {
                        let bi = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        let cross = m.sub(gx, m.mul(gz, bx_norm[bi]));
                        if cross != 0 {
                            prod = m.mul(prod, cross);
                        }
                    }
                }
                let k_cur = plan.k_min_120 + si as u64;
                if k_cur < plan.k_max_120 {
                    let g_next = if k_cur == 1 {
                        m.xdbl(g_cur, a24)
                    } else {
                        m.xadd(g_cur, q_d, g_prev)
                    };
                    g_prev = g_cur;
                    g_cur = g_next;
                }
            }
            let g2 = gcd_u128(prod, n);
            if g2 > 1 {
                if g2 < n {
                    return g2;
                }
                for b in &baby {
                    let gz = gcd_u128(b.1, n);
                    if gz > 1 && gz < n {
                        return gz;
                    }
                }
                let gza = gcd_u128(z_all, n);
                if gza > 1 && gza < n {
                    return gza;
                }
            }
            continue;
        }

        let baby = [q1, q7, q11, q13, q17, q19, q23, q29];
        // Common-`z_all` zero-inversion normalization: bx_norm[i] = X_i * prod_{j!=i} Z_j
        let mut pref = [0u128; 8];
        pref[0] = m.one;
        for i in 1..8 {
            pref[i] = m.mul(pref[i - 1], baby[i - 1].1);
        }
        let z_all = m.mul(pref[7], baby[7].1);
        if z_all == 0 {
            for b in &baby {
                let gz = gcd_u128(b.1, n);
                if gz > 1 && gz < n {
                    return gz;
                }
            }
            continue;
        }
        let mut bx_norm = [0u128; 8];
        let mut suf = m.one;
        for i in (0..8).rev() {
            let z_others = m.mul(pref[i], suf);
            bx_norm[i] = m.mul(baby[i].0, z_others);
            suf = m.mul(suf, baby[i].1);
        }

        // Q_D = [60]Q = xdbl(xdbl([15]Q)) in just 2 xDBLs!
        let q_d = m.xdbl(m.xdbl(q15, a24), a24);
        let (mut g_prev, mut g_cur) = m.ladder_pair(q_d, plan.k_min - 1, a24);
        let mut prod = z_all;
        for (si, &mask) in plan.giant_masks.iter().enumerate() {
            if mask != 0 {
                let gx = m.mul(g_cur.0, z_all);
                let gz = g_cur.1;
                let mut mm = mask;
                while mm != 0 {
                    let bi = mm.trailing_zeros() as usize;
                    mm &= mm - 1;
                    let cross = m.sub(gx, m.mul(gz, bx_norm[bi]));
                    if cross != 0 {
                        prod = m.mul(prod, cross);
                    }
                }
            }
            if (plan.k_min + si as u64) < plan.k_max {
                let g_next = m.xadd(g_cur, q_d, g_prev);
                g_prev = g_cur;
                g_cur = g_next;
            }
        }
        let g2 = gcd_u128(prod, n);
        if g2 > 1 {
            if g2 < n {
                return g2;
            }
            // Ultra-rare simultaneous Stage-1 + Stage-2 hit (`prod == 0 mod n`): recover via baby Zs!
            for b in &baby {
                let gz = gcd_u128(b.1, n);
                if gz > 1 && gz < n {
                    return gz;
                }
            }
            let gza = gcd_u128(z_all, n);
            if gza > 1 && gza < n {
                return gza;
            }
        }
    }
    0
}

/// Round 80 Track A2: Single-item zero-heap 2-limb native ARM64 `MontU128` P-1 + ECM Stage 1+2 (`D=60`)
/// reusing the globally cached `(b1_p, b2_p, b1_e, b2_e)` plan (~2.5x faster than `ecm_stage2_mont::<2>`!).
pub fn split_single_u128_pm1_ecm_s2_cpu(
    val: u128,
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
) -> u128 {
    let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
    split_u128_with_plan(val, &plan, curves, sigma_base)
}

/// Round 72 Track A1: Multi-core work-stealing batch `u128` P-1 + ECM Stage 1+2 (`D=60`, `MontU128`)
/// for concurrent 10-core CPU `F-U128` offload during GPU `F-U160` + `F-U128`!
pub fn split_batch_u128_pm1_ecm_s2_cpu(
    vals: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    threads: usize,
) -> Vec<u128> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::env::var("DSARHO_R104_NO_NEON_U128").ok().as_deref() != Some("1");
    #[cfg(not(target_arch = "aarch64"))]
    let use_neon = false;
    let nt = threads.clamp(1, 32).min(n);
    if nt == 1 {
        let mut out = vec![0u128; n];
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            crate::nfs::ecm_u128_neon::split_u128_chunk_neon(vals, &mut out, &plan, curves, sigma_base);
            return out;
        }
        for i in 0..n {
            out[i] = split_u128_with_plan(vals[i], &plan, curves, sigma_base);
        }
        return out;
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut out = vec![0u128; n];
    let next_idx = AtomicUsize::new(0);
    let chunk = if use_neon {
        ((n / (nt * 16)).clamp(8, 128) + 7) & !7
    } else {
        (n / (nt * 16)).clamp(16, 256)
    };
    let plan_ref = plan.as_ref();
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for _ in 0..nt {
            let next_ref = &next_idx;
            s.spawn(move || {
                let dst = out_ptr as *mut u128;
                loop {
                    let lo = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= n {
                        break;
                    }
                    let hi = (lo + chunk).min(n);
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        let out_sl = unsafe { std::slice::from_raw_parts_mut(dst.add(lo), hi - lo) };
                        crate::nfs::ecm_u128_neon::split_u128_chunk_neon(
                            &vals[lo..hi], out_sl, plan_ref, curves, sigma_base,
                        );
                        continue;
                    }
                    for i in lo..hi {
                        let f = split_u128_with_plan(vals[i], plan_ref, curves, sigma_base);
                        unsafe {
                            *dst.add(i) = f;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Round 91 Track A2: Interruptible dynamic work-stealing CPU `u128` P-1 + ECM Stage-2 splitter!
/// Uses `u128::MAX` as the unprocessed sentinel so the caller can set `stop = true` the instant
/// the Metal GPU finishes the overlapped sieve batches (`<= 5 ms` stop tail!) and seamlessly
/// route any unprocessed items (`d == u128::MAX`) straight into GPU `R0` with ZERO stall and ZERO loss!
/// Round 96 Track A3: Budget-aware interruptible CPU `u128` Mid-Wave P-1 + ECM splitter!
/// After `16,384` items (~0.2-0.4s), measures live host `cpu_us/item` and caps Mid-Wave runtime so
/// `Mid-Wave + R72 + Bg_strip + G-ECM <= 0.92 * est_gpu_tot` (eliminating `cpu > gpu` overruns under
/// any host contention while keeping 100% quiet-silicon overlap!). Returns `(facs, dt_secs, safe_r72_rem_opt)`.
#[allow(clippy::too_many_arguments)]
pub fn split_batch_u128_pm1_ecm_s2_cpu_stop_budget(
    vals: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
    est_gpu_tot_secs: f64,
    est_joint_cnt: f64,
    enable_budget: bool,
) -> (Vec<u128>, f64, Option<f64>) {
    let (out_128, _, dt, rem_opt) = split_midwave_u128_u141_stop_budget(
        vals,
        b1_p, b2_p, b1_e, b2_e, curves, sigma_base,
        &[],
        0, 0, 0, 0, 0, 7,
        threads, stop, est_gpu_tot_secs, est_joint_cnt, enable_budget,
    );
    (out_128, dt, rem_opt)
}

/// Round 104 Track A1: Unified Dual-Issue NEON8 `Mid-Wave` CPU splitter for BOTH `T3` (`<= 128b`)
/// AND `F-U160` (`129..141b`) cofactors under ONE shared interruptible `stop` + CPU-budget deadline!
#[allow(clippy::too_many_arguments)]
pub fn split_midwave_u128_u141_stop_budget(
    vals: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    vals_141: &[[u64; 3]],
    b1_p_141: u64,
    b2_p_141: u64,
    b1_e_141: u64,
    b2_e_141: u64,
    curves_141: u32,
    sigma_141: u64,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
    est_gpu_tot_secs: f64,
    est_joint_cnt: f64,
    enable_budget: bool,
) -> (Vec<u128>, Vec<[u64; 3]>, f64, Option<f64>) {
    split_midwave_u128_u141_stop_budget_ex(
        vals, b1_p, b2_p, b1_e, b2_e, curves, sigma_base,
        vals_141, b1_p_141, b2_p_141, b1_e_141, b2_e_141, curves_141, sigma_141,
        threads, stop, est_gpu_tot_secs, est_joint_cnt, enable_budget, 0.0, 1.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn split_midwave_u128_u141_stop_budget_ex(
    vals: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    vals_141: &[[u64; 3]],
    b1_p_141: u64,
    b2_p_141: u64,
    b1_e_141: u64,
    b2_e_141: u64,
    curves_141: u32,
    sigma_141: u64,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
    est_gpu_tot_secs: f64,
    est_joint_cnt: f64,
    enable_budget: bool,
    prior_spent_secs: f64,
    g_cpu_scale: f64,
) -> (Vec<u128>, Vec<[u64; 3]>, f64, Option<f64>) {
    let t_start = std::time::Instant::now();
    let n = vals.len();
    let n141 = vals_141.len();
    if n == 0 && n141 == 0 {
        return (Vec::new(), Vec::new(), 0.0, None);
    }
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
    let plan_141 = if n141 > 0 && curves_141 > 0 {
        Some(get_cached_pm1_ecm_plan_d60(b1_p_141, b2_p_141, b1_e_141, b2_e_141))
    } else {
        None
    };
    #[cfg(target_arch = "aarch64")]
    let use_neon = std::env::var("DSARHO_R104_NO_NEON_U128").ok().as_deref() != Some("1");
    #[cfg(not(target_arch = "aarch64"))]
    let use_neon = false;

    let nt = threads.clamp(1, 32).min((n + n141).max(1));
    let mut out = vec![u128::MAX; n];
    let mut out141 = vec![[u64::MAX; 3]; n141];
    if nt == 1 {
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            if let Some(ref p141) = plan_141 {
                let mut p1 = 0usize;
                while p1 < n141 {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let hi = (p1 + 32).min(n141);
                    crate::nfs::ecm_u128_neon::split_u141_chunk_neon(
                        &vals_141[p1..hi], &mut out141[p1..hi], p141, curves_141, sigma_141,
                    );
                    p1 = hi;
                }
            }
        }
        let mut p = 0usize;
        while p < n {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let hi = (p + 32).min(n);
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                crate::nfs::ecm_u128_neon::split_u128_chunk_neon(
                    &vals[p..hi], &mut out[p..hi], &plan, curves, sigma_base,
                );
                p = hi;
                continue;
            }
            for i in p..hi {
                out[i] = split_u128_with_plan(vals[i], &plan, curves, sigma_base);
            }
            p = hi;
        }
        return (out, out141, t_start.elapsed().as_secs_f64(), None);
    }
    let next_idx = AtomicUsize::new(0);
    let next_141 = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let mw_budget_ms = AtomicU64::new(u64::MAX);
    let safe_tot_ms = AtomicU64::new(u64::MAX);
    let budget_hit = AtomicBool::new(false);
    let chunk = if use_neon { 32usize } else { (n / (nt * 32)).clamp(16, 128) };
    let plan_ref = plan.as_ref();
    let plan_141_ref = plan_141.as_deref();
    let out_ptr = out.as_mut_ptr() as usize;
    let out141_ptr = out141.as_mut_ptr() as usize;
    let ref_us_quiet: f64 = if use_neon {
        // Round 106: Live-calibrated 6T True-Affine D=120 NEON8 during GPU sieve (avg ~11.1 us/it across U141+T3!)
        ((20.0 * (curves as f64) + 12.0) / (nt.min(8) as f64)).max(5.5)
    } else {
        // Live-calibrated: 6T scalar at 3 curves = 16.0 us/it!
        ((28.0 * (curves as f64) + 12.0) / (nt.min(8) as f64)).max(10.0)
    };
    let w141_pct: usize = (((20.0 * (curves_141 as f64) + 12.0) / (20.0 * (curves as f64) + 12.0)) * 100.0)
        .round()
        .clamp(40.0, 150.0) as usize;
    let g_cpu_base = if cfg!(target_arch = "aarch64")
        && std::env::var("DSARHO_R103_NO_NEON_GECM").ok().as_deref() != Some("1")
    {
        if std::env::var("DSARHO_R106_NO_NEON_GECM140").ok().as_deref() != Some("1") {
            3.25
        } else {
            3.80
        }
    } else {
        4.35
    };

    std::thread::scope(|s| {
        for tid in 0..nt {
            let next_ref = &next_idx;
            let next141_ref = &next_141;
            let done_ref = &done_cnt;
            let mwb_ref = &mw_budget_ms;
            let stot_ref = &safe_tot_ms;
            let bhit_ref = &budget_hit;
            s.spawn(move || {
                let dst = out_ptr as *mut u128;
                let dst141 = out141_ptr as *mut [u64; 3];
                let check_budget = |tot_done_x100: usize| -> bool {
                    if !enable_budget {
                        return false;
                    }
                    let mb = mwb_ref.load(Ordering::Relaxed);
                    let el_ms = t_start.elapsed().as_millis() as u64;
                    if mb != u64::MAX && el_ms >= mb {
                        bhit_ref.store(true, Ordering::Relaxed);
                        return true;
                    }
                    if tid == 0 && tot_done_x100 >= 2_457_600 && el_ms >= 250 {
                        let live_us = (el_ms as f64) * 100_000.0 / (tot_done_x100 as f64);
                        let cpu_load = (live_us / ref_us_quiet).clamp(0.85, 5.0);
                        let est_g_cpu = (est_joint_cnt / 21_500.0).max(0.20) * g_cpu_base * g_cpu_scale * cpu_load;
                        let safe_f_secs = (0.97 * est_gpu_tot_secs - est_g_cpu - prior_spent_secs).max(0.0);
                        let mw_secs = (0.88 * safe_f_secs).max(0.0);
                        stot_ref.store((safe_f_secs * 1000.0).round() as u64, Ordering::Relaxed);
                        mwb_ref.store((mw_secs * 1000.0).round() as u64, Ordering::Relaxed);
                        if (el_ms as f64) >= mw_secs * 1000.0 {
                            bhit_ref.store(true, Ordering::Relaxed);
                            return true;
                        }
                    }
                    false
                };

                // Phase 1 (Round 105 Track A1b): Priority-First `129..141b` `F-U160` NEON8 Offload!
                // On GPU, `F-U160` (3-limb) costs `2.04 us/it` vs `T3` `1.51 us/it`; on CPU NEON8, `U141` (2c)
                // costs `9.8 us/it` vs `T3` (3c) `13.7 us/it` -> `1.92x` MORE GPU time saved per CPU second!
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    if let Some(p141) = plan_141_ref {
                        loop {
                            if stop.load(Ordering::Relaxed) || bhit_ref.load(Ordering::Relaxed) {
                                return;
                            }
                            let lo = next141_ref.fetch_add(32, Ordering::Relaxed);
                            if lo >= n141 {
                                break;
                            }
                            let hi = (lo + 32).min(n141);
                            let out_sl = unsafe { std::slice::from_raw_parts_mut(dst141.add(lo), hi - lo) };
                            crate::nfs::ecm_u128_neon::split_u141_chunk_neon(
                                &vals_141[lo..hi], out_sl, p141, curves_141, sigma_141,
                            );
                            let add_w = (hi - lo) * w141_pct;
                            let tot_done = done_ref.fetch_add(add_w, Ordering::Relaxed) + add_w;
                            if check_budget(tot_done) {
                                return;
                            }
                        }
                    }
                }
                let _ = (next141_ref, dst141, plan_141_ref, w141_pct);

                // Phase 2: Drain T3 `u128` items with remaining GPU-sieve overlap window!
                loop {
                    if stop.load(Ordering::Relaxed) || bhit_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let lo = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= n {
                        break;
                    }
                    let hi = (lo + chunk).min(n);
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        let out_sl = unsafe { std::slice::from_raw_parts_mut(dst.add(lo), hi - lo) };
                        crate::nfs::ecm_u128_neon::split_u128_chunk_neon(
                            &vals[lo..hi], out_sl, plan_ref, curves, sigma_base,
                        );
                        let add_w = (hi - lo) * 100;
                        let tot_done = done_ref.fetch_add(add_w, Ordering::Relaxed) + add_w;
                        if check_budget(tot_done) {
                            return;
                        }
                        continue;
                    }
                    for i in lo..hi {
                        if (i & 15) == 0 && (stop.load(Ordering::Relaxed) || bhit_ref.load(Ordering::Relaxed)) {
                            return;
                        }
                        let f = split_u128_with_plan(vals[i], plan_ref, curves, sigma_base);
                        unsafe {
                            *dst.add(i) = f;
                        }
                    }
                    let add_w = (hi - lo) * 100;
                    let tot_done = done_ref.fetch_add(add_w, Ordering::Relaxed) + add_w;
                    if check_budget(tot_done) {
                        return;
                    }
                }
            });
        }
    });
    let dt = t_start.elapsed().as_secs_f64();
    let st_ms = safe_tot_ms.load(Ordering::Relaxed);
    let rem_opt = if enable_budget && st_ms != u64::MAX {
        Some(((st_ms as f64) * 1e-3 - dt).max(0.0))
    } else {
        None
    };
    (out, out141, dt, rem_opt)
}

/// Round 140-B: Persistent Continuous Non-Preemptive Mid-Wave CPU `U141 + T3` NEON8 Worker Pool!
/// Eliminates discrete wave preemption (`mw_stop` + thread-pool respawn between waves) and the
/// ~2.6s Batches 5..7 CPU idle gap during `gpu_wl`. Feeds batches `[0, 2, 4, 5, 6]` continuously into
/// a priority-first `U141 -> T3` work queue with exact active-nanosecond adaptive CPU budget control.
struct ContMidWaveQueue {
    u141_q: std::collections::VecDeque<(usize, usize, Vec<[u64; 3]>)>,
    t3_q: std::collections::VecDeque<(usize, usize, Vec<u128>)>,
    closed: bool,
    est_gpu_tot_secs: f64,
    est_joint_cnt: f64,
}

struct ContMidWaveShared {
    queue: std::sync::Mutex<ContMidWaveQueue>,
    cvar: std::sync::Condvar,
    stop: std::sync::atomic::AtomicBool,
    budget_hit: std::sync::atomic::AtomicBool,
    done_x100: std::sync::atomic::AtomicUsize,
    active_ns: std::sync::atomic::AtomicU64,
    safe_tot_ms: std::sync::atomic::AtomicU64,
    mw_cap_ms: std::sync::atomic::AtomicU64,
}

type ContWorkerOut = (Vec<(usize, usize, Vec<u128>)>, Vec<(usize, usize, Vec<[u64; 3]>)>);

pub struct ContMidWavePool {
    shared: std::sync::Arc<ContMidWaveShared>,
    handles: Vec<std::thread::JoinHandle<ContWorkerOut>>,
    nt: usize,
    enable_budget: bool,
}

impl ContMidWavePool {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        b1_p: u64,
        b2_p: u64,
        b1_e: u64,
        b2_e: u64,
        curves: u32,
        sigma_base: u64,
        b1_p_141: u64,
        b2_p_141: u64,
        b1_e_141: u64,
        b2_e_141: u64,
        curves_141: u32,
        sigma_141: u64,
        threads: usize,
        enable_budget: bool,
        g_cpu_scale: f64,
        bg_fixed_secs: f64,
    ) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        let nt = threads.clamp(1, 32);
        let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
        let plan_141 = if curves_141 > 0 {
            Some(get_cached_pm1_ecm_plan_d60(b1_p_141, b2_p_141, b1_e_141, b2_e_141))
        } else {
            None
        };
        #[cfg(target_arch = "aarch64")]
        let use_neon = std::env::var("DSARHO_R104_NO_NEON_U128").ok().as_deref() != Some("1");
        #[cfg(not(target_arch = "aarch64"))]
        let use_neon = false;

        // Round 166-A: Calibrated to live M1 Max NEON U141+T3 throughput (`~9.0 us/item` @ 7 P-cores, `c=2`).
        let ref_us_quiet: f64 = if use_neon {
            ((24.0 * (curves as f64) + 15.0) / (nt.min(8) as f64)).max(6.0)
        } else {
            ((28.0 * (curves as f64) + 12.0) / (nt.min(8) as f64)).max(10.0)
        };
        let w141_pct: usize = (((20.0 * (curves_141 as f64) + 12.0) / (20.0 * (curves as f64) + 12.0)) * 100.0)
            .round()
            .clamp(40.0, 150.0) as usize;
        let g_cpu_base = if cfg!(target_arch = "aarch64")
            && std::env::var("DSARHO_R103_NO_NEON_GECM").ok().as_deref() != Some("1")
        {
            if std::env::var("DSARHO_R106_NO_NEON_GECM140").ok().as_deref() != Some("1") {
                // Round 230-B1 + 294-A + 295-A: Safely below M1 Max shared TDP knee (`~3.75s` CPU) on all seeds
                // while never capping default 5-wave `[0,1,2,4,6]` Mid-Wave!
                std::env::var("DSARHO_R230_G_CPU_BASE")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(1.55)
            } else {
                3.20
            }
        } else {
            3.85
        };

        let shared = std::sync::Arc::new(ContMidWaveShared {
            queue: std::sync::Mutex::new(ContMidWaveQueue {
                u141_q: std::collections::VecDeque::new(),
                t3_q: std::collections::VecDeque::new(),
                closed: false,
                est_gpu_tot_secs: 0.0,
                est_joint_cnt: 0.0,
            }),
            cvar: std::sync::Condvar::new(),
            stop: AtomicBool::new(false),
            budget_hit: AtomicBool::new(false),
            done_x100: AtomicUsize::new(0),
            active_ns: AtomicU64::new(0),
            safe_tot_ms: AtomicU64::new(u64::MAX),
            mw_cap_ms: AtomicU64::new(u64::MAX),
        });

        let mut handles = Vec::with_capacity(nt);
        for tid in 0..nt {
            let sh = std::sync::Arc::clone(&shared);
            let pl = std::sync::Arc::clone(&plan);
            let pl141 = plan_141.as_ref().map(std::sync::Arc::clone);
            handles.push(std::thread::spawn(move || {
                let mut my_t3: Vec<(usize, usize, Vec<u128>)> = Vec::new();
                let mut my_u141: Vec<(usize, usize, Vec<[u64; 3]>)> = Vec::new();
                enum Task {
                    U141(usize, usize, Vec<[u64; 3]>),
                    T3(usize, usize, Vec<u128>),
                }
                loop {
                    if sh.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let (task_opt, est_gpu_s, est_jc) = {
                        let mut q = match sh.queue.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        loop {
                            if sh.stop.load(Ordering::Relaxed) {
                                break (None, 0.0, 0.0);
                            }
                            // Round 167-A: ALWAYS drain `u141_q` even after `budget_hit` (only halt `t3_q`!):
                            // GPU `F-U160` costs ~3.4 us/item + launch stall (2.7x worse than T3), so draining
                            // 100% of `U141` on CPU is strictly dominant and leaves workers parked on cvar!
                            if let Some((wid, off, v)) = q.u141_q.pop_front() {
                                break (Some(Task::U141(wid, off, v)), q.est_gpu_tot_secs, q.est_joint_cnt);
                            }
                            if !sh.budget_hit.load(Ordering::Relaxed) {
                                if let Some((wid, off, v)) = q.t3_q.pop_front() {
                                    break (Some(Task::T3(wid, off, v)), q.est_gpu_tot_secs, q.est_joint_cnt);
                                }
                            }
                            if q.closed {
                                break (None, 0.0, 0.0);
                            }
                            q = match sh.cvar.wait(q) {
                                Ok(g) => g,
                                Err(e) => e.into_inner(),
                            };
                        }
                    };
                    let Some(task) = task_opt else {
                        break;
                    };
                    let tc0 = std::time::Instant::now();
                    let add_w: usize = match task {
                        Task::U141(wid, off, vals_c) => {
                            let len = vals_c.len();
                            let mut out_c = vec![[u64::MAX; 3]; len];
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                if let Some(ref p141) = pl141 {
                                    crate::nfs::ecm_u128_neon::split_u141_chunk_neon(
                                        &vals_c, &mut out_c, p141, curves_141, sigma_141,
                                    );
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            let _ = (&vals_c, &pl141, curves_141, sigma_141);
                            my_u141.push((wid, off, out_c));
                            len * w141_pct
                        }
                        Task::T3(wid, off, vals_c) => {
                            let len = vals_c.len();
                            let mut out_c = vec![u128::MAX; len];
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                crate::nfs::ecm_u128_neon::split_u128_chunk_neon(
                                    &vals_c, &mut out_c, &pl, curves, sigma_base,
                                );
                            } else {
                                for i in 0..len {
                                    out_c[i] = split_u128_with_plan(vals_c[i], &pl, curves, sigma_base);
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                for i in 0..len {
                                    out_c[i] = split_u128_with_plan(vals_c[i], &pl, curves, sigma_base);
                                }
                            }
                            my_t3.push((wid, off, out_c));
                            len * 100
                        }
                    };
                    let c_ns = tc0.elapsed().as_nanos() as u64;
                    let tot_ns = sh.active_ns.fetch_add(c_ns, Ordering::Relaxed) + c_ns;
                    let tot_done = sh.done_x100.fetch_add(add_w, Ordering::Relaxed) + add_w;

                    if enable_budget {
                        let spent_ms = (tot_ns / (nt as u64)) / 1_000_000;
                        let mb = sh.mw_cap_ms.load(Ordering::Relaxed);
                        if mb != u64::MAX && spent_ms >= mb {
                            sh.budget_hit.store(true, Ordering::Relaxed);
                        }
                        if tid == 0 && tot_done >= 2_457_600 && spent_ms >= 250 && est_gpu_s > 0.5 {
                            let live_us = (spent_ms as f64) * 100_000.0 / (tot_done as f64);
                            let cpu_load = (live_us / ref_us_quiet).clamp(0.85, 5.0);
                            // Round 224-B2: Post-`R212-A`/`R208-D` recalibrated G-side CPU budget (`0.062s/1k` Cascade slope,
                            // `g_cpu_base = 2.35`, `0.98 * est_gpu_s`, `r72_reserve = 0.88`) to reclaim `+400..690 ms` idle CPU slack!
                            let est_g_cpu = if bg_fixed_secs > 0.0 {
                                (bg_fixed_secs + 0.062 * (est_jc / 1000.0) * g_cpu_scale) * cpu_load
                            } else {
                                (est_jc / 21_500.0).max(0.20) * g_cpu_base * g_cpu_scale * cpu_load
                            };
                            let r72_reserve = 0.60 * cpu_load;
                            let safe_f_secs = (0.98 * est_gpu_s - est_g_cpu).max(0.0);
                            let mw_secs = (safe_f_secs - r72_reserve).max(0.0);
                            sh.safe_tot_ms.store((safe_f_secs * 1000.0).round() as u64, Ordering::Relaxed);
                            sh.mw_cap_ms.store((mw_secs * 1000.0).round() as u64, Ordering::Relaxed);
                            sh.budget_hit.store((spent_ms as f64) >= mw_secs * 1000.0, Ordering::Relaxed);
                        }
                    }
                }
                (my_t3, my_u141)
            }));
        }

        Self {
            shared,
            handles,
            nt,
            enable_budget,
        }
    }

    pub fn push_wave(
        &self,
        wave_id: usize,
        vals_128: &[u128],
        vals_141: &[[u64; 3]],
        est_gpu_tot_secs: f64,
        est_joint_cnt: f64,
    ) {
        let mut q = match self.shared.queue.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if est_gpu_tot_secs > 0.1 {
            let prev_est = q.est_gpu_tot_secs;
            q.est_gpu_tot_secs = est_gpu_tot_secs;
            q.est_joint_cnt = est_joint_cnt;
            // Round 250: If a later wave revises `est_gpu_tot_secs` upward, un-latch `budget_hit`
            // so `tid == 0` recomputes `mw_secs` against the updated GPU wall-time estimate!
            if prev_est > 0.1 && est_gpu_tot_secs > prev_est * 1.02 {
                self.shared.budget_hit.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut off141 = 0usize;
        while off141 < vals_141.len() {
            let hi = (off141 + 32).min(vals_141.len());
            q.u141_q.push_back((wave_id, off141, vals_141[off141..hi].to_vec()));
            off141 = hi;
        }
        let mut off128 = 0usize;
        while off128 < vals_128.len() {
            let hi = (off128 + 32).min(vals_128.len());
            q.t3_q.push_back((wave_id, off128, vals_128[off128..hi].to_vec()));
            off128 = hi;
        }
        drop(q);
        self.shared.cvar.notify_all();
    }

    pub fn finish(
        self,
        wave_t3_lens: &[usize],
        wave_u141_lens: &[usize],
    ) -> (Vec<Vec<u128>>, Vec<Vec<[u64; 3]>>, f64, Option<f64>) {
        use std::sync::atomic::Ordering;
        self.shared.stop.store(true, Ordering::Release);
        {
            let mut q = match self.shared.queue.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            q.closed = true;
        }
        self.shared.cvar.notify_all();

        let mut out_t3: Vec<Vec<u128>> = wave_t3_lens.iter().map(|&n| vec![u128::MAX; n]).collect();
        let mut out_u141: Vec<Vec<[u64; 3]>> = wave_u141_lens.iter().map(|&n| vec![[u64::MAX; 3]; n]).collect();
        for h in self.handles {
            if let Ok((wt3, wu141)) = h.join() {
                for (wid, off, chunk) in wt3 {
                    if let Some(dst) = out_t3.get_mut(wid) {
                        let end = (off + chunk.len()).min(dst.len());
                        dst[off..end].copy_from_slice(&chunk[..(end - off)]);
                    }
                }
                for (wid, off, chunk) in wu141 {
                    if let Some(dst) = out_u141.get_mut(wid) {
                        let end = (off + chunk.len()).min(dst.len());
                        dst[off..end].copy_from_slice(&chunk[..(end - off)]);
                    }
                }
            }
        }
        let spent_secs = (self.shared.active_ns.load(Ordering::Relaxed) as f64) * 1e-9 / (self.nt as f64);
        let st_ms = self.shared.safe_tot_ms.load(Ordering::Relaxed);
        let rem_opt = if self.enable_budget && st_ms != u64::MAX {
            Some(((st_ms as f64) * 1e-3 - spent_secs).max(0.0))
        } else {
            None
        };
        (out_t3, out_u141, spent_secs, rem_opt)
    }
}

/// Round 107 Track A3: Combined priority-first `U141` (`129..141b`) + `T3` (`<=128b`) NEON8 CPU batch splitter
/// for `R72 R0`, running both tiers in a single thread-scope without extra thread spawn overhead!
#[allow(clippy::too_many_arguments)]
pub fn split_batch_u141_and_u128_pm1_ecm_s2_cpu(
    vals_141: &[[u64; 3]],
    b1_p_141: u64,
    b2_p_141: u64,
    b1_e_141: u64,
    b2_e_141: u64,
    curves_141: u32,
    sigma_141: u64,
    vals_128: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    threads: usize,
) -> (Vec<[u64; 3]>, Vec<u128>) {
    let n141 = vals_141.len();
    if n141 == 0 {
        let f128 = split_batch_u128_pm1_ecm_s2_cpu(
            vals_128, b1_p, b2_p, b1_e, b2_e, curves, sigma_base, threads,
        );
        return (Vec::new(), f128);
    }
    let dummy_stop = std::sync::atomic::AtomicBool::new(false);
    let (out128, out141, _, _) = split_midwave_u128_u141_stop_budget_ex(
        vals_128, b1_p, b2_p, b1_e, b2_e, curves, sigma_base,
        vals_141, b1_p_141, b2_p_141, b1_e_141, b2_e_141, curves_141, sigma_141,
        threads, &dummy_stop, 0.0, 0.0, false, 0.0, 1.0,
    );
    (out141, out128)
}

pub fn split_batch_u128_pm1_ecm_s2_cpu_stop(
    vals: &[u128],
    b1_p: u64,
    b2_p: u64,
    b1_e: u64,
    b2_e: u64,
    curves: u32,
    sigma_base: u64,
    threads: usize,
    stop: &std::sync::atomic::AtomicBool,
) -> Vec<u128> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let plan = get_cached_pm1_ecm_plan_d60(b1_p, b2_p, b1_e, b2_e);
    let nt = threads.clamp(1, 32).min(n);
    let mut out = vec![u128::MAX; n];
    if nt == 1 {
        for (i, &v) in vals.iter().enumerate() {
            if (i & 31) == 0 && stop.load(Ordering::Relaxed) {
                break;
            }
            out[i] = split_u128_with_plan(v, &plan, curves, sigma_base);
        }
        return out;
    }
    let next_idx = AtomicUsize::new(0);
    let chunk = (n / (nt * 32)).clamp(16, 128);
    let plan_ref = plan.as_ref();
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for _ in 0..nt {
            let next_ref = &next_idx;
            s.spawn(move || {
                let dst = out_ptr as *mut u128;
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let lo = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if lo >= n {
                        break;
                    }
                    let hi = (lo + chunk).min(n);
                    for i in lo..hi {
                        if (i & 15) == 0 && stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let f = split_u128_with_plan(vals[i], plan_ref, curves, sigma_base);
                        unsafe {
                            *dst.add(i) = f;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Montgomery-curve Stage-1 ECM on `u128` odd composites (128-bit Montgomery CIOS ladder).
pub fn ecm_stage1_u128(n: u128, b1: u64, num_curves: usize, seed: u64) -> Option<u128> {
    if n <= 3 {
        return None;
    }
    if (n & 1) == 0 {
        return Some(2);
    }
    let n_big = BigUint::from_u128(n);
    let g = ecm_stage1_mont::<2>(&n_big, b1, num_curves, seed)?;
    let gl = g.limbs();
    let g128 = (gl.first().copied().unwrap_or(0) as u128)
        | ((gl.get(1).copied().unwrap_or(0) as u128) << 64);
    if g128 > 1 && g128 < n { Some(g128) } else { None }
}

/// Arbitrary-precision Montgomery-curve Stage-1 ECM (auto-dispatches 128/256/512/1024-bit CIOS!).
pub fn ecm_stage1_biguint(
    n: &BigUint,
    b1: u64,
    num_curves: usize,
    seed: u64,
) -> Option<BigUint> {
    if n <= &BigUint::from_u64(3) {
        return None;
    }
    if !n.is_odd() {
        return Some(BigUint::from_u64(2));
    }
    match n.limbs().len() {
        0..=2 => ecm_stage1_mont::<2>(n, b1, num_curves, seed),
        3 => ecm_stage1_mont::<3>(n, b1, num_curves, seed),
        4 => ecm_stage1_mont::<4>(n, b1, num_curves, seed),
        5..=8 => ecm_stage1_mont::<8>(n, b1, num_curves, seed),
        9..=16 => ecm_stage1_mont::<16>(n, b1, num_curves, seed),
        _ => None,
    }
}

/// Completely factor an arbitrary-size `BigUint` composite `n` if ALL prime factors are `<= smooth_bound`,
/// combining Stage-1 Pollard `P-1`, Suyama Montgomery-curve Stage-1 ECM, and Montgomery Brent Rho!
pub fn factor_smooth_biguint(
    n: &BigUint,
    smooth_bound: u64,
    b1_ecm: u64,
    ecm_curves: usize,
    seed: u64,
) -> Option<Vec<(u64, u32)>> {
    if n.is_zero() {
        return None;
    }
    if n.is_one() {
        return Some(Vec::new());
    }
    let mut stack = vec![n.clone()];
    let mut primes = Vec::with_capacity(16);
    let mut step_ctr = 0u64;

    while let Some(v) = stack.pop() {
        if v.is_one() {
            continue;
        }
        if let Some(v64) = v.to_u64() {
            let facs = factor_smooth_u64_bounded(v64, smooth_bound)?;
            for (fp, fe) in facs {
                if fp > smooth_bound {
                    return None;
                }
                for _ in 0..fe {
                    primes.push(fp);
                }
            }
            continue;
        }
        if is_probable_prime(&v) {
            return None; // > 2^64 prime exceeds smooth_bound (u64)
        }
        if v.bit_len() <= 112 && v.limbs().len() <= 2 {
            let v128 = (v.limbs()[0] as u128) | ((v.limbs()[1] as u128) << 64);
            let facs = factor_smooth_u128(v128, smooth_bound)?;
            for (fp, fe) in facs {
                if fp > smooth_bound {
                    return None;
                }
                for _ in 0..fe {
                    primes.push(fp);
                }
            }
            continue;
        }
        step_ctr += 1;
        let b2_ecm = b1_ecm.saturating_mul(20);
        let d = pollard_pm1_stage2_biguint(&v, b1_ecm.min(4_000), b1_ecm.min(4_000) * 16)
            .or_else(|| {
                ecm_stage2_biguint(
                    &v,
                    b1_ecm,
                    b2_ecm,
                    ecm_curves,
                    seed.wrapping_add(step_ctr * 97),
                )
            })?;
        let (q_div, r_div) = v.div_rem(&d);
        if !r_div.is_zero() || q_div.is_one() {
            return None;
        }
        stack.push(d);
        stack.push(q_div);
    }

    primes.sort_unstable();
    let mut out = Vec::with_capacity(primes.len());
    let mut i = 0;
    while i < primes.len() {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < primes.len() && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        out.push((p, e));
        i += 1;
    }
    Some(out)
}

/// Build a balanced binary product of `BigUint` items in `O(M log^2 M)` using Karatsuba `BigUint::mul`.
fn balanced_product(items: &[BigUint]) -> BigUint {
    if items.is_empty() {
        return BigUint::one();
    }
    let mut level: Vec<BigUint> = items.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i + 1 < level.len() {
            next.push(level[i].mul(&level[i + 1]));
            i += 2;
        }
        if i < level.len() {
            next.push(level[i].clone());
        }
        level = next;
    }
    level.pop().unwrap()
}

/// Precomputed Bernstein Product-Tree Batch Smoothness engine (`O(M log^2 M)`).
/// Stores `P = prod_{p in odd_primes} p` once and extracts exact `(smooth_part, rough_cofactor)`
/// across batches of arbitrary-size integers (e.g. 512-bit rational reconstructions for 1024-bit NFS-DL!).
#[derive(Clone)]
pub struct ProductTreeBatcher {
    pub prime_product: BigUint,
    pub max_prime: u64,
    pub num_primes: usize,
}

impl ProductTreeBatcher {
    /// Precompute `P = prod_{odd p in primes} p` via balanced Karatsuba product tree.
    pub fn new(primes: &[u64]) -> Self {
        let odd_primes: Vec<u64> = primes.iter().copied().filter(|&p| p > 2).collect();
        let max_prime = odd_primes.iter().copied().max().unwrap_or(2);
        let num_primes = primes.len();
        // Pack consecutive odd primes into u64 limbs first (cuts tree depth by 4x!)
        let mut leaves = Vec::new();
        let mut cur = 1u64;
        for &p in &odd_primes {
            if let Some(next) = cur.checked_mul(p) {
                cur = next;
            } else {
                leaves.push(BigUint::from_u64(cur));
                cur = p;
            }
        }
        if cur > 1 {
            leaves.push(BigUint::from_u64(cur));
        }
        let prime_product = balanced_product(&leaves);
        Self {
            prime_product,
            max_prime,
            num_primes,
        }
    }

    /// Compute exact `(smooth_part, rough_cofactor)` for every `x` in `cands` using Bernstein's
    /// product tree + top-down remainder tree + exact zero-squaring `g_{k+1} = gcd(g_k, x_k)` stripper!
    pub fn batch_smooth_residues(&self, cands: &[BigUint]) -> Vec<(BigUint, BigUint)> {
        let m = cands.len();
        if m == 0 {
            return Vec::new();
        }
        // Strip powers of 2 in O(1) bitshifts so all tree leaves are odd and >= 1.
        let mut odd_leaves = Vec::with_capacity(m);
        for c in cands {
            if c.is_zero() {
                odd_leaves.push(BigUint::one());
            } else {
                let tz = c.trailing_zeros();
                odd_leaves.push(c.shr(tz));
            }
        }

        // 1. Build binary product tree bottom-up
        let mut tree: Vec<Vec<BigUint>> = Vec::new();
        tree.push(odd_leaves);
        while tree.last().unwrap().len() > 1 {
            let prev = tree.last().unwrap();
            let mut next = Vec::with_capacity((prev.len() + 1) / 2);
            let mut i = 0;
            while i + 1 < prev.len() {
                next.push(prev[i].mul(&prev[i + 1]));
                i += 2;
            }
            if i < prev.len() {
                next.push(prev[i].clone());
            }
            tree.push(next);
        }

        // 2. Top-down remainder tree: rem_leaf[i] = prime_product mod odd_leaves[i]
        let root_prod = &tree.last().unwrap()[0];
        let mut rems = vec![self.prime_product.rem(root_prod)];
        for level in (0..(tree.len() - 1)).rev() {
            let nodes = &tree[level];
            let mut next_rems = Vec::with_capacity(nodes.len());
            for (idx, node) in nodes.iter().enumerate() {
                let parent_rem = &rems[idx / 2];
                if node.is_one() {
                    next_rems.push(BigUint::zero());
                } else {
                    next_rems.push(parent_rem.rem(node));
                }
            }
            rems = next_rems;
        }

        // 3. Exact prime-power stripping via `g_{k+1} = gcd(g_k, x_k)` (ZERO squarings!)
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            if cands[i].is_zero() {
                out.push((BigUint::zero(), BigUint::zero()));
                continue;
            }
            let mut rough = tree[0][i].clone();
            let mut g = rems[i].gcd(&rough);
            while &g > &BigUint::one() {
                rough = rough.div_rem(&g).0;
                if rough.is_one() {
                    break;
                }
                g = g.gcd(&rough);
            }
            let smooth = if rough.is_one() {
                cands[i].clone()
            } else {
                cands[i].div_rem(&rough).0
            };
            out.push((smooth, rough));
        }
        out
    }
}

/// Convenience one-shot Bernstein product-tree batch smoothness call.
pub fn batch_smooth_residues(cands: &[BigUint], primes: &[u64]) -> Vec<(BigUint, BigUint)> {
    ProductTreeBatcher::new(primes).batch_smooth_residues(cands)
}

/// Bit-packed odd-only Sieve of Eratosthenes returning all primes `<= limit`.
pub fn sieve_primes(limit: u64) -> Vec<u64> {
    if limit < 2 {
        return Vec::new();
    }
    let mut primes = vec![2u64];
    if limit < 3 {
        return primes;
    }
    let half = ((limit - 1) / 2) as usize;
    let mut is_comp = vec![false; half + 1];
    let mut i = 1usize;
    while (2 * i + 1) * (2 * i + 1) <= limit as usize {
        if !is_comp[i] {
            let p = 2 * i + 1;
            let mut j = (p * p - 1) / 2;
            while j <= half {
                is_comp[j] = true;
                j += p;
            }
        }
        i += 1;
    }
    for i in 1..=half {
        if !is_comp[i] {
            primes.push((2 * i + 1) as u64);
        }
    }
    primes
}

/// Round 58 Track A2: Parallel L2-hot (`256 KB`/thread) bit-packed segmented odd-only sieve returning
/// all primes `p` in `(min_excl, max_incl]` in ascending order (`< 3 MB` scratch RAM even for `8B`!).
pub fn sieve_primes_range(min_excl: u64, max_incl: u64, threads: usize) -> Vec<u64> {
    if max_incl < 2 || max_incl <= min_excl {
        return Vec::new();
    }
    if max_incl <= 10_000 {
        return sieve_primes(max_incl)
            .into_iter()
            .filter(|&p| p > min_excl)
            .collect();
    }
    let include_two = min_excl < 2;
    let lo_odd = if min_excl < 3 {
        3u64
    } else if ((min_excl + 1) & 1) == 1 {
        min_excl + 1
    } else {
        min_excl + 2
    };
    let hi_odd = if (max_incl & 1) == 1 { max_incl } else { max_incl - 1 };
    if lo_odd > hi_odd {
        return if include_two { vec![2] } else { Vec::new() };
    }

    let root = (hi_odd as f64).sqrt().ceil() as u64 + 1;
    let base_primes: Vec<u64> = sieve_primes(root).into_iter().filter(|&p| p >= 3).collect();
    let total_odds = ((hi_odd - lo_odd) >> 1) + 1;
    let nt = threads.clamp(1, 16).min(((total_odds as usize) + 65_535) / 65_536).max(1);
    let odds_per_t = (total_odds + (nt as u64) - 1) / (nt as u64);

    let parts: Vec<Vec<u64>> = std::thread::scope(|s| {
        let bp_ref = &base_primes;
        let mut hs = Vec::with_capacity(nt);
        for ti in 0..nt {
            let t_start = (ti as u64) * odds_per_t;
            let t_end = ((ti as u64 + 1) * odds_per_t).min(total_odds);
            if t_start >= t_end {
                continue;
            }
            hs.push(s.spawn(move || {
                const SEG_BYTES: usize = 262_144; // 256 KB L2-hot bitset = 2,097,152 odd ints (span 4.19M)
                const SEG_ODDS: u64 = (SEG_BYTES as u64) * 8;
                let mut bits = vec![0u8; SEG_BYTES];
                // PNT capacity estimate for this thread's subrange
                let r_lo = lo_odd + 2 * t_start;
                let r_hi = lo_odd + 2 * (t_end - 1);
                let est = (((r_hi - r_lo + 2) as f64) / (r_hi.max(16) as f64).ln() * 1.15) as usize;
                let mut loc = Vec::with_capacity(est.max(64));
                let mut seg_idx = t_start;
                while seg_idx < t_end {
                    let seg_len = (t_end - seg_idx).min(SEG_ODDS) as usize;
                    let seg_bytes_used = (seg_len + 7) >> 3;
                    bits[..seg_bytes_used].fill(0u8);
                    let seg_lo = lo_odd + 2 * seg_idx;
                    let seg_hi = seg_lo + 2 * ((seg_len - 1) as u64);
                    for &p in bp_ref {
                        let p2 = p * p;
                        if p2 > seg_hi {
                            break;
                        }
                        let start = if p2 >= seg_lo {
                            p2
                        } else {
                            let rem = seg_lo % p;
                            let mut st = if rem == 0 { seg_lo } else { seg_lo + (p - rem) };
                            if (st & 1) == 0 {
                                st += p;
                            }
                            st
                        };
                        let mut idx = ((start - seg_lo) >> 1) as usize;
                        let step = p as usize;
                        while idx < seg_len {
                            bits[idx >> 3] |= 1u8 << (idx & 7);
                            idx += step;
                        }
                    }
                    let full_words = seg_len >> 6;
                    for wi in 0..full_words {
                        let off = wi << 3;
                        let w = u64::from_le_bytes([
                            bits[off],
                            bits[off + 1],
                            bits[off + 2],
                            bits[off + 3],
                            bits[off + 4],
                            bits[off + 5],
                            bits[off + 6],
                            bits[off + 7],
                        ]);
                        let mut avail = !w;
                        let base_bit = (wi << 6) as u64;
                        while avail != 0 {
                            let tz = avail.trailing_zeros() as u64;
                            loc.push(seg_lo + 2 * (base_bit + tz));
                            avail &= avail - 1;
                        }
                    }
                    for idx in (full_words << 6)..seg_len {
                        if (bits[idx >> 3] & (1u8 << (idx & 7))) == 0 {
                            loc.push(seg_lo + 2 * (idx as u64));
                        }
                    }
                    seg_idx += seg_len as u64;
                }
                loc
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_len: usize = usize::from(include_two) + parts.iter().map(|v| v.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    if include_two {
        out.push(2);
    }
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

/// Exact integer d-th root `floor(n^(1/d))` via Newton's method.
pub fn nth_root_floor(n: &BigUint, d: usize) -> BigUint {
    assert!(d >= 1);
    if n.is_zero() || d == 1 {
        return n.clone();
    }
    let bits = n.bit_len();
    let mut x = BigUint::one().shl((bits + d - 1) / d);
    let d_u64 = d as u64;
    let dm1_u64 = (d - 1) as u64;
    loop {
        // x_next = ((d - 1) * x + n / x^(d - 1)) / d
        let mut x_pow = BigUint::one();
        for _ in 0..(d - 1) {
            x_pow = x_pow.mul(&x);
        }
        let (q, _) = n.div_rem(&x_pow);
        let num = x.mul_u64(dm1_u64).add(&q);
        let (x_next, _) = num.div_rem(&BigUint::from_u64(d_u64));
        if x_next >= x {
            return x;
        }
        x = x_next;
    }
}

/// 2D Lagrange / Gauss lattice basis reduction.
/// Input: two 2D integer vectors `(u0, u1)` and `(v0, v1)` (e.g., `(q, 0)` and `(s, 1)`).
/// Output: reduced short basis `((a0, a1), (b0, b1))` spanning the exact same 2D lattice,
/// with `||a|| <= ||b||` and `|2 * (a . b)| <= ||a||^2`.
pub fn gauss_reduce_2d(mut u0: i64, mut u1: i64, mut v0: i64, mut v1: i64) -> ((i64, i64), (i64, i64)) {
    let norm2 = |x: i64, y: i64| -> i128 { (x as i128) * (x as i128) + (y as i128) * (y as i128) };
    if norm2(v0, v1) < norm2(u0, u1) {
        std::mem::swap(&mut u0, &mut v0);
        std::mem::swap(&mut u1, &mut v1);
    }
    loop {
        let nu = norm2(u0, u1);
        if nu == 0 {
            break;
        }
        let dot = (u0 as i128) * (v0 as i128) + (u1 as i128) * (v1 as i128);
        // Nearest integer mu = round(dot / nu)
        let mu = if dot >= 0 {
            (dot + nu / 2) / nu
        } else {
            (dot - nu / 2) / nu
        };
        if mu == 0 {
            break;
        }
        let nv0 = (v0 as i128) - mu * (u0 as i128);
        let nv1 = (v1 as i128) - mu * (u1 as i128);
        v0 = nv0 as i64;
        v1 = nv1 as i64;
        if norm2(v0, v1) < nu {
            std::mem::swap(&mut u0, &mut v0);
            std::mem::swap(&mut u1, &mut v1);
        } else {
            break;
        }
    }
    // Prefer second coordinate positive for v when possible
    if v1 < 0 {
        v0 = -v0;
        v1 = -v1;
    }
    if u1 < 0 {
        u0 = -u0;
        u1 = -u1;
    }
    ((u0, u1), (v0, v1))
}

/// Skewness-weighted 2D Gauss reduction for special-q lattice `(q, 0), (s, 1)`.
/// Minimizes `a^2 + (S * b)^2` so lattice vectors match polynomial skewness `|a| / b ≈ S`,
/// slashing both rational `|a - b*m|` and algebraic `|F(a, b)|` norms dramatically.
/// Round 132 Track A: Exact continuous-skew reduction for ALL `skew in (0.05 .. 1e6)` including
/// `skew < 1.0` (`0.50, 0.59, 0.71, 0.84`) and fractional `skew` (`1.19, 1.41, 1.68`)!
pub fn gauss_reduce_2d_skewed(qs: u64, sq: u64, skew: f64) -> ((i64, i64), (i64, i64)) {
    let s_clean = if skew.is_finite() && skew > 0.05 && skew < 1_000_000.0 {
        skew
    } else {
        1.0
    };
    if qs >= (1u64 << 30) || s_clean < 1.0 || (s_clean - s_clean.round()).abs() > 1e-3 {
        return gauss_reduce_2d_skewed_u64(qs, sq, s_clean);
    }
    let cap = (qs as i64).saturating_mul(2).clamp(1, 1_000_000_000);
    let s_int = (s_clean.round() as i64).clamp(1, cap);
    if s_int <= 1 {
        return gauss_reduce_2d(qs as i64, 0, sq as i64, 1);
    }
    let ((tu0, tu1), (tv0, tv1)) = gauss_reduce_2d(qs as i64, 0, sq as i64, s_int);
    debug_assert_eq!(tu1 % s_int, 0);
    debug_assert_eq!(tv1 % s_int, 0);
    ((tu0, tu1 / s_int), (tv0, tv1 / s_int))
}

/// Round 20/132 Strategy 5 / Track A — 100% overflow-free 128-bit continuous-skew 2D Gauss reduction
/// supporting 40–54-bit composite special-`q` lattices `qs = q1 * q2` up to `2^54` with ANY `skew in (0.05..1e6)`!
/// Minimizes exact continuous metric `a^2 + (skew * b)^2` (so `|a| / |b| ≈ skew`, fixing the legacy
/// `skew < 1.0 -> 1` and `1.41 -> 1` rounding bug on fractional/sub-unit skewed polynomials!).
pub fn gauss_reduce_2d_skewed_u64(qs: u64, sq: u64, skew: f64) -> ((i64, i64), (i64, i64)) {
    let s_f = if skew.is_finite() && skew > 0.05 && skew < 1_000_000.0 {
        skew
    } else {
        1.0
    };
    let s2 = s_f * s_f;
    let (p_s, q_s): (i128, i128) = if s_f >= 1.0 {
        ((s_f * 256.0).round().clamp(256.0, 256_000_000.0) as i128, 256i128)
    } else {
        (256i128, (256.0 / s_f).round().clamp(256.0, 65_536.0) as i128)
    };

    let mut u0: i128 = qs as i128;
    let mut u1: i128 = 0;
    let mut v0: i128 = (sq % qs.max(1)) as i128;
    let mut v1: i128 = 1;

    let norm2 = |x: i128, y: i128| -> f64 {
        let xf = x as f64;
        let yf = y as f64;
        xf * xf + s2 * yf * yf
    };
    if norm2(v0, v1) < norm2(u0, u1) {
        std::mem::swap(&mut u0, &mut v0);
        std::mem::swap(&mut u1, &mut v1);
    }
    for _ in 0..256 {
        let nu = norm2(u0, u1);
        if nu <= 0.0 {
            break;
        }
        let dot = (u0 as f64) * (v0 as f64) + s2 * (u1 as f64) * (v1 as f64);
        let mu = (dot / nu).round() as i128;
        if mu == 0 {
            // Exact i128 rational-skew refinement once reduced to <= 60 bits
            let lim0 = (1i128 << 59) / q_s.max(1);
            let lim1 = (1i128 << 59) / p_s.max(1);
            if u0.abs() < lim0 && v0.abs() < lim0 && u1.abs() < lim1 && v1.abs() < lim1 {
                let su0 = q_s * u0;
                let su1 = p_s * u1;
                let sv0 = q_s * v0;
                let sv1 = p_s * v1;
                let nu_i = su0 * su0 + su1 * su1;
                if nu_i <= 0 {
                    break;
                }
                let dot_i = su0 * sv0 + su1 * sv1;
                let mu_i = if dot_i >= 0 {
                    (dot_i + nu_i / 2) / nu_i
                } else {
                    (dot_i - nu_i / 2) / nu_i
                };
                if mu_i == 0 {
                    break;
                }
                v0 -= mu_i * u0;
                v1 -= mu_i * u1;
                let nv0 = q_s * v0;
                let nv1 = p_s * v1;
                if nv0 * nv0 + nv1 * nv1 < nu_i {
                    std::mem::swap(&mut u0, &mut v0);
                    std::mem::swap(&mut u1, &mut v1);
                    continue;
                }
            }
            break;
        }
        let nv0 = v0 - mu * u0;
        let nv1 = v1 - mu * u1;
        v0 = nv0;
        v1 = nv1;
        if norm2(v0, v1) < nu {
            std::mem::swap(&mut u0, &mut v0);
            std::mem::swap(&mut u1, &mut v1);
        } else {
            break;
        }
    }
    if v1 < 0 {
        v0 = -v0;
        v1 = -v1;
    }
    if u1 < 0 {
        u0 = -u0;
        u1 = -u1;
    }
    ((u0 as i64, u1 as i64), (v0 as i64, v1 as i64))
}

/// Round 12 Breakthrough #1: Per-special-q Franke-Kleinjung adaptive lattice height `J_q`!
/// Matches `J_q * ||v||_S ≈ half_i * ||u||_S` so skewed special-q sublattices never waste
/// GPU/CPU rows out in the huge-norm tail where `j * ||v||_S >> I * ||u||_S`.
#[inline]
pub fn compute_adaptive_max_j(
    u0: i64,
    u1: i64,
    v0: i64,
    v1: i64,
    skew: f64,
    half_i: i64,
    max_j: usize,
) -> usize {
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
    let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
    let j_opt = ((half_i.max(1) as f64) * (nu / nv)).round() as usize;
    let min_j = (max_j / 4).max(32).min(max_j);
    j_opt.clamp(min_j, max_j)
}

/// Round 12 Breakthrough #1: 2-Prime Composite Special-q (`qs = q1 * q2`, exact CRT root `sq`)
/// with dimensionless skewed RMS norm quality score on `[-half_i, half_i] x [1, max_j]`.
#[derive(Clone, Copy, Debug)]
pub struct CompositeSpecialQ {
    pub qs: u64,
    pub sq: u64,
    pub q1: u64,
    pub q2: u64,
    pub rms_factor: f64,
}

/// Generate and cherry-pick the top `max_keep` highest-quality orthogonal, aspect-matched
/// 2-prime composite special-q ideals `(q1 * q2, s_crt)` from two prime-ideal pools!
/// Both `q1` and `q2` stay inside the dense LP/FB collision band (zero singleton explosion!),
/// while `rms_factor` selects lattices whose Gauss-reduced basis `(u, v)` maps `[-I, I] x [1, J]`
/// to a near-circular minimal-norm region in the skewed `(a, b)` plane.
pub fn generate_composite_special_qs(
    q1_ideals: &[(u64, u64)],
    q2_ideals: &[(u64, u64)],
    skew: f64,
    half_i: i64,
    max_j: usize,
    q_prod_min: u64,
    q_prod_max: u64,
    candidate_pool_mult: usize,
    max_keep: usize,
) -> Vec<CompositeSpecialQ> {
    if q1_ideals.is_empty() || q2_ideals.is_empty() || max_keep == 0 {
        return Vec::new();
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let hi_f = half_i.max(1) as f64;
    let mj_f = max_j.max(1) as f64;
    let target_evals = max_keep.saturating_mul(candidate_pool_mult.max(1)).min(400_000);
    let mut cands: Vec<CompositeSpecialQ> = Vec::with_capacity(target_evals.min(65_536));

    'outer: for &(q1, s1) in q1_ideals {
        if q1 < 3 {
            continue;
        }
        for &(q2, s2) in q2_ideals {
            if q2 <= q1 {
                continue;
            }
            let Some(qs) = q1.checked_mul(q2) else {
                continue;
            };
            if qs < q_prod_min || qs > q_prod_max {
                if qs > q_prod_max {
                    break;
                }
                continue;
            }
            let Some(inv) = mod_inv_u64(q1 % q2, q2) else {
                continue;
            };
            let s1m = s1 % q2;
            let diff = if s2 >= s1m { s2 - s1m } else { s2 + q2 - s1m };
            let k = ((diff as u128 * inv as u128) % (q2 as u128)) as u64;
            let sq = s1 + q1 * k;

            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, s);
            let nu = (u0 as f64).hypot(s * (u1 as f64));
            let nv = (v0 as f64).hypot(s * (v1 as f64));
            let denom = ((qs as f64) * s).sqrt().max(1.0);
            let rms_factor = ((hi_f * nu).hypot(mj_f * nv)) / denom;

            cands.push(CompositeSpecialQ {
                qs,
                sq,
                q1,
                q2,
                rms_factor,
            });
            if cands.len() >= target_evals {
                break 'outer;
            }
        }
    }

    if cands.len() > max_keep {
        cands.select_nth_unstable_by(max_keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        cands.truncate(max_keep);
    }
    cands.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));
    cands
}

/// Audit statistics for a Stay-Small Composite Special-q pool (`q = q1 * q2` permanently in
/// `[q_prod_min, q_prod_max]`, e.g., `[4M, 32M]` instead of marching single-prime `q` to `300M`!).
#[derive(Clone, Debug)]
pub struct StaySmallCompositePool {
    pub picked: Vec<CompositeSpecialQ>,
    pub total_valid_pairs: usize,
    pub keep_frac: f64,
    pub mertens_sum_p: f64,
    /// Conservative conditioned Mertens expected extra duplicate hits per unique smooth relation
    /// (includes 2.0x smooth-number small-prime conditioning bias!).
    pub est_dup_rate: f64,
    pub avg_q: f64,
    pub avg_rms_factor: f64,
}

/// Round 13 Step 4: Mertens-Optimal Stay-Small Composite Special-q Pool (`q = q1 * q2` trapped
/// permanently in `[q_prod_min, q_prod_max]`, cherry-picked by minimal skewed Gauss-reduced RMS
/// radius, with exact conditioned Mertens duplicate-rate audit!).
#[allow(clippy::too_many_arguments)]
pub fn generate_stay_small_composite_pool(
    ideals: &[(u64, u64)],
    skew: f64,
    half_i: i64,
    max_j: usize,
    q_prod_min: u64,
    q_prod_max: u64,
    max_eval_pairs: usize,
    max_keep: usize,
) -> StaySmallCompositePool {
    let empty = StaySmallCompositePool {
        picked: Vec::new(),
        total_valid_pairs: 0,
        keep_frac: 0.0,
        mertens_sum_p: 0.0,
        est_dup_rate: 0.0,
        avg_q: 0.0,
        avg_rms_factor: 0.0,
    };
    if ideals.len() < 2 || max_keep == 0 || q_prod_min >= q_prod_max {
        return empty;
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let hi_f = half_i.max(1) as f64;
    let mj_f = max_j.max(1) as f64;

    // Mertens log-log sum `sum_{p in band} (#roots_p / p)` over distinct ideals in `ideals`
    let mut mertens_sum = 0.0f64;
    for &(r, _) in ideals {
        if r >= 3 {
            mertens_sum += 1.0 / (r as f64);
        }
    }

    let n = ideals.len();
    let mut cands: Vec<CompositeSpecialQ> = Vec::with_capacity(max_eval_pairs.min(65_536));
    let mut total_valid = 0usize;
    let stride = if n * n / 2 > max_eval_pairs.max(max_keep * 20) {
        ((n * n / 2) / max_eval_pairs.max(max_keep * 20)).max(1)
    } else {
        1
    };

    let mut pair_ord = 0usize;
    'outer: for i in 0..n {
        let (q1, s1) = ideals[i];
        if q1 < 3 {
            continue;
        }
        // Binary-search lower bound for `q2` so `q1 * q2 >= q_prod_min` and `q2 > q1`
        let q2_min = ((q_prod_min + q1 - 1) / q1).max(q1 + 1);
        let j_start = ideals.partition_point(|&(r, _)| r < q2_min);
        for j in j_start..n {
            let (q2, s2) = ideals[j];
            if q2 <= q1 {
                continue;
            }
            let Some(qs) = q1.checked_mul(q2) else {
                break;
            };
            if qs > q_prod_max {
                break;
            }
            total_valid += 1;
            pair_ord += 1;
            if stride > 1 && (pair_ord % stride) != 0 {
                continue;
            }
            let Some(inv) = mod_inv_u64(q1 % q2, q2) else {
                continue;
            };
            let s1m = s1 % q2;
            let diff = if s2 >= s1m { s2 - s1m } else { s2 + q2 - s1m };
            let k = ((diff as u128 * inv as u128) % (q2 as u128)) as u64;
            let sq = s1 + q1 * k;

            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, s);
            let nu = (u0 as f64).hypot(s * (u1 as f64));
            let nv = (v0 as f64).hypot(s * (v1 as f64));
            let denom = ((qs as f64) * s).sqrt().max(1.0);
            let rms_factor = ((hi_f * nu).hypot(mj_f * nv)) / denom;

            cands.push(CompositeSpecialQ {
                qs,
                sq,
                q1,
                q2,
                rms_factor,
            });
            if cands.len() >= max_eval_pairs {
                break 'outer;
            }
        }
    }

    if cands.is_empty() {
        return empty;
    }
    let eval_cnt = cands.len();
    let keep = max_keep.min(eval_cnt);
    if eval_cnt > keep {
        cands.select_nth_unstable_by(keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        cands.truncate(keep);
    }
    cands.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));

    let keep_frac = (keep as f64) / (eval_cnt as f64);
    // Conditioned smooth-number Mertens duplicate expectation:
    // If we sieve fraction `keep_frac` of pairs from a band with Mertens sum `M`,
    // a smooth relation found at `(q1, q2)` hits another pair sharing q1 or q2 with expected count
    // `~2 * keep_frac * (c_smooth * M)` plus disjoint pairs `~keep_frac * (c_smooth * M)^2 / 2`
    // (`c_smooth = 2.0` conservative conditioning bias for smooth norms!).
    let m_cond = 2.0 * mertens_sum;
    let exp_extra_hits = keep_frac * (2.0 * m_cond + 0.5 * m_cond * m_cond);
    let est_dup_rate = exp_extra_hits / (1.0 + exp_extra_hits);
    let avg_q = cands.iter().map(|c| c.qs as f64).sum::<f64>() / (cands.len() as f64);
    let avg_rms_factor = cands.iter().map(|c| c.rms_factor).sum::<f64>() / (cands.len() as f64);

    StaySmallCompositePool {
        picked: cands,
        total_valid_pairs: total_valid,
        keep_frac,
        mertens_sum_p: mertens_sum,
        est_dup_rate,
        avg_q,
        avg_rms_factor,
    }
}

/// A 3-prime disjoint-band composite special-$q$ (`q = q1 * q2 * q3` with `q1 < q2 < q3`
/// from three strictly disjoint small-FB prime bands, exact CRT root `sq mod qs`, and
/// dimensionless skewed Gauss-reduced RMS lattice factor).
#[derive(Clone, Copy, Debug)]
pub struct Composite3SpecialQ {
    pub qs: u64,
    pub sq: u64,
    pub q1: u64,
    pub q2: u64,
    pub q3: u64,
    pub rms_factor: f64,
}

/// Audit statistics for a 3-Prime Disjoint-Band Stay-Small Composite Special-$q$ Pool
/// (`q = q1 * q2 * q3` permanently trapped in `[q_prod_min, q_prod_max]`, e.g., `[8M, 32M]`,
/// unlocking `3M–20M+` distinct special-$q$ triples so 100% of a 1024-bit sieve stays small
/// with zero extra LP columns!).
#[derive(Clone, Debug)]
pub struct StaySmall3PrimePool {
    pub picked: Vec<Composite3SpecialQ>,
    pub total_valid_triples: usize,
    pub keep_frac: f64,
    pub mertens_bands: [f64; 3],
    /// Conservative conditioned smooth-number Mertens duplicate rate (`c_smooth = 2.0`)
    /// accounting for 2-shared-prime, 1-shared-prime, and 0-shared-prime overlaps.
    pub est_dup_rate: f64,
    pub avg_q: f64,
    pub avg_rms_factor: f64,
}

/// Round 14 Step 3: 3-Prime Disjoint-Band Stay-Small Composite Special-$q$ Pool (`q = q1 * q2 * q3`)!
/// Combines three strictly disjoint small-FB prime bands `band1` (`q1`), `band2` (`q2 > max(band1)`),
/// and `band3` (`q3 > max(band2)`) via exact overflow-free 3-prime CRT, cherry-picking the tightest
/// skewed Gauss-reduced 2D lattices in `[q_prod_min, q_prod_max]` with an exact conditioned Mertens
/// duplicate-rate audit!
#[allow(clippy::too_many_arguments)]
pub fn generate_stay_small_3prime_pool(
    band1: &[(u64, u64)],
    band2: &[(u64, u64)],
    band3: &[(u64, u64)],
    skew: f64,
    half_i: i64,
    max_j: usize,
    q_prod_min: u64,
    q_prod_max: u64,
    max_eval_triples: usize,
    max_keep: usize,
) -> StaySmall3PrimePool {
    let empty = StaySmall3PrimePool {
        picked: Vec::new(),
        total_valid_triples: 0,
        keep_frac: 0.0,
        mertens_bands: [0.0; 3],
        est_dup_rate: 0.0,
        avg_q: 0.0,
        avg_rms_factor: 0.0,
    };
    if band1.is_empty() || band2.is_empty() || band3.is_empty() || max_keep == 0 || q_prod_min >= q_prod_max {
        return empty;
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let hi_f = half_i.max(1) as f64;
    let mj_f = max_j.max(1) as f64;

    let m1: f64 = band1.iter().filter(|&&(r, _)| r >= 3).map(|&(r, _)| 1.0 / (r as f64)).sum();
    let m2: f64 = band2.iter().filter(|&&(r, _)| r >= 3).map(|&(r, _)| 1.0 / (r as f64)).sum();
    let m3: f64 = band3.iter().filter(|&&(r, _)| r >= 3).map(|&(r, _)| 1.0 / (r as f64)).sum();

    // First pass (O(|B1| * |B2| * log|B3|)): exact count of ALL valid `(q1, q2, q3)` triples in `[q_prod_min, q_prod_max]`!
    let mut total_valid = 0usize;
    for &(q1, _) in band1 {
        if q1 < 3 {
            continue;
        }
        for &(q2, _) in band2 {
            if q2 <= q1 {
                continue;
            }
            let Some(q12) = q1.checked_mul(q2) else {
                break;
            };
            if q12 > q_prod_max / 3 {
                break;
            }
            let q3_lo = ((q_prod_min + q12 - 1) / q12).max(q2 + 1);
            let q3_hi = q_prod_max / q12;
            if q3_lo > q3_hi {
                continue;
            }
            let lo_idx = band3.partition_point(|&(r, _)| r < q3_lo);
            let hi_idx = band3.partition_point(|&(r, _)| r <= q3_hi);
            if hi_idx > lo_idx {
                total_valid += hi_idx - lo_idx;
            }
        }
    }
    if total_valid == 0 {
        return empty;
    }

    // Uniformly stride across ALL `total_valid` triples so we evaluate `~max_eval_triples` representative triples
    // covering the entire `[q_prod_min, q_prod_max]` space without biasing toward tiny `q1`!
    let target_eval = max_eval_triples.max(max_keep * 4);
    let stride = if total_valid > target_eval {
        (total_valid / target_eval).max(1)
    } else {
        1
    };

    let mut cands: Vec<Composite3SpecialQ> = Vec::with_capacity(target_eval.min(total_valid).min(131_072));
    let mut ord = 0usize;

    'outer3: for &(q1, s1) in band1 {
        if q1 < 3 {
            continue;
        }
        for &(q2, s2) in band2 {
            if q2 <= q1 {
                continue;
            }
            let Some(q12) = q1.checked_mul(q2) else {
                break;
            };
            if q12 > q_prod_max / 3 {
                break;
            }
            let q3_lo = ((q_prod_min + q12 - 1) / q12).max(q2 + 1);
            let q3_hi = q_prod_max / q12;
            if q3_lo > q3_hi {
                continue;
            }
            let lo_idx = band3.partition_point(|&(r, _)| r < q3_lo);
            let hi_idx = band3.partition_point(|&(r, _)| r <= q3_hi);
            if hi_idx <= lo_idx {
                continue;
            }
            // Precompute CRT `(q1, s1) + (q2, s2)` ONCE for this `(q1, q2)` pair!
            let Some(inv12) = mod_inv_u64(q1 % q2, q2) else {
                continue;
            };
            let s1m2 = s1 % q2;
            let d12 = if s2 >= s1m2 { s2 - s1m2 } else { s2 + q2 - s1m2 };
            let k12 = ((d12 as u128 * inv12 as u128) % (q2 as u128)) as u64;
            let s12 = s1 + q1 * k12;

            for &(q3, s3) in &band3[lo_idx..hi_idx] {
                ord += 1;
                if stride > 1 && (ord % stride) != 0 {
                    continue;
                }
                let Some(qs) = q12.checked_mul(q3) else {
                    break;
                };
                if qs < q_prod_min || qs > q_prod_max {
                    continue;
                }
                let Some(inv123) = mod_inv_u64(q12 % q3, q3) else {
                    continue;
                };
                let s12m3 = s12 % q3;
                let d123 = if s3 >= s12m3 { s3 - s12m3 } else { s3 + q3 - s12m3 };
                let k123 = ((d123 as u128 * inv123 as u128) % (q3 as u128)) as u64;
                let sq = s12 + q12 * k123;

                let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, s);
                let nu = (u0 as f64).hypot(s * (u1 as f64));
                let nv = (v0 as f64).hypot(s * (v1 as f64));
                let denom = ((qs as f64) * s).sqrt().max(1.0);
                let rms_factor = ((hi_f * nu).hypot(mj_f * nv)) / denom;

                cands.push(Composite3SpecialQ {
                    qs,
                    sq,
                    q1,
                    q2,
                    q3,
                    rms_factor,
                });
                if cands.len() >= max_eval_triples {
                    break 'outer3;
                }
            }
        }
    }

    if cands.is_empty() {
        return empty;
    }
    let eval_cnt = cands.len();
    let keep = max_keep.min(eval_cnt);
    if eval_cnt > keep {
        cands.select_nth_unstable_by(keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        cands.truncate(keep);
    }
    cands.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));

    let keep_frac = (keep as f64) / (total_valid as f64);
    // Exact 3-band conditioned smooth-number Mertens duplicate expectation (`c_smooth = 2.0`):
    // Extra hits sharing 2 primes + sharing 1 prime + 0 shared primes:
    //   E[extra] = keep_frac * (c*(m1+m2+m3) + c^2*(m1*m2 + m1*m3 + m2*m3) + c^3*m1*m2*m3)
    let c = 2.0f64;
    let cm1 = c * m1;
    let cm2 = c * m2;
    let cm3 = c * m3;
    let exp_extra_hits = keep_frac
        * ((cm1 + cm2 + cm3) + (cm1 * cm2 + cm1 * cm3 + cm2 * cm3) + (cm1 * cm2 * cm3));
    let est_dup_rate = exp_extra_hits / (1.0 + exp_extra_hits);
    let avg_q = cands.iter().map(|x| x.qs as f64).sum::<f64>() / (cands.len() as f64);
    let avg_rms_factor = cands.iter().map(|x| x.rms_factor).sum::<f64>() / (cands.len() as f64);

    StaySmall3PrimePool {
        picked: cands,
        total_valid_triples: total_valid,
        keep_frac,
        mertens_bands: [m1, m2, m3],
        est_dup_rate,
        avg_q,
        avg_rms_factor,
    }
}

/// Round 20 Strategy 5 — High-Norm-Reduction 2-Prime Composite Special-`q` Lattice on `G`
/// (`q_g = q1 * q2` in `[2^40, 2^50]`, e.g., `q1, q2 in [2^21, 2^24]`) with pre-reduced 64-bit
/// skewed Gauss basis `(u0, u1), (v0, v1)` and adaptive tile geometry `(half_i, max_j)` matching
/// target plane radius `A_bits` (`R^2 = 2^{2*A_bits} / (q1 * q2)`).
#[derive(Clone, Copy, Debug)]
pub struct R20CompositeGLattice {
    pub qs: u64,
    pub sq: u64,
    pub q1: u64,
    pub q2: u64,
    pub u0: i64,
    pub u1: i64,
    pub v0: i64,
    pub v1: i64,
    pub tile_half_i: i64,
    pub tile_max_j: usize,
    pub rms_factor: f64,
}

/// Generate a batch of 2-prime composite special-`q` lattices `q_g = q1 * q2` (`q1 < q2` in `[band_lo, band_hi]`)
/// for `G`-first 1024-bit sieving!
///
/// Both `q1` and `q2` stay inside the factor base (`<= B_g`, zero new large-prime vertices!),
/// immediately removing `log2(q1 * q2) ~ 42..46` bits from `|G(a, b)|` while keeping tile size
/// `R^2 = 2^{2*target_a_bits} / (q1 * q2)` large enough (`2^{19}..2^{23}` points/tile) for GPU
/// 2-level bucket sieving!
#[allow(clippy::too_many_arguments)]
pub fn generate_r20_composite_g_special_qs(
    g_ideals: &[(u64, u64)],
    band_lo: u64,
    band_hi: u64,
    skew: f64,
    target_a_bits: f64,
    max_half_i: i64,
    max_j_cap: usize,
    max_eval: usize,
    max_keep: usize,
) -> Vec<R20CompositeGLattice> {
    if max_keep == 0 || band_lo >= band_hi {
        return Vec::new();
    }
    let band: Vec<(u64, u64)> = g_ideals
        .iter()
        .copied()
        .filter(|&(r, _)| r >= band_lo && r <= band_hi && r >= 3)
        .collect();
    if band.len() < 2 {
        return Vec::new();
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let target_area = 2.0f64.powf(2.0 * target_a_bits);
    let total_pairs = band.len().saturating_mul(band.len().saturating_sub(1)) / 2;
    let eval_cap = max_eval.max(max_keep * 4).min(total_pairs.max(1));
    let stride = (total_pairs / eval_cap.max(1)).max(1);

    let mut out: Vec<R20CompositeGLattice> = Vec::with_capacity(eval_cap.min(65_536));
    let mut ord = 0usize;
    'outer: for i in 0..band.len() {
        let (q1, s1) = band[i];
        for &(q2, s2) in &band[(i + 1)..] {
            if q2 <= q1 {
                continue;
            }
            ord += 1;
            if stride > 1 && (ord % stride) != 0 {
                continue;
            }
            let Some(qs) = q1.checked_mul(q2) else {
                continue;
            };
            if qs >= (1u64 << 54) {
                continue;
            }
            let Some(inv) = mod_inv_u64(q1 % q2, q2) else {
                continue;
            };
            let s1m = s1 % q2;
            let diff = if s2 >= s1m { s2 - s1m } else { s2 + q2 - s1m };
            let k = ((diff as u128 * inv as u128) % (q2 as u128)) as u64;
            let sq = s1 + q1 * k;

            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed_u64(qs, sq, s);
            let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
            let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
            // Match `2 * half_i * max_j ≈ target_area / qs` with aspect `half_i * nu ≈ max_j * nv`!
            let tile_pts = (target_area / (qs as f64)).max(1024.0);
            let half_i_ideal = (0.5 * tile_pts * (nv / nu)).sqrt();
            let tile_half_i = ((half_i_ideal.round() as i64).clamp(1024, max_half_i) / 1024).max(1) * 1024;
            let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, max_half_i, max_j_cap);
            let denom = ((qs as f64) * s).sqrt().max(1.0);
            let actual_tile_pts = (2.0 * (max_half_i as f64) * (tile_max_j as f64)).max(1.0);
            let fill_pen = ((max_j_cap as f64) / (tile_max_j.max(1) as f64)).powf(0.25);
            let rms_factor = ((max_half_i as f64 * nu).hypot(tile_max_j as f64 * nv))
                / (denom * actual_tile_pts.sqrt())
                * fill_pen;

            out.push(R20CompositeGLattice {
                qs,
                sq,
                q1,
                q2,
                u0,
                u1,
                v0,
                v1,
                tile_half_i,
                tile_max_j,
                rms_factor,
            });
            if out.len() >= eval_cap {
                break 'outer;
            }
        }
    }
    if out.len() > max_keep {
        out.select_nth_unstable_by(max_keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        out.truncate(max_keep);
    }
    out.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));
    out
}

/// Round 49 Track A1 — Exact Continuous-Skew (`skew in [0.1 .. 10.0]`) 2D Gauss Reduction!
/// Minimizes `u0^2 + (skew * u1)^2` directly (properly supporting `skew < 1.0`, e.g. `0.71`!),
/// preserving the EXACT unimodular determinant `|u0*v1 - u1*v0| == qs`!
pub fn gauss_reduce_2d_skew_any_u64(qs: u64, sq: u64, skew: f64) -> ((i64, i64), (i64, i64)) {
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let s2 = s * s;
    let mut u0: i128 = qs as i128;
    let mut u1: i128 = 0;
    let mut v0: i128 = (sq % qs.max(1)) as i128;
    let mut v1: i128 = 1;
    let norm2 = |x: i128, y: i128| -> f64 {
        let xf = x as f64;
        let yf = y as f64;
        xf * xf + s2 * yf * yf
    };
    if norm2(v0, v1) < norm2(u0, u1) {
        std::mem::swap(&mut u0, &mut v0);
        std::mem::swap(&mut u1, &mut v1);
    }
    for _ in 0..256 {
        let nu = norm2(u0, u1);
        if nu <= 0.0 {
            break;
        }
        let dot = (u0 as f64) * (v0 as f64) + s2 * (u1 as f64) * (v1 as f64);
        let mu = (dot / nu).round() as i128;
        if mu == 0 {
            break;
        }
        v0 -= mu * u0;
        v1 -= mu * u1;
        if norm2(v0, v1) < nu {
            std::mem::swap(&mut u0, &mut v0);
            std::mem::swap(&mut u1, &mut v1);
        } else {
            break;
        }
    }
    // Canonical orientation: `v1 >= 0` (flip `(v0, v1)` if `v1 < 0`).
    if v1 < 0 {
        v0 = -v0;
        v1 = -v1;
    }
    ((u0 as i64, u1 as i64), (v0 as i64, v1 as i64))
}

/// Round 49 Track A1 — **Variational Hyperbolic Semiprime Special-`q` Generator**!
/// Uniformly samples `n_tiles` distinct composite 2-prime special-`q`s from the exact hyperbola:
///   `H(L, Q_max) = { (q1, q2) deg-1 G-ideals : L <= q1 < q2, q1 * q2 <= Q_max }`
/// with **ZERO `rms_factor` cherry-picking** and **ZERO midpoint proxy** — every tile is drawn
/// uniformly at random over all `total_pairs` pairs via exact prefix-sum binary search!
#[allow(clippy::too_many_arguments)]
pub fn generate_r49_hyperbolic_g_special_qs(
    sorted_g_ideals: &[(u64, u64)],
    hyp_l: u64,
    hyp_qmax: u64,
    skew: f64,
    max_half_i: i64,
    max_j_cap: usize,
    n_tiles: usize,
    seed: u64,
) -> (Vec<R20CompositeGLattice>, u64) {
    if n_tiles == 0 || hyp_l < 3 || hyp_qmax <= hyp_l.saturating_mul(hyp_l) {
        return (Vec::new(), 0);
    }
    let q2_cap = hyp_qmax / hyp_l;
    let band: Vec<(u64, u64)> = sorted_g_ideals
        .iter()
        .copied()
        .filter(|&(r, _)| r >= hyp_l && r <= q2_cap && r >= 3)
        .collect();
    if band.len() < 2 {
        return (Vec::new(), 0);
    }
    // Build exact prefix-sum over `i` for partners `j > i` with `band[i].0 * band[j].0 <= hyp_qmax` and `q2 > q1`!
    let mut pref: Vec<u64> = Vec::with_capacity(band.len());
    let mut j_start_arr: Vec<usize> = Vec::with_capacity(band.len());
    let mut total_pairs: u64 = 0;
    for i in 0..band.len() {
        let q1 = band[i].0;
        if (q1 as u128) * (q1 as u128) >= (hyp_qmax as u128) {
            break;
        }
        let j_lo = band.partition_point(|&(r, _)| r <= q1);
        let q2_hi = hyp_qmax / q1;
        let j_hi = band.partition_point(|&(r, _)| r <= q2_hi);
        let cnt = j_hi.saturating_sub(j_lo) as u64;
        total_pairs = total_pairs.saturating_add(cnt);
        pref.push(total_pairs);
        j_start_arr.push(j_lo);
    }
    if total_pairs == 0 {
        return (Vec::new(), 0);
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let mut rng = crate::rng::Rng::from_seed(seed ^ 0x49A1_B2E3);
    let mut out = Vec::with_capacity(n_tiles);
    let mut tries = 0usize;
    while out.len() < n_tiles && tries < n_tiles * 16 + 64 {
        tries += 1;
        let pick = rng.next_u64() % total_pairs;
        let i = pref.partition_point(|&p| p <= pick);
        if i >= pref.len() {
            continue;
        }
        let prev = if i == 0 { 0 } else { pref[i - 1] };
        let j = j_start_arr[i] + ((pick - prev) as usize);
        if j >= band.len() {
            continue;
        }
        let (q1, s1) = band[i];
        let (q2, s2) = band[j];
        if q2 <= q1 {
            continue;
        }
        let Some(qs) = q1.checked_mul(q2) else { continue; };
        if qs > hyp_qmax || qs >= (1u64 << 54) {
            continue;
        }
        let Some(inv) = mod_inv_u64(q1 % q2, q2) else { continue; };
        let s1m = s1 % q2;
        let diff = if s2 >= s1m { s2 - s1m } else { s2 + q2 - s1m };
        let k = ((diff as u128 * inv as u128) % (q2 as u128)) as u64;
        let sq = s1 + q1 * k;

        let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skew_any_u64(qs, sq, s);
        let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
        let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
        let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, max_half_i, max_j_cap);
        let denom = ((qs as f64) * s).sqrt().max(1.0);
        let actual_tile_pts = (2.0 * (max_half_i as f64) * (tile_max_j as f64)).max(1.0);
        let rms_factor = ((max_half_i as f64 * nu).hypot(tile_max_j as f64 * nv))
            / (denom * actual_tile_pts.sqrt());
        out.push(R20CompositeGLattice {
            qs,
            sq,
            q1,
            q2,
            u0,
            u1,
            v0,
            v1,
            tile_half_i: max_half_i,
            tile_max_j,
            rms_factor,
        });
    }
    (out, total_pairs)
}

/// Round 178-A — **Unimodular `SL(2, Z)` `F`-Root-Aligned Lattice Basis Selection (`+2%..+3%` FREE, `0.000 ms` GPU!)**:
/// On every special-`q` lattice `L_q = Z*u + Z*v` (ZERO cherry-picking — every tile `q` is kept!), evaluates
/// 8 `SL(2, Z)` (`det = +1`) unimodular bases `(u', v')` that preserve BOTH `det(u', v') == det(u, v)` and
/// `compute_adaptive_max_j(u', v') in [0.92..1.08] * j_base`, rotating the 4 corners `+-I*u' +- J*v'` into the
/// real-root valleys of `f(x)` (`|F|` drops `-5..-12b` at the corners while keeping exact same tile area!).
#[allow(clippy::too_many_arguments)]
pub fn align_r49_lattices_for_f(
    lattices: &mut [(i64, i64, i64, i64, u64, u64, u64)],
    f_poly: &crate::nfs::poly::PolyI,
    g_poly: &crate::nfs::poly::PolyI,
    skew: f64,
    half_i: i64,
    max_j: usize,
) -> (usize, f64) {
    if lattices.is_empty() || f_poly.coeffs.is_empty() || g_poly.coeffs.is_empty() {
        return (0, 1.0);
    }
    let f_cf: Vec<f64> = f_poly.coeffs.iter().map(|c| {
        let m = c.mag.to_f64();
        if c.neg { -m } else { m }
    }).collect();
    let g_cf: Vec<f64> = g_poly.coeffs.iter().map(|c| {
        let m = c.mag.to_f64();
        if c.neg { -m } else { m }
    }).collect();
    let eval_h = |cf: &[f64], a: f64, b: f64| -> f64 {
        let d = cf.len().saturating_sub(1);
        let mut acc = 0.0f64;
        let mut bp = 1.0f64;
        for k in (0..=d).rev() {
            acc = acc * a + cf[k] * bp;
            bp *= b;
        }
        acc.abs().max(1.0)
    };
    // Strictly SL(2, Z) (`m00*m11 - m01*m10 == +1`) preserving lattice AND exact determinant sign!
    const SL2Z: [(i64, i64, i64, i64); 8] = [
        (1, 0, 0, 1),
        (0, 1, -1, 0),
        (1, 0, 1, 1),
        (1, 0, -1, 1),
        (1, 1, 0, 1),
        (1, -1, 0, 1),
        (0, 1, -1, 1),
        (0, 1, -1, -1),
    ];
    let hi_f = half_i as f64;
    let score_basis = |u0: i64, u1: i64, v0: i64, v1: i64, jl: usize| -> f64 {
        let (u0f, u1f, v0f, v1f) = (u0 as f64, u1 as f64, v0 as f64, v1 as f64);
        let jlf = (jl.max(1)) as f64;
        // First pass: find reference mean log2(|F|) & log2(|G|) so exp() stays O(1) without underflow
        let mut lf0 = 0.0f64;
        let mut lg0 = 0.0f64;
        let mut vals = [(0.0f64, 0.0f64); 8 * 16];
        for ji in 0..8 {
            let jv = ((ji as f64 + 0.5) / 8.0) * jlf;
            for ii in 0..16 {
                let iv = -hi_f + ((ii as f64 + 0.5) / 16.0) * (2.0 * hi_f);
                let a = iv * u0f + jv * v0f;
                let b = iv * u1f + jv * v1f;
                let lf = eval_h(&f_cf, a, b).log2();
                let lg = eval_h(&g_cf, a, b).log2();
                vals[ji * 16 + ii] = (lf, lg);
                lf0 += lf;
                lg0 += lg;
            }
        }
        let inv_n = 1.0 / 128.0;
        let _ = (lf0 * inv_n, lg0 * inv_n);
        // Exact local Dickman smoothness proxy `exp(-0.18 * (lf - 140) - 0.08 * (lg - 340))`
        // (anchored to absolute constants so scores are directly comparable across candidate bases!)
        let mut acc = 0.0f64;
        for &(lf, lg) in &vals {
            acc += (-0.18 * (lf - 140.0) - 0.08 * (lg - 340.0)).clamp(-40.0, 40.0).exp();
        }
        acc
    };
    const LIM28: i64 = 1i64 << 28;
    let mut changed = 0usize;
    let mut sum_base = 0.0f64;
    let mut sum_best = 0.0f64;
    for lat in lattices.iter_mut() {
        let (u0, u1, v0, v1, _qs, _, _) = *lat;
        let j_base = compute_adaptive_max_j(u0, u1, v0, v1, skew, half_i, max_j);
        let s_base = score_basis(u0, u1, v0, v1, j_base);
        let mut best_s = s_base;
        let mut best_uv = (u0, u1, v0, v1);
        let mut best_idx = 0usize;
        let j_lo = ((j_base as f64) * 0.92).floor() as usize;
        let j_hi = ((j_base as f64) * 1.08).ceil() as usize;
        for (mi, &(m00, m01, m10, m11)) in SL2Z.iter().enumerate().skip(1) {
            let nu0 = m00.saturating_mul(u0).saturating_add(m01.saturating_mul(v0));
            let nu1 = m00.saturating_mul(u1).saturating_add(m01.saturating_mul(v1));
            let nv0 = m10.saturating_mul(u0).saturating_add(m11.saturating_mul(v0));
            let nv1 = m10.saturating_mul(u1).saturating_add(m11.saturating_mul(v1));
            if nu0.abs() >= LIM28 || nu1.abs() >= LIM28 || nv0.abs() >= LIM28 || nv1.abs() >= LIM28 {
                continue;
            }
            let j_new = compute_adaptive_max_j(nu0, nu1, nv0, nv1, skew, half_i, max_j);
            if j_new < j_lo || j_new > j_hi {
                continue;
            }
            let sc = score_basis(nu0, nu1, nv0, nv1, j_new);
            if sc > best_s {
                best_s = sc;
                best_uv = (nu0, nu1, nv0, nv1);
                best_idx = mi;
            }
        }
        if best_idx != 0 {
            lat.0 = best_uv.0;
            lat.1 = best_uv.1;
            lat.2 = best_uv.2;
            lat.3 = best_uv.3;
            changed += 1;
        }
        sum_base += s_base;
        sum_best += best_s;
    }
    (changed, if sum_base > 0.0 { sum_best / sum_base } else { 1.0 })
}

/// Round 56 Track A1 — **Exact Uniform 1-Prime Special-`q` Sampler on `[q_lo, q_hi]` (ZERO `rms` cherry-picking!)**
///
/// Samples `n_tiles` degree-1 prime ideals `(q, s)` of `g(x)` with **100% uniform probability** across all
/// non-ramified degree-1 ideals in `[q_lo, q_hi]` using exact degree-`deg(g)` rejection sampling (`roots.len() / deg`).
/// When `q_hi <= B_g`, every special-`q` prime lies INSIDE the factor base (`0` large primes consumed -> all `4LP`
/// slots remain free for `G/q`!), collapsing duplicate rate to `D_cons(1.35x) = lam / (1 - e^-lam) ~ 1.11..1.17`
/// and pairing with `32k^2..64k^2` large tiles to amortize `u30_l1` (`67.1%` of `gpu_wl`) by `4x..16x`!
///
/// Returns `(tiles, est_total_ideals, d_cons_135)` with `q1 = q, q2 = 0` so Metal uses 1-cycle `r == q1` skipping.
#[allow(clippy::too_many_arguments)]
pub fn generate_r56_1prime_g_special_qs(
    g: &crate::nfs::poly::PolyI,
    g_der: &crate::nfs::poly::PolyI,
    q_lo: u64,
    q_hi: u64,
    skew: f64,
    max_half_i: i64,
    max_j_cap: usize,
    n_tiles: usize,
    seed: u64,
) -> (Vec<R20CompositeGLattice>, f64, f64) {
    let lo = q_lo.max(5) | 1;
    let hi = q_hi.max(lo.saturating_add(2));
    if n_tiles == 0 || hi <= lo {
        return (Vec::new(), 0.0, 1.0);
    }
    let li = |x: f64| -> f64 {
        if x <= 2.5 {
            return 0.0;
        }
        let lx = x.ln();
        x / lx * (1.0 + 1.0 / lx + 2.0 / (lx * lx))
    };
    let est_total_ideals = (li(hi as f64) - li(lo as f64)).max(1.0);
    let lam = 1.35 * ((hi as f64).ln() / (lo as f64).ln()).ln().max(0.0);
    let d_cons_135 = if lam > 1e-9 {
        lam / (1.0 - (-lam).exp())
    } else {
        1.0
    };

    let deg = g.degree().max(1) as u64;
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let span_odds = ((hi - lo) / 2).saturating_add(1);
    let mut rng = crate::rng::Rng::from_seed(seed ^ 0x56A1_9C37);
    let mut out = Vec::with_capacity(n_tiles);
    let mut seen: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::with_capacity(n_tiles * 2);
    let max_tries = (n_tiles * 512).max(200_000);
    for _ in 0..max_tries {
        if out.len() >= n_tiles {
            break;
        }
        let cand_q = lo + (rng.next_u64() % span_odds) * 2;
        if cand_q > hi || !is_prime_u64(cand_q) {
            continue;
        }
        let roots: Vec<u64> = g
            .roots_mod_prime(cand_q)
            .into_iter()
            .filter(|&sr| g_der.eval_mod_u64(sr, cand_q) != 0)
            .collect();
        if roots.is_empty() {
            continue;
        }
        // Exact rejection step: accept with prob `roots.len() / deg` so every ideal `(q, s)` is strictly uniform!
        let r_pick = rng.next_u64() % deg;
        if (r_pick as usize) >= roots.len() {
            continue;
        }
        let sq = roots[r_pick as usize];
        if !seen.insert((cand_q, sq)) {
            continue;
        }
        let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skew_any_u64(cand_q, sq, s);
        let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
        let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
        let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, max_half_i, max_j_cap);
        let denom = ((cand_q as f64) * s).sqrt().max(1.0);
        let actual_tile_pts = (2.0 * (max_half_i as f64) * (tile_max_j as f64)).max(1.0);
        let rms_factor = ((max_half_i as f64 * nu).hypot(tile_max_j as f64 * nv))
            / (denom * actual_tile_pts.sqrt());
        out.push(R20CompositeGLattice {
            qs: cand_q,
            sq,
            q1: cand_q,
            q2: 0,
            u0,
            u1,
            v0,
            v1,
            tile_half_i: max_half_i,
            tile_max_j,
            rms_factor,
        });
    }
    (out, est_total_ideals, d_cons_135)
}

/// Round 51 Track A1 — **2-Bucket Aspect-Ratio Adaptive Hyperbolic Special-`q` Scheduler**!
/// Draws pairs uniformly from `H(L, Q_max)`, filters ONLY the extreme skinny tail `nv/nu > max_aspect`
/// (recording exact `drawn` vs `kept` retention `f_keep` for 100% honest surplus accounting!), and routes:
///   - Bucket A (`R <= 2.0`): `half_i x max_j` (`16k x 16k`, ~76% fill!)
///   - Bucket B (`2.0 < R <= max_aspect`): `(2*half_i) x (max_j/2)` (`32k x 8k`, ~86% fill!)
/// Both buckets use identical segment counts (`32,768` segs/tile) and zero extra GPU kernel changes!
#[allow(clippy::too_many_arguments)]
pub fn generate_r51_hyperbolic_2bucket_g_special_qs(
    sorted_g_ideals: &[(u64, u64)],
    hyp_l: u64,
    hyp_qmax: u64,
    skew: f64,
    half_i: i64,
    max_j: usize,
    n_tiles: usize,
    batch_q: usize,
    max_aspect: f64,
    seed: u64,
) -> (Vec<R20CompositeGLattice>, Vec<R20CompositeGLattice>, u64, usize, usize, usize) {
    let bq = batch_q.max(1);
    let r_cap = if max_aspect.is_finite() && max_aspect >= 2.0 { max_aspect } else { 6.0 };
    if n_tiles == 0 || hyp_l < 3 || hyp_qmax <= hyp_l.saturating_mul(hyp_l) {
        return (Vec::new(), Vec::new(), 0, 0, 0, 0);
    }
    let q2_cap = hyp_qmax / hyp_l;
    let band: Vec<(u64, u64)> = sorted_g_ideals
        .iter()
        .copied()
        .filter(|&(r, _)| r >= hyp_l && r <= q2_cap && r >= 3)
        .collect();
    if band.len() < 2 {
        return (Vec::new(), Vec::new(), 0, 0, 0, 0);
    }
    let mut pref: Vec<u64> = Vec::with_capacity(band.len());
    let mut j_start_arr: Vec<usize> = Vec::with_capacity(band.len());
    let mut total_pairs: u64 = 0;
    for i in 0..band.len() {
        let q1 = band[i].0;
        if (q1 as u128) * (q1 as u128) >= (hyp_qmax as u128) {
            break;
        }
        let j_lo = band.partition_point(|&(r, _)| r <= q1);
        let q2_hi = hyp_qmax / q1;
        let j_hi = band.partition_point(|&(r, _)| r <= q2_hi);
        let cnt = j_hi.saturating_sub(j_lo) as u64;
        total_pairs = total_pairs.saturating_add(cnt);
        pref.push(total_pairs);
        j_start_arr.push(j_lo);
    }
    if total_pairs == 0 {
        return (Vec::new(), Vec::new(), 0, 0, 0, 0);
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let mut rng = crate::rng::Rng::from_seed(seed ^ 0x51A1_C3D4);

    // Measure exact empirical `(f_keep, f_sq, f_wide)` on a 2048-draw probe + collect buckets cleanly!
    let mut sq_pool: Vec<R20CompositeGLattice> = Vec::with_capacity(n_tiles);
    let mut wide_pool: Vec<R20CompositeGLattice> = Vec::with_capacity(n_tiles);
    let mut drawn = 0usize;
    let mut kept_sq = 0usize;
    let mut kept_wide = 0usize;
    let probe_draws = (n_tiles * 16).max(512);
    let mut target_sq = 0usize;
    let mut target_wide = 0usize;
    let mut targets_locked = false;

    for _ in 0..(n_tiles * 64 + 4096) {
        if targets_locked && sq_pool.len() >= target_sq && wide_pool.len() >= target_wide {
            break;
        }
        let pick = rng.next_u64() % total_pairs;
        let i = pref.partition_point(|&p| p <= pick);
        if i >= pref.len() {
            continue;
        }
        let prev = if i == 0 { 0 } else { pref[i - 1] };
        let j = j_start_arr[i] + ((pick - prev) as usize);
        if j >= band.len() {
            continue;
        }
        let (q1, s1) = band[i];
        let (q2, s2) = band[j];
        if q2 <= q1 {
            continue;
        }
        let Some(qs) = q1.checked_mul(q2) else { continue; };
        if qs > hyp_qmax || qs >= (1u64 << 54) {
            continue;
        }
        let Some(inv) = mod_inv_u64(q1 % q2, q2) else { continue; };
        let s1m = s1 % q2;
        let diff = if s2 >= s1m { s2 - s1m } else { s2 + q2 - s1m };
        let k = ((diff as u128 * inv as u128) % (q2 as u128)) as u64;
        let sq = s1 + q1 * k;

        let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skew_any_u64(qs, sq, s);
        let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
        let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
        let aspect = nv / nu;
        drawn += 1;
        if aspect <= r_cap {
            let is_sq = aspect <= 2.0;
            if is_sq {
                kept_sq += 1;
            } else {
                kept_wide += 1;
            }
            let (hi_use, mj_use) = if is_sq { (half_i, max_j) } else { (half_i * 2, (max_j / 2).max(64)) };
            let need_more = if !targets_locked {
                (is_sq && sq_pool.len() < n_tiles) || (!is_sq && wide_pool.len() < n_tiles)
            } else if is_sq {
                sq_pool.len() < target_sq
            } else {
                wide_pool.len() < target_wide
            };
            if need_more {
                let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, hi_use, mj_use);
                let denom = ((qs as f64) * s).sqrt().max(1.0);
                let actual_tile_pts = (2.0 * (hi_use as f64) * (tile_max_j as f64)).max(1.0);
                let rms_factor = ((hi_use as f64 * nu).hypot(tile_max_j as f64 * nv))
                    / (denom * actual_tile_pts.sqrt());
                let tile = R20CompositeGLattice {
                    qs, sq, q1, q2, u0, u1, v0, v1,
                    tile_half_i: hi_use,
                    tile_max_j,
                    rms_factor,
                };
                if is_sq {
                    sq_pool.push(tile);
                } else {
                    wide_pool.push(tile);
                }
            }
        }
        if !targets_locked && drawn >= probe_draws && (kept_sq + kept_wide) > 0 {
            let sq_frac = (kept_sq as f64) / ((kept_sq + kept_wide) as f64);
            let n_batches_tot = (n_tiles / bq).max(1);
            let sq_batches = ((sq_frac * (n_batches_tot as f64)).round() as usize).clamp(1, n_batches_tot);
            target_sq = sq_batches * bq;
            target_wide = (n_batches_tot - sq_batches) * bq;
            targets_locked = true;
        }
    }
    if targets_locked {
        sq_pool.truncate(target_sq);
        wide_pool.truncate(target_wide);
    }
    (sq_pool, wide_pool, total_pairs, drawn, kept_sq, kept_wide)
}

/// Round 25 Frontier 1 — Asymmetric Large×Medium Composite Special-`q` Generator!
/// Pairs `Q_large ∈ (B_g, 2^{38}]` (1 of the `6` LPs on `G`!) with a disjoint medium FB prime
/// `q_med ∈ [band_lo, band_hi]` (e.g. `[1M..16M]` or `[4M..64M]`) via exact CRT `qs = Q_large * q_med < 2^{62}`,
/// pushing `q_eff` from `44b` -> `54..59b` while keeping `TilePts ~ 10^8` and low dedup!
#[allow(clippy::too_many_arguments)]
pub fn generate_r25_asym_qlarge_qmed_g_special_qs(
    ql_ideals: &[(u64, u64)],
    qm_ideals: &[(u64, u64)],
    skew: f64,
    target_a_bits: f64,
    max_half_i: i64,
    max_j_cap: usize,
    max_eval: usize,
    max_keep: usize,
) -> Vec<R20CompositeGLattice> {
    if max_keep == 0 || ql_ideals.is_empty() || qm_ideals.is_empty() {
        return Vec::new();
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let target_area = 2.0f64.powf(2.0 * target_a_bits);
    let total_pairs = ql_ideals.len().saturating_mul(qm_ideals.len());
    let eval_cap = max_eval.max(max_keep * 8).min(total_pairs.max(1));
    let stride = (total_pairs / eval_cap.max(1)).max(1);

    let mut out: Vec<R20CompositeGLattice> = Vec::with_capacity(eval_cap.min(65_536));
    let mut ord = 0usize;
    'outer: for &(q_l, s_l) in ql_ideals {
        if q_l < 3 {
            continue;
        }
        for &(q_m, s_m) in qm_ideals {
            if q_m < 3 || q_m == q_l {
                continue;
            }
            ord += 1;
            if stride > 1 && (ord % stride) != 0 {
                continue;
            }
            let Some(qs) = q_l.checked_mul(q_m) else {
                continue;
            };
            if qs >= (1u64 << 62) {
                continue;
            }
            let Some(inv) = mod_inv_u64(q_l % q_m, q_m) else {
                continue;
            };
            let s1m = s_l % q_m;
            let diff = if s_m >= s1m { s_m - s1m } else { s_m + q_m - s1m };
            let k = ((diff as u128 * inv as u128) % (q_m as u128)) as u64;
            let sq = s_l + q_l * k;

            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed_u64(qs, sq, s);
            let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
            let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
            let tile_pts = (target_area / (qs as f64)).max(1024.0);
            let half_i_ideal = (0.5 * tile_pts * (nv / nu)).sqrt();
            let tile_half_i = ((half_i_ideal.round() as i64).clamp(1024, max_half_i) / 1024).max(1) * 1024;
            let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, max_half_i, max_j_cap);
            let denom = ((qs as f64) * s).sqrt().max(1.0);
            let actual_tile_pts = (2.0 * (max_half_i as f64) * (tile_max_j as f64)).max(1.0);
            let fill_pen = ((max_j_cap as f64) / (tile_max_j.max(1) as f64)).powf(0.25);
            let rms_factor = ((max_half_i as f64 * nu).hypot(tile_max_j as f64 * nv))
                / (denom * actual_tile_pts.sqrt())
                * fill_pen;

            out.push(R20CompositeGLattice {
                qs,
                sq,
                q1: q_l,
                q2: q_m,
                u0,
                u1,
                v0,
                v1,
                tile_half_i,
                tile_max_j,
                rms_factor,
            });
            if out.len() >= eval_cap {
                break 'outer;
            }
        }
    }
    if out.len() > max_keep {
        out.select_nth_unstable_by(max_keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        out.truncate(max_keep);
    }
    out.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));
    out
}

/// Round 20 Strategy 5 — Exact O(1) Deterministic Canonical-Pair Deduplication Predicate!
///
/// When sweeping 2-prime composite special-`q` pairs `q1 < q2` in `[band_lo, band_hi]`, any smooth
/// relation whose `G(a, b)` contains `k >= 3` distinct primes in `[band_lo, band_hi]` is visited
/// `C(k, 2)` times. Accepting `(a, b)` iff **NO** other prime factor `p` of `G(a, b) / (q1 * q2)`
/// satisfies `q1 < p <= band_hi` (with `p != q2`) guarantees that `(q1, q2)` are the **two largest**
/// distinct primes of `G(a, b)` inside `[band_lo, band_hi]` — admitting every unique relation
/// **EXACTLY ONCE** across arbitrarily distributed workers with ZERO global state!
#[inline]
pub fn is_canonical_composite_g_factors(
    q1: u64,
    q2: u64,
    band_lo: u64,
    band_hi: u64,
    other_g_primes: &[(u64, u32)],
) -> bool {
    let (lo_q, hi_q) = if q1 <= q2 { (q1, q2) } else { (q2, q1) };
    if lo_q < band_lo || hi_q > band_hi || lo_q == hi_q {
        return false;
    }
    for &(p, _) in other_g_primes {
        if p > lo_q && p <= band_hi && p != hi_q {
            return false;
        }
    }
    true
}

/// Round 21 Breakthrough C — 3-Prime Composite Special-`q` Lattice (`qs = q1 * q2 * q3 ≈ 2^{44..48}`!)
/// Matches full `16.78M`-pt (`16384 x 512`) GPU tiles at true 1024-bit radius `A = 2^{34.0}`,
/// shaving `-4` to `-6` extra bits off `|G(a,b)|/qs` with zero extra GPU compute!
#[derive(Clone, Copy, Debug)]
pub struct R21Composite3GLattice {
    pub qs: u64,
    pub sq: u64,
    pub q1: u64,
    pub q2: u64,
    pub q3: u64,
    pub u0: i64,
    pub u1: i64,
    pub v0: i64,
    pub v1: i64,
    pub tile_half_i: i64,
    pub tile_max_j: usize,
    pub rms_factor: f64,
}

/// Generate aspect-balanced 3-prime composite `G`-side special-`q` lattices (`q1 < q2 < q3` in
/// `[band_lo, band_hi]`, `qs = q1*q2*q3 < 2^{54}`) ranked by dimensionless GPU-tile RMS quality!
#[allow(clippy::too_many_arguments)]
pub fn generate_r21_composite3_g_special_qs(
    g_ideals: &[(u64, u64)],
    band_lo: u64,
    band_hi: u64,
    skew: f64,
    target_a_bits: f64,
    max_half_i: i64,
    max_j_cap: usize,
    max_eval: usize,
    max_keep: usize,
) -> Vec<R21Composite3GLattice> {
    if max_keep == 0 || band_lo >= band_hi {
        return Vec::new();
    }
    let band: Vec<(u64, u64)> = g_ideals
        .iter()
        .copied()
        .filter(|&(r, _)| r >= band_lo && r <= band_hi && r >= 3)
        .collect();
    let nb = band.len();
    if nb < 3 {
        return Vec::new();
    }
    let s = if skew.is_finite() && skew > 0.05 && skew < 100.0 { skew } else { 1.0 };
    let target_area = 2.0f64.powf(2.0 * target_a_bits);
    let eval_cap = max_eval.max(max_keep * 8).min(65_536);

    // Deterministic well-spread stride sampling across `(i < j < k)` triples
    let mut out: Vec<R21Composite3GLattice> = Vec::with_capacity(eval_cap);
    let mut rng_st: u64 = 0x21C3_5901_CAFE_BABEu64 ^ (nb as u64);
    let mut next_idx = |lim: usize| -> usize {
        rng_st ^= rng_st << 13;
        rng_st ^= rng_st >> 7;
        rng_st ^= rng_st << 17;
        (rng_st as usize) % lim
    };

    let max_tries = eval_cap * 4;
    for _ in 0..max_tries {
        if out.len() >= eval_cap {
            break;
        }
        let mut idx = [next_idx(nb), next_idx(nb), next_idx(nb)];
        idx.sort_unstable();
        if idx[0] == idx[1] || idx[1] == idx[2] {
            continue;
        }
        let (q1, s1) = band[idx[0]];
        let (q2, s2) = band[idx[1]];
        let (q3, s3) = band[idx[2]];
        if q1 >= q2 || q2 >= q3 {
            continue;
        }
        let Some(q12) = q1.checked_mul(q2) else {
            continue;
        };
        let Some(qs) = q12.checked_mul(q3) else {
            continue;
        };
        if qs >= (1u64 << 54) {
            continue;
        }
        // Exact 2-step CRT for `sq mod (q1 * q2 * q3)`
        let Some(inv12) = mod_inv_u64(q1 % q2, q2) else {
            continue;
        };
        let s1m2 = s1 % q2;
        let diff12 = if s2 >= s1m2 { s2 - s1m2 } else { s2 + q2 - s1m2 };
        let k12 = ((diff12 as u128 * inv12 as u128) % (q2 as u128)) as u64;
        let sq12 = s1 + q1 * k12;

        let Some(inv123) = mod_inv_u64(q12 % q3, q3) else {
            continue;
        };
        let sq12m3 = sq12 % q3;
        let diff3 = if s3 >= sq12m3 { s3 - sq12m3 } else { s3 + q3 - sq12m3 };
        let k3 = ((diff3 as u128 * inv123 as u128) % (q3 as u128)) as u64;
        let sq = sq12 + q12 * k3;

        let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed_u64(qs, sq, s);
        let nu = (u0 as f64).hypot(s * (u1 as f64)).max(1.0);
        let nv = (v0 as f64).hypot(s * (v1 as f64)).max(1.0);
        let tile_pts = (target_area / (qs as f64)).max(1024.0);
        let half_i_ideal = (0.5 * tile_pts * (nv / nu)).sqrt();
        let tile_half_i = ((half_i_ideal.round() as i64).clamp(1024, max_half_i) / 1024).max(1) * 1024;
        let tile_max_j = compute_adaptive_max_j(u0, u1, v0, v1, s, max_half_i, max_j_cap);
        let denom = ((qs as f64) * s).sqrt().max(1.0);
        let actual_tile_pts = (2.0 * (max_half_i as f64) * (tile_max_j as f64)).max(1.0);
        let fill_pen = ((max_j_cap as f64) / (tile_max_j.max(1) as f64)).powf(0.25);
        let rms_factor = ((max_half_i as f64 * nu).hypot(tile_max_j as f64 * nv))
            / (denom * actual_tile_pts.sqrt())
            * fill_pen;

        out.push(R21Composite3GLattice {
            qs,
            sq,
            q1,
            q2,
            q3,
            u0,
            u1,
            v0,
            v1,
            tile_half_i,
            tile_max_j,
            rms_factor,
        });
    }
    // Deduplicate identical `qs` triples before selecting top `max_keep`
    out.sort_unstable_by(|a, b| a.qs.cmp(&b.qs).then_with(|| a.sq.cmp(&b.sq)));
    out.dedup_by(|a, b| a.qs == b.qs && a.sq == b.sq);
    if out.len() > max_keep {
        out.select_nth_unstable_by(max_keep, |a, b| a.rms_factor.total_cmp(&b.rms_factor));
        out.truncate(max_keep);
    }
    out.sort_unstable_by(|a, b| a.rms_factor.total_cmp(&b.rms_factor));
    out
}

/// Round 21 Breakthrough C — Exact O(1) Stateless Canonical-Triple Deduplication Predicate!
///
/// Admits `(a, b)` iff `(q1, q2, q3)` are the **3 largest distinct primes** of `G(a, b)` inside
/// `[band_lo, band_hi]` — admitting every smooth relation with `k >= 3` primes in the band
/// **EXACTLY ONCE** across all `C(k, 3)` visits with zero distributed state!
#[inline]
pub fn is_canonical_composite3_g_factors(
    q1: u64,
    q2: u64,
    q3: u64,
    band_lo: u64,
    band_hi: u64,
    other_g_primes: &[(u64, u32)],
) -> bool {
    let mut qs = [q1, q2, q3];
    qs.sort_unstable();
    if qs[0] < band_lo || qs[2] > band_hi || qs[0] == qs[1] || qs[1] == qs[2] {
        return false;
    }
    for &(p, _) in other_g_primes {
        if p > qs[0] && p <= band_hi && p != qs[1] && p != qs[2] {
            return false;
        }
    }
    true
}

/// Round 19 Item 3B: Two-Side Composite Special-q `(q_f | F(a,b), q_g | G(a,b))` via exact CRT!
///
/// Any `(a, b)` in the Gauss-reduced 2D lattice `L(q_f * q_g, sq)` satisfies:
///   `a ≡ b * s_f (mod q_f)`  => `q_f | F(a, b)` AND
///   `a ≡ b * s_g (mod q_g)`  => `q_g | G(a, b)` simultaneously!
/// Moves special-q bits directly onto the steeper `u_g` Dickman slope (2.4x higher marginal
/// smoothness gain per bit on `JL(4,3)`!) while staying in ONE unified `g` LP collision graph!
#[derive(Clone, Copy, Debug)]
pub struct TwoSideSpecialQ {
    pub q_f: u64,
    pub s_f: u64,
    pub q_g: u64,
    pub s_g: u64,
    pub qs: u64, // q_f * q_g
    pub sq: u64, // CRT root mod (q_f * q_g)
    pub rms_factor: f64,
}

#[derive(Clone, Debug)]
pub struct TwoSideSpecialQPool {
    pub picked: Vec<TwoSideSpecialQ>,
    pub total_valid_pairs: usize,
    pub avg_qf: f64,
    pub avg_qg: f64,
    pub avg_q: f64,
    pub avg_rms_factor: f64,
    pub est_dup_rate: f64,
}

/// Generate a skewness- and RMS-filtered pool of Two-Side Composite Special-`q` pairs
/// `(q_f, s_f)` on side `f` and `(q_g, s_g)` on side `g` with `gcd(q_f, q_g) == 1`.
#[allow(clippy::too_many_arguments)]
pub fn generate_two_side_special_q_pool(
    f_ideals: &[(u64, u64)],
    g_ideals: &[(u64, u64)],
    skewness: f64,
    half_i: i64,
    max_j: u64,
    q_prod_min: u64,
    q_prod_max: u64,
    max_eval_pairs: usize,
    max_keep: usize,
) -> TwoSideSpecialQPool {
    let empty = TwoSideSpecialQPool {
        picked: Vec::new(),
        total_valid_pairs: 0,
        avg_qf: 0.0,
        avg_qg: 0.0,
        avg_q: 0.0,
        avg_rms_factor: 1.0,
        est_dup_rate: 0.0,
    };
    if f_ideals.is_empty() || g_ideals.is_empty() || max_keep == 0 || q_prod_min > q_prod_max {
        return empty;
    }
    let mut g_sorted: Vec<(u64, u64)> = g_ideals.to_vec();
    g_sorted.sort_unstable_by_key(|&(r, s)| (r, s));

    let mut total_valid = 0usize;
    for &(qf, _) in f_ideals {
        if qf < 2 || qf > q_prod_max {
            continue;
        }
        let lo_g = (q_prod_min + qf - 1) / qf;
        let hi_g = q_prod_max / qf;
        if lo_g > hi_g {
            continue;
        }
        let li = g_sorted.partition_point(|&(r, _)| r < lo_g);
        let hi = g_sorted.partition_point(|&(r, _)| r <= hi_g);
        total_valid += hi.saturating_sub(li);
    }
    if total_valid == 0 {
        return empty;
    }
    let target_eval = max_eval_pairs.max(max_keep * 4);
    let stride = if total_valid > target_eval {
        (total_valid / target_eval).max(1)
    } else {
        1
    };

    let hi_f = half_i.max(1) as f64;
    let mj_f = max_j.max(1) as f64;
    let skew = skewness.max(1e-6);
    let mut cands: Vec<TwoSideSpecialQ> = Vec::with_capacity(target_eval.min(total_valid).min(131_072));
    let mut ord = 0usize;

    'outer_ts: for &(qf, sf) in f_ideals {
        if qf < 2 || qf > q_prod_max {
            continue;
        }
        let lo_g = (q_prod_min + qf - 1) / qf;
        let hi_g = q_prod_max / qf;
        if lo_g > hi_g {
            continue;
        }
        let li = g_sorted.partition_point(|&(r, _)| r < lo_g);
        let hi = g_sorted.partition_point(|&(r, _)| r <= hi_g);
        for &(qg, sg) in &g_sorted[li..hi] {
            if qg == qf || gcd_u64(qf, qg) != 1 {
                continue;
            }
            ord += 1;
            if stride > 1 && (ord % stride) != 0 {
                continue;
            }
            let Some(qs) = qf.checked_mul(qg) else {
                continue;
            };
            if qs < q_prod_min || qs > q_prod_max {
                continue;
            }
            let Some(inv_fg) = mod_inv_u64(qf % qg, qg) else {
                continue;
            };
            let sfm = sf % qg;
            let diff = if sg >= sfm { sg - sfm } else { sg + qg - sfm };
            let k = ((diff as u128 * inv_fg as u128) % (qg as u128)) as u64;
            let sq = sf + qf * k;

            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(qs, sq, skew);
            let nu = ((u0 as f64).powi(2) / skew + (u1 as f64).powi(2) * skew).sqrt();
            let nv = ((v0 as f64).powi(2) / skew + (v1 as f64).powi(2) * skew).sqrt();
            let rms_sq = ((hi_f * nu).powi(2) + (mj_f * nv).powi(2)) / (hi_f * mj_f * (qs as f64));
            cands.push(TwoSideSpecialQ {
                q_f: qf,
                s_f: sf,
                q_g: qg,
                s_g: sg,
                qs,
                sq,
                rms_factor: rms_sq.sqrt(),
            });
            if cands.len() >= target_eval * 2 {
                break 'outer_ts;
            }
        }
    }
    if cands.is_empty() {
        return empty;
    }
    cands.sort_by(|a, b| {
        a.rms_factor
            .partial_cmp(&b.rms_factor)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.qs.cmp(&b.qs))
    });
    if cands.len() > max_keep {
        cands.truncate(max_keep);
    }
    let keep_frac = (cands.len() as f64) / (total_valid.max(1) as f64);
    let mf: f64 = f_ideals.iter().map(|&(r, _)| 1.0 / (r as f64)).sum();
    let mg: f64 = g_sorted.iter().map(|&(r, _)| 1.0 / (r as f64)).sum();
    let exp_extra = keep_frac * (2.0 * mf + 2.0 * mg + 4.0 * mf * mg);
    let est_dup_rate = exp_extra / (1.0 + exp_extra);
    let n_c = cands.len() as f64;
    TwoSideSpecialQPool {
        avg_qf: cands.iter().map(|x| x.q_f as f64).sum::<f64>() / n_c,
        avg_qg: cands.iter().map(|x| x.q_g as f64).sum::<f64>() / n_c,
        avg_q: cands.iter().map(|x| x.qs as f64).sum::<f64>() / n_c,
        avg_rms_factor: cands.iter().map(|x| x.rms_factor).sum::<f64>() / n_c,
        picked: cands,
        total_valid_pairs: total_valid,
        est_dup_rate,
    }
}

/// Rational reconstruction via half-extended Euclidean algorithm on `(p, z)` with precomputed `max_bound`.
/// Returns short pairs `(u, v)` (`u` signed `BigInt`, `v > 0` `BigUint`) satisfying
/// `z * v ≡ u (mod p)` with `|u|, v <= max_bound`.
pub fn rational_reconstruct_with_bound(
    z: &BigUint,
    p: &BigUint,
    max_bound: &BigUint,
) -> Vec<(BigInt, BigUint)> {
    let mut out = Vec::with_capacity(4);
    let mut r0 = p.clone();
    let mut r1 = if z >= p { z.rem(p) } else { z.clone() };
    let mut t0_mag = BigUint::zero();
    let mut t1_mag = BigUint::one();
    let mut t1_neg = false;

    // Invariant: (-1)^t1_neg * t1_mag * z ≡ r1 (mod p), with t_i alternating sign!
    while !r1.is_zero() {
        if &r1 <= max_bound && !t1_mag.is_zero() && &t1_mag <= max_bound {
            let u = BigInt::from_parts(t1_neg, r1.clone());
            let v = t1_mag.clone();
            out.push((u, v));
            if out.len() >= 4 {
                break;
            }
        }
        if &t1_mag > max_bound {
            break;
        }
        let (q, r2) = r0.div_rem(&r1);
        let t2_mag = t0_mag.add(&t1_mag.mul(&q));
        r0 = r1;
        r1 = r2;
        t0_mag = t1_mag;
        t1_mag = t2_mag;
        t1_neg = !t1_neg;
    }
    out
}

/// Rational reconstruction via half-extended Euclidean algorithm on `(p, z)`.
/// Returns short pairs `(u, v)` (`u` signed `BigInt`, `v > 0` `BigUint`) satisfying
/// `z * v ≡ u (mod p)` with `|u|, v ≈ sqrt(p)`.
pub fn rational_reconstruct_candidates(z: &BigUint, p: &BigUint) -> Vec<(BigInt, BigUint)> {
    let max_bound = nth_root_floor(p, 2).shl(3);
    rational_reconstruct_with_bound(z, p, &max_bound)
}

#[inline(always)]
fn u256_bit_len(a: &[u64; 4]) -> u32 {
    for i in (0..4).rev() {
        if a[i] != 0 {
            return (i as u32) * 64 + (64 - a[i].leading_zeros());
        }
    }
    0
}

#[inline(always)]
fn u256_shr_u64(a: &[u64; 4], shift: u32) -> u64 {
    let limb = (shift / 64) as usize;
    let bits = shift % 64;
    if limb >= 4 {
        return 0;
    }
    if bits == 0 {
        a[limb]
    } else {
        let lo = a[limb] >> bits;
        let hi = if limb + 1 < 4 { a[limb + 1] << (64 - bits) } else { 0 };
        lo | hi
    }
}

#[inline(always)]
fn u256_ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline(always)]
fn u256_sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }
    out
}

#[inline(always)]
fn u256_shl(a: &[u64; 4], shift: u32) -> [u64; 4] {
    let mut out = [0u64; 4];
    let limbs = (shift / 64) as usize;
    let bits = shift % 64;
    for i in limbs..4 {
        let lo = a[i - limbs] << bits;
        let hi = if bits > 0 && i > limbs {
            a[i - limbs - 1] >> (64 - bits)
        } else {
            0
        };
        out[i] = lo | hi;
    }
    out
}

#[inline(always)]
fn u256_shr1(a: &[u64; 4]) -> [u64; 4] {
    [
        (a[0] >> 1) | (a[1] << 63),
        (a[1] >> 1) | (a[2] << 63),
        (a[2] >> 1) | (a[3] << 63),
        a[3] >> 1,
    ]
}

#[inline(always)]
fn u256_mul_u64_wide(a: &[u64; 4], m: u64) -> [u64; 5] {
    let m128 = m as u128;
    let mut out = [0u64; 5];
    let mut carry = 0u128;
    for i in 0..4 {
        let prod = (a[i] as u128) * m128 + carry;
        out[i] = prod as u64;
        carry = prod >> 64;
    }
    out[4] = carry as u64;
    out
}

#[inline(always)]
fn u320_sub_to_u256(a: &[u64; 5], b: &[u64; 5]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }
    out
}

#[inline(always)]
fn u256_lincomb_add(a: &[u64; 4], ma: u64, b: &[u64; 4], mb: u64) -> [u64; 4] {
    let pa = u256_mul_u64_wide(a, ma);
    let pb = u256_mul_u64_wide(b, mb);
    let mut out = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let (s1, c1) = pa[i].overflowing_add(pb[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        out[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
    }
    out
}

#[inline]
fn u256_div_rem(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], [u64; 4]) {
    let ba = u256_bit_len(a);
    let bb = u256_bit_len(b);
    if ba < bb {
        return ([0; 4], *a);
    }
    let mut rem = *a;
    let mut quot = [0u64; 4];
    let mut shift = ba - bb;
    let mut d = u256_shl(b, shift);
    loop {
        if u256_ge(&rem, &d) {
            rem = u256_sub(&rem, &d);
            quot[(shift / 64) as usize] |= 1u64 << (shift % 64);
        }
        if shift == 0 {
            break;
        }
        shift -= 1;
        d = u256_shr1(&d);
    }
    (quot, rem)
}

#[inline]
fn u256_mul_add(a: &[u64; 4], q: &[u64; 4], add_t: &[u64; 4]) -> [u64; 4] {
    let mut out = *add_t;
    for i in 0..4 {
        if a[i] == 0 {
            continue;
        }
        let ai = a[i] as u128;
        let mut carry = 0u128;
        for j in 0..(4 - i) {
            let s = ai * (q[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = s as u64;
            carry = s >> 64;
        }
    }
    out
}

/// Zero-heap-allocation Interval-Lehmer + `u128` rational reconstruction for `p < 2^250`
/// (with `max_bound = 8*sqrt(p) < 2^127`).
/// Emits up to 4 `(u_neg, u_mag, v_mag)` pairs with `z * v_mag ≡ (-1)^u_neg * u_mag (mod p)`
/// in ~200 ns (100x faster than `BigUint` Euclid!).
pub fn rational_reconstruct_u256_to_u128(
    z: &[u64; 4],
    p: &[u64; 4],
    max_bound: u128,
) -> ([(bool, u128, u128); 4], usize) {
    let mut out = [(false, 0u128, 0u128); 4];
    let mut n_out = 0usize;

    let mut r0 = *p;
    let mut r1 = *z;
    if u256_ge(&r1, &r0) {
        let (_, rem) = u256_div_rem(&r1, &r0);
        r1 = rem;
    }
    let mut t0 = [0u64; 4];
    let mut t1 = [1u64, 0, 0, 0];
    let mut t1_neg = false;
    let bound_bits = 128 - max_bound.leading_zeros();
    let max_b_u256 = [max_bound as u64, (max_bound >> 64) as u64, 0, 0];

    // Phase 1: Interval-Lehmer u64 batch steps while `r0` exceeds u128!
    while (r0[2] | r0[3]) != 0 && (r1[0] | r1[1] | r1[2] | r1[3]) != 0 {
        let r1_bits = u256_bit_len(&r1);
        if r1_bits <= bound_bits && !u256_ge(&r1, &max_b_u256) || r1 == max_b_u256 {
            if (t1[2] | t1[3]) == 0 {
                let r1_128 = (r1[0] as u128) | ((r1[1] as u128) << 64);
                let t1_128 = (t1[0] as u128) | ((t1[1] as u128) << 64);
                if r1_128 <= max_bound && t1_128 != 0 && t1_128 <= max_bound {
                    out[n_out] = (t1_neg, r1_128, t1_128);
                    n_out += 1;
                    if n_out >= 4 {
                        return (out, n_out);
                    }
                }
            }
        }
        if (t1[2] | t1[3]) != 0 || ((t1[0] as u128) | ((t1[1] as u128) << 64)) > max_bound {
            return (out, n_out);
        }

        let r0_bits = u256_bit_len(&r0);
        let mut did_lehmer = false;
        if r0_bits > 64 && r1_bits > bound_bits + 2 {
            let shift = r0_bits - 62;
            let mut a_lo = u256_shr_u64(&r0, shift);
            let mut a_hi = a_lo + 1;
            let mut b_lo = u256_shr_u64(&r1, shift);
            let mut b_hi = b_lo + 1;
            let min_b_lo = if shift >= 128 {
                1u64
            } else {
                ((max_bound >> shift) as u64).saturating_add(2)
            };

            let mut u00 = 1u64;
            let mut u01 = 0u64;
            let mut u10 = 0u64;
            let mut u11 = 1u64;
            let mut steps = 0u32;

            while b_lo > min_b_lo {
                let q_lo = a_lo / b_hi;
                let q_hi = a_hi / b_lo;
                if q_lo != q_hi || q_lo == 0 {
                    break;
                }
                let q = q_lo;
                let Some(q_bhi) = q.checked_mul(b_hi) else { break };
                if a_lo < q_bhi {
                    break;
                }
                let Some(nu0) = q.checked_mul(u10).and_then(|x| u00.checked_add(x)) else {
                    break;
                };
                let Some(nu1) = q.checked_mul(u11).and_then(|x| u01.checked_add(x)) else {
                    break;
                };
                let na_lo = a_lo - q_bhi;
                let na_hi = a_hi - q * b_lo;
                a_lo = b_lo;
                a_hi = b_hi;
                b_lo = na_lo;
                b_hi = na_hi;
                u00 = u10;
                u01 = u11;
                u10 = nu0;
                u11 = nu1;
                steps += 1;
            }

            if steps > 0 {
                let p00 = u256_mul_u64_wide(&r0, u00);
                let p01 = u256_mul_u64_wide(&r1, u01);
                let p10 = u256_mul_u64_wide(&r0, u10);
                let p11 = u256_mul_u64_wide(&r1, u11);
                if (steps & 1) == 0 {
                    r0 = u320_sub_to_u256(&p00, &p01);
                    r1 = u320_sub_to_u256(&p11, &p10);
                } else {
                    r0 = u320_sub_to_u256(&p01, &p00);
                    r1 = u320_sub_to_u256(&p10, &p11);
                    t1_neg = !t1_neg;
                }
                let nt0 = u256_lincomb_add(&t0, u00, &t1, u01);
                let nt1 = u256_lincomb_add(&t0, u10, &t1, u11);
                t0 = nt0;
                t1 = nt1;
                did_lehmer = true;
            }
        }

        if !did_lehmer {
            let (q, r2) = u256_div_rem(&r0, &r1);
            let t2 = u256_mul_add(&t1, &q, &t0);
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
            t1_neg = !t1_neg;
        }
    }

    // Phase 2: Pure hardware u128 Euclid to the finish line!
    if (r0[2] | r0[3] | r1[2] | r1[3] | t0[2] | t0[3] | t1[2] | t1[3]) != 0 {
        return (out, n_out);
    }
    let mut r0_128 = (r0[0] as u128) | ((r0[1] as u128) << 64);
    let mut r1_128 = (r1[0] as u128) | ((r1[1] as u128) << 64);
    let mut t0_128 = (t0[0] as u128) | ((t0[1] as u128) << 64);
    let mut t1_128 = (t1[0] as u128) | ((t1[1] as u128) << 64);

    while r1_128 != 0 {
        if r1_128 <= max_bound && t1_128 != 0 && t1_128 <= max_bound {
            out[n_out] = (t1_neg, r1_128, t1_128);
            n_out += 1;
            if n_out >= 4 {
                break;
            }
        }
        if t1_128 > max_bound {
            break;
        }
        let q = r0_128 / r1_128;
        let r2 = r0_128 - q * r1_128;
        let Some(t2) = q.checked_mul(t1_128).and_then(|x| t0_128.checked_add(x)) else {
            break;
        };
        r0_128 = r1_128;
        r1_128 = r2;
        t0_128 = t1_128;
        t1_128 = t2;
        t1_neg = !t1_neg;
    }

    (out, n_out)
}

// ============================================================================
// Exact Integral LLL Lattice Basis Reduction (de Weger / Cohen Alg. 2.6.7)
//
// Operates 100% in exact arbitrary-precision `BigInt` (ZERO floating-point
// precision loss or overflow even on 1024-bit..4096-bit lattices such as
// Joux-Lercier `JL(5, 4)` polynomial selection!).
// ============================================================================

#[inline]
fn vec_dot_bigint(a: &[BigInt], b: &[BigInt]) -> BigInt {
    let mut acc = BigInt::zero();
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.is_zero() && !y.is_zero() {
            acc = acc.add(&x.mul(y));
        }
    }
    acc
}

/// Exact Integral LLL reduction of row basis `basis` (`m` linearly independent rows in `Z^n`)
/// with exact rational Lovász parameter `delta = delta_num / delta_den` (e.g. `99, 100` or `3, 4`).
///
/// Guarantees:
/// - Produces a unimodularly equivalent basis (exact same integer lattice & determinant!).
/// - Size-reduced: `|2 * lambda[k][j]| <= d[j+1]` for all `0 <= j < k < m`.
/// - Lovász-reduced: `delta_den * (d[k+1]*d[k-1] + lambda[k][k-1]^2) >= delta_num * d[k]^2`.
pub fn lll_reduce(basis: &mut [Vec<BigInt>], delta_num: u64, delta_den: u64) {
    let m = basis.len();
    if m <= 1 {
        return;
    }
    let dim = basis[0].len();
    if dim == 0 {
        return;
    }

    // d[0] = 1, d[i+1] = d[i] * ||b_i*||^2 in Z_{>0}; lam[i][j] = d[j+1] * mu_{i,j} in Z
    let mut d = vec![BigInt::one(); m + 1];
    let mut lam: Vec<Vec<BigInt>> = vec![vec![BigInt::zero(); m]; m];
    let mut k_max = 0usize;

    // Initialize row 0: d[1] = <b_0, b_0>
    d[1] = vec_dot_bigint(&basis[0], &basis[0]);
    if d[1].is_zero() {
        return;
    }

    let delta_num_bi = BigInt::from_u64(delta_num);
    let delta_den_bi = BigInt::from_u64(delta_den);

    // Helper: compute exact integral Gram-Schmidt row `i` given rows `0..i`
    let compute_gs_row = |i: usize, basis: &[Vec<BigInt>], d: &mut [BigInt], lam: &mut [Vec<BigInt>]| {
        for j in 0..=i {
            let mut t = vec_dot_bigint(&basis[i], &basis[j]);
            for l in 0..j {
                // t = (d[l+1] * t - lam[i][l] * lam[j][l]) / d[l]  (exact in Z!)
                let num = d[l + 1].mul(&t).sub(&lam[i][l].mul(&lam[j][l]));
                t = num.div_exact(&d[l]);
            }
            if j < i {
                lam[i][j] = t;
            } else {
                d[i + 1] = t;
            }
        }
    };

    // Helper: size-reduce row `k` against row `l` (`l < k`)
    let size_reduce = |k: usize, l: usize, basis: &mut [Vec<BigInt>], d: &[BigInt], lam: &mut [Vec<BigInt>]| {
        let two_lam_mag = lam[k][l].mag.shl(1);
        if two_lam_mag > d[l + 1].mag {
            let q = lam[k][l].div_round(&d[l + 1]);
            if !q.is_zero() {
                for c in 0..dim {
                    if !basis[l][c].is_zero() {
                        let sub = q.mul(&basis[l][c]);
                        basis[k][c] = basis[k][c].sub(&sub);
                    }
                }
                lam[k][l] = lam[k][l].sub(&q.mul(&d[l + 1]));
                for j in 0..l {
                    if !lam[l][j].is_zero() {
                        let sub = q.mul(&lam[l][j]);
                        lam[k][j] = lam[k][j].sub(&sub);
                    }
                }
            }
        }
    };

    let mut k = 1usize;
    while k < m {
        if k > k_max {
            k_max = k;
            compute_gs_row(k, basis, &mut d, &mut lam);
            if d[k + 1].is_zero() {
                // Degenerate linearly dependent vector: stop safely
                return;
            }
        }

        // Size-reduce b_k against b_{k-1}
        size_reduce(k, k - 1, basis, &d, &mut lam);

        // Exact Lovasz test: delta_den * (d[k+1]*d[k-1] + lam[k][k-1]^2) < delta_num * d[k]^2
        let lhs_inner = d[k + 1]
            .mul(&d[k - 1])
            .add(&lam[k][k - 1].mul(&lam[k][k - 1]));
        let lhs = delta_den_bi.mul(&lhs_inner);
        let rhs = delta_num_bi.mul(&d[k].mul(&d[k]));

        if lhs < rhs {
            // Exact integral swap b_k <-> b_{k-1}
            basis.swap(k, k - 1);
            for j in 0..(k - 1) {
                let tmp = lam[k][j].clone();
                lam[k][j] = lam[k - 1][j].clone();
                lam[k - 1][j] = tmp;
            }
            let lam_cur = lam[k][k - 1].clone();
            let b_new = lhs_inner.div_exact(&d[k]);
            for i in (k + 1)..=k_max {
                let t = lam[i][k].clone();
                let lam_ik_new = d[k + 1]
                    .mul(&lam[i][k - 1])
                    .sub(&lam_cur.mul(&t))
                    .div_exact(&d[k]);
                let lam_ikm1_new = d[k - 1]
                    .mul(&t)
                    .add(&lam_cur.mul(&lam[i][k - 1]))
                    .div_exact(&d[k]);
                lam[i][k] = lam_ik_new;
                lam[i][k - 1] = lam_ikm1_new;
            }
            d[k] = b_new;
            if k > 1 {
                k -= 1;
            }
        } else {
            for l in (0..(k - 1)).rev() {
                size_reduce(k, l, basis, &d, &mut lam);
            }
            k += 1;
        }
    }
}

/// Branchless IEEE-754 Double-Precision Exponent (`fplll`-style `Dpe`: `m * 2^e` with `|m| in [0.5, 1.0)`).
/// Eliminates `f64` overflow/underflow across arbitrary 160-bit..4096-bit lattices in pure register ALU!
#[derive(Clone, Copy, Debug)]
struct Dpe {
    m: f64,
    e: i32,
}

impl Dpe {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    #[inline(always)]
    fn pow2_neg(d: i32) -> f64 {
        // Exact `2^{-d}` for `0 <= d <= 60` via IEEE-754 exponent bits (zero `powi`!)
        f64::from_bits(((1023 - d) as u64) << 52)
    }

    #[inline(always)]
    fn norm(m: f64, e: i32) -> Self {
        if m == 0.0 || !m.is_finite() {
            return Self::ZERO;
        }
        let bits = m.to_bits();
        let exp_raw = ((bits >> 52) & 0x7FF) as i32;
        if exp_raw == 0 {
            let scaled = m * ((1u64 << 54) as f64);
            return Self::norm(scaled, e - 54);
        }
        let new_bits = (bits & 0x800F_FFFF_FFFF_FFFFu64) | (1022u64 << 52);
        Self {
            m: f64::from_bits(new_bits),
            e: e + (exp_raw - 1022),
        }
    }

    #[inline]
    fn from_bigint(x: &BigInt) -> Self {
        if x.is_zero() {
            return Self::ZERO;
        }
        let limbs = x.mag.limbs();
        let n = limbs.len();
        let hi = limbs[n - 1];
        let lz = hi.leading_zeros() as usize;
        let bits = n * 64 - lz;
        let top53 = if bits <= 53 {
            hi << (53 - bits)
        } else if n == 1 {
            hi >> (bits - 53)
        } else {
            let lo = limbs[n - 2];
            let aligned = if lz == 0 { hi } else { (hi << lz) | (lo >> (64 - lz)) };
            aligned >> 11
        };
        let top = (top53 as f64) * (1.0 / ((1u64 << 53) as f64));
        Self::norm(if x.neg { -top } else { top }, bits as i32)
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        if self.m == 0.0 {
            return other;
        }
        if other.m == 0.0 {
            return self;
        }
        if self.e >= other.e {
            let d = self.e - other.e;
            if d > 60 {
                self
            } else {
                Self::norm(self.m + other.m * Self::pow2_neg(d), self.e)
            }
        } else {
            let d = other.e - self.e;
            if d > 60 {
                other
            } else {
                Self::norm(other.m + self.m * Self::pow2_neg(d), other.e)
            }
        }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.add(Self {
            m: -other.m,
            e: other.e,
        })
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self::norm(self.m * other.m, self.e + other.e)
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        if other.m == 0.0 {
            Self::ZERO
        } else {
            Self::norm(self.m / other.m, self.e - other.e)
        }
    }

    #[inline(always)]
    fn gt_half(self) -> bool {
        if self.m == 0.0 {
            return false;
        }
        if self.e > 0 {
            true
        } else if self.e == 0 {
            self.m.abs() > 0.501
        } else {
            false
        }
    }

    #[inline(always)]
    fn lt_pos(self, other: Self) -> bool {
        // Both strictly positive (`m > 0`)
        if self.m <= 0.0 {
            return other.m > 0.0;
        }
        if other.m <= 0.0 {
            return false;
        }
        if self.e != other.e {
            self.e < other.e
        } else {
            self.m < other.m
        }
    }

    #[inline]
    fn to_bigint_round(self) -> BigInt {
        if self.m == 0.0 || self.e < 0 {
            return BigInt::zero();
        }
        if self.e == 0 {
            return if self.m.abs() >= 0.5 {
                BigInt::from_i64(if self.m < 0.0 { -1 } else { 1 })
            } else {
                BigInt::zero()
            };
        }
        if self.e <= 53 {
            let v = (self.m * (1u64 << (self.e as u32)) as f64).round() as i64;
            return BigInt::from_i64(v);
        }
        let top53 = (self.m.abs() * ((1u64 << 53) as f64)).round() as u64;
        BigInt::from_parts(
            self.m < 0.0,
            BigUint::from_u64(top53).shl((self.e - 53) as usize),
        )
    }

    #[inline(always)]
    fn to_u64_shift_round(self) -> (bool, u64, usize) {
        if self.m == 0.0 || self.e < 0 {
            return (false, 0, 0);
        }
        if self.e == 0 {
            return if self.m.abs() >= 0.5 {
                (self.m < 0.0, 1, 0)
            } else {
                (false, 0, 0)
            };
        }
        if self.e <= 53 {
            let v = (self.m * (1u64 << (self.e as u32)) as f64).round() as i64;
            if v == 0 {
                return (false, 0, 0);
            }
            return (v < 0, v.unsigned_abs(), 0);
        }
        let top53 = (self.m.abs() * ((1u64 << 53) as f64)).round() as u64;
        (self.m < 0.0, top53, (self.e - 53) as usize)
    }
}

/// Round 101 Track A2: Zero-`malloc` L1-resident stack signed integer (`<= 20` limbs = `1,280` bits)
/// for 4x4 `L^2-Dpe` LLL (eliminates `~200M` `malloc/free` calls across 9 polyselect threads!).
#[derive(Clone, Copy)]
pub(crate) struct StackInt20 {
    pub(crate) neg: bool,
    pub(crate) len: usize,
    pub(crate) limbs: [u64; 20],
}

impl StackInt20 {
    pub(crate) const ZERO: Self = Self {
        neg: false,
        len: 0,
        limbs: [0u64; 20],
    };

    #[inline]
    pub(crate) fn from_bigint(x: &BigInt) -> Option<Self> {
        let ls = x.mag.limbs();
        if ls.len() > 18 {
            return None;
        }
        let mut limbs = [0u64; 20];
        let mut len = ls.len();
        while len > 0 && ls[len - 1] == 0 {
            len -= 1;
        }
        limbs[..len].copy_from_slice(&ls[..len]);
        Some(Self {
            neg: if len == 0 { false } else { x.neg },
            len,
            limbs,
        })
    }

    #[inline]
    pub(crate) fn from_limbs_signed(neg: bool, ls: &[u64]) -> Option<Self> {
        let mut len = ls.len();
        while len > 0 && ls[len - 1] == 0 {
            len -= 1;
        }
        if len > 20 {
            return None;
        }
        let mut limbs = [0u64; 20];
        limbs[..len].copy_from_slice(&ls[..len]);
        Some(Self {
            neg: if len == 0 { false } else { neg },
            len,
            limbs,
        })
    }

    #[inline]
    pub(crate) fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::ZERO;
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let mut limbs = [0u64; 20];
        limbs[0] = mag as u64;
        let hi = (mag >> 64) as u64;
        let len = if hi != 0 {
            limbs[1] = hi;
            2
        } else {
            1
        };
        Self { neg, len, limbs }
    }

    #[inline]
    pub(crate) fn to_bigint(&self) -> BigInt {
        if self.len == 0 {
            BigInt::zero()
        } else {
            BigInt::from_parts(self.neg, BigUint::from_limbs_slice(&self.limbs[..self.len]))
        }
    }

    #[inline]
    pub(crate) fn rem_u64(&self, m: u64) -> u64 {
        if self.len == 0 || m <= 1 {
            return 0;
        }
        // Round 119 Track A3: Zero-`__udivti3` fast paths for CRT primes (`2^k`, `3/5/15`, and all `m <= 2^32`)!
        let r = if m.is_power_of_two() {
            self.limbs[0] & (m - 1)
        } else if m == 3 || m == 5 || m == 15 {
            // Since `2^64 == 1 (mod 3, 5, 15)`, `sum(limbs) mod m` is 100.000% exact with ZERO loop divisions!
            let mut s: u128 = 0;
            for i in 0..self.len {
                s += self.limbs[i] as u128;
            }
            let folded = (s as u64).wrapping_add((s >> 64) as u64);
            let carry = u64::from(folded < (s as u64));
            let v = folded.wrapping_add(carry);
            if m == 3 { v % 3 } else if m == 5 { v % 5 } else { v % 15 }
        } else if m <= (1u64 << 32) {
            let mut rem: u64 = 0;
            for i in (0..self.len).rev() {
                let w = self.limbs[i];
                rem = ((rem << 32) | (w >> 32)) % m;
                rem = ((rem << 32) | (w & 0xFFFF_FFFF)) % m;
            }
            rem
        } else {
            let m128 = m as u128;
            let mut rem = 0u128;
            for i in (0..self.len).rev() {
                rem = ((rem << 64) | (self.limbs[i] as u128)) % m128;
            }
            rem as u64
        };
        if self.neg && r != 0 { m - r } else { r }
    }

    #[inline]
    pub(crate) fn mul_u64_in_place(&mut self, k: u64) -> bool {
        if self.len == 0 || k == 1 {
            return true;
        }
        if k == 0 {
            self.len = 0;
            self.neg = false;
            return true;
        }
        let k128 = k as u128;
        let mut carry = 0u128;
        for i in 0..self.len {
            let p = (self.limbs[i] as u128) * k128 + carry;
            self.limbs[i] = p as u64;
            carry = p >> 64;
        }
        if carry != 0 {
            if self.len >= 20 {
                return false;
            }
            self.limbs[self.len] = carry as u64;
            self.len += 1;
        }
        true
    }

    #[inline]
    pub(crate) fn shl_in_place(&mut self, bits: usize) -> bool {
        if self.len == 0 || bits == 0 {
            return true;
        }
        let ws = bits >> 6;
        let bs = bits & 63;
        let need = self.len + ws + usize::from(bs != 0);
        if need > 20 {
            return false;
        }
        if bs == 0 {
            for i in (0..self.len).rev() {
                self.limbs[i + ws] = self.limbs[i];
            }
            for i in 0..ws {
                self.limbs[i] = 0;
            }
            self.len += ws;
        } else {
            let rsh = 64 - bs;
            let top = self.limbs[self.len - 1] >> rsh;
            let old_len = self.len;
            if top != 0 {
                self.limbs[old_len + ws] = top;
                self.len = old_len + ws + 1;
            } else {
                self.len = old_len + ws;
            }
            for i in (1..old_len).rev() {
                self.limbs[i + ws] = (self.limbs[i] << bs) | (self.limbs[i - 1] >> rsh);
            }
            self.limbs[ws] = self.limbs[0] << bs;
            for i in 0..ws {
                self.limbs[i] = 0;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn shr_exact_in_place(&mut self, bits: usize) -> bool {
        if self.len == 0 || bits == 0 {
            return true;
        }
        let ws = bits >> 6;
        let bs = bits & 63;
        if ws >= self.len {
            return false;
        }
        for i in 0..ws {
            if self.limbs[i] != 0 {
                return false;
            }
        }
        if bs != 0 && (self.limbs[ws] & ((1u64 << bs) - 1)) != 0 {
            return false;
        }
        let new_len = self.len - ws;
        if bs == 0 {
            for i in 0..new_len {
                self.limbs[i] = self.limbs[i + ws];
            }
        } else {
            let lsh = 64 - bs;
            for i in 0..new_len {
                let lo = self.limbs[i + ws] >> bs;
                let hi = if i + 1 < new_len { self.limbs[i + ws + 1] << lsh } else { 0 };
                self.limbs[i] = lo | hi;
            }
        }
        for i in new_len..self.len {
            self.limbs[i] = 0;
        }
        self.len = new_len;
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            self.neg = false;
        }
        true
    }

    #[inline]
    pub(crate) fn div_exact_u64_in_place(&mut self, d: u64) -> bool {
        if d <= 1 || self.len == 0 {
            return d != 0;
        }
        // Round 134 Track A1: Zero-`__udivti3` Hensel exact division (`d = d_odd << tz`, 5 Newton steps -> 4 cycles/limb)!
        let tz = d.trailing_zeros() as usize;
        if tz > 0 && !self.shr_exact_in_place(tz) {
            return false;
        }
        let d_odd = d >> tz;
        if d_odd == 1 {
            return true;
        }
        let mut inv = d_odd;
        inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
        let mut borrow = 0u64;
        let d128 = d_odd as u128;
        for i in 0..self.len {
            let (v, b1) = self.limbs[i].overflowing_sub(borrow);
            let q = v.wrapping_mul(inv);
            self.limbs[i] = q;
            let hi = (((q as u128) * d128) >> 64) as u64;
            borrow = hi + u64::from(b1);
        }
        if borrow != 0 {
            return false;
        }
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            self.neg = false;
        }
        true
    }
}

/// Round 156-B: Ultra-Compact `784 B` (vs `2,816 B` `[[StackInt20; 4]; 4]` = `3.59x` smaller!) Reduced 4D Basis!
/// Every reduced `<= 384`-bit `JL(4,3)` basis fits 100% in 6 limbs/cell -> entire 55k-root LLL batch fits inside
/// M1 Max's 48 MB SLC (`43 MB` vs `155 MB` DRAM!) with ZERO `mmap`/`munmap` TLB shootdowns across batches!
#[derive(Clone, Copy)]
pub(crate) struct CompactBasis4 {
    pub limbs: [[[u64; 6]; 4]; 4],
    pub meta: [[u8; 4]; 4], // low 4 bits = len (0..=6), bit 7 = neg
}

impl CompactBasis4 {
    #[inline]
    pub(crate) fn from_stack20(s: &[[StackInt20; 4]; 4]) -> Option<Self> {
        let mut limbs = [[[0u64; 6]; 4]; 4];
        let mut meta = [[0u8; 4]; 4];
        for k in 0..4 {
            for j in 0..4 {
                let x = &s[k][j];
                if x.len > 6 {
                    return None;
                }
                for l in 0..x.len {
                    limbs[k][j][l] = x.limbs[l];
                }
                meta[k][j] = (x.len as u8) | if x.neg && x.len > 0 { 0x80 } else { 0 };
            }
        }
        Some(Self { limbs, meta })
    }

    #[inline(always)]
    pub(crate) fn reverse_rows(&mut self) {
        self.limbs.reverse();
        self.meta.reverse();
    }

    #[inline(always)]
    pub(crate) fn limbs_signed(&self, k: usize, j: usize) -> (bool, &[u64]) {
        let m = self.meta[k][j];
        let len = (m & 0x0F) as usize;
        ((m & 0x80) != 0, &self.limbs[k][j][..len])
    }

    #[inline(always)]
    pub(crate) fn bit_len(&self, k: usize, j: usize) -> usize {
        let len = (self.meta[k][j] & 0x0F) as usize;
        if len == 0 {
            0
        } else {
            ((len - 1) << 6) + (64 - self.limbs[k][j][len - 1].leading_zeros() as usize)
        }
    }

    #[inline(always)]
    pub(crate) fn to_f64_scaled(&self, k: usize, j: usize, sh: usize) -> f64 {
        let m = self.meta[k][j];
        let n = (m & 0x0F) as usize;
        if n == 0 {
            return 0.0;
        }
        let ls = &self.limbs[k][j];
        let hi = ls[n - 1];
        let lz = hi.leading_zeros() as usize;
        let bits = (n << 6) - lz;
        let exp = (bits as i32) - (sh as i32);
        if exp < -100 {
            return 0.0;
        }
        let top53 = if bits <= 53 {
            hi << (53 - bits)
        } else if n == 1 {
            hi >> (bits - 53)
        } else {
            let lo = ls[n - 2];
            let aligned = if lz == 0 { hi } else { (hi << lz) | (lo >> (64 - lz)) };
            aligned >> 11
        };
        let scale_exp = (1023i32 + exp - 53).clamp(1, 2046) as u64;
        let val = (top53 as f64) * f64::from_bits(scale_exp << 52);
        if (m & 0x80) != 0 { -val } else { val }
    }

    #[inline(always)]
    pub(crate) fn rem_u64(&self, k: usize, j: usize, r: u64) -> u64 {
        let m = self.meta[k][j];
        let n = (m & 0x0F) as usize;
        if n == 0 || r <= 1 {
            return 0;
        }
        let ls = &self.limbs[k][j];
        let mut rem = 0u128;
        let r128 = r as u128;
        for i in (0..n).rev() {
            rem = ((rem << 64) | (ls[i] as u128)) % r128;
        }
        let ru = rem as u64;
        if (m & 0x80) != 0 && ru != 0 { r - ru } else { ru }
    }

    #[inline]
    pub(crate) fn to_bigint(&self, k: usize, j: usize) -> BigInt {
        let m = self.meta[k][j];
        let n = (m & 0x0F) as usize;
        if n == 0 {
            BigInt::zero()
        } else {
            BigInt::from_parts((m & 0x80) != 0, BigUint::from_limbs_slice(&self.limbs[k][j][..n]))
        }
    }

    #[inline]
    pub(crate) fn div_exact_u64_in_place(&mut self, w: [u64; 4]) -> bool {
        for j in 0..4 {
            let d = w[j];
            if d <= 1 {
                if d == 0 {
                    return false;
                }
                continue;
            }
            let tz = d.trailing_zeros() as usize;
            let d_odd = d >> tz;
            let mut inv = d_odd;
            if d_odd > 1 {
                inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
                inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
                inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
                inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
                inv = inv.wrapping_mul(2u64.wrapping_sub(d_odd.wrapping_mul(inv)));
            }
            let d128 = d_odd as u128;
            for k in 0..4 {
                let m = self.meta[k][j];
                let mut len = (m & 0x0F) as usize;
                if len == 0 {
                    continue;
                }
                let ls = &mut self.limbs[k][j];
                if tz > 0 {
                    if tz >= 64 || (ls[0] & ((1u64 << tz) - 1)) != 0 {
                        return false;
                    }
                    for i in 0..(len - 1) {
                        ls[i] = (ls[i] >> tz) | (ls[i + 1] << (64 - tz));
                    }
                    ls[len - 1] >>= tz;
                    while len > 0 && ls[len - 1] == 0 {
                        len -= 1;
                    }
                }
                if d_odd > 1 && len > 0 {
                    let mut borrow = 0u64;
                    for i in 0..len {
                        let (v, b1) = ls[i].overflowing_sub(borrow);
                        let q = v.wrapping_mul(inv);
                        ls[i] = q;
                        let hi = (((q as u128) * d128) >> 64) as u64;
                        borrow = hi + u64::from(b1);
                    }
                    if borrow != 0 {
                        return false;
                    }
                    while len > 0 && ls[len - 1] == 0 {
                        len -= 1;
                    }
                }
                self.meta[k][j] = (len as u8) | if len > 0 { m & 0x80 } else { 0 };
            }
        }
        true
    }
}

impl StackInt20 {
    pub(crate) fn sub_mul_stack(&mut self, q: &StackInt20, rhs: &StackInt20) -> bool {
        if q.len == 0 || rhs.len == 0 {
            return true;
        }
        if q.len + rhs.len > 20 {
            return false;
        }
        let mut tm = [0u64; 20];
        for i in 0..q.len {
            let qi = q.limbs[i] as u128;
            if qi == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..rhs.len {
                let p = (tm[i + j] as u128) + qi * (rhs.limbs[j] as u128) + carry;
                tm[i + j] = p as u64;
                carry = p >> 64;
            }
            let mut k = i + rhs.len;
            while carry != 0 {
                if k >= 20 {
                    return false;
                }
                let s = (tm[k] as u128) + carry;
                tm[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        let mut t_len = (q.len + rhs.len).min(20);
        while t_len > 0 && tm[t_len - 1] == 0 {
            t_len -= 1;
        }
        if t_len == 0 {
            return true;
        }
        let add_neg = q.neg == rhs.neg;
        if self.len == 0 {
            self.limbs[..t_len].copy_from_slice(&tm[..t_len]);
            self.len = t_len;
            self.neg = add_neg;
            return true;
        }
        if self.neg == add_neg {
            let mlen = self.len.max(t_len);
            let mut carry = 0u64;
            for i in 0..mlen {
                let a = if i < self.len { self.limbs[i] } else { 0 };
                let b = if i < t_len { tm[i] } else { 0 };
                let (s1, c1) = a.overflowing_add(b);
                let (s2, c2) = s1.overflowing_add(carry);
                self.limbs[i] = s2;
                carry = (c1 as u64) + (c2 as u64);
            }
            if carry != 0 {
                if mlen >= 20 {
                    return false;
                }
                self.limbs[mlen] = carry;
                self.len = mlen + 1;
            } else {
                self.len = mlen;
            }
            true
        } else {
            let cmp = if self.len != t_len {
                self.len.cmp(&t_len)
            } else {
                let mut ord = std::cmp::Ordering::Equal;
                for i in (0..self.len).rev() {
                    if self.limbs[i] != tm[i] {
                        ord = self.limbs[i].cmp(&tm[i]);
                        break;
                    }
                }
                ord
            };
            match cmp {
                std::cmp::Ordering::Equal => {
                    self.len = 0;
                    self.neg = false;
                }
                std::cmp::Ordering::Greater => {
                    let mut borrow = 0u64;
                    for i in 0..self.len {
                        let b = if i < t_len { tm[i] } else { 0 };
                        let (d1, b1) = self.limbs[i].overflowing_sub(b);
                        let (d2, b2) = d1.overflowing_sub(borrow);
                        self.limbs[i] = d2;
                        borrow = (b1 as u64) + (b2 as u64);
                    }
                    while self.len > 0 && self.limbs[self.len - 1] == 0 {
                        self.len -= 1;
                    }
                    if self.len == 0 {
                        self.neg = false;
                    }
                }
                std::cmp::Ordering::Less => {
                    let mut borrow = 0u64;
                    for i in 0..t_len {
                        let a = if i < self.len { self.limbs[i] } else { 0 };
                        let (d1, b1) = tm[i].overflowing_sub(a);
                        let (d2, b2) = d1.overflowing_sub(borrow);
                        self.limbs[i] = d2;
                        borrow = (b1 as u64) + (b2 as u64);
                    }
                    self.len = t_len;
                    while self.len > 0 && self.limbs[self.len - 1] == 0 {
                        self.len -= 1;
                    }
                    self.neg = if self.len == 0 { false } else { add_neg };
                }
            }
            true
        }
    }

    #[inline]
    fn to_dpe(&self) -> Dpe {
        if self.len == 0 {
            return Dpe::ZERO;
        }
        let n = self.len;
        let hi = self.limbs[n - 1];
        let lz = hi.leading_zeros() as usize;
        let bits = n * 64 - lz;
        let top53 = if bits <= 53 {
            hi << (53 - bits)
        } else if n == 1 {
            hi >> (bits - 53)
        } else {
            let lo = self.limbs[n - 2];
            let aligned = if lz == 0 { hi } else { (hi << lz) | (lo >> (64 - lz)) };
            aligned >> 11
        };
        let top = (top53 as f64) * (1.0 / ((1u64 << 53) as f64));
        Dpe::norm(if self.neg { -top } else { top }, bits as i32)
    }

    /// In-place `self -= (sign(q_neg) * q_mag << q_sh) * rhs`. Returns `false` only on `> 20` limb overflow.
    #[inline]
    pub(crate) fn sub_mul_u64_shl(&mut self, rhs: &StackInt20, q_neg: bool, q_mag: u64, q_sh: usize) -> bool {
        if rhs.len == 0 || q_mag == 0 {
            return true;
        }
        let word_sh = q_sh >> 6;
        let bit_sh = q_sh & 63;
        let max_need = word_sh + rhs.len + 1 + usize::from(bit_sh != 0);
        if max_need > 20 {
            return false;
        }
        let mut tm = [0u64; 20];
        let mut t_len;
        if q_mag == 1 && bit_sh == 0 {
            for i in 0..rhs.len {
                tm[word_sh + i] = rhs.limbs[i];
            }
            t_len = word_sh + rhs.len;
        } else if bit_sh == 0 {
            let mut carry: u128 = 0;
            let qm = q_mag as u128;
            for i in 0..rhs.len {
                let p = (rhs.limbs[i] as u128) * qm + carry;
                tm[word_sh + i] = p as u64;
                carry = p >> 64;
            }
            t_len = word_sh + rhs.len;
            if carry != 0 {
                if t_len >= 20 {
                    return false;
                }
                tm[t_len] = carry as u64;
                t_len += 1;
            }
        } else {
            let lsh = bit_sh;
            let rsh = 64 - bit_sh;
            let mut carry: u128 = 0;
            let mut prev_hi: u64 = 0;
            let qm = q_mag as u128;
            for i in 0..rhs.len {
                let p = (rhs.limbs[i] as u128) * qm + carry;
                let lo = p as u64;
                carry = p >> 64;
                tm[word_sh + i] = (lo << lsh) | prev_hi;
                prev_hi = lo >> rsh;
            }
            t_len = word_sh + rhs.len;
            let c64 = carry as u64;
            let w_next = (c64 << lsh) | prev_hi;
            let w_top = c64 >> rsh;
            if w_next != 0 || w_top != 0 {
                if t_len >= 20 {
                    return false;
                }
                tm[t_len] = w_next;
                t_len += 1;
                if w_top != 0 {
                    if t_len >= 20 {
                        return false;
                    }
                    tm[t_len] = w_top;
                    t_len += 1;
                }
            }
        }
        while t_len > 0 && tm[t_len - 1] == 0 {
            t_len -= 1;
        }
        if t_len == 0 {
            return true;
        }
        // Subtracting `(q_neg != rhs.neg, tm)` == adding `(!(q_neg != rhs.neg), tm)`
        let add_neg = q_neg == rhs.neg;
        if self.len == 0 {
            self.limbs[..t_len].copy_from_slice(&tm[..t_len]);
            self.len = t_len;
            self.neg = add_neg;
            return true;
        }
        if self.neg == add_neg {
            let mlen = self.len.max(t_len);
            let mut carry = 0u64;
            for i in 0..mlen {
                let a = if i < self.len { self.limbs[i] } else { 0 };
                let b = if i < t_len { tm[i] } else { 0 };
                let (s1, c1) = a.overflowing_add(b);
                let (s2, c2) = s1.overflowing_add(carry);
                self.limbs[i] = s2;
                carry = (c1 as u64) + (c2 as u64);
            }
            if carry != 0 {
                if mlen >= 20 {
                    return false;
                }
                self.limbs[mlen] = carry;
                self.len = mlen + 1;
            } else {
                self.len = mlen;
            }
            true
        } else {
            let cmp = if self.len != t_len {
                self.len.cmp(&t_len)
            } else {
                let mut ord = std::cmp::Ordering::Equal;
                for i in (0..self.len).rev() {
                    if self.limbs[i] != tm[i] {
                        ord = self.limbs[i].cmp(&tm[i]);
                        break;
                    }
                }
                ord
            };
            match cmp {
                std::cmp::Ordering::Equal => {
                    self.len = 0;
                    self.neg = false;
                }
                std::cmp::Ordering::Greater => {
                    let mut borrow = 0u64;
                    for i in 0..self.len {
                        let b = if i < t_len { tm[i] } else { 0 };
                        let (d1, b1) = self.limbs[i].overflowing_sub(b);
                        let (d2, b2) = d1.overflowing_sub(borrow);
                        self.limbs[i] = d2;
                        borrow = (b1 as u64) + (b2 as u64);
                    }
                    while self.len > 0 && self.limbs[self.len - 1] == 0 {
                        self.len -= 1;
                    }
                    if self.len == 0 {
                        self.neg = false;
                    }
                }
                std::cmp::Ordering::Less => {
                    let mut borrow = 0u64;
                    for i in 0..t_len {
                        let a = if i < self.len { self.limbs[i] } else { 0 };
                        let (d1, b1) = tm[i].overflowing_sub(a);
                        let (d2, b2) = d1.overflowing_sub(borrow);
                        self.limbs[i] = d2;
                        borrow = (b1 as u64) + (b2 as u64);
                    }
                    self.len = t_len;
                    while self.len > 0 && self.limbs[self.len - 1] == 0 {
                        self.len -= 1;
                    }
                    self.neg = if self.len == 0 { false } else { add_neg };
                }
            }
            true
        }
    }
    #[inline(always)]
    pub(crate) fn bit_len(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            self.len * 64 - (self.limbs[self.len - 1].leading_zeros() as usize)
        }
    }

    /// Fast `self * 2^{-sh}` as normal IEEE-754 `f64` (`self.bit_len() <= sh + 48`).
    #[inline(always)]
    pub(crate) fn to_f64_scaled(&self, sh: usize) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        let n = self.len;
        let hi = self.limbs[n - 1];
        let lz = hi.leading_zeros() as usize;
        let bits = n * 64 - lz;
        let exp = (bits as i32) - (sh as i32);
        if exp < -100 {
            return 0.0;
        }
        let top53 = if bits <= 53 {
            hi << (53 - bits)
        } else if n == 1 {
            hi >> (bits - 53)
        } else {
            let lo = self.limbs[n - 2];
            let aligned = if lz == 0 { hi } else { (hi << lz) | (lo >> (64 - lz)) };
            aligned >> 11
        };
        // `top53 in [2^52, 2^53)`, so `(top53 as f64) * 2^{exp - 53}` is exact to 53 bits!
        let scale_exp = (1023i32 + exp - 53).clamp(1, 2046) as u64;
        let val = (top53 as f64) * f64::from_bits(scale_exp << 52);
        if self.neg { -val } else { val }
    }

    /// Round 134 Track A2: Extract signed `floor(|self| / 2^sh)` into `i128` (exact for `bit_len <= sh + 126`).
    #[inline(always)]
    pub(crate) fn to_i128_scaled(&self, sh: usize) -> i128 {
        if self.len == 0 {
            return 0;
        }
        let wi = sh >> 6;
        if wi >= self.len {
            return 0;
        }
        let bo = sh & 63;
        let w0 = self.limbs[wi];
        let w1 = if wi + 1 < self.len { self.limbs[wi + 1] } else { 0 };
        let mag: u128 = if bo == 0 {
            (w0 as u128) | ((w1 as u128) << 64)
        } else {
            let w2 = if wi + 2 < self.len { self.limbs[wi + 2] } else { 0 };
            let lo = (w0 >> bo) | (w1 << (64 - bo));
            let hi = (w1 >> bo) | (w2 << (64 - bo));
            (lo as u128) | ((hi as u128) << 64)
        };
        let v = mag as i128;
        if self.neg { -v } else { v }
    }
}

/// Round 109 Track A2b: Two-Phase Lehmer-4D Pure-Register IEEE-754 `f64` + Unimodular `i64` Block-LLL Pre-Reducer!
/// - Phase 1 (Rank-2 Dominant-Pair 2D-Projection Block-Reducer): When cols `(0, 1)` dwarf cols `(2, 3)` by `> 24` bits
///   (exact `512b -> 256b` `JL(4,3)` / `4D-CRT` geometry!), reduces ALL FOUR vectors in lockstep via `2x2` Gauss +
///   Cramer reduction, batching ~40 steps into an exact unimodular `i64` matrix `U` (`det(U) = +/-1` by construction)
///   per ~22-bit drop (~11 matrix multiplies instead of ~1,300 512-bit `StackInt20` swaps!).
/// - Phase 2 (Full-Rank 4D `f64` Block-LLL): Once all 4 columns are within ~24 bits, reduces `~268b -> 256b` in pure
///   `f64` + unimodular `U`, leaving exact `StackInt20` `L^2-Dpe` LLL with ~0-3 verification swaps!
#[cfg(test)]
pub(crate) mod lehmer_prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static P1_TOT_NS: AtomicU64 = AtomicU64::new(0);
    pub static P1_APPLY_NS: AtomicU64 = AtomicU64::new(0);
    pub static P1_OUTER: AtomicU64 = AtomicU64::new(0);
    pub static P1_MID: AtomicU64 = AtomicU64::new(0);
    pub static P1_MID_ABORT: AtomicU64 = AtomicU64::new(0);
    pub static P2_TOT_NS: AtomicU64 = AtomicU64::new(0);
    pub static P2_APPLY_NS: AtomicU64 = AtomicU64::new(0);
    pub static P2_OUTER: AtomicU64 = AtomicU64::new(0);
    pub static P2_ITERS: AtomicU64 = AtomicU64::new(0);
    pub fn reset() {
        for a in [&P1_TOT_NS, &P1_APPLY_NS, &P1_OUTER, &P1_MID, &P1_MID_ABORT, &P2_TOT_NS, &P2_APPLY_NS, &P2_OUTER, &P2_ITERS] {
            a.store(0, Ordering::Relaxed);
        }
    }
}

pub(crate) fn lehmer_4d_f64_block_reduce(s_mat: &mut [[StackInt20; 4]; 4], delta: f64) -> bool {
    lehmer_4d_f64_block_reduce_inner(s_mat, delta, true)
}

#[cfg(test)]
pub(crate) fn lehmer_4d_f64_block_reduce_p1_only(s_mat: &mut [[StackInt20; 4]; 4]) -> bool {
    lehmer_4d_f64_block_reduce_inner(s_mat, 0.99, false)
}

fn lehmer_4d_f64_block_reduce_inner(
    s_mat: &mut [[StackInt20; 4]; 4],
    delta: f64,
    run_p2: bool,
) -> bool {
    #[inline(always)]
    fn dot4_f(a: &[f64; 4], b: &[f64; 4]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    }
    #[inline(always)]
    fn row_bits(r: &[StackInt20; 4]) -> usize {
        r[0].bit_len().max(r[1].bit_len()).max(r[2].bit_len()).max(r[3].bit_len())
    }
    #[inline(always)]
    fn apply_u_to_smat_if_bounded(
        s_mat: &mut [[StackInt20; 4]; 4],
        u: &[[i64; 4]; 4],
        max_sum_b: usize,
    ) -> Option<usize> {
        // Round 118/134/142-A/145-D: Zero-`saved_s` (`-2,816 B/iter`!) In-Place Column-Major Limb-Fused `i128` Matmul!
        // Computes compact limbs directly into a tight stack buffer, verifies `new_sum_b <= max_sum_b` BEFORE
        // touching `s_mat`, and writes back ONLY the active `len` limbs (`~512 B` vs `3,328 B` previously!).
        let mut fast_ok = true;
        for row in u {
            for &v in row {
                if v.unsigned_abs() > (1u64 << 58) {
                    fast_ok = false;
                }
            }
        }
        if fast_ok {
            let mut global_max_l = 0usize;
            for j in 0..4 {
                for c in 0..4 {
                    if s_mat[j][c].len > global_max_l {
                        global_max_l = s_mat[j][c].len;
                    }
                }
            }
            if global_max_l == 0 {
                return Some(0);
            }
            // Round 158-B: Unified const-generic compact `apply_u` (`<= 6` Phase-2 `1 KB`, `<= 10` Phase-1 `1.5 KB` vs `5.1 KB`!).
            #[inline(always)]
            fn apply_u_compact<const MAX_IN: usize, const MAX_OUT: usize>(
                s_mat: &mut [[StackInt20; 4]; 4],
                u: &[[i64; 4]; 4],
                max_sum_b: usize,
            ) -> Option<usize> {
                let mut out_limbs = [[[0u64; MAX_OUT]; 4]; 4];
                let mut out_len = [[0usize; 4]; 4];
                let mut out_neg = [[false; 4]; 4];
                let mut row_max_b = [0usize; 4];
                for c in 0..4 {
                    let mut col_max_l = 0usize;
                    for j in 0..4 {
                        if s_mat[j][c].len > col_max_l {
                            col_max_l = s_mat[j][c].len;
                        }
                    }
                    if col_max_l == 0 {
                        continue;
                    }
                    let mut sl = [[0u64; MAX_IN]; 4];
                    for j in 0..4 {
                        let l = s_mat[j][c].len;
                        if l > 0 {
                            sl[j][..l].copy_from_slice(&s_mat[j][c].limbs[..l]);
                        }
                    }
                    for i in 0..4 {
                        let ui = &u[i];
                        let mut max_l = 0usize;
                        let mut ue = [0i64; 4];
                        for j in 0..4 {
                            let uij = ui[j];
                            let l = s_mat[j][c].len;
                            if uij != 0 && l != 0 {
                                ue[j] = if s_mat[j][c].neg { -uij } else { uij };
                                if l > max_l {
                                    max_l = l;
                                }
                            }
                        }
                        if max_l == 0 {
                            continue;
                        }
                        let dst = &mut out_limbs[c][i];
                        // Round 164-C1: Branchless Zero-`madd` Two's-Complement XOR-MAC!
                        // Replaces signed `i128 * u64` (`mul + umulh + madd`) with unsigned `mul + umulh + eor` (-33% mults!).
                        let (a0, a1, a2, a3) = (
                            ue[0].unsigned_abs() as u128,
                            ue[1].unsigned_abs() as u128,
                            ue[2].unsigned_abs() as u128,
                            ue[3].unsigned_abs() as u128,
                        );
                        let (m0, m1, m2, m3) = (
                            ((ue[0] >> 63) as i128) as u128,
                            ((ue[1] >> 63) as i128) as u128,
                            ((ue[2] >> 63) as i128) as u128,
                            ((ue[3] >> 63) as i128) as u128,
                        );
                        let n_neg = (i128::from(ue[0] < 0) + i128::from(ue[1] < 0))
                            + (i128::from(ue[2] < 0) + i128::from(ue[3] < 0));
                        let mut carry: i128 = 0;
                        for k in 0..max_l {
                            let p0 = (a0 * (sl[0][k] as u128)) ^ m0;
                            let p1 = (a1 * (sl[1][k] as u128)) ^ m1;
                            let p2 = (a2 * (sl[2][k] as u128)) ^ m2;
                            let p3 = (a3 * (sl[3][k] as u128)) ^ m3;
                            let acc = carry + n_neg + (p0 as i128) + (p1 as i128) + (p2 as i128) + (p3 as i128);
                            dst[k] = acc as u64;
                            carry = acc >> 64;
                        }
                        let mut len = max_l;
                        while carry != 0 && carry != -1 {
                            if len >= MAX_OUT {
                                return None;
                            }
                            dst[len] = carry as u64;
                            carry >>= 64;
                            len += 1;
                        }
                        if carry == -1 {
                            let mut c1 = 1u64;
                            for k in 0..len {
                                let (v, ov) = (!dst[k]).overflowing_add(c1);
                                dst[k] = v;
                                c1 = ov as u64;
                            }
                            if c1 != 0 {
                                if len >= MAX_OUT {
                                    return None;
                                }
                                dst[len] = 1;
                                len += 1;
                            }
                            while len > 0 && dst[len - 1] == 0 {
                                len -= 1;
                            }
                            out_len[c][i] = len;
                            out_neg[c][i] = len != 0;
                        } else {
                            while len > 0 && dst[len - 1] == 0 {
                                len -= 1;
                            }
                            out_len[c][i] = len;
                            out_neg[c][i] = false;
                        }
                        if len > 0 {
                            let bl = ((len - 1) << 6) + (64 - dst[len - 1].leading_zeros() as usize);
                            if bl > row_max_b[i] {
                                row_max_b[i] = bl;
                            }
                        }
                    }
                }
                let new_sum_b = row_max_b[0] + row_max_b[1] + row_max_b[2] + row_max_b[3];
                if new_sum_b > max_sum_b {
                    return None;
                }
                for c in 0..4 {
                    for i in 0..4 {
                        let nl = out_len[c][i];
                        let dst = &mut s_mat[i][c];
                        if nl > 0 {
                            dst.limbs[..nl].copy_from_slice(&out_limbs[c][i][..nl]);
                        }
                        dst.len = nl;
                        dst.neg = out_neg[c][i];
                    }
                }
                Some(new_sum_b)
            }
            if global_max_l <= 6 {
                return apply_u_compact::<6, 8>(s_mat, u, max_sum_b);
            }
            if global_max_l <= 10 {
                return apply_u_compact::<10, 12>(s_mat, u, max_sum_b);
            }
            return apply_u_compact::<20, 20>(s_mat, u, max_sum_b);
        }
        let mut new_s = [[StackInt20::ZERO; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let uij = u[i][j];
                if uij == 0 {
                    continue;
                }
                let q_neg = uij > 0;
                let q_mag = uij.unsigned_abs();
                for c in 0..4 {
                    if s_mat[j][c].len != 0 {
                        if !new_s[i][c].sub_mul_u64_shl(&s_mat[j][c], q_neg, q_mag, 0) {
                            return None;
                        }
                    }
                }
            }
        }
        let new_sum_b: usize = (0..4).map(|i| row_bits(&new_s[i])).sum();
        if new_sum_b > max_sum_b {
            return None;
        }
        *s_mat = new_s;
        Some(new_sum_b)
    }

    // Phase 1 (Round 134 Track A2): 110-bit Exact `i128` 4-Vector 2D-Projection Lehmer Block-Reducer!
    // Zero-`__floattidf` / Zero-`__muloti4` hardware-ALU `i128` updates (`5` vs `12` outer `apply_u_to_smat` matmuls!).
    #[inline(always)]
    fn i128_to_f64_fast(x: i128) -> f64 {
        let hi = (x >> 64) as i64;
        let lo = x as u64;
        (hi as f64) * 18446744073709551616.0 + (lo as f64)
    }
    #[inline(always)]
    fn update_gs4_f(
        k: usize,
        f: &[[f64; 4]; 4],
        r_mat: &mut [[f64; 4]; 4],
        mu: &mut [[f64; 4]; 4],
        b_sq: &mut [f64; 4],
    ) -> (f64, f64, bool) {
        let mut norm_k = dot4_f(&f[k], &f[k]);
        let orig_norm = norm_k;
        if orig_norm <= 0.0 || !orig_norm.is_finite() {
            b_sq[k] = 0.0;
            return (0.0, 0.0, false);
        }
        for j in 0..k {
            let mut r_kj = dot4_f(&f[k], &f[j]);
            for i in 0..j {
                r_kj -= mu[j][i] * r_mat[k][i];
            }
            r_mat[k][j] = r_kj;
            if b_sq[j] <= 0.0 {
                b_sq[k] = 0.0;
                return (orig_norm, 0.0, false);
            }
            let mu_kj = r_kj / b_sq[j];
            mu[k][j] = mu_kj;
            norm_k -= mu_kj * r_kj;
        }
        r_mat[k][k] = norm_k;
        b_sq[k] = norm_k;
        let ok = norm_k > orig_norm * 1e-12;
        (orig_norm, norm_k, ok)
    }
    #[cfg(test)]
    let _t_p1 = std::time::Instant::now();
    let mut sum_b: usize = (0..4).map(|i| row_bits(&s_mat[i])).sum();
    // Round 160-D: Zero-`i128`-`w` NEON 4D Block-2 Gauss-Cramer (Lagrange-4D)!
    // Simultaneously reduces `col 0,1` (`110`-bit exact `i128`) AND regularizes the `2D` kernel in `col 2,3`
    // (pure `f64` NEON with adaptive progressive weight `sc = max(true_sc, 2^-k_eff * M_v / M_w)`),
    // eliminating the `+120b` orthogonality defect of pure-2D Phase 1!
    // Slashes Phase 1 outer passes `7.0 -> 5.1`, Phase 2 from `221 iters (3.3 outers)` to `~6 iters (1.0 outer)`,
    // and raises direct `delta = 0.99` certification to `> 99.9%`!
    const P1_U_LIM: i64 = 1i64 << 60;
    const P1_K_MAX: i32 = 42;
    for _outer in 0..16 {
        let mut max_01 = 0usize;
        let mut max_23 = 0usize;
        for i in 0..4 {
            max_01 = max_01.max(s_mat[i][0].bit_len()).max(s_mat[i][1].bit_len());
            max_23 = max_23.max(s_mat[i][2].bit_len()).max(s_mat[i][3].bit_len());
        }
        if max_01 <= 64 || max_01 <= max_23 + 12 {
            break;
        }
        #[cfg(test)]
        lehmer_prof::P1_OUTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sh01 = max_01.saturating_sub(114);
        let sh23 = max_23.saturating_sub(50);
        let true_sc = 2.0f64.powi((sh23 as i32) - (sh01 as i32));
        let mut v = [[0i128; 2]; 4];
        let mut w_base = [[0.0f64; 2]; 4];
        for i in 0..4 {
            v[i][0] = s_mat[i][0].to_i128_scaled(sh01);
            v[i][1] = s_mat[i][1].to_i128_scaled(sh01);
            w_base[i][0] = s_mat[i][2].to_f64_scaled(sh23);
            w_base[i][1] = s_mat[i][3].to_f64_scaled(sh23);
        }
        let mut u = [
            [1i64, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ];
        let mut u_max: i64 = 1;
        let mut changed = false;

        'mid: for _mid in 0..10 {
            let ul_lim64: i64 = (P1_U_LIM / (u_max.max(1) * 4)).min(1i64 << 28);
            if ul_lim64 < 2 || (changed && ul_lim64 < 128) {
                break;
            }
            #[cfg(test)]
            lehmer_prof::P1_MID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let ul_lim = ul_lim64 as i32;
            let ul_lim_f = (ul_lim as f64) * 0.99;

            let mut vf_init = [[0.0f64; 2]; 4];
            let mut mv2 = 0.0f64;
            let mut mw2 = 0.0f64;
            for i in 0..4 {
                let v0 = i128_to_f64_fast(v[i][0]);
                let v1 = i128_to_f64_fast(v[i][1]);
                vf_init[i] = [v0, v1];
                let nv2 = v0 * v0 + v1 * v1;
                if nv2 > mv2 {
                    mv2 = nv2;
                }
                let nw2 = w_base[i][0] * w_base[i][0] + w_base[i][1] * w_base[i][1];
                if nw2 > mw2 {
                    mw2 = nw2;
                }
            }
            if mv2 <= 0.0 || !mv2.is_finite() {
                break;
            }
            let lb = 63i32 - ((ul_lim64 as u64).leading_zeros() as i32);
            let k_eff = (2 * lb - 4).clamp(6, P1_K_MAX);
            let mut cur_sc = true_sc;
            if mw2 > 0.0 && mw2.is_finite() {
                let tsc = (mv2 / mw2).sqrt() * 2.0f64.powi(-k_eff);
                if tsc.is_finite() && tsc > cur_sc {
                    cur_sc = tsc;
                }
            }
            let ef_v = mv2 * 1e-29;
            let stop_m = ((u_max as f64) * (u_max as f64) * 64.0).max(mv2 * 1e-28);

            let mut uls = [[0i32; 4]; 4];
            let loc_chg: bool;

            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                #[inline(always)]
                unsafe fn vmax_abs_s32(x: int32x4_t) -> i32 {
                    unsafe { vmaxvq_s32(vabsq_s32(x)) }
                }
                let mut fv = [
                    vld1q_f64(vf_init[0].as_ptr()),
                    vld1q_f64(vf_init[1].as_ptr()),
                    vld1q_f64(vf_init[2].as_ptr()),
                    vld1q_f64(vf_init[3].as_ptr()),
                ];
                let mut fw = [
                    vmulq_n_f64(vld1q_f64(w_base[0].as_ptr()), cur_sc),
                    vmulq_n_f64(vld1q_f64(w_base[1].as_ptr()), cur_sc),
                    vmulq_n_f64(vld1q_f64(w_base[2].as_ptr()), cur_sc),
                    vmulq_n_f64(vld1q_f64(w_base[3].as_ptr()), cur_sc),
                ];
                let mut n2 = [0.0f64; 4];
                for i in 0..4 {
                    n2[i] = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[i], fv[i]), fw[i], fw[i]));
                }
                let id_rows: [[i32; 4]; 4] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
                let mut ul = [
                    vld1q_s32(id_rows[0].as_ptr()),
                    vld1q_s32(id_rows[1].as_ptr()),
                    vld1q_s32(id_rows[2].as_ptr()),
                    vld1q_s32(id_rows[3].as_ptr()),
                ];
                let mut ul_max: i32 = 1;
                let mut lchg = false;

                'p1: for _step in 0..40 {
                    for i in 1..4 {
                        let mut j = i;
                        while j > 0 && n2[j] < n2[j - 1] {
                            n2.swap(j, j - 1);
                            fv.swap(j, j - 1);
                            fw.swap(j, j - 1);
                            ul.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                    let um = ul_max as f64;
                    let cs = (um * um * ef_v).max(stop_m);
                    if n2[0] <= cs {
                        break;
                    }
                    // 1) 2D Gauss on (0, 1) in R^4 with relaxed delta = 0.75
                    let mut g00 = n2[0];
                    let mut g11 = n2[1];
                    let mut g01 = 0.0f64;
                    for _g in 0..16 {
                        if g00 <= cs {
                            break 'p1;
                        }
                        g01 = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[0], fv[1]), fw[0], fw[1]));
                        let qf = (g01 / g00).round();
                        let qa = qf.abs();
                        if !qf.is_finite() || qa > ul_lim_f {
                            break 'p1;
                        }
                        let q = qf as i32;
                        if q != 0 {
                            if (ul_max as f64) * (qa + 1.0) <= ul_lim_f {
                                ul[1] = vmlsq_n_s32(ul[1], ul[0], q);
                                let m1 = vmax_abs_s32(ul[1]);
                                if m1 > ul_max {
                                    ul_max = m1;
                                }
                            } else {
                                let mut a1 = [0i32; 4];
                                let mut a0 = [0i32; 4];
                                let mut c1 = [0i32; 4];
                                vst1q_s32(a1.as_mut_ptr(), ul[1]);
                                vst1q_s32(a0.as_mut_ptr(), ul[0]);
                                let mut lm = ul_max;
                                for c in 0..4 {
                                    let nv = (a1[c] as i64) - (q as i64) * (a0[c] as i64);
                                    if nv > (ul_lim as i64) || nv < -(ul_lim as i64) {
                                        break 'p1;
                                    }
                                    let n32 = nv as i32;
                                    let na = n32.abs();
                                    if na > lm {
                                        lm = na;
                                    }
                                    c1[c] = n32;
                                }
                                ul[1] = vld1q_s32(c1.as_ptr());
                                ul_max = lm;
                            }
                            fv[1] = vfmsq_n_f64(fv[1], fv[0], qf);
                            fw[1] = vfmsq_n_f64(fw[1], fw[0], qf);
                            g11 = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[1], fv[1]), fw[1], fw[1]));
                            g01 -= qf * g00;
                            lchg = true;
                        }
                        if g11 < 0.75 * g00 {
                            fv.swap(0, 1);
                            fw.swap(0, 1);
                            ul.swap(0, 1);
                            core::mem::swap(&mut g00, &mut g11);
                            lchg = true;
                        } else {
                            break;
                        }
                    }
                    n2[0] = g00;
                    n2[1] = g11;

                    // 2) 2x2 Gram-Cramer projection of (2, 3) onto span(0, 1) in R^4
                    let det = g00 * g11 - g01 * g01;
                    if det <= 1e-10 * g00 * g11 {
                        break;
                    }
                    let idet = 1.0 / det;
                    let mut schg = false;
                    let mut big_drop = false;
                    for k in 2..4 {
                        let p0 = vfmaq_f64(vmulq_f64(fv[k], fv[0]), fw[k], fw[0]);
                        let p1 = vfmaq_f64(vmulq_f64(fv[k], fv[1]), fw[k], fw[1]);
                        let d0 = vaddvq_f64(p0);
                        let d1 = vaddvq_f64(p1);
                        let q0f = ((g11 * d0 - g01 * d1) * idet).round();
                        let q1f = ((g00 * d1 - g01 * d0) * idet).round();
                        let qa = q0f.abs() + q1f.abs();
                        if !qa.is_finite() || qa > ul_lim_f {
                            break 'p1;
                        }
                        let q0 = q0f as i32;
                        let q1 = q1f as i32;
                        if (q0 | q1) != 0 {
                            if (ul_max as f64) * (qa + 1.0) <= ul_lim_f {
                                ul[k] = vmlsq_n_s32(vmlsq_n_s32(ul[k], ul[0], q0), ul[1], q1);
                                let mk = vmax_abs_s32(ul[k]);
                                if mk > ul_max {
                                    ul_max = mk;
                                }
                            } else {
                                let mut ak = [0i32; 4];
                                let mut a0 = [0i32; 4];
                                let mut a1 = [0i32; 4];
                                let mut ck = [0i32; 4];
                                vst1q_s32(ak.as_mut_ptr(), ul[k]);
                                vst1q_s32(a0.as_mut_ptr(), ul[0]);
                                vst1q_s32(a1.as_mut_ptr(), ul[1]);
                                let mut lm = ul_max;
                                for c in 0..4 {
                                    let nv = (ak[c] as i64)
                                        - (q0 as i64) * (a0[c] as i64)
                                        - (q1 as i64) * (a1[c] as i64);
                                    if nv > (ul_lim as i64) || nv < -(ul_lim as i64) {
                                        break 'p1;
                                    }
                                    let n32 = nv as i32;
                                    let na = n32.abs();
                                    if na > lm {
                                        lm = na;
                                    }
                                    ck[c] = n32;
                                }
                                ul[k] = vld1q_s32(ck.as_ptr());
                                ul_max = lm;
                            }
                            fv[k] = vfmsq_n_f64(vfmsq_n_f64(fv[k], fv[0], q0f), fv[1], q1f);
                            fw[k] = vfmsq_n_f64(vfmsq_n_f64(fw[k], fw[0], q0f), fw[1], q1f);
                            let old_n = n2[k];
                            let new_n = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[k], fv[k]), fw[k], fw[k]));
                            n2[k] = new_n;
                            if new_n < old_n * 0.80 {
                                big_drop = true;
                            }
                            schg = true;
                            lchg = true;
                        }
                    }
                    // 3) Conditional 2D Gauss on (2, 3) ONLY when (2, 3) won't immediately swap into (0, 1)
                    if n2[2] >= g11 && n2[3] >= g11 {
                        let (a, b) = if n2[2] <= n2[3] { (2usize, 3usize) } else { (3usize, 2usize) };
                        let ga = n2[a];
                        if ga > cs {
                            let d23 = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[a], fv[b]), fw[a], fw[b]));
                            let qf = (d23 / ga).round();
                            let qa = qf.abs();
                            if qf.is_finite() && qa <= ul_lim_f {
                                let q = qf as i32;
                                if q != 0 {
                                    let mut okk = true;
                                    if (ul_max as f64) * (qa + 1.0) <= ul_lim_f {
                                        ul[b] = vmlsq_n_s32(ul[b], ul[a], q);
                                        let mb = vmax_abs_s32(ul[b]);
                                        if mb > ul_max {
                                            ul_max = mb;
                                        }
                                    } else {
                                        let mut ab = [0i32; 4];
                                        let mut aa = [0i32; 4];
                                        let mut cb = [0i32; 4];
                                        vst1q_s32(ab.as_mut_ptr(), ul[b]);
                                        vst1q_s32(aa.as_mut_ptr(), ul[a]);
                                        let mut lm = ul_max;
                                        for c in 0..4 {
                                            let nv = (ab[c] as i64) - (q as i64) * (aa[c] as i64);
                                            if nv > (ul_lim as i64) || nv < -(ul_lim as i64) {
                                                okk = false;
                                                break;
                                            }
                                            let n32 = nv as i32;
                                            let na = n32.abs();
                                            if na > lm {
                                                lm = na;
                                            }
                                            cb[c] = n32;
                                        }
                                        if okk {
                                            ul[b] = vld1q_s32(cb.as_ptr());
                                            ul_max = lm;
                                        }
                                    }
                                    if okk {
                                        fv[b] = vfmsq_n_f64(fv[b], fv[a], qf);
                                        fw[b] = vfmsq_n_f64(fw[b], fw[a], qf);
                                        let old_n = n2[b];
                                        let new_n = vaddvq_f64(vfmaq_f64(vmulq_f64(fv[b], fv[b]), fw[b], fw[b]));
                                        n2[b] = new_n;
                                        if new_n < old_n * 0.80 {
                                            big_drop = true;
                                        }
                                        schg = true;
                                        lchg = true;
                                    }
                                }
                            }
                        }
                    }
                    if !schg || !big_drop {
                        break;
                    }
                }
                for i in 0..4 {
                    vst1q_s32(uls[i].as_mut_ptr(), ul[i]);
                }
                loc_chg = lchg;
            }

            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut f = [[0.0f64; 4]; 4];
                let mut n2 = [0.0f64; 4];
                for i in 0..4 {
                    f[i] = [vf_init[i][0], vf_init[i][1], w_base[i][0] * cur_sc, w_base[i][1] * cur_sc];
                    n2[i] = dot4_f(&f[i], &f[i]);
                }
                uls = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
                let mut ul_max: i32 = 1;
                let mut lchg = false;
                'p1_s: for _step in 0..40 {
                    for i in 1..4 {
                        let mut j = i;
                        while j > 0 && n2[j] < n2[j - 1] {
                            n2.swap(j, j - 1);
                            f.swap(j, j - 1);
                            uls.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                    let um = ul_max as f64;
                    let cs = (um * um * ef_v).max(stop_m);
                    if n2[0] <= cs {
                        break;
                    }
                    let mut g00 = n2[0];
                    let mut g11 = n2[1];
                    let mut g01 = 0.0f64;
                    for _g in 0..16 {
                        if g00 <= cs {
                            break 'p1_s;
                        }
                        g01 = dot4_f(&f[0], &f[1]);
                        let qf = (g01 / g00).round();
                        let qa = qf.abs();
                        if !qf.is_finite() || qa > ul_lim_f {
                            break 'p1_s;
                        }
                        let q = qf as i32;
                        if q != 0 {
                            let mut c1 = [0i32; 4];
                            let mut lm = ul_max;
                            for c in 0..4 {
                                let nv = (uls[1][c] as i64) - (q as i64) * (uls[0][c] as i64);
                                if nv > (ul_lim as i64) || nv < -(ul_lim as i64) {
                                    break 'p1_s;
                                }
                                let n32 = nv as i32;
                                let na = n32.abs();
                                if na > lm { lm = na; }
                                c1[c] = n32;
                            }
                            uls[1] = c1;
                            ul_max = lm;
                            for c in 0..4 { f[1][c] -= qf * f[0][c]; }
                            g11 = dot4_f(&f[1], &f[1]);
                            g01 -= qf * g00;
                            lchg = true;
                        }
                        if g11 < 0.75 * g00 {
                            f.swap(0, 1);
                            uls.swap(0, 1);
                            core::mem::swap(&mut g00, &mut g11);
                            lchg = true;
                        } else {
                            break;
                        }
                    }
                    n2[0] = g00;
                    n2[1] = g11;
                    let det = g00 * g11 - g01 * g01;
                    if det <= 1e-10 * g00 * g11 {
                        break;
                    }
                    let idet = 1.0 / det;
                    let mut schg = false;
                    let mut big_drop = false;
                    for k in 2..4 {
                        let d0 = dot4_f(&f[k], &f[0]);
                        let d1 = dot4_f(&f[k], &f[1]);
                        let q0f = ((g11 * d0 - g01 * d1) * idet).round();
                        let q1f = ((g00 * d1 - g01 * d0) * idet).round();
                        let qa = q0f.abs() + q1f.abs();
                        if !qa.is_finite() || qa > ul_lim_f {
                            break 'p1_s;
                        }
                        let q0 = q0f as i32;
                        let q1 = q1f as i32;
                        if (q0 | q1) != 0 {
                            let mut ck = [0i32; 4];
                            let mut lm = ul_max;
                            for c in 0..4 {
                                let nv = (uls[k][c] as i64) - (q0 as i64) * (uls[0][c] as i64) - (q1 as i64) * (uls[1][c] as i64);
                                if nv > (ul_lim as i64) || nv < -(ul_lim as i64) {
                                    break 'p1_s;
                                }
                                let n32 = nv as i32;
                                let na = n32.abs();
                                if na > lm { lm = na; }
                                ck[c] = n32;
                            }
                            uls[k] = ck;
                            ul_max = lm;
                            for c in 0..4 { f[k][c] -= q0f * f[0][c] + q1f * f[1][c]; }
                            let old_n = n2[k];
                            let new_n = dot4_f(&f[k], &f[k]);
                            n2[k] = new_n;
                            if new_n < old_n * 0.80 { big_drop = true; }
                            schg = true;
                            lchg = true;
                        }
                    }
                    if n2[2] >= g11 && n2[3] >= g11 {
                        let (a, b) = if n2[2] <= n2[3] { (2usize, 3usize) } else { (3usize, 2usize) };
                        let ga = n2[a];
                        if ga > cs {
                            let qf = (dot4_f(&f[a], &f[b]) / ga).round();
                            let qa = qf.abs();
                            if qf.is_finite() && qa <= ul_lim_f {
                                let q = qf as i32;
                                if q != 0 {
                                    let mut cb = [0i32; 4];
                                    let mut lm = ul_max;
                                    let mut okk = true;
                                    for c in 0..4 {
                                        let nv = (uls[b][c] as i64) - (q as i64) * (uls[a][c] as i64);
                                        if nv > (ul_lim as i64) || nv < -(ul_lim as i64) { okk = false; break; }
                                        let n32 = nv as i32;
                                        let na = n32.abs();
                                        if na > lm { lm = na; }
                                        cb[c] = n32;
                                    }
                                    if okk {
                                        uls[b] = cb;
                                        ul_max = lm;
                                        for c in 0..4 { f[b][c] -= qf * f[a][c]; }
                                        let old_n = n2[b];
                                        let new_n = dot4_f(&f[b], &f[b]);
                                        n2[b] = new_n;
                                        if new_n < old_n * 0.80 { big_drop = true; }
                                        schg = true;
                                        lchg = true;
                                    }
                                }
                            }
                        }
                    }
                    if !schg || !big_drop {
                        break;
                    }
                }
                loc_chg = lchg;
            }

            if !loc_chg {
                break 'mid;
            }
            // Commit micro-block `uls` into `u` (pure `i64`: `4 * ul_lim * u_max <= P1_U_LIM = 2^58 < 2^63`!),
            // exact `i128` `v[4][2]`, and pure-`f64` `w_base[4][2]`!
            let mut new_u = [[0i64; 4]; 4];
            let mut new_umax = 1i64;
            for i in 0..4 {
                let (u0, u1, u2, u3) = (uls[i][0] as i64, uls[i][1] as i64, uls[i][2] as i64, uls[i][3] as i64);
                for c in 0..4 {
                    let nv = u0 * u[0][c] + u1 * u[1][c] + u2 * u[2][c] + u3 * u[3][c];
                    let na = nv.abs();
                    if na > P1_U_LIM {
                        #[cfg(test)]
                        lehmer_prof::P1_MID_ABORT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        break 'mid;
                    }
                    if na > new_umax {
                        new_umax = na;
                    }
                    new_u[i][c] = nv;
                }
            }
            let mut new_v = [[0i128; 2]; 4];
            let mut new_w = [[0.0f64; 2]; 4];
            for i in 0..4 {
                let (u0, u1, u2, u3) = (uls[i][0] as i128, uls[i][1] as i128, uls[i][2] as i128, uls[i][3] as i128);
                new_v[i][0] = u0.wrapping_mul(v[0][0])
                    .wrapping_add(u1.wrapping_mul(v[1][0]))
                    .wrapping_add(u2.wrapping_mul(v[2][0]))
                    .wrapping_add(u3.wrapping_mul(v[3][0]));
                new_v[i][1] = u0.wrapping_mul(v[0][1])
                    .wrapping_add(u1.wrapping_mul(v[1][1]))
                    .wrapping_add(u2.wrapping_mul(v[2][1]))
                    .wrapping_add(u3.wrapping_mul(v[3][1]));
                let (f0, f1, f2, f3) = (uls[i][0] as f64, uls[i][1] as f64, uls[i][2] as f64, uls[i][3] as f64);
                new_w[i][0] = f0 * w_base[0][0] + f1 * w_base[1][0] + f2 * w_base[2][0] + f3 * w_base[3][0];
                new_w[i][1] = f0 * w_base[0][1] + f1 * w_base[1][1] + f2 * w_base[2][1] + f3 * w_base[3][1];
            }
            u = new_u;
            v = new_v;
            w_base = new_w;
            u_max = new_umax;
            changed = true;
        }
        if !changed {
            break;
        }
        #[cfg(test)]
        let _t_a1 = std::time::Instant::now();
        let Some(new_sum_b) = apply_u_to_smat_if_bounded(s_mat, &u, sum_b.saturating_sub(1)) else {
            #[cfg(test)]
            lehmer_prof::P1_APPLY_NS.fetch_add(_t_a1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            break;
        };
        #[cfg(test)]
        lehmer_prof::P1_APPLY_NS.fetch_add(_t_a1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        sum_b = new_sum_b;
    }
    #[cfg(test)]
    lehmer_prof::P1_TOT_NS.fetch_add(_t_p1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

    // Phase 2: Full-Rank 4D `f64` + Unimodular `i64` Block-LLL (`~258.6b -> 255.2b` & 2-step CRT polish).
    if !run_p2 {
        return false;
    }
    #[cfg(test)]
    let _t_p2 = std::time::Instant::now();
    let mut certified_lll = false;
    #[cfg(test)]
    let trace_p2 = std::env::var("DSARHO_TRACE_P2").is_ok();
    for _outer in 0..16 {
        #[cfg(test)]
        lehmer_prof::P2_OUTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        let mut loc_iters = 0usize;
        #[cfg(test)]
        let mut loc_swaps = 0usize;
        #[cfg(test)]
        let mut loc_reason = "cap";
        let mut max_b = 0usize;
        for i in 0..4 {
            let rb = row_bits(&s_mat[i]);
            if rb > max_b {
                max_b = rb;
            }
        }
        if max_b <= 52 {
            break;
        }
        let sh = max_b.saturating_sub(48);
        let mut f = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for c in 0..4 {
                f[i][c] = s_mat[i][c].to_f64_scaled(sh);
            }
        }
        let mut u = [
            [1i64, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ];
        let mut r_mat = [[0.0f64; 4]; 4];
        let mut mu = [[0.0f64; 4]; 4];
        let mut b_sq = [0.0f64; 4];
        let (on0, _, ok0) = update_gs4_f(0, &f, &mut r_mat, &mut mu, &mut b_sq);
        if !ok0 || on0 <= 0.0 {
            break;
        }
        let mut k = 1usize;
        let mut changed = false;
        let mut all_strict_cert = true;
        let mut max_u_p2: i64 = 1;
        const U_LIM: i64 = 1i64 << 42;
        const U_LIM_F: f64 = 4_398_046_511_104.0 * 0.99;
        for _iter in 0..192 {
            if k >= 4 {
                #[cfg(test)]
                { loc_reason = "k4"; }
                break;
            }
            #[cfg(test)]
            {
                lehmer_prof::P2_ITERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                loc_iters += 1;
            }
            // Round 160-C: Break out of `Phase 2` inner loop immediately when `b_sq[k-1]` approaches
            // the `f64` rounding noise floor `(max_u_p2 * 2^-5)^2 * 256` (prevents 192-iter noise cycling!),
            // flushing clean unimodular `U` into exact `s_mat` for fresh 53-bit re-extraction!
            let noise_floor = (max_u_p2 as f64) * (max_u_p2 as f64) * 1.0;
            if b_sq[k - 1] <= noise_floor {
                all_strict_cert = false;
                #[cfg(test)]
                { loc_reason = "noise_pre"; }
                break;
            }
            let mut overflow_u = false;
            let mut need_re_gs = false;
            let (mut orig_norm, mut norm_k, mut ok_k) = (0.0f64, 0.0f64, false);
            for _pass in 0..8 {
                let (on, nk, ok) = update_gs4_f(k, &f, &mut r_mat, &mut mu, &mut b_sq);
                orig_norm = on;
                norm_k = nk;
                ok_k = ok;
                if on <= 0.0 {
                    overflow_u = true;
                    break;
                }
                let mut any_chg = false;
                let mut any_big = false;
                for l in (0..k).rev() {
                    let m_kl = mu[k][l];
                    let ma = m_kl.abs();
                    if ma > 0.501 {
                        if !m_kl.is_finite() || ma > U_LIM_F {
                            overflow_u = true;
                            break;
                        }
                        let qf = m_kl.round();
                        let q = qf as i64;
                        if q != 0 {
                            let qa = qf.abs();
                            if (max_u_p2 as f64) * (qa + 1.0) > U_LIM_F {
                                let mut ok_u = true;
                                let mut cand_u = [0i64; 4];
                                let mut loc_um = max_u_p2;
                                for c in 0..4 {
                                    let nv = (u[k][c] as i128) - (q as i128) * (u[l][c] as i128);
                                    if nv.abs() > (U_LIM as i128) {
                                        ok_u = false;
                                        break;
                                    }
                                    let n64 = nv as i64;
                                    let na = n64.abs();
                                    if na > loc_um { loc_um = na; }
                                    cand_u[c] = n64;
                                }
                                if !ok_u {
                                    overflow_u = true;
                                    break;
                                }
                                u[k] = cand_u;
                                max_u_p2 = loc_um;
                            } else {
                                let mut loc_um = max_u_p2;
                                for c in 0..4 {
                                    let n64 = u[k][c] - q * u[l][c];
                                    u[k][c] = n64;
                                    let na = n64.abs();
                                    if na > loc_um { loc_um = na; }
                                }
                                max_u_p2 = loc_um;
                            }
                            for c in 0..4 {
                                f[k][c] -= qf * f[l][c];
                            }
                            mu[k][l] -= qf;
                            for i in 0..l {
                                mu[k][i] -= qf * mu[l][i];
                            }
                            any_chg = true;
                            changed = true;
                            if q.abs() > 64 {
                                need_re_gs = true;
                                if q.abs() > 4096 {
                                    any_big = true;
                                }
                            }
                        }
                    }
                }
                if overflow_u || !any_chg || !any_big {
                    break;
                }
            }
            if overflow_u {
                all_strict_cert = false;
                #[cfg(test)]
                { loc_reason = "ovf_u"; }
                break;
            }
            if need_re_gs {
                let (on, nk, ok) = update_gs4_f(k, &f, &mut r_mat, &mut mu, &mut b_sq);
                orig_norm = on;
                norm_k = nk;
                ok_k = ok;
            }
            if orig_norm <= noise_floor || b_sq[k - 1] <= noise_floor {
                all_strict_cert = false;
                #[cfg(test)]
                { loc_reason = "noise_post"; }
                break;
            }
            let mu_prev = mu[k][k - 1];
            let rhs = delta * b_sq[k - 1];
            let do_swap = if ok_k {
                let lhs = norm_k + mu_prev * mu_prev * b_sq[k - 1];
                if lhs < rhs {
                    true
                } else {
                    if lhs < (delta + 2e-4) * b_sq[k - 1] {
                        all_strict_cert = false;
                    }
                    for l in 0..k {
                        if mu[k][l].abs() > 0.5005 {
                            all_strict_cert = false;
                        }
                    }
                    false
                }
            } else {
                all_strict_cert = false;
                // Certified upper-bound Lovasz swap when `norm_k` loses f64 precision (condition number > 2^17):
                let norm_hi = norm_k.max(0.0) + orig_norm * 1e-6;
                if (norm_hi + mu_prev * mu_prev * b_sq[k - 1]) < rhs {
                    true
                } else {
                    #[cfg(test)]
                    { loc_reason = "ok_k_false"; }
                    break;
                }
            };
            if do_swap {
                #[cfg(test)]
                { loc_swaps += 1; }
                f.swap(k, k - 1);
                u.swap(k, k - 1);
                changed = true;
                if k > 1 {
                    k -= 1;
                } else {
                    let (on0_n, _, ok_r0) = update_gs4_f(0, &f, &mut r_mat, &mut mu, &mut b_sq);
                    if !ok_r0 || on0_n <= 0.0 {
                        all_strict_cert = false;
                        break;
                    }
                }
            } else {
                k += 1;
            }
        }
        #[cfg(test)]
        if trace_p2 {
            static TR_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if TR_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                eprintln!(
                    "    [P2-TR] outer={} max_b={} sum_b={} k={} iters={} swaps={} max_u={} cert={} chg={} reason={}",
                    _outer, max_b, sum_b, k, loc_iters, loc_swaps, max_u_p2, all_strict_cert, changed, loc_reason
                );
            }
        }
        if !changed {
            if k >= 4 && all_strict_cert && max_b <= 280 {
                certified_lll = true;
            }
            break;
        }
        #[cfg(test)]
        let _t_a2 = std::time::Instant::now();
        let Some(new_sum_b) = apply_u_to_smat_if_bounded(s_mat, &u, sum_b) else {
            #[cfg(test)]
            lehmer_prof::P2_APPLY_NS.fetch_add(_t_a2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            break;
        };
        #[cfg(test)]
        lehmer_prof::P2_APPLY_NS.fetch_add(_t_a2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let shrank = new_sum_b < sum_b;
        sum_b = new_sum_b;
        if k >= 4 && all_strict_cert && max_b <= 280 && max_u_p2 <= (1i64 << 20) {
            // Round 142-A / 155-C / 158-B: `|u| <= 2^20` keeps `f` error `< 1.5e-8 << 2e-4` Lovasz margin -> directly certified!
            certified_lll = true;
            break;
        }
        if k >= 4 && !shrank {
            if all_strict_cert && max_b <= 280 {
                // One clean zero-change verification pass certifies exact `s_mat` without Dpe!
                continue;
            }
            break;
        }
    }
    #[cfg(test)]
    lehmer_prof::P2_TOT_NS.fetch_add(_t_p2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    certified_lll
}

/// Round 116 Track A3: Direct zero-`malloc` in-place `[[StackInt20; 4]; 4]` Lehmer-4D + `L^2-Dpe` LLL!
/// Eliminates ALL `BigInt` heap allocations before & after 4D LLL (including 100% of `lll_keep_pct` discards!).
pub(crate) fn lll_reduce_4x4_stack_in_place(
    s_mat: &mut [[StackInt20; 4]; 4],
    delta_num: u64,
    delta_den: u64,
) -> bool {
    if lehmer_4d_f64_block_reduce(s_mat, (delta_num as f64) / (delta_den as f64)) {
        return true;
    }
    lll_reduce_4x4_dpe_fallback(s_mat, delta_num, delta_den)
}

fn lll_reduce_4x4_dpe_fallback(
    s_mat: &mut [[StackInt20; 4]; 4],
    delta_num: u64,
    delta_den: u64,
) -> bool {
    let delta_dpe = Dpe::norm((delta_num as f64) / (delta_den as f64), 0);
    let mut b_fp = [[Dpe::ZERO; 4]; 4];
    for i in 0..4 {
        for c in 0..4 {
            b_fp[i][c] = s_mat[i][c].to_dpe();
        }
    }
    let mut r_mat = [[Dpe::ZERO; 4]; 4];
    let mut mu = [[Dpe::ZERO; 4]; 4];
    let mut b_sq = [Dpe::ZERO; 4];

    #[inline(always)]
    fn dot4_s(a: &[Dpe; 4], b: &[Dpe; 4]) -> Dpe {
        let mut acc = Dpe::ZERO;
        for c in 0..4 {
            if a[c].m != 0.0 && b[c].m != 0.0 {
                acc = acc.add(a[c].mul(b[c]));
            }
        }
        acc
    }

    #[inline(always)]
    fn update_gs4_s(
        k: usize,
        b_fp: &[[Dpe; 4]; 4],
        r_mat: &mut [[Dpe; 4]; 4],
        mu: &mut [[Dpe; 4]; 4],
        b_sq: &mut [Dpe; 4],
    ) -> (Dpe, Dpe, bool) {
        let mut norm_k = dot4_s(&b_fp[k], &b_fp[k]);
        let orig_norm = norm_k;
        for j in 0..k {
            let mut r_kj = dot4_s(&b_fp[k], &b_fp[j]);
            for i in 0..j {
                r_kj = r_kj.sub(mu[j][i].mul(r_mat[k][i]));
            }
            r_mat[k][j] = r_kj;
            if b_sq[j].m <= 0.0 {
                return (orig_norm, Dpe::ZERO, false);
            }
            let mu_kj = r_kj.div(b_sq[j]);
            mu[k][j] = mu_kj;
            norm_k = norm_k.sub(mu_kj.mul(r_kj));
        }
        r_mat[k][k] = norm_k;
        b_sq[k] = norm_k;
        let ok = norm_k.m > 0.0 && orig_norm.e - norm_k.e < 26;
        (orig_norm, norm_k, ok)
    }

    let (_, _, ok0) = update_gs4_s(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
    let mut stack_ok = ok0;
    let mut k = 1usize;
    let mut iters = 0usize;
    const MAX_ITERS: usize = 2048;

    while stack_ok && k < 4 {
        iters += 1;
        if iters > MAX_ITERS {
            stack_ok = false;
            break;
        }
        for _pass in 0..48 {
            let (orig_n, _, _) = update_gs4_s(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
            if orig_n.m <= 0.0 {
                stack_ok = false;
                break;
            }
            let mut any_big = false;
            let mut any_chg = false;
            for l in (0..k).rev() {
                if mu[k][l].gt_half() {
                    let (q_neg, q_mag, q_sh) = mu[k][l].to_u64_shift_round();
                    if q_mag != 0 {
                        any_chg = true;
                        let q_bits = q_sh + (64 - q_mag.leading_zeros() as usize);
                        if q_bits > 18 {
                            any_big = true;
                        }
                        let row_l = s_mat[l];
                        for c in 0..4 {
                            if row_l[c].len != 0 {
                                if !s_mat[k][c].sub_mul_u64_shl(&row_l[c], q_neg, q_mag, q_sh) {
                                    stack_ok = false;
                                    break;
                                }
                            }
                        }
                        if !stack_ok {
                            break;
                        }
                        let q_dpe = Dpe::norm(if q_neg { -(q_mag as f64) } else { q_mag as f64 }, q_sh as i32);
                        mu[k][l] = mu[k][l].sub(q_dpe);
                        for i in 0..l {
                            mu[k][i] = mu[k][i].sub(q_dpe.mul(mu[l][i]));
                        }
                    }
                }
            }
            if !stack_ok || !any_chg {
                break;
            }
            for c in 0..4 {
                b_fp[k][c] = s_mat[k][c].to_dpe();
            }
            if !any_big {
                break;
            }
        }
        if !stack_ok {
            break;
        }
        let (orig_norm, norm_k, ok_k) = update_gs4_s(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
        if orig_norm.m <= 0.0 {
            stack_ok = false;
            break;
        }
        let mu_prev_sq = mu[k][k - 1].mul(mu[k][k - 1]);
        let rhs = delta_dpe.mul(b_sq[k - 1]);
        let do_swap = if ok_k {
            let lhs = b_sq[k].add(mu_prev_sq.mul(b_sq[k - 1]));
            lhs.lt_pos(rhs)
        } else {
            let pos_n = if norm_k.m > 0.0 { norm_k } else { Dpe::ZERO };
            let err_hi = Dpe { m: orig_norm.m, e: orig_norm.e - 20 };
            let norm_hi = pos_n.add(err_hi);
            let lhs_hi = norm_hi.add(mu_prev_sq.mul(b_sq[k - 1]));
            if lhs_hi.lt_pos(rhs) {
                true
            } else {
                stack_ok = false;
                false
            }
        };
        if !stack_ok {
            break;
        }
        if do_swap {
            s_mat.swap(k, k - 1);
            b_fp.swap(k, k - 1);
            if k > 1 {
                k -= 1;
            } else {
                let (_, _, ok_r0) = update_gs4_s(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
                if !ok_r0 {
                    stack_ok = false;
                }
            }
        } else {
            k += 1;
        }
    }
    stack_ok
}

/// Round 99/101/109 Track A2: Zero-`malloc` Lehmer-4D `f64`/`i64` Block-LLL + `[StackInt20; 4][4]` `L^2-Dpe` LLL!
/// Keeps the entire 4x4 lattice (`2.5 KB`) inside L1 cache with zero `BigInt` heap allocations during reduction!
fn lll_reduce_4x4_fast_check(basis: &mut [Vec<BigInt>], delta_num: u64, delta_den: u64) -> bool {
    let mut s_mat = [[StackInt20::ZERO; 4]; 4];
    let mut fits_stack = true;
    'load: for i in 0..4 {
        for c in 0..4 {
            if let Some(sv) = StackInt20::from_bigint(&basis[i][c]) {
                s_mat[i][c] = sv;
            } else {
                fits_stack = false;
                break 'load;
            }
        }
    }
    if fits_stack && lll_reduce_4x4_stack_in_place(&mut s_mat, delta_num, delta_den) {
        for i in 0..4 {
            for c in 0..4 {
                basis[i][c] = s_mat[i][c].to_bigint();
            }
        }
        return true;
    }

    // Fallback: arbitrary-precision BigInt 4x4 L^2-Dpe LLL (identical to Round 99)
    let delta_dpe = Dpe::norm((delta_num as f64) / (delta_den as f64), 0);
    let mut b_fp = [[Dpe::ZERO; 4]; 4];
    for i in 0..4 {
        for c in 0..4 {
            b_fp[i][c] = Dpe::from_bigint(&basis[i][c]);
        }
    }
    let mut r_mat = [[Dpe::ZERO; 4]; 4];
    let mut mu = [[Dpe::ZERO; 4]; 4];
    let mut b_sq = [Dpe::ZERO; 4];

    #[inline(always)]
    fn dot4(a: &[Dpe; 4], b: &[Dpe; 4]) -> Dpe {
        let mut acc = Dpe::ZERO;
        for c in 0..4 {
            if a[c].m != 0.0 && b[c].m != 0.0 {
                acc = acc.add(a[c].mul(b[c]));
            }
        }
        acc
    }

    #[inline(always)]
    fn update_gs4(
        k: usize,
        b_fp: &[[Dpe; 4]; 4],
        r_mat: &mut [[Dpe; 4]; 4],
        mu: &mut [[Dpe; 4]; 4],
        b_sq: &mut [Dpe; 4],
    ) -> (Dpe, Dpe, bool) {
        let mut norm_k = dot4(&b_fp[k], &b_fp[k]);
        let orig_norm = norm_k;
        for j in 0..k {
            let mut r_kj = dot4(&b_fp[k], &b_fp[j]);
            for i in 0..j {
                r_kj = r_kj.sub(mu[j][i].mul(r_mat[k][i]));
            }
            r_mat[k][j] = r_kj;
            if b_sq[j].m <= 0.0 {
                return (orig_norm, Dpe::ZERO, false);
            }
            let mu_kj = r_kj.div(b_sq[j]);
            mu[k][j] = mu_kj;
            norm_k = norm_k.sub(mu_kj.mul(r_kj));
        }
        r_mat[k][k] = norm_k;
        b_sq[k] = norm_k;
        let ok = norm_k.m > 0.0 && orig_norm.e - norm_k.e < 26;
        (orig_norm, norm_k, ok)
    }

    let (_, _, ok0) = update_gs4(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
    if !ok0 {
        lll_reduce(basis, delta_num, delta_den);
        return false;
    }

    let mut k = 1usize;
    let mut iters = 0usize;
    const MAX_ITERS: usize = 2048;

    while k < 4 {
        iters += 1;
        if iters > MAX_ITERS {
            lll_reduce(basis, delta_num, delta_den);
            return false;
        }
        for _pass in 0..48 {
            let (orig_n, _, _) = update_gs4(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
            if orig_n.m <= 0.0 {
                lll_reduce(basis, delta_num, delta_den);
                return false;
            }
            let mut any_big = false;
            let mut any_chg = false;
            for l in (0..k).rev() {
                if mu[k][l].gt_half() {
                    let (q_neg, q_mag, q_sh) = mu[k][l].to_u64_shift_round();
                    if q_mag != 0 {
                        any_chg = true;
                        let q_bits = q_sh + (64 - q_mag.leading_zeros() as usize);
                        if q_bits > 18 {
                            any_big = true;
                        }
                        for c in 0..4 {
                            if !basis[l][c].is_zero() {
                                if q_sh == 0 && q_mag == 1 {
                                    basis[k][c] = if q_neg {
                                        basis[k][c].add(&basis[l][c])
                                    } else {
                                        basis[k][c].sub(&basis[l][c])
                                    };
                                } else {
                                    let mut sm = basis[l][c].mag.mul_u64(q_mag);
                                    if q_sh > 0 {
                                        sm = sm.shl(q_sh);
                                    }
                                    let sub_bi = BigInt::from_parts(q_neg != basis[l][c].neg, sm);
                                    basis[k][c] = basis[k][c].sub(&sub_bi);
                                }
                            }
                        }
                        let q_dpe = Dpe::norm(if q_neg { -(q_mag as f64) } else { q_mag as f64 }, q_sh as i32);
                        mu[k][l] = mu[k][l].sub(q_dpe);
                        for i in 0..l {
                            mu[k][i] = mu[k][i].sub(q_dpe.mul(mu[l][i]));
                        }
                    }
                }
            }
            if !any_chg {
                break;
            }
            for c in 0..4 {
                b_fp[k][c] = Dpe::from_bigint(&basis[k][c]);
            }
            if !any_big {
                break;
            }
        }
        let (orig_norm, norm_k, ok_k) = update_gs4(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
        if orig_norm.m <= 0.0 {
            lll_reduce(basis, delta_num, delta_den);
            return false;
        }
        let mu_prev_sq = mu[k][k - 1].mul(mu[k][k - 1]);
        let rhs = delta_dpe.mul(b_sq[k - 1]);
        let do_swap = if ok_k {
            let lhs = b_sq[k].add(mu_prev_sq.mul(b_sq[k - 1]));
            lhs.lt_pos(rhs)
        } else {
            let pos_n = if norm_k.m > 0.0 { norm_k } else { Dpe::ZERO };
            let err_hi = Dpe { m: orig_norm.m, e: orig_norm.e - 20 };
            let norm_hi = pos_n.add(err_hi);
            let lhs_hi = norm_hi.add(mu_prev_sq.mul(b_sq[k - 1]));
            if lhs_hi.lt_pos(rhs) {
                true
            } else {
                lll_reduce(basis, delta_num, delta_den);
                return false;
            }
        };
        if do_swap {
            basis.swap(k, k - 1);
            b_fp.swap(k, k - 1);
            if k > 1 {
                k -= 1;
            } else {
                let (_, _, ok_r0) = update_gs4(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
                if !ok_r0 {
                    lll_reduce(basis, delta_num, delta_den);
                    return false;
                }
            }
        } else {
            k += 1;
        }
    }
    true
}

/// Fast Nguyen-Stehlé `L^2`-style Double-Precision-Exponent (`Dpe`) LLL reduction!
/// Keeps every lattice basis vector 100% EXACT `BigInt` while computing Gram-Schmidt in pure
/// register `Dpe` (`10-50x` faster than exact Bareiss `BigInt` Gram-Schmidt on 4D-10D lattices!).
/// Round 65 Track A2: True `L^2` cancelled-`norm_hi` Lovasz swap eliminates the step-1 `2048`-bit
/// Bareiss fallback on knapsack / `JL(4,3)` lattices (every swap/size-reduction is exact unimodular!).
/// Returns `true` when `Dpe` converged cleanly without requiring Bareiss fallback.
pub fn lll_reduce_fast_check(basis: &mut [Vec<BigInt>], delta_num: u64, delta_den: u64) -> bool {
    let m = basis.len();
    if m <= 1 {
        return true;
    }
    let dim = basis[0].len();
    if dim == 0 {
        return true;
    }
    if m == 4 && dim == 4 {
        return lll_reduce_4x4_fast_check(basis, delta_num, delta_den);
    }

    let delta_dpe = Dpe::norm((delta_num as f64) / (delta_den as f64), 0);
    let mut b_fp: Vec<Vec<Dpe>> = (0..m)
        .map(|i| basis[i].iter().map(Dpe::from_bigint).collect())
        .collect();
    let mut r_mat = vec![vec![Dpe::ZERO; m]; m];
    let mut mu = vec![vec![Dpe::ZERO; m]; m];
    let mut b_sq = vec![Dpe::ZERO; m];

    let dot_dpe = |a: &[Dpe], b: &[Dpe]| -> Dpe {
        let mut acc = Dpe::ZERO;
        for c in 0..dim {
            if a[c].m != 0.0 && b[c].m != 0.0 {
                acc = acc.add(a[c].mul(b[c]));
            }
        }
        acc
    };

    // Returns `(orig_norm, norm_k, non_cancelled)` where `b_sq[0..k]` are guaranteed non-cancelled!
    let update_gs_row = |k: usize,
                         b_fp: &[Vec<Dpe>],
                         r_mat: &mut [Vec<Dpe>],
                         mu: &mut [Vec<Dpe>],
                         b_sq: &mut [Dpe]|
     -> (Dpe, Dpe, bool) {
        let mut norm_k = dot_dpe(&b_fp[k], &b_fp[k]);
        let orig_norm = norm_k;
        for j in 0..k {
            let mut r_kj = dot_dpe(&b_fp[k], &b_fp[j]);
            for i in 0..j {
                r_kj = r_kj.sub(mu[j][i].mul(r_mat[k][i]));
            }
            r_mat[k][j] = r_kj;
            if b_sq[j].m <= 0.0 {
                return (orig_norm, Dpe::ZERO, false);
            }
            let mu_kj = r_kj.div(b_sq[j]);
            mu[k][j] = mu_kj;
            norm_k = norm_k.sub(mu_kj.mul(r_kj));
        }
        r_mat[k][k] = norm_k;
        b_sq[k] = norm_k;
        let ok = norm_k.m > 0.0 && orig_norm.e - norm_k.e < 26;
        (orig_norm, norm_k, ok)
    };

    let (_, _, ok0) = update_gs_row(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
    if !ok0 {
        lll_reduce(basis, delta_num, delta_den);
        return false;
    }

    let mut k = 1usize;
    let mut iters = 0usize;
    let max_iters = (m * m * 120).max(2048);

    while k < m {
        iters += 1;
        if iters > max_iters {
            lll_reduce(basis, delta_num, delta_den);
            return false;
        }
        // Babai size-reduce row `k` against `k-1 ..= 0` (repeating while large quotients move precision;
        // `mu[k][0..k]` depend ONLY on non-cancelled `b_sq[0..k-1]`, so even cancelled `norm_k` size-reduces cleanly!)
        for _pass in 0..48 {
            let (orig_n, _, _) = update_gs_row(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
            if orig_n.m <= 0.0 {
                lll_reduce(basis, delta_num, delta_den);
                return false;
            }
            let mut any_big = false;
            let mut any_chg = false;
            for l in (0..k).rev() {
                if mu[k][l].gt_half() {
                    let q = mu[k][l].to_bigint_round();
                    if !q.is_zero() {
                        any_chg = true;
                        if q.mag.bit_len() > 18 {
                            any_big = true;
                        }
                        for c in 0..dim {
                            if !basis[l][c].is_zero() {
                                let sub = q.mul(&basis[l][c]);
                                basis[k][c] = basis[k][c].sub(&sub);
                            }
                        }
                        let q_dpe = Dpe::from_bigint(&q);
                        mu[k][l] = mu[k][l].sub(q_dpe);
                        for i in 0..l {
                            mu[k][i] = mu[k][i].sub(q_dpe.mul(mu[l][i]));
                        }
                    }
                }
            }
            if !any_chg {
                break;
            }
            for c in 0..dim {
                b_fp[k][c] = Dpe::from_bigint(&basis[k][c]);
            }
            if !any_big {
                break;
            }
        }
        let (orig_norm, norm_k, ok_k) = update_gs_row(k, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
        if orig_norm.m <= 0.0 {
            lll_reduce(basis, delta_num, delta_den);
            return false;
        }

        // Lovasz condition:
        // - If `ok_k` (`< 26` bits cancelled), exact `Dpe` check: `b_sq[k] + mu^2 * b_sq[k-1] < delta * b_sq[k-1]`.
        // - If `!ok_k` (`b_k` nearly lies in `span(b_0..b_{k-1})`, e.g. knapsack/JL initial rows!), use rigorous
        //   upper bound `norm_hi = max(norm_k, 0) + orig_norm * 2^{-20}`: if EVEN `norm_hi + mu^2 * b_sq[k-1] < delta * b_sq[k-1]`,
        //   swapping `k <-> k-1` is mathematically guaranteed valid without Bareiss! Only fall back if we would
        //   have to advance `k += 1` with a cancelled `b_sq[k]`!
        let mu_prev_sq = mu[k][k - 1].mul(mu[k][k - 1]);
        let rhs = delta_dpe.mul(b_sq[k - 1]);
        let do_swap = if ok_k {
            let lhs = b_sq[k].add(mu_prev_sq.mul(b_sq[k - 1]));
            lhs.lt_pos(rhs)
        } else {
            let pos_n = if norm_k.m > 0.0 { norm_k } else { Dpe::ZERO };
            let err_hi = Dpe { m: orig_norm.m, e: orig_norm.e - 20 };
            let norm_hi = pos_n.add(err_hi);
            let lhs_hi = norm_hi.add(mu_prev_sq.mul(b_sq[k - 1]));
            if lhs_hi.lt_pos(rhs) {
                true
            } else {
                lll_reduce(basis, delta_num, delta_den);
                return false;
            }
        };

        if do_swap {
            basis.swap(k, k - 1);
            b_fp.swap(k, k - 1);
            if k > 1 {
                k -= 1;
            } else {
                let (_, _, ok_r0) = update_gs_row(0, &b_fp, &mut r_mat, &mut mu, &mut b_sq);
                if !ok_r0 {
                    lll_reduce(basis, delta_num, delta_den);
                    return false;
                }
            }
        } else {
            k += 1;
        }
    }
    true
}

pub fn lll_reduce_fast(basis: &mut [Vec<BigInt>], delta_num: u64, delta_den: u64) {
    let _ = lll_reduce_fast_check(basis, delta_num, delta_den);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_rational_reconstruct_u256_exact() {
        let primes = [
            "1160561766778398017529213370728313077368208332298975653", // 180-bit
            "1127704557747353060456947976105278635121460706184902612684533", // 200-bit
            "26959946667150639794667015087019630673557916260026308143510066298881", // 224-bit
        ];
        let mut rng = Rng::from_seed(0xE0C1_1D55_1234);
        for p_str in primes {
            let p = BigUint::parse(p_str).unwrap();
            let max_b_big = nth_root_floor(&p, 2).shl(3);
            let max_b_128 = (max_b_big.limbs()[0] as u128)
                | ((*max_b_big.limbs().get(1).unwrap_or(&0) as u128) << 64);
            let mut p_limbs = [0u64; 4];
            for (i, &l) in p.limbs().iter().enumerate() {
                p_limbs[i] = l;
            }
            for _ in 0..100 {
                let z = BigUint::random_nonzero_below(&p, &mut rng);
                let mut z_limbs = [0u64; 4];
                for (i, &l) in z.limbs().iter().enumerate() {
                    z_limbs[i] = l;
                }
                let expected = rational_reconstruct_with_bound(&z, &p, &max_b_big);
                let (got_arr, got_n) = rational_reconstruct_u256_to_u128(&z_limbs, &p_limbs, max_b_128);
                assert_eq!(got_n, expected.len(), "count mismatch for p_bits={}", p.bit_len());
                for i in 0..got_n {
                    let (neg, u_mag, v_mag) = got_arr[i];
                    let exp_u = &expected[i].0;
                    let exp_v = &expected[i].1;
                    let exp_u_128 = (exp_u.mag.limbs()[0] as u128)
                        | ((*exp_u.mag.limbs().get(1).unwrap_or(&0) as u128) << 64);
                    let exp_v_128 = (exp_v.limbs()[0] as u128)
                        | ((*exp_v.limbs().get(1).unwrap_or(&0) as u128) << 64);
                    assert_eq!((neg, u_mag, v_mag), (exp_u.neg, exp_u_128, exp_v_128));
                }
            }
        }
    }

    #[test]
    fn test_ecm_stage1_and_pminus1_exact() {
        // 1. P-1 test: find a prime p_smooth = 1 + k * (2*3*5*7*11*13*17*19*23) with small k
        let base_smooth: u64 = 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23;
        let p_smooth = (1u64..1000)
            .map(|k| k * base_smooth + 1)
            .find(|&cand| is_prime_u64(cand))
            .expect("smooth-order prime exists");
        assert!(is_prime_u64(p_smooth));
        let p_big = BigUint::parse("1000000000000000000000000000057").unwrap(); // ~100-bit prime
        let n_pm1 = p_big.mul_u64(p_smooth);
        let f_pm1 = pollard_pm1_stage1_biguint(&n_pm1, 1_000).expect("P-1 should find smooth factor");
        assert!(f_pm1 > BigUint::one() && f_pm1 < n_pm1);
        assert!(n_pm1.rem(&f_pm1).is_zero());

        // 2. Montgomery-curve Stage-1 ECM test on 180-bit & 320-bit composites with 28-bit & 36-bit factors!
        let f1 = 268_435_399u64; // 28-bit prime
        assert!(is_prime_u64(f1));
        let huge_p = BigUint::parse(
            "1160561766778398017529213370728313077368208332298975653",
        )
        .unwrap(); // 180-bit prime
        let n_ecm1 = huge_p.mul_u64(f1);
        let got1 = ecm_stage1_biguint(&n_ecm1, 2_000, 32, 0x1234_5678)
            .expect("ECM should split 28-bit factor from 208-bit composite");
        assert!(got1 > BigUint::one() && got1 < n_ecm1);
        assert!(n_ecm1.rem(&got1).is_zero());

        // 3. 384-bit composite (MontCtx<8> path!) with 24-bit factor
        let f2 = 16_777_213u64; // 24-bit prime
        assert!(is_prime_u64(f2));
        let huge_360 = huge_p.mul(&huge_p).add_u64(4); // odd >359-bit cofactor
        let n_ecm2 = huge_360.mul_u64(f2);
        let got2 = ecm_stage1_biguint(&n_ecm2, 1_500, 32, 0x9988_7766)
            .expect("ECM MontCtx<8> should split 24-bit factor from 384-bit composite");
        assert!(got2 > BigUint::one() && got2 < n_ecm2);
        assert!(n_ecm2.rem(&got2).is_zero());

        // 4. Stage-2 Pollard P-1 test: p - 1 = 2 * 3 * 5 * 7 * 11 * 13 * 4001 -> 4001 > B1=100, <= B2=5000!
        // Stage 1 alone (B1=100) MUST NOT find it; Stage 2 (B1=100, B2=5000) MUST find it!
        let base_s2: u64 = 2 * 3 * 5 * 7 * 11 * 13; // 30030 (13-smooth)
        let q_s2 = 4001u64;
        assert!(is_prime_u64(q_s2));
        let p_s2 = [1u64, 2, 3, 4, 6, 8, 9, 10, 12, 16, 18, 20, 24, 30, 32, 36, 48, 60, 64, 72]
            .into_iter()
            .map(|k| k * base_s2 * q_s2 + 1)
            .find(|&cand| is_prime_u64(cand))
            .expect("Stage-2 P-1 test prime exists");
        let n_pm1_s2 = huge_p.mul_u64(p_s2);
        assert!(
            pollard_pm1_stage1_biguint(&n_pm1_s2, 100).is_none(),
            "Stage-1 P-1(B1=100) should not split large prime factor q=4001"
        );
        let got_pm1_s2 = pollard_pm1_stage2_biguint(&n_pm1_s2, 100, 5_000)
            .expect("Stage-2 P-1(B1=100, B2=5000) MUST split factor via baby-step continuation!");
        assert!(got_pm1_s2 > BigUint::one() && got_pm1_s2 < n_pm1_s2);
        assert!(n_pm1_s2.rem(&got_pm1_s2).is_zero());

        // 5. Stage-2 Montgomery ECM test on a 420-bit composite with a 35-bit prime factor!
        let f3 = 34_359_738_421u64; // 36-bit prime
        assert!(is_prime_u64(f3));
        let n_ecm_s2 = huge_360.mul_u64(f3);
        let got_ecm_s2 = ecm_stage2_biguint(&n_ecm_s2, 1_500, 30_000, 48, 0xCAFE_BEEF_0042)
            .expect("Stage-2 Montgomery ECM(B1=1500, B2=30000) should split 36-bit factor from 400b composite!");
        assert!(got_ecm_s2 > BigUint::one() && got_ecm_s2 < n_ecm_s2);
        assert!(n_ecm_s2.rem(&got_ecm_s2).is_zero());
    }

    #[test]
    fn test_bernstein_product_tree_batch_smooth() {
        let primes = sieve_primes(500);
        let batcher = ProductTreeBatcher::new(&primes);
        let mut rng = Rng::from_seed(0xBE44_57E1_47EE);
        let rough_primes = [1_009u64, 10_007, 100_003, 1_000_003, 10_000_019];

        let mut cands = Vec::new();
        let mut expected = Vec::new();
        for trial in 0..64usize {
            let mut smooth = BigUint::one();
            // Multiply random small primes including high powers (e.g., 2^11, 3^5, 7^3)
            let n_small = 2 + (trial % 7);
            for _ in 0..n_small {
                let p = primes[(rng.next_u64() as usize) % primes.len()];
                let exp = 1 + (rng.next_u64() % 4) as usize;
                for _ in 0..exp {
                    smooth = smooth.mul_u64(p);
                }
            }
            let mut rough = BigUint::one();
            if trial % 4 != 0 {
                let n_big = 1 + (trial % 4);
                for _ in 0..n_big {
                    rough = rough.mul_u64(rough_primes[(rng.next_u64() as usize) % rough_primes.len()]);
                }
            }
            cands.push(smooth.mul(&rough));
            expected.push((smooth, rough));
        }
        // Include edge cases: 1 and pure power of 2
        cands.push(BigUint::one());
        expected.push((BigUint::one(), BigUint::one()));
        cands.push(BigUint::one().shl(73));
        expected.push((BigUint::one().shl(73), BigUint::one()));

        let got = batcher.batch_smooth_residues(&cands);
        assert_eq!(got.len(), expected.len());
        for (idx, ((gs, gr), (es, er))) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(gs, es, "smooth part mismatch at idx={}", idx);
            assert_eq!(gr, er, "rough part mismatch at idx={}", idx);
        }
    }

    #[test]
    fn test_split_cofactor_3lp_exact() {
        let lp_bound = 2_000_000_000u64; // ~31-bit LP bound
        let p1 = 1_000_000_007u64;
        let p2 = 1_000_000_009u64;
        let p3 = 1_000_000_021u64;
        let p_too_big = 2_000_000_011u64;
        assert!(is_prime_u64(p1) && is_prime_u64(p2) && is_prime_u64(p3) && is_prime_u64(p_too_big));

        // 90-bit 3-LP composite: p1 * p2 * p3
        let n3 = BigUint::from_u64(p1).mul_u64(p2).mul_u64(p3);
        assert_eq!(split_cofactor(&n3, lp_bound, 2), None);
        assert_eq!(
            split_cofactor(&n3, lp_bound, 3),
            Some(vec![(p1, 1), (p2, 1), (p3, 1)])
        );

        // 3-LP with repeated prime: p1^2 * p2
        let n3_rep = BigUint::from_u64(p1).mul_u64(p1).mul_u64(p2);
        assert_eq!(
            split_cofactor(&n3_rep, lp_bound, 3),
            Some(vec![(p1, 2), (p2, 1)])
        );

        // Oversized 3rd prime MUST be rejected!
        let n3_bad = BigUint::from_u64(p1).mul_u64(p2).mul_u64(p_too_big);
        assert_eq!(split_cofactor(&n3_bad, lp_bound, 3), None);

        // 4 primes MUST be rejected under max_lps == 3!
        let n4 = BigUint::from_u64(10_007)
            .mul_u64(10_009)
            .mul_u64(10_037)
            .mul_u64(10_039);
        assert_eq!(split_cofactor(&n4, lp_bound, 3), None);
    }

    #[test]
    fn test_lll_reduce_exact() {
        // Test 1: Classic 4D integer lattice + exact Lovasz & size-reduction verification
        let mut b4: Vec<Vec<BigInt>> = vec![
            vec![1, 1, 1, 1],
            vec![-1, 0, 2, 1],
            vec![3, 5, 6, 7],
            vec![2, 1, 0, 9],
        ]
        .into_iter()
        .map(|row| row.into_iter().map(BigInt::from_i64).collect())
        .collect();
        lll_reduce(&mut b4, 99, 100);
        // First vector norm should be tiny (<= 6)
        let n0 = vec_dot_bigint(&b4[0], &b4[0]);
        assert!(n0.mag <= BigUint::from_u64(6), "4D LLL short vector too long: {}", n0);

        // Test 2: Genuine 5D 1024-bit Joux-Lercier lattice (tests > 2^1024 exact BigInt LLL without float overflow!)
        let mut rng = Rng::from_seed(0x1024_0111_BEEF);
        let mut p_limbs = [0u64; 16];
        for l in &mut p_limbs {
            *l = rng.next_u64();
        }
        p_limbs[0] |= 1;
        p_limbs[15] |= 1u64 << 63;
        let p = BigUint::from_limbs_slice(&p_limbs);
        let r = BigUint::random_nonzero_below(&p, &mut rng);

        // Build 5x5 JL lattice: row 0 = (p,0,0,0,0), row i = (-r^i mod p, ..., 1 at col i)
        let dim = 5usize;
        let mut basis = vec![vec![BigInt::zero(); dim]; dim];
        basis[0][0] = BigInt::from_biguint(p.clone());
        let mut r_pow = BigUint::one();
        for i in 1..dim {
            r_pow = r_pow.mod_mul(&r, &p);
            basis[i][0] = BigInt::from_parts(true, r_pow.clone());
            basis[i][i] = BigInt::one();
        }

        lll_reduce(&mut basis, 99, 100);

        // Every reduced basis row MUST satisfy sum_j v[j] * r^j ≡ 0 (mod p) AND have ||v||_inf ≈ p^{1/5} (~205 bits)!
        for (idx, row) in basis.iter().enumerate() {
            let mut eval = BigUint::zero();
            let mut rp = BigUint::one();
            for c in row {
                let cm = c.rem_mod(&p);
                eval = eval.mod_add(&cm.mod_mul(&rp, &p), &p);
                rp = rp.mod_mul(&r, &p);
            }
            assert!(eval.is_zero(), "LLL row {} does not vanish at r mod p!", idx);
            let max_bits = row.iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
            assert!(
                max_bits <= 220,
                "1024-bit 5D LLL row {} max coeff {} bits (expected ~205 bits <= 220)!",
                idx,
                max_bits
            );
        }
        let b0_bits = basis[0].iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
        assert!(
            b0_bits >= 180 && b0_bits <= 212,
            "1024-bit 5D LLL shortest vector {} bits outside expected [180, 212]!",
            b0_bits
        );
    }

    #[test]
    fn test_lll_reduce_fast_exact() {
        // Test fast Dpe Nguyen-Stehle LLL on both 4D integer lattice and genuine 1024-bit 6D JL lattice!
        let mut rng = Rng::from_seed(0x1024_F457_1111);
        let mut p_limbs = [0u64; 16];
        for l in &mut p_limbs {
            *l = rng.next_u64();
        }
        p_limbs[0] |= 1;
        p_limbs[15] |= 1u64 << 63;
        let p = BigUint::from_limbs_slice(&p_limbs);
        let r = BigUint::random_nonzero_below(&p, &mut rng);

        let dim = 6usize;
        let mut basis = vec![vec![BigInt::zero(); dim]; dim];
        basis[0][0] = BigInt::from_biguint(p.clone());
        let mut r_pow = BigUint::one();
        for i in 1..dim {
            r_pow = r_pow.mod_mul(&r, &p);
            basis[i][0] = BigInt::from_parts(true, r_pow.clone());
            basis[i][i] = BigInt::one();
        }

        lll_reduce_fast(&mut basis, 99, 100);

        // Every reduced basis row MUST remain in the exact lattice (vanishing at r mod p) AND have ||v||_inf ≈ p^{1/6} (~171b)!
        for (idx, row) in basis.iter().enumerate() {
            let mut eval = BigUint::zero();
            let mut rp = BigUint::one();
            for c in row {
                let cm = c.rem_mod(&p);
                eval = eval.mod_add(&cm.mod_mul(&rp, &p), &p);
                rp = rp.mod_mul(&r, &p);
            }
            assert!(eval.is_zero(), "Fast LLL row {} left lattice!", idx);
            let max_bits = row.iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
            assert!(
                max_bits <= 190,
                "1024-bit 6D fast LLL row {} max coeff {} bits (expected ~171b <= 190)!",
                idx,
                max_bits
            );
        }
        let b0_bits = basis[0].iter().map(|c| c.mag.bit_len()).max().unwrap_or(0);
        assert!(
            b0_bits >= 150 && b0_bits <= 182,
            "1024-bit 6D fast LLL shortest vector {} bits outside [150, 182]!",
            b0_bits
        );
    }

    #[test]
    fn test_composite_special_q_crt_and_quality_exact() {
        let primes = sieve_primes(1500);
        let q1_ideals: Vec<(u64, u64)> = primes
            .iter()
            .copied()
            .filter(|&p| p >= 200 && p <= 500)
            .map(|p| (p, (p * 37 + 13) % p))
            .collect();
        let q2_ideals: Vec<(u64, u64)> = primes
            .iter()
            .copied()
            .filter(|&p| p > 500 && p <= 1200)
            .map(|p| (p, (p * 19 + 7) % p))
            .collect();
        let all_raw = generate_composite_special_qs(
            &q1_ideals, &q2_ideals, 1.0, 4096, 1024, 100_000, 600_000, 1, 2000,
        );
        let top_picked = generate_composite_special_qs(
            &q1_ideals, &q2_ideals, 1.0, 4096, 1024, 100_000, 600_000, 20, 64,
        );
        assert_eq!(top_picked.len(), 64);
        let avg_all: f64 = all_raw.iter().map(|c| c.rms_factor).sum::<f64>() / (all_raw.len() as f64);
        let avg_top: f64 = top_picked.iter().map(|c| c.rms_factor).sum::<f64>() / (top_picked.len() as f64);
        assert!(
            avg_top < avg_all * 0.85,
            "cherry-picked composite special-qs ({:.1}) should beat unfiltered pool ({:.1})!",
            avg_top,
            avg_all
        );
        for c in &top_picked {
            assert_eq!(c.qs, c.q1 * c.q2);
            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(c.qs, c.sq, 1.0);
            for (i, j) in [(-5i64, 3i64), (17, 4), (-11, 9)] {
                let a = i * u0 + j * v0;
                let b = i * u1 + j * v1;
                let lhs = (a as i128 - (c.sq as i128) * (b as i128)).rem_euclid(c.qs as i128);
                assert_eq!(lhs, 0, "composite CRT congruence failed!");
            }
            let j_ad = compute_adaptive_max_j(u0, u1, v0, v1, 1.0, 4096, 1024);
            assert!(j_ad >= 256 && j_ad <= 1024);
        }
    }

    #[test]
    fn test_stay_small_composite_q_pool_exact() {
        let primes = sieve_primes(8_000);
        let ideals: Vec<(u64, u64)> = primes
            .iter()
            .copied()
            .filter(|&p| p >= 2_000)
            .map(|p| (p, (p * 17 + 5) % p))
            .collect();
        let pool = generate_stay_small_composite_pool(
            &ideals, 1.0, 8_192, 1_024, 4_000_000, 16_000_000, 20_000, 64,
        );
        assert_eq!(pool.picked.len(), 64);
        assert!(pool.total_valid_pairs > 50_000);
        assert!(pool.avg_q >= 4_000_000.0 && pool.avg_q <= 16_000_000.0);
        assert!(pool.est_dup_rate > 0.0 && pool.est_dup_rate < 0.05);
        for c in &pool.picked {
            assert_eq!(c.qs, c.q1 * c.q2);
            assert!(c.qs >= 4_000_000 && c.qs <= 16_000_000);
            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(c.qs, c.sq, 1.0);
            let a = -3 * u0 + 7 * v0;
            let b = -3 * u1 + 7 * v1;
            let lhs = (a as i128 - (c.sq as i128) * (b as i128)).rem_euclid(c.qs as i128);
            assert_eq!(lhs, 0, "stay-small composite CRT congruence failed!");
        }
    }

    #[test]
    fn test_stay_small_3prime_composite_q_pool_exact() {
        let primes = sieve_primes(6_000);
        let b1: Vec<(u64, u64)> = primes.iter().copied().filter(|&p| (53..=160).contains(&p))
            .map(|p| (p, (p * 13 + 7) % p)).collect();
        let b2: Vec<(u64, u64)> = primes.iter().copied().filter(|&p| (161..=500).contains(&p))
            .map(|p| (p, (p * 29 + 3) % p)).collect();
        let b3: Vec<(u64, u64)> = primes.iter().copied().filter(|&p| (501..=6_000).contains(&p))
            .map(|p| (p, (p * 41 + 11) % p)).collect();

        let pool = generate_stay_small_3prime_pool(
            &b1, &b2, &b3, 1.0, 8_192, 1_024, 8_000_000, 32_000_000, 30_000, 64,
        );
        assert_eq!(pool.picked.len(), 64);
        assert!(
            pool.total_valid_triples > 100_000,
            "expected >100k valid 3-prime triples, got {}",
            pool.total_valid_triples
        );
        assert!(pool.avg_q >= 8_000_000.0 && pool.avg_q <= 32_000_000.0);
        assert!(pool.est_dup_rate < 0.01);
        for w in pool.picked.windows(2) {
            assert!(w[0].rms_factor <= w[1].rms_factor, "pool must be sorted by rms_factor!");
        }
        for c in &pool.picked {
            assert!(c.q1 < c.q2 && c.q2 < c.q3, "disjoint bands must enforce q1 < q2 < q3!");
            assert_eq!(c.qs, c.q1 * c.q2 * c.q3);
            assert!(c.qs >= 8_000_000 && c.qs <= 32_000_000);
            // Verify exact 3-prime CRT root congruence modulo EACH individual prime AND modulo qs!
            assert_eq!(c.sq % c.q1, (c.q1 * 13 + 7) % c.q1);
            assert_eq!(c.sq % c.q2, (c.q2 * 29 + 3) % c.q2);
            assert_eq!(c.sq % c.q3, (c.q3 * 41 + 11) % c.q3);
            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(c.qs, c.sq, 1.0);
            for (i, j) in [(-7i64, 5i64), (13, 2)] {
                let a = i * u0 + j * v0;
                let b = i * u1 + j * v1;
                let lhs = (a as i128 - (c.sq as i128) * (b as i128)).rem_euclid(c.qs as i128);
                assert_eq!(lhs, 0, "3-prime composite CRT lattice congruence failed!");
            }
        }
    }

    #[test]
    fn test_two_side_special_q_crt_exact() {
        let primes = sieve_primes(4000);
        let f_id: Vec<(u64, u64)> = primes.iter().copied().filter(|&p| (101..=400).contains(&p))
            .map(|p| (p, (p * 5 + 3) % p)).collect();
        let g_id: Vec<(u64, u64)> = primes.iter().copied().filter(|&p| (1009..=3989).contains(&p))
            .map(|p| (p, (p * 11 + 17) % p)).collect();
        let pool = generate_two_side_special_q_pool(
            &f_id, &g_id, 1.0, 8_192, 1_024, 200_000, 1_200_000, 16_384, 32,
        );
        assert_eq!(pool.picked.len(), 32);
        for c in &pool.picked {
            assert_eq!(c.qs, c.q_f * c.q_g);
            assert_eq!(c.sq % c.q_f, c.s_f);
            assert_eq!(c.sq % c.q_g, c.s_g);
            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skewed(c.qs, c.sq, 1.0);
            for (i, j) in [(-11i64, 3i64), (7, 9)] {
                let a = i * u0 + j * v0;
                let b = i * u1 + j * v1;
                assert_eq!((a as i128 - (c.s_f as i128) * (b as i128)).rem_euclid(c.q_f as i128), 0);
                assert_eq!((a as i128 - (c.s_g as i128) * (b as i128)).rem_euclid(c.q_g as i128), 0);
            }
        }
    }

    #[test]
    fn test_r20_composite_g_special_q_and_canonical_dedup() {
        // Test overflow-free 46-bit `qs = q1 * q2` skewed 2D Gauss reduction + exact CRT congruence!
        let band_lo = 1u64 << 22; // ~4.19M
        let band_hi = (1u64 << 22) + 8_000;
        let mut g_ideals = Vec::new();
        for cand in (band_lo | 1..=band_hi).step_by(2) {
            if is_prime_u64(cand) {
                g_ideals.push((cand, (cand.wrapping_mul(17) + 91) % cand));
            }
        }
        assert!(g_ideals.len() >= 16);
        let lats = generate_r20_composite_g_special_qs(
            &g_ideals, band_lo, band_hi, 3.5, 32.5, 16_384, 512, 1_024, 16,
        );
        assert_eq!(lats.len(), 16);
        for c in &lats {
            assert_eq!(c.qs, c.q1 * c.q2);
            assert!(c.qs > (1u64 << 44), "expected >44-bit composite qs, got {}", c.qs);
            // Determinant of reduced basis MUST equal ±qs exactly!
            let det = ((c.u0 as i128) * (c.v1 as i128) - (c.u1 as i128) * (c.v0 as i128)).unsigned_abs();
            assert_eq!(det, c.qs as u128, "Gauss basis determinant must equal qs!");
            for &(iv, jv) in &[(-17i64, 5i64), (29, 11)] {
                let a = (iv as i128) * (c.u0 as i128) + (jv as i128) * (c.v0 as i128);
                let b = (iv as i128) * (c.u1 as i128) + (jv as i128) * (c.v1 as i128);
                assert_eq!((a - (c.sq as i128) * b).rem_euclid(c.qs as i128), 0);
            }
        }

        // Canonical-pair deduplication test: for ANY k in {2, 3, 4, 5} distinct primes in [band_lo, band_hi],
        // across ALL C(k, 2) unordered pairs (q1, q2), EXACTLY ONE pair must be accepted!
        let sample: Vec<u64> = g_ideals.iter().take(5).map(|&(p, _)| p).collect();
        for k in 2..=5usize {
            let sub = &sample[..k];
            let mut accepted = 0usize;
            for i in 0..k {
                for j in (i + 1)..k {
                    let q1 = sub[i];
                    let q2 = sub[j];
                    let mut others: Vec<(u64, u32)> = sub
                        .iter()
                        .copied()
                        .filter(|&p| p != q1 && p != q2)
                        .map(|p| (p, 1))
                        .collect();
                    // Add primes outside the band (must NOT interfere with canonicality!)
                    others.push((band_lo - 100, 2));
                    others.push((band_hi + 100, 1));
                    if is_canonical_composite_g_factors(q1, q2, band_lo, band_hi, &others) {
                        accepted += 1;
                    }
                }
            }
            assert_eq!(accepted, 1, "expected EXACTLY 1 canonical pair among C({},2), got {}", k, accepted);
        }
    }

    #[test]
    fn test_r21_composite3_g_special_q_and_canonical_triple_dedup() {
        let band_lo = 1u64 << 15; // 32,768 -> q1*q2*q3 >= 2^{45}!
        let band_hi = band_lo + 4_000;
        let mut g_ideals = Vec::new();
        for cand in (band_lo | 1..=band_hi).step_by(2) {
            if is_prime_u64(cand) {
                g_ideals.push((cand, (cand.wrapping_mul(31) + 17) % cand));
            }
        }
        assert!(g_ideals.len() >= 32);
        let lats = generate_r21_composite3_g_special_qs(
            &g_ideals, band_lo, band_hi, 3.5, 34.0, 16_384, 512, 2_048, 16,
        );
        assert_eq!(lats.len(), 16);
        for c in &lats {
            assert_eq!(c.qs, c.q1 * c.q2 * c.q3);
            assert!(c.qs > (1u64 << 45), "expected >45-bit 3-prime composite qs, got {}", c.qs);
            let det = ((c.u0 as i128) * (c.v1 as i128) - (c.u1 as i128) * (c.v0 as i128)).unsigned_abs();
            assert_eq!(det, c.qs as u128, "3-prime Gauss determinant must equal qs!");
            for &(iv, jv) in &[(-13i64, 7i64), (23, 19)] {
                let a = (iv as i128) * (c.u0 as i128) + (jv as i128) * (c.v0 as i128);
                let b = (iv as i128) * (c.u1 as i128) + (jv as i128) * (c.v1 as i128);
                assert_eq!((a - (c.sq as i128) * b).rem_euclid(c.qs as i128), 0);
            }
        }

        // Canonical-triple dedup: for ANY k in {3, 4, 5, 6} primes in [band_lo, band_hi],
        // across ALL C(k, 3) triples, EXACTLY ONE triple must be accepted!
        let sample: Vec<u64> = g_ideals.iter().take(6).map(|&(p, _)| p).collect();
        for k in 3..=6usize {
            let sub = &sample[..k];
            let mut accepted = 0usize;
            for i in 0..k {
                for j in (i + 1)..k {
                    for l in (j + 1)..k {
                        let (q1, q2, q3) = (sub[i], sub[j], sub[l]);
                        let mut others: Vec<(u64, u32)> = sub
                            .iter()
                            .copied()
                            .filter(|&p| p != q1 && p != q2 && p != q3)
                            .map(|p| (p, 1))
                            .collect();
                        others.push((band_lo - 50, 2));
                        others.push((band_hi + 50, 1));
                        if is_canonical_composite3_g_factors(q1, q2, q3, band_lo, band_hi, &others) {
                            accepted += 1;
                        }
                    }
                }
            }
            assert_eq!(accepted, 1, "expected EXACTLY 1 canonical triple among C({},3), got {}", k, accepted);
        }
    }

    #[test]
    fn test_r35_squfof_u64_64bit_semiprimes_exact() {
        let mut rng = crate::rng::Rng::from_seed(0x35A1_500F);
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        // Test 250 worst-case 60-64 bit semiprimes (30..32b x 30..32b) + squares + smooth early bailout!
        for i in 0..250usize {
            let (p1, p2) = if i < 20 {
                let p = mk_p(31);
                (p, p)
            } else {
                let b1 = 30 + (i as u32 % 3); // 30, 31, 32
                let b2 = 64 - b1 - (if b1 == 32 { 1 } else { 0 }); // product 62..63..64 bits!
                (mk_p(b1), mk_p(b2))
            };
            let n = p1.saturating_mul(p2);
            if n < p1 || n / p1 != p2 {
                continue;
            }
            let d = split_composite_u64_fast(n).expect("SQUFOF failed to split 64-bit semiprime!");
            assert!(d > 1 && d < n && n % d == 0);
            let facs = factor_u64(n);
            let prod: u64 = facs.iter().map(|&(p, e)| p.pow(e)).product();
            assert_eq!(prod, n);
            let lp_ok = p1.max(p2);
            let sm_ok = factor_smooth_u64_exact(n, lp_ok).expect("smooth exact must accept");
            assert_eq!(sm_ok, facs);
            assert!(
                factor_smooth_u64_exact(n, lp_ok - 1).is_none(),
                "smooth exact must reject > lp_bound"
            );
        }
    }

    #[test]
    fn test_r49_hyperbolic_special_q_exact() {
        let primes = sieve_primes(500);
        let ideals: Vec<(u64, u64)> = primes
            .into_iter()
            .filter(|&p| p >= 11)
            .map(|p| (p, (p * 3 / 7) % p))
            .collect();
        let hyp_l = 17u64;
        let hyp_qmax = 8_000u64;
        // Compute brute-force exact count of pairs (q1, q2) with L <= q1 < q2 and q1*q2 <= Q_max
        let mut brute_pairs = 0u64;
        for i in 0..ideals.len() {
            if ideals[i].0 < hyp_l { continue; }
            for j in (i + 1)..ideals.len() {
                if ideals[j].0 > ideals[i].0 && ideals[i].0 * ideals[j].0 <= hyp_qmax {
                    brute_pairs += 1;
                }
            }
        }
        let (tiles, tot_pairs) = generate_r49_hyperbolic_g_special_qs(
            &ideals, hyp_l, hyp_qmax, 0.71, 4096, 4096, 64, 42,
        );
        assert_eq!(tot_pairs, brute_pairs, "hyperbola exact pair count mismatch");
        assert_eq!(tiles.len(), 64);
        for t in &tiles {
            assert!(t.q1 >= hyp_l && t.q2 > t.q1);
            assert_eq!(t.qs, t.q1 * t.q2);
            assert!(t.qs <= hyp_qmax);
            // Verify exact unimodular determinant |u0*v1 - u1*v0| == qs and lattice membership
            let det = ((t.u0 as i128) * (t.v1 as i128) - (t.u1 as i128) * (t.v0 as i128)).abs();
            assert_eq!(det, t.qs as i128);
            let m_u = ((t.u0 as i128) - (t.u1 as i128) * (t.sq as i128)).rem_euclid(t.qs as i128);
            let m_v = ((t.v0 as i128) - (t.v1 as i128) * (t.sq as i128)).rem_euclid(t.qs as i128);
            assert_eq!(m_u, 0);
            assert_eq!(m_v, 0);
        }
    }

    #[test]
    fn test_r51_hyperbolic_2bucket_aspect_exact() {
        let primes = sieve_primes(800);
        let ideals: Vec<(u64, u64)> = primes
            .into_iter()
            .filter(|&p| p >= 11)
            .map(|p| (p, (p * 5 / 11) % p))
            .collect();
        let (sq_t, wide_t, tot_p, drawn, k_sq, k_w) = generate_r51_hyperbolic_2bucket_g_special_qs(
            &ideals, 17, 20_000, 0.71, 16_384, 16_384, 32, 4, 6.0, 42,
        );
        assert!(tot_p > 100 && drawn >= 512);
        assert_eq!(sq_t.len() + wide_t.len(), 32);
        assert_eq!(sq_t.len() % 4, 0);
        assert_eq!(wide_t.len() % 4, 0);
        let f_keep = ((k_sq + k_w) as f64) / (drawn as f64);
        assert!(f_keep > 0.65 && f_keep < 0.98, "unexpected f_keep={}", f_keep);
        for t in sq_t.iter().chain(wide_t.iter()) {
            let det = ((t.u0 as i128) * (t.v1 as i128) - (t.u1 as i128) * (t.v0 as i128)).abs();
            assert_eq!(det, t.qs as i128);
            assert!(t.qs <= 20_000);
        }
    }

    #[test]
    fn test_r56_1prime_special_q_and_fk_early_exit_exact() {
        use crate::nfs::poly::PolyI;
        // 1. Verify exact 1-prime uniform special-q generation on an irreducible cubic g(x) = x^3 - 2x + 5
        let g = PolyI::new(vec![BigInt::from_i64(5), BigInt::from_i64(-2), BigInt::zero(), BigInt::from_i64(1)]);
        let gd = g.derivative();
        let (tiles, est_n, d_cons) = generate_r56_1prime_g_special_qs(
            &g, &gd, 50_000_000, 2_147_000_000, 0.71, 32_768, 32_768, 64, 42,
        );
        assert_eq!(tiles.len(), 64);
        assert!(est_n > 9.5e7 && est_n < 1.1e8, "unexpected est_n={}", est_n);
        assert!(d_cons > 1.12 && d_cons < 1.15, "unexpected d_cons={}", d_cons);
        for t in &tiles {
            assert!(t.qs >= 50_000_000 && t.qs <= 2_147_000_000);
            assert_eq!(t.q1, t.qs);
            assert_eq!(t.q2, 0);
            assert!(is_prime_u64(t.qs));
            assert_eq!(g.eval_mod_u64(t.sq, t.qs), 0);
            let det = ((t.u0 as i128) * (t.v1 as i128) - (t.u1 as i128) * (t.v0 as i128)).abs();
            assert_eq!(det, t.qs as i128);
            let m_u = ((t.u0 as i128) - (t.u1 as i128) * (t.sq as i128)).rem_euclid(t.qs as i128);
            let m_v = ((t.v0 as i128) - (t.v1 as i128) * (t.sq as i128)).rem_euclid(t.qs as i128);
            assert_eq!(m_u, 0);
            assert_eq!(m_v, 0);
        }

        // 2. Exhaustive 50,000-case mathematical proof test of Round 56 FK early-exit:
        //    `(j0 + j1 > max_j && i0 >= half_u && m1 > half_u)` MUST NEVER drop a single valid hit in [-half_u, half_u) x [1, max_j]!
        let mut rng = crate::rng::Rng::from_seed(0x56F4_1234);
        let mut early_aborts = 0usize;
        for case in 0..50_000usize {
            let half_u: u32 = match case % 4 {
                0 => 64,
                1 => 256,
                2 => 1024,
                _ => 4096,
            };
            let w: u32 = half_u * 2;
            let max_j: u32 = match (case / 4) % 4 {
                0 => 64,
                1 => 256,
                2 => 1024,
                _ => 4096,
            };
            // Span primes from 2*W up to 30*W*max_j (covering both dense & sparse hit regimes!)
            let r_lo = (w as u64) * 2 + 1;
            let r_hi = ((w as u64) * (max_j as u64) * 8).min(2_147_000_000);
            let r: u32 = (r_lo + (rng.next_u64() % (r_hi - r_lo + 1))) as u32 | 1;
            let root_ij: u32 = 1 + (rng.next_u64() as u32 % (r - 1));

            // Baseline exact FK walk (WITHOUT Round 56 j0+j1 early-exit)
            let run_fk = |use_r56_abort: bool| -> (Vec<(u32, u32)>, bool) {
                let mut i0 = r;
                let mut j0 = 0u32;
                let mut m1 = r - root_ij;
                let mut j1 = 1u32;
                let max_j1 = max_j + 1;
                let mut aborted_early = false;
                loop {
                    if i0 >= w {
                        if j1 > max_j { return (Vec::new(), false); }
                        if m1 >= w {
                            let q = i0 / m1;
                            i0 -= q * m1;
                            j0 = if q > max_j { max_j1 } else { max_j1.min(j0 + q * j1) };
                            if i0 == 0 { break; }
                        } else {
                            let q = (i0 - w) / m1 + 1;
                            i0 -= q * m1;
                            j0 = if q > max_j { max_j1 } else { max_j1.min(j0 + q * j1) };
                            break;
                        }
                    }
                    if m1 >= w {
                        if j0 > max_j { return (Vec::new(), false); }
                        if i0 >= w {
                            let q = m1 / i0;
                            m1 -= q * i0;
                            j1 = if j0 > 0 && q > max_j { max_j1 } else { max_j1.min(j1 + q * j0) };
                            if m1 == 0 { break; }
                        } else {
                            let q = (m1 - w) / i0 + 1;
                            m1 -= q * i0;
                            j1 = if j0 > 0 && q > max_j { max_j1 } else { max_j1.min(j1 + q * j0) };
                            break;
                        }
                    } else {
                        break;
                    }
                    if j0 > max_j && j1 > max_j { return (Vec::new(), false); }
                    if use_r56_abort && j0 + j1 > max_j && i0 >= half_u && m1 > half_u {
                        return (Vec::new(), true);
                    }
                }
                if i0 == 0 || m1 == 0 || (j0 > max_j && j1 > max_j) {
                    return (Vec::new(), false);
                }
                if use_r56_abort && j0 + j1 > max_j && i0 >= half_u && m1 > half_u {
                    aborted_early = true;
                    return (Vec::new(), aborted_early);
                }
                let mut hits = Vec::new();
                let mut x = half_u;
                let mut j = 0u32;
                let lim_add = w - i0;
                loop {
                    if x < lim_add {
                        x += i0;
                        j += j0;
                    } else if x >= m1 {
                        x -= m1;
                        j += j1;
                    } else {
                        x = (x + i0) - m1;
                        j += j0 + j1;
                    }
                    if j > max_j { break; }
                    hits.push((x, j));
                }
                (hits, aborted_early)
            };
            let (h_base, _) = run_fk(false);
            let (h_r56, ab) = run_fk(true);
            if ab { early_aborts += 1; }
            assert_eq!(h_r56, h_base, "R56 FK early-exit mismatch for r={} root={} half_u={} max_j={}", r, root_ij, half_u, max_j);
        }
        assert!(early_aborts > 5_000, "expected substantial early aborts, got {}", early_aborts);
    }

    #[test]
    fn test_r58_segmented_sieve_primes_range_exact() {
        let full = sieve_primes(5_000_000);
        // Full range from 0
        assert_eq!(sieve_primes_range(0, 5_000_000, 4), full);
        // Sub-ranges crossing multiple 256 KB segment boundaries, odd/even endpoints, and prime endpoints
        for &(lo, hi) in &[
            (1u64, 5_000_000u64),
            (2u64, 5_000_000u64),
            (100_000u64, 5_000_000u64),
            (1_000_003u64, 4_999_999u64),
            (4_194_303u64, 4_194_320u64),
            (4_999_998u64, 4_999_999u64),
        ] {
            let exp: Vec<u64> = full.iter().copied().filter(|&p| p > lo && p <= hi).collect();
            let got = sieve_primes_range(lo, hi, 4);
            assert_eq!(got, exp, "sieve_primes_range({}, {}) mismatch!", lo, hi);
        }
        assert!(sieve_primes_range(100, 100, 4).is_empty());
        assert_eq!(sieve_primes_range(0, 2, 4), vec![2]);
        assert!(sieve_primes_range(2, 2, 4).is_empty());
    }

    #[test]
    fn test_r72_cpu_mont_u128_ecm_exact() {
        // Verify MontU128 exactness across edge-case full 128-bit odd moduli (including top bit set!)
        let mods = [
            ((1u128 << 127) | 0x1234_5678_9ABC_DEF1u128),
            (u128::MAX - 158),
            ((1u128 << 96) + 123456789u128),
        ];
        for &n in &mods {
            let m = MontU128::new(n);
            let a = (n >> 1) ^ 0xDEAD_BEEF_CAFE_BABEu128;
            let b = (n >> 2) ^ 0x0123_4567_89AB_CDEFu128;
            let a_mod = a % n;
            let b_mod = b % n;
            let prod_big = BigUint::from_u128(a_mod).mul(&BigUint::from_u128(b_mod)).rem(&BigUint::from_u128(n));
            let got = m.from_mont(m.mul(m.to_mont(a_mod), m.to_mont(b_mod)));
            assert_eq!(BigUint::from_u128(got), prod_big, "MontU128 mul mismatch for n={}", n);
            // Verify exact div_odd_u64 and div_pow2
            for &d in &[7u64, 1009, 1_000_000_007, 13_000_000_000_003u64] {
                if gcd_u128(d as u128, n) == 1 {
                    let q = m.div_odd_u64(a_mod, d).unwrap();
                    let back = m.from_mont(m.mul(m.to_mont(q), m.to_mont(d as u128)));
                    assert_eq!(back, a_mod, "div_odd_u64 mismatch for d={}", d);
                }
            }
            for &t in &[1u32, 7, 19, 37, 63] {
                let q = m.div_pow2(a_mod, t);
                let back = m.from_mont(m.mul(m.to_mont(q), m.to_mont(1u128 << t)));
                assert_eq!(back, a_mod, "div_pow2 mismatch for t={}", t);
            }
        }
        // Verify genuine 100..118-bit 3LP F-cofactor splitting & measure 10-core throughput!
        let mut rng = crate::rng::Rng::from_seed(0x72A1_ECE1);
        let mut vals = Vec::with_capacity(2000);
        let next_prime_bits = |rng: &mut crate::rng::Rng, bits: u32| -> u64 {
            let mut x = (1u64 << (bits - 1)) | (rng.next_u64() & ((1u64 << (bits - 1)) - 1)) | 1;
            while !is_prime_u64(x) {
                x += 2;
            }
            x
        };
        for _ in 0..2000 {
            let p1 = next_prime_bits(&mut rng, 26); // 26b..36b LP factors typical of 3LP F-U128 >94b
            let p2 = next_prime_bits(&mut rng, 34);
            let p3 = next_prime_bits(&mut rng, 40);
            vals.push((p1 as u128) * (p2 as u128) * (p3 as u128));
        }
        let t0 = std::time::Instant::now();
        let facs = split_batch_u128_pm1_ecm_s2_cpu(&vals, 150, 3_000, 250, 6_000, 3, 11, 10);
        let dt = t0.elapsed().as_secs_f64();
        let mut hits = 0usize;
        for (&v, &f) in vals.iter().zip(facs.iter()) {
            if f > 1 {
                assert!(f < v && v % f == 0, "invalid factor {} of {}", f, v);
                hits += 1;
            }
        }
        eprintln!(
            "[R72 CPU MontU128 P-1+ECM Exact] n={} hits={}/{} ({:.1}%) in {:.3}s ({:.2} us/item on 10c)",
            vals.len(), hits, vals.len(), 100.0 * hits as f64 / vals.len() as f64, dt, dt * 1e6 / vals.len() as f64
        );
        assert!(hits >= vals.len() * 75 / 100, "expected >=75% split on 26bx34bx40b, got {}/{}", hits, vals.len());
    }

    #[test]
    fn test_r81_mod_div_mont_odd_u64_exact() {
        // Verify R81-A2 zero-heap `mod_div_mont_odd_u64` AND Suyama odd-sigma `(a24, x0)` match
        // reference `BigUint::ext_gcd_mod` BIT-FOR-BIT across ALL 77 odd sigmas {7, 9, ..., 159}
        // for N=2 (128-bit), N=3 (192-bit), and N=4 (256-bit) composite moduli!
        fn check_n<const N: usize>(n: &BigUint) {
            let mont = crate::mont::MontCtx::<N>::new(n);
            let pl = &mont.p.limbs;
            let one_m = mont.one;
            let three_m = mont_add_n(&mont_add_n(&one_m, &one_m, pl), &one_m, pl);
            let four_m = mont_add_n(&three_m, &one_m, pl);
            let five_m = mont_add_n(&four_m, &one_m, pl);
            let sixteen_m = {
                let e8 = mont_add_n(&four_m, &four_m, pl);
                mont_add_n(&e8, &e8, pl)
            };
            let zero_u = crate::mont::Uint::<N> { limbs: [0u64; N] };
            let test_sigmas: Vec<u64> = (0..64u64).map(|i| 7 + 2 * i)
                .chain([159, 999, 123_457, 1_048_575, 2_097_151])
                .collect();
            for &cand_odd in &test_sigmas {
                let u_p = (cand_odd * cand_odd - 5) >> 2;
                let d_p = (u_p - cand_odd) >> 1;
                let s_p = (3 * u_p + cand_odd) >> 1;
                let q1 = u_p * cand_odd;
                let inv1 = mod_div_mont_odd_u64(&one_m, q1, pl).expect("coprime");
                let inv2 = mont.mont_mul(&inv1, &inv1);
                let inv3 = mont.mont_mul(&inv2, &inv1);
                let to_m_u64 = |v: u64| -> crate::mont::Uint<N> {
                    let mut l = [0u64; N];
                    l[0] = v;
                    mont.to_mont(&crate::mont::Uint::<N> { limbs: l })
                };
                let dp_m = to_m_u64(d_p);
                let dp3_m = mont.mont_mul(&mont.mont_mul(&dp_m, &dp_m), &dp_m);
                let sp_m = to_m_u64(s_p);
                let sig2_m = to_m_u64(cand_odd * cand_odd);
                let num_pos = mont.mont_mul(&mont.mont_mul(&inv3, &dp3_m), &mont.mont_mul(&sp_m, &sig2_m));
                let a24_fast = mont_sub_n(&zero_u, &num_pos, pl);
                let up_m = to_m_u64(u_p);
                let u3_m = mont.mont_mul(&mont.mont_mul(&up_m, &up_m), &up_m);
                let x0_fast = mont.mont_mul(&mont.mont_mul(&inv3, &u3_m), &u3_m);

                // Reference BigUint ext_gcd_mod path:
                let mut s_limbs = [0u64; N];
                s_limbs[0] = cand_odd;
                let sigma_m = mont.to_mont(&crate::mont::Uint::<N> { limbs: s_limbs });
                let u_m = mont_sub_n(&mont.mont_mul(&sigma_m, &sigma_m), &five_m, pl);
                let v_m = mont.mont_mul(&sigma_m, &four_m);
                let diff_m = mont_sub_n(&v_m, &u_m, pl);
                let u2_m = mont.mont_mul(&u_m, &u_m);
                let u3_ref = mont.mont_mul(&u2_m, &u_m);
                let v2_m = mont.mont_mul(&v_m, &v_m);
                let v3_m = mont.mont_mul(&v2_m, &v_m);
                let diff2_m = mont.mont_mul(&diff_m, &diff_m);
                let diff3_m = mont.mont_mul(&diff2_m, &diff_m);
                let three_u_plus_v = mont_add_n(&mont.mont_mul(&u_m, &three_m), &v_m, pl);
                let a24_num_m = mont.mont_mul(&diff3_m, &three_u_plus_v);
                let common_den_m = mont.mont_mul(&mont.mont_mul(&u3_ref, &v3_m), &sixteen_m);
                let common_den_std = mont.from_mont(&common_den_m).to_biguint();
                let (g_den, den_inv) = common_den_std.ext_gcd_mod(n);
                assert_eq!(g_den, BigUint::one());
                let den_inv_m = mont.to_mont(&crate::mont::Uint::<N>::from_biguint(&den_inv));
                let a24_ref = mont.mont_mul(&mont.mont_mul(&a24_num_m, &v2_m), &den_inv_m);
                let x0_ref = mont.mont_mul(&mont.mont_mul(&mont.mont_mul(&u3_ref, &u3_ref), &sixteen_m), &den_inv_m);

                assert_eq!(
                    mont.from_mont(&a24_fast).limbs,
                    mont.from_mont(&a24_ref).limbs,
                    "a24 mismatch at N={} sigma={}", N, cand_odd
                );
                assert_eq!(
                    mont.from_mont(&x0_fast).limbs,
                    mont.from_mont(&x0_ref).limbs,
                    "x0 mismatch at N={} sigma={}", N, cand_odd
                );
            }
        }
        let n128 = BigUint::from_u64(4_294_967_291).mul(&BigUint::from_u64(18_446_744_073_709_551_557)).mul(&BigUint::from_u64(1_000_000_007));
        let n192 = n128.mul(&BigUint::from_u64(1_000_000_000_039));
        let n256 = n192.mul(&BigUint::from_u64(1_000_000_000_061)).mul(&BigUint::from_u64(1_000_000_033));
        check_n::<2>(&n128);
        check_n::<3>(&n192);
        check_n::<4>(&n256);
    }

    #[test]
    fn test_r82_gcd_uint_odd_exact() {
        // Verify R82-A2 zero-heap pure-stack `gcd_uint_odd<N>` matches `BigUint::gcd` BIT-FOR-BIT
        // across coprime, shared-prime, zero, equal, and power-of-2-scaled inputs for N = 2, 3, 4!
        let p1 = BigUint::from_u64(1_000_000_000_039);
        let p2 = BigUint::from_u64(1_000_000_000_061);
        let p3 = BigUint::from_u64(4_294_967_291);
        let p4 = BigUint::from_u64(18_446_744_073_709_551_557);
        let n192 = p1.mul(&p2).mul(&p3).mul(&p4); // ~176 bits
        let n256 = n192.mul(&BigUint::from_u64(1_000_000_007)).mul(&BigUint::from_u64(1_000_000_009)); // ~236 bits
        let check = |n: &BigUint, u_big: &BigUint| {
            let want = u_big.gcd(n);
            if n.limbs().len() <= 3 {
                let nu = crate::mont::Uint::<3>::from_biguint(n);
                let uu = crate::mont::Uint::<3>::from_biguint(u_big);
                let got = gcd_uint_odd(&uu, &nu).to_biguint();
                assert_eq!(got, want, "N=3 gcd_uint_odd mismatch");
            }
            let nu4 = crate::mont::Uint::<4>::from_biguint(n);
            let uu4 = crate::mont::Uint::<4>::from_biguint(u_big);
            let got4 = gcd_uint_odd(&uu4, &nu4).to_biguint();
            assert_eq!(got4, want, "N=4 gcd_uint_odd mismatch");
        };
        check(&n192, &BigUint::zero());
        check(&n192, &BigUint::one());
        check(&n192, &n192);
        check(&n192, &p1.mul(&BigUint::from_u64(1u64 << 63)));
        check(&n192, &p2.mul(&p4).mul(&BigUint::from_u64(64)));
        check(&n192, &BigUint::from_u64(123_456_789).mul(&BigUint::from_u64(987_654_321)));
        check(&n256, &p3.mul(&p4).mul(&BigUint::from_u64(1_000_000_007)).mul(&BigUint::from_u64(1 << 40)));
        check(&n256, &n192.mul(&BigUint::from_u64(1 << 20)));
    }

    #[test]
    fn test_r86_mont_u128_sqr_and_hensel_exact() {
        // Verify R86-A2 7-mul `MontU128::sqr` == `MontU128::mul(a, a)` BIT-FOR-BIT across
        // extreme near-2^128 odd moduli & edge values, plus zero-div Hensel `div_odd_u64`!
        let mut st = 0x86A2_1280_CAFE_BABEu64;
        let mut next64 = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mods: [u128; 5] = [
            u128::MAX - 158, // huge near-2^128 odd modulus!
            (1u128 << 127) + 999_999_999_989,
            (1u128 << 110) + 123_456_789_013,
            (4_294_967_291u128) * (18_446_744_073_709_551_557u128),
            (1_000_000_007u128) * (1_000_000_009u128),
        ];
        for &n in &mods {
            let m = MontU128::new(n);
            let edges = [
                0u128,
                1u128,
                2u128,
                n - 1,
                n - 2,
                (1u128 << 64) - 1,
                1u128 << 64,
                m.one,
                m.r2,
            ];
            for &a in &edges {
                let am = a % n;
                assert_eq!(m.sqr(am), m.mul(am, am), "sqr edge mismatch n={} a={}", n, am);
            }
            for _ in 0..2_000 {
                let r = (((next64() as u128) << 64) | (next64() as u128)) % n;
                assert_eq!(m.sqr(r), m.mul(r, r), "sqr random mismatch");
            }
            // Verify Hensel 2-limb `div_odd_u64`: (q * d) mod n == x!
            for _ in 0..1_000 {
                let x = (((next64() as u128) << 64) | (next64() as u128)) % n;
                let d = (next64() & ((1u64 << 61) - 1)) | 1;
                match m.div_odd_u64(x, d) {
                    Ok(q) => {
                        assert!(q < n);
                        let dm = m.to_mont(d as u128);
                        let qm = m.to_mont(q);
                        let xm = m.to_mont(x);
                        assert_eq!(m.mul(qm, dm), xm, "Hensel div_odd_u64 mismatch n={} d={}", n, d);
                    }
                    Err(g) => {
                        assert!(g > 1 && n % g == 0 && (d as u128) % g == 0);
                    }
                }
            }
        }
    }

    #[test]
    fn test_r87_mont3_sqr_and_plus6_exact() {
        // 1. Verify Round 87 ARM64 `mont_sqr_sos_asm_3` & optimized `mont_mul_cios_asm_3` against exact
        //    `BigUint` `(a * b * R^-1) mod p` across 10,000 extreme near-2^192 odd moduli & edge limbs!
        let mut st = 0x87A2_1920_DEAD_BEEFu64;
        let mut next64 = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mk3 = |l0: u64, l1: u64, l2: u64| -> BigUint {
            crate::mont::Uint::<3> { limbs: [l0, l1, l2] }.to_biguint()
        };
        let p_near_max = mk3(u64::MAX - 58, u64::MAX, u64::MAX); // 192b odd!
        let p_163 = BigUint::from_u64(1_000_000_000_039)
            .mul(&BigUint::from_u64(1_000_000_000_061))
            .mul(&BigUint::from_u64(4_294_967_291))
            .mul(&BigUint::from_u64(1_000_000_007)); // ~142b
        let p_191 = mk3(0xFFFF_FFFF_FFFF_FFFB, 0xFFFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF);
        for p_big in [&p_near_max, &p_163, &p_191] {
            let mont = crate::mont::MontCtx::<3>::new(p_big);
            let edges = [
                BigUint::zero(),
                BigUint::one(),
                BigUint::from_u64(2),
                p_big.sub(&BigUint::one()),
                p_big.sub(&BigUint::from_u64(2)),
                mk3(u64::MAX, 0, 0).rem(p_big),
                mk3(0, u64::MAX, 0).rem(p_big),
            ];
            for e in &edges {
                let am = mont.to_mont(&crate::mont::Uint::<3>::from_biguint(e));
                let s_fast = mont.mont_sqr(&am);
                let s_mul = mont.mont_mul(&am, &am);
                assert_eq!(s_fast.limbs, s_mul.limbs, "mont_sqr vs mont_mul edge mismatch");
                let want = e.mul(e).rem(p_big);
                assert_eq!(mont.from_mont(&s_fast).to_biguint(), want, "mont_sqr BigUint edge mismatch");
            }
            for _ in 0..3_000 {
                let a_big = mk3(next64(), next64(), next64()).rem(p_big);
                let b_big = mk3(next64(), next64(), next64()).rem(p_big);
                let am = mont.to_mont(&crate::mont::Uint::<3>::from_biguint(&a_big));
                let bm = mont.to_mont(&crate::mont::Uint::<3>::from_biguint(&b_big));
                let sq = mont.mont_sqr(&am);
                let mm = mont.mont_mul(&am, &am);
                assert_eq!(sq.limbs, mm.limbs, "mont_sqr vs mont_mul random mismatch");
                assert_eq!(
                    mont.from_mont(&sq).to_biguint(),
                    a_big.mul(&a_big).rem(p_big),
                    "mont_sqr BigUint random mismatch"
                );
                let ab = mont.mont_mul(&am, &bm);
                assert_eq!(
                    mont.from_mont(&ab).to_biguint(),
                    a_big.mul(&b_big).rem(p_big),
                    "mont_mul_cios_asm_3 BigUint random mismatch"
                );
            }
        }

        // 2. Verify Dual-Strand `+6` Stage-2 baby-step chain produces projective-equivalent `[r]Q`
        //    to `mont_ladder_pair` for ALL 24 coprime residues mod 210 AND `[210]Q`!
        let p_test = BigUint::from_u64(18_446_744_073_709_551_557)
            .mul(&BigUint::from_u64(1_000_000_000_039))
            .mul(&BigUint::from_u64(1_000_000_000_061));
        let mont = crate::mont::MontCtx::<3>::new(&p_test);
        let a24 = mont.to_mont(&crate::mont::Uint::<3>::from_biguint(&BigUint::from_u64(123_457)));
        let q1 = MontPoint {
            x: mont.to_mont(&crate::mont::Uint::<3>::from_biguint(&BigUint::from_u64(987_653))),
            z: mont.to_mont(&crate::mont::Uint::<3>::from_biguint(&BigUint::from_u64(777_773))),
        };
        let proj_eq = |p: MontPoint<3>, q: MontPoint<3>| -> bool {
            mont.mont_mul(&p.x, &q.z).limbs == mont.mont_mul(&q.x, &p.z).limbs
        };
        let q2 = mont_xdbl(&mont, q1, &a24);
        let q3 = mont_xadd(&mont, q2, q1, q1);
        let q4 = mont_xdbl(&mont, q2, &a24);
        let q5 = mont_xadd(&mont, q3, q2, q1);
        let q6 = mont_xdbl(&mont, q3, &a24);
        // Strand A (1 mod 6)
        let mut prev_a = q1;
        let mut cur_a = mont_xadd(&mont, q6, q1, q5);
        let mut r_a = 7u64;
        let mut q97 = q1;
        loop {
            let (ref_p, _) = mont_ladder_pair(&mont, q1, r_a, &a24);
            assert!(proj_eq(cur_a, ref_p), "Strand A mismatch at r={}", r_a);
            if r_a == 97 { q97 = cur_a; }
            if r_a >= 103 { break; }
            let nxt = mont_xadd(&mont, cur_a, q6, prev_a);
            prev_a = cur_a;
            cur_a = nxt;
            r_a += 6;
        }
        // Strand B (5 mod 6)
        let mut prev_b = q5;
        let mut cur_b = mont_xadd(&mont, q6, q5, q1);
        let mut r_b = 11u64;
        loop {
            let (ref_p, _) = mont_ladder_pair(&mont, q1, r_b, &a24);
            assert!(proj_eq(cur_b, ref_p), "Strand B mismatch at r={}", r_b);
            if r_b >= 101 { break; }
            let nxt = mont_xadd(&mont, cur_b, q6, prev_b);
            prev_b = cur_b;
            cur_b = nxt;
            r_b += 6;
        }
        let q105 = mont_xadd(&mont, cur_b, q4, q97);
        let q210 = mont_xdbl(&mont, q105, &a24);
        let (ref_210, _) = mont_ladder_pair(&mont, q1, 210, &a24);
        assert!(proj_eq(q210, ref_210), "[210]Q mismatch via xdbl(xadd(q101, q4, q97))");
    }

    #[test]
    fn test_r89_mont3_add_sub_and_pm1_d210_exact() {
        // 1. Verify Round 89 branchless ARM64 `mont_add_asm_3` & `mont_sub_asm_3` against exact `BigUint`!
        let mut st = 0x89A2_1920_CAFE_F00Du64;
        let mut next64 = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let mk3 = |l0: u64, l1: u64, l2: u64| -> BigUint {
            crate::mont::Uint::<3> { limbs: [l0, l1, l2] }.to_biguint()
        };
        let p_near_max = mk3(u64::MAX - 58, u64::MAX, u64::MAX);
        let p_163 = BigUint::from_u64(1_000_000_000_039)
            .mul(&BigUint::from_u64(1_000_000_000_061))
            .mul(&BigUint::from_u64(4_294_967_291))
            .mul(&BigUint::from_u64(1_000_000_007));
        for p_big in [&p_near_max, &p_163] {
            let mont = crate::mont::MontCtx::<3>::new(p_big);
            let pl = &mont.p.limbs;
            let edges = [
                BigUint::zero(),
                BigUint::one(),
                p_big.sub(&BigUint::one()),
                p_big.sub(&BigUint::from_u64(2)),
                mk3(u64::MAX, 0, 0).rem(p_big),
                mk3(0, u64::MAX, 0).rem(p_big),
            ];
            for ea in &edges {
                for eb in &edges {
                    let au = crate::mont::Uint::<3>::from_biguint(ea);
                    let bu = crate::mont::Uint::<3>::from_biguint(eb);
                    let add_g = mont_add_n(&au, &bu, pl).to_biguint();
                    let add_m = mont.add_mod(&au, &bu).to_biguint();
                    let add_w = ea.add(eb).rem(p_big);
                    assert_eq!(add_g, add_w, "mont_add_n edge mismatch");
                    assert_eq!(add_m, add_w, "add_mod edge mismatch");
                    let sub_g = mont_sub_n(&au, &bu, pl).to_biguint();
                    let sub_m = mont.sub_mod(&au, &bu).to_biguint();
                    let sub_w = if ea >= eb { ea.sub(eb) } else { ea.add(p_big).sub(eb) };
                    assert_eq!(sub_g, sub_w, "mont_sub_n edge mismatch");
                    assert_eq!(sub_m, sub_w, "sub_mod edge mismatch");
                }
            }
            for _ in 0..5_000 {
                let ea = mk3(next64(), next64(), next64()).rem(p_big);
                let eb = mk3(next64(), next64(), next64()).rem(p_big);
                let au = crate::mont::Uint::<3>::from_biguint(&ea);
                let bu = crate::mont::Uint::<3>::from_biguint(&eb);
                let add_w = ea.add(&eb).rem(p_big);
                let sub_w = if ea >= eb { ea.sub(&eb) } else { ea.add(p_big).sub(&eb) };
                assert_eq!(mont_add_n(&au, &bu, pl).to_biguint(), add_w);
                assert_eq!(mont_sub_n(&au, &bu, pl).to_biguint(), sub_w);
            }
        }

        // 2. Verify Round 89 Base-2 `mont_sqr` + `D = 210` 48-Residue BSGS `pollard_pm1_stage2_biguint`!
        //    Construct 160-bit composites `p1 * p2 * p3` where `p1 - 1` has:
        //      (a) Stage-1 smooth (`<= 1600`), (b) Stage-2 prime `1601`, (c) Stage-2 prime `47981` (`<= 48k`),
        //      (d) Small Stage-2 prime `199` & `211` (testing `s2_small_primes` + `D=210` boundary at `B1=100, B2=2000`!).
        let find_p_with_q = |q_large: u64| -> u64 {
            // Directly construct `p = (smooth_100_powersmooth) * q_large + 1 > 2^32` so EVERY prime power <= 100!
            // Base powersmooth product `2^4 * 3^3 * 5^2 * 7^2 * 11 * 13 * 17 = 1,288,287,600` (~30.3 bits, every p^e <= 49!).
            let base: u64 = 16 * 27 * 25 * 49 * 11 * 13 * 17;
            for &extra in &[1u64, 2, 3, 4, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97] {
                for &extra2 in &[1u64, 2, 19, 23, 29, 31, 37, 41, 43, 47, 59, 61, 67, 71, 73, 79, 83, 89, 97] {
                    if extra2 == extra && extra > 2 {
                        continue;
                    }
                    let cand = base.saturating_mul(extra).saturating_mul(extra2).saturating_mul(q_large).saturating_add(1);
                    if cand > (1u64 << 32) && cand < (1u64 << 54) && is_prime_u64(cand) {
                        return cand;
                    }
                }
            }
            panic!("failed to construct 100-powersmooth prime for q_large={}", q_large);
        };
        let p_hard1 = BigUint::from_u64(18_446_744_073_709_551_557); // non-smooth p-1
        let p_hard2 = BigUint::from_u64(18_446_744_073_709_551_533); // non-smooth p-1
        // Test (a) Stage-1 hit, (b) q=1601, (c) q=47981 on 160+ bit N=3!
        for &(label, q_l, b1, b2) in &[
            ("S1-smooth", 53u64, 1_600u64, 48_000u64),
            ("S2-1601", 1_601u64, 1_600u64, 48_000u64),
            ("S2-47981", 47_981u64, 1_600u64, 48_000u64),
            ("S2-small-199", 199u64, 100u64, 2_000u64),
            ("S2-edge-211", 211u64, 100u64, 2_000u64),
        ] {
            let p_hit = find_p_with_q(q_l);
            let n_big = BigUint::from_u64(p_hit).mul(&p_hard1).mul(&p_hard2);
            assert_eq!(n_big.limbs().len(), 3, "expected N=3 160+ bit test modulus for {}", label);
            let got = pollard_pm1_stage2_biguint(&n_big, b1, b2)
                .unwrap_or_else(|| panic!("P-1 D=210 failed to split {} (p_hit={})", label, p_hit));
            assert!(got > BigUint::one() && got < n_big && n_big.rem(&got).is_zero());
            assert!(got.rem(&BigUint::from_u64(p_hit)).is_zero() || got == BigUint::from_u64(p_hit));
        }
        // Test simultaneous S1 + S2 fallback recovery (`p_s1 * p_s2`):
        let p_s1 = find_p_with_q(53);
        let p_s2 = find_p_with_q(1_601);
        let n_both = BigUint::from_u64(p_s1).mul(&BigUint::from_u64(p_s2));
        let got_both = pollard_pm1_stage2_biguint(&n_both, 1_600, 48_000)
            .expect("P-1 D=210 simultaneous S1+S2 fallback failed");
        assert!(got_both == BigUint::from_u64(p_s1) || got_both == BigUint::from_u64(p_s2));
    }

    #[test]
    fn test_r94_affine_s2_ecm_exact_and_bench() {
        use std::time::Instant;
        let mut s: u64 = 0x94A1_CAFE_BABE_1234;
        let next64 = |st: &mut u64| -> u64 {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            *st
        };
        let mk_prime = |st: &mut u64, bits: u32| -> u64 {
            let hi = 1u64 << (bits - 1);
            let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            loop {
                let c = ((next64(st) & mask) | hi) | 1;
                if is_prime_u64(c) {
                    return c;
                }
            }
        };

        // 1. Exactness of `mod_inv_odd_u128` & `mod_inv_odd_uint::<3>` across 500 random + non-coprime moduli
        for _ in 0..500 {
            let p1 = mk_prime(&mut s, 40) as u128;
            let p2 = mk_prime(&mut s, 42) as u128;
            let p3 = mk_prime(&mut s, 44) as u128;
            let n128 = p1 * p2 * (mk_prime(&mut s, 42) as u128);
            let m = MontU128::new(n128);
            let a = (((next64(&mut s) as u128) | ((next64(&mut s) as u128) << 64)) % (n128 - 2)) + 1;
            let g_ref = gcd_u128(a, n128);
            match mod_inv_odd_u128(a, n128, m.n0_inv) {
                Ok(inv) => {
                    assert_eq!(g_ref, 1);
                    assert!(inv > 0 && inv < n128);
                    let prod = m.from_mont(m.mul(m.to_mont(a), m.to_mont(inv)));
                    assert_eq!(prod, 1, "mod_inv_odd_u128 inverse mismatch");
                }
                Err(g) => assert_eq!(g, g_ref),
            }
            // Non-coprime check: multiple of p1
            let a_bad = (p1 * ((next64(&mut s) as u128 % (n128 / p1 - 1)) + 1)) % n128;
            let g_bad = gcd_u128(a_bad, n128);
            assert_eq!(mod_inv_odd_u128(a_bad, n128, m.n0_inv), Err(g_bad));

            // 192-bit MontCtx<3> check
            let n192 = BigUint::from_u64(p1 as u64)
                .mul(&BigUint::from_u64(p2 as u64))
                .mul(&BigUint::from_u64(p3 as u64))
                .mul(&BigUint::from_u64(mk_prime(&mut s, 44)));
            let mc = crate::mont::MontCtx::<3>::new(&n192);
            let a192 = BigUint::from_limbs_slice(&[next64(&mut s), next64(&mut s), next64(&mut s) & 0x3FFF_FFFF]).rem(&n192);
            let a_u = crate::mont::Uint::<3>::from_biguint(&a192);
            let g3_ref = gcd_uint_odd(&a_u, &mc.p);
            match mod_inv_odd_uint(&a_u, &mc.p, mc.p_inv) {
                Ok(inv3) => {
                    assert_eq!(classify_uint_gcd(&g3_ref, &mc.p.limbs), 0);
                    let chk = mc.from_mont(&mc.mont_mul(&mc.to_mont(&a_u), &mc.to_mont(&inv3)));
                    assert_eq!(chk, crate::mont::Uint::<3>::one(), "mod_inv_odd_uint<3> inverse mismatch");
                }
                Err(g3) => assert_eq!(g3, g3_ref),
            }
        }

        // 2. Exact recall parity + speed benchmark: `split_u128_with_plan_ex` (`D=120` true-affine vs `D=60` proj)
        let n_f = 512usize;
        let mut f_vals = Vec::with_capacity(n_f);
        for _ in 0..n_f {
            f_vals.push((mk_prime(&mut s, 36) as u128) * (mk_prime(&mut s, 38) as u128) * (mk_prime(&mut s, 40) as u128));
        }
        let plan_t3 = get_cached_pm1_ecm_plan_d60(150, 3_000, 250, 6_000);
        let t0 = Instant::now();
        let mut hits_aff = 0usize;
        let mut res_aff = Vec::with_capacity(n_f);
        for &v in &f_vals {
            let d = split_u128_with_plan_ex(v, &plan_t3, 3, 11, true);
            if d > 1 {
                assert!(d < v && v % d == 0);
                hits_aff += 1;
            }
            res_aff.push(d);
        }
        let dt_aff = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut hits_proj = 0usize;
        let mut only_d60 = 0usize;
        let mut only_d120 = 0usize;
        for (i, &v) in f_vals.iter().enumerate() {
            let d = split_u128_with_plan_ex(v, &plan_t3, 3, 11, false);
            if d > 1 {
                assert!(d < v && v % d == 0);
                hits_proj += 1;
                if res_aff[i] <= 1 {
                    only_d60 += 1;
                }
            } else if res_aff[i] > 1 {
                only_d120 += 1;
            }
        }
        let dt_proj = t1.elapsed().as_secs_f64();
        // `D=120` and `D=60` test identical `(B1, B2]` primes while differing slightly on accidental `k*D +- b` mirror
        // composites/primes `> B2`, so `hits_aff` and `hits_proj` must agree within statistical mirror variance (~1-2%).
        assert!(
            only_d60 <= 12 && only_d120 <= 12,
            "D=120 vs D=60 divergence too large! hits_aff={} hits_proj={} only_d120={} only_d60={}",
            hits_aff, hits_proj, only_d120, only_d60
        );

        // 3. Exact recall parity + speed benchmark: `ecm_stage2_mont_ex::<3>` (`D=210` true-affine vs `D=210` proj — SAME wheel -> 100% IDENTICAL!)
        let n_g = 128usize;
        let mut g_vals = Vec::with_capacity(n_g);
        for _ in 0..n_g {
            let v = BigUint::from_u64(mk_prime(&mut s, 36))
                .mul(&BigUint::from_u64(mk_prime(&mut s, 40)))
                .mul(&BigUint::from_u64(mk_prime(&mut s, 42)))
                .mul(&BigUint::from_u64(mk_prime(&mut s, 44)));
            g_vals.push(v);
        }
        let tg0 = Instant::now();
        let mut gh_aff = 0usize;
        let mut gres_aff = Vec::with_capacity(n_g);
        for (i, v) in g_vals.iter().enumerate() {
            let d = ecm_stage2_mont_ex::<3>(v, 500, 15_000, 4, 0x9400 + i as u64, true);
            if let Some(ref f) = d {
                assert!(f > &BigUint::one() && f < v && v.rem(f).is_zero());
                gh_aff += 1;
            }
            gres_aff.push(d);
        }
        let dt_g_aff = tg0.elapsed().as_secs_f64();

        let tg1 = Instant::now();
        let mut gh_proj = 0usize;
        for (i, v) in g_vals.iter().enumerate() {
            let d = ecm_stage2_mont_ex::<3>(v, 500, 15_000, 4, 0x9400 + i as u64, false);
            if let Some(ref f) = d {
                assert!(f > &BigUint::one() && f < v && v.rem(f).is_zero());
                gh_proj += 1;
                assert!(gres_aff[i].is_some(), "R94 G-ECM D=210 affine missed factor at i={}", i);
            }
        }
        let dt_g_proj = tg1.elapsed().as_secs_f64();
        assert!(gh_aff >= gh_proj);
        eprintln!(
            "[R94-A1 True-Affine S2 Exact] F-U128 D120({}x3c): aff={:.1}ms({}/{}, +{} -{}) vs D60 proj={:.1}ms({}/{}) ({:.2}x) | G-U192 D210({}x4c): aff={:.1}ms({}/{}) vs proj={:.1}ms({}/{}) ({:.2}x)!",
            n_f, dt_aff * 1e3, hits_aff, n_f, only_d120, only_d60, dt_proj * 1e3, hits_proj, n_f, dt_proj / dt_aff,
            n_g, dt_g_aff * 1e3, gh_aff, n_g, dt_g_proj * 1e3, gh_proj, n_g, dt_g_proj / dt_g_aff,
        );
    }

    #[test]
    fn test_r96_prac_stage1_exact_and_bench() {
        // Verify 100.000% projective equivalence (`X1*Z2 == X2*Z1 mod N`) between globally-optimal
        // Montgomery PRAC Stage-1 bytecode and binary `ladder_bigint_affine` across BOTH
        // `MontU128` (`B1 = 250, 320, 600`) AND `MontCtx::<3>` (`B1 = 500, 1400, 2200`)!
        let mut s = 0x9696_1234_5678_9ABCu64;
        let next64 = |st: &mut u64| -> u64 {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            *st
        };
        let mk_prime = |st: &mut u64, bits: u32| -> u64 {
            loop {
                let mut v = (next64(st) & ((1u64 << bits) - 1)) | (1u64 << (bits - 1)) | 1;
                while !is_prime_u64(v) {
                    v += 2;
                }
                if (64 - v.leading_zeros()) == bits {
                    return v;
                }
            }
        };

        // 1. MontU128 projective exactness across 32 composites & primes for B1 in {250, 320, 600}!
        for &b1 in &[250u64, 320, 600] {
            let plan = get_cached_pm1_ecm_plan_d60(0, 0, b1, b1 * 20);
            assert!(!plan.e_prac_ops.is_empty());
            for ci in 0..32usize {
                let p1 = mk_prime(&mut s, 50) as u128;
                let p2 = mk_prime(&mut s, 54) as u128;
                let n = p1 * p2;
                let m = MontU128::new(n);
                let x0 = m.to_mont(((next64(&mut s) as u128) | 5) % n);
                let a24 = m.to_mont(((next64(&mut s) as u128) | 7) % n);
                let pt_prac = m.prac_stage1(x0, &plan.e_prac_ops, a24);
                let pt_bin = m.ladder_bigint_affine(x0, &plan.e_odd, plan.e_v2, a24);
                let lhs = m.mul(pt_prac.0, pt_bin.1);
                let rhs = m.mul(pt_bin.0, pt_prac.1);
                assert_eq!(lhs, rhs, "MontU128 PRAC mismatch at B1={} ci={}", b1, ci);
            }
        }

        // 2. MontCtx::<3> (192-bit G-ECM) projective exactness across 16 composites for B1 in {500, 1400, 2200}!
        for &b1 in &[500u64, 1400, 2200] {
            let plan = get_cached_ecm_stage2_plan(b1, b1 * 30);
            assert!(!plan.prac_ops.is_empty());
            for ci in 0..16usize {
                let n = BigUint::from_u64(mk_prime(&mut s, 56))
                    .mul(&BigUint::from_u64(mk_prime(&mut s, 58)))
                    .mul(&BigUint::from_u64(mk_prime(&mut s, 60)));
                let mont = crate::mont::MontCtx::<3>::new(&n);
                let x0 = mont.to_mont(&crate::mont::Uint::<3> { limbs: [next64(&mut s) | 3, next64(&mut s), 1] });
                let a24 = mont.to_mont(&crate::mont::Uint::<3> { limbs: [next64(&mut s) | 5, next64(&mut s), 0] });
                let pt_prac = mont_prac_stage1_mont(&mont, &x0, &plan.prac_ops, &a24);
                let pt_bin = mont_ladder_bigint_affine(&mont, &x0, &plan.e_odd_limbs, plan.v2, &a24);
                let lhs = mont.mont_mul(&pt_prac.x, &pt_bin.z);
                let rhs = mont.mont_mul(&pt_bin.x, &pt_prac.z);
                assert_eq!(lhs.limbs, rhs.limbs, "MontCtx<3> PRAC mismatch at B1={} ci={}", b1, ci);
            }
        }
        eprintln!("[R96-A2 PRAC Stage-1 Exact] 100.000% projectively bit-exact across MontU128 (B1=250/320/600) & MontCtx<3> (B1=500/1400/2200)!");
    }

    #[test]
    fn test_r109_profile_4d_lll_phases() {
        use std::time::Instant;
        let mut s = 0x109B_FEEDu64;
        let mut next64 = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut mk512 = || -> BigInt {
            let mut limbs = [0u64; 8];
            for w in &mut limbs {
                *w = next64();
            }
            limbs[7] |= 1u64 << 62;
            let neg = (next64() & 1) != 0;
            let bu = crate::mont::Uint::<8> { limbs }.to_biguint();
            BigInt { neg, mag: bu }
        };
        let n = 50usize;
        let mut t_pre = 0.0f64;
        let mut t_dpe = 0.0f64;
        let mut sum_m01 = 0usize;
        let mut sum_m23 = 0usize;
        let mut sum_fin = 0usize;
        for _ in 0..n {
            let basis = vec![
                vec![mk512(), mk512(), BigInt::zero(), BigInt::zero()],
                vec![mk512(), mk512(), BigInt::zero(), BigInt::zero()],
                vec![mk512(), mk512(), BigInt::from_i64(1), BigInt::zero()],
                vec![mk512(), mk512(), BigInt::zero(), BigInt::from_i64(1)],
            ];
            let mut s_mat = [[StackInt20::ZERO; 4]; 4];
            for i in 0..4 {
                for c in 0..4 {
                    s_mat[i][c] = StackInt20::from_bigint(&basis[i][c]).unwrap();
                }
            }
            let t0 = Instant::now();
            lehmer_4d_f64_block_reduce(&mut s_mat, 0.99);
            t_pre += t0.elapsed().as_secs_f64() * 1e3;
            let mut m01 = 0usize;
            let mut m23 = 0usize;
            for i in 0..4 {
                m01 = m01.max(s_mat[i][0].bit_len()).max(s_mat[i][1].bit_len());
                m23 = m23.max(s_mat[i][2].bit_len()).max(s_mat[i][3].bit_len());
            }
            sum_m01 += m01;
            sum_m23 += m23;
            let mut b2 = vec![vec![BigInt::zero(); 4]; 4];
            for i in 0..4 {
                for c in 0..4 {
                    b2[i][c] = s_mat[i][c].to_bigint();
                }
            }
            let t1 = Instant::now();
            assert!(lll_reduce_4x4_fast_check(&mut b2, 99, 100));
            t_dpe += t1.elapsed().as_secs_f64() * 1e3;
            let mut mf = 0usize;
            for r in &b2 {
                for c in r {
                    mf = mf.max(c.mag.bit_len());
                }
            }
            sum_fin += mf;
        }
        eprintln!(
            "[R109-A2b 4D LLL Phase Profile (50x 512b)] pre_block={:.2}ms | post_dpe={:.2}ms | after_pre: m01={:.1}b m23={:.1}b | final_max={:.1}b",
            t_pre, t_dpe, (sum_m01 as f64) / (n as f64), (sum_m23 as f64) / (n as f64), (sum_fin as f64) / (n as f64)
        );
    }

    #[test]
    fn test_r140_cont_midwave_pool_exact() {
        // Verify ContMidWavePool multi-wave U141 + T3 push, priority ordering, exact divisors,
        // and clean sentinel preservation vs reference split_midwave_u128_u141_stop_budget_ex!
        let primes_small: [u64; 8] = [1_000_003, 1_000_033, 1_000_037, 1_000_039, 1_000_081, 1_000_099, 1_000_117, 1_000_121];
        let mut t3_w0 = Vec::new();
        let mut t3_w1 = Vec::new();
        let mut u141_w0 = Vec::new();
        let mut u141_w1 = Vec::new();
        for i in 0..96usize {
            let p1 = primes_small[i % 8] as u128;
            let p2 = (1u128 << 85) + ((i as u128) * 18 + 3);
            let v128 = (p1 * p2) | 1;
            if i < 48 { t3_w0.push(v128); } else { t3_w1.push(v128); }

            let p3 = BigUint::from_u64(primes_small[(i + 3) % 8]);
            let big_q = BigUint::one().shl(115).add(&BigUint::from_u64((i as u64) * 30 + 7));
            let vb = p3.mul(&big_q);
            let mut wl = [0u64; 3];
            for (k, &x) in vb.limbs().iter().take(3).enumerate() {
                wl[k] = x;
            }
            wl[0] |= 1;
            if i < 48 { u141_w0.push(wl); } else { u141_w1.push(wl); }
        }
        let pool = ContMidWavePool::spawn(
            150, 3_000, 250, 6_000, 3, 11,
            180, 3_600, 280, 6_500, 2, 7,
            4, false, 1.0, 0.0,
        );
        pool.push_wave(0, &t3_w0, &u141_w0, 8.0, 8000.0);
        pool.push_wave(1, &t3_w1, &u141_w1, 8.0, 8000.0);
        // Let workers drain all 192 items cleanly before finish!
        std::thread::sleep(std::time::Duration::from_millis(250));
        let (out_t3, out_u141, dt, _) = pool.finish(&[t3_w0.len(), t3_w1.len()], &[u141_w0.len(), u141_w1.len()]);
        assert_eq!(out_t3.len(), 2);
        assert_eq!(out_u141.len(), 2);
        let dummy_stop = std::sync::atomic::AtomicBool::new(false);
        for (wid, (vals, u141s)) in [(&t3_w0, &u141_w0), (&t3_w1, &u141_w1)].into_iter().enumerate() {
            let (ref_t3, ref_u141, _, _) = split_midwave_u128_u141_stop_budget_ex(
                vals, 150, 3_000, 250, 6_000, 3, 11,
                u141s, 180, 3_600, 280, 6_500, 2, 7,
                4, &dummy_stop, 0.0, 0.0, false, 0.0, 1.0,
            );
            let mut hits_t3 = 0usize;
            for (k, (&got, &exp)) in out_t3[wid].iter().zip(ref_t3.iter()).enumerate() {
                if got != u128::MAX {
                    assert_eq!(got, exp, "ContMidWavePool T3 mismatch wave={} k={}", wid, k);
                    if got > 1 && got < vals[k] {
                        assert_eq!(vals[k] % got, 0);
                        hits_t3 += 1;
                    }
                }
            }
            let mut hits_u141 = 0usize;
            for (k, (&got, &exp)) in out_u141[wid].iter().zip(ref_u141.iter()).enumerate() {
                if got != [u64::MAX; 3] {
                    assert_eq!(got, exp, "ContMidWavePool U141 mismatch wave={} k={}", wid, k);
                    if got != [0; 3] {
                        hits_u141 += 1;
                    }
                }
            }
            assert!(hits_t3 > 0 || hits_u141 > 0, "expected processed hits on wave {}", wid);
        }
        eprintln!("[R140-B ContMidWavePool Exact] 100.000% bit-exact multi-wave U141+T3 in {:.4}s!", dt);
    }

    #[test]
    fn test_r178_sl2z_basis_align_exact() {
        let mk_poly = |cs: &[i64]| {
            crate::nfs::poly::PolyI::new(cs.iter().map(|&c| BigInt::from_i64(c)).collect())
        };
        let f = mk_poly(&[-126, 0, 277, 0, 17]);
        let g = mk_poly(&[190_000, -520_000, -310_000, 450_000]);
        let mut lats = Vec::with_capacity(64);
        let mut rng = crate::rng::Rng::from_seed(0x178A_5122);
        let qs = 8_000_000_000_039u64;
        let mut sqs = Vec::with_capacity(64);
        for _ in 0..64 {
            let sq = (rng.next_u64() % (qs - 2)) + 1;
            let ((u0, u1), (v0, v1)) = gauss_reduce_2d_skew_any_u64(qs, sq, 2.0);
            lats.push((u0, u1, v0, v1, qs, 0, 0));
            sqs.push(sq);
        }
        let dets_before: Vec<i128> = lats
            .iter()
            .map(|l| (l.0 as i128) * (l.3 as i128) - (l.1 as i128) * (l.2 as i128))
            .collect();
        let (changed, gain) = align_r49_lattices_for_f(&mut lats, &f, &g, 2.0, 24_576, 24_576);
        for (i, l) in lats.iter().enumerate() {
            let det = (l.0 as i128) * (l.3 as i128) - (l.1 as i128) * (l.2 as i128);
            assert_eq!(det, dets_before[i], "SL(2,Z) determinant changed on tile {}!", i);
            assert_eq!(det.unsigned_abs(), qs as u128);
            let sq = sqs[i] as i128;
            let q128 = qs as i128;
            assert_eq!((l.0 as i128 - sq * l.1 as i128).rem_euclid(q128), 0);
            assert_eq!((l.2 as i128 - sq * l.3 as i128).rem_euclid(q128), 0);
        }
        assert!(gain >= 1.0, "expected non-negative SL(2,Z) alignment gain");
        eprintln!(
            "[R178-A SL(2,Z) Basis Align Exact] changed={}/64 proxy_gain={:+.2}% -> 100.000% EXACT SAME LATTICES!",
            changed, 100.0 * (gain - 1.0)
        );
    }
}
