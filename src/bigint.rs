use std::cmp::Ordering;
use std::fmt;

use crate::rng::Rng;

/// Arbitrary-precision unsigned integer (little-endian 64-bit limbs, no trailing zeros).
/// Used for CLI parsing/formatting, initialization, exponent arithmetic mod q, and verification.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    pub fn from_u128(v: u128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v <= u64::MAX as u128 {
            Self {
                limbs: vec![v as u64],
            }
        } else {
            Self {
                limbs: vec![v as u64, (v >> 64) as u64],
            }
        }
    }

    pub fn from_limbs_slice(slice: &[u64]) -> Self {
        let mut s = Self {
            limbs: slice.to_vec(),
        };
        s.normalize();
        s
    }

    #[inline]
    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    #[inline]
    pub fn is_odd(&self) -> bool {
        !self.limbs.is_empty() && (self.limbs[0] & 1) == 1
    }

    #[inline]
    pub fn is_even(&self) -> bool {
        !self.is_odd()
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    #[inline]
    pub fn bit(&self, idx: usize) -> bool {
        let limb = idx / 64;
        if limb >= self.limbs.len() {
            return false;
        }
        ((self.limbs[limb] >> (idx % 64)) & 1) != 0
    }

    pub fn to_u64(&self) -> Option<u64> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0]),
            _ => None,
        }
    }

    pub fn to_f64(&self) -> f64 {
        let mut acc = 0.0f64;
        for &limb in self.limbs.iter().rev() {
            acc = acc * 18446744073709551616.0 + (limb as f64);
        }
        acc
    }

    #[inline]
    pub fn to_u128(&self) -> Option<u128> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0] as u128),
            2 => Some((self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64)),
            _ => None,
        }
    }

    #[inline]
    pub fn trailing_zeros(&self) -> usize {
        for (i, &w) in self.limbs.iter().enumerate() {
            if w != 0 {
                return i * 64 + (w.trailing_zeros() as usize);
            }
        }
        0
    }

    #[inline]
    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    /// Parse decimal or hexadecimal (`0x` / `0X` prefix) unsigned integer, ignoring `_` separators.
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if s.is_empty() {
            return Err("empty integer string".to_string());
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Self::parse_hex(hex)
        } else {
            Self::parse_dec(s)
        }
    }

    pub fn parse_hex(s: &str) -> Result<Self, String> {
        let clean: Vec<u8> = s
            .bytes()
            .filter(|&b| b != b'_')
            .collect();
        if clean.is_empty() {
            return Err("empty hex integer".to_string());
        }
        let mut limbs = Vec::with_capacity((clean.len() + 15) / 16);
        let mut i = clean.len();
        while i > 0 {
            let start = i.saturating_sub(16);
            let mut val = 0u64;
            for &b in &clean[start..i] {
                let d = match b {
                    b'0'..=b'9' => (b - b'0') as u64,
                    b'a'..=b'f' => (b - b'a' + 10) as u64,
                    b'A'..=b'F' => (b - b'A' + 10) as u64,
                    _ => return Err(format!("invalid hex character '{}'", b as char)),
                };
                val = (val << 4) | d;
            }
            limbs.push(val);
            i = start;
        }
        let mut res = Self { limbs };
        res.normalize();
        Ok(res)
    }

    pub fn parse_dec(s: &str) -> Result<Self, String> {
        let clean: Vec<u8> = s
            .bytes()
            .filter(|&b| b != b'_')
            .collect();
        if clean.is_empty() {
            return Err("empty decimal integer".to_string());
        }
        let mut res = Self::zero();
        // Process 19 decimal digits at a time (10^19 < 2^64)
        let mut idx = 0;
        while idx < clean.len() {
            let end = (idx + 19).min(clean.len());
            let mut chunk: u64 = 0;
            let mut mul: u64 = 1;
            for &b in &clean[idx..end] {
                if !b.is_ascii_digit() {
                    return Err(format!("invalid decimal character '{}'", b as char));
                }
                chunk = chunk * 10 + (b - b'0') as u64;
                mul *= 10;
            }
            res.mul_u64_add_u64_in_place(mul, chunk);
            idx = end;
        }
        Ok(res)
    }

    pub fn to_hex(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut out = String::with_capacity(self.limbs.len() * 16);
        let top = self.limbs.len() - 1;
        out.push_str(&format!("{:x}", self.limbs[top]));
        for i in (0..top).rev() {
            out.push_str(&format!("{:016x}", self.limbs[i]));
        }
        out
    }

    pub fn to_dec(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        const BASE: u64 = 10_000_000_000_000_000_000; // 10^19
        let mut tmp = self.clone();
        let mut chunks = Vec::new();
        while !tmp.is_zero() {
            let rem = tmp.div_rem_u64_in_place(BASE);
            chunks.push(rem);
        }
        let mut out = String::with_capacity(chunks.len() * 19);
        if let Some(&top) = chunks.last() {
            out.push_str(&format!("{}", top));
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                out.push_str(&format!("{:019}", c));
            }
        }
        out
    }

    pub fn mul_u64_add_u64_in_place(&mut self, mul: u64, add: u64) {
        if self.is_zero() {
            if add != 0 {
                self.limbs.push(add);
            }
            return;
        }
        let mut carry = add as u128;
        let m = mul as u128;
        for limb in &mut self.limbs {
            let prod = (*limb as u128) * m + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            self.limbs.push(carry as u64);
        }
        self.normalize();
    }

    pub fn rem_u64(&self, d: u64) -> u64 {
        debug_assert!(d != 0, "division by zero");
        match self.limbs.len() {
            0 => 0,
            1 => self.limbs[0] % d,
            _ => {
                let d128 = d as u128;
                let mut rem: u128 = 0;
                for &limb in self.limbs.iter().rev() {
                    let cur = (rem << 64) | (limb as u128);
                    rem = cur % d128;
                }
                rem as u64
            }
        }
    }

    pub fn div_rem_u64_in_place(&mut self, d: u64) -> u64 {
        assert!(d != 0, "division by zero");
        let d128 = d as u128;
        let mut rem: u128 = 0;
        for limb in self.limbs.iter_mut().rev() {
            let cur = (rem << 64) | (*limb as u128);
            *limb = (cur / d128) as u64;
            rem = cur % d128;
        }
        self.normalize();
        rem as u64
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry: u128 = 0;
        for i in 0..len {
            let a = *self.limbs.get(i).unwrap_or(&0) as u128;
            let b = *rhs.limbs.get(i).unwrap_or(&0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    pub fn add_u64(&self, rhs: u64) -> Self {
        let mut out = self.clone();
        out.mul_u64_add_u64_in_place(1, rhs);
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.checked_sub(rhs).expect("BigUint underflow in sub")
    }

    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        if self < rhs {
            return None;
        }
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow: i128 = 0;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as i128;
            let b = *rhs.limbs.get(i).unwrap_or(&0) as i128;
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u64);
        }
        debug_assert_eq!(borrow, 0);
        let mut r = Self { limbs: out };
        r.normalize();
        Some(r)
    }

    fn mul_schoolbook(a: &[u64], b: &[u64]) -> Vec<u64> {
        let n = a.len();
        let m = b.len();
        let mut out = vec![0u64; n + m];
        for i in 0..n {
            let ai = a[i] as u128;
            if ai == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            for j in 0..m {
                let prod = (out[i + j] as u128) + ai * (b[j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + m] = carry as u64;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn mul_karatsuba_slices(a: &[u64], b: &[u64]) -> Self {
        let mut a = a;
        while a.last() == Some(&0) {
            a = &a[..a.len() - 1];
        }
        let mut b = b;
        while b.last() == Some(&0) {
            b = &b[..b.len() - 1];
        }
        if a.is_empty() || b.is_empty() {
            return Self::zero();
        }
        let n = a.len();
        let m = b.len();
        if n < 48 || m < 48 {
            return Self {
                limbs: Self::mul_schoolbook(a, b),
            };
        }
        let split = (n.max(m) + 1) / 2;
        if n <= split {
            // Unbalanced: split `b` into chunks of `split` limbs
            let b_lo = &b[..split];
            let b_hi = &b[split..];
            let p0 = Self::mul_karatsuba_slices(a, b_lo);
            let p1 = Self::mul_karatsuba_slices(a, b_hi);
            return p0.add(&p1.shl(split * 64));
        }
        if m <= split {
            let a_lo = &a[..split];
            let a_hi = &a[split..];
            let p0 = Self::mul_karatsuba_slices(a_lo, b);
            let p1 = Self::mul_karatsuba_slices(a_hi, b);
            return p0.add(&p1.shl(split * 64));
        }
        let a_lo = Self::from_limbs_slice(&a[..split]);
        let a_hi = Self::from_limbs_slice(&a[split..]);
        let b_lo = Self::from_limbs_slice(&b[..split]);
        let b_hi = Self::from_limbs_slice(&b[split..]);

        let z0 = Self::mul_karatsuba_slices(&a_lo.limbs, &b_lo.limbs);
        let z2 = Self::mul_karatsuba_slices(&a_hi.limbs, &b_hi.limbs);
        let sa = a_lo.add(&a_hi);
        let sb = b_lo.add(&b_hi);
        let z1 = Self::mul_karatsuba_slices(&sa.limbs, &sb.limbs)
            .sub(&z0)
            .sub(&z2);
        z0.add(&z1.shl(split * 64)).add(&z2.shl(split * 128))
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        if self.limbs.len() >= 48 && rhs.limbs.len() >= 48 {
            return Self::mul_karatsuba_slices(&self.limbs, &rhs.limbs);
        }
        Self {
            limbs: Self::mul_schoolbook(&self.limbs, &rhs.limbs),
        }
    }

    pub fn mul_u64(&self, rhs: u64) -> Self {
        if self.is_zero() || rhs == 0 {
            return Self::zero();
        }
        let mut out = self.clone();
        out.mul_u64_add_u64_in_place(rhs, 0);
        out
    }

    pub fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    pub fn shr(&self, bits: usize) -> Self {
        let word_shift = bits / 64;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let bit_shift = bits % 64;
        let new_len = self.limbs.len() - word_shift;
        let mut out = vec![0u64; new_len];
        if bit_shift == 0 {
            out.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            for i in 0..new_len {
                let lo = self.limbs[word_shift + i] >> bit_shift;
                let hi = if word_shift + i + 1 < self.limbs.len() {
                    self.limbs[word_shift + i + 1] << (64 - bit_shift)
                } else {
                    0
                };
                out[i] = lo | hi;
            }
        }
        let mut r = Self { limbs: out };
        r.normalize();
        r
    }

    /// Knuth Algorithm D unsigned division with remainder.
    pub fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        assert!(!rhs.is_zero(), "BigUint division by zero");
        match self.cmp(rhs) {
            Ordering::Less => return (Self::zero(), self.clone()),
            Ordering::Equal => return (Self::one(), Self::zero()),
            Ordering::Greater => {}
        }
        if rhs.limbs.len() == 1 {
            let mut q = self.clone();
            let rem = q.div_rem_u64_in_place(rhs.limbs[0]);
            return (q, Self::from_u64(rem));
        }

        let n = rhs.limbs.len();
        let m = self.limbs.len() - n;

        // D1. Normalize so top bit of v[n-1] is 1.
        let shift = rhs.limbs[n - 1].leading_zeros() as usize;
        let mut v = vec![0u64; n];
        if shift == 0 {
            v.copy_from_slice(&rhs.limbs);
        } else {
            let mut carry = 0u64;
            for i in 0..n {
                v[i] = (rhs.limbs[i] << shift) | carry;
                carry = rhs.limbs[i] >> (64 - shift);
            }
        }

        let mut u = vec![0u64; self.limbs.len() + 1];
        if shift == 0 {
            u[..self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for i in 0..self.limbs.len() {
                u[i] = (self.limbs[i] << shift) | carry;
                carry = self.limbs[i] >> (64 - shift);
            }
            u[self.limbs.len()] = carry;
        }

        let mut q = vec![0u64; m + 1];
        let vn1 = v[n - 1] as u128;
        let vn2 = v[n - 2] as u128;
        const B: u128 = 1u128 << 64;

        // D2..D7. Loop j from m down to 0.
        for j in (0..=m).rev() {
            // D3. Calculate qhat and rhat.
            let (mut qhat, mut rhat) = if (u[j + n] as u128) >= vn1 {
                (B - 1, (u[j + n - 1] as u128) + vn1)
            } else {
                let num = ((u[j + n] as u128) << 64) | (u[j + n - 1] as u128);
                (num / vn1, num % vn1)
            };
            while rhat < B && qhat * vn2 > (rhat << 64) + (u[j + n - 2] as u128) {
                qhat -= 1;
                rhat += vn1;
            }

            // D4. Multiply and subtract: u[j..=j+n] -= qhat * v[0..n].
            let mut borrow: u128 = 0;
            for i in 0..n {
                let p = qhat * (v[i] as u128) + borrow;
                let p_lo = p as u64;
                let p_hi = p >> 64;
                let (diff, b) = u[j + i].overflowing_sub(p_lo);
                u[j + i] = diff;
                borrow = p_hi + (b as u128);
            }
            let top_u = u[j + n] as u128;
            let negative = top_u < borrow;
            if negative {
                u[j + n] = (B + top_u - borrow) as u64;
            } else {
                u[j + n] = (top_u - borrow) as u64;
            }

            // D5/D6. Test remainder; if negative, add back.
            q[j] = qhat as u64;
            if negative {
                q[j] = q[j].wrapping_sub(1);
                let mut carry: u128 = 0;
                for i in 0..n {
                    let s = (u[j + i] as u128) + (v[i] as u128) + carry;
                    u[j + i] = s as u64;
                    carry = s >> 64;
                }
                u[j + n] = u[j + n].wrapping_add(carry as u64);
            }
        }

        // D8. Unnormalize remainder u[0..n] >> shift.
        let mut r = vec![0u64; n];
        if shift == 0 {
            r.copy_from_slice(&u[..n]);
        } else {
            for i in 0..n {
                let lo = u[i] >> shift;
                let hi = if i + 1 < n {
                    u[i + 1] << (64 - shift)
                } else {
                    0
                };
                r[i] = lo | hi;
            }
        }

        let mut q_big = Self { limbs: q };
        q_big.normalize();
        let mut r_big = Self { limbs: r };
        r_big.normalize();
        (q_big, r_big)
    }

    pub fn rem(&self, rhs: &Self) -> Self {
        self.div_rem(rhs).1
    }

    pub fn mod_add(&self, rhs: &Self, m: &Self) -> Self {
        let mut s = self.add(rhs);
        if &s >= m {
            s = s.sub(m);
            if &s >= m {
                s = s.rem(m);
            }
        }
        s
    }

    pub fn mod_sub(&self, rhs: &Self, m: &Self) -> Self {
        let a = if self >= m { self.rem(m) } else { self.clone() };
        let b = if rhs >= m { rhs.rem(m) } else { rhs.clone() };
        if a >= b {
            a.sub(&b)
        } else {
            a.add(m).sub(&b)
        }
    }

    pub fn mod_mul(&self, rhs: &Self, m: &Self) -> Self {
        self.mul(rhs).rem(m)
    }

    /// Modular exponentiation `self^exp mod m`.
    pub fn mod_pow(&self, exp: &Self, m: &Self) -> Self {
        if m.is_one() {
            return Self::zero();
        }
        let mut result = Self::one();
        let mut base = self.rem(m);
        let bits = exp.bit_len();
        for i in 0..bits {
            if exp.bit(i) {
                result = result.mod_mul(&base, m);
            }
            if i + 1 < bits {
                base = base.mod_mul(&base, m);
            }
        }
        result
    }

    /// Greatest common divisor `gcd(self, rhs)` via Euclidean reduction with `u64` Stein fast path.
    pub fn gcd(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        let mut a = self.clone();
        let mut b = rhs.clone();
        while !b.is_zero() {
            if let (Some(au), Some(bu)) = (a.to_u64(), b.to_u64()) {
                let mut x = au;
                let mut y = bu;
                let shift = (x | y).trailing_zeros();
                x >>= x.trailing_zeros();
                loop {
                    y >>= y.trailing_zeros();
                    if x > y {
                        std::mem::swap(&mut x, &mut y);
                    }
                    y -= x;
                    if y == 0 {
                        return Self::from_u64(x << shift);
                    }
                }
            }
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        a
    }

    /// Extended Euclidean algorithm modulo `m`.
    /// Returns `(g, u)` where `g = gcd(self, m)` and `0 <= u < m` satisfies `u * self ≡ g (mod m)`.
    pub fn ext_gcd_mod(&self, m: &Self) -> (Self, Self) {
        assert!(!m.is_zero(), "modulus must be non-zero");
        let mut r0 = m.clone();
        let mut r1 = self.rem(m);
        let mut t0 = Self::zero();
        let mut t1 = Self::one();

        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1);
            let qt1 = q.mod_mul(&t1, m);
            let t2 = t0.mod_sub(&qt1, m);
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
        }
        (r0, t0)
    }

    /// Generate uniform random integer in `[0, upper)` via rejection sampling.
    pub fn random_below(upper: &Self, rng: &mut Rng) -> Self {
        assert!(!upper.is_zero(), "upper bound must be > 0");
        if upper.is_one() {
            return Self::zero();
        }
        let bits = upper.bit_len();
        let n_limbs = (bits + 63) / 64;
        let top_bits = bits % 64;
        let top_mask = if top_bits == 0 {
            u64::MAX
        } else {
            (1u64 << top_bits) - 1
        };
        let mut limbs = vec![0u64; n_limbs];
        loop {
            for limb in &mut limbs {
                *limb = rng.next_u64();
            }
            limbs[n_limbs - 1] &= top_mask;
            let mut cand = Self {
                limbs: limbs.clone(),
            };
            cand.normalize();
            if &cand < upper {
                return cand;
            }
        }
    }

    /// Generate uniform random integer in `[1, upper)`.
    pub fn random_nonzero_below(upper: &Self, rng: &mut Rng) -> Self {
        assert!(upper > &Self::one(), "upper bound must be > 1");
        loop {
            let v = Self::random_below(upper, rng);
            if !v.is_zero() {
                return v;
            }
        }
    }

    /// Compute `2^k mod m`.
    pub fn pow2_mod(k: usize, m: &Self) -> Self {
        let mut r = Self::one().shl(k);
        r = r.rem(m);
        r
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.limbs.len().cmp(&other.limbs.len()) {
            Ordering::Equal => {
                for i in (0..self.limbs.len()).rev() {
                    match self.limbs[i].cmp(&other.limbs[i]) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_dec())
    }
}

impl fmt::Debug for BigUint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigUint({})", self.to_dec())
    }
}
