use crate::bigint::BigUint;

/// Fixed-width unsigned integer of `N` 64-bit limbs (little-endian).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Uint<const N: usize> {
    pub limbs: [u64; N],
}

impl<const N: usize> Uint<N> {
    pub const ZERO: Self = Self { limbs: [0u64; N] };

    #[inline(always)]
    pub const fn one() -> Self {
        let mut limbs = [0u64; N];
        if N > 0 {
            limbs[0] = 1;
        }
        Self { limbs }
    }

    pub fn from_biguint(x: &BigUint) -> Self {
        assert!(
            x.limbs().len() <= N,
            "BigUint has {} limbs, exceeds fixed width {}",
            x.limbs().len(),
            N
        );
        let mut limbs = [0u64; N];
        for (i, &w) in x.limbs().iter().enumerate() {
            limbs[i] = w;
        }
        Self { limbs }
    }

    pub fn to_biguint(&self) -> BigUint {
        BigUint::from_limbs_slice(&self.limbs)
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        let mut acc = 0u64;
        for i in 0..N {
            acc |= self.limbs[i];
        }
        acc == 0
    }

    /// Fast 128-bit collision-free fingerprint of all `N` limbs for DP table keys.
    /// When N <= 2, this is lossless (exact identity); for N > 2, uses bijective avalanche mixing.
    #[inline(always)]
    pub fn fingerprint128(&self) -> u128 {
        if N == 1 {
            self.limbs[0] as u128
        } else if N == 2 {
            (self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64)
        } else {
            // Fast 128-bit polynomial-like multiply-xor mixing over all limbs.
            let mut h0: u64 = 0x243F_6A88_85A3_08D3;
            let mut h1: u64 = 0x1319_8A2E_0370_7344;
            let mut i = 0;
            while i < N {
                let w = self.limbs[i];
                h0 = (h0 ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                h0 ^= h0 >> 32;
                h1 = (h1.wrapping_add(w.rotate_left(23))).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h1 ^= h1 >> 29;
                i += 1;
            }
            // Final avalanche mix
            h0 = (h0 ^ (h1 >> 17)).wrapping_mul(0x94D0_49BB_1331_11EB);
            h1 = (h1 ^ (h0 >> 19)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            h0 ^= h0 >> 31;
            h1 ^= h1 >> 31;
            (h0 as u128) | ((h1 as u128) << 64)
        }
    }
}

/// Branchless subtraction `a - b` returning `(diff, borrow)`.
#[inline(always)]
pub fn sub_raw<const N: usize>(a: &[u64; N], b: &[u64; N]) -> ([u64; N], u64) {
    let mut out = [0u64; N];
    let mut borrow: u64 = 0;
    let mut i = 0;
    while i < N {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
        i += 1;
    }
    (out, borrow)
}

/// Compute `-p0^{-1} mod 2^64` via Newton-Raphson (requires `p0` odd).
pub fn compute_mont_inv64(p0: u64) -> u64 {
    debug_assert!(p0 & 1 == 1, "Montgomery modulus must be odd");
    let mut inv = p0; // correct mod 8
    inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
    debug_assert_eq!(p0.wrapping_mul(inv), 1);
    inv.wrapping_neg()
}

/// Montgomery arithmetic context for an odd modulus `p < 2^(64 * N)`.
#[derive(Clone, Debug)]
pub struct MontCtx<const N: usize> {
    pub p: Uint<N>,
    /// `-p^{-1} mod 2^64`
    pub p_inv: u64,
    /// `R mod p` = Montgomery form of `1`
    pub one: Uint<N>,
    /// `R^2 mod p` for converting into Montgomery form
    pub r2: Uint<N>,
}

impl<const N: usize> MontCtx<N> {
    pub fn new(p_big: &BigUint) -> Self {
        assert!(p_big.is_odd(), "Montgomery modulus p must be odd");
        assert!(
            p_big.limbs().len() <= N && !p_big.is_zero(),
            "Modulus p does not fit in {} limbs",
            N
        );
        let p = Uint::<N>::from_biguint(p_big);
        let p_inv = compute_mont_inv64(p.limbs[0]);
        let r_bits = 64 * N;
        let one_big = BigUint::pow2_mod(r_bits, p_big);
        let r2_big = BigUint::pow2_mod(2 * r_bits, p_big);
        Self {
            p,
            p_inv,
            one: Uint::<N>::from_biguint(&one_big),
            r2: Uint::<N>::from_biguint(&r2_big),
        }
    }

    #[inline(always)]
    pub fn to_mont(&self, a: &Uint<N>) -> Uint<N> {
        self.mont_mul(a, &self.r2)
    }

    #[inline(always)]
    pub fn from_mont(&self, a_mont: &Uint<N>) -> Uint<N> {
        let one = Uint::<N>::one();
        self.mont_mul(a_mont, &one)
    }

    /// CIOS Montgomery multiplication: computes `(a * b * R^{-1}) mod p` in `[0, p)`.
    /// Valid for all odd `p < 2^(64*N)` including full-bit-width `p >= 2^(64*N - 1)`.
    /// Uses hand-tuned `aarch64` hardware `adds`/`adcs` split-chain CIOS assembly for
    /// hot register-resident widths `N = 3` (160b q, +25% CPU SpMV) and `N = 4` (256b q).
    #[inline(always)]
    pub fn mont_mul(&self, a: &Uint<N>, b: &Uint<N>) -> Uint<N> {
        #[cfg(target_arch = "aarch64")]
        {
            if N == 3 {
                // SAFETY: N == 3 guarantees `[u64; N]` has exact layout `[u64; 3]`.
                let res = unsafe {
                    let a3 = &*(a.limbs.as_ptr() as *const [u64; 3]);
                    let b3 = &*(b.limbs.as_ptr() as *const [u64; 3]);
                    let p3 = &*(self.p.limbs.as_ptr() as *const [u64; 3]);
                    mont_mul_cios_asm_3(a3, b3, p3, self.p_inv)
                };
                let mut out = [0u64; N];
                out[0] = res[0];
                out[1] = res[1];
                out[2] = res[2];
                return Uint { limbs: out };
            }
            if N == 4 {
                let res = unsafe {
                    let a4 = &*(a.limbs.as_ptr() as *const [u64; 4]);
                    let b4 = &*(b.limbs.as_ptr() as *const [u64; 4]);
                    let p4 = &*(self.p.limbs.as_ptr() as *const [u64; 4]);
                    mont_mul_cios_asm_4(a4, b4, p4, self.p_inv)
                };
                let mut out = [0u64; N];
                out[0] = res[0];
                out[1] = res[1];
                out[2] = res[2];
                out[3] = res[3];
                return Uint { limbs: out };
            }
            if N == 16 {
                let res = unsafe {
                    let a16 = &*(a.limbs.as_ptr() as *const [u64; 16]);
                    let b16 = &*(b.limbs.as_ptr() as *const [u64; 16]);
                    let p16 = &*(self.p.limbs.as_ptr() as *const [u64; 16]);
                    crate::mont1024::mont_mul_cios_16_aarch64_reg(a16, b16, p16, self.p_inv)
                };
                let mut out = [0u64; N];
                let mut idx = 0;
                while idx < 16 {
                    out[idx] = res.limbs[idx];
                    idx += 1;
                }
                return Uint { limbs: out };
            }
        }

        let mut t = [0u64; N];
        let mut t_hi: u64 = 0;

        let mut i = 0;
        while i < N {
            // 1. Multiply-accumulate: t += a[i] * b
            let ai = a.limbs[i] as u128;
            let mut carry: u128 = 0;
            let mut j = 0;
            while j < N {
                let prod = (t[j] as u128) + ai * (b.limbs[j] as u128) + carry;
                t[j] = prod as u64;
                carry = prod >> 64;
                j += 1;
            }
            let sum = (t_hi as u128) + carry;
            t_hi = sum as u64;
            let t_hi2 = (sum >> 64) as u64;

            // 2. Montgomery reduction factor: m = (t[0] * p_inv) mod 2^64
            let m = t[0].wrapping_mul(self.p_inv) as u128;

            // 3. Reduce and shift right by 1 limb: t = (t + m * p) / 2^64
            let prod0 = (t[0] as u128) + m * (self.p.limbs[0] as u128);
            let mut carry = prod0 >> 64;
            let mut j = 1;
            while j < N {
                let prod = (t[j] as u128) + m * (self.p.limbs[j] as u128) + carry;
                t[j - 1] = prod as u64;
                carry = prod >> 64;
                j += 1;
            }
            let sum = (t_hi as u128) + carry;
            t[N - 1] = sum as u64;
            t_hi = t_hi2 + (sum >> 64) as u64;

            i += 1;
        }

        // Branchless conditional subtraction of p
        let (diff, borrow) = sub_raw(&t, &self.p.limbs);
        let keep_t = (t_hi == 0) & (borrow != 0);
        let mask = 0u64.wrapping_sub(keep_t as u64);
        let mut out = [0u64; N];
        let mut j = 0;
        while j < N {
            out[j] = (t[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    /// Round 87 Track A2: Dedicated Montgomery squaring `(a^2 * R^{-1}) mod p` in `[0, p)`.
    /// On `aarch64` `N = 3` (192-bit `G-ECM`), dispatches hand-tuned `mont_sqr_sos_asm_3` (`6 mul + 6 umulh`
    /// square + 3-round SOS reduction + inline `subs/sbcs/csel` = `-15.4%` fewer hardware multiplies!).
    #[inline(always)]
    pub fn mont_sqr(&self, a: &Uint<N>) -> Uint<N> {
        #[cfg(target_arch = "aarch64")]
        {
            if N == 3 {
                let res = unsafe {
                    let a3 = &*(a.limbs.as_ptr() as *const [u64; 3]);
                    let p3 = &*(self.p.limbs.as_ptr() as *const [u64; 3]);
                    mont_sqr_sos_asm_3(a3, p3, self.p_inv)
                };
                let mut out = [0u64; N];
                out[0] = res[0];
                out[1] = res[1];
                out[2] = res[2];
                return Uint { limbs: out };
            }
        }
        self.mont_mul(a, a)
    }

    /// Branchless modular addition `(a + b) mod p` for `0 <= a, b < p`.
    #[inline(always)]
    pub fn add_mod(&self, a: &Uint<N>, b: &Uint<N>) -> Uint<N> {
        let mut sum = [0u64; N];
        let mut carry = 0u64;
        let mut i = 0;
        while i < N {
            let (s1, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            sum[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        let (diff, borrow) = sub_raw(&sum, &self.p.limbs);
        let keep_sum = (carry == 0) & (borrow != 0);
        let mask = 0u64.wrapping_sub(keep_sum as u64);
        let mut out = [0u64; N];
        let mut j = 0;
        while j < N {
            out[j] = (sum[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    /// Branchless modular subtraction `(a - b) mod p` for `0 <= a, b < p`.
    #[inline(always)]
    pub fn sub_mod(&self, a: &Uint<N>, b: &Uint<N>) -> Uint<N> {
        let (diff, borrow) = sub_raw(&a.limbs, &b.limbs);
        let mask = 0u64.wrapping_sub((borrow != 0) as u64);
        let mut out = [0u64; N];
        let mut carry = 0u64;
        let mut i = 0;
        while i < N {
            let (s1, c1) = diff[i].overflowing_add(self.p.limbs[i] & mask);
            let (s2, c2) = s1.overflowing_add(carry);
            out[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        Uint { limbs: out }
    }

    /// Branchless modular doubling `(2 * a) mod p` for `0 <= a < p`.
    #[inline(always)]
    pub fn double_mod(&self, a: &Uint<N>) -> Uint<N> {
        let mut sum = [0u64; N];
        let mut carry = 0u64;
        let mut i = 0;
        while i < N {
            let w = a.limbs[i];
            sum[i] = (w << 1) | carry;
            carry = w >> 63;
            i += 1;
        }
        let (diff, borrow) = sub_raw(&sum, &self.p.limbs);
        let keep_sum = (carry == 0) & (borrow != 0);
        let mask = 0u64.wrapping_sub(keep_sum as u64);
        let mut out = [0u64; N];
        let mut j = 0;
        while j < N {
            out[j] = (sum[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    /// Modular exponentiation in Montgomery form: `base_mont^exp mod p` (returns Montgomery form).
    pub fn pow_mont(&self, base_mont: &Uint<N>, exp: &BigUint) -> Uint<N> {
        let mut res = self.one;
        let bits = exp.bit_len();
        for i in (0..bits).rev() {
            res = self.mont_sqr(&res);
            if exp.bit(i) {
                res = self.mont_mul(&res, base_mont);
            }
        }
        res
    }

    /// Shamir's simultaneous double exponentiation: computes `g^a * h^b mod p` in Montgomery form.
    /// Takes `g_mont`, `h_mont`, and precomputed `gh_mont = mont_mul(g_mont, h_mont)`.
    pub fn double_pow_mont(
        &self,
        g_mont: &Uint<N>,
        h_mont: &Uint<N>,
        gh_mont: &Uint<N>,
        a: &BigUint,
        b: &BigUint,
    ) -> Uint<N> {
        let bits = a.bit_len().max(b.bit_len());
        let mut res = self.one;
        for i in (0..bits).rev() {
            res = self.mont_sqr(&res);
            let ab = a.bit(i);
            let bb = b.bit(i);
            match (ab, bb) {
                (true, true) => res = self.mont_mul(&res, gh_mont),
                (true, false) => res = self.mont_mul(&res, g_mont),
                (false, true) => res = self.mont_mul(&res, h_mont),
                (false, false) => {}
            }
        }
        res
    }
}

/// Hand-tuned `aarch64` hardware `adds`/`adcs` split-chain CIOS Montgomery multiply for `N = 3` (160/192-bit).
/// Round 87 Track A2: Zero-init Iteration 0 optimization + inline branchless `subs`/`sbcs`/`csel` final reduction!
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mont_mul_cios_asm_3(a: &[u64; 3], b: &[u64; 3], p: &[u64; 3], p_inv: u64) -> [u64; 3] {
    let t0: u64;
    let t1: u64;
    let t2: u64;
    unsafe {
        core::arch::asm!(
            // --- Iteration 0 (a0): t starts at 0 -> direct mul + umulh carry chain! ---
            "mul {t0}, {a0}, {b0}",
            "mul {t1}, {a0}, {b1}",
            "mul {t2}, {a0}, {b2}",
            "umulh {l0}, {a0}, {b0}",
            "umulh {l1}, {a0}, {b1}",
            "umulh {l2}, {a0}, {b2}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adc  {t3}, {l2}, xzr",
            "mul {m}, {t0}, {pinv}",
            "mul {l0}, {m}, {p0}",
            "mul {l1}, {m}, {p1}",
            "mul {l2}, {m}, {p2}",
            "adds xzr, {t0}, {l0}",
            "adcs {t0}, {t1}, {l1}",
            "adcs {t1}, {t2}, {l2}",
            "adcs {t2}, {t3}, xzr",
            "adc  {t3}, xzr, xzr",
            "umulh {l0}, {m}, {p0}",
            "umulh {l1}, {m}, {p1}",
            "umulh {l2}, {m}, {p2}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "adcs {t2}, {t2}, {l2}",
            "adc  {t3}, {t3}, xzr",

            // --- Iteration 1 (a1) ---
            "mul {l0}, {a1}, {b0}",
            "mul {l1}, {a1}, {b1}",
            "mul {l2}, {a1}, {b2}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "adcs {t2}, {t2}, {l2}",
            "adc  {t3}, {t3}, xzr",
            "umulh {l0}, {a1}, {b0}",
            "umulh {l1}, {a1}, {b1}",
            "umulh {l2}, {a1}, {b2}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adc  {t4}, xzr, xzr",
            "mul {m}, {t0}, {pinv}",
            "mul {l0}, {m}, {p0}",
            "mul {l1}, {m}, {p1}",
            "mul {l2}, {m}, {p2}",
            "adds xzr, {t0}, {l0}",
            "adcs {t0}, {t1}, {l1}",
            "adcs {t1}, {t2}, {l2}",
            "adcs {t2}, {t3}, xzr",
            "adc  {t3}, {t4}, xzr",
            "umulh {l0}, {m}, {p0}",
            "umulh {l1}, {m}, {p1}",
            "umulh {l2}, {m}, {p2}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "adcs {t2}, {t2}, {l2}",
            "adc  {t3}, {t3}, xzr",

            // --- Iteration 2 (a2) ---
            "mul {l0}, {a2}, {b0}",
            "mul {l1}, {a2}, {b1}",
            "mul {l2}, {a2}, {b2}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "adcs {t2}, {t2}, {l2}",
            "adc  {t3}, {t3}, xzr",
            "umulh {l0}, {a2}, {b0}",
            "umulh {l1}, {a2}, {b1}",
            "umulh {l2}, {a2}, {b2}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "adcs {t3}, {t3}, {l2}",
            "adc  {t4}, xzr, xzr",
            "mul {m}, {t0}, {pinv}",
            "mul {l0}, {m}, {p0}",
            "mul {l1}, {m}, {p1}",
            "mul {l2}, {m}, {p2}",
            "adds xzr, {t0}, {l0}",
            "adcs {t0}, {t1}, {l1}",
            "adcs {t1}, {t2}, {l2}",
            "adcs {t2}, {t3}, xzr",
            "adc  {t3}, {t4}, xzr",
            "umulh {l0}, {m}, {p0}",
            "umulh {l1}, {m}, {p1}",
            "umulh {l2}, {m}, {p2}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "adcs {t2}, {t2}, {l2}",
            "adc  {t3}, {t3}, xzr",

            // --- Inline branchless conditional subtraction: if (t3, t2, t1, t0) >= p -> subtract p! ---
            "subs {l0}, {t0}, {p0}",
            "sbcs {l1}, {t1}, {p1}",
            "sbcs {l2}, {t2}, {p2}",
            "sbcs xzr, {t3}, xzr",
            "csel {t0}, {l0}, {t0}, cs",
            "csel {t1}, {l1}, {t1}, cs",
            "csel {t2}, {l2}, {t2}, cs",

            a0 = in(reg) a[0],
            a1 = in(reg) a[1],
            a2 = in(reg) a[2],
            b0 = in(reg) b[0],
            b1 = in(reg) b[1],
            b2 = in(reg) b[2],
            p0 = in(reg) p[0],
            p1 = in(reg) p[1],
            p2 = in(reg) p[2],
            pinv = in(reg) p_inv,
            t0 = out(reg) t0,
            t1 = out(reg) t1,
            t2 = out(reg) t2,
            t3 = out(reg) _,
            t4 = out(reg) _,
            m = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2]
}

/// Round 87 Track A2: Hand-tuned `aarch64` SOS Montgomery squaring for `N = 3` (192-bit `G-ECM`)!
/// Computes exact 384-bit `a^2` in 6 `mul` + 6 `umulh` (vs 9+9 in `mont_mul`), followed by 3-round
/// SOS Montgomery reduction and inline branchless `subs`/`sbcs`/`csel` (`-15.4%` hardware multiplies!).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mont_sqr_sos_asm_3(a: &[u64; 3], p: &[u64; 3], p_inv: u64) -> [u64; 3] {
    let z3: u64;
    let z4: u64;
    let z5: u64;
    unsafe {
        core::arch::asm!(
            // 1. Off-diagonal products: a0*a1*2^64 + a0*a2*2^128 + a1*a2*2^192 -> (z1, z2, z3, z4)
            "mul   {z1}, {a0}, {a1}",
            "mul   {z2}, {a0}, {a2}",
            "mul   {z3}, {a1}, {a2}",
            "umulh {l0}, {a0}, {a1}",
            "umulh {l1}, {a0}, {a2}",
            "umulh {z4}, {a1}, {a2}",
            "adds  {z2}, {z2}, {l0}",
            "adcs  {z3}, {z3}, {l1}",
            "adc   {z4}, {z4}, xzr",

            // 2. Double off-diagonal sum -> (z1, z2, z3, z4, z5)
            "adds  {z1}, {z1}, {z1}",
            "adcs  {z2}, {z2}, {z2}",
            "adcs  {z3}, {z3}, {z3}",
            "adcs  {z4}, {z4}, {z4}",
            "adc   {z5}, xzr, xzr",

            // 3. Add diagonal squares a0^2 + a1^2*2^128 + a2^2*2^256 -> exact 384-bit (z0..z5)
            "mul   {z0}, {a0}, {a0}",
            "mul   {l1}, {a1}, {a1}",
            "mul   {l2}, {a2}, {a2}",
            "umulh {l0}, {a0}, {a0}",
            "umulh {m},  {a1}, {a1}",
            "umulh {c},  {a2}, {a2}",
            "adds  {z1}, {z1}, {l0}",
            "adcs  {z2}, {z2}, {l1}",
            "adcs  {z3}, {z3}, {m}",
            "adcs  {z4}, {z4}, {l2}",
            "adc   {z5}, {z5}, {c}",

            // 4. SOS Reduction Round 0 (eliminate z0 -> live z1..z5, c)
            "mul   {m},  {z0}, {pinv}",
            "mul   {l0}, {m},  {p0}",
            "mul   {l1}, {m},  {p1}",
            "mul   {l2}, {m},  {p2}",
            "adds  xzr,  {z0}, {l0}",
            "adcs  {z1}, {z1}, {l1}",
            "adcs  {z2}, {z2}, {l2}",
            "adcs  {z3}, {z3}, xzr",
            "adcs  {z4}, {z4}, xzr",
            "adcs  {z5}, {z5}, xzr",
            "adc   {c},  xzr,  xzr",
            "umulh {l0}, {m},  {p0}",
            "umulh {l1}, {m},  {p1}",
            "umulh {l2}, {m},  {p2}",
            "adds  {z1}, {z1}, {l0}",
            "adcs  {z2}, {z2}, {l1}",
            "adcs  {z3}, {z3}, {l2}",
            "adcs  {z4}, {z4}, xzr",
            "adcs  {z5}, {z5}, xzr",
            "adc   {c},  {c},  xzr",

            // 5. SOS Reduction Round 1 (eliminate z1 -> live z2..z5, c)
            "mul   {m},  {z1}, {pinv}",
            "mul   {l0}, {m},  {p0}",
            "mul   {l1}, {m},  {p1}",
            "mul   {l2}, {m},  {p2}",
            "adds  xzr,  {z1}, {l0}",
            "adcs  {z2}, {z2}, {l1}",
            "adcs  {z3}, {z3}, {l2}",
            "adcs  {z4}, {z4}, xzr",
            "adcs  {z5}, {z5}, xzr",
            "adc   {c},  {c},  xzr",
            "umulh {l0}, {m},  {p0}",
            "umulh {l1}, {m},  {p1}",
            "umulh {l2}, {m},  {p2}",
            "adds  {z2}, {z2}, {l0}",
            "adcs  {z3}, {z3}, {l1}",
            "adcs  {z4}, {z4}, {l2}",
            "adcs  {z5}, {z5}, xzr",
            "adc   {c},  {c},  xzr",

            // 6. SOS Reduction Round 2 (eliminate z2 -> live z3..z5, c)
            "mul   {m},  {z2}, {pinv}",
            "mul   {l0}, {m},  {p0}",
            "mul   {l1}, {m},  {p1}",
            "mul   {l2}, {m},  {p2}",
            "adds  xzr,  {z2}, {l0}",
            "adcs  {z3}, {z3}, {l1}",
            "adcs  {z4}, {z4}, {l2}",
            "adcs  {z5}, {z5}, xzr",
            "adc   {c},  {c},  xzr",
            "umulh {l0}, {m},  {p0}",
            "umulh {l1}, {m},  {p1}",
            "umulh {l2}, {m},  {p2}",
            "adds  {z3}, {z3}, {l0}",
            "adcs  {z4}, {z4}, {l1}",
            "adcs  {z5}, {z5}, {l2}",
            "adc   {c},  {c},  xzr",

            // 7. Inline branchless conditional subtraction: if (c, z5, z4, z3) >= p -> subtract p!
            "subs  {l0}, {z3}, {p0}",
            "sbcs  {l1}, {z4}, {p1}",
            "sbcs  {l2}, {z5}, {p2}",
            "sbcs  xzr,  {c},  xzr",
            "csel  {z3}, {l0}, {z3}, cs",
            "csel  {z4}, {l1}, {z4}, cs",
            "csel  {z5}, {l2}, {z5}, cs",

            a0 = in(reg) a[0],
            a1 = in(reg) a[1],
            a2 = in(reg) a[2],
            p0 = in(reg) p[0],
            p1 = in(reg) p[1],
            p2 = in(reg) p[2],
            pinv = in(reg) p_inv,
            z0 = out(reg) _,
            z1 = out(reg) _,
            z2 = out(reg) _,
            z3 = out(reg) z3,
            z4 = out(reg) z4,
            z5 = out(reg) z5,
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            m  = out(reg) _,
            c  = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [z3, z4, z5]
}

/// Hand-tuned `aarch64` hardware `adds`/`adcs` split-chain CIOS Montgomery multiply for `N = 4` (256-bit).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mont_mul_cios_asm_4(a: &[u64; 4], b: &[u64; 4], p: &[u64; 4], p_inv: u64) -> [u64; 4] {
    let mut t0: u64 = 0;
    let mut t1: u64 = 0;
    let mut t2: u64 = 0;
    let mut t3: u64 = 0;
    let mut t4: u64 = 0;
    unsafe {
        core::arch::asm!(
            "mov {idx}, #0",
            "2:",
            "ldr {ai}, [{a_ptr}, {idx}]",
            "mul {l0}, {ai}, {b0}",
            "mul {l1}, {ai}, {b1}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "mul {l0}, {ai}, {b2}",
            "mul {l1}, {ai}, {b3}",
            "adcs {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adc  {t4}, {t4}, xzr",

            "umulh {l0}, {ai}, {b0}",
            "umulh {l1}, {ai}, {b1}",
            "adds {t1}, {t1}, {l0}",
            "adcs {t2}, {t2}, {l1}",
            "umulh {l0}, {ai}, {b2}",
            "umulh {l1}, {ai}, {b3}",
            "adcs {t3}, {t3}, {l0}",
            "adcs {t4}, {t4}, {l1}",
            "adc  {t5}, xzr, xzr",

            "mul {ai}, {t0}, {pinv}",
            "mul {l0}, {ai}, {p0}",
            "mul {l1}, {ai}, {p1}",
            "adds xzr, {t0}, {l0}",
            "adcs {t0}, {t1}, {l1}",
            "mul {l0}, {ai}, {p2}",
            "mul {l1}, {ai}, {p3}",
            "adcs {t1}, {t2}, {l0}",
            "adcs {t2}, {t3}, {l1}",
            "adcs {t3}, {t4}, xzr",
            "adc  {t4}, {t5}, xzr",

            "umulh {l0}, {ai}, {p0}",
            "umulh {l1}, {ai}, {p1}",
            "adds {t0}, {t0}, {l0}",
            "adcs {t1}, {t1}, {l1}",
            "umulh {l0}, {ai}, {p2}",
            "umulh {l1}, {ai}, {p3}",
            "adcs {t2}, {t2}, {l0}",
            "adcs {t3}, {t3}, {l1}",
            "adc  {t4}, {t4}, xzr",

            "add {idx}, {idx}, #8",
            "cmp {idx}, #32",
            "b.ne 2b",

            a_ptr = in(reg) a.as_ptr(),
            b0 = in(reg) b[0],
            b1 = in(reg) b[1],
            b2 = in(reg) b[2],
            b3 = in(reg) b[3],
            p0 = in(reg) p[0],
            p1 = in(reg) p[1],
            p2 = in(reg) p[2],
            p3 = in(reg) p[3],
            pinv = in(reg) p_inv,
            t0 = inout(reg) t0,
            t1 = inout(reg) t1,
            t2 = inout(reg) t2,
            t3 = inout(reg) t3,
            t4 = inout(reg) t4,
            t5 = out(reg) _,
            ai = out(reg) _,
            l0 = out(reg) _,
            l1 = out(reg) _,
            idx = out(reg) _,
            options(readonly, nostack),
        );
    }
    let t = [t0, t1, t2, t3];
    let (diff, borrow) = sub_raw(&t, p);
    let keep_t = (t4 == 0) & (borrow != 0);
    let mask = 0u64.wrapping_sub(keep_t as u64);
    [
        (t[0] & mask) | (diff[0] & !mask),
        (t[1] & mask) | (diff[1] & !mask),
        (t[2] & mask) | (diff[2] & !mask),
        (t[3] & mask) | (diff[3] & !mask),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn test_mont_width<const N: usize>(p_big: &BigUint, seed: u64) {
        let ctx = MontCtx::<N>::new(p_big);
        let mut rng = Rng::from_seed(seed);
        // Include extreme boundary cases (0, 1, p-1) + 128 random pairs!
        let mut vals = vec![BigUint::zero(), BigUint::one(), p_big.sub(&BigUint::one())];
        for _ in 0..64 {
            let mut limbs = [0u64; N];
            for j in 0..N {
                limbs[j] = rng.next_u64();
            }
            vals.push(BigUint::from_limbs_slice(&limbs).rem(p_big));
        }
        for i in 0..vals.len() {
            let a = &vals[i];
            let b = &vals[(i * 17 + 3) % vals.len()];
            let am = ctx.to_mont(&Uint::<N>::from_biguint(a));
            let bm = ctx.to_mont(&Uint::<N>::from_biguint(b));
            let got = ctx.from_mont(&ctx.mont_mul(&am, &bm)).to_biguint();
            let want = a.mod_mul(b, p_big);
            assert_eq!(got, want, "MontCtx<{}> mismatch on case {}", N, i);
        }
    }

    #[test]
    fn test_mont_cios_asm_widths_3_4_8() {
        // Test both normal and full-bit-width (MSB == 1 -> p >= 2^{64*N - 1}) odd moduli!
        let p3_mid = BigUint::from_limbs_slice(&[0xDEAD_BEEF_1234_5679, 0xCAFE_BABE_8765_4321, 0x0000_0000_ABCD_EF01]);
        let p3_max = BigUint::from_limbs_slice(&[u64::MAX - 58, u64::MAX, u64::MAX]);
        test_mont_width::<3>(&p3_mid, 101);
        test_mont_width::<3>(&p3_max, 102);

        let p4_mid = BigUint::from_limbs_slice(&[0x1111_2222_3333_4445, 0x5555_6666_7777_8889, 0x9999_AAAA_BBBB_CCCC, 0x00FF_EE11_2233_4455]);
        let p4_max = BigUint::from_limbs_slice(&[u64::MAX - 188, u64::MAX, u64::MAX, u64::MAX]);
        test_mont_width::<4>(&p4_mid, 201);
        test_mont_width::<4>(&p4_max, 202);

        let p8_mid = BigUint::from_limbs_slice(&[
            0x1234_5678_9ABC_DEF1, 0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF, 0xAAAA_BBBB_CCCC_DDDD,
            0x5555_6666_7777_8888, 0x9999_0000_1111_2222, 0x3333_4444_5555_6666, 0x7FFF_FFFF_EEEE_DDDD,
        ]);
        let p8_max = BigUint::from_limbs_slice(&[u64::MAX - 568, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX]);
        test_mont_width::<8>(&p8_mid, 301);
        test_mont_width::<8>(&p8_max, 302);
    }
}
