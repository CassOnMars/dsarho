//! Apple Silicon Metal GPU 3-Prime Parallel 2D-Grid Shoup RNS-NTT + On-GPU Garner CRT!
//!
//! Uses 3 exact NTT-friendly primes `< 2^31` (all divisible by `2^26`):
//!   - `p_0 = 2013265921 = 15 * 2^27 + 1` (g = 31)
//!   - `p_1 = 1811939329 = 27 * 2^26 + 1` (g = 13)
//!   - `p_2 =  469762049 =  7 * 2^26 + 1` (g =  3)
//! Product `p_0 * p_1 * p_2 > 2^{90.47}`, giving >16 bits of exact headroom for 24-bit limbs
//! up to transform length `N = 2^26` (~1.6 billion bits = 200 MB integers in unified RAM!).
//!
//! ALL 3 primes run SIMULTANEOUSLY along Metal 2D grid Y (`pi in {0, 1, 2}`) inside ONE SINGLE
//! `MTLCommandBuffer` + ONE SINGLE `MTLComputeCommandEncoder` (`dsarho_mtl_run_ntt_mul_3prime`),
//! cutting dispatches/barriers by 3x, followed by an on-GPU division-free 91-bit Garner CRT kernel
//! so CPU only executes a trivial O(N) linear carry-propagation pass!

use std::sync::{Mutex, OnceLock};

use crate::bigint::BigUint;
use crate::metal::{
    DsarhoPmPrimeDesc, MetalBuffer, MetalContext, MetalLibrary, MetalPso,
    dsarho_mtl_run_ntt_mul_3prime, dsarho_mtl_run_pm_ntt_matmul,
};
use crate::mont::Uint;

const NTT_MSL: &str = include_str!("ntt_gpu.metal");

const GPU_NTT_PRIMES: [(u32, u32); 3] = [
    (2_013_265_921u32, 31u32), // 15 * 2^27 + 1
    (1_811_939_329u32, 13u32), // 27 * 2^26 + 1
    (469_762_049u32, 3u32),    //  7 * 2^26 + 1
];
const INV_P0_MOD_P1: u64 = 1_811_939_320u64;
const INV_P0P1_MOD_P2: u64 = 60_252_089u64;
const INV_P0_MOD_P1_SHOUP: u64 =
    (((INV_P0_MOD_P1 as u128) << 64) / (GPU_NTT_PRIMES[1].0 as u128)) as u64;
const INV_P0P1_MOD_P2_SHOUP: u64 =
    (((INV_P0P1_MOD_P2 as u128) << 64) / (GPU_NTT_PRIMES[2].0 as u128)) as u64;
const BARRETT_M_P2: u64 = ((1u128 << 64) / (GPU_NTT_PRIMES[2].0 as u128)) as u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct GarnerWord {
    lo: u64,
    hi: u32,
    _pad: u32,
}

#[inline]
fn mod_pow_u32(mut base: u64, mut exp: u64, p: u64) -> u32 {
    let mut res = 1u64;
    base %= p;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = (res * base) % p;
        }
        base = (base * base) % p;
        exp >>= 1;
    }
    res as u32
}

#[inline]
fn shoup32(w: u32, p: u32) -> u32 {
    (((w as u64) << 32) / (p as u64)) as u32
}

/// Build flat Cooley-Tukey twiddle table `tw[half + j] = [w, w_shoup]` for `half = 1, 2, ..., n/2`.
fn build_twiddles(n: usize, p: u32, g: u32, inverse: bool) -> Vec<[u32; 2]> {
    let mut tw = vec![[1u32, shoup32(1, p)]; n];
    let p64 = p as u64;
    let mut half = 1usize;
    while half < n {
        let len = half * 2;
        let step_exp = (p64 - 1) / (len as u64);
        let mut w_len = mod_pow_u32(g as u64, step_exp, p64);
        if inverse {
            w_len = mod_pow_u32(w_len as u64, p64 - 2, p64);
        }
        let mut w = 1u64;
        for j in 0..half {
            let wu = w as u32;
            tw[half + j] = [wu, shoup32(wu, p)];
            w = (w * (w_len as u64)) % p64;
        }
        half = len;
    }
    tw
}

/// Unpack `BigUint` into base-2^24 `u32` limbs directly into `dst[..n]` (zero-padded).
/// Uses branchless 3-`u64` -> 8-digit24 unrolled bit-unpacking (192 bits/iter, ZERO divisions!).
#[inline]
fn unpack_base24_into(a: &BigUint, dst: &mut [u32], n: usize) -> usize {
    if a.is_zero() {
        dst[..n].fill(0);
        return 0;
    }
    let bits = a.bit_len();
    let n24 = (bits + 23) / 24;
    let limbs = a.limbs();
    let full_groups = (limbs.len() / 3).min(n24 / 8);
    for g in 0..full_groups {
        let w0 = limbs[3 * g];
        let w1 = limbs[3 * g + 1];
        let w2 = limbs[3 * g + 2];
        let o = 8 * g;
        dst[o] = (w0 as u32) & 0x00FF_FFFFu32;
        dst[o + 1] = ((w0 >> 24) as u32) & 0x00FF_FFFFu32;
        dst[o + 2] = (((w0 >> 48) | (w1 << 16)) as u32) & 0x00FF_FFFFu32;
        dst[o + 3] = ((w1 >> 8) as u32) & 0x00FF_FFFFu32;
        dst[o + 4] = ((w1 >> 32) as u32) & 0x00FF_FFFFu32;
        dst[o + 5] = (((w1 >> 56) | (w2 << 8)) as u32) & 0x00FF_FFFFu32;
        dst[o + 6] = ((w2 >> 16) as u32) & 0x00FF_FFFFu32;
        dst[o + 7] = ((w2 >> 40) as u32) & 0x00FF_FFFFu32;
    }
    for i in (full_groups * 8)..n24 {
        let bit_pos = i * 24;
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        let mut v = limbs[w] >> off;
        if off > 40 && w + 1 < limbs.len() {
            v |= limbs[w + 1] << (64 - off);
        }
        dst[i] = (v as u32) & 0x00FF_FFFFu32;
    }
    dst[n24..n].fill(0);
    n24
}

/// Linear carry-propagation pass converting GPU-reconstructed 96-bit `GarnerWord`s directly into `BigUint`.
/// Zero Garner multiplies, zero Shoup/Barrett reductions, zero thread spawn overhead!
#[inline]
fn pack_garner_words_base24(words: &[GarnerWord], out_len24: usize) -> BigUint {
    if out_len24 == 0 {
        return BigUint::zero();
    }
    let max_d24 = out_len24 + 6;
    let mut limbs64 = vec![0u64; (max_d24 * 24 + 63) / 64 + 1];

    #[inline(always)]
    fn emit_digit24(limbs64: &mut [u64], i: usize, dig: u64) {
        if dig == 0 {
            return;
        }
        let bit_pos = i * 24;
        let w = bit_pos >> 6;
        let off = bit_pos & 63;
        limbs64[w] |= dig << off;
        if off > 40 {
            limbs64[w + 1] |= dig >> (64 - off);
        }
    }

    let mut carry: u128 = 0;
    let full_groups = out_len24 / 8;
    for g in 0..full_groups {
        let b = g * 8;
        let mut d = [0u64; 8];
        for k in 0..8 {
            let w = words[b + k];
            let val = (w.lo as u128) | ((w.hi as u128) << 64);
            let s = val + carry;
            d[k] = (s as u64) & 0x00FF_FFFFu64;
            carry = s >> 24;
        }
        limbs64[3 * g] = d[0] | (d[1] << 24) | (d[2] << 48);
        limbs64[3 * g + 1] = (d[2] >> 16) | (d[3] << 8) | (d[4] << 32) | (d[5] << 56);
        limbs64[3 * g + 2] = (d[5] >> 8) | (d[6] << 16) | (d[7] << 40);
    }
    for i in (full_groups * 8)..out_len24 {
        let w = words[i];
        let val = (w.lo as u128) | ((w.hi as u128) << 64);
        let s = val + carry;
        emit_digit24(&mut limbs64, i, (s as u64) & 0x00FF_FFFFu64);
        carry = s >> 24;
    }

    let mut idx = out_len24;
    while carry > 0 {
        emit_digit24(&mut limbs64, idx, (carry as u64) & 0x00FF_FFFFu64);
        carry >>= 24;
        idx += 1;
    }
    BigUint::from_limbs_slice(&limbs64)
}

/// Exact cyclic base-2^24 carry-propagation modulo `W = 2^{24 * n_cyc} - 1 = 2^{64 * l_words} - 1`
/// (exact `l_words = 3 * n_cyc / 8` u64 limbs for any power-of-2 `n_cyc >= 8`!).
#[inline]
fn pack_garner_words_base24_mod_mersenne(words: &[GarnerWord], n_cyc: usize) -> Vec<u64> {
    debug_assert!(n_cyc >= 8 && (n_cyc & 7) == 0);
    let full_groups = n_cyc / 8;
    let l_words = 3 * full_groups;
    let mut limbs64 = vec![0u64; l_words];
    let mut carry: u128 = 0;
    for g in 0..full_groups {
        let b = g * 8;
        let mut d = [0u64; 8];
        for k in 0..8 {
            let w = words[b + k];
            let val = (w.lo as u128) | ((w.hi as u128) << 64);
            let s = val + carry;
            d[k] = (s as u64) & 0x00FF_FFFFu64;
            carry = s >> 24;
        }
        limbs64[3 * g] = d[0] | (d[1] << 24) | (d[2] << 48);
        limbs64[3 * g + 1] = (d[2] >> 16) | (d[3] << 8) | (d[4] << 32) | (d[5] << 56);
        limbs64[3 * g + 2] = (d[5] >> 8) | (d[6] << 16) | (d[7] << 40);
    }
    // End-around carry fold (`2^{64 * l_words} ≡ 1 mod W`):
    let mut c = carry;
    let mut idx = 0usize;
    while c > 0 {
        let s = (limbs64[idx] as u128) + (c as u64 as u128);
        limbs64[idx] = s as u64;
        c = (c >> 64) + (s >> 64);
        idx += 1;
        if idx == l_words {
            idx = 0;
        }
    }
    if limbs64.iter().all(|&w| w == u64::MAX) {
        limbs64.fill(0);
    }
    limbs64
}

/// Persistent cached Apple Silicon Metal Single-Command-Buffer 3-Prime Parallel 2D-Grid RNS-NTT Engine.
pub struct MetalNttEngine {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_small1024: MetalPso,
    pso_radix4: MetalPso,
    pso_global: MetalPso,
    pso_pointwise: MetalPso,
    pso_garner: MetalPso,
    // Persistent cached flat 3-prime twiddles + scratch buffers (reallocated only when `n` grows!)
    cached_n: usize,
    buf_tw_fwd: Option<MetalBuffer<[u32; 2]>>,
    buf_tw_inv: Option<MetalBuffer<[u32; 2]>>,
    buf_a_in: Option<MetalBuffer<u32>>,
    buf_b_in: Option<MetalBuffer<u32>>,
    buf_a_ntt: Option<MetalBuffer<u32>>,
    buf_b_ntt: Option<MetalBuffer<u32>>,
    buf_b_ntt_alt: Option<MetalBuffer<u32>>,
    buf_c_out: Option<MetalBuffer<u32>>,
    buf_garner_out: Option<MetalBuffer<GarnerWord>>,
}

impl MetalNttEngine {
    pub fn new() -> Result<Self, String> {
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(NTT_MSL)?;
        let pso_small1024 = ctx.new_pso(&lib, "ntt_bitrev_small1024_3p")?;
        let pso_radix4 = ctx.new_pso(&lib, "ntt_stage_radix4_3p")?;
        let pso_global = ctx.new_pso(&lib, "ntt_stage_global_3p")?;
        let pso_pointwise = ctx.new_pso(&lib, "ntt_pointwise_mul_3p")?;
        let pso_garner = ctx.new_pso(&lib, "ntt_garner3_crt")?;
        Ok(Self {
            ctx,
            _lib: lib,
            pso_small1024,
            pso_radix4,
            pso_global,
            pso_pointwise,
            pso_garner,
            cached_n: 0,
            buf_tw_fwd: None,
            buf_tw_inv: None,
            buf_a_in: None,
            buf_b_in: None,
            buf_a_ntt: None,
            buf_b_ntt: None,
            buf_b_ntt_alt: None,
            buf_c_out: None,
            buf_garner_out: None,
        })
    }

    fn ensure_capacity(&mut self, n: usize) -> Result<(), String> {
        if self.cached_n >= n && self.buf_tw_fwd.is_some() && self.buf_a_in.is_some() {
            return Ok(());
        }
        let mut tw_f_all = Vec::with_capacity(3 * n);
        let mut tw_i_all = Vec::with_capacity(3 * n);
        for &(p, g) in &GPU_NTT_PRIMES {
            tw_f_all.extend_from_slice(&build_twiddles(n, p, g, false));
            tw_i_all.extend_from_slice(&build_twiddles(n, p, g, true));
        }
        self.buf_tw_fwd = Some(
            self.ctx
                .alloc_shared_from_slice(&tw_f_all)
                .ok_or("alloc tw_fwd failed")?,
        );
        self.buf_tw_inv = Some(
            self.ctx
                .alloc_shared_from_slice(&tw_i_all)
                .ok_or("alloc tw_inv failed")?,
        );
        self.buf_a_in = Some(self.ctx.alloc_shared::<u32>(n).ok_or("alloc a_in")?);
        self.buf_b_in = Some(self.ctx.alloc_shared::<u32>(n).ok_or("alloc b_in")?);
        self.buf_a_ntt = Some(self.ctx.alloc_shared::<u32>(3 * n).ok_or("alloc a_ntt")?);
        self.buf_b_ntt = Some(self.ctx.alloc_shared::<u32>(3 * n).ok_or("alloc b_ntt")?);
        self.buf_b_ntt_alt = Some(self.ctx.alloc_shared::<u32>(3 * n).ok_or("alloc b_ntt_alt")?);
        self.buf_c_out = Some(self.ctx.alloc_shared::<u32>(3 * n).ok_or("alloc c_out")?);
        self.buf_garner_out = Some(
            self.ctx
                .alloc_shared::<GarnerWord>(n)
                .ok_or("alloc garner_out")?,
        );
        self.cached_n = n;
        Ok(())
    }

    /// Exact `BigUint` multiplication on Metal GPU via 3-Prime Parallel 2D-Grid RNS-NTT + On-GPU Garner CRT!
    pub fn mul_biguint(&mut self, a: &BigUint, b: &BigUint) -> Result<BigUint, String> {
        if a.is_zero() || b.is_zero() {
            return Ok(BigUint::zero());
        }
        let a_n24 = (a.bit_len() + 23) / 24;
        let b_n24 = (b.bit_len() + 23) / 24;
        let out_len = a_n24 + b_n24;
        let n = out_len.next_power_of_two().max(1024);
        if n > (1usize << 26) {
            return Err("NTT length exceeds 2^26 GPU limit".to_string());
        }
        self.ensure_capacity(n)?;

        let is_square = std::ptr::eq(a, b) || a == b;
        unpack_base24_into(a, self.buf_a_in.as_mut().unwrap().as_mut_slice(), n);
        if !is_square {
            unpack_base24_into(b, self.buf_b_in.as_mut().unwrap().as_mut_slice(), n);
        }

        let primes = [GPU_NTT_PRIMES[0].0, GPU_NTT_PRIMES[1].0, GPU_NTT_PRIMES[2].0];
        let inv_ns = [
            mod_pow_u32(n as u64, (primes[0] as u64) - 2, primes[0] as u64),
            mod_pow_u32(n as u64, (primes[1] as u64) - 2, primes[1] as u64),
            mod_pow_u32(n as u64, (primes[2] as u64) - 2, primes[2] as u64),
        ];
        let inv_n_shoups = [
            shoup32(inv_ns[0], primes[0]),
            shoup32(inv_ns[1], primes[1]),
            shoup32(inv_ns[2], primes[2]),
        ];
        let mu_barretts = [
            ((1u128 << 64) / (primes[0] as u128)) as u64,
            ((1u128 << 64) / (primes[1] as u128)) as u64,
            ((1u128 << 64) / (primes[2] as u128)) as u64,
        ];
        let garner_consts = [
            INV_P0_MOD_P1,
            INV_P0_MOD_P1_SHOUP,
            INV_P0P1_MOD_P2,
            INV_P0P1_MOD_P2_SHOUP,
        ];

        let ok = unsafe {
            dsarho_mtl_run_ntt_mul_3prime(
                self.ctx.raw,
                self.pso_small1024.raw,
                self.pso_radix4.raw,
                self.pso_global.raw,
                self.pso_pointwise.raw,
                self.pso_garner.raw,
                self.buf_a_in.as_ref().unwrap().raw(),
                self.buf_b_in.as_ref().unwrap().raw(),
                self.buf_a_ntt.as_ref().unwrap().raw(),
                self.buf_b_ntt.as_ref().unwrap().raw(),
                self.buf_c_out.as_ref().unwrap().raw(),
                self.buf_garner_out.as_ref().unwrap().raw(),
                self.buf_tw_fwd.as_ref().unwrap().raw(),
                self.buf_tw_inv.as_ref().unwrap().raw(),
                n as u32,
                n.trailing_zeros(),
                out_len as u32,
                self.cached_n as u32,
                if is_square { 1 } else { 0 },
                primes.as_ptr(),
                inv_ns.as_ptr(),
                inv_n_shoups.as_ptr(),
                mu_barretts.as_ptr(),
                garner_consts.as_ptr(),
                BARRETT_M_P2,
            )
        };
        if ok == 0 {
            return Err("fused 3-prime Metal GPU NTT multiply failed".to_string());
        }

        Ok(pack_garner_words_base24(
            self.buf_garner_out.as_ref().unwrap().as_slice(),
            out_len,
        ))
    }

    /// Internal Metal 3-Prime NTT dispatch supporting `mode`:
    /// - `0`: compute Forward NTT(B) into `b_ntt_slot` (`false`=primary, `true`=alt), pointwise `A*B`
    /// - `1`: square (`A*A`, skips B)
    /// - `2`: cached-B (reuses already-transformed `b_ntt_slot`, skips B unpack & Forward NTT!)
    fn dispatch_ntt_raw(
        &mut self,
        n: usize,
        out_len: usize,
        mode: i32,
        use_alt_b: bool,
    ) -> Result<(), String> {
        let primes = [GPU_NTT_PRIMES[0].0, GPU_NTT_PRIMES[1].0, GPU_NTT_PRIMES[2].0];
        let inv_ns = [
            mod_pow_u32(n as u64, (primes[0] as u64) - 2, primes[0] as u64),
            mod_pow_u32(n as u64, (primes[1] as u64) - 2, primes[1] as u64),
            mod_pow_u32(n as u64, (primes[2] as u64) - 2, primes[2] as u64),
        ];
        let inv_n_shoups = [
            shoup32(inv_ns[0], primes[0]),
            shoup32(inv_ns[1], primes[1]),
            shoup32(inv_ns[2], primes[2]),
        ];
        let mu_barretts = [
            ((1u128 << 64) / (primes[0] as u128)) as u64,
            ((1u128 << 64) / (primes[1] as u128)) as u64,
            ((1u128 << 64) / (primes[2] as u128)) as u64,
        ];
        let garner_consts = [
            INV_P0_MOD_P1,
            INV_P0_MOD_P1_SHOUP,
            INV_P0P1_MOD_P2,
            INV_P0P1_MOD_P2_SHOUP,
        ];
        let b_ntt_raw = if use_alt_b {
            self.buf_b_ntt_alt.as_ref().unwrap().raw()
        } else {
            self.buf_b_ntt.as_ref().unwrap().raw()
        };
        let ok = unsafe {
            dsarho_mtl_run_ntt_mul_3prime(
                self.ctx.raw,
                self.pso_small1024.raw,
                self.pso_radix4.raw,
                self.pso_global.raw,
                self.pso_pointwise.raw,
                self.pso_garner.raw,
                self.buf_a_in.as_ref().unwrap().raw(),
                self.buf_b_in.as_ref().unwrap().raw(),
                self.buf_a_ntt.as_ref().unwrap().raw(),
                b_ntt_raw,
                self.buf_c_out.as_ref().unwrap().raw(),
                self.buf_garner_out.as_ref().unwrap().raw(),
                self.buf_tw_fwd.as_ref().unwrap().raw(),
                self.buf_tw_inv.as_ref().unwrap().raw(),
                n as u32,
                n.trailing_zeros(),
                out_len as u32,
                self.cached_n as u32,
                mode,
                primes.as_ptr(),
                inv_ns.as_ptr(),
                inv_n_shoups.as_ptr(),
                mu_barretts.as_ptr(),
                garner_consts.as_ptr(),
                BARRETT_M_P2,
            )
        };
        if ok == 0 {
            Err("fused 3-prime Metal GPU NTT dispatch failed".to_string())
        } else {
            Ok(())
        }
    }

    /// Half-size cyclic wraparound product `(a * b) mod (2^{24 * n_cyc} - 1)` on Metal GPU!
    pub fn mul_cyclic_mod_mersenne(
        &mut self,
        a: &BigUint,
        b: &BigUint,
        n_cyc: usize,
    ) -> Result<Vec<u64>, String> {
        let l_words = (3 * n_cyc) / 8;
        if a.is_zero() || b.is_zero() {
            return Ok(vec![0u64; l_words]);
        }
        if n_cyc > (1usize << 26) || !n_cyc.is_power_of_two() || n_cyc < 1024 {
            return Err("invalid n_cyc for GPU cyclic NTT".to_string());
        }
        self.ensure_capacity(n_cyc)?;
        unpack_base24_into(a, self.buf_a_in.as_mut().unwrap().as_mut_slice(), n_cyc);
        unpack_base24_into(b, self.buf_b_in.as_mut().unwrap().as_mut_slice(), n_cyc);
        self.dispatch_ntt_raw(n_cyc, n_cyc, 0, false)?;
        Ok(pack_garner_words_base24_mod_mersenne(
            self.buf_garner_out.as_ref().unwrap().as_slice(),
            n_cyc,
        ))
    }

    /// Cached-NTT + Half-Size Cyclic Wraparound Chunked Barrett Remainder `a mod b` on Metal GPU!
    /// Caches BOTH `NTT(inv)` (at `n_full` in `buf_b_ntt`) AND half-size `NTT_cyc(b)` (at `n_cyc`
    /// in `buf_b_ntt_alt`) across all streaming chunks — cutting GPU NTT work from 6.0 to 3.0 full
    /// NTT equivalents per chunk with ONE mutex lock!
    pub fn rem_chunked_barrett(
        &mut self,
        a: &BigUint,
        b: &BigUint,
        sb: usize,
        inv: &BigUint,
    ) -> Result<BigUint, String> {
        let sa = a.bit_len();
        let step = (sb - 1).max(64);
        let n_chunks = (sa + step - 1) / step;
        let max_a_hi_n24 = (sb + 2 + 23) / 24;
        let inv_n24 = (inv.bit_len() + 23) / 24;
        let out_full = max_a_hi_n24 + inv_n24;
        let n_full = out_full.next_power_of_two().max(1024);
        let n_cyc = ((sb + 40 + 23) / 24).next_power_of_two().max(1024);
        let l_words = (3 * n_cyc) / 8;
        if n_full > (1usize << 26) || n_cyc > (1usize << 26) {
            return Err("NTT length exceeds 2^26 GPU limit".to_string());
        }
        self.ensure_capacity(n_full.max(n_cyc))?;

        let mut inv_cached = false;
        let mut b_cached = false;
        let mut rem = BigUint::zero();
        for ci in (0..n_chunks).rev() {
            let lo_bit = ci * step;
            let chunk = crate::nfs::bernstein::extract_bit_slice(a, lo_bit, step);
            let cur = if rem.is_zero() {
                chunk
            } else {
                rem.shl(step).add(&chunk)
            };
            if cur < *b {
                rem = cur;
                continue;
            }
            let a_hi = cur.shr(sb - 1);
            if a_hi.is_zero() {
                rem = cur;
                while rem >= *b {
                    rem = rem.sub(b);
                }
                continue;
            }
            let cur_a_hi_n24 = (a_hi.bit_len() + 23) / 24;
            let cur_out_len = (cur_a_hi_n24 + inv_n24).min(n_full);
            unpack_base24_into(&a_hi, self.buf_a_in.as_mut().unwrap().as_mut_slice(), n_full);
            let mode_inv = if inv_cached {
                2
            } else {
                unpack_base24_into(inv, self.buf_b_in.as_mut().unwrap().as_mut_slice(), n_full);
                inv_cached = true;
                0
            };
            self.dispatch_ntt_raw(n_full, cur_out_len, mode_inv, false)?;
            let q = pack_garner_words_base24(
                self.buf_garner_out.as_ref().unwrap().as_slice(),
                cur_out_len,
            )
            .shr(sb + 1);
            if q.is_zero() {
                rem = cur;
                while rem >= *b {
                    rem = rem.sub(b);
                }
                continue;
            }
            unpack_base24_into(&q, self.buf_a_in.as_mut().unwrap().as_mut_slice(), n_cyc);
            let mode_b = if b_cached {
                2
            } else {
                unpack_base24_into(b, self.buf_b_in.as_mut().unwrap().as_mut_slice(), n_cyc);
                b_cached = true;
                0
            };
            self.dispatch_ntt_raw(n_cyc, n_cyc, mode_b, true)?;
            let qb_mod = pack_garner_words_base24_mod_mersenne(
                self.buf_garner_out.as_ref().unwrap().as_slice(),
                n_cyc,
            );
            rem = crate::nfs::bernstein::reconstruct_rem_from_mersenne(&cur, &qb_mod, b, l_words);
        }
        Ok(rem)
    }
}

static GLOBAL_GPU_NTT: OnceLock<Option<Mutex<MetalNttEngine>>> = OnceLock::new();

/// Try multiplying two huge `BigUint`s on the cached fused Single-Command-Buffer Metal GPU NTT engine.
pub fn try_mul_biguint_gpu(a: &BigUint, b: &BigUint) -> Option<BigUint> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    let eng_opt = GLOBAL_GPU_NTT.get_or_init(|| MetalNttEngine::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.mul_biguint(a, b).ok()
}

/// Try half-size cyclic wraparound product `(a * b) mod (2^{24 * n_cyc} - 1)` on Metal GPU.
pub fn try_mul_cyclic_mod_mersenne_gpu(a: &BigUint, b: &BigUint, n_cyc: usize) -> Option<Vec<u64>> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    let eng_opt = GLOBAL_GPU_NTT.get_or_init(|| MetalNttEngine::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.mul_cyclic_mod_mersenne(a, b, n_cyc).ok()
}

/// Try cached-NTT + half-size cyclic wraparound chunked Barrett remainder `a mod b` on Metal GPU.
pub fn try_rem_chunked_barrett_gpu(
    a: &BigUint,
    b: &BigUint,
    sb: usize,
    inv: &BigUint,
) -> Option<BigUint> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    let eng_opt = GLOBAL_GPU_NTT.get_or_init(|| MetalNttEngine::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.rem_chunked_barrett(a, b, sb, inv).ok()
}

// ============================================================================================
// Batched 14-Prime 31-Bit Metal GPU PM-Basis Polynomial Matrix Multiply over 160..192-bit F_q
// ============================================================================================

/// 14 exact 31-bit NTT primes `c * 2^23 + 1 < 2^31` (supports transform lengths up to `N = 2^23 = 8.39M`!).
/// Top 12 primes exceed 365.87 bits (exact for 160-bit q up to k_inner=512, N=2^23);
/// all 14 primes exceed 425.07 bits (exact even for full 192-bit q!).
const PM_GPU_NTT_PRIMES: [(u32, u32); 14] = [
    (2_130_706_433u32, 3u32),  // 254 * 2^23 + 1 (30.99b)
    (2_113_929_217u32, 5u32),  // 252 * 2^23 + 1 (30.98b)
    (2_088_763_393u32, 5u32),  // 249 * 2^23 + 1 (30.96b)
    (2_013_265_921u32, 31u32), // 240 * 2^23 + 1 (30.91b)
    (1_811_939_329u32, 13u32), // 216 * 2^23 + 1 (30.75b)
    (1_711_276_033u32, 29u32), // 204 * 2^23 + 1 (30.67b)
    (1_484_783_617u32, 5u32),  // 177 * 2^23 + 1 (30.47b)
    (1_300_234_241u32, 3u32),  // 155 * 2^23 + 1 (30.28b)
    (1_224_736_769u32, 3u32),  // 146 * 2^23 + 1 (30.19b)
    (1_107_296_257u32, 10u32), // 132 * 2^23 + 1 (30.04b)
    (998_244_353u32, 3u32),    // 119 * 2^23 + 1 (29.89b)
    (897_581_057u32, 3u32),    // 107 * 2^23 + 1 (29.74b)
    (880_803_841u32, 26u32),   // 105 * 2^23 + 1 (29.71b)
    (754_974_721u32, 11u32),   //  90 * 2^23 + 1 (29.49b)
];

#[inline]
fn biguint_to_u64x4(x: &BigUint) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, &w) in x.limbs().iter().take(4).enumerate() {
        out[i] = w;
    }
    out
}

/// Persistent cached Metal GPU Zero-Bitrev Batched Multi-Prime `PM-Basis` Polynomial Matrix Multiplier (`Q = 3`).
pub struct MetalPmNttEngine {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_unpack_dif1024: MetalPso,
    pso_unpack_dif_r2: MetalPso,
    pso_unpack_dif_r4: MetalPso,
    pso_dif_radix4: MetalPso,
    pso_dif1024: MetalPso,
    pso_dit1024: MetalPso,
    pso_radix4: MetalPso,
    pso_global: MetalPso,
    pso_gemm: MetalPso,
    pso_gemm4x4: MetalPso,
    pso_crt_batch: MetalPso,
    cached_n: usize,
    buf_tw_fwd: Option<MetalBuffer<[u32; 2]>>,
    buf_tw_inv: Option<MetalBuffer<[u32; 2]>>,
    buf_a_in: Option<MetalBuffer<u64>>,
    buf_b_in: Option<MetalBuffer<u64>>,
    buf_a_ntt: Option<MetalBuffer<u32>>,
    buf_b_ntt: Option<MetalBuffer<u32>>,
    buf_c_ntt: Option<MetalBuffer<u32>>,
    buf_c_inv_ring: Option<MetalBuffer<u32>>,
    buf_c_acc: Option<MetalBuffer<u64>>,
    buf_frac_acc: Option<MetalBuffer<u64>>,
    buf_out_q3: Option<MetalBuffer<u64>>,
}

impl MetalPmNttEngine {
    pub fn new() -> Result<Self, String> {
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(NTT_MSL)?;
        let pso_unpack_dif1024 = ctx.new_pso(&lib, "ntt_pm_unpack_dif1024")?;
        let pso_unpack_dif_r2 = ctx.new_pso(&lib, "ntt_pm_unpack_dif_r2")?;
        let pso_unpack_dif_r4 = ctx.new_pso(&lib, "ntt_pm_unpack_dif_r4")?;
        let pso_dif_radix4 = ctx.new_pso(&lib, "ntt_pm_stage_dif_radix4")?;
        let pso_dif1024 = ctx.new_pso(&lib, "ntt_pm_dif_small1024")?;
        let pso_dit1024 = ctx.new_pso(&lib, "ntt_pm_dit_small1024")?;
        let pso_radix4 = ctx.new_pso(&lib, "ntt_pm_stage_radix4")?;
        let pso_global = ctx.new_pso(&lib, "ntt_pm_stage_global")?;
        let pso_gemm = ctx.new_pso(&lib, "ntt_pm_gemm_modp")?;
        let pso_gemm4x4 = ctx.new_pso(&lib, "ntt_pm_gemm_modp_4x4")?;
        let pso_crt_batch = ctx.new_pso(&lib, "ntt_pm_crt_accum_batch")?;
        Ok(Self {
            ctx,
            _lib: lib,
            pso_unpack_dif1024,
            pso_unpack_dif_r2,
            pso_unpack_dif_r4,
            pso_dif_radix4,
            pso_dif1024,
            pso_dit1024,
            pso_radix4,
            pso_global,
            pso_gemm,
            pso_gemm4x4,
            pso_crt_batch,
            cached_n: 0,
            buf_tw_fwd: None,
            buf_tw_inv: None,
            buf_a_in: None,
            buf_b_in: None,
            buf_a_ntt: None,
            buf_b_ntt: None,
            buf_c_ntt: None,
            buf_c_inv_ring: None,
            buf_c_acc: None,
            buf_frac_acc: None,
            buf_out_q3: None,
        })
    }

    fn ensure_twiddles(&mut self, n: usize) -> Result<(), String> {
        if self.cached_n >= n && self.buf_tw_fwd.is_some() && self.buf_tw_inv.is_some() {
            return Ok(());
        }
        let m = PM_GPU_NTT_PRIMES.len();
        let mut tw_f_all = Vec::with_capacity(m * n);
        let mut tw_i_all = Vec::with_capacity(m * n);
        for &(p, g) in &PM_GPU_NTT_PRIMES {
            tw_f_all.extend_from_slice(&build_twiddles(n, p, g, false));
            tw_i_all.extend_from_slice(&build_twiddles(n, p, g, true));
        }
        self.buf_tw_fwd = Some(
            self.ctx
                .alloc_shared_from_slice(&tw_f_all)
                .ok_or("alloc pm tw_fwd failed")?,
        );
        self.buf_tw_inv = Some(
            self.ctx
                .alloc_shared_from_slice(&tw_i_all)
                .ok_or("alloc pm tw_inv failed")?,
        );
        self.cached_n = n;
        Ok(())
    }

    fn ensure_buf_u64(
        ctx: &MetalContext,
        slot: &mut Option<MetalBuffer<u64>>,
        need: usize,
        name: &str,
    ) -> Result<(), String> {
        let cur = slot.as_ref().map_or(0, |b| b.len());
        if cur < need {
            *slot = Some(
                ctx.alloc_shared::<u64>(need)
                    .ok_or_else(|| format!("alloc pm {} failed", name))?,
            );
        }
        Ok(())
    }

    fn ensure_buf_u32(
        ctx: &MetalContext,
        slot: &mut Option<MetalBuffer<u32>>,
        need: usize,
        name: &str,
    ) -> Result<(), String> {
        let cur = slot.as_ref().map_or(0, |b| b.len());
        if cur < need {
            *slot = Some(
                ctx.alloc_shared::<u32>(need)
                    .ok_or_else(|| format!("alloc pm {} failed", name))?,
            );
        }
        Ok(())
    }

    /// Exact Metal GPU polynomial matrix multiplication `(R x K) * (K x C) -> (R x C)` over
    /// Montgomery-form `Uint<3>` (`q < 2^192`), returning trimmed slices `out_lo..out_hi`.
    #[allow(clippy::too_many_arguments)]
    pub fn mat_mul_q3(
        &mut self,
        q_big: &BigUint,
        q_inv64: u64,
        a: &[Vec<Uint<3>>],
        r_rows: usize,
        k_inner: usize,
        a_lo: usize,
        a_hi: usize,
        b: &[Vec<Uint<3>>],
        c_cols: usize,
        out_lo: usize,
        out_hi: usize,
        threads: usize,
    ) -> Result<Vec<Vec<Uint<3>>>, String> {
        let total_cells = r_rows * c_cols;
        let out_count = out_hi.saturating_sub(out_lo);
        if total_cells == 0 || k_inner == 0 || out_count == 0 {
            return Ok(vec![Vec::new(); total_cells]);
        }

        let mut max_a_len = 0usize;
        for poly in a {
            let end = poly.len().min(a_hi);
            if end > a_lo {
                max_a_len = max_a_len.max(end - a_lo);
            }
        }
        let mut max_b_len = 0usize;
        for poly in b {
            max_b_len = max_b_len.max(poly.len());
        }
        if max_a_len == 0 || max_b_len == 0 {
            return Ok(vec![Vec::new(); total_cells]);
        }

        let full_len = max_a_len + max_b_len - 1;
        let ntt_len = if out_lo >= max_b_len - 1 {
            max_a_len.max(out_hi).next_power_of_two().max(1024)
        } else {
            full_len.max(out_hi).next_power_of_two().max(1024)
        };
        if ntt_len > (1 << 23) {
            return Err(format!("ntt_len {} exceeds GPU PM-NTT max 2^23", ntt_len));
        }
        let actual_out = out_count.min(full_len.saturating_sub(out_lo));
        if actual_out == 0 {
            return Ok(vec![Vec::new(); total_cells]);
        }

        // Select exact minimal prime count `m` such that prod(p_i) > 2^6 * k_inner * min_len * q^2!
        let min_len = max_a_len.min(max_b_len).max(1);
        let prod_bound_bits = 2 * q_big.bit_len()
            + (k_inner.max(1) * min_len).ilog2() as usize
            + 8;
        let mut num_primes = 0usize;
        let mut acc_bits = 0.0f64;
        for &(p, _) in &PM_GPU_NTT_PRIMES {
            num_primes += 1;
            acc_bits += (p as f64).log2();
            if acc_bits >= prod_bound_bits as f64 {
                break;
            }
        }
        if acc_bits < prod_bound_bits as f64 {
            return Err(format!(
                "q_bits={} needs {}b > 14-prime GPU bound {:.1}b",
                q_big.bit_len(),
                prod_bound_bits,
                acc_bits
            ));
        }

        self.ensure_twiddles(ntt_len)?;

        let polys_a = r_rows * k_inner;
        let polys_b = k_inner * c_cols;
        let polys_c = total_cells;
        // Choose up to 6-prime CRT ring batching (<= 384 MB ring scratch -> cuts c_acc R/W 12.5x!).
        let slot_bytes = polys_c.saturating_mul(ntt_len).saturating_mul(4);
        let crt_batch_p = [6usize, 4, 2, 1]
            .into_iter()
            .find(|&b| b.saturating_mul(slot_bytes) <= 384 * 1024 * 1024)
            .unwrap_or(1)
            .min(num_primes);
        Self::ensure_buf_u64(&self.ctx, &mut self.buf_a_in, polys_a * max_a_len * 3, "a_in")?;
        Self::ensure_buf_u64(&self.ctx, &mut self.buf_b_in, polys_b * max_b_len * 3, "b_in")?;
        Self::ensure_buf_u32(&self.ctx, &mut self.buf_a_ntt, polys_a * ntt_len, "a_ntt")?;
        Self::ensure_buf_u32(&self.ctx, &mut self.buf_b_ntt, polys_b * ntt_len, "b_ntt")?;
        Self::ensure_buf_u32(&self.ctx, &mut self.buf_c_ntt, polys_c * ntt_len, "c_ntt")?;
        Self::ensure_buf_u32(
            &self.ctx,
            &mut self.buf_c_inv_ring,
            crt_batch_p * polys_c * ntt_len,
            "c_inv_ring",
        )?;
        Self::ensure_buf_u64(&self.ctx, &mut self.buf_c_acc, polys_c * actual_out * 4, "c_acc")?;
        Self::ensure_buf_u64(&self.ctx, &mut self.buf_frac_acc, polys_c * actual_out, "frac_acc")?;
        Self::ensure_buf_u64(&self.ctx, &mut self.buf_out_q3, polys_c * actual_out * 3, "out_q3")?;

        // Multi-threaded flat pack of A and B into zero-copy unified shared buffers!
        let a_dst = &mut self.buf_a_in.as_mut().unwrap().as_mut_slice()[..polys_a * max_a_len * 3];
        let b_dst = &mut self.buf_b_in.as_mut().unwrap().as_mut_slice()[..polys_b * max_b_len * 3];
        let nw = threads.max(1).min(10);
        if nw > 1 && polys_a * max_a_len >= 16_384 {
            let chunk_a = (polys_a + nw - 1) / nw;
            let stride_a = max_a_len * 3;
            std::thread::scope(|s| {
                for (ci, dst_ch) in a_dst.chunks_mut(chunk_a * stride_a).enumerate() {
                    let p0 = ci * chunk_a;
                    s.spawn(move || {
                        let cnt = dst_ch.len() / stride_a;
                        for off in 0..cnt {
                            let poly = &a[p0 + off];
                            let sl = &mut dst_ch[off * stride_a..(off + 1) * stride_a];
                            let end = poly.len().min(a_hi);
                            let copy_len = end.saturating_sub(a_lo);
                            for t in 0..copy_len {
                                let l = poly[a_lo + t].limbs;
                                sl[t * 3] = l[0];
                                sl[t * 3 + 1] = l[1];
                                sl[t * 3 + 2] = l[2];
                            }
                            sl[copy_len * 3..].fill(0);
                        }
                    });
                }
            });
            let chunk_b = (polys_b + nw - 1) / nw;
            let stride_b = max_b_len * 3;
            std::thread::scope(|s| {
                for (ci, dst_ch) in b_dst.chunks_mut(chunk_b * stride_b).enumerate() {
                    let p0 = ci * chunk_b;
                    s.spawn(move || {
                        let cnt = dst_ch.len() / stride_b;
                        for off in 0..cnt {
                            let poly = &b[p0 + off];
                            let sl = &mut dst_ch[off * stride_b..(off + 1) * stride_b];
                            let copy_len = poly.len().min(max_b_len);
                            for t in 0..copy_len {
                                let l = poly[t].limbs;
                                sl[t * 3] = l[0];
                                sl[t * 3 + 1] = l[1];
                                sl[t * 3 + 2] = l[2];
                            }
                            sl[copy_len * 3..].fill(0);
                        }
                    });
                }
            });
        } else {
            for (pi, poly) in a.iter().enumerate() {
                let sl = &mut a_dst[pi * max_a_len * 3..(pi + 1) * max_a_len * 3];
                let end = poly.len().min(a_hi);
                let copy_len = end.saturating_sub(a_lo);
                for t in 0..copy_len {
                    let l = poly[a_lo + t].limbs;
                    sl[t * 3] = l[0];
                    sl[t * 3 + 1] = l[1];
                    sl[t * 3 + 2] = l[2];
                }
                sl[copy_len * 3..].fill(0);
            }
            for (pi, poly) in b.iter().enumerate() {
                let sl = &mut b_dst[pi * max_b_len * 3..(pi + 1) * max_b_len * 3];
                let copy_len = poly.len().min(max_b_len);
                for t in 0..copy_len {
                    let l = poly[t].limbs;
                    sl[t * 3] = l[0];
                    sl[t * 3 + 1] = l[1];
                    sl[t * 3 + 2] = l[2];
                }
                sl[copy_len * 3..].fill(0);
            }
        }

        // Precompute exact CRT & 1-limb Montgomery REDC constants for the selected `num_primes` primes!
        let mut p_prod = BigUint::one();
        for &(p, _) in &PM_GPU_NTT_PRIMES[..num_primes] {
            p_prod = p_prod.mul(&BigUint::from_u64(p as u64));
        }
        let r_mod_q = BigUint::one().shl(192).rem(q_big);
        let (g, r_inv_q) = r_mod_q.ext_gcd_mod(q_big);
        if !g.is_one() {
            return Err("q not odd for GPU PM-NTT".to_string());
        }
        let b64_mod_q = BigUint::one().shl(64).rem(q_big);
        let scale_b1 = b64_mod_q.mod_mul(&r_inv_q, q_big);

        let q_limbs = biguint_to_u64x4(q_big);
        let q16_limbs = biguint_to_u64x4(&q_big.shl(4));
        let p_mod_q = biguint_to_u64x4(&p_prod.rem(q_big).mod_mul(&scale_b1, q_big));

        let mut descs = Vec::with_capacity(num_primes);
        for (pi, &(p, _)) in PM_GPU_NTT_PRIMES[..num_primes].iter().enumerate() {
            let p64 = p as u64;
            let p_big = BigUint::from_u64(p64);
            let (p_i_quot, rem) = p_prod.div_rem(&p_big);
            debug_assert!(rem.is_zero());
            let p_i_mod_p = p_i_quot.rem(&p_big).to_u64().unwrap();
            let crt_w_inv = mod_pow_u32(p_i_mod_p, p64 - 2, p64) as u64;
            let inv_n = mod_pow_u32(ntt_len as u64, p64 - 2, p64) as u64;
            let scale_final = ((inv_n * crt_w_inv) % p64) as u32;
            let scale_shoup = shoup32(scale_final, p);
            let pow64_mod_p = ((1u128 << 64) % (p as u128)) as u32;
            let pow128_mod_p = (((pow64_mod_p as u64) * (pow64_mod_p as u64)) % p64) as u32;
            let mu_barrett = ((1u128 << 64) / (p as u128)) as u64;
            let inv_p_87 = ((1u128 << 87) / (p as u128)) as u64;
            let w_big = p_i_quot.rem(q_big).mod_mul(&scale_b1, q_big);
            descs.push(DsarhoPmPrimeDesc {
                p,
                pow64_mod_p,
                pow128_mod_p,
                scale_final,
                scale_shoup,
                tw_offset: (pi * self.cached_n) as u32,
                mu_barrett,
                inv_p_87,
                crt_w: biguint_to_u64x4(&w_big),
            });
        }

        let log_n = ntt_len.trailing_zeros();
        let ok = unsafe {
            dsarho_mtl_run_pm_ntt_matmul(
                self.ctx.raw,
                self.pso_unpack_dif1024.raw,
                self.pso_unpack_dif_r2.raw,
                self.pso_unpack_dif_r4.raw,
                self.pso_dif_radix4.raw,
                self.pso_dif1024.raw,
                self.pso_dit1024.raw,
                self.pso_radix4.raw,
                self.pso_global.raw,
                self.pso_gemm.raw,
                self.pso_gemm4x4.raw,
                self.pso_crt_batch.raw,
                self.buf_a_in.as_ref().unwrap().raw(),
                self.buf_b_in.as_ref().unwrap().raw(),
                self.buf_a_ntt.as_ref().unwrap().raw(),
                self.buf_b_ntt.as_ref().unwrap().raw(),
                self.buf_c_ntt.as_ref().unwrap().raw(),
                self.buf_c_inv_ring.as_ref().unwrap().raw(),
                self.buf_c_acc.as_ref().unwrap().raw(),
                self.buf_frac_acc.as_ref().unwrap().raw(),
                self.buf_out_q3.as_ref().unwrap().raw(),
                self.buf_tw_fwd.as_ref().unwrap().raw(),
                self.buf_tw_inv.as_ref().unwrap().raw(),
                ntt_len as u32,
                log_n,
                r_rows as u32,
                k_inner as u32,
                c_cols as u32,
                max_a_len as u32,
                max_b_len as u32,
                out_lo as u32,
                actual_out as u32,
                num_primes as u32,
                crt_batch_p as u32,
                descs.as_ptr(),
                q_limbs.as_ptr(),
                q16_limbs.as_ptr(),
                p_mod_q.as_ptr(),
                q_inv64,
            )
        };
        if ok == 0 {
            return Err("Metal PM-NTT command buffer failed".to_string());
        }

        // Parallel unpack from zero-copy unified shared `buf_out_q3` -> Vec<Vec<Uint<3>>>
        let src_out = &self.buf_out_q3.as_ref().unwrap().as_slice()[..polys_c * actual_out * 3];
        let mut flat = vec![Vec::new(); polys_c];
        let unpack_cell = |cell: usize, dst: &mut Vec<Uint<3>>| {
            let base = cell * actual_out * 3;
            let mut end = actual_out;
            while end > 0 {
                let off = base + (end - 1) * 3;
                if (src_out[off] | src_out[off + 1] | src_out[off + 2]) != 0 {
                    break;
                }
                end -= 1;
            }
            if end == 0 {
                return;
            }
            let mut poly = Vec::with_capacity(end);
            for t in 0..end {
                let off = base + t * 3;
                poly.push(Uint {
                    limbs: [src_out[off], src_out[off + 1], src_out[off + 2]],
                });
            }
            *dst = poly;
        };

        if nw > 1 && polys_c >= 4 && actual_out >= 128 {
            let chunk = (polys_c + nw - 1) / nw;
            std::thread::scope(|s| {
                for (ci, out_ch) in flat.chunks_mut(chunk).enumerate() {
                    let base = ci * chunk;
                    s.spawn(move || {
                        for (off, dst) in out_ch.iter_mut().enumerate() {
                            unpack_cell(base + off, dst);
                        }
                    });
                }
            });
        } else {
            for (cell, dst) in flat.iter_mut().enumerate() {
                unpack_cell(cell, dst);
            }
        }
        Ok(flat)
    }
}

static GLOBAL_GPU_PM_NTT: OnceLock<Option<Mutex<MetalPmNttEngine>>> = OnceLock::new();

/// Try running Metal GPU batched multi-prime `PM-Basis` polynomial matrix multiply (`Q = 3`).
#[allow(clippy::too_many_arguments)]
pub fn try_pm_ntt_mat_mul_q3(
    q_big: &BigUint,
    q_inv64: u64,
    a: &[Vec<Uint<3>>],
    r_rows: usize,
    k_inner: usize,
    a_lo: usize,
    a_hi: usize,
    b: &[Vec<Uint<3>>],
    c_cols: usize,
    out_lo: usize,
    out_hi: usize,
    threads: usize,
) -> Option<Vec<Vec<Uint<3>>>> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    let eng_opt = GLOBAL_GPU_PM_NTT.get_or_init(|| MetalPmNttEngine::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard
        .mat_mul_q3(
            q_big, q_inv64, a, r_rows, k_inner, a_lo, a_hi, b, c_cols, out_lo, out_hi, threads,
        )
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mont::MontCtx;
    use crate::nfs::ntt::NttCrtCtx;
    use crate::rng::Rng;

    #[test]
    fn test_gpu_pm_basis_ntt_exact() {
        let (p, _, q, _, _) = crate::generate_dsa_instance(1024, 160, 42);
        let _ = p;
        let mont = MontCtx::<3>::new(&q);
        let ntt = NttCrtCtx::<3>::new(&mont, &q, 1024, 16).expect("NttCrtCtx failed");
        let mut rng = Rng::from_seed(0x9A_BA515_160);

        // Compare ALL log_n paths (N=1024 dif1024, N=2048 odd dif_r2, N=4096 even dif_r4)
        // AND both 4x4 (aligned + non-multiple-of-4) and 2x2 GEMM paths bit-for-bit against CPU!
        for &(r_rows, k_inner, c_cols, a_len, b_len, out_lo, out_hi) in &[
            (4usize, 8usize, 4usize, 500usize, 500usize, 0usize, 999usize),       // N=1024 (log_n=10), 4x4
            (4, 8, 4, 600, 500, 0, 1099),                                          // N=2048 (odd log_n=11), 4x4
            (4, 8, 4, 600, 500, 499, 900),                                         // N=1024 middle-product, 4x4
            (5, 6, 7, 1200, 1100, 0, 2299),                                        // N=4096 (even log_n=12), non-mult-4 4x4
            (3, 4, 3, 600, 500, 0, 1099),                                          // N=2048, 2x2 fallback
        ] {
            let ntt_c = NttCrtCtx::<3>::new(&mont, &q, a_len.max(b_len), k_inner).expect("NttCrtCtx failed");
            let a: Vec<Vec<Uint<3>>> = (0..r_rows * k_inner)
                .map(|_| {
                    (0..a_len)
                        .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_below(&q, &mut rng))))
                        .collect()
                })
                .collect();
            let b: Vec<Vec<Uint<3>>> = (0..k_inner * c_cols)
                .map(|_| {
                    (0..b_len)
                        .map(|_| mont.to_mont(&Uint::<3>::from_biguint(&BigUint::random_below(&q, &mut rng))))
                        .collect()
                })
                .collect();
            let a_lo = if out_lo > 0 { 100 } else { 0 };
            let cpu = ntt_c.mat_mul_dyn(&a, r_rows, k_inner, a_lo, a_len, &b, c_cols, out_lo, out_hi, 4);
            if let Some(gpu) = try_pm_ntt_mat_mul_q3(
                &q,
                mont.p_inv,
                &a,
                r_rows,
                k_inner,
                a_lo,
                a_len,
                &b,
                c_cols,
                out_lo,
                out_hi,
                4,
            ) {
                assert_eq!(gpu.len(), cpu.len(), "GPU PM-NTT cell count mismatch");
                for (idx, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
                    assert_eq!(
                        g, c,
                        "GPU PM-NTT mismatch at cell {} for ({}x{}x{}, len={}/{}, out={}..{})",
                        idx, r_rows, k_inner, c_cols, a_len, b_len, out_lo, out_hi
                    );
                }
            }
        }
        let _ = ntt;
    }
}
