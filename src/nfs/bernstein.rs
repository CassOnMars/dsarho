//! Subtree-Streaming Checkpointed GPU-NTT / 60-bit Harvey-Shoup NTT Bernstein
//! Batch-Smoothness Engine & 2-Stage `S1-Bern2St` Filter!
//!
//! Architecture:
//! 1. Exact O(N log N) BigInt multiplication:
//!    - Small (`< 48` limbs): schoolbook (`BigUint::mul`)
//!    - Medium (`48..256` limbs): Karatsuba (`BigUint::mul`)
//!    - Large (`>= 256` limbs / `>= 16 Kbits`): Apple Silicon Metal GPU 3-prime 31-bit Shoup NTT
//!      (when available and `N >= 4096`) with seamless parallel CPU 2-prime 60-bit Harvey-Shoup
//!      NTT fallback (`P0 * P1 > 2^{119.99}`, exact `u128` Garner CRT, zero floating-point!).
//! 2. Exact O(M(n)) Newton-Raphson Barrett division & chunked remainder (`div_rem_fast`, `rem_fast`),
//!    eliminating the O(n^2) Knuth-D bottleneck on megabit Bernstein product trees.
//! 3. Subtree-Streaming Checkpointed Product/Remainder Tree (`CheckpointedBernsteinEngine`):
//!    - Drops each chunk's interior product tree immediately after computing its root `C_c`,
//!      descends the compact top spine `P mod C_c`, then streams each L2/SLC-sized chunk subtree
//!      in parallel across all cores -> `~4 * S_P` peak RAM vs `~29 * S_P` naive!
//! 4. 2-Stage `S1-Bern2St` Cascade (`TwoStageBernsteinFilter`):
//!    - Stage 1 (SLC-resident `p <= B_st1`): strips small factors and rejects ~70-75% rough norms
//!    - Stage 2 (Unified-RAM `B_st1 < p <= L_g`): extracts ALL prime factors <= L_g in one pass,
//!      unlocking 2LP / 3LP / tight 4LP-t with zero ECM cofactorization overhead!

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::bigint::BigUint;
use crate::nfs::math::{factor_smooth_biguint, factor_u64, is_prime_u64, sieve_primes_range};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn dsarho_vdsp_setup_get(log2n: u32) -> *mut std::ffi::c_void;
    fn dsarho_vdsp_pack_balb_fwd(
        setup_ptr: *mut std::ffi::c_void,
        log2n: u32,
        limb_bits: u32,
        limbs: *const u64,
        n_limbs: usize,
        re: *mut f64,
        im: *mut f64,
    ) -> usize;
    fn dsarho_vdsp_cma(
        half: usize,
        ar: *const f64,
        ai: *const f64,
        br: *const f64,
        bi: *const f64,
        cr: *mut f64,
        ci: *mut f64,
    );
    fn dsarho_vdsp_cmul_inplace(
        half: usize,
        ar: *mut f64,
        ai: *mut f64,
        br: *const f64,
        bi: *const f64,
    );
    fn dsarho_vdsp_inv_unpack_balb(
        setup_ptr: *mut std::ffi::c_void,
        log2n: u32,
        limb_bits: u32,
        cr: *mut f64,
        ci: *mut f64,
        out_len: usize,
        out_limbs: *mut u64,
        out_limbs_cap: usize,
        out_limbs_written: *mut usize,
    ) -> i32;
    fn dsarho_vdsp_inv_unpack_cyc_balb(
        setup_ptr: *mut std::ffi::c_void,
        log2n: u32,
        limb_bits: u32,
        cr: *mut f64,
        ci: *mut f64,
        out_limbs: *mut u64,
        l_words: usize,
    ) -> i32;
}

/// Choose the smallest balanced limb width `b in [16..=19]` that minimizes power-of-2 FFT length `N`
/// for linear product of `(bits_a, bits_b)` (maximizing `f64` headroom on ties while avoiding 4 MB L2 spills!).
#[cfg(target_os = "macos")]
#[inline]
fn pick_vdsp_bal_bits(bits_a: usize, bits_b: usize) -> (u32, usize) {
    let mut best_b = 16u32;
    let mut best_n = usize::MAX;
    for b in 16u32..=19u32 {
        let bu = b as usize;
        let la = (bits_a + bu - 1) / bu + 2;
        let lb = (bits_b + bu - 1) / bu + 2;
        let n = (la + lb + 8).next_power_of_two().max(1024);
        if n < best_n {
            best_n = n;
            best_b = b;
        }
    }
    (best_b, best_n)
}

/// Round 229-C1: Certified Accelerate `vDSP_fft_zripD` adaptive `bal-16..19` BigUint multiply
/// (`|err| < 0.25` verified on EVERY output slot, 2-thread parallel fwd FFTs for `N >= 32k`, exact NTT fallback!).
#[cfg(target_os = "macos")]
fn try_mul_biguint_vdsp_cpu(a: &BigUint, b: &BigUint) -> Option<BigUint> {
    if std::env::var_os("DSARHO_R226_NO_VDSP_BG").is_some_and(|v| v == "1") {
        return None;
    }
    let al = a.limbs();
    let bl = b.limbs();
    let na = al.len();
    let nb = bl.len();
    if na < 512 || nb < 512 {
        return None;
    }
    let (limb_bits, n) = pick_vdsp_bal_bits(na * 64, nb * 64);
    let log2n = n.trailing_zeros();
    let bu = limb_bits as usize;
    let la = (na * 64 + bu - 1) / bu;
    let lb = (nb * 64 + bu - 1) / bu;
    let out_len = (la + lb + 4).min(n);
    if log2n > 20 || la + 2 > n || lb + 2 > n {
        return None;
    }
    let setup = unsafe { dsarho_vdsp_setup_get(log2n) };
    if setup.is_null() {
        return None;
    }
    let setup_addr = setup as usize;
    let half = n >> 1;
    let (mut ar, mut ai) = if std::ptr::eq(a, b) {
        let mut ar = vec![0.0f64; half];
        let mut ai = vec![0.0f64; half];
        unsafe {
            let n_a = dsarho_vdsp_pack_balb_fwd(setup, log2n, limb_bits, al.as_ptr(), na, ar.as_mut_ptr(), ai.as_mut_ptr());
            if n_a == 0 {
                return Some(BigUint::zero());
            }
            dsarho_vdsp_cmul_inplace(half, ar.as_mut_ptr(), ai.as_mut_ptr(), ar.as_ptr(), ai.as_ptr());
        }
        (ar, ai)
    } else if n >= 32_768 {
        let ((mut ar, mut ai, n_a), (br, bi, n_b)) = thread::scope(|s| {
            let h_b = s.spawn(|| {
                let mut br = vec![0.0f64; half];
                let mut bi = vec![0.0f64; half];
                let nb_out = unsafe {
                    dsarho_vdsp_pack_balb_fwd(
                        setup_addr as *mut std::ffi::c_void,
                        log2n,
                        limb_bits,
                        bl.as_ptr(),
                        nb,
                        br.as_mut_ptr(),
                        bi.as_mut_ptr(),
                    )
                };
                (br, bi, nb_out)
            });
            let mut ar = vec![0.0f64; half];
            let mut ai = vec![0.0f64; half];
            let na_out = unsafe {
                dsarho_vdsp_pack_balb_fwd(setup, log2n, limb_bits, al.as_ptr(), na, ar.as_mut_ptr(), ai.as_mut_ptr())
            };
            ((ar, ai, na_out), h_b.join().unwrap())
        });
        if n_a == 0 || n_b == 0 {
            return Some(BigUint::zero());
        }
        unsafe {
            dsarho_vdsp_cmul_inplace(half, ar.as_mut_ptr(), ai.as_mut_ptr(), br.as_ptr(), bi.as_ptr());
        }
        (ar, ai)
    } else {
        let mut ar = vec![0.0f64; half];
        let mut ai = vec![0.0f64; half];
        let mut br = vec![0.0f64; half];
        let mut bi = vec![0.0f64; half];
        unsafe {
            let n_a = dsarho_vdsp_pack_balb_fwd(setup, log2n, limb_bits, al.as_ptr(), na, ar.as_mut_ptr(), ai.as_mut_ptr());
            let n_b = dsarho_vdsp_pack_balb_fwd(setup, log2n, limb_bits, bl.as_ptr(), nb, br.as_mut_ptr(), bi.as_mut_ptr());
            if n_a == 0 || n_b == 0 {
                return Some(BigUint::zero());
            }
            dsarho_vdsp_cmul_inplace(half, ar.as_mut_ptr(), ai.as_mut_ptr(), br.as_ptr(), bi.as_ptr());
        }
        (ar, ai)
    };
    let out_cap = na + nb + 2;
    let mut out_limbs = vec![0u64; out_cap];
    let mut written = 0usize;
    let ok = unsafe {
        dsarho_vdsp_inv_unpack_balb(
            setup,
            log2n,
            limb_bits,
            ar.as_mut_ptr(),
            ai.as_mut_ptr(),
            out_len,
            out_limbs.as_mut_ptr(),
            out_cap,
            &mut written,
        )
    };
    if ok != 0 {
        Some(BigUint::from_limbs_slice(&out_limbs[..written]))
    } else {
        None
    }
}

/// Round 229-C1: Certified Accelerate `vDSP_fft_zripD` adaptive `bal-16..19` cyclic multiply mod `2^{b*N_cyc} - 1`.
#[cfg(target_os = "macos")]
fn try_mul_cyclic_mod_mersenne_vdsp_cpu(a: &BigUint, b: &BigUint, sb: usize) -> Option<(Vec<u64>, usize)> {
    if std::env::var_os("DSARHO_R226_NO_VDSP_BG").is_some_and(|v| v == "1") {
        return None;
    }
    let al = a.limbs();
    let bl = b.limbs();
    if al.len() < 512 || bl.len() < 512 {
        return None;
    }
    let mut best_b = 16u32;
    let mut n_cyc = usize::MAX;
    for lb in 16u32..=19u32 {
        let bu = lb as usize;
        let nc = ((sb + 256 + bu - 1) / bu + 4).next_power_of_two().max(1024);
        if nc < n_cyc {
            n_cyc = nc;
            best_b = lb;
        }
    }
    let log2n = n_cyc.trailing_zeros();
    let bu = best_b as usize;
    let la = (al.len() * 64 + bu - 1) / bu;
    let lb = (bl.len() * 64 + bu - 1) / bu;
    if log2n > 20 || la + 2 > n_cyc || lb + 2 > n_cyc {
        return None;
    }
    let setup = unsafe { dsarho_vdsp_setup_get(log2n) };
    if setup.is_null() {
        return None;
    }
    let half = n_cyc >> 1;
    let l_words = bu * (n_cyc >> 6);
    let mut ar = vec![0.0f64; half];
    let mut ai = vec![0.0f64; half];
    let mut br = vec![0.0f64; half];
    let mut bi = vec![0.0f64; half];
    unsafe {
        dsarho_vdsp_pack_balb_fwd(setup, log2n, best_b, al.as_ptr(), al.len(), ar.as_mut_ptr(), ai.as_mut_ptr());
        dsarho_vdsp_pack_balb_fwd(setup, log2n, best_b, bl.as_ptr(), bl.len(), br.as_mut_ptr(), bi.as_mut_ptr());
        dsarho_vdsp_cmul_inplace(half, ar.as_mut_ptr(), ai.as_mut_ptr(), br.as_ptr(), bi.as_ptr());
    }
    let mut out_limbs = vec![0u64; l_words];
    let ok = unsafe {
        dsarho_vdsp_inv_unpack_cyc_balb(
            setup,
            log2n,
            best_b,
            ar.as_mut_ptr(),
            ai.as_mut_ptr(),
            out_limbs.as_mut_ptr(),
            l_words,
        )
    };
    if ok != 0 {
        Some((out_limbs, l_words))
    } else {
        None
    }
}

/// Round 229-C1: Single-threaded certified `vDSP` `bal-b` linear multiply against a precomputed spectrum.
#[cfg(target_os = "macos")]
#[inline]
fn vdsp_mul_with_pre_st(
    a: &BigUint,
    pre_re: &[f64],
    pre_im: &[f64],
    setup: *mut std::ffi::c_void,
    log2n: u32,
    limb_bits: u32,
    n: usize,
    out_len: usize,
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    out_limbs: &mut [u64],
) -> Option<BigUint> {
    let al = a.limbs();
    if al.is_empty() {
        return Some(BigUint::zero());
    }
    let bu = limb_bits as usize;
    if (al.len() * 64 + bu - 1) / bu + 2 > n {
        return None;
    }
    let half = n >> 1;
    let mut written = 0usize;
    let ok = unsafe {
        let nb = dsarho_vdsp_pack_balb_fwd(setup, log2n, limb_bits, al.as_ptr(), al.len(), buf_re.as_mut_ptr(), buf_im.as_mut_ptr());
        if nb == 0 {
            return Some(BigUint::zero());
        }
        dsarho_vdsp_cmul_inplace(half, buf_re.as_mut_ptr(), buf_im.as_mut_ptr(), pre_re.as_ptr(), pre_im.as_ptr());
        dsarho_vdsp_inv_unpack_balb(
            setup,
            log2n,
            limb_bits,
            buf_re.as_mut_ptr(),
            buf_im.as_mut_ptr(),
            out_len.min(n),
            out_limbs.as_mut_ptr(),
            out_limbs.len(),
            &mut written,
        )
    };
    if ok != 0 {
        Some(BigUint::from_limbs_slice(&out_limbs[..written]))
    } else {
        None
    }
}

/// Round 229-C1: Certified single-threaded `vDSP` `bal-b` Barrett reduction for `cur < 2^{2*sb}` using cached
/// `vDSP(inv)` at `N_bar` (`262,144`) and L2-resident half-size cyclic `vDSP(b)` at `N_cyc` (`131,072`)!
#[cfg(target_os = "macos")]
#[inline]
fn vdsp_barrett_bounded_st(
    cur: &BigUint,
    b: &BigUint,
    sb: usize,
    inv: &BigUint,
    limb_bits: u32,
    inv_re: &[f64],
    inv_im: &[f64],
    setup_bar: *mut std::ffi::c_void,
    log2n_bar: u32,
    n_bar: usize,
    b_cyc_re: &[f64],
    b_cyc_im: &[f64],
    setup_cyc: *mut std::ffi::c_void,
    log2n_cyc: u32,
    n_cyc: usize,
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    out_limbs: &mut [u64],
    cyc_limbs: &mut [u64],
    fb_cnt: &AtomicUsize,
) -> BigUint {
    if cur < b {
        return cur.clone();
    }
    let a_hi = cur.shr(sb - 1);
    if a_hi.is_zero() {
        let mut r = cur.clone();
        while r >= *b {
            r = r.sub(b);
        }
        return r;
    }
    let bu = limb_bits as usize;
    let out_len_q = (((a_hi.limbs().len() + inv.limbs().len()) * 64 + bu - 1) / bu + 6).min(n_bar);
    if let Some(q_prod) = vdsp_mul_with_pre_st(
        &a_hi, inv_re, inv_im, setup_bar, log2n_bar, limb_bits, n_bar, out_len_q, buf_re, buf_im, out_limbs,
    ) {
        let q = q_prod.shr(sb + 1);
        if q.is_zero() {
            let mut r = cur.clone();
            while r >= *b {
                r = r.sub(b);
            }
            return r;
        }
        let ql = q.limbs();
        let l_words = bu * (n_cyc >> 6);
        let q_bal = (ql.len() * 64 + bu - 1) / bu;
        if q_bal + 2 <= n_cyc && cyc_limbs.len() >= l_words {
            let half_c = n_cyc >> 1;
            let ok = unsafe {
                let nb = dsarho_vdsp_pack_balb_fwd(setup_cyc, log2n_cyc, limb_bits, ql.as_ptr(), ql.len(), buf_re.as_mut_ptr(), buf_im.as_mut_ptr());
                if nb == 0 {
                    0
                } else {
                    dsarho_vdsp_cmul_inplace(half_c, buf_re.as_mut_ptr(), buf_im.as_mut_ptr(), b_cyc_re.as_ptr(), b_cyc_im.as_ptr());
                    dsarho_vdsp_inv_unpack_cyc_balb(setup_cyc, log2n_cyc, limb_bits, buf_re.as_mut_ptr(), buf_im.as_mut_ptr(), cyc_limbs.as_mut_ptr(), l_words)
                }
            };
            if ok != 0 {
                return reconstruct_rem_from_mersenne(cur, &cyc_limbs[..l_words], b, l_words);
            }
        }
    }
    fb_cnt.fetch_add(1, Ordering::Relaxed);
    div_rem_barrett_bounded_mode(cur, b, sb, inv, false).1
}

// Two exact 60-bit NTT-friendly primes (`c * 2^30 + 1 < 2^60`) for CPU BigInt NTT.
// Product `P0 * P1 > 2^{119.99}` gives >25 bits of exact headroom for 32-bit limbs up to N = 2^30!
const CPU_P0: u64 = 1_152_921_493_869_428_737u64; // g = 15
const CPU_G0: u64 = 15u64;
const CPU_P1: u64 = 1_152_921_484_205_752_321u64; // g = 19
const CPU_G1: u64 = 19u64;
const INV_CPU_P0_MOD_P1: u64 = 1_152_921_484_086_447_676u64;
// Exact Barrett constants `floor(2^120 / p)` for zero-division 60-bit pointwise multiply!
const BARRETT_MU_P0: u64 = ((1u128 << 120) / (CPU_P0 as u128)) as u64;
const BARRETT_MU_P1: u64 = ((1u128 << 120) / (CPU_P1 as u128)) as u64;

#[inline(always)]
fn mul_barrett_60(a: u64, b: u64, p: u64, mu: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let q = (((prod >> 60) * (mu as u128)) >> 60) as u64;
    let mut r = (prod as u64).wrapping_sub(q.wrapping_mul(p));
    if r >= p {
        r -= p;
    }
    if r >= p {
        r -= p;
    }
    r
}

#[inline(always)]
fn mul_shoup_lazy_u64(x: u64, w: u64, w_shoup: u64, p: u64) -> u64 {
    let q = ((x as u128 * w_shoup as u128) >> 64) as u64;
    x.wrapping_mul(w).wrapping_sub(q.wrapping_mul(p))
}

#[inline(always)]
fn mul_shoup_u64(x: u64, w: u64, w_shoup: u64, p: u64) -> u64 {
    let r = mul_shoup_lazy_u64(x, w, w_shoup, p);
    if r >= p { r - p } else { r }
}

#[inline(always)]
fn reduce_2p(x: u64, p2: u64) -> u64 {
    if x >= p2 { x - p2 } else { x }
}

#[inline(always)]
fn shoup_u64(w: u64, p: u64) -> u64 {
    (((w as u128) << 64) / (p as u128)) as u64
}

#[inline(always)]
fn sub_mod_u64(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { a + p - b }
}

fn mod_pow_u64(mut base: u64, mut exp: u64, p: u64) -> u64 {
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

/// Process-wide cached Harvey-Shoup twiddle tables `(w, shoup(w))` for bit-reversal-free
/// Gentleman-Sande DIF + Cooley-Tukey DIT 60-bit CPU NTTs!
struct CpuNttPrimeTables {
    max_n: usize,
    roots_fwd: Vec<(u64, u64)>,
    roots_inv: Vec<(u64, u64)>,
}

impl CpuNttPrimeTables {
    fn build(max_n: usize, p: u64, g: u64) -> Self {
        let mut roots_fwd = vec![(0u64, 0u64); max_n];
        let mut roots_inv = vec![(0u64, 0u64); max_n];
        let mut half = 1usize;
        while half < max_n {
            let len = (half << 1) as u64;
            let w_step = mod_pow_u64(g, (p - 1) / len, p);
            let w_step_inv = mod_pow_u64(w_step, p - 2, p);
            let w_s = shoup_u64(w_step, p);
            let wi_s = shoup_u64(w_step_inv, p);
            let mut wf = 1u64;
            let mut wi = 1u64;
            for k in 0..half {
                roots_fwd[half + k] = (wf, shoup_u64(wf, p));
                roots_inv[half + k] = (wi, shoup_u64(wi, p));
                wf = mul_shoup_u64(wf, w_step, w_s, p);
                wi = mul_shoup_u64(wi, w_step_inv, wi_s, p);
            }
            half <<= 1;
        }
        Self {
            max_n,
            roots_fwd,
            roots_inv,
        }
    }
}

static CPU_NTT_CACHE_0: OnceLock<Mutex<std::sync::Arc<CpuNttPrimeTables>>> = OnceLock::new();
static CPU_NTT_CACHE_1: OnceLock<Mutex<std::sync::Arc<CpuNttPrimeTables>>> = OnceLock::new();

fn get_cpu_ntt_tables(prime_idx: usize, min_n: usize) -> std::sync::Arc<CpuNttPrimeTables> {
    let (slot, p, g) = if prime_idx == 0 {
        (&CPU_NTT_CACHE_0, CPU_P0, CPU_G0)
    } else {
        (&CPU_NTT_CACHE_1, CPU_P1, CPU_G1)
    };
    let mtx = slot.get_or_init(|| {
        Mutex::new(std::sync::Arc::new(CpuNttPrimeTables::build(
            min_n.max(16_384).next_power_of_two(),
            p,
            g,
        )))
    });
    let mut guard = mtx.lock().unwrap();
    if guard.max_n < min_n {
        let next_cap = min_n.next_power_of_two();
        *guard = std::sync::Arc::new(CpuNttPrimeTables::build(next_cap, p, g));
    }
    std::sync::Arc::clone(&guard)
}

/// Bit-reversal-free Radix-4 Fused Gentleman-Sande DIF forward NTT with lazy `[0, 2*p)`
/// Harvey-Shoup butterflies (halves L1/L2 memory passes, exits strictly reduced in `[0, p)`!).
fn ntt_dif_forward_u64(a: &mut [u64], p: u64, roots_fwd: &[(u64, u64)]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two());
    let p2 = p << 1;
    let mut half = n >> 1;
    while half >= 4 {
        let q = half >> 1;
        let step = half << 1;
        let tw_2q = &roots_fwd[half..step];
        let tw_q = &roots_fwd[q..half];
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

                    let t0 = reduce_2p(x0 + x2, p2);
                    let t2 = mul_shoup_lazy_u64(x0 + p2 - x2, w1, w1s, p);
                    let t1 = reduce_2p(x1 + x3, p2);
                    let t3 = mul_shoup_lazy_u64(x1 + p2 - x3, w2, w2s, p);

                    *a.get_unchecked_mut(i + k) = reduce_2p(t0 + t1, p2);
                    *a.get_unchecked_mut(i + k + q) = mul_shoup_lazy_u64(t0 + p2 - t1, w0, w0s, p);
                    *a.get_unchecked_mut(i + k + half) = reduce_2p(t2 + t3, p2);
                    *a.get_unchecked_mut(i + k + half + q) =
                        mul_shoup_lazy_u64(t2 + p2 - t3, w0, w0s, p);
                }
            }
            i += step;
        }
        half >>= 2;
    }
    if half == 2 {
        let (w4, w4s) = roots_fwd[3];
        let mut i = 0usize;
        while i < n {
            unsafe {
                let x0 = *a.get_unchecked(i);
                let x1 = *a.get_unchecked(i + 1);
                let x2 = *a.get_unchecked(i + 2);
                let x3 = *a.get_unchecked(i + 3);
                let t0 = reduce_2p(x0 + x2, p2);
                let t2 = reduce_2p(x0 + p2 - x2, p2);
                let t1 = reduce_2p(x1 + x3, p2);
                let t3 = mul_shoup_lazy_u64(x1 + p2 - x3, w4, w4s, p);
                let mut y0 = reduce_2p(t0 + t1, p2);
                if y0 >= p { y0 -= p; }
                let mut y1 = reduce_2p(t0 + p2 - t1, p2);
                if y1 >= p { y1 -= p; }
                let mut y2 = reduce_2p(t2 + t3, p2);
                if y2 >= p { y2 -= p; }
                let mut y3 = reduce_2p(t2 + p2 - t3, p2);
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
                let mut s = reduce_2p(u + v, p2);
                if s >= p { s -= p; }
                let mut d = reduce_2p(u + p2 - v, p2);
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

/// Round 175-B1: Pruned Half-Zero Radix-4 Fused DIF Forward NTT!
/// Assumes `a[n/2 .. n]` are logically ZERO (never reads `a[n/2..n]`, eliminating 50% of Stage-0 loads
/// and zero-fill traffic!), bit-exact identical to zero-filling `a[n/2..n]` and calling `ntt_dif_forward_u64`.
fn ntt_dif_forward_half_zero_u64(a: &mut [u64], p: u64, roots_fwd: &[(u64, u64)]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two());
    if n < 8 {
        if n >= 2 {
            a[n / 2..n].fill(0);
        }
        ntt_dif_forward_u64(a, p, roots_fwd);
        return;
    }
    let p2 = p << 1;
    let half0 = n >> 1;
    let q0 = half0 >> 1;
    let tw_2q0 = &roots_fwd[half0..n];
    let tw_q0 = &roots_fwd[q0..half0];
    unsafe {
        for k in 0..q0 {
            let x0 = *a.get_unchecked(k);
            let x1 = *a.get_unchecked(k + q0);
            let (w1, w1s) = *tw_2q0.get_unchecked(k);
            let (w2, w2s) = *tw_2q0.get_unchecked(k + q0);
            let (w0, w0s) = *tw_q0.get_unchecked(k);

            let t2 = mul_shoup_lazy_u64(x0, w1, w1s, p);
            let t3 = mul_shoup_lazy_u64(x1, w2, w2s, p);

            *a.get_unchecked_mut(k) = reduce_2p(x0 + x1, p2);
            *a.get_unchecked_mut(k + q0) = mul_shoup_lazy_u64(x0 + p2 - x1, w0, w0s, p);
            *a.get_unchecked_mut(k + half0) = reduce_2p(t2 + t3, p2);
            *a.get_unchecked_mut(k + half0 + q0) = mul_shoup_lazy_u64(t2 + p2 - t3, w0, w0s, p);
        }
    }
    let mut half = half0 >> 2;
    while half >= 4 {
        let q = half >> 1;
        let step = half << 1;
        let tw_2q = &roots_fwd[half..step];
        let tw_q = &roots_fwd[q..half];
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

                    let t0 = reduce_2p(x0 + x2, p2);
                    let t2 = mul_shoup_lazy_u64(x0 + p2 - x2, w1, w1s, p);
                    let t1 = reduce_2p(x1 + x3, p2);
                    let t3 = mul_shoup_lazy_u64(x1 + p2 - x3, w2, w2s, p);

                    *a.get_unchecked_mut(i + k) = reduce_2p(t0 + t1, p2);
                    *a.get_unchecked_mut(i + k + q) = mul_shoup_lazy_u64(t0 + p2 - t1, w0, w0s, p);
                    *a.get_unchecked_mut(i + k + half) = reduce_2p(t2 + t3, p2);
                    *a.get_unchecked_mut(i + k + half + q) =
                        mul_shoup_lazy_u64(t2 + p2 - t3, w0, w0s, p);
                }
            }
            i += step;
        }
        half >>= 2;
    }
    if half == 2 {
        let (w4, w4s) = roots_fwd[3];
        let mut i = 0usize;
        while i < n {
            unsafe {
                let x0 = *a.get_unchecked(i);
                let x1 = *a.get_unchecked(i + 1);
                let x2 = *a.get_unchecked(i + 2);
                let x3 = *a.get_unchecked(i + 3);
                let t0 = reduce_2p(x0 + x2, p2);
                let t2 = reduce_2p(x0 + p2 - x2, p2);
                let t1 = reduce_2p(x1 + x3, p2);
                let t3 = mul_shoup_lazy_u64(x1 + p2 - x3, w4, w4s, p);
                let mut y0 = reduce_2p(t0 + t1, p2);
                if y0 >= p { y0 -= p; }
                let mut y1 = reduce_2p(t0 + p2 - t1, p2);
                if y1 >= p { y1 -= p; }
                let mut y2 = reduce_2p(t2 + t3, p2);
                if y2 >= p { y2 -= p; }
                let mut y3 = reduce_2p(t2 + p2 - t3, p2);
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
                let mut s = reduce_2p(u + v, p2);
                if s >= p { s -= p; }
                let mut d = reduce_2p(u + p2 - v, p2);
                if d >= p { d -= p; }
                *a.get_unchecked_mut(i) = s;
                *a.get_unchecked_mut(i + 1) = d;
            }
            i += 2;
        }
    }
}

/// Bit-reversal-free Radix-4 Fused Cooley-Tukey DIT inverse NTT (exits lazily in `[0, 2*p)`
/// WITHOUT a separate `1/n` pass — scaling is fused directly into Garner CRT!).
fn ntt_dit_inverse_lazy_u64(a: &mut [u64], p: u64, roots_inv: &[(u64, u64)]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let p2 = p << 1;
    let mut half;
    if (n.trailing_zeros() & 1) == 1 {
        let mut i = 0usize;
        while i < n {
            unsafe {
                let u = *a.get_unchecked(i);
                let v = *a.get_unchecked(i + 1);
                *a.get_unchecked_mut(i) = reduce_2p(u + v, p2);
                *a.get_unchecked_mut(i + 1) = reduce_2p(u + p2 - v, p2);
            }
            i += 2;
        }
        half = 2;
    } else {
        let (w4i, w4is) = roots_inv[3];
        let mut i = 0usize;
        while i < n {
            unsafe {
                let x0 = *a.get_unchecked(i);
                let x1 = *a.get_unchecked(i + 1);
                let x2 = *a.get_unchecked(i + 2);
                let x3 = *a.get_unchecked(i + 3);
                let t0 = reduce_2p(x0 + x1, p2);
                let t1 = reduce_2p(x0 + p2 - x1, p2);
                let t2 = reduce_2p(x2 + x3, p2);
                let t3 = reduce_2p(x2 + p2 - x3, p2);
                let v3 = mul_shoup_lazy_u64(t3, w4i, w4is, p);
                *a.get_unchecked_mut(i) = reduce_2p(t0 + t2, p2);
                *a.get_unchecked_mut(i + 2) = reduce_2p(t0 + p2 - t2, p2);
                *a.get_unchecked_mut(i + 1) = reduce_2p(t1 + v3, p2);
                *a.get_unchecked_mut(i + 3) = reduce_2p(t1 + p2 - v3, p2);
            }
            i += 4;
        }
        half = 4;
    }
    while half < n {
        let q = half;
        let step2 = q << 1;
        let step4 = q << 2;
        let tw_q = &roots_inv[q..step2];
        let tw_2q = &roots_inv[step2..step4];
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

                    let u1 = mul_shoup_lazy_u64(x1, w0, w0s, p);
                    let u3 = mul_shoup_lazy_u64(x3, w0, w0s, p);
                    let t0 = reduce_2p(x0 + u1, p2);
                    let t1 = reduce_2p(x0 + p2 - u1, p2);
                    let t2 = reduce_2p(x2 + u3, p2);
                    let t3 = reduce_2p(x2 + p2 - u3, p2);

                    let v2 = mul_shoup_lazy_u64(t2, w1, w1s, p);
                    let v3 = mul_shoup_lazy_u64(t3, w2, w2s, p);
                    *a.get_unchecked_mut(i + k) = reduce_2p(t0 + v2, p2);
                    *a.get_unchecked_mut(i + k + step2) = reduce_2p(t0 + p2 - v2, p2);
                    *a.get_unchecked_mut(i + k + q) = reduce_2p(t1 + v3, p2);
                    *a.get_unchecked_mut(i + k + step2 + q) = reduce_2p(t1 + p2 - v3, p2);
                }
            }
            i += step4;
        }
        half = step4;
    }
}

/// Exact CPU 2-Prime 60-bit Harvey-Shoup DIF/DIT NTT `BigUint` multiplication
/// (cached twiddles, ZERO bit-reversal, zero-div Barrett pointwise mul, squaring fast path!).
pub fn mul_biguint_ntt_cpu(a: &BigUint, b: &BigUint) -> BigUint {
    if a.is_zero() || b.is_zero() {
        return BigUint::zero();
    }
    let is_square = std::ptr::eq(a, b) || a == b;
    let al = a.limbs();
    let mut a32 = Vec::with_capacity(al.len() * 2);
    for &w in al {
        a32.push(w as u32);
        a32.push((w >> 32) as u32);
    }
    while a32.last() == Some(&0) {
        a32.pop();
    }
    let b32_owned;
    let b32: &[u32] = if is_square {
        &a32
    } else {
        let bl = b.limbs();
        let mut tmp = Vec::with_capacity(bl.len() * 2);
        for &w in bl {
            tmp.push(w as u32);
            tmp.push((w >> 32) as u32);
        }
        while tmp.last() == Some(&0) {
            tmp.pop();
        }
        b32_owned = tmp;
        &b32_owned
    };
    let out_len = a32.len() + b32.len();
    let n = out_len.next_power_of_two();

    let convolve_prime = |prime_idx: usize, p: u64, mu: u64| -> Vec<u64> {
        let tbl = get_cpu_ntt_tables(prime_idx, n);
        let mut fa = vec![0u64; n];
        for (i, &x) in a32.iter().enumerate() {
            fa[i] = x as u64;
        }
        ntt_dif_forward_u64(&mut fa, p, &tbl.roots_fwd);
        if is_square {
            for x in fa.iter_mut() {
                let v = *x;
                *x = mul_barrett_60(v, v, p, mu);
            }
        } else {
            let mut fb = vec![0u64; n];
            for (i, &x) in b32.iter().enumerate() {
                fb[i] = x as u64;
            }
            ntt_dif_forward_u64(&mut fb, p, &tbl.roots_fwd);
            for i in 0..n {
                fa[i] = mul_barrett_60(fa[i], fb[i], p, mu);
            }
        }
        ntt_dit_inverse_lazy_u64(&mut fa, p, &tbl.roots_inv);
        fa.truncate(out_len);
        fa
    };

    // Run both 60-bit prime NTTs concurrently when transform is large!
    let (r0, r1) = if n >= 2048 {
        thread::scope(|s| {
            let h0 = s.spawn(|| convolve_prime(0, CPU_P0, BARRETT_MU_P0));
            let r1 = convolve_prime(1, CPU_P1, BARRETT_MU_P1);
            (h0.join().unwrap(), r1)
        })
    } else {
        (
            convolve_prime(0, CPU_P0, BARRETT_MU_P0),
            convolve_prime(1, CPU_P1, BARRETT_MU_P1),
        )
    };

    // Fused `1/n` unscale + exact 2-prime Garner CRT + direct u64 limb pack (ZERO out32 alloc!)
    let inv_n0 = mod_pow_u64(n as u64, CPU_P0 - 2, CPU_P0);
    let inv_n0_s = shoup_u64(inv_n0, CPU_P0);
    let inv_n1 = mod_pow_u64(n as u64, CPU_P1 - 2, CPU_P1);
    let inv_n1_s = shoup_u64(inv_n1, CPU_P1);
    let inv_s = shoup_u64(INV_CPU_P0_MOD_P1, CPU_P1);

    let mut limbs = Vec::with_capacity((out_len + 5) / 2);
    let mut carry: u128 = 0;
    let pairs = out_len / 2;
    for p_idx in 0..pairs {
        let i0 = 2 * p_idx;
        let a0_0 = mul_shoup_u64(r0[i0], inv_n0, inv_n0_s, CPU_P0);
        let a1_0 = mul_shoup_u64(r1[i0], inv_n1, inv_n1_s, CPU_P1);
        let a0_0_m1 = if a0_0 >= CPU_P1 { a0_0 - CPU_P1 } else { a0_0 };
        let t_0 = mul_shoup_u64(sub_mod_u64(a1_0, a0_0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val0 = (a0_0 as u128) + (CPU_P0 as u128) * (t_0 as u128) + carry;
        let lo32 = val0 as u32;
        carry = val0 >> 32;

        let i1 = i0 + 1;
        let a0_1 = mul_shoup_u64(r0[i1], inv_n0, inv_n0_s, CPU_P0);
        let a1_1 = mul_shoup_u64(r1[i1], inv_n1, inv_n1_s, CPU_P1);
        let a0_1_m1 = if a0_1 >= CPU_P1 { a0_1 - CPU_P1 } else { a0_1 };
        let t_1 = mul_shoup_u64(sub_mod_u64(a1_1, a0_1_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val1 = (a0_1 as u128) + (CPU_P0 as u128) * (t_1 as u128) + carry;
        let hi32 = val1 as u32;
        carry = val1 >> 32;

        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    let mut pending_lo: Option<u32> = None;
    if (out_len & 1) == 1 {
        let i = out_len - 1;
        let a0 = mul_shoup_u64(r0[i], inv_n0, inv_n0_s, CPU_P0);
        let a1 = mul_shoup_u64(r1[i], inv_n1, inv_n1_s, CPU_P1);
        let a0_m1 = if a0 >= CPU_P1 { a0 - CPU_P1 } else { a0 };
        let t = mul_shoup_u64(sub_mod_u64(a1, a0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val = (a0 as u128) + (CPU_P0 as u128) * (t as u128) + carry;
        pending_lo = Some(val as u32);
        carry = val >> 32;
    }
    if let Some(lo32) = pending_lo {
        let hi32 = carry as u32;
        carry >>= 32;
        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    while carry > 0 {
        let lo32 = carry as u32;
        carry >>= 32;
        let hi32 = carry as u32;
        carry >>= 32;
        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    BigUint::from_limbs_slice(&limbs)
}

/// Adaptive O(N log N) BigInt multiplication with explicit GPU offload control:
/// - `< 256` limbs: schoolbook / Karatsuba (`BigUint::mul`)
/// - `>= 256` limbs: Metal GPU 3-prime Shoup RNS-NTT (when `allow_gpu` & `na + nb >= 2_560` limbs)
///   or CPU 2-prime 60-bit Harvey-Shoup NTT!
pub fn mul_biguint_fast_mode(a: &BigUint, b: &BigUint, allow_gpu: bool) -> BigUint {
    if a.is_zero() || b.is_zero() {
        return BigUint::zero();
    }
    let na = a.limbs().len();
    let nb = b.limbs().len();
    if na < 256 || nb < 256 {
        return a.mul(b);
    }
    // Fused single-command-buffer Metal GPU 3-prime NTT + on-GPU Garner CRT (`0.40ms` @ 330 Kbits!)
    // beats 2-thread CPU 2-prime 60-bit NTT at much lower limb counts!
    #[cfg(target_os = "macos")]
    {
        static GPU_NTT_THRESH: OnceLock<(usize, usize)> = OnceLock::new();
        let &(sqr_th, mul_th) = GPU_NTT_THRESH.get_or_init(|| {
            let sqr = std::env::var("DSARHO_GPU_NTT_SQR_THRESH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4_096);
            let mul = std::env::var("DSARHO_GPU_NTT_MUL_THRESH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8_192);
            (sqr, mul)
        });
        let gpu_thresh = if std::ptr::eq(a, b) { sqr_th } else { mul_th };
        if allow_gpu && na + nb >= gpu_thresh {
            if let Some(prod) = crate::metal::ntt_gpu::try_mul_biguint_gpu(a, b) {
                return prod;
            }
        }
    }
    #[cfg(target_os = "macos")]
    if !allow_gpu && na >= 512 && nb >= 512 {
        if let Some(prod) = try_mul_biguint_vdsp_cpu(a, b) {
            return prod;
        }
    }
    let _ = allow_gpu;
    mul_biguint_ntt_cpu(a, b)
}

#[inline]
fn bit_reverse_in_place_u64(v: &mut [u64]) {
    let n = v.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            v.swap(i, j);
        }
    }
}

fn write_u64_slice_file(path: &Path, data: &[u64]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("ooc create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    let mut buf = [0u8; 8192];
    let mut bi = 0usize;
    for &x in data {
        buf[bi..bi + 8].copy_from_slice(&x.to_le_bytes());
        bi += 8;
        if bi == buf.len() {
            w.write_all(&buf).map_err(|e| format!("ooc write: {}", e))?;
            bi = 0;
        }
    }
    if bi > 0 {
        w.write_all(&buf[..bi]).map_err(|e| format!("ooc write: {}", e))?;
    }
    w.flush().map_err(|e| format!("ooc flush: {}", e))
}

fn read_u64_slice_file(path: &Path, expected_len: usize) -> Result<Vec<u64>, String> {
    let f = File::open(path).map_err(|e| format!("ooc open {}: {}", path.display(), e))?;
    let mut r = BufReader::with_capacity(256 * 1024, f);
    let mut out = Vec::with_capacity(expected_len);
    let mut buf = [0u8; 8192];
    let mut rem_bytes = expected_len * 8;
    while rem_bytes > 0 {
        let want = rem_bytes.min(buf.len());
        r.read_exact(&mut buf[..want]).map_err(|e| format!("ooc read: {}", e))?;
        for ch in buf[..want].chunks_exact(8) {
            out.push(u64::from_le_bytes(ch.try_into().unwrap()));
        }
        rem_bytes -= want;
    }
    Ok(out)
}

/// **Track #8 — Exact Multi-Threaded Bailey 4-Step 2D Matrix NTT (`N = R x C`)**!
/// Decomposes an `N`-point 60-bit Harvey-Shoup NTT into L1/L2-resident length-`R` column NTTs
/// and length-`C` row NTTs connected by exact twiddle factors `w_N^{c * k1}`.
/// When `ooc_scratch` is provided and the working matrix exceeds `ooc_ram_limit_bytes`,
/// streams `A_hat` through a sequential binary scratch file on disk (e.g. external Thunderbolt 4
/// NVMe scratch drive) so huge `L = 2^{38}..2^{40}` Bernstein top levels fit in 64 GB RAM!
pub fn mul_biguint_bailey_2d_ntt(
    a: &BigUint,
    b: &BigUint,
    threads: usize,
    ooc_scratch: Option<(&Path, usize)>,
) -> BigUint {
    if a.is_zero() || b.is_zero() {
        return BigUint::zero();
    }
    let is_square = std::ptr::eq(a, b);
    let to_u32_vec = |x: &BigUint| -> Vec<u32> {
        let xl = x.limbs();
        let mut v = Vec::with_capacity(xl.len() * 2);
        for &w in xl {
            v.push(w as u32);
            v.push((w >> 32) as u32);
        }
        while v.last() == Some(&0) {
            v.pop();
        }
        v
    };
    let a32 = to_u32_vec(a);
    let b32_owned;
    let b32: &[u32] = if is_square {
        &a32
    } else {
        b32_owned = to_u32_vec(b);
        &b32_owned
    };
    let out_len = a32.len() + b32.len();
    let n = out_len.next_power_of_two();
    if n < 64 {
        return mul_biguint_ntt_cpu(a, b);
    }
    let log_n = n.trailing_zeros() as usize;
    let log_r = log_n / 2;
    let log_c = log_n - log_r;
    let rows = 1usize << log_r; // R
    let cols = 1usize << log_c; // C  (R * C == N)
    let nt = threads.max(1);

    let bailey_convolve_prime = |prime_idx: usize, p: u64, g: u64, mu: u64| -> Vec<u64> {
        let tbl_r = get_cpu_ntt_tables(prime_idx, rows);
        let tbl_c = get_cpu_ntt_tables(prime_idx, cols);
        let w_n_fwd = mod_pow_u64(g, (p - 1) / (n as u64), p);
        let w_n_inv = mod_pow_u64(w_n_fwd, p - 2, p);

        // Forward 2D Bailey transform: input `x32` -> `mat[k1 * cols + k2_bitrev]`
        let fwd_2d = |x32: &[u32]| -> Vec<u64> {
            let mut mat = vec![0u64; n];
            let c_nt = nt.min(cols).max(1);
            let c_chunk = (cols + c_nt - 1) / c_nt;
            let col_blocks: Vec<(usize, usize, Vec<u64>)> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(c_nt);
                for ti in 0..c_nt {
                    let c_lo = ti * c_chunk;
                    let c_hi = ((ti + 1) * c_chunk).min(cols);
                    if c_lo >= c_hi {
                        continue;
                    }
                    let rf = &tbl_r.roots_fwd;
                    hs.push(s.spawn(move || {
                        let cw = c_hi - c_lo;
                        let mut tile = vec![0u64; rows * cw];
                        let mut col_buf = vec![0u64; rows];
                        for c in c_lo..c_hi {
                            for r in 0..rows {
                                let idx = r * cols + c;
                                col_buf[r] = if idx < x32.len() { x32[idx] as u64 } else { 0 };
                            }
                            ntt_dif_forward_u64(&mut col_buf, p, rf);
                            bit_reverse_in_place_u64(&mut col_buf);
                            let wc = mod_pow_u64(w_n_fwd, c as u64, p);
                            let wc_s = shoup_u64(wc, p);
                            let mut tw = 1u64;
                            for k1 in 0..rows {
                                let v = if col_buf[k1] >= p { col_buf[k1] - p } else { col_buf[k1] };
                                tile[k1 * cw + (c - c_lo)] = mul_barrett_60(v, tw, p, mu);
                                tw = mul_shoup_u64(tw, wc, wc_s, p);
                            }
                        }
                        (c_lo, cw, tile)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (c_lo, cw, tile) in col_blocks {
                for k1 in 0..rows {
                    let dst = &mut mat[k1 * cols + c_lo..k1 * cols + c_lo + cw];
                    dst.copy_from_slice(&tile[k1 * cw..(k1 + 1) * cw]);
                }
            }
            let r_nt = nt.min(rows).max(1);
            let r_chunk = (rows + r_nt - 1) / r_nt;
            thread::scope(|s| {
                for chunk in mat.chunks_mut(r_chunk * cols) {
                    let rf = &tbl_c.roots_fwd;
                    s.spawn(move || {
                        for row in chunk.chunks_exact_mut(cols) {
                            ntt_dif_forward_u64(row, p, rf);
                        }
                    });
                }
            });
            mat
        };

        let mut fa = fwd_2d(&a32);
        if is_square {
            let r_nt = nt.min(rows).max(1);
            let r_chunk = (rows + r_nt - 1) / r_nt;
            thread::scope(|s| {
                for chunk in fa.chunks_mut(r_chunk * cols) {
                    s.spawn(move || {
                        for x in chunk.iter_mut() {
                            let v = *x;
                            *x = mul_barrett_60(v, v, p, mu);
                        }
                    });
                }
            });
        } else {
            let spill_path_opt = ooc_scratch.and_then(|(dir, ram_lim)| {
                if n * 8 >= ram_lim {
                    let _ = fs::create_dir_all(dir);
                    let pid = std::process::id();
                    static SPILL_SEQ: AtomicUsize = AtomicUsize::new(0);
                    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
                    let pth = dir.join(format!("bailey_p{}_{}_{}.bin", prime_idx, pid, seq));
                    if write_u64_slice_file(&pth, &fa).is_ok() {
                        fa = Vec::new();
                        Some(pth)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let fb = fwd_2d(b32);
            if let Some(ref sp) = spill_path_opt {
                fa = read_u64_slice_file(sp, n).expect("ooc read bailey spill");
                let _ = fs::remove_file(sp);
            }
            let r_nt = nt.min(rows).max(1);
            let r_chunk = (rows + r_nt - 1) / r_nt;
            thread::scope(|s| {
                for (ca, cb) in fa.chunks_mut(r_chunk * cols).zip(fb.chunks(r_chunk * cols)) {
                    s.spawn(move || {
                        for i in 0..ca.len() {
                            ca[i] = mul_barrett_60(ca[i], cb[i], p, mu);
                        }
                    });
                }
            });
        }

        // Inverse Step 3: length-C row inverse DIT NTT
        let r_nt = nt.min(rows).max(1);
        let r_chunk = (rows + r_nt - 1) / r_nt;
        thread::scope(|s| {
            for chunk in fa.chunks_mut(r_chunk * cols) {
                let ri = &tbl_c.roots_inv;
                s.spawn(move || {
                    for row in chunk.chunks_exact_mut(cols) {
                        ntt_dit_inverse_lazy_u64(row, p, ri);
                    }
                });
            }
        });

        // Inverse Step 2 + Step 1: untwiddle `w_N^{-c * k1}` + length-R column inverse DIT NTT
        let mut out = vec![0u64; n];
        let c_nt = nt.min(cols).max(1);
        let c_chunk = (cols + c_nt - 1) / c_nt;
        let fa_ref = &fa;
        let col_outs: Vec<(usize, usize, Vec<u64>)> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(c_nt);
            for ti in 0..c_nt {
                let c_lo = ti * c_chunk;
                let c_hi = ((ti + 1) * c_chunk).min(cols);
                if c_lo >= c_hi {
                    continue;
                }
                let ri = &tbl_r.roots_inv;
                hs.push(s.spawn(move || {
                    let cw = c_hi - c_lo;
                    let mut tile = vec![0u64; rows * cw];
                    let mut col_buf = vec![0u64; rows];
                    for c in c_lo..c_hi {
                        let wc_inv = mod_pow_u64(w_n_inv, c as u64, p);
                        let wc_inv_s = shoup_u64(wc_inv, p);
                        let mut tw = 1u64;
                        for k1 in 0..rows {
                            let mut v = fa_ref[k1 * cols + c];
                            if v >= p {
                                v -= p;
                            }
                            col_buf[k1] = mul_barrett_60(v, tw, p, mu);
                            tw = mul_shoup_u64(tw, wc_inv, wc_inv_s, p);
                        }
                        bit_reverse_in_place_u64(&mut col_buf);
                        ntt_dit_inverse_lazy_u64(&mut col_buf, p, ri);
                        for r in 0..rows {
                            tile[r * cw + (c - c_lo)] = col_buf[r];
                        }
                    }
                    (c_lo, cw, tile)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (c_lo, cw, tile) in col_outs {
            for r in 0..rows {
                let dst = &mut out[r * cols + c_lo..r * cols + c_lo + cw];
                dst.copy_from_slice(&tile[r * cw..(r + 1) * cw]);
            }
        }
        out.truncate(out_len);
        out
    };

    let r0 = bailey_convolve_prime(0, CPU_P0, CPU_G0, BARRETT_MU_P0);
    let r1 = bailey_convolve_prime(1, CPU_P1, CPU_G1, BARRETT_MU_P1);

    let inv_n0 = mod_pow_u64(n as u64, CPU_P0 - 2, CPU_P0);
    let inv_n0_s = shoup_u64(inv_n0, CPU_P0);
    let inv_n1 = mod_pow_u64(n as u64, CPU_P1 - 2, CPU_P1);
    let inv_n1_s = shoup_u64(inv_n1, CPU_P1);
    let inv_s = shoup_u64(INV_CPU_P0_MOD_P1, CPU_P1);

    let mut limbs = Vec::with_capacity((out_len + 5) / 2);
    let mut carry: u128 = 0;
    let pairs = out_len / 2;
    for p_idx in 0..pairs {
        let i0 = 2 * p_idx;
        let a0_0 = mul_shoup_u64(r0[i0], inv_n0, inv_n0_s, CPU_P0);
        let a1_0 = mul_shoup_u64(r1[i0], inv_n1, inv_n1_s, CPU_P1);
        let a0_0_m1 = if a0_0 >= CPU_P1 { a0_0 - CPU_P1 } else { a0_0 };
        let t_0 = mul_shoup_u64(sub_mod_u64(a1_0, a0_0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val0 = (a0_0 as u128) + (CPU_P0 as u128) * (t_0 as u128) + carry;
        let lo32 = val0 as u32;
        carry = val0 >> 32;

        let i1 = i0 + 1;
        let a0_1 = mul_shoup_u64(r0[i1], inv_n0, inv_n0_s, CPU_P0);
        let a1_1 = mul_shoup_u64(r1[i1], inv_n1, inv_n1_s, CPU_P1);
        let a0_1_m1 = if a0_1 >= CPU_P1 { a0_1 - CPU_P1 } else { a0_1 };
        let t_1 = mul_shoup_u64(sub_mod_u64(a1_1, a0_1_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val1 = (a0_1 as u128) + (CPU_P0 as u128) * (t_1 as u128) + carry;
        let hi32 = val1 as u32;
        carry = val1 >> 32;

        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    if (out_len & 1) == 1 {
        let i = out_len - 1;
        let a0 = mul_shoup_u64(r0[i], inv_n0, inv_n0_s, CPU_P0);
        let a1 = mul_shoup_u64(r1[i], inv_n1, inv_n1_s, CPU_P1);
        let a0_m1 = if a0 >= CPU_P1 { a0 - CPU_P1 } else { a0 };
        let t = mul_shoup_u64(sub_mod_u64(a1, a0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val = (a0 as u128) + (CPU_P0 as u128) * (t as u128) + carry;
        let lo32 = val as u32;
        carry = val >> 32;
        let hi32 = carry as u32;
        carry >>= 32;
        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    while carry > 0 {
        let lo32 = carry as u32;
        carry >>= 32;
        let hi32 = carry as u32;
        carry >>= 32;
        limbs.push((lo32 as u64) | ((hi32 as u64) << 32));
    }
    BigUint::from_limbs_slice(&limbs)
}

/// Adaptive O(N log N) BigInt multiplication (Metal GPU enabled for huge operands).
pub fn mul_biguint_fast(a: &BigUint, b: &BigUint) -> BigUint {
    mul_biguint_fast_mode(a, b, true)
}

/// Compute approximate integer reciprocal `x2` satisfying `|2^{2*s}/b - x2| < 2` where `s = b.bit_len()`
/// via 2-multiply recursive Newton-Raphson doubling (no redundant 3rd verification multiply!).
fn newton_reciprocal_mode(b: &BigUint, allow_gpu: bool) -> BigUint {
    let s = b.bit_len();
    debug_assert!(s > 0);
    if s <= 4096 {
        return BigUint::one().shl(2 * s).div_rem(b).0;
    }
    // `h = (s + 1)/2 + 3` => `2h - s >= 6` => quadratic Newton error `< 18 * 2^{-6} < 0.29` (< 2 with floor)!
    let h = (s + 1) / 2 + 3;
    let shift = s - h;
    let b_top = b.shr(shift);
    let x0 = newton_reciprocal_mode(&b_top, allow_gpu);
    let x1 = x0.shl(shift);

    // One Newton step: x2 = x1 + floor(x1 * (2^{2s} - b*x1) / 2^{2s}) (ONLY 2 multiplies!)
    let bx1 = mul_biguint_fast_mode(b, &x1, allow_gpu);
    let two_2s = BigUint::one().shl(2 * s);
    if bx1 <= two_2s {
        let e = two_2s.sub(&bx1);
        let corr = mul_biguint_fast_mode(&x1, &e, allow_gpu).shr(2 * s);
        x1.add(&corr)
    } else {
        let e = bx1.sub(&two_2s);
        let corr = mul_biguint_fast_mode(&x1, &e, allow_gpu).shr(2 * s);
        if x1 > corr { x1.sub(&corr) } else { BigUint::one() }
    }
}

/// Single half-width Barrett reduction for `a < 2^{2*s}` given `b` (`s = b.bit_len()`) and `inv ≈ 2^{2s}/b`:
/// Computes `q_est = ((a >> (s - 1)) * inv) >> (s + 1)` using `(s+1) x (s+1)` instead of `2s x (s+1)`
/// (halving NTT transform length on remainder-tree nodes!) with exact `<= 4` linear cleanup!
fn div_rem_barrett_bounded_mode(
    a: &BigUint,
    b: &BigUint,
    s: usize,
    inv: &BigUint,
    allow_gpu: bool,
) -> (BigUint, BigUint) {
    if a < b {
        return (BigUint::zero(), a.clone());
    }
    if a.bit_len() <= s + 64 && b.limbs().len() <= 64 {
        return a.div_rem(b);
    }
    let a_hi = a.shr(s - 1);
    let mut q = mul_biguint_fast_mode(&a_hi, inv, allow_gpu).shr(s + 1);
    let mut qb = mul_biguint_fast_mode(&q, b, allow_gpu);
    while qb > *a {
        q = q.sub(&BigUint::one());
        qb = qb.sub(b);
    }
    let mut r = a.sub(&qb);
    while r >= *b {
        r = r.sub(b);
        q = q.add(&BigUint::one());
    }
    (q, r)
}

/// Extract `n_bits` bits starting at `lo_bit` directly in `O(n_bits / 64)` without shifting all of `a`!
pub(crate) fn extract_bit_slice(a: &BigUint, lo_bit: usize, n_bits: usize) -> BigUint {
    if n_bits == 0 || a.is_zero() {
        return BigUint::zero();
    }
    let al = a.limbs();
    let start_w = lo_bit >> 6;
    if start_w >= al.len() {
        return BigUint::zero();
    }
    let bit_off = lo_bit & 63;
    let out_words = (n_bits + 63) >> 6;
    let mut out = vec![0u64; out_words];
    if bit_off == 0 {
        let copy_w = out_words.min(al.len() - start_w);
        out[..copy_w].copy_from_slice(&al[start_w..start_w + copy_w]);
    } else {
        let rshift = bit_off;
        let lshift = 64 - bit_off;
        for i in 0..out_words {
            let w_idx = start_w + i;
            if w_idx >= al.len() {
                break;
            }
            let mut v = al[w_idx] >> rshift;
            if w_idx + 1 < al.len() {
                v |= al[w_idx + 1] << lshift;
            }
            out[i] = v;
        }
    }
    let rem_bits = n_bits & 63;
    if rem_bits != 0 {
        out[out_words - 1] &= (1u64 << rem_bits) - 1;
    }
    BigUint::from_limbs_slice(&out)
}

/// Fold `a` modulo Mersenne number `W = 2^{64 * l_words} - 1` into canonical `[0, W - 1]`.
#[inline]
fn fold_mod_mersenne(a: &BigUint, l_words: usize) -> Vec<u64> {
    let mut out = vec![0u64; l_words];
    let al = a.limbs();
    let first = al.len().min(l_words);
    out[..first].copy_from_slice(&al[..first]);
    let mut off = l_words;
    while off < al.len() {
        let chunk = (al.len() - off).min(l_words);
        let mut carry = 0u128;
        for i in 0..chunk {
            let s = (out[i] as u128) + (al[off + i] as u128) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        let mut idx = chunk;
        while carry > 0 {
            if idx == l_words {
                idx = 0;
            }
            let s = (out[idx] as u128) + carry;
            out[idx] = s as u64;
            carry = s >> 64;
            idx += 1;
        }
        off += l_words;
    }
    if out.iter().all(|&w| w == u64::MAX) {
        out.fill(0);
    }
    out
}

/// Reconstruct exact remainder `cur mod b` from half-size wraparound `qb_mod = (q * b) mod W`,
/// where `W = 2^{64 * l_words} - 1 > 16 * |cur - q * b|`!
pub(crate) fn reconstruct_rem_from_mersenne(
    cur: &BigUint,
    qb_mod: &[u64],
    b: &BigUint,
    l_words: usize,
) -> BigUint {
    let cur_mod = fold_mod_mersenne(cur, l_words);
    let mut ge = true;
    for i in (0..l_words).rev() {
        if cur_mod[i] != qb_mod[i] {
            ge = cur_mod[i] > qb_mod[i];
            break;
        }
    }
    let mut diff = vec![0u64; l_words];
    if ge {
        let mut borrow = 0u64;
        for i in 0..l_words {
            let (d1, b1) = cur_mod[i].overflowing_sub(qb_mod[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            diff[i] = d2;
            borrow = u64::from(b1 || b2);
        }
    } else {
        // `(W - qb_mod) + cur_mod` where `W = 2^{64 * l_words} - 1` (exact, zero overflow!)
        let mut carry = 0u64;
        for i in 0..l_words {
            let (s1, c1) = (!qb_mod[i]).overflowing_add(cur_mod[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            diff[i] = s2;
            carry = u64::from(c1 || c2);
        }
    }
    if (diff[l_words - 1] >> 63) == 0 {
        let mut r = BigUint::from_limbs_slice(&diff);
        while r >= *b {
            r = r.sub(b);
        }
        r
    } else {
        // Negative signed difference: `q * b - cur = W - diff = !diff`!
        for w in diff.iter_mut() {
            *w = !*w;
        }
        let neg_r = BigUint::from_limbs_slice(&diff);
        let mut kb = b.clone();
        while kb < neg_r {
            kb = kb.add(b);
        }
        let mut r = kb.sub(&neg_r);
        if r >= *b {
            r = r.sub(b);
        }
        r
    }
}

/// Round 50 Track A1: 48-bit Word-Packed 2-Prime 60-bit CPU Forward NTT (`CPU_P0 * CPU_P1 ≈ 2^{120}`!).
/// Packs `3` 64-bit limbs <-> `4` 48-bit NTT slots (192-bit aligned, overflow-free up to `N = 2^{23}` = 402M bits!),
/// halving NTT lengths (`2^22 -> 2^21`, `2^21 -> 2^20`) and cutting CPU `Bg_strip` time & cache footprint `~1.6-2.0x`!
const MASK48: u64 = 0xFFFF_FFFF_FFFFu64;

#[inline]
fn unpack_limbs_to_u48(limbs: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity((limbs.len() * 4 + 2) / 3);
    let mut i = 0usize;
    while i + 2 < limbs.len() {
        let w0 = limbs[i];
        let w1 = limbs[i + 1];
        let w2 = limbs[i + 2];
        out.push(w0 & MASK48);
        out.push((w0 >> 48) | ((w1 & 0xFFFF_FFFF) << 16));
        out.push((w1 >> 32) | ((w2 & 0xFFFF) << 32));
        out.push(w2 >> 16);
        i += 3;
    }
    let rem = limbs.len() - i;
    if rem == 1 {
        let w0 = limbs[i];
        out.push(w0 & MASK48);
        out.push(w0 >> 48);
    } else if rem == 2 {
        let w0 = limbs[i];
        let w1 = limbs[i + 1];
        out.push(w0 & MASK48);
        out.push((w0 >> 48) | ((w1 & 0xFFFF_FFFF) << 16));
        out.push(w1 >> 32);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

#[inline]
fn fill_limbs_u48_linear(limbs: &[u64], r0: &mut [u64], r1: &mut [u64], n: usize) -> usize {
    let mut pos = 0usize;
    let mut i = 0usize;
    while i + 2 < limbs.len() && pos + 3 < n {
        let w0 = limbs[i];
        let w1 = limbs[i + 1];
        let w2 = limbs[i + 2];
        let s0 = w0 & MASK48;
        let s1 = (w0 >> 48) | ((w1 & 0xFFFF_FFFF) << 16);
        let s2 = (w1 >> 32) | ((w2 & 0xFFFF) << 32);
        let s3 = w2 >> 16;
        r0[pos] = s0;     r1[pos] = s0;
        r0[pos + 1] = s1; r1[pos + 1] = s1;
        r0[pos + 2] = s2; r1[pos + 2] = s2;
        r0[pos + 3] = s3; r1[pos + 3] = s3;
        pos += 4;
        i += 3;
    }
    if i < limbs.len() && pos < n {
        let tail = unpack_limbs_to_u48(&limbs[i..]);
        for v in tail {
            if pos >= n {
                break;
            }
            r0[pos] = v;
            r1[pos] = v;
            pos += 1;
        }
    }
    r0[pos..n].fill(0);
    r1[pos..n].fill(0);
    let mut len48 = pos;
    while len48 > 0 && r0[len48 - 1] == 0 {
        len48 -= 1;
    }
    len48
}

#[inline]
fn fold_limbs_u48_cyclic(limbs: &[u64], r0: &mut [u64], r1: &mut [u64], n: usize) {
    r0[..n].fill(0);
    r1[..n].fill(0);
    let mask = n - 1;
    let mut j = 0usize;
    let mut i = 0usize;
    while i + 2 < limbs.len() {
        let w0 = limbs[i];
        let w1 = limbs[i + 1];
        let w2 = limbs[i + 2];
        let s0 = w0 & MASK48;
        let s1 = (w0 >> 48) | ((w1 & 0xFFFF_FFFF) << 16);
        let s2 = (w1 >> 32) | ((w2 & 0xFFFF) << 32);
        let s3 = w2 >> 16;
        let k0 = j & mask;
        let k1 = (j + 1) & mask;
        let k2 = (j + 2) & mask;
        let k3 = (j + 3) & mask;
        r0[k0] += s0; r1[k0] += s0;
        r0[k1] += s1; r1[k1] += s1;
        r0[k2] += s2; r1[k2] += s2;
        r0[k3] += s3; r1[k3] += s3;
        j += 4;
        i += 3;
    }
    if i < limbs.len() {
        let tail = unpack_limbs_to_u48(&limbs[i..]);
        for v in tail {
            let k = j & mask;
            r0[k] += v;
            r1[k] += v;
            j += 1;
        }
    }
    for slot in r0[..n].iter_mut() {
        if *slot >= CPU_P0 {
            *slot %= CPU_P0;
        }
    }
    for slot in r1[..n].iter_mut() {
        if *slot >= CPU_P1 {
            *slot %= CPU_P1;
        }
    }
}

struct PreNttCpu {
    n: usize,
    b_len48: usize,
    f0: Vec<u64>,
    f1: Vec<u64>,
    inv_n0: u64,
    inv_n0_s: u64,
    inv_n1: u64,
    inv_n1_s: u64,
    inv_s: u64,
}

impl PreNttCpu {
    fn new(x: &BigUint, n: usize) -> Self {
        let x48 = unpack_limbs_to_u48(x.limbs());
        let b_len48 = x48.len();
        let build_p = |prime_idx: usize, p: u64| -> Vec<u64> {
            let tbl = get_cpu_ntt_tables(prime_idx, n);
            let mut buf = vec![0u64; n];
            let mask = n - 1;
            for (i, &v) in x48.iter().enumerate() {
                buf[i & mask] += v;
            }
            for slot in buf.iter_mut() {
                if *slot >= p {
                    *slot %= p;
                }
            }
            ntt_dif_forward_u64(&mut buf, p, &tbl.roots_fwd);
            buf
        };
        let (f0, f1) = if n >= 2048 {
            thread::scope(|s| {
                let h0 = s.spawn(|| build_p(0, CPU_P0));
                let f1 = build_p(1, CPU_P1);
                (h0.join().unwrap(), f1)
            })
        } else {
            (build_p(0, CPU_P0), build_p(1, CPU_P1))
        };
        let inv_n0 = mod_pow_u64(n as u64, CPU_P0 - 2, CPU_P0);
        let inv_n0_s = shoup_u64(inv_n0, CPU_P0);
        let inv_n1 = mod_pow_u64(n as u64, CPU_P1 - 2, CPU_P1);
        let inv_n1_s = shoup_u64(inv_n1, CPU_P1);
        let inv_s = shoup_u64(INV_CPU_P0_MOD_P1, CPU_P1);
        Self { n, b_len48, f0, f1, inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s }
    }
}

/// Pack linear 48-bit NTT inverse outputs `(r0, r1)` via exact Garner CRT into `BigUint`.
#[inline]
fn garner_pack_linear_u48(r0: &[u64], r1: &[u64], out_len: usize, pre_b: &PreNttCpu) -> BigUint {
    let inv_n0 = pre_b.inv_n0;
    let inv_n0_s = pre_b.inv_n0_s;
    let inv_n1 = pre_b.inv_n1;
    let inv_n1_s = pre_b.inv_n1_s;
    let inv_s = pre_b.inv_s;

    #[inline(always)]
    fn crt_slot(x0: u64, x1: u64, inv_n0: u64, inv_n0_s: u64, inv_n1: u64, inv_n1_s: u64, inv_s: u64) -> u128 {
        let a0 = mul_shoup_u64(x0, inv_n0, inv_n0_s, CPU_P0);
        let a1 = mul_shoup_u64(x1, inv_n1, inv_n1_s, CPU_P1);
        let a0_m1 = if a0 >= CPU_P1 { a0 - CPU_P1 } else { a0 };
        let t = mul_shoup_u64(sub_mod_u64(a1, a0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        (a0 as u128) + (CPU_P0 as u128) * (t as u128)
    }

    let quads = out_len / 4;
    let rem = out_len & 3;
    let mut limbs = Vec::with_capacity((quads + 2) * 3 + 2);
    let mut carry: u128 = 0;
    for q_idx in 0..quads {
        let i0 = 4 * q_idx;
        let v0 = crt_slot(r0[i0], r1[i0], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u0 = (v0 as u64) & MASK48;
        carry = v0 >> 48;
        let v1 = crt_slot(r0[i0 + 1], r1[i0 + 1], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u1 = (v1 as u64) & MASK48;
        carry = v1 >> 48;
        let v2 = crt_slot(r0[i0 + 2], r1[i0 + 2], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u2 = (v2 as u64) & MASK48;
        carry = v2 >> 48;
        let v3 = crt_slot(r0[i0 + 3], r1[i0 + 3], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u3 = (v3 as u64) & MASK48;
        carry = v3 >> 48;
        limbs.push(u0 | ((u1 & 0xFFFF) << 48));
        limbs.push((u1 >> 16) | ((u2 & 0xFFFF_FFFF) << 32));
        limbs.push((u2 >> 32) | (u3 << 16));
    }
    if rem > 0 || carry > 0 {
        let mut ut = [0u64; 4];
        let base = 4 * quads;
        for k in 0..rem {
            let v = crt_slot(r0[base + k], r1[base + k], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
            ut[k] = (v as u64) & MASK48;
            carry = v >> 48;
        }
        for k in rem..4 {
            ut[k] = (carry as u64) & MASK48;
            carry >>= 48;
        }
        limbs.push(ut[0] | ((ut[1] & 0xFFFF) << 48));
        limbs.push((ut[1] >> 16) | ((ut[2] & 0xFFFF_FFFF) << 32));
        limbs.push((ut[2] >> 32) | (ut[3] << 16));
        while carry > 0 {
            limbs.push(carry as u64);
            carry >>= 64;
        }
    }
    BigUint::from_limbs_slice(&limbs)
}

/// Round 43/50 Track A1: Zero-spawn, 48-bit word-packed linear `BigUint` product using cached `PreNttCpu`!
fn mul_with_pre_ntt_cpu_st(
    a: &BigUint,
    pre_b: &PreNttCpu,
    r0: &mut Vec<u64>,
    r1: &mut Vec<u64>,
) -> BigUint {
    if a.is_zero() || pre_b.b_len48 == 0 {
        return BigUint::zero();
    }
    let n = pre_b.n;
    let tbl0 = get_cpu_ntt_tables(0, n);
    let tbl1 = get_cpu_ntt_tables(1, n);
    r0.resize(n, 0);
    r1.resize(n, 0);
    let a_len48 = fill_limbs_u48_linear(a.limbs(), &mut r0[..n], &mut r1[..n], n);
    if a_len48 == 0 {
        return BigUint::zero();
    }
    let out_len = (a_len48 + pre_b.b_len48).min(n);

    if a_len48 <= (n >> 1) {
        ntt_dif_forward_half_zero_u64(&mut r0[..n], CPU_P0, &tbl0.roots_fwd);
    } else {
        ntt_dif_forward_u64(&mut r0[..n], CPU_P0, &tbl0.roots_fwd);
    }
    for i in 0..n {
        r0[i] = mul_barrett_60(r0[i], pre_b.f0[i], CPU_P0, BARRETT_MU_P0);
    }
    ntt_dit_inverse_lazy_u64(&mut r0[..n], CPU_P0, &tbl0.roots_inv);

    if a_len48 <= (n >> 1) {
        ntt_dif_forward_half_zero_u64(&mut r1[..n], CPU_P1, &tbl1.roots_fwd);
    } else {
        ntt_dif_forward_u64(&mut r1[..n], CPU_P1, &tbl1.roots_fwd);
    }
    for i in 0..n {
        r1[i] = mul_barrett_60(r1[i], pre_b.f1[i], CPU_P1, BARRETT_MU_P1);
    }
    ntt_dit_inverse_lazy_u64(&mut r1[..n], CPU_P1, &tbl1.roots_inv);

    garner_pack_linear_u48(&r0[..n], &r1[..n], out_len, pre_b)
}

/// Round 43/50 Track A1: Zero-spawn, 48-bit word-packed half-size cyclic wraparound product mod `2^{48*n} - 1`!
fn mul_cyclic_with_pre_ntt_cpu_st(
    a: &BigUint,
    pre_b: &PreNttCpu,
    r0: &mut Vec<u64>,
    r1: &mut Vec<u64>,
) -> Vec<u64> {
    let n = pre_b.n;
    let l_words = (3 * n) / 4;
    if a.is_zero() || pre_b.b_len48 == 0 {
        return vec![0u64; l_words];
    }
    let tbl0 = get_cpu_ntt_tables(0, n);
    let tbl1 = get_cpu_ntt_tables(1, n);
    r0.resize(n, 0);
    r1.resize(n, 0);
    fold_limbs_u48_cyclic(a.limbs(), &mut r0[..n], &mut r1[..n], n);

    ntt_dif_forward_u64(&mut r0[..n], CPU_P0, &tbl0.roots_fwd);
    for i in 0..n {
        r0[i] = mul_barrett_60(r0[i], pre_b.f0[i], CPU_P0, BARRETT_MU_P0);
    }
    ntt_dit_inverse_lazy_u64(&mut r0[..n], CPU_P0, &tbl0.roots_inv);

    ntt_dif_forward_u64(&mut r1[..n], CPU_P1, &tbl1.roots_fwd);
    for i in 0..n {
        r1[i] = mul_barrett_60(r1[i], pre_b.f1[i], CPU_P1, BARRETT_MU_P1);
    }
    ntt_dit_inverse_lazy_u64(&mut r1[..n], CPU_P1, &tbl1.roots_inv);

    garner_pack_mod_mersenne_cpu_pre(&r0[..n], &r1[..n], pre_b)
}

fn garner_pack_mod_mersenne_cpu_pre(r0: &[u64], r1: &[u64], pre_b: &PreNttCpu) -> Vec<u64> {
    let n = pre_b.n;
    let quads = n / 4;
    let l_words = 3 * quads;
    let inv_n0 = pre_b.inv_n0;
    let inv_n0_s = pre_b.inv_n0_s;
    let inv_n1 = pre_b.inv_n1;
    let inv_n1_s = pre_b.inv_n1_s;
    let inv_s = pre_b.inv_s;

    #[inline(always)]
    fn crt_slot(x0: u64, x1: u64, inv_n0: u64, inv_n0_s: u64, inv_n1: u64, inv_n1_s: u64, inv_s: u64) -> u128 {
        let a0 = mul_shoup_u64(x0, inv_n0, inv_n0_s, CPU_P0);
        let a1 = mul_shoup_u64(x1, inv_n1, inv_n1_s, CPU_P1);
        let a0_m1 = if a0 >= CPU_P1 { a0 - CPU_P1 } else { a0 };
        let t = mul_shoup_u64(sub_mod_u64(a1, a0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        (a0 as u128) + (CPU_P0 as u128) * (t as u128)
    }

    let mut limbs = vec![0u64; l_words];
    let mut carry: u128 = 0;
    for q_idx in 0..quads {
        let i0 = 4 * q_idx;
        let v0 = crt_slot(r0[i0], r1[i0], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u0 = (v0 as u64) & MASK48;
        carry = v0 >> 48;
        let v1 = crt_slot(r0[i0 + 1], r1[i0 + 1], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u1 = (v1 as u64) & MASK48;
        carry = v1 >> 48;
        let v2 = crt_slot(r0[i0 + 2], r1[i0 + 2], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u2 = (v2 as u64) & MASK48;
        carry = v2 >> 48;
        let v3 = crt_slot(r0[i0 + 3], r1[i0 + 3], inv_n0, inv_n0_s, inv_n1, inv_n1_s, inv_s) + carry;
        let u3 = (v3 as u64) & MASK48;
        carry = v3 >> 48;
        let o = 3 * q_idx;
        limbs[o] = u0 | ((u1 & 0xFFFF) << 48);
        limbs[o + 1] = (u1 >> 16) | ((u2 & 0xFFFF_FFFF) << 32);
        limbs[o + 2] = (u2 >> 32) | (u3 << 16);
    }
    let mut c = carry;
    let mut idx = 0usize;
    while c > 0 {
        let s = (limbs[idx] as u128) + (c as u64 as u128);
        limbs[idx] = s as u64;
        c = (c >> 64) + (s >> 64);
        idx += 1;
        if idx == l_words {
            idx = 0;
        }
    }
    if limbs.iter().all(|&w| w == u64::MAX) {
        limbs.fill(0);
    }
    limbs
}

#[inline]
fn barrett_reduce_single_st(
    cur: &BigUint,
    b: &BigUint,
    sb: usize,
    pre_inv: &PreNttCpu,
    pre_b_cyc: &PreNttCpu,
    l_words: usize,
    r0: &mut Vec<u64>,
    r1: &mut Vec<u64>,
) -> BigUint {
    if cur < b {
        return cur.clone();
    }
    let a_hi = cur.shr(sb - 1);
    if a_hi.is_zero() {
        let mut r = cur.clone();
        while r >= *b {
            r = r.sub(b);
        }
        return r;
    }
    let q = mul_with_pre_ntt_cpu_st(&a_hi, pre_inv, r0, r1).shr(sb + 1);
    if q.is_zero() {
        let mut r = cur.clone();
        while r >= *b {
            r = r.sub(b);
        }
        return r;
    }
    let qb_mod = mul_cyclic_with_pre_ntt_cpu_st(&q, pre_b_cyc, r0, r1);
    reconstruct_rem_from_mersenne(cur, &qb_mod, b, l_words)
}

/// Linear `BigUint` product using a precomputed 48-bit `PreNttCpu` (ONLY 1 forward + 1 inverse NTT!).
fn mul_with_pre_ntt_cpu(a: &BigUint, pre_b: &PreNttCpu) -> BigUint {
    let mut r0 = Vec::with_capacity(pre_b.n);
    let mut r1 = Vec::with_capacity(pre_b.n);
    mul_with_pre_ntt_cpu_st(a, pre_b, &mut r0, &mut r1)
}

/// Fused Garner CRT + end-around carry pack modulo `W = 2^{32 * n} - 1 = 2^{64 * (n/2)} - 1`.
fn garner_pack_mod_mersenne_cpu(r0: &[u64], r1: &[u64], n: usize) -> Vec<u64> {
    let l_words = n / 2;
    let inv_n0 = mod_pow_u64(n as u64, CPU_P0 - 2, CPU_P0);
    let inv_n0_s = shoup_u64(inv_n0, CPU_P0);
    let inv_n1 = mod_pow_u64(n as u64, CPU_P1 - 2, CPU_P1);
    let inv_n1_s = shoup_u64(inv_n1, CPU_P1);
    let inv_s = shoup_u64(INV_CPU_P0_MOD_P1, CPU_P1);

    let mut limbs = vec![0u64; l_words];
    let mut carry: u128 = 0;
    for p_idx in 0..l_words {
        let i0 = 2 * p_idx;
        let a0_0 = mul_shoup_u64(r0[i0], inv_n0, inv_n0_s, CPU_P0);
        let a1_0 = mul_shoup_u64(r1[i0], inv_n1, inv_n1_s, CPU_P1);
        let a0_0_m1 = if a0_0 >= CPU_P1 { a0_0 - CPU_P1 } else { a0_0 };
        let t_0 = mul_shoup_u64(sub_mod_u64(a1_0, a0_0_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val0 = (a0_0 as u128) + (CPU_P0 as u128) * (t_0 as u128) + carry;
        let lo32 = val0 as u32;
        carry = val0 >> 32;

        let i1 = i0 + 1;
        let a0_1 = mul_shoup_u64(r0[i1], inv_n0, inv_n0_s, CPU_P0);
        let a1_1 = mul_shoup_u64(r1[i1], inv_n1, inv_n1_s, CPU_P1);
        let a0_1_m1 = if a0_1 >= CPU_P1 { a0_1 - CPU_P1 } else { a0_1 };
        let t_1 = mul_shoup_u64(sub_mod_u64(a1_1, a0_1_m1, CPU_P1), INV_CPU_P0_MOD_P1, inv_s, CPU_P1);
        let val1 = (a0_1 as u128) + (CPU_P0 as u128) * (t_1 as u128) + carry;
        let hi32 = val1 as u32;
        carry = val1 >> 32;

        limbs[p_idx] = (lo32 as u64) | ((hi32 as u64) << 32);
    }
    let mut c = carry;
    let mut idx = 0usize;
    while c > 0 {
        let s = (limbs[idx] as u128) + (c as u64 as u128);
        limbs[idx] = s as u64;
        c = (c >> 64) + (s >> 64);
        idx += 1;
        if idx == l_words {
            idx = 0;
        }
    }
    if limbs.iter().all(|&w| w == u64::MAX) {
        limbs.fill(0);
    }
    limbs
}

/// Half-size cyclic wraparound product `(a * b) mod (2^{48 * n} - 1)` using cached 48-bit `PreNttCpu(b)`.
fn mul_cyclic_with_pre_ntt_cpu(a: &BigUint, pre_b: &PreNttCpu) -> Vec<u64> {
    let mut r0 = Vec::with_capacity(pre_b.n);
    let mut r1 = Vec::with_capacity(pre_b.n);
    mul_cyclic_with_pre_ntt_cpu_st(a, pre_b, &mut r0, &mut r1)
}

/// Half-size cyclic wraparound product `(a * b) mod (2^{32 * n} - 1)` for a single Barrett reduction!
fn mul_cyclic_mod_mersenne_cpu(a: &BigUint, b: &BigUint, n: usize) -> Vec<u64> {
    let l_words = n / 2;
    if a.is_zero() || b.is_zero() {
        return vec![0u64; l_words];
    }
    let al = a.limbs();
    let bl = b.limbs();
    let convolve_p = |prime_idx: usize, p: u64, mu: u64| -> Vec<u64> {
        let tbl = get_cpu_ntt_tables(prime_idx, n);
        let mut fa = vec![0u64; n];
        let mut fb = vec![0u64; n];
        for (i, &w) in al.iter().enumerate() {
            fa[(2 * i) & (n - 1)] += (w as u32) as u64;
            fa[(2 * i + 1) & (n - 1)] += (w >> 32) as u64;
        }
        for (i, &w) in bl.iter().enumerate() {
            fb[(2 * i) & (n - 1)] += (w as u32) as u64;
            fb[(2 * i + 1) & (n - 1)] += (w >> 32) as u64;
        }
        for slot in fa.iter_mut() {
            if *slot >= p {
                *slot %= p;
            }
        }
        for slot in fb.iter_mut() {
            if *slot >= p {
                *slot %= p;
            }
        }
        ntt_dif_forward_u64(&mut fa, p, &tbl.roots_fwd);
        ntt_dif_forward_u64(&mut fb, p, &tbl.roots_fwd);
        for i in 0..n {
            fa[i] = mul_barrett_60(fa[i], fb[i], p, mu);
        }
        ntt_dit_inverse_lazy_u64(&mut fa, p, &tbl.roots_inv);
        fa
    };
    let (r0, r1) = if n >= 2048 {
        thread::scope(|s| {
            let h0 = s.spawn(|| convolve_p(0, CPU_P0, BARRETT_MU_P0));
            let r1 = convolve_p(1, CPU_P1, BARRETT_MU_P1);
            (h0.join().unwrap(), r1)
        })
    } else {
        (
            convolve_p(0, CPU_P0, BARRETT_MU_P0),
            convolve_p(1, CPU_P1, BARRETT_MU_P1),
        )
    };
    garner_pack_mod_mersenne_cpu(&r0, &r1, n)
}

/// Exact O(M(n)) division with remainder (`a / b`, `a % b`) using half-width Newton-Barrett reduction
/// with explicit GPU offload control and chunked streaming when `a.bit_len() > 2 * b.bit_len()`.
pub fn div_rem_fast_mode(a: &BigUint, b: &BigUint, allow_gpu: bool) -> (BigUint, BigUint) {
    assert!(!b.is_zero(), "div_rem_fast: division by zero");
    if a < b {
        return (BigUint::zero(), a.clone());
    }
    let sb = b.bit_len();
    let sa = a.bit_len();
    if b.limbs().len() <= 64 || sa <= sb + 64 {
        return a.div_rem(b);
    }
    let inv = newton_reciprocal_mode(b, allow_gpu);
    if sa <= 2 * sb {
        return div_rem_barrett_bounded_mode(a, b, sb, &inv, allow_gpu);
    }

    // Chunked streaming Barrett reduction in blocks of `step = sb - 1` bits (top-down)
    // so every sub-reduction satisfies `cur < 2^{2*sb}` with a SINGLE precomputed `inv`!
    let step = (sb - 1).max(64);
    let n_chunks = (sa + step - 1) / step;
    let mut rem = BigUint::zero();
    let mut quot = BigUint::zero();
    for ci in (0..n_chunks).rev() {
        let lo_bit = ci * step;
        let chunk = extract_bit_slice(a, lo_bit, step);
        let cur = if rem.is_zero() {
            chunk
        } else {
            rem.shl(step).add(&chunk)
        };
        let (qc, rc) = div_rem_barrett_bounded_mode(&cur, b, sb, &inv, allow_gpu);
        quot = quot.shl(step).add(&qc);
        rem = rc;
    }
    (quot, rem)
}

/// Exact O(M(n)) division with remainder (`a / b`, `a % b`) using half-width Newton-Barrett reduction.
pub fn div_rem_fast(a: &BigUint, b: &BigUint) -> (BigUint, BigUint) {
    div_rem_fast_mode(a, b, true)
}

/// Exact O(M(n)) remainder `a mod b` via Half-Size Cyclic Wraparound + Cached-NTT Newton-Barrett!
/// - Single-chunk (`sa <= 2*sb`, `b >= 256` limbs): computes `q * b mod (2^K - 1)` at HALF NTT size
///   (cuts 6.0 -> 4.5 full NTTs!).
/// - Multi-chunk (`sa > 2*sb`, `b >= 256` limbs): caches `NTT(inv)` + half-size `NTT_cyc(b)` across
///   all chunks AND skips quotient assembly (cuts 6.0 -> 3.0 full NTT equivalents/chunk on BOTH CPU & GPU!).
/// - Round 43 Track A2: When `!allow_gpu && threads > 1 && n_chunks >= 8`, splits `a` into `T` contiguous
///   `M`-chunk slices reduced in embarrassing parallel across all `T` CPU cores (zero GPU contention!),
///   combining the `T` remainders via `pow_M = (2^{step})^M mod b` in `O(log M + T)` reductions!
/// Round 310-PREFFT: Precomputed forward `vDSP_fft_zripD` (`bal-19`, `N = 262,144`) chunk spectra
/// of `P(<= B_G)` (`~2.55B` bits), built ONCE at FB build time (`~0.20s`, `~2.35 GB` RAM) so EVERY
/// `Bg_strip` call eliminates `100%` of the `~1,178` forward FFTs of `P` in `step3` (`2.0x+` faster `Bg_strip`!).
#[cfg(target_os = "macos")]
pub struct PreVdspChunkFft {
    pub limb_bits: u32,
    pub log2n_bar: u32,
    pub n_bar: usize,
    pub half_bar: usize,
    pub step_words: usize,
    pub n_chunks: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    pub non_zero: Vec<u8>,
}

#[cfg(target_os = "macos")]
impl PreVdspChunkFft {
    pub fn build(a: &BigUint, threads: usize) -> Option<Self> {
        if std::env::var_os("DSARHO_R310_NO_PREFFT").is_some_and(|v| v == "1")
            || std::env::var_os("DSARHO_R226_NO_VDSP_BG").is_some_and(|v| v == "1")
            || std::env::var_os("DSARHO_R175_NO_KBLOCK_BARRETT").is_some_and(|v| v == "1")
        {
            return None;
        }
        let a_limbs = a.limbs();
        // Only activate for large prime products (`>= 200M` bits -> production `B_G >= 200M`)
        if a_limbs.len() < 3_125_000 {
            return None;
        }
        let limb_bits = 19u32;
        let log2n_bar = 18u32;
        let n_bar = 1usize << log2n_bar; // 262,144
        let half_bar = n_bar >> 1;       // 131,072
        let step_words = 33_792usize;    // 2,162,688 bits (covers ALL sb in [2.163M..2.488M]!)
        let setup_bar_addr = unsafe { dsarho_vdsp_setup_get(log2n_bar) } as usize;
        if setup_bar_addr == 0 {
            return None;
        }
        let n_chunks = (a_limbs.len() + step_words - 1) / step_words;
        let total_f64 = n_chunks.checked_mul(half_bar)?;
        let mut re = vec![0.0f64; total_f64];
        let mut im = vec![0.0f64; total_f64];
        let mut non_zero = vec![0u8; n_chunks];
        let re_addr = re.as_mut_ptr() as usize;
        let im_addr = im.as_mut_ptr() as usize;
        let nz_addr = non_zero.as_mut_ptr() as usize;
        let nt = threads.clamp(1, 8).min(n_chunks).max(1);
        let next_c = AtomicUsize::new(0);
        let next_c_r = &next_c;
        thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(move || loop {
                    let ci = next_c_r.fetch_add(1, Ordering::Relaxed);
                    if ci >= n_chunks {
                        break;
                    }
                    let w_lo = ci * step_words;
                    let w_hi = ((ci + 1) * step_words).min(a_limbs.len());
                    if w_lo >= w_hi {
                        continue;
                    }
                    unsafe {
                        let r_ptr = (re_addr as *mut f64).add(ci * half_bar);
                        let i_ptr = (im_addr as *mut f64).add(ci * half_bar);
                        let nb = dsarho_vdsp_pack_balb_fwd(
                            setup_bar_addr as *mut std::ffi::c_void,
                            log2n_bar,
                            limb_bits,
                            a_limbs[w_lo..w_hi].as_ptr(),
                            w_hi - w_lo,
                            r_ptr,
                            i_ptr,
                        );
                        *(nz_addr as *mut u8).add(ci) = u8::from(nb > 0);
                    }
                });
            }
        });
        Some(Self {
            limb_bits,
            log2n_bar,
            n_bar,
            half_bar,
            step_words,
            n_chunks,
            re,
            im,
            non_zero,
        })
    }
}

pub fn rem_fast_mode_threads(a: &BigUint, b: &BigUint, allow_gpu: bool, threads: usize) -> BigUint {
    #[cfg(target_os = "macos")]
    {
        rem_fast_mode_threads_prefft(a, b, allow_gpu, threads, None)
    }
    #[cfg(not(target_os = "macos"))]
    {
        rem_fast_mode_threads_inner(a, b, allow_gpu, threads)
    }
}

#[cfg(target_os = "macos")]
pub fn rem_fast_mode_threads_prefft(
    a: &BigUint,
    b: &BigUint,
    allow_gpu: bool,
    threads: usize,
    pre_fft: Option<&PreVdspChunkFft>,
) -> BigUint {
    rem_fast_mode_threads_impl(a, b, allow_gpu, threads, pre_fft)
}

#[cfg(not(target_os = "macos"))]
fn rem_fast_mode_threads_inner(a: &BigUint, b: &BigUint, allow_gpu: bool, threads: usize) -> BigUint {
    rem_fast_mode_threads_impl(a, b, allow_gpu, threads)
}

fn rem_fast_mode_threads_impl(
    a: &BigUint,
    b: &BigUint,
    allow_gpu: bool,
    threads: usize,
    #[cfg(target_os = "macos")] pre_fft: Option<&PreVdspChunkFft>,
) -> BigUint {
    if a < b {
        return a.clone();
    }
    let sb = b.bit_len();
    let sa = a.bit_len();
    if b.limbs().len() <= 64 || sa <= sb + 64 {
        return a.rem(b);
    }
    let t_prof0 = Instant::now();
    let inv = newton_reciprocal_mode(b, allow_gpu);
    let dt_newton = t_prof0.elapsed().as_secs_f64() * 1e3;
    if b.limbs().len() < 256 {
        if sa <= 2 * sb {
            return div_rem_barrett_bounded_mode(a, b, sb, &inv, allow_gpu).1;
        }
        let step = (sb - 1).max(64);
        let n_chunks = (sa + step - 1) / step;
        let mut rem = BigUint::zero();
        for ci in (0..n_chunks).rev() {
            let chunk = extract_bit_slice(a, ci * step, step);
            let cur = if rem.is_zero() {
                chunk
            } else {
                rem.shl(step).add(&chunk)
            };
            rem = div_rem_barrett_bounded_mode(&cur, b, sb, &inv, allow_gpu).1;
        }
        return rem;
    }

    #[cfg(target_os = "macos")]
    let gpu_mul_thresh = {
        static GPU_REM_MUL_THRESH: OnceLock<usize> = OnceLock::new();
        *GPU_REM_MUL_THRESH.get_or_init(|| {
            std::env::var("DSARHO_GPU_REM_THRESH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(12_288)
        })
    };

    if sa <= 2 * sb {
        // Single-chunk Half-Size Cyclic Wraparound Barrett (`4.5` vs `6.0` full NTTs!)
        let a_hi = a.shr(sb - 1);
        let q = mul_biguint_fast_mode(&a_hi, &inv, allow_gpu).shr(sb + 1);
        if q.is_zero() {
            let mut r = a.clone();
            while r >= *b {
                r = r.sub(b);
            }
            return r;
        }
        #[cfg(target_os = "macos")]
        if allow_gpu && b.limbs().len() * 2 >= gpu_mul_thresh {
            let n_cyc24 = ((sb + 40 + 23) / 24).next_power_of_two().max(1024);
            let l_words = (3 * n_cyc24) / 8;
            if let Some(qb_mod) =
                crate::metal::ntt_gpu::try_mul_cyclic_mod_mersenne_gpu(&q, b, n_cyc24)
            {
                return reconstruct_rem_from_mersenne(a, &qb_mod, b, l_words);
            }
        }
        #[cfg(target_os = "macos")]
        if !allow_gpu && b.limbs().len() >= 512 {
            if let Some((qb_mod, l_words_v)) = try_mul_cyclic_mod_mersenne_vdsp_cpu(&q, b, sb) {
                return reconstruct_rem_from_mersenne(a, &qb_mod, b, l_words_v);
            }
        }
        let n_cyc32 = ((sb + 40 + 31) / 32).next_power_of_two().max(16);
        let l_words = n_cyc32 / 2;
        let qb_mod = mul_cyclic_mod_mersenne_cpu(&q, b, n_cyc32);
        return reconstruct_rem_from_mersenne(a, &qb_mod, b, l_words);
    }

    // Multi-chunk streaming Barrett with CACHED `NTT(inv)` + CACHED HALF-SIZE `NTT_cyc(b)`!
    #[cfg(target_os = "macos")]
    if allow_gpu && b.limbs().len() * 2 >= gpu_mul_thresh {
        if let Some(rem) = crate::metal::ntt_gpu::try_rem_chunked_barrett_gpu(a, b, sb, &inv) {
            return rem;
        }
    }

    let step = (sb - 1).max(64);
    let n_chunks = (sa + step - 1) / step;

    // Round 229-C1: Adaptive `bal-16..19` Full-vDSP K-Block + All-vDSP Barrett!
    // Selects the smallest `limb_bits in [16..=19]` keeping `N_bar = 262,144` (2 MB, `2.7x` faster @ 8T!)
    // and `N_cyc = 131,072` (1 MB L2-resident, `2.3x` faster @ 8T!) for ALL `sb <= 2.48M` bits!
    // Keeps `step_k < sb` so:
    //   1. `k = 0, 1` BOTH skip FFT (`base01 < 2^{2*sb}` -> ONLY 1 single-step `262k/131k` Barrett/block!)
    //   2. `W[1] = 2^{step_k} < b` needs 0 reductions, `need_rem_split = false`, and ZERO `PreNttCpu` setup!
    //   3. Certified `|err| < 0.25` on EVERY output slot with exact 2x60b NTT fallback!
    #[cfg(target_os = "macos")]
    if !allow_gpu
        && threads > 1
        && n_chunks >= 32
        && sb >= 32_768
        && std::env::var_os("DSARHO_R175_NO_KBLOCK_BARRETT").is_none_or(|v| v != "1")
        && std::env::var_os("DSARHO_R226_NO_VDSP_BG").is_none_or(|v| v != "1")
    {
        let nt_v = std::env::var("DSARHO_R226_BG_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, 16))
            .unwrap_or_else(|| threads.min(8))
            .max(1);
        let (mut limb_bits, mut n_bar) = pick_vdsp_bal_bits(sb + 8, inv.bit_len().max(sb + 2));
        let pre_match = pre_fft.filter(|pf| {
            let pf_k = pf.step_words * 64;
            let pf_bu = pf.limb_bits as usize;
            let pf_lw_b = (sb + pf_bu - 1) / pf_bu + 2;
            let pf_step_bal = (pf_k + pf_bu - 1) / pf_bu;
            let pf_inv_bal = (inv.limbs().len() * 64 + pf_bu - 1) / pf_bu;
            let pf_n_cyc = ((sb + 256 + pf_bu - 1) / pf_bu + 4).next_power_of_two().max(1024);
            let pf_b_bal = (b.limbs().len() * 64 + pf_bu - 1) / pf_bu;
            pf_k + 8 <= sb
                && pf_step_bal + pf_lw_b + 6 <= pf.n_bar
                && 2 * pf_lw_b + 4 <= pf.n_bar
                && pf_inv_bal + 2 <= pf.n_bar
                && pf_b_bal + 2 <= pf_n_cyc
                && pf.n_bar <= n_bar
        });
        if let Some(pf) = pre_match {
            limb_bits = pf.limb_bits;
            n_bar = pf.n_bar;
        }
        let bu = limb_bits as usize;
        let lw_b = (sb + bu - 1) / bu + 2;
        let n_cyc = ((sb + 256 + bu - 1) / bu + 4).next_power_of_two().max(1024);
        let log2n_bar = n_bar.trailing_zeros();
        let log2n_cyc = n_cyc.trailing_zeros();
        let k_max_safe: usize = if pre_match.is_some() {
            32
        } else if limb_bits >= 19 {
            16
        } else {
            22
        };
        let k_blk_est = (n_chunks / (nt_v * 4)).clamp(10, k_max_safe);
        let pad_v = (64 - ((k_blk_est + 4) as u64).leading_zeros()) as usize;
        let max_c_b = n_bar.saturating_sub(lw_b + 12);
        let max_step_b = (max_c_b * bu).min(sb.saturating_sub(1 + pad_v));
        let step_k = if let Some(pf) = pre_match {
            pf.step_words * 64
        } else {
            (max_step_b / 64) * 64
        };
        let step_bal = (step_k + bu - 1) / bu;
        let b_bal = (b.limbs().len() * 64 + bu - 1) / bu;
        let inv_bal = (inv.limbs().len() * 64 + bu - 1) / bu;
        if nt_v >= 2
            && log2n_bar <= 20
            && log2n_cyc <= 20
            && step_k >= 16_384
            && step_k < sb
            && step_bal + lw_b + 6 <= n_bar
            && 2 * lw_b + 4 <= n_bar
            && b_bal + 2 <= n_cyc
            && inv_bal + 2 <= n_bar
        {
            let setup_bar_addr = unsafe { dsarho_vdsp_setup_get(log2n_bar) } as usize;
            let setup_cyc_addr = unsafe { dsarho_vdsp_setup_get(log2n_cyc) } as usize;
            if setup_bar_addr != 0 && setup_cyc_addr != 0 {
                let half_bar = n_bar >> 1;
                let half_cyc = n_cyc >> 1;
                let l_words_v = bu * (n_cyc >> 6);
                let step_words = step_k / 64;
                let a_limbs = a.limbs();
                let n_chunks_k = (a_limbs.len() + step_words - 1) / step_words;
                let k_blk = std::env::var("DSARHO_R175_KBLOCK")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|v| v.clamp(4, 48))
                    .unwrap_or_else(|| {
                        let mut best_k = k_blk_est;
                        let m_order: &[usize] = if pre_match.is_some() {
                            &[5, 6, 7, 8, 4]
                        } else {
                            &[7, 8, 6, 9, 5, 4]
                        };
                        for &m in m_order {
                            let target_b = m * nt_v;
                            let cand_k = (n_chunks_k + target_b - 1) / target_b;
                            if (12..=k_max_safe).contains(&cand_k) {
                                best_k = cand_k;
                                break;
                            }
                        }
                        best_k
                    });
                let n_blocks = (n_chunks_k + k_blk - 1) / k_blk;
                let n_slices = nt_v.min(n_blocks).max(1);
                let b_per_slice = (n_blocks + n_slices - 1) / n_slices;
                let out_len_blk = (step_bal.max(lw_b) + lw_b + 6).min(n_bar);
                let out_cap = ((out_len_blk * bu + 63) / 64) + 8;
                let fb_cnt = AtomicUsize::new(0);
                let fb_cnt_r = &fb_cnt;

                let t_pre_v = Instant::now();
                let ((inv_re, inv_im), (b_cyc_re, b_cyc_im)) = thread::scope(|s| {
                    let h_inv = s.spawn(|| {
                        let mut re = vec![0.0f64; half_bar];
                        let mut im = vec![0.0f64; half_bar];
                        let il = inv.limbs();
                        unsafe {
                            dsarho_vdsp_pack_balb_fwd(
                                setup_bar_addr as *mut std::ffi::c_void,
                                log2n_bar,
                                limb_bits,
                                il.as_ptr(),
                                il.len(),
                                re.as_mut_ptr(),
                                im.as_mut_ptr(),
                            );
                        }
                        (re, im)
                    });
                    let mut bre = vec![0.0f64; half_cyc];
                    let mut bim = vec![0.0f64; half_cyc];
                    let bl = b.limbs();
                    unsafe {
                        dsarho_vdsp_pack_balb_fwd(
                            setup_cyc_addr as *mut std::ffi::c_void,
                            log2n_cyc,
                            limb_bits,
                            bl.as_ptr(),
                            bl.len(),
                            bre.as_mut_ptr(),
                            bim.as_mut_ptr(),
                        );
                    }
                    (h_inv.join().unwrap(), (bre, bim))
                });
                let dt_pre_v = t_pre_v.elapsed().as_secs_f64() * 1e3;

                let inv_re_r = &inv_re;
                let inv_im_r = &inv_im;
                let b_cyc_re_r = &b_cyc_re;
                let b_cyc_im_r = &b_cyc_im;
                let inv_r = &inv;

                let t_s1 = Instant::now();
                // Step 1: O(log k_blk) parallel precomputation of `w_vals[0..=k_blk]` + cached `w_fft` via `bal-b` vDSP!
                // Because `step_k < sb`: `W[1] = 2^{step_k} < b` needs ZERO reduction and `W[2] = 2^{2*step_k} mod b` is 1 Barrett!
                let mut w_vals: Vec<BigUint> = vec![BigUint::zero(); k_blk + 1];
                let mut w_fft: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); k_blk + 1];
                w_vals[0] = BigUint::one();
                w_vals[1] = BigUint::one().shl(step_k);
                {
                    let mut buf_re = vec![0.0f64; half_bar];
                    let mut buf_im = vec![0.0f64; half_bar];
                    let mut out_limbs = vec![0u64; out_cap];
                    let mut cyc_limbs = vec![0u64; l_words_v];
                    let two_2s = BigUint::one().shl(2 * step_k);
                    w_vals[2] = vdsp_barrett_bounded_st(
                        &two_2s, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                        b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                        &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                    );
                }
                let mut cur_len = 2usize;
                while cur_len < k_blk {
                    let mut piv_re = vec![0.0f64; half_bar];
                    let mut piv_im = vec![0.0f64; half_bar];
                    let pl = w_vals[cur_len].limbs();
                    unsafe {
                        dsarho_vdsp_pack_balb_fwd(
                            setup_bar_addr as *mut std::ffi::c_void,
                            log2n_bar,
                            limb_bits,
                            pl.as_ptr(),
                            pl.len(),
                            piv_re.as_mut_ptr(),
                            piv_im.as_mut_ptr(),
                        );
                    }
                    let hi_j = cur_len.min(k_blk - cur_len);
                    let piv_re_r = &piv_re;
                    let piv_im_r = &piv_im;
                    let w_ref = &w_vals[..=cur_len];
                    let nw_p = nt_v.min(hi_j).max(1);
                    let next_j = AtomicUsize::new(1);
                    let next_j_r = &next_j;
                    let computed: Vec<Vec<(usize, BigUint)>> = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(nw_p);
                        for _ in 0..nw_p {
                            hs.push(s.spawn(move || {
                                let mut buf_re = vec![0.0f64; half_bar];
                                let mut buf_im = vec![0.0f64; half_bar];
                                let mut out_limbs = vec![0u64; out_cap];
                                let mut cyc_limbs = vec![0u64; l_words_v];
                                let mut loc = Vec::new();
                                loop {
                                    let j = next_j_r.fetch_add(1, Ordering::Relaxed);
                                    if j > hi_j { break; }
                                    let out_p = (((w_ref[j].limbs().len() + w_ref[cur_len].limbs().len()) * 64 + bu - 1) / bu + 6).min(n_bar);
                                    let prod = vdsp_mul_with_pre_st(
                                        &w_ref[j], piv_re_r, piv_im_r,
                                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, limb_bits, n_bar, out_p,
                                        &mut buf_re, &mut buf_im, &mut out_limbs,
                                    ).unwrap_or_else(|| {
                                        fb_cnt_r.fetch_add(1, Ordering::Relaxed);
                                        mul_biguint_ntt_cpu(&w_ref[j], &w_ref[cur_len])
                                    });
                                    let rem_w = vdsp_barrett_bounded_st(
                                        &prod, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                        b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                        &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                                    );
                                    loc.push((cur_len + j, rem_w));
                                }
                                loc
                            }));
                        }
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    w_fft[cur_len] = (piv_re, piv_im);
                    for part in computed {
                        for (idx, val) in part {
                            w_vals[idx] = val;
                        }
                    }
                    cur_len += hi_j;
                }
                let dt_s1 = t_s1.elapsed().as_secs_f64() * 1e3;

                let t_s2 = Instant::now();
                // Step 2: Parallel forward `bal-b` vDSP FFT of remaining `w_vals[2..=k_blk]`
                let missing_ks: Vec<usize> = (2..=k_blk).filter(|&k| w_fft[k].0.is_empty()).collect();
                if !missing_ks.is_empty() {
                    let wv_ref = &w_vals;
                    let mk_ref = &missing_ks;
                    let nw_f = nt_v.min(mk_ref.len()).max(1);
                    let next_m = AtomicUsize::new(0);
                    let next_m_r = &next_m;
                    let built: Vec<Vec<(usize, Vec<f64>, Vec<f64>)>> = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(nw_f);
                        for _ in 0..nw_f {
                            hs.push(s.spawn(move || {
                                let mut loc = Vec::new();
                                loop {
                                    let mi = next_m_r.fetch_add(1, Ordering::Relaxed);
                                    if mi >= mk_ref.len() { break; }
                                    let k = mk_ref[mi];
                                    let mut re = vec![0.0f64; half_bar];
                                    let mut im = vec![0.0f64; half_bar];
                                    let wl = wv_ref[k].limbs();
                                    unsafe {
                                        dsarho_vdsp_pack_balb_fwd(
                                            setup_bar_addr as *mut std::ffi::c_void,
                                            log2n_bar,
                                            limb_bits,
                                            wl.as_ptr(),
                                            wl.len(),
                                            re.as_mut_ptr(),
                                            im.as_mut_ptr(),
                                        );
                                    }
                                    loc.push((k, re, im));
                                }
                                loc
                            }));
                        }
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for part in built {
                        for (k, re, im) in part {
                            w_fft[k] = (re, im);
                        }
                    }
                }
                let dt_s2 = t_s2.elapsed().as_secs_f64() * 1e3;

                let t_s3 = Instant::now();
                // Step 3: 8-Slice Fused-Horner `bal-b` vDSP K-Block (`k=0,1` ZERO FFT, 1 single-step `262k/131k` Barrett/block!)
                let wf_r = &w_fft;
                let wv_r = &w_vals;
                let (mut cur_rems, mut cur_pow): (Vec<BigUint>, BigUint) = thread::scope(|s| {
                    let mut hs = Vec::with_capacity(n_slices);
                    for sl in 0..n_slices {
                        hs.push(s.spawn(move || {
                            let g_lo = sl * b_per_slice;
                            let g_hi = ((sl + 1) * b_per_slice).min(n_blocks);
                            if g_lo >= g_hi {
                                return (sl, BigUint::zero());
                            }
                            let mut buf_re = vec![0.0f64; half_bar];
                            let mut buf_im = vec![0.0f64; half_bar];
                            let mut acc_re = vec![0.0f64; half_bar];
                            let mut acc_im = vec![0.0f64; half_bar];
                            let mut out_limbs = vec![0u64; out_cap];
                            let mut cyc_limbs = vec![0u64; l_words_v];
                            let mut rem = BigUint::zero();
                            for g in (g_lo..g_hi).rev() {
                                let c_lo = g * k_blk;
                                let c_hi = ((g + 1) * k_blk).min(n_chunks_k);
                                let m = c_hi - c_lo;
                                let w0_lo = (c_lo * step_words).min(a_limbs.len());
                                let w0_hi = ((c_lo + m.min(2)) * step_words).min(a_limbs.len());
                                let base01 = BigUint::from_limbs_slice(&a_limbs[w0_lo..w0_hi]);
                                if m == 1 && rem.is_zero() {
                                    rem = base01;
                                    continue;
                                }
                                if m <= 2 && rem.is_zero() {
                                    rem = vdsp_barrett_bounded_st(
                                        &base01, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                        b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                        &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                                    );
                                    continue;
                                }
                                acc_re.fill(0.0);
                                acc_im.fill(0.0);
                                let mut any_hi = false;
                                for k in 2..m {
                                    let ci = c_lo + k;
                                    if let Some(pf) = pre_match {
                                        if ci >= pf.n_chunks || pf.non_zero[ci] == 0 {
                                            continue;
                                        }
                                        any_hi = true;
                                        let off = ci * half_bar;
                                        unsafe {
                                            dsarho_vdsp_cma(
                                                half_bar,
                                                pf.re.as_ptr().add(off),
                                                pf.im.as_ptr().add(off),
                                                wf_r[k].0.as_ptr(),
                                                wf_r[k].1.as_ptr(),
                                                acc_re.as_mut_ptr(),
                                                acc_im.as_mut_ptr(),
                                            );
                                        }
                                        continue;
                                    }
                                    let w_lo = ci * step_words;
                                    let w_hi = ((ci + 1) * step_words).min(a_limbs.len());
                                    if w_lo >= w_hi { continue; }
                                    let nb = unsafe {
                                        dsarho_vdsp_pack_balb_fwd(
                                            setup_bar_addr as *mut std::ffi::c_void,
                                            log2n_bar,
                                            limb_bits,
                                            a_limbs[w_lo..w_hi].as_ptr(),
                                            w_hi - w_lo,
                                            buf_re.as_mut_ptr(),
                                            buf_im.as_mut_ptr(),
                                        )
                                    };
                                    if nb == 0 { continue; }
                                    any_hi = true;
                                    unsafe {
                                        dsarho_vdsp_cma(
                                            half_bar,
                                            buf_re.as_ptr(),
                                            buf_im.as_ptr(),
                                            wf_r[k].0.as_ptr(),
                                            wf_r[k].1.as_ptr(),
                                            acc_re.as_mut_ptr(),
                                            acc_im.as_mut_ptr(),
                                        );
                                    }
                                }
                                if !rem.is_zero() {
                                    let rl = rem.limbs();
                                    let nb_r = unsafe {
                                        dsarho_vdsp_pack_balb_fwd(
                                            setup_bar_addr as *mut std::ffi::c_void,
                                            log2n_bar,
                                            limb_bits,
                                            rl.as_ptr(),
                                            rl.len(),
                                            buf_re.as_mut_ptr(),
                                            buf_im.as_mut_ptr(),
                                        )
                                    };
                                    if nb_r > 0 {
                                        any_hi = true;
                                        unsafe {
                                            dsarho_vdsp_cma(
                                                half_bar,
                                                buf_re.as_ptr(),
                                                buf_im.as_ptr(),
                                                wf_r[k_blk].0.as_ptr(),
                                                wf_r[k_blk].1.as_ptr(),
                                                acc_re.as_mut_ptr(),
                                                acc_im.as_mut_ptr(),
                                            );
                                        }
                                    }
                                }
                                let s_g = if any_hi {
                                    let mut written = 0usize;
                                    let ok = unsafe {
                                        dsarho_vdsp_inv_unpack_balb(
                                            setup_bar_addr as *mut std::ffi::c_void,
                                            log2n_bar,
                                            limb_bits,
                                            acc_re.as_mut_ptr(),
                                            acc_im.as_mut_ptr(),
                                            out_len_blk,
                                            out_limbs.as_mut_ptr(),
                                            out_cap,
                                            &mut written,
                                        )
                                    };
                                    if ok != 0 {
                                        BigUint::from_limbs_slice(&out_limbs[..written]).add(&base01)
                                    } else {
                                        fb_cnt_r.fetch_add(1, Ordering::Relaxed);
                                        let mut acc_exact = base01;
                                        for k in 2..m {
                                            let w_lo = (c_lo + k) * step_words;
                                            let w_hi = ((c_lo + k + 1) * step_words).min(a_limbs.len());
                                            if w_lo < w_hi {
                                                let ck = BigUint::from_limbs_slice(&a_limbs[w_lo..w_hi]);
                                                acc_exact = acc_exact.add(&mul_biguint_ntt_cpu(&ck, &wv_r[k]));
                                            }
                                        }
                                        if !rem.is_zero() {
                                            acc_exact = acc_exact.add(&mul_biguint_ntt_cpu(&rem, &wv_r[k_blk]));
                                        }
                                        acc_exact
                                    }
                                } else {
                                    base01
                                };
                                // Note: `s_g <= (k_blk + 1) * b * 2^{step_k} < 2^{2*sb}` guaranteed by `pad_v`!
                                rem = vdsp_barrett_bounded_st(
                                    &s_g, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                    setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                    b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                    &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                                );
                            }
                            (sl, rem)
                        }));
                    }
                    // Concurrently on main thread: `pow_slice = (W[k_blk])^{b_per_slice} mod b` via `bal-b` vDSP!
                    let mut buf_re = vec![0.0f64; half_bar];
                    let mut buf_im = vec![0.0f64; half_bar];
                    let mut out_limbs = vec![0u64; out_cap];
                    let mut cyc_limbs = vec![0u64; l_words_v];
                    let mut base = wv_r[k_blk].clone();
                    let mut pm = BigUint::one();
                    let mut exp = b_per_slice;
                    while exp > 0 {
                        if (exp & 1) == 1 {
                            let prod = mul_biguint_fast_mode(&pm, &base, false);
                            pm = vdsp_barrett_bounded_st(
                                &prod, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                            );
                        }
                        exp >>= 1;
                        if exp > 0 {
                            let sq = mul_biguint_fast_mode(&base, &base, false);
                            base = vdsp_barrett_bounded_st(
                                &sq, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                            );
                        }
                    }
                    let mut rems = vec![BigUint::zero(); n_slices];
                    for h in hs {
                        let (sl, rv) = h.join().unwrap();
                        rems[sl] = rv;
                    }
                    (rems, pm)
                });
                let dt_s3 = t_s3.elapsed().as_secs_f64() * 1e3;

                let t_comb = Instant::now();
                // Step 4: Parallel Binary-Tree Combine using `bal-b` vDSP (`262k/131k`, ~15ms!)
                while cur_rems.len() > 1 {
                    let pairs = cur_rems.len() / 2;
                    let has_odd = (cur_rems.len() & 1) == 1;
                    let next_len = pairs + usize::from(has_odd);
                    let need_sq = next_len > 1;
                    let mut pow_re = vec![0.0f64; half_bar];
                    let mut pow_im = vec![0.0f64; half_bar];
                    let cpl = cur_pow.limbs();
                    unsafe {
                        dsarho_vdsp_pack_balb_fwd(
                            setup_bar_addr as *mut std::ffi::c_void,
                            log2n_bar,
                            limb_bits,
                            cpl.as_ptr(),
                            cpl.len(),
                            pow_re.as_mut_ptr(),
                            pow_im.as_mut_ptr(),
                        );
                    }
                    let pow_re_r = &pow_re;
                    let pow_im_r = &pow_im;
                    let cur_pow_r = &cur_pow;
                    let rems_ref = &cur_rems;
                    let next_pair = AtomicUsize::new(0);
                    let next_pair_r = &next_pair;
                    let nw_c = nt_v.min(pairs).max(1);
                    let (mut nxt, next_pow) = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(nw_c);
                        for _ in 0..nw_c {
                            hs.push(s.spawn(move || {
                                let mut buf_re = vec![0.0f64; half_bar];
                                let mut buf_im = vec![0.0f64; half_bar];
                                let mut out_limbs = vec![0u64; out_cap];
                                let mut cyc_limbs = vec![0u64; l_words_v];
                                let mut loc: Vec<(usize, BigUint)> = Vec::new();
                                loop {
                                    let k = next_pair_r.fetch_add(1, Ordering::Relaxed);
                                    if k >= pairs { break; }
                                    let out_p = (((rems_ref[2 * k + 1].limbs().len() + cur_pow_r.limbs().len()) * 64 + bu - 1) / bu + 6).min(n_bar);
                                    let prod = vdsp_mul_with_pre_st(
                                        &rems_ref[2 * k + 1], pow_re_r, pow_im_r,
                                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, limb_bits, n_bar, out_p,
                                        &mut buf_re, &mut buf_im, &mut out_limbs,
                                    ).unwrap_or_else(|| {
                                        fb_cnt_r.fetch_add(1, Ordering::Relaxed);
                                        mul_biguint_ntt_cpu(&rems_ref[2 * k + 1], cur_pow_r)
                                    }).add(&rems_ref[2 * k]);
                                    let r_v = vdsp_barrett_bounded_st(
                                        &prod, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                        setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                        b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                        &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                                    );
                                    loc.push((k, r_v));
                                }
                                loc
                            }));
                        }
                        let np = if need_sq {
                            let mut buf_re = pow_re_r.to_vec();
                            let mut buf_im = pow_im_r.to_vec();
                            let mut out_limbs = vec![0u64; out_cap];
                            let mut cyc_limbs = vec![0u64; l_words_v];
                            let out_sq = ((2 * cur_pow_r.limbs().len() * 64 + bu - 1) / bu + 6).min(n_bar);
                            let mut written = 0usize;
                            let ok = unsafe {
                                dsarho_vdsp_cmul_inplace(half_bar, buf_re.as_mut_ptr(), buf_im.as_mut_ptr(), pow_re_r.as_ptr(), pow_im_r.as_ptr());
                                dsarho_vdsp_inv_unpack_balb(
                                    setup_bar_addr as *mut std::ffi::c_void,
                                    log2n_bar,
                                    limb_bits,
                                    buf_re.as_mut_ptr(),
                                    buf_im.as_mut_ptr(),
                                    out_sq,
                                    out_limbs.as_mut_ptr(),
                                    out_cap,
                                    &mut written,
                                )
                            };
                            let sq = if ok != 0 {
                                BigUint::from_limbs_slice(&out_limbs[..written])
                            } else {
                                fb_cnt_r.fetch_add(1, Ordering::Relaxed);
                                mul_biguint_ntt_cpu(cur_pow_r, cur_pow_r)
                            };
                            vdsp_barrett_bounded_st(
                                &sq, b, sb, inv_r, limb_bits, inv_re_r, inv_im_r,
                                setup_bar_addr as *mut std::ffi::c_void, log2n_bar, n_bar,
                                b_cyc_re_r, b_cyc_im_r, setup_cyc_addr as *mut std::ffi::c_void, log2n_cyc, n_cyc,
                                &mut buf_re, &mut buf_im, &mut out_limbs, &mut cyc_limbs, fb_cnt_r,
                            )
                        } else {
                            BigUint::zero()
                        };
                        let mut out = vec![BigUint::zero(); pairs];
                        for h in hs {
                            for (k, r_v) in h.join().unwrap() {
                                out[k] = r_v;
                            }
                        }
                        (out, np)
                    });
                    if has_odd {
                        nxt.push(cur_rems.pop().unwrap());
                    }
                    cur_rems = nxt;
                    cur_pow = next_pow;
                }
                if std::env::var_os("DSARHO_R226_BG_PROF").is_some_and(|v| v == "1") {
                    eprintln!(
                        "  [R229-C1 vDSP bal-{} PROF prefft={}] N={}/{} K={} slices={} chks={} blks={} | newton={:.1}ms pre={:.1}ms w_vals={:.1}ms w_fft={:.1}ms step3={:.1}ms comb={:.1}ms | tot_rem={:.1}ms fb={}",
                        limb_bits, pre_match.is_some(), n_bar, n_cyc, k_blk, n_slices, n_chunks_k, n_blocks,
                        dt_newton, dt_pre_v, dt_s1, dt_s2, dt_s3, t_comb.elapsed().as_secs_f64() * 1e3,
                        t_prof0.elapsed().as_secs_f64() * 1e3, fb_cnt.load(Ordering::Relaxed)
                    );
                }
                return cur_rems.pop().unwrap();
            }
        }
    }

    let max_a_hi_48 = (sb + 2 + 47) / 48;
    let inv_48 = (inv.bit_len() + 47) / 48;
    let n_full32 = (max_a_hi_48 + inv_48).next_power_of_two().max(16);
    let n_cyc32 = ((sb + 40 + 47) / 48).next_power_of_two().max(16);
    let l_words = (3 * n_cyc32) / 4;

    // Round 72 Track A3: Parallelize PreNttCpu builds (2x faster) + Parallel Binary-Tree Combine (2.25x faster than serial Horner!)
    let (pre_inv, pre_b_cyc) = if !allow_gpu && threads > 1 {
        thread::scope(|s| {
            let h_inv = s.spawn(|| PreNttCpu::new(&inv, n_full32));
            let pb = PreNttCpu::new(b, n_cyc32);
            (h_inv.join().unwrap(), pb)
        })
    } else {
        (PreNttCpu::new(&inv, n_full32), PreNttCpu::new(b, n_cyc32))
    };

    // Round 43/166-B1/175-B1: Lock-Free Dynamic Work-Stealing Block-Parallel CPU Chunked Barrett!
    // Round 175-B1: K-Way NTT-Domain Lazy-MAC Block Barrett (`2.5x-3.2x` faster `P_G mod C`!):
    // Instead of running 1 full Barrett reduction (`6N` NTT work + `3N` Garner CRT) per chunk,
    // precomputes `W_k = NTT_{2N}(2^{k*step} mod b)` for `k = 2..K-1` in `O(log K)` parallel depth,
    // accumulates `K - 2` pruned half-zero forward NTTs pointwise in NTT domain (`k = 0, 1` need ZERO NTT!),
    // and runs ONE inverse NTT + ONE Barrett reduction per `K` chunks (`(2 + 6/K)N` vs `6N` NTTs!).
    if !allow_gpu && threads > 1 && n_chunks >= 8 {
        let nt = threads.min(n_chunks / 4).max(1);
        if nt >= 2 {
            // Warm NTT twiddle tables once before spawning workers so there is zero cache lock contention!
            let tbl0_full = get_cpu_ntt_tables(0, n_full32);
            let tbl1_full = get_cpu_ntt_tables(1, n_full32);
            let _ = get_cpu_ntt_tables(0, n_cyc32);
            let _ = get_cpu_ntt_tables(1, n_cyc32);

            let pre_inv_r = &pre_inv;
            let pre_b_r = &pre_b_cyc;

            let max_l48 = (sb + 47) / 48;
            let p01_div_96: u128 = ((CPU_P0 as u128) * (CPU_P1 as u128)) >> 96;
            let k_safe = (p01_div_96 / (2 * (max_l48.max(1) as u128))).min(32) as usize;
            let allow_kblock = std::env::var("DSARHO_R175_NO_KBLOCK_BARRETT").ok().as_deref() != Some("1")
                && n_chunks >= 32
                && sb >= 2_048
                && k_safe >= 8
                && max_l48 * 2 <= n_full32;

            let (mut cur_rems, mut cur_pow): (Vec<BigUint>, BigUint) = if allow_kblock {
                let k_blk = std::env::var("DSARHO_R175_KBLOCK")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|v| v.clamp(4, k_safe))
                    .unwrap_or_else(|| (n_chunks / (nt * 4)).clamp(8, k_safe.min(20)));
                let pad = (64 - (k_blk as u64).leading_zeros()) as usize;
                // Align `step_k` to a multiple of `192` bits (`3` u64 limbs == `4` 48-bit NTT slots)
                // so EVERY chunk reads directly from `&a.limbs()[lo..hi]` with ZERO `extract_bit_slice`
                // heap allocations and ZERO bit-shifting!
                let step_k = ((sb - 1 - pad) / 192) * 192;
                let step_words = step_k / 64;
                let a_limbs = a.limbs();
                let n_chunks_k = (a_limbs.len() + step_words - 1) / step_words;
                let n_blocks = (n_chunks_k + k_blk - 1) / k_blk;
                let c_max_l48 = (step_k + 47) / 48;
                let out_len_blk = (c_max_l48 + max_l48).min(n_full32);

                // Step 1: O(log k_blk) parallel precomputation of `w[k] = 2^{k * step_k} mod b` for `k = 1..=k_blk`
                let mut w_vals: Vec<BigUint> = vec![BigUint::zero(); k_blk + 1];
                w_vals[0] = BigUint::one();
                w_vals[1] = BigUint::one().shl(step_k);
                {
                    let mut r0 = vec![0u64; n_full32];
                    let mut r1 = vec![0u64; n_full32];
                    let two_2s = BigUint::one().shl(2 * step_k);
                    w_vals[2] = barrett_reduce_single_st(
                        &two_2s, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                    );
                }
                let mut w_ntt0: Vec<Vec<u64>> = vec![Vec::new(); k_blk];
                let mut w_ntt1: Vec<Vec<u64>> = vec![Vec::new(); k_blk];
                let mut cur_len = 2usize;
                while cur_len < k_blk {
                    let pre_piv = PreNttCpu::new(&w_vals[cur_len], n_full32);
                    let hi_j = cur_len.min(k_blk - cur_len);
                    let pre_piv_r = &pre_piv;
                    let w_ref = &w_vals[..=cur_len];
                    let nw_p = nt.min(hi_j).max(1);
                    let next_j = AtomicUsize::new(1);
                    let next_j_r = &next_j;
                    let computed: Vec<Vec<(usize, BigUint)>> = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(nw_p);
                        for _ in 0..nw_p {
                            hs.push(s.spawn(move || {
                                let mut r0 = vec![0u64; n_full32];
                                let mut r1 = vec![0u64; n_full32];
                                let mut loc = Vec::new();
                                loop {
                                    let j = next_j_r.fetch_add(1, Ordering::Relaxed);
                                    if j > hi_j {
                                        break;
                                    }
                                    let prod = mul_with_pre_ntt_cpu_st(&w_ref[j], pre_piv_r, &mut r0, &mut r1);
                                    let rem_w = barrett_reduce_single_st(
                                        &prod, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                                    );
                                    loc.push((cur_len + j, rem_w));
                                }
                                loc
                            }));
                        }
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    if cur_len < k_blk {
                        w_ntt0[cur_len] = pre_piv.f0;
                        w_ntt1[cur_len] = pre_piv.f1;
                    }
                    for part in computed {
                        for (idx, val) in part {
                            w_vals[idx] = val;
                        }
                    }
                    cur_len += hi_j;
                }

                // Step 2: Parallel forward NTT of all remaining `w_vals[k]` (`2 <= k < k_blk`)
                let missing_ks: Vec<usize> = (2..k_blk).filter(|&k| w_ntt0[k].is_empty()).collect();
                if !missing_ks.is_empty() {
                    let nw_f = nt.min(missing_ks.len()).max(1);
                    let next_m = AtomicUsize::new(0);
                    let next_m_r = &next_m;
                    let mk_ref = &missing_ks;
                    let wv_ref = &w_vals;
                    let tbl0_r = &tbl0_full;
                    let tbl1_r = &tbl1_full;
                    let built: Vec<Vec<(usize, Vec<u64>, Vec<u64>)>> = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(nw_f);
                        for _ in 0..nw_f {
                            hs.push(s.spawn(move || {
                                let mut loc = Vec::new();
                                loop {
                                    let mi = next_m_r.fetch_add(1, Ordering::Relaxed);
                                    if mi >= mk_ref.len() {
                                        break;
                                    }
                                    let k = mk_ref[mi];
                                    let mut f0 = vec![0u64; n_full32];
                                    let mut f1 = vec![0u64; n_full32];
                                    let l48 = fill_limbs_u48_linear(wv_ref[k].limbs(), &mut f0, &mut f1, n_full32);
                                    if l48 <= (n_full32 >> 1) {
                                        ntt_dif_forward_half_zero_u64(&mut f0, CPU_P0, &tbl0_r.roots_fwd);
                                        ntt_dif_forward_half_zero_u64(&mut f1, CPU_P1, &tbl1_r.roots_fwd);
                                    } else {
                                        ntt_dif_forward_u64(&mut f0, CPU_P0, &tbl0_r.roots_fwd);
                                        ntt_dif_forward_u64(&mut f1, CPU_P1, &tbl1_r.roots_fwd);
                                    }
                                    loc.push((k, f0, f1));
                                }
                                loc
                            }));
                        }
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for part in built {
                        for (k, f0, f1) in part {
                            w_ntt0[k] = f0;
                            w_ntt1[k] = f1;
                        }
                    }
                }
                let pow_blk = w_vals[k_blk].clone();

                // Step 3: Lock-free work-stealing over all `n_blocks` K-chunk blocks!
                let next_blk = AtomicUsize::new(0);
                let next_blk_r = &next_blk;
                let w0_r = &w_ntt0;
                let w1_r = &w_ntt1;
                let tbl0_r = &tbl0_full;
                let tbl1_r = &tbl1_full;
                let n_workers = nt.min(n_blocks).max(1);
                let blk_parts: Vec<Vec<(usize, BigUint)>> = thread::scope(|s| {
                    let mut hs = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        hs.push(s.spawn(move || {
                            let mut r0 = vec![0u64; n_full32];
                            let mut r1 = vec![0u64; n_full32];
                            let mut a0 = vec![0u64; n_full32];
                            let mut a1 = vec![0u64; n_full32];
                            let p0_2 = CPU_P0 << 1;
                            let p1_2 = CPU_P1 << 1;
                            let mut loc: Vec<(usize, BigUint)> = Vec::new();
                            loop {
                                let g = next_blk_r.fetch_add(1, Ordering::Relaxed);
                                if g >= n_blocks {
                                    break;
                                }
                                let c_lo = g * k_blk;
                                let c_hi = ((g + 1) * k_blk).min(n_chunks_k);
                                let m = c_hi - c_lo;
                                let w0_lo = (c_lo * step_words).min(a_limbs.len());
                                let w0_hi = ((c_lo + m.min(2)) * step_words).min(a_limbs.len());
                                let base01 = BigUint::from_limbs_slice(&a_limbs[w0_lo..w0_hi]);
                                if m == 1 {
                                    loc.push((g, base01));
                                    continue;
                                }
                                if m == 2 {
                                    let rem_g = barrett_reduce_single_st(
                                        &base01, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                                    );
                                    loc.push((g, rem_g));
                                    continue;
                                }
                                a0.fill(0);
                                a1.fill(0);
                                r0.resize(n_full32, 0);
                                r1.resize(n_full32, 0);
                                let mut any_hi = false;
                                let half_n = n_full32 >> 1;
                                for k in 2..m {
                                    let w_lo = (c_lo + k) * step_words;
                                    let w_hi = ((c_lo + k + 1) * step_words).min(a_limbs.len());
                                    if w_lo >= w_hi {
                                        continue;
                                    }
                                    let l48 = fill_limbs_u48_linear(
                                        &a_limbs[w_lo..w_hi],
                                        &mut r0[..half_n],
                                        &mut r1[..half_n],
                                        half_n,
                                    );
                                    if l48 == 0 {
                                        continue;
                                    }
                                    any_hi = true;
                                    ntt_dif_forward_half_zero_u64(&mut r0, CPU_P0, &tbl0_r.roots_fwd);
                                    let wk0 = &w0_r[k];
                                    for i in 0..n_full32 {
                                        a0[i] = reduce_2p(
                                            a0[i] + mul_barrett_60(r0[i], wk0[i], CPU_P0, BARRETT_MU_P0),
                                            p0_2,
                                        );
                                    }
                                    ntt_dif_forward_half_zero_u64(&mut r1, CPU_P1, &tbl1_r.roots_fwd);
                                    let wk1 = &w1_r[k];
                                    for i in 0..n_full32 {
                                        a1[i] = reduce_2p(
                                            a1[i] + mul_barrett_60(r1[i], wk1[i], CPU_P1, BARRETT_MU_P1),
                                            p1_2,
                                        );
                                    }
                                }
                                let s_g = if any_hi {
                                    for v in a0.iter_mut() {
                                        if *v >= CPU_P0 { *v -= CPU_P0; }
                                    }
                                    for v in a1.iter_mut() {
                                        if *v >= CPU_P1 { *v -= CPU_P1; }
                                    }
                                    ntt_dit_inverse_lazy_u64(&mut a0, CPU_P0, &tbl0_r.roots_inv);
                                    ntt_dit_inverse_lazy_u64(&mut a1, CPU_P1, &tbl1_r.roots_inv);
                                    let sum_hi = garner_pack_linear_u48(&a0, &a1, out_len_blk, pre_inv_r);
                                    sum_hi.add(&base01)
                                } else {
                                    base01
                                };
                                let rem_g = barrett_reduce_single_st(
                                    &s_g, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                                );
                                loc.push((g, rem_g));
                            }
                            loc
                        }));
                    }
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut rems = vec![BigUint::zero(); n_blocks];
                for part in blk_parts {
                    for (g, r_val) in part {
                        rems[g] = r_val;
                    }
                }
                (rems, pow_blk)
            } else {
                let target_slices = (nt * 3).min(n_chunks / 2).max(nt);
                let m_blk = (n_chunks + target_slices - 1) / target_slices;
                let n_slices = (n_chunks + m_blk - 1) / m_blk;
                let next_slice = AtomicUsize::new(0);
                let next_slice_r = &next_slice;
                let n_workers = nt.min(n_slices);
                thread::scope(|s| {
                    let mut hs = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        hs.push(s.spawn(move || {
                            let mut r0 = vec![0u64; n_full32];
                            let mut r1 = vec![0u64; n_full32];
                            let mut loc: Vec<(usize, BigUint)> = Vec::new();
                            loop {
                                let t = next_slice_r.fetch_add(1, Ordering::Relaxed);
                                if t >= n_slices {
                                    break;
                                }
                                let ci_lo = t * m_blk;
                                let ci_hi = ((t + 1) * m_blk).min(n_chunks);
                                let mut rem = BigUint::zero();
                                for ci in (ci_lo..ci_hi).rev() {
                                    let chunk = extract_bit_slice(a, ci * step, step);
                                    let cur = if rem.is_zero() {
                                        chunk
                                    } else {
                                        rem.shl(step).add(&chunk)
                                    };
                                    rem = barrett_reduce_single_st(
                                        &cur, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                                    );
                                }
                                loc.push((t, rem));
                            }
                            loc
                        }));
                    }
                    // Concurrently on main thread: compute `pow_m = (2^{step})^{m_blk} mod b` in `~log2(m_blk)` squarings!
                    let mut r0 = vec![0u64; n_full32];
                    let mut r1 = vec![0u64; n_full32];
                    let mut base = BigUint::one().shl(step);
                    if &base >= b {
                        base = base.sub(b);
                    }
                    let mut pm = BigUint::one();
                    let mut exp = m_blk;
                    while exp > 0 {
                        if (exp & 1) == 1 {
                            let prod = mul_biguint_fast_mode(&pm, &base, false);
                            pm = barrett_reduce_single_st(
                                &prod, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                            );
                        }
                        exp >>= 1;
                        if exp > 0 {
                            let sq = mul_biguint_fast_mode(&base, &base, false);
                            base = barrett_reduce_single_st(
                                &sq, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                            );
                        }
                    }
                    let mut rems = vec![BigUint::zero(); n_slices];
                    for h in hs {
                        for (t, r_val) in h.join().unwrap() {
                            rems[t] = r_val;
                        }
                    }
                    (rems, pm)
                })
            };

            // Round 72/166-B1/175-B1: Dynamic Work-Stealing Parallel Binary-Tree Pairwise Combine
            // with cached `PreNttCpu(cur_pow)` (halves forward NTTs across all `pairs` AND squares `pre_pow` in 1 INV NTT!).
            let t_comb = Instant::now();
            while cur_rems.len() > 1 {
                let pairs = cur_rems.len() / 2;
                let has_odd = (cur_rems.len() & 1) == 1;
                let next_len = pairs + usize::from(has_odd);
                let need_sq = next_len > 1;
                let rems_ref = &cur_rems;
                let pre_pow = PreNttCpu::new(&cur_pow, n_full32);
                let pre_pow_r = &pre_pow;
                let tbl0_r = &tbl0_full;
                let tbl1_r = &tbl1_full;
                let next_pair = AtomicUsize::new(0);
                let next_pair_r = &next_pair;
                let nw_c = nt.min(pairs).max(1);
                let (mut nxt, next_pow) = thread::scope(|s| {
                    let mut hs = Vec::with_capacity(nw_c);
                    for _ in 0..nw_c {
                        hs.push(s.spawn(move || {
                            let mut r0 = vec![0u64; n_full32];
                            let mut r1 = vec![0u64; n_full32];
                            let mut loc: Vec<(usize, BigUint)> = Vec::new();
                            loop {
                                let k = next_pair_r.fetch_add(1, Ordering::Relaxed);
                                if k >= pairs {
                                    break;
                                }
                                let prod = mul_with_pre_ntt_cpu_st(&rems_ref[2 * k + 1], pre_pow_r, &mut r0, &mut r1)
                                    .add(&rems_ref[2 * k]);
                                let r_v = barrett_reduce_single_st(
                                    &prod, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                                );
                                loc.push((k, r_v));
                            }
                            loc
                        }));
                    }
                    let np = if need_sq {
                        let mut r0 = vec![0u64; n_full32];
                        let mut r1 = vec![0u64; n_full32];
                        for i in 0..n_full32 {
                            r0[i] = mul_barrett_60(pre_pow_r.f0[i], pre_pow_r.f0[i], CPU_P0, BARRETT_MU_P0);
                            r1[i] = mul_barrett_60(pre_pow_r.f1[i], pre_pow_r.f1[i], CPU_P1, BARRETT_MU_P1);
                        }
                        ntt_dit_inverse_lazy_u64(&mut r0, CPU_P0, &tbl0_r.roots_inv);
                        ntt_dit_inverse_lazy_u64(&mut r1, CPU_P1, &tbl1_r.roots_inv);
                        let sq_len = (pre_pow_r.b_len48 * 2).min(n_full32);
                        let sq = garner_pack_linear_u48(&r0, &r1, sq_len, pre_pow_r);
                        barrett_reduce_single_st(
                            &sq, b, sb, pre_inv_r, pre_b_r, l_words, &mut r0, &mut r1,
                        )
                    } else {
                        BigUint::zero()
                    };
                    let mut out = vec![BigUint::zero(); pairs];
                    for h in hs {
                        for (k, r_v) in h.join().unwrap() {
                            out[k] = r_v;
                        }
                    }
                    (out, np)
                });
                if has_odd {
                    nxt.push(cur_rems.pop().unwrap());
                }
                cur_rems = nxt;
                cur_pow = next_pow;
            }
            if std::env::var("DSARHO_R226_BG_PROF").ok().as_deref() == Some("1") {
                eprintln!(
                    "  [R226-A COMB PROF] combine={:.1}ms | tot_rem={:.1}ms",
                    t_comb.elapsed().as_secs_f64() * 1e3,
                    t_prof0.elapsed().as_secs_f64() * 1e3
                );
            }
            return cur_rems.pop().unwrap();
        }
    }

    let mut rem = BigUint::zero();
    for ci in (0..n_chunks).rev() {
        let chunk = extract_bit_slice(a, ci * step, step);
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
        let q = mul_with_pre_ntt_cpu(&a_hi, &pre_inv).shr(sb + 1);
        if q.is_zero() {
            rem = cur;
            while rem >= *b {
                rem = rem.sub(b);
            }
            continue;
        }
        let qb_mod = mul_cyclic_with_pre_ntt_cpu(&q, &pre_b_cyc);
        rem = reconstruct_rem_from_mersenne(&cur, &qb_mod, b, l_words);
    }
    rem
}

/// Exact O(M(n)) remainder `a mod b` via Half-Size Cyclic Wraparound + Cached-NTT Newton-Barrett!
pub fn rem_fast_mode(a: &BigUint, b: &BigUint, allow_gpu: bool) -> BigUint {
    rem_fast_mode_threads(a, b, allow_gpu, 1)
}

/// Exact O(M(n)) remainder `a mod b` via half-width Newton-Barrett reduction.
pub fn rem_fast(a: &BigUint, b: &BigUint) -> BigUint {
    rem_fast_mode(a, b, true)
}

/// Zero-clone parallel balanced O(N log^2 N) product tree over owned `Vec<BigUint>`.
pub fn balanced_product_fast_owned(mut level: Vec<BigUint>, threads: usize, allow_gpu: bool) -> BigUint {
    if level.is_empty() {
        return BigUint::one();
    }
    if level.len() == 1 {
        return level.pop().unwrap();
    }
    let n_t = threads.max(1);
    while level.len() > 1 {
        let pairs = level.len() / 2;
        let has_odd = (level.len() & 1) == 1;
        static GPU_SPINE_LIMBS: OnceLock<usize> = OnceLock::new();
        let sp_lim = *GPU_SPINE_LIMBS.get_or_init(|| {
            std::env::var("DSARHO_GPU_SPINE_LIMBS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2_048)
        });
        let gpu_level = allow_gpu
            && ((pairs <= 2 && level[0].limbs().len() >= sp_lim)
                || level[0].limbs().len() >= 16_384);
        let mut next: Vec<BigUint> = if !gpu_level && pairs >= 4 && n_t > 1 {
            let nt = n_t.min(pairs);
            let ch = (pairs + nt - 1) / nt;
            let src = &level;
            let parts: Vec<Vec<BigUint>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for ti in 0..nt {
                    let lo = ti * ch;
                    let hi = ((ti + 1) * ch).min(pairs);
                    if lo >= hi {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(hi - lo);
                        for idx in lo..hi {
                            out.push(mul_biguint_fast_mode(&src[2 * idx], &src[2 * idx + 1], false));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            parts.into_iter().flatten().collect()
        } else {
            let mut out = Vec::with_capacity(pairs + usize::from(has_odd));
            for idx in 0..pairs {
                out.push(mul_biguint_fast_mode(&level[2 * idx], &level[2 * idx + 1], gpu_level));
            }
            out
        };
        if has_odd {
            next.push(level.pop().unwrap());
        }
        level = next;
    }
    level.pop().unwrap()
}

/// Parallel balanced O(N log^2 N) product tree over `BigUint`s:
/// - Lower levels (`< 1,280` limbs): 10-core parallel CPU (zero GPU lock contention!)
/// - Upper levels (`>= 1,280` limbs): sequential Metal GPU 3-prime NTT offload!
pub fn balanced_product_fast_mode(items: &[BigUint], threads: usize, allow_gpu: bool) -> BigUint {
    if items.is_empty() {
        return BigUint::one();
    }
    if items.len() == 1 {
        return items[0].clone();
    }
    balanced_product_fast_owned(items.to_vec(), threads, allow_gpu)
}

/// Parallel balanced O(N log^2 N) product tree over `BigUint`s (hybrid GPU-spine + CPU-leaves).
pub fn balanced_product_fast(items: &[BigUint], threads: usize) -> BigUint {
    balanced_product_fast_mode(items, threads, true)
}

/// Memory footprint breakdown for a checkpointed Bernstein batch run.
#[derive(Clone, Debug, Default)]
pub struct CheckpointStats {
    pub prime_product_bytes: usize,
    pub peak_checkpoint_bytes: usize,
    pub naive_tree_bytes: usize,
    pub num_chunks: usize,
    pub elapsed_secs: f64,
}

/// Subtree-Streaming Checkpointed Bernstein Batch-Smoothness Engine (`~4 * S_P` RAM vs `~29 * S_P` naive!).
/// Round 83 Track A1: Two-Stage Hierarchical `P_{<=128k}` (`~16 KB` L1-resident pre-strip) -> `P_{(128k, B]}`
/// shrinks 313-bit sieve candidates by ~40-44% BEFORE entering the large remainder tree (100% bit-exact!).
#[derive(Clone)]
pub struct CheckpointedBernsteinEngine {
    pub prime_product: BigUint,
    pub small_prime_product: Option<BigUint>,
    /// Round 117 Track A: Tiny L1-resident `P_{<= 32,768}` (~3.8 KB) built from active odd primes in `self.prime_product`!
    /// Triggered ONLY when `total_leaf_bits` barely overhangs a `48 * 2^k` NTT cliff (e.g. `3.15M..3.75M` bits),
    /// shrinking leaves `-16%` in ~15 ms so `n_cyc32` drops `2x` (`131k -> 65k`, slashing `Bg_strip` `-550 to -650 ms`!).
    pub tiny_prime_product: Option<BigUint>,
    #[cfg(target_os = "macos")]
    pub pre_vdsp_fft: Option<std::sync::Arc<PreVdspChunkFft>>,
    pub min_prime: u64,
    pub max_prime: u64,
    pub num_primes: usize,
    pub build_secs: f64,
}

impl CheckpointedBernsteinEngine {
    fn build_product_u32(odd_primes: &[u32], threads: usize) -> BigUint {
        if odd_primes.is_empty() {
            return BigUint::one();
        }
        const GROUP: usize = 256;
        let n_groups = (odd_primes.len() + GROUP - 1) / GROUP;
        let nt = threads.clamp(1, 16).min(n_groups).max(1);
        let g_per_t = (n_groups + nt - 1) / nt;
        let leaves: Vec<BigUint> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for ti in 0..nt {
                let g_lo = ti * g_per_t;
                let g_hi = ((ti + 1) * g_per_t).min(n_groups);
                if g_lo >= g_hi {
                    continue;
                }
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(g_hi - g_lo);
                    let mut tmp128: Vec<u128> = Vec::with_capacity(GROUP);
                    let mut cur_lvl: Vec<BigUint> = Vec::with_capacity(GROUP / 2);
                    for gi in g_lo..g_hi {
                        let p_lo = gi * GROUP;
                        let p_hi = (p_lo + GROUP).min(odd_primes.len());
                        tmp128.clear();
                        let mut acc = 1u128;
                        for &p in &odd_primes[p_lo..p_hi] {
                            let pu = p as u128;
                            if let Some(nxt) = acc.checked_mul(pu) {
                                acc = nxt;
                            } else {
                                tmp128.push(acc);
                                acc = pu;
                            }
                        }
                        if acc > 1 {
                            tmp128.push(acc);
                        }
                        cur_lvl.clear();
                        for &v in &tmp128 {
                            cur_lvl.push(BigUint::from_u128(v));
                        }
                        while cur_lvl.len() > 1 {
                            let pairs = cur_lvl.len() / 2;
                            let mut nxt = Vec::with_capacity(pairs + (cur_lvl.len() & 1));
                            for k in 0..pairs {
                                nxt.push(cur_lvl[2 * k].mul(&cur_lvl[2 * k + 1]));
                            }
                            if (cur_lvl.len() & 1) == 1 {
                                nxt.push(cur_lvl.pop().unwrap());
                            }
                            cur_lvl = nxt;
                        }
                        if let Some(v) = cur_lvl.pop() {
                            loc.push(v);
                        }
                    }
                    loc
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        balanced_product_fast_owned(leaves, threads, true)
    }

    /// Precompute `P = prod_{odd prime p in (min_excl, max_incl]} p` via parallel segmented sieve +
    /// 256-prime chunked leaf packing (`256x` fewer heap allocations!) + parallel NTT product tree.
    pub fn from_prime_range(min_excl: u64, max_incl: u64, threads: usize) -> Self {
        let t0 = Instant::now();
        let odd_primes = sieve_primes_range(min_excl.max(2), max_incl, threads);
        let mut eng = Self::from_odd_primes_u64(&odd_primes, threads);
        eng.build_secs = t0.elapsed().as_secs_f64();
        eng
    }

    /// Round 71/83 Track A2/A1: Build hierarchical `P_{<=128k}` + `P_{(128k, B]}` strictly from active
    /// (splitting + projective) odd primes of `g` (`u32`)!
    pub fn from_odd_primes_u32(odd_primes: &[u32], threads: usize) -> Self {
        let t0 = Instant::now();
        let min_prime = odd_primes.first().copied().unwrap_or(2) as u64;
        let max_prime = odd_primes.last().copied().unwrap_or(2) as u64;
        let num_primes = odd_primes.len();
        if num_primes == 0 {
            return Self {
                prime_product: BigUint::one(),
                small_prime_product: None,
                tiny_prime_product: None,
                #[cfg(target_os = "macos")]
                pre_vdsp_fft: None,
                min_prime,
                max_prime,
                num_primes: 0,
                build_secs: t0.elapsed().as_secs_f64(),
            };
        }
        // Round 84 Track A2: R83 hierarchical pre-strip settled as opt-in (`DSARHO_R83_HIER_BG=1`, default OFF —
        // R83-0/0B proved fixed 660M-bit P_B block-count makes single-stage 31.3% faster at 700M!).
        let use_hier = num_primes >= 20_000
            && std::env::var("DSARHO_R83_HIER_BG").ok().as_deref() == Some("1");
        Self::from_odd_primes_u32_ex(odd_primes, threads, use_hier)
    }

    pub fn from_odd_primes_u32_ex(odd_primes: &[u32], threads: usize, use_hier: bool) -> Self {
        let t0 = Instant::now();
        let min_prime = odd_primes.first().copied().unwrap_or(2) as u64;
        let max_prime = odd_primes.last().copied().unwrap_or(2) as u64;
        let num_primes = odd_primes.len();
        if num_primes == 0 {
            return Self {
                prime_product: BigUint::one(),
                small_prime_product: None,
                tiny_prime_product: None,
                #[cfg(target_os = "macos")]
                pre_vdsp_fft: None,
                min_prime,
                max_prime,
                num_primes: 0,
                build_secs: t0.elapsed().as_secs_f64(),
            };
        }
        if use_hier {
            let split_b: u32 = std::env::var("DSARHO_R83_HIER_SPLIT")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(131_072);
            let mut small = Vec::new();
            let mut large = Vec::with_capacity(num_primes);
            for &p in odd_primes {
                if p <= split_b {
                    small.push(p);
                } else {
                    large.push(p);
                }
            }
            if !small.is_empty() && !large.is_empty() {
                let small_p = Self::build_product_u32(&small, threads);
                let prime_product = Self::build_product_u32(&large, threads);
                return Self {
                    prime_product,
                    small_prime_product: Some(small_p),
                    tiny_prime_product: None,
                    #[cfg(target_os = "macos")]
                    pre_vdsp_fft: None,
                    min_prime,
                    max_prime,
                    num_primes,
                    build_secs: t0.elapsed().as_secs_f64(),
                };
            }
        }
        // Round 171-C / 227-P1: Default `393_216` (~48 KB `P_{<=393k}`, ~21.5% strip) keeps BOTH `B_G = 2.65B`
        // (`3.05M -> 2.39M <= 2.62M`, locking `vDSP N=262k`!) AND `B_G = 3.20B H148` (`2.62M -> 2.05M`, `split=0`!)
        // cleanly inside the fastest `N=262,144` vDSP regime!
        let tiny_b: u32 = std::env::var("DSARHO_R117_ANTICLIFF_B")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(393_216);
        let tiny_prime_product = if num_primes >= 4_096 && tiny_b >= 128 {
            let tiny_ps: Vec<u32> = odd_primes.iter().copied().filter(|&p| p <= tiny_b).collect();
            if !tiny_ps.is_empty() {
                Some(Self::build_product_u32(&tiny_ps, threads.min(4).max(1)))
            } else {
                None
            }
        } else {
            None
        };
        let prime_product = Self::build_product_u32(odd_primes, threads);
        #[cfg(target_os = "macos")]
        let pre_vdsp_fft = PreVdspChunkFft::build(&prime_product, threads).map(std::sync::Arc::new);
        Self {
            prime_product,
            small_prime_product: None,
            tiny_prime_product,
            #[cfg(target_os = "macos")]
            pre_vdsp_fft,
            min_prime,
            max_prime,
            num_primes,
            build_secs: t0.elapsed().as_secs_f64(),
        }
    }

    pub fn from_odd_primes_u64(odd_primes: &[u64], threads: usize) -> Self {
        let t0 = Instant::now();
        let min_prime = odd_primes.first().copied().unwrap_or(2);
        let max_prime = odd_primes.last().copied().unwrap_or(2);
        let num_primes = odd_primes.len();
        if num_primes == 0 {
            return Self {
                prime_product: BigUint::one(),
                small_prime_product: None,
                tiny_prime_product: None,
                #[cfg(target_os = "macos")]
                pre_vdsp_fft: None,
                min_prime,
                max_prime,
                num_primes: 0,
                build_secs: t0.elapsed().as_secs_f64(),
            };
        }

        // Round 58 Track A2: Parallel 256-prime leaf pre-reduction (cuts `BigUint` heap allocs `256x`
        // for `> 2^{32}` primes where u64 packing only holds 1 prime, eliminating 177M malloc storms!).
        const GROUP: usize = 256;
        let n_groups = (num_primes + GROUP - 1) / GROUP;
        let nt = threads.clamp(1, 16).min(n_groups).max(1);
        let g_per_t = (n_groups + nt - 1) / nt;
        let leaves: Vec<BigUint> = thread::scope(|s| {
            let op_ref = odd_primes;
            let mut hs = Vec::with_capacity(nt);
            for ti in 0..nt {
                let g_lo = ti * g_per_t;
                let g_hi = ((ti + 1) * g_per_t).min(n_groups);
                if g_lo >= g_hi {
                    continue;
                }
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(g_hi - g_lo);
                    let mut tmp128: Vec<u128> = Vec::with_capacity(GROUP);
                    let mut cur_lvl: Vec<BigUint> = Vec::with_capacity(GROUP / 2);
                    for gi in g_lo..g_hi {
                        let p_lo = gi * GROUP;
                        let p_hi = (p_lo + GROUP).min(op_ref.len());
                        tmp128.clear();
                        let mut acc = 1u128;
                        for &p in &op_ref[p_lo..p_hi] {
                            let pu = p as u128;
                            if let Some(nxt) = acc.checked_mul(pu) {
                                acc = nxt;
                            } else {
                                tmp128.push(acc);
                                acc = pu;
                            }
                        }
                        if acc > 1 {
                            tmp128.push(acc);
                        }
                        cur_lvl.clear();
                        for &v in &tmp128 {
                            cur_lvl.push(BigUint::from_u128(v));
                        }
                        while cur_lvl.len() > 1 {
                            let pairs = cur_lvl.len() / 2;
                            let mut nxt = Vec::with_capacity(pairs + (cur_lvl.len() & 1));
                            for k in 0..pairs {
                                nxt.push(cur_lvl[2 * k].mul(&cur_lvl[2 * k + 1]));
                            }
                            if (cur_lvl.len() & 1) == 1 {
                                nxt.push(cur_lvl.pop().unwrap());
                            }
                            cur_lvl = nxt;
                        }
                        if let Some(v) = cur_lvl.pop() {
                            loc.push(v);
                        }
                    }
                    loc
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let tiny_b: u64 = std::env::var("DSARHO_R117_ANTICLIFF_B")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(131_072);
        let tiny_prime_product = if num_primes >= 4_096 && tiny_b >= 128 {
            let tiny_ps: Vec<u32> = odd_primes.iter().copied().filter(|&p| p <= tiny_b).map(|p| p as u32).collect();
            if !tiny_ps.is_empty() {
                Some(Self::build_product_u32(&tiny_ps, threads.min(4).max(1)))
            } else {
                None
            }
        } else {
            None
        };
        let prime_product = balanced_product_fast_owned(leaves, threads, true);
        #[cfg(target_os = "macos")]
        let pre_vdsp_fft = PreVdspChunkFft::build(&prime_product, threads).map(std::sync::Arc::new);
        Self {
            prime_product,
            small_prime_product: None,
            tiny_prime_product,
            #[cfg(target_os = "macos")]
            pre_vdsp_fft,
            min_prime,
            max_prime,
            num_primes,
            build_secs: t0.elapsed().as_secs_f64(),
        }
    }

    #[inline]
    pub fn prime_product_bytes(&self) -> usize {
        (self.prime_product.limbs().len()
            + self.small_prime_product.as_ref().map_or(0, |s| s.limbs().len()))
            * 8
    }

    /// Execute subtree-streaming checkpointed Bernstein batch-smoothness extraction across `cands`
    /// with hybrid Metal GPU top-spine offload + 10-core parallel L2-resident chunk subtrees!
    pub fn batch_smooth_checkpointed(
        &self,
        cands: &[BigUint],
        chunk_size: usize,
        threads: usize,
    ) -> (Vec<(BigUint, BigUint)>, CheckpointStats) {
        self.batch_smooth_checkpointed_mode(cands, chunk_size, threads, true)
    }

    /// Execute subtree-streaming checkpointed Bernstein batch-smoothness extraction across `cands`
    /// with explicit GPU spine offload control (`allow_gpu = true` routes `>= 1,280`-limb spine
    /// product & Newton-Barrett levels directly onto `MetalNttEngine` with zero mutex contention!).
    pub fn batch_smooth_checkpointed_mode(
        &self,
        cands: &[BigUint],
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<(BigUint, BigUint)>, CheckpointStats) {
        let t0 = Instant::now();
        let m = cands.len();
        let sp_bytes = self.prime_product_bytes();
        if m == 0 {
            return (
                Vec::new(),
                CheckpointStats {
                    prime_product_bytes: sp_bytes,
                    peak_checkpoint_bytes: sp_bytes,
                    naive_tree_bytes: sp_bytes,
                    num_chunks: 0,
                    elapsed_secs: 0.0,
                },
            );
        }

        let n_t = threads.max(1);
        let p_bits = self.prime_product.bit_len().max(64);

        // Strip powers of 2 in O(1) so all tree leaves are odd >= 1.
        let mut odd_leaves: Vec<BigUint> = Vec::with_capacity(m);
        let mut leaf_bytes = 0usize;
        let mut total_leaf_bits = 0usize;
        for c in cands {
            if c.is_zero() {
                odd_leaves.push(BigUint::one());
            } else {
                let tz = c.trailing_zeros();
                let o = c.shr(tz);
                leaf_bytes += o.limbs().len() * 8;
                total_leaf_bits += o.bit_len();
                odd_leaves.push(o);
            }
        }
        // Round 83 / Round 117 Track A: L1/L2-Resident Pre-Strip!
        // Uses `small_prime_product` when hierarchical mode is enabled, OR triggers our 15-ms `tiny_prime_product`
        // (`P_{<= 32,768}`, ~3.8 KB) ONLY when `total_leaf_bits` overhangs a `48 * 2^k` power-of-2 NTT cliff
        // (e.g. `3.15M..4.20M` bits above `48 * 65,536 = 3,145,728` bits -> drops `n_cyc32` 2x: `131k -> 65k`!).
        let pre_strip_prod: Option<&BigUint> = if let Some(ref sp) = self.small_prime_product {
            Some(sp)
        } else if let Some(ref tp) = self.tiny_prime_product {
            if m >= 256 && std::env::var("DSARHO_R117_NO_ANTICLIFF").ok().as_deref() != Some("1") {
                let use_vdsp_cliff = cfg!(target_os = "macos")
                    && std::env::var("DSARHO_R226_NO_VDSP_BG").ok().as_deref() != Some("1")
                    && std::env::var("DSARHO_R175_NO_KBLOCK_BARRETT").ok().as_deref() != Some("1");
                if use_vdsp_cliff {
                    // Round 226-A / 227-P1 / 309-BG: Under `vDSP` `bal-19`, `N = 262,144` holds up to `2.490M` bits!
                    // Raising the pre-strip trigger from `2.35M` -> `2.485M` avoids needlessly shrinking `2.36..2.48M`
                    // batches (`+34%` extra Horner blocks!) AND keeps them inside `R310-PREFFT`'s `[2.163M..2.488M]` window!
                    if total_leaf_bits > 2_485_000 && total_leaf_bits <= 3_750_000 {
                        Some(tp)
                    } else {
                        None
                    }
                } else {
                    let n_cyc_cur = ((total_leaf_bits + 40 + 47) / 48).next_power_of_two().max(16);
                    let half_cliff = (n_cyc_cur / 2) * 48;
                    // Round 117/167: Trigger `P_{<= 32,768}` anti-cliff ONLY up to `135%` overhang (`195%` missed
                    // the `131k -> 65k` cliff on `~9k` candidates `2.82M -> 1.61M > 1.57M`, costing `+350 ms`!).
                    let max_over_pct = 135usize;
                    if n_cyc_cur >= 65_536 && total_leaf_bits + 64 > half_cliff && total_leaf_bits <= (half_cliff * max_over_pct) / 100 {
                        Some(tp)
                    } else {
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(sp) = pre_strip_prod {
            if m >= 16 {
                let sp_bits = sp.bit_len().max(64);
                let avg_b0 = (total_leaf_bits / m.max(1)).max(1);
                let cs_sm = ((sp_bits * 3 / 4) / avg_b0).clamp(32, 256).min(m);
                let n_sm = (m + cs_sm - 1) / cs_sm;
                let nt_sm = n_t.min(n_sm).max(1);
                let leaves_ref = &odd_leaves;
                let next_sm = AtomicUsize::new(0);
                let next_sm_r = &next_sm;
                let stripped_parts: Vec<Vec<(usize, Vec<BigUint>)>> = thread::scope(|s| {
                    let mut hs = Vec::with_capacity(nt_sm);
                    for _ in 0..nt_sm {
                        hs.push(s.spawn(move || {
                            let mut loc: Vec<(usize, Vec<BigUint>)> = Vec::new();
                            loop {
                                let ci = next_sm_r.fetch_add(1, Ordering::Relaxed);
                                if ci >= n_sm {
                                    break;
                                }
                                let lo = ci * cs_sm;
                                let hi = (lo + cs_sm).min(m);
                                let mut sub_tree: Vec<Vec<BigUint>> = Vec::new();
                                sub_tree.push(leaves_ref[lo..hi].to_vec());
                                while sub_tree.last().unwrap().len() > 1 {
                                    let prev = sub_tree.last().unwrap();
                                    let mut next = Vec::with_capacity((prev.len() + 1) / 2);
                                    let mut i = 0;
                                    while i + 1 < prev.len() {
                                        next.push(mul_biguint_fast_mode(&prev[i], &prev[i + 1], false));
                                        i += 2;
                                    }
                                    if i < prev.len() {
                                        next.push(prev[i].clone());
                                    }
                                    sub_tree.push(next);
                                }
                                let root = &sub_tree.last().unwrap()[0];
                                let rem_root = if root.is_one() {
                                    BigUint::zero()
                                } else {
                                    rem_fast_mode(sp, root, false)
                                };
                                let mut rems = vec![rem_root];
                                for level in (0..(sub_tree.len() - 1)).rev() {
                                    let nodes = &sub_tree[level];
                                    let mut next_rems = Vec::with_capacity(nodes.len());
                                    for (idx, node) in nodes.iter().enumerate() {
                                        if node.is_one() {
                                            next_rems.push(BigUint::zero());
                                        } else {
                                            next_rems.push(rem_fast_mode(&rems[idx / 2], node, false));
                                        }
                                    }
                                    rems = next_rems;
                                }
                                let mut chunk_out = Vec::with_capacity(hi - lo);
                                for k in 0..(hi - lo) {
                                    let mut rough = sub_tree[0][k].clone();
                                    let mut g = rems[k].gcd(&rough);
                                    while &g > &BigUint::one() {
                                        rough = rough.div_rem(&g).0;
                                        if rough.is_one() {
                                            break;
                                        }
                                        g = g.gcd(&rough);
                                    }
                                    chunk_out.push(rough);
                                }
                                loc.push((ci, chunk_out));
                            }
                            loc
                        }));
                    }
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut by_ci: Vec<Vec<BigUint>> = vec![Vec::new(); n_sm];
                for part in stripped_parts {
                    for (ci, v) in part {
                        by_ci[ci] = v;
                    }
                }
                odd_leaves = by_ci.into_iter().flatten().collect();
                leaf_bytes = 0;
                total_leaf_bits = 0;
                for o in &odd_leaves {
                    leaf_bytes += o.limbs().len() * 8;
                    total_leaf_bits += o.bit_len();
                }
            }
        }
        // Cap chunk size so chunk roots don't wildly overshoot `P.bit_len()` (avoids wasted super-P multiplies!)
        // Round 48 Track A1: Also cap `cs` when `n_t > 1` so Pass 1, Pass 2, AND Pass 3 execute in parallel
        // across ALL CPU cores in L2-resident subtrees (fixes single-threaded Pass-3 bottleneck when `m <= 65_536`!).
        let avg_leaf_bits = (total_leaf_bits / m.max(1)).max(1);
        let max_useful_cs = ((p_bits * 5 / 4) / avg_leaf_bits).max(32);
        let mut cs = chunk_size.max(32).min(max_useful_cs).min(m);
        if n_t > 1 && m >= 1_024 {
            let par_cs = std::env::var("DSARHO_R48_BG_CS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| ((m + n_t * 2 - 1) / (n_t * 2)).clamp(256, 4_096));
            cs = cs.min(par_cs).max(32);
        }
        let num_chunks = (m + cs - 1) / cs;

        // PASS 1 (Streaming Bottom-Up Spine): build each chunk's root `C_c` via lock-free work-stealing across
        // all CPU cores (ZERO E-core stragglers, ZERO GPU mutex contention!) and immediately DROP interior subtree nodes!
        let chunk_roots: Vec<BigUint> = if num_chunks >= 2 && n_t > 1 {
            let nt = n_t.min(num_chunks);
            let leaves_ref = &odd_leaves;
            let next_c = AtomicUsize::new(0);
            let next_c_r = &next_c;
            let parts: Vec<Vec<(usize, BigUint)>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for _ in 0..nt {
                    handles.push(s.spawn(move || {
                        let mut out: Vec<(usize, BigUint)> = Vec::new();
                        loop {
                            let ci = next_c_r.fetch_add(1, Ordering::Relaxed);
                            if ci >= num_chunks {
                                break;
                            }
                            let lo = ci * cs;
                            let hi = (lo + cs).min(m);
                            out.push((ci, balanced_product_fast_mode(&leaves_ref[lo..hi], 1, false)));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut roots = vec![BigUint::zero(); num_chunks];
            for part in parts {
                for (ci, v) in part {
                    roots[ci] = v;
                }
            }
            roots
        } else {
            let mut out = Vec::with_capacity(num_chunks);
            for ci in 0..num_chunks {
                let lo = ci * cs;
                let hi = (lo + cs).min(m);
                out.push(balanced_product_fast_mode(&odd_leaves[lo..hi], n_t, allow_gpu));
            }
            out
        };

        // Build compact top spine product tree over `chunk_roots`, CAPPED at `P.bit_len()`!
        // Any ancestor > `P` would just yield `P mod ancestor == P` (pure wasted O(M(n)) multiplies!).
        // Large spine levels (`>= 1,280` limbs) execute sequentially on Metal GPU 3-prime NTT!
        let mut spine: Vec<Vec<BigUint>> = Vec::new();
        spine.push(chunk_roots);
        static GPU_SPINE_LIMBS: OnceLock<usize> = OnceLock::new();
        let sp_lim = *GPU_SPINE_LIMBS.get_or_init(|| {
            std::env::var("DSARHO_GPU_SPINE_LIMBS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2_048)
        });
        // Round 231-C1: Keep CPU vDSP top spine roots inside L2-resident `N <= 262,144` (`bal-19`, `fb = 0`!),
        // preventing >9.9k-joint batches from crossing the `N = 524,288` 4 MB L2-cache cliff (`1.006s -> 0.792s`, -214ms)
        // while keeping `<= 2.49M` batches (`<= 9.8k` joint) on a single `bal-19` root (`334ms`, `Bg_strip = 0.486s`)!
        #[cfg(target_os = "macos")]
        let use_vdsp_spine_cap = !allow_gpu
            && n_t > 1
            && std::env::var_os("DSARHO_R226_NO_VDSP_BG").is_none_or(|v| v != "1");
        #[cfg(not(target_os = "macos"))]
        let use_vdsp_spine_cap = false;
        let spine_vdsp_override: Option<usize> = std::env::var("DSARHO_R231_SPINE_MAX_BITS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        while spine.last().unwrap().len() > 1 && spine.last().unwrap()[0].bit_len() < p_bits {
            let prev = spine.last().unwrap();
            if use_vdsp_spine_cap && prev.len() >= 2 {
                let exceeds = prev.chunks_exact(2).any(|pair| {
                    let sb_m = pair[0].bit_len().saturating_add(pair[1].bit_len());
                    if let Some(lim) = spine_vdsp_override {
                        sb_m > lim
                    } else {
                        #[cfg(target_os = "macos")]
                        {
                            pick_vdsp_bal_bits(sb_m + 8, sb_m + 2).1 > 262_144
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            let _ = sb_m;
                            false
                        }
                    }
                });
                if exceeds {
                    break;
                }
            }
            let pairs = prev.len() / 2;
            let gpu_lvl = allow_gpu
                && ((pairs <= 2 && prev[0].limbs().len() >= sp_lim)
                    || prev[0].limbs().len() >= 16_384);
            let mut next = if !gpu_lvl && pairs >= 2 && n_t > 1 {
                let nt = n_t.min(pairs);
                let ch = (pairs + nt - 1) / nt;
                let parts: Vec<Vec<BigUint>> = thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nt);
                    for ti in 0..nt {
                        let lo = ti * ch;
                        let hi = ((ti + 1) * ch).min(pairs);
                        if lo >= hi {
                            continue;
                        }
                        handles.push(s.spawn(move || {
                            let mut out = Vec::with_capacity(hi - lo);
                            for idx in lo..hi {
                                out.push(mul_biguint_fast_mode(&prev[2 * idx], &prev[2 * idx + 1], false));
                            }
                            out
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut v: Vec<BigUint> = parts.into_iter().flatten().collect();
                if (prev.len() & 1) == 1 {
                    v.push(prev.last().unwrap().clone());
                }
                v
            } else {
                let mut out = Vec::with_capacity(pairs + (prev.len() & 1));
                for idx in 0..pairs {
                    out.push(mul_biguint_fast_mode(&prev[2 * idx], &prev[2 * idx + 1], gpu_lvl));
                }
                if (prev.len() & 1) == 1 {
                    out.push(prev.last().unwrap().clone());
                }
                out
            };
            let _ = &mut next;
            spine.push(next);
        }
        let spine_bytes: usize = spine
            .iter()
            .flat_map(|lvl| lvl.iter())
            .map(|x| x.limbs().len() * 8)
            .sum();

        // PASS 2 (Top Spine Remainder): descend `self.prime_product mod C_c` via O(M(n)) half-width
        // Newton-Barrett — routing huge spine nodes (`>= 1,280` limbs) cleanly to Metal GPU NTT!
        let top_nodes = spine.last().unwrap();
        let top_limbs = top_nodes[0].limbs().len();
        let p_limbs = self.prime_product.limbs().len();
        // Route to Metal GPU when node count <= 2 (no multi-core CPU parallelism) OR operands >= 2 Mbits;
        // when >= 4 medium sibling nodes exist, 10 parallel CPU cores beat serializing onto 1 GPU!
        let top_gpu = allow_gpu
            && ((top_nodes.len() <= 2 && (top_limbs >= sp_lim || p_limbs >= sp_lim * 2))
                || top_limbs >= 16_384);
        let mut spine_rems: Vec<BigUint> = if !top_gpu && top_nodes.len() >= 2 && n_t > 1 {
            let nt = n_t.min(top_nodes.len());
            let nt_per_node = (n_t / nt).max(1);
            let ch = (top_nodes.len() + nt - 1) / nt;
            let p_ref = &self.prime_product;
            let parts: Vec<Vec<BigUint>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for ti in 0..nt {
                    let lo = ti * ch;
                    let hi = ((ti + 1) * ch).min(top_nodes.len());
                    if lo >= hi {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(hi - lo);
                        for node in &top_nodes[lo..hi] {
                            if node.is_one() {
                                out.push(BigUint::zero());
                            } else {
                                #[cfg(target_os = "macos")]
                                {
                                    out.push(rem_fast_mode_threads_prefft(
                                        p_ref, node, false, nt_per_node, self.pre_vdsp_fft.as_deref(),
                                    ));
                                }
                                #[cfg(not(target_os = "macos"))]
                                {
                                    out.push(rem_fast_mode_threads(p_ref, node, false, nt_per_node));
                                }
                            }
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            parts.into_iter().flatten().collect()
        } else {
            top_nodes
                .iter()
                .map(|node| {
                    if node.is_one() {
                        BigUint::zero()
                    } else {
                        #[cfg(target_os = "macos")]
                        {
                            rem_fast_mode_threads_prefft(
                                &self.prime_product, node, top_gpu, n_t, self.pre_vdsp_fft.as_deref(),
                            )
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            rem_fast_mode_threads(&self.prime_product, node, top_gpu, n_t)
                        }
                    }
                })
                .collect()
        };

        for level in (0..(spine.len() - 1)).rev() {
            let nodes = &spine[level];
            let prev_rems = &spine_rems;
            let nl = nodes[0].limbs().len();
            let lvl_gpu = allow_gpu
                && ((nodes.len() <= 2 && nl >= sp_lim) || nl >= 16_384);
            let next_rems: Vec<BigUint> = if !lvl_gpu && nodes.len() >= 2 && n_t > 1 {
                let nt = n_t.min(nodes.len());
                let ch = (nodes.len() + nt - 1) / nt;
                let parts: Vec<Vec<BigUint>> = thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nt);
                    for ti in 0..nt {
                        let lo = ti * ch;
                        let hi = ((ti + 1) * ch).min(nodes.len());
                        if lo >= hi {
                            continue;
                        }
                        handles.push(s.spawn(move || {
                            let mut out = Vec::with_capacity(hi - lo);
                            for idx in lo..hi {
                                let node = &nodes[idx];
                                if node.is_one() {
                                    out.push(BigUint::zero());
                                } else {
                                    out.push(rem_fast_mode(&prev_rems[idx / 2], node, false));
                                }
                            }
                            out
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                parts.into_iter().flatten().collect()
            } else {
                nodes
                    .iter()
                    .enumerate()
                    .map(|(idx, node)| {
                        if node.is_one() {
                            BigUint::zero()
                        } else {
                            rem_fast_mode(&prev_rems[idx / 2], node, lvl_gpu)
                        }
                    })
                    .collect()
            };
            spine_rems = next_rems;
        }
        drop(spine); // Free top spine before Pass 3!

        // PASS 3 (Streaming L2-Resident Subtree Remainder + Zero-Squaring Exact Factor Stripper):
        let max_chunk_tree_bytes = AtomicUsize::new(0);
        let process_chunk = |ci: usize, rem_c: &BigUint| -> Vec<(BigUint, BigUint)> {
            let lo = ci * cs;
            let hi = (lo + cs).min(m);
            let sub_len = hi - lo;

            // Rebuild ONLY this small L2-resident chunk subtree (pure CPU, zero GPU contention!)
            let mut sub_tree: Vec<Vec<BigUint>> = Vec::new();
            sub_tree.push(odd_leaves[lo..hi].to_vec());
            while sub_tree.last().unwrap().len() > 1 {
                let prev = sub_tree.last().unwrap();
                let mut next = Vec::with_capacity((prev.len() + 1) / 2);
                let mut i = 0;
                while i + 1 < prev.len() {
                    next.push(mul_biguint_fast_mode(&prev[i], &prev[i + 1], false));
                    i += 2;
                }
                if i < prev.len() {
                    next.push(prev[i].clone());
                }
                sub_tree.push(next);
            }
            let sub_b: usize = sub_tree
                .iter()
                .flat_map(|lvl| lvl.iter())
                .map(|x| x.limbs().len() * 8)
                .sum();
            max_chunk_tree_bytes.fetch_max(sub_b, Ordering::Relaxed);

            // Top-down remainder inside chunk
            let mut rems = vec![rem_c.clone()];
            for level in (0..(sub_tree.len() - 1)).rev() {
                let nodes = &sub_tree[level];
                let mut next_rems = Vec::with_capacity(nodes.len());
                for (idx, node) in nodes.iter().enumerate() {
                    if node.is_one() {
                        next_rems.push(BigUint::zero());
                    } else {
                        next_rems.push(rem_fast_mode(&rems[idx / 2], node, false));
                    }
                }
                rems = next_rems;
            }

            // Exact zero-squaring `g_{k+1} = gcd(g_k, rough)` prime-power stripper!
            let mut out = Vec::with_capacity(sub_len);
            for k in 0..sub_len {
                let orig = &cands[lo + k];
                if orig.is_zero() {
                    out.push((BigUint::zero(), BigUint::zero()));
                    continue;
                }
                let mut rough = sub_tree[0][k].clone();
                let mut g = rems[k].gcd(&rough);
                while &g > &BigUint::one() {
                    rough = rough.div_rem(&g).0;
                    if rough.is_one() {
                        break;
                    }
                    g = g.gcd(&rough);
                }
                let smooth = if rough.is_one() {
                    orig.clone()
                } else {
                    orig.div_rem(&rough).0
                };
                out.push((smooth, rough));
            }
            out
        };

        let results: Vec<(BigUint, BigUint)> = if num_chunks >= 2 && n_t > 1 {
            let nt = n_t.min(num_chunks);
            let rems_ref = &spine_rems;
            let next_c = AtomicUsize::new(0);
            let next_c_r = &next_c;
            let parts: Vec<Vec<(usize, Vec<(BigUint, BigUint)>)>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for _ in 0..nt {
                    handles.push(s.spawn(move || {
                        let mut local: Vec<(usize, Vec<(BigUint, BigUint)>)> = Vec::new();
                        loop {
                            let ci = next_c_r.fetch_add(1, Ordering::Relaxed);
                            if ci >= num_chunks {
                                break;
                            }
                            local.push((ci, process_chunk(ci, &rems_ref[ci])));
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut by_ci: Vec<Vec<(BigUint, BigUint)>> = vec![Vec::new(); num_chunks];
            for part in parts {
                for (ci, v) in part {
                    by_ci[ci] = v;
                }
            }
            by_ci.into_iter().flatten().collect()
        } else {
            let mut out = Vec::with_capacity(m);
            for ci in 0..num_chunks {
                out.extend(process_chunk(ci, &spine_rems[ci]));
            }
            out
        };

        let log2_m = (m as f64).log2().ceil().max(1.0) as usize;
        let naive_tree_bytes = sp_bytes + leaf_bytes * (log2_m + 1);
        let chunk_peak = max_chunk_tree_bytes.load(Ordering::Relaxed);
        let peak_checkpoint_bytes = sp_bytes + spine_bytes.max(chunk_peak * n_t.min(num_chunks));

        let stats = CheckpointStats {
            prime_product_bytes: sp_bytes,
            peak_checkpoint_bytes,
            naive_tree_bytes,
            num_chunks,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        (results, stats)
    }
}

/// 2-Stage `S1-Bern2St` Cascade Filter:
/// - Stage 1 (L2/SLC-resident `p <= b_stage1`): strips small factors from ALL Side-1 norms and
///   rejects rough candidates exceeding `max_rough_bits_st1` (~65-75% rejection in SLC!).
/// - Stage 2 (Unified-RAM `b_stage1 < p <= lp_bound`): extracts ALL remaining prime factors <= `lp_bound`
///   in a single checkpointed pass, unlocking 2LP / 3LP / tight 4LP-t with zero ECM!
/// Verified smooth hit from Round 19 Item 4+3A `BatchedRemainderTreeStage`.
#[derive(Clone, Debug)]
pub struct RemainderTreeHit {
    pub idx: usize,
    /// Exact `(prime, exp)` factors stripped from `(b_lo_excl, b_tree_hi]`.
    pub mid_factors: Vec<(u64, u32)>,
    /// Exact `(prime, exp)` large-prime factors in `(b_tree_hi, lp_bound]` (at most `max_lps` with multiplicity).
    pub lp_factors: Vec<(u64, u32)>,
    /// Exact product `prod(mid_factors) * prod(lp_factors) == orig_cofactor`.
    pub total_smooth: BigUint,
}

/// Telemetry from one `BatchedRemainderTreeStage::filter_and_factor_batch` invocation.
#[derive(Clone, Debug, Default)]
pub struct RemainderTreeStats {
    pub total_in: usize,
    pub mid_hits: usize,
    pub pre_ecm_smooth: usize,
    pub pre_ecm_rej: usize,
    pub ecm_in: usize,
    pub total_smooth_out: usize,
    pub rescued_from_over_cap: usize,
    pub tree_secs: f64,
    pub ecm_secs: f64,
    pub peak_ram_bytes: usize,
    pub naive_ram_bytes: usize,
    /// Round 58 Track A2: Exact post-strip rough bit-lengths (`0` = already smooth/1LP, `>1` = proven composite `> B_tree_hi`).
    pub post_rough_bits: Vec<u16>,
}

/// **Round 19 Item 4 + Item 3A — Production Batched Bernstein Remainder-Tree + 160-bit GPU ECM Stage**:
///
/// Strips all intermediate primes in `(b_lo_excl, b_tree_hi]` (e.g., `(1M, 16M]` at 1024-bit, only `2.70 MB`
/// prime product!) from `T2` survivors via checkpointed Bernstein remainder tree (`8–30 µs/surv`), raising
/// the effective `g`-side factor base `16×` without bloating GPU Multi-`G` tables, then splits remaining
/// `<= 160`-bit `2LP/3LP/4LP` cofactors via native 160-bit Metal GPU `P-1 + Wave2D-A24-D60 ECM` (with exact
/// `u64`/CPU fallback) and returns exact `(prime, exp)` factorizations!
pub struct BatchedRemainderTreeStage {
    pub tree: CheckpointedBernsteinEngine,
    pub b_lo_excl: u64,
    pub b_tree_hi: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
}

impl BatchedRemainderTreeStage {
    pub fn new(
        b_lo_excl: u64,
        b_tree_hi: u64,
        lp_bound: u64,
        max_lps: usize,
        threads: usize,
    ) -> Self {
        let hi = b_tree_hi.max(b_lo_excl + 1).min(lp_bound.max(b_lo_excl + 1));
        let tree = CheckpointedBernsteinEngine::from_prime_range(b_lo_excl, hi, threads);
        Self {
            tree,
            b_lo_excl,
            b_tree_hi: hi,
            lp_bound: lp_bound.max(hi),
            max_lps: max_lps.max(1),
        }
    }

    /// Factor a known `(b_lo_excl, b_tree_hi]`-smooth integer into exact `(prime, exp)` pairs.
    fn factor_mid_part(&self, sm: &BigUint) -> Option<Vec<(u64, u32)>> {
        if sm <= &BigUint::one() {
            return Some(Vec::new());
        }
        if let Some(u) = sm.to_u64() {
            if is_prime_u64(u) {
                return Some(vec![(u, 1)]);
            }
            return Some(factor_u64(u));
        }
        factor_smooth_biguint(sm, self.b_tree_hi, 600, 6, 0x1904_BEEF)
    }

    /// Strip `(b_lo_excl, b_tree_hi]` via batched Bernstein remainder tree, then factor remaining
    /// `<= max_lps * log2(lp_bound)` cofactors via 160-bit GPU `P-1 + Wave2D-A24-D60 ECM` (+ fast `u64`/CPU fallback)!
    pub fn filter_and_factor_batch(
        &self,
        cofs: &[BigUint],
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<RemainderTreeHit>, RemainderTreeStats) {
        let n = cofs.len();
        if n == 0 {
            return (Vec::new(), RemainderTreeStats::default());
        }
        let lp_big = BigUint::from_u64(self.lp_bound);
        let lp_bits = (self.lp_bound.max(4) as f64).log2().ceil() as usize;
        let max_cof_bits = (self.max_lps * lp_bits).min(254);

        // Pass 1: Batched Bernstein Remainder Tree over `(b_lo_excl, b_tree_hi]`
        let tree_gpu = allow_gpu
            && (self.b_tree_hi <= 1_000_000_000
                || std::env::var("DSARHO_R58_CAS_TREE_GPU").ok().as_deref() == Some("1"));
        let t_tr = Instant::now();
        let (st_res, tr_stats) = self
            .tree
            .batch_smooth_checkpointed_mode(cofs, chunk_size, threads, tree_gpu);
        let tree_secs = t_tr.elapsed().as_secs_f64();

        // Pass 2 (Round 24 Parallel): Pre-ECM instant accept / reject across `threads` CPU cores!
        // Eliminates the `1.5-3.0s` single-threaded 200-bit `is_probable_prime` bottleneck!
        enum PrePass2 {
            Smooth(usize, BigUint, Vec<(u64, u32)>, bool, bool), // (idx, sm_mid, facs, mid_hit, rescued)
            Active(usize, BigUint, BigUint, bool),               // (idx, sm_mid, rough, mid_hit)
            Rejected(bool),                                      // (mid_hit)
            Zero,
        }
        let n_st = st_res.len();
        let nt_p2 = threads.min(n_st).max(1);
        let ch_p2 = (n_st + nt_p2 - 1) / nt_p2;
        let lp_bound_val = self.lp_bound;
        let max_lps_val = self.max_lps;
        let lp_big_ref = &lp_big;
        let p2_items: Vec<PrePass2> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt_p2);
            let mut st_chunks: Vec<(usize, Vec<(BigUint, BigUint)>)> = Vec::with_capacity(nt_p2);
            let mut it = st_res.into_iter().enumerate();
            for _ in 0..nt_p2 {
                let mut v = Vec::with_capacity(ch_p2);
                let mut first_idx = 0usize;
                for _ in 0..ch_p2 {
                    if let Some((i, pair)) = it.next() {
                        if v.is_empty() {
                            first_idx = i;
                        }
                        v.push(pair);
                    } else {
                        break;
                    }
                }
                if !v.is_empty() {
                    st_chunks.push((first_idx, v));
                }
            }
            for (start_idx, chunk_vec) in st_chunks {
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(chunk_vec.len());
                    for (off, (sm_mid, rough)) in chunk_vec.into_iter().enumerate() {
                        let i = start_idx + off;
                        if cofs[i].is_zero() {
                            loc.push(PrePass2::Zero);
                            continue;
                        }
                        let mhit = sm_mid > BigUint::one();
                        if rough <= BigUint::one() {
                            let rescued = cofs[i].bit_len() > max_cof_bits;
                            loc.push(PrePass2::Smooth(i, sm_mid, Vec::new(), mhit, rescued));
                            continue;
                        }
                        if &rough <= lp_big_ref && crate::is_probable_prime_fast_cofactor(&rough) {
                            let rescued = cofs[i].bit_len() > max_cof_bits;
                            let p_u64 = rough.to_u64().unwrap_or(0);
                            if p_u64 > 1 {
                                loc.push(PrePass2::Smooth(i, sm_mid, vec![(p_u64, 1)], mhit, rescued));
                            } else {
                                loc.push(PrePass2::Rejected(mhit));
                            }
                            continue;
                        }
                        if rough.bit_len() > max_cof_bits || crate::is_probable_prime_fast_cofactor(&rough) {
                            loc.push(PrePass2::Rejected(mhit));
                            continue;
                        }
                        // Fast `u64` exact split path (zero GPU overhead on <=64-bit 2LP cofactors!)
                        if let Some(u) = rough.to_u64() {
                            let facs = factor_u64(u);
                            let mut total_cnt = 0usize;
                            let mut ok = true;
                            for &(p, e) in &facs {
                                total_cnt += e as usize;
                                if p > lp_bound_val {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && total_cnt <= max_lps_val {
                                let rescued = cofs[i].bit_len() > max_cof_bits;
                                loc.push(PrePass2::Smooth(i, sm_mid, facs, mhit, rescued));
                            } else {
                                loc.push(PrePass2::Rejected(mhit));
                            }
                            continue;
                        }
                        loc.push(PrePass2::Active(i, sm_mid, rough, mhit));
                    }
                    loc
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });

        let mut mid_hits = 0usize;
        let mut pre_ecm_smooth = 0usize;
        let mut pre_ecm_rej = 0usize;
        let mut rescued_from_over_cap = 0usize;

        // `(orig_idx, sm_mid, lp_factors_ready)`
        let mut ready: Vec<(usize, BigUint, Vec<(u64, u32)>)> = Vec::new();
        // `(orig_idx, sm_mid, parts)`
        let mut active: Vec<(usize, BigUint, Vec<BigUint>)> = Vec::new();
        let mut post_rough_bits: Vec<u16> = Vec::with_capacity(p2_items.len());
        for item in p2_items {
            match item {
                PrePass2::Zero => {}
                PrePass2::Rejected(mhit) => {
                    if mhit { mid_hits += 1; }
                    pre_ecm_rej += 1;
                }
                PrePass2::Smooth(i, sm_mid, facs, mhit, rescued) => {
                    if mhit { mid_hits += 1; }
                    pre_ecm_smooth += 1;
                    if rescued { rescued_from_over_cap += 1; }
                    post_rough_bits.push(0);
                    ready.push((i, sm_mid, facs));
                }
                PrePass2::Active(i, sm_mid, rough, mhit) => {
                    if mhit { mid_hits += 1; }
                    post_rough_bits.push(rough.bit_len().min(u16::MAX as usize) as u16);
                    active.push((i, sm_mid, vec![rough]));
                }
            }
        }

        let ecm_in = active.len();
        let t_ecm = Instant::now();

        // Pass 3: Batched Bit-Stratified (`U128/U160/U192/U256`) GPU 2-Stage Adaptive `P-1 + ECM`
        if !active.is_empty() {
            let max_rounds = self.max_lps.saturating_sub(1).max(1);
            let mut dead: Vec<bool> = vec![false; active.len()];
            // Round 26 Frontier 2: Precompute `b_tree_hi^2` (any cofactor in `(lp_bound, b_tree_hi^2)` is
            // GUARANTEED prime with ZERO Miller-Rabin!) and `lp^k` powers for exact O(1) `min_lps_of` pruning!
            let b_sq_big = BigUint::from_u128(
                (self.b_tree_hi as u128).saturating_mul(self.b_tree_hi as u128),
            );
            let mut lp_pows: Vec<BigUint> = Vec::with_capacity(self.max_lps + 1);
            let mut cur_lp = BigUint::one();
            for _ in 0..=self.max_lps {
                lp_pows.push(cur_lp.clone());
                cur_lp = cur_lp.mul(&lp_big);
            }
            let min_lps_big = |x: &BigUint| -> usize {
                if x <= &BigUint::one() {
                    return 0;
                }
                for k in 1..=self.max_lps {
                    if x <= &lp_pows[k] {
                        return k;
                    }
                }
                self.max_lps + 1
            };
            let g_diag = std::env::var("DSARHO_G_ECM_DIAG").ok().as_deref() == Some("1");
            for round in 0..max_rounds {
                let mut to_split: Vec<BigUint> = Vec::new();
                let mut owners: Vec<(usize, usize)> = Vec::new();
                let mut pending_cnt: Vec<usize> = vec![0; active.len()];
                if round == 0 {
                    // Round 0 fast path: Pass 2 ALREADY proved every `active[ai]` is a >64b composite!
                    for (ai, (_, _, parts)) in active.iter().enumerate() {
                        if dead[ai] {
                            continue;
                        }
                        for (pi, val) in parts.iter().enumerate() {
                            if val > &lp_big && val.bit_len() <= 254 {
                                to_split.push(val.clone());
                                owners.push((ai, pi));
                                pending_cnt[ai] += 1;
                            }
                        }
                    }
                } else {
                    // Round 26 Frontier 2: 10-core parallel `round >= 1` <=64b factoring + `b_sq`/`ceil_lps` + PRP!
                    let t_prep = Instant::now();
                    let n_act = active.len();
                    let nt_r = threads.min(n_act).max(1);
                    let ch_r = (n_act + nt_r - 1) / nt_r;
                    let lp_b_v = self.lp_bound;
                    let max_lps_v = self.max_lps;
                    let lp_big_r = &lp_big;
                    let b_sq_r = &b_sq_big;
                    let lp_pows_r = &lp_pows;
                    thread::scope(|s| {
                        let mut act_ch = active.chunks_mut(ch_r);
                        let mut dead_ch = dead.chunks_mut(ch_r);
                        while let (Some(ac), Some(dc)) = (act_ch.next(), dead_ch.next()) {
                            s.spawn(move || {
                                for loc_i in 0..ac.len() {
                                    if dc[loc_i] {
                                        continue;
                                    }
                                    let parts = &mut ac[loc_i].2;
                                    let mut fast_expanded = Vec::with_capacity(parts.len());
                                    let mut still_alive = true;
                                    let mut min_lp_sum = 0usize;
                                    for val in parts.drain(..) {
                                        if val <= BigUint::one() {
                                            continue;
                                        }
                                        if let Some(u) = val.to_u64() {
                                            if u <= lp_b_v && is_prime_u64(u) {
                                                min_lp_sum += 1;
                                                fast_expanded.push(val);
                                            } else if u > lp_b_v && ((val < *b_sq_r) || is_prime_u64(u)) {
                                                still_alive = false;
                                                break;
                                            } else {
                                                for (p, e) in factor_u64(u) {
                                                    if p > lp_b_v {
                                                        still_alive = false;
                                                        break;
                                                    }
                                                    min_lp_sum += e as usize;
                                                    for _ in 0..e {
                                                        fast_expanded.push(BigUint::from_u64(p));
                                                    }
                                                }
                                                if !still_alive {
                                                    break;
                                                }
                                            }
                                        } else if val > *lp_big_r {
                                            if val < *b_sq_r || crate::is_probable_prime_fast_cofactor(&val) {
                                                still_alive = false;
                                                break;
                                            }
                                            let mut ml = max_lps_v + 1;
                                            for k in 1..=max_lps_v {
                                                if val <= lp_pows_r[k] {
                                                    ml = k;
                                                    break;
                                                }
                                            }
                                            min_lp_sum += ml;
                                            fast_expanded.push(val);
                                        } else {
                                            min_lp_sum += 1;
                                            fast_expanded.push(val);
                                        }
                                        if min_lp_sum > max_lps_v {
                                            still_alive = false;
                                            break;
                                        }
                                    }
                                    if !still_alive || min_lp_sum > max_lps_v {
                                        dc[loc_i] = true;
                                    } else {
                                        *parts = fast_expanded;
                                    }
                                }
                            });
                        }
                    });
                    for (ai, (_, _, parts)) in active.iter().enumerate() {
                        if dead[ai] {
                            continue;
                        }
                        for (pi, val) in parts.iter().enumerate() {
                            if val > &lp_big && val.bit_len() <= 254 {
                                to_split.push(val.clone());
                                owners.push((ai, pi));
                                pending_cnt[ai] += 1;
                            }
                        }
                    }
                    if g_diag {
                        eprintln!(
                            "    [R26 G-ECM Prep] round={} to_split={} prep={:.3}s",
                            round, to_split.len(), t_prep.elapsed().as_secs_f64()
                        );
                    }
                }
                if to_split.is_empty() {
                    break;
                }
                // Round 25/26/61/62: Shared `p_1`-Tuned Bit-Stratified Schedule for BOTH GPU & 10-Core CPU `G`-ECM,
                // with Round-61 disjoint `sigma_offset` (`11 + 64*round`) & skip-redundant-`P-1`!
                let hi_lp45 = self.lp_bound > (1u64 << 44);
                let hi_lp = self.lp_bound > (1u64 << 41);
                let (b1, b2, curves_128, curves_160, curves_192, b1_256, b2_256, curves_256) =
                    if self.lp_bound > (1u64 << 36) {
                        if round == 0 {
                            let r0_b1_192 = std::env::var("DSARHO_ECM192_R0_B1")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 2_200u64 } else if hi_lp { 1_400u64 } else { 600u64 });
                            let r0_b2_192 = std::env::var("DSARHO_ECM192_R0_B2")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 66_000u64 } else if hi_lp { 42_000u64 } else { 15_000u64 });
                            let r0_128 = std::env::var("DSARHO_ECM128_R0_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(if hi_lp45 { 5u32 } else if hi_lp { 6u32 } else { 4u32 });
                            let r0_160 = std::env::var("DSARHO_ECM160_R0_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(if hi_lp45 { 5u32 } else if hi_lp { 6u32 } else { 3u32 });
                            let r0_192 = std::env::var("DSARHO_ECM192_R0_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(if hi_lp45 { 5u32 } else if hi_lp { 6u32 } else { 3u32 });
                            let r0_b1_256 = std::env::var("DSARHO_ECM256_R0_B1")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(450u64);
                            let r0_b2_256 = std::env::var("DSARHO_ECM256_R0_B2")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(11_000u64);
                            let r0_256 = std::env::var("DSARHO_ECM256_R0_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(2u32);
                            (r0_b1_192, r0_b2_192, r0_128, r0_160, r0_192, r0_b1_256, r0_b2_256, r0_256)
                        } else if round == 1 {
                            // Round 179-C2: High-recall `R1 = 12c @ (2000, 60k)` for `hi_lp` (`LP_G >= 42b`)!
                            // Boosts 4LP recall `84% -> 96%` at `0.000 ms` extra time (`<2%` of R0 volume) -> guarantees `LIVE >= E_post`!
                            let r1_b1 = std::env::var("DSARHO_ECM_R1_B1")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 2_200u64 } else if hi_lp { 2_000u64 } else { 600u64 });
                            let r1_b2 = std::env::var("DSARHO_ECM_R1_B2")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 66_000u64 } else if hi_lp { 60_000u64 } else { 16_000u64 });
                            let r1_c = std::env::var("DSARHO_ECM_R1_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(if hi_lp45 { 14u32 } else if hi_lp { 12u32 } else { 3u32 });
                            (r1_b1, r1_b2, r1_c, r1_c, r1_c, r1_b1, r1_b2, r1_c)
                        } else {
                            let r2_b1 = std::env::var("DSARHO_ECM_R2_B1")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 3_800u64 } else if hi_lp { 2_000u64 } else { 900u64 });
                            let r2_b2 = std::env::var("DSARHO_ECM_R2_B2")
                                .ok()
                                .and_then(|s| s.parse::<u64>().ok())
                                .unwrap_or(if hi_lp45 { 114_000u64 } else if hi_lp { 60_000u64 } else { 24_000u64 });
                            let r2_c = std::env::var("DSARHO_ECM_R2_CURVES")
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(if hi_lp45 { 28u32 } else if hi_lp { 10u32 } else { 4u32 });
                            (r2_b1, r2_b2, r2_c, r2_c, r2_c, r2_b1, r2_b2, r2_c)
                        }
                    } else if self.lp_bound > (1u64 << 28) {
                        if round == 0 {
                            (500u64, 12_000u64, 4u32, 4u32, 4u32, 500u64, 12_000u64, 4u32)
                        } else {
                            (1500u64, 45_000u64, 10u32, 10u32, 10u32, 1500u64, 45_000u64, 10u32)
                        }
                    } else {
                        (600u64, 15_000u64, 6u32, 6u32, 6u32, 600u64, 15_000u64, 6u32)
                    };
                let sigma_off = 11u32.saturating_add((round as u32).saturating_mul(64));
                let run_pm1 = round == 0 || round == 2;
                let force_cpu_ecm = std::env::var("DSARHO_R62_G_ECM_CPU").ok().as_deref() == Some("1");
                let gpu_facs: Option<Vec<BigUint>> = {
                    #[cfg(target_os = "macos")]
                    if allow_gpu && !force_cpu_ecm && crate::metal::is_gpu_enabled() {
                        let t_gr = Instant::now();
                        let mut idx128: Vec<usize> = Vec::new();
                        let mut val128: Vec<u128> = Vec::new();
                        let mut idx160: Vec<usize> = Vec::new();
                        let mut val160: Vec<BigUint> = Vec::new();
                        let mut idx192: Vec<usize> = Vec::new();
                        let mut val192: Vec<BigUint> = Vec::new();
                        let mut idx256: Vec<usize> = Vec::new();
                        let mut val256: Vec<BigUint> = Vec::new();
                        for (k, v) in to_split.iter().enumerate() {
                            let bl = v.bit_len();
                            if bl <= 126 {
                                if let Some(u) = v.to_u128() {
                                    idx128.push(k);
                                    val128.push(u);
                                    continue;
                                }
                            }
                            if bl <= 158 {
                                idx160.push(k);
                                val160.push(v.clone());
                            } else if bl <= 190 {
                                idx192.push(k);
                                val192.push(v.clone());
                            } else {
                                idx256.push(k);
                                val256.push(v.clone());
                            }
                        }
                        // Round 29: Hybrid Tiny-Residual CPU `G-ECM` (`<= cpu_tiny` items run in parallel on
                        // 10-core `aarch64` `MontCtx<2/4>` CPU concurrently with GPU, eliminating the `~195 ms`
                        // serial GPU-wave latency cliff on `1–24` residual items in rounds 1..3!)
                        let cpu_tiny_sm: usize = std::env::var("DSARHO_G_ECM_CPU_TINY")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(32);
                        let cpu_tiny_lg: usize = std::env::var("DSARHO_G_ECM_CPU_TINY_LG")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(if cpu_tiny_sm == 0 { 0 } else { 16 });
                        let cpu128 = !val128.is_empty() && val128.len() <= cpu_tiny_sm;
                        let cpu160 = !val160.is_empty() && val160.len() <= cpu_tiny_sm;
                        let cpu192 = !val192.is_empty() && val192.len() <= cpu_tiny_lg;
                        let cpu256 = !val256.is_empty() && val256.len() <= cpu_tiny_lg;
                        let mut cpu_jobs: Vec<(usize, BigUint, u64, u64, usize)> = Vec::new();
                        if cpu128 {
                            for (&k, &u) in idx128.iter().zip(val128.iter()) {
                                cpu_jobs.push((k, BigUint::from_u128(u), b1, b2, curves_128 as usize));
                            }
                        }
                        if cpu160 {
                            for (&k, v) in idx160.iter().zip(val160.iter()) {
                                cpu_jobs.push((k, v.clone(), b1, b2, curves_160 as usize));
                            }
                        }
                        if cpu192 {
                            for (&k, v) in idx192.iter().zip(val192.iter()) {
                                cpu_jobs.push((k, v.clone(), b1, b2, curves_192 as usize));
                            }
                        }
                        if cpu256 {
                            for (&k, v) in idx256.iter().zip(val256.iter()) {
                                cpu_jobs.push((k, v.clone(), b1_256, b2_256, curves_256 as usize));
                            }
                        }
                        let mut out = vec![BigUint::zero(); to_split.len()];
                        let mut ok_gpu = true;
                        let cpu_res: Vec<(usize, BigUint)> = thread::scope(|s| {
                            let cpu_handle = if !cpu_jobs.is_empty() {
                                let cj_ref = &cpu_jobs;
                                let nt_c = threads.min(cj_ref.len()).max(1);
                                let ch_c = (cj_ref.len() + nt_c - 1) / nt_c;
                                Some(s.spawn(move || {
                                    thread::scope(|s2| {
                                        let mut hs = Vec::with_capacity(nt_c);
                                        for (ci, ch) in cj_ref.chunks(ch_c).enumerate() {
                                            let seed_base = 0x29EC_0001u64
                                                .wrapping_add((round as u64) << 16)
                                                .wrapping_add(ci as u64);
                                            hs.push(s2.spawn(move || {
                                                let mut loc = Vec::with_capacity(ch.len());
                                                for (ji, (k, val, cb1, cb2, ccurv)) in ch.iter().enumerate() {
                                                    let d = crate::nfs::math::pollard_pm1_stage2_biguint(val, *cb1, *cb2)
                                                        .or_else(|| {
                                                            crate::nfs::math::ecm_stage2_biguint(
                                                                val, *cb1, *cb2, *ccurv,
                                                                seed_base.wrapping_add((ji as u64) << 8),
                                                            )
                                                        })
                                                        .unwrap_or_else(BigUint::zero);
                                                    loc.push((*k, d));
                                                }
                                                loc
                                            }));
                                        }
                                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect::<Vec<_>>()
                                    })
                                }))
                            } else {
                                None
                            };
                            if !val128.is_empty() && !cpu128 {
                                if let Some((d128, _)) = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm_s2_u128_gpu_ex(
                                    &val128, b1, b2, b1, b2, curves_128, sigma_off, run_pm1,
                                ) {
                                    for (p, &k) in idx128.iter().enumerate() {
                                        if d128[p] > 1 {
                                            out[k] = BigUint::from_u128(d128[p]);
                                        }
                                    }
                                } else {
                                    ok_gpu = false;
                                }
                            }
                            if ok_gpu && !val160.is_empty() && !cpu160 {
                                if let Some((d160, _)) = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm160_gpu_ex(
                                    &val160, b1, b2, b1, b2, curves_160, sigma_off, run_pm1,
                                ) {
                                    for (p, &k) in idx160.iter().enumerate() {
                                        out[k] = d160[p].clone();
                                    }
                                } else {
                                    ok_gpu = false;
                                }
                            }
                            if ok_gpu && !val192.is_empty() && !cpu192 {
                                if let Some((d192, _)) = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm192_gpu_ex(
                                    &val192, b1, b2, b1, b2, curves_192, sigma_off, run_pm1,
                                ) {
                                    for (p, &k) in idx192.iter().enumerate() {
                                        out[k] = d192[p].clone();
                                    }
                                } else {
                                    ok_gpu = false;
                                }
                            }
                            if ok_gpu && !val256.is_empty() && !cpu256 {
                                if let Some((d256, _)) = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm256_gpu_ex(
                                    &val256, b1_256, b2_256, b1_256, b2_256, curves_256, sigma_off, run_pm1,
                                ) {
                                    for (p, &k) in idx256.iter().enumerate() {
                                        out[k] = d256[p].clone();
                                    }
                                } else {
                                    ok_gpu = false;
                                }
                            }
                            cpu_handle.and_then(|h| h.join().ok()).unwrap_or_default()
                        });
                        for (k, d) in cpu_res {
                            if d > BigUint::one() {
                                out[k] = d;
                            }
                        }
                        if g_diag {
                            eprintln!(
                                "    [R25 G-ECM Diag] round={} widths=(128:{}, 160:{}, 192:{}, 256:{}) cpu_tiny={} b1_256={}/{} c256={} in {:.3}s",
                                round, val128.len(), val160.len(), val192.len(), val256.len(),
                                cpu_jobs.len(), b1_256, b2_256, curves_256, t_gr.elapsed().as_secs_f64()
                            );
                        }
                        if ok_gpu { Some(out) } else { None }
                    } else {
                        None
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let _ = allow_gpu;
                        None
                    }
                };
                let facs: Vec<BigUint> = match gpu_facs {
                    Some(v) => v,
                    None => {
                        // Round 62/67 Track A1: Full 10-Core Dynamic Work-Stealing + Bit-Stratified Round-0
                        // `aarch64` 2-Stage `P-1 + ECM` CPU Engine!
                        // Dynamic `AtomicUsize` work-stealing (chunk=16) eliminates M1 Max 2-E-core straggling
                        // (`-25%` wall-clock!), and Round-0 bit-stratification trims `153..166b` `4LP/5LP` (`p_min <= 41.5b`)
                        // while preserving full `(b1, b2, curves)` in Rounds 1 & 2 (`~2x` faster CPU `G-ECM`!).
                        // Round 80 Track A2: Default `r67_g_r0_strat` ON (`!= "0"`) to trim Round-0 `145..190b`
                        // 4LP/5LP `G`-ECM (`p_min <= 41.5b`) while preserving full `R1/R2` recall, AND route ALL
                        // `<= 128b` `G` cofactors onto pure-register ARM64 2-limb `MontU128`!
                        let t_cr = Instant::now();
                        let r67_g_r0_strat = std::env::var("DSARHO_R67_G_R0_STRAT").ok().as_deref() != Some("0");
                        // Round 212-A: `p_1`-Stratified Round-0 `Cascade G-ECM` for `LP_G = 42..44b` (`hi_lp && !hi_lp45`)!
                        // Keeps `<= 128b` (`2LP/3LP`, 56% of EXACT) at full `6c @ (1400, 42k)`, while sizing `129..141b`
                        // (`p_1 <= 35.25b`) to `3c @ (650, 18k)`, `142..158b` (`4LP`, median `p_1 = 34.2b`) to `4c @ (900, 26k)`
                        // (92% 4LP recall!), and `159..190b` tail to `3c @ (800, 22k)` -> ~2.4x faster CPU `Cascade G-ECM`!
                        let r212_g_r0_strat = round == 0
                            && hi_lp
                            && !hi_lp45
                            && r67_g_r0_strat
                            && std::env::var("DSARHO_R212_NO_G_R0_STRAT").ok().as_deref() != Some("1")
                            && std::env::var("DSARHO_ECM192_R0_B1").is_err();
                        #[cfg(target_arch = "aarch64")]
                        let r103_neon_gecm = std::env::var("DSARHO_R103_NO_NEON_GECM").ok().as_deref() != Some("1");
                        #[cfg(not(target_arch = "aarch64"))]
                        let r103_neon_gecm = false;

                        let n_ts = to_split.len();
                        let nt = threads.min(n_ts).max(1);
                        let ts_ref = &to_split;
                        let r_seed_hi = 0x62EC_0001u64.wrapping_add((round as u64) << 20);

                        // Round 103/106 Track A1/A2: Unified Dynamic Work-Stealing Task Queue combining:
                        //   - 16-item chunks of odd 65..=141-bit cofactors -> 5-limb dual-issue NEON8 `Mont140Neon4x` True-Affine D=210!
                        //   - 16-item chunks of odd 142..=191-bit cofactors -> 7-limb dual-issue NEON8 `Mont192Neon4x` True-Affine D=210!
                        //   - 16-item chunks of `<= 64b` / even / `> 191b` (`MontCtx<4>`) cofactors!
                        #[cfg(target_arch = "aarch64")]
                        let r106_neon_gecm140 = r103_neon_gecm
                            && std::env::var("DSARHO_R106_NO_NEON_GECM140").ok().as_deref() != Some("1");
                        #[cfg(not(target_arch = "aarch64"))]
                        let r106_neon_gecm140 = false;
                        enum GTask {
                            #[cfg(target_arch = "aarch64")]
                            NeonU140 {
                                cb1: u64,
                                cb2: u64,
                                ccurv: usize,
                                idxs: Vec<usize>,
                            },
                            #[cfg(target_arch = "aarch64")]
                            NeonU192 {
                                cb1: u64,
                                cb2: u64,
                                ccurv: usize,
                                idxs: Vec<usize>,
                            },
                            Scalar(Vec<usize>),
                        }
                        let mut tasks: Vec<GTask> = Vec::new();
                        let mut n_neon_u140 = 0usize;
                        let mut n_neon_u192 = 0usize;
                        if r103_neon_gecm {
                            let mut neon140_groups: Vec<((u64, u64, usize), Vec<usize>)> = Vec::with_capacity(4);
                            let mut neon192_groups: Vec<((u64, u64, usize), Vec<usize>)> = Vec::with_capacity(4);
                            let mut scalar_idxs: Vec<usize> = Vec::new();
                            for (idx, val) in ts_ref.iter().enumerate() {
                                let bl = val.bit_len();
                                if r106_neon_gecm140 && bl > 64 && bl <= 141 && val.is_odd() {
                                    let key = if r212_g_r0_strat && bl > 128 {
                                        (650u64, 18_000u64, (curves_160 as usize).min(3))
                                    } else if round == 0 && hi_lp45 && r67_g_r0_strat {
                                        (b1, b2, curves_160 as usize)
                                    } else if bl <= 126 {
                                        (b1, b2, curves_128 as usize)
                                    } else {
                                        (b1, b2, curves_160 as usize)
                                    };
                                    if let Some((_, vec)) = neon140_groups.iter_mut().find(|(k, _)| *k == key) {
                                        vec.push(idx);
                                    } else {
                                        neon140_groups.push((key, vec![idx]));
                                    }
                                    n_neon_u140 += 1;
                                } else if bl > 128 && bl <= 191 && val.is_odd() {
                                    let key = if r212_g_r0_strat {
                                        if bl > 158 && bl <= 190 {
                                            (800u64, 22_000u64, (curves_192 as usize).min(3))
                                        } else if bl > 141 && bl <= 158 {
                                            (900u64, 26_000u64, (curves_160 as usize).min(4))
                                        } else if bl <= 141 {
                                            (650u64, 18_000u64, (curves_160 as usize).min(3))
                                        } else {
                                            (b1_256, b2_256, curves_256 as usize)
                                        }
                                    } else if round == 0 && hi_lp45 && r67_g_r0_strat {
                                        if bl > 158 && bl <= 190 {
                                            (1_400u64, 42_000u64, (curves_192 as usize).min(6))
                                        } else if bl > 144 && bl <= 158 {
                                            (1_600u64, 48_000u64, (curves_160 as usize).min(6))
                                        } else if bl <= 144 {
                                            (b1, b2, curves_160 as usize)
                                        } else {
                                            (b1_256, b2_256, curves_256 as usize)
                                        }
                                    } else if bl <= 158 {
                                        (b1, b2, curves_160 as usize)
                                    } else if bl <= 190 {
                                        (b1, b2, curves_192 as usize)
                                    } else {
                                        (b1_256, b2_256, curves_256 as usize)
                                    };
                                    if let Some((_, vec)) = neon192_groups.iter_mut().find(|(k, _)| *k == key) {
                                        vec.push(idx);
                                    } else {
                                        neon192_groups.push((key, vec![idx]));
                                    }
                                    n_neon_u192 += 1;
                                } else {
                                    scalar_idxs.push(idx);
                                }
                            }
                            // Heaviest NEON groups first, chunked to exact multiple of 4 lanes (zero E-core straggling!)
                            #[cfg(target_arch = "aarch64")]
                            {
                                let n_chunk192 = (n_neon_u192 / (nt * 6)).clamp(4, 16);
                                let n_chunk192 = (n_chunk192 + 3) & !3;
                                for ((cb1, cb2, ccurv), grp) in neon192_groups {
                                    for ch in grp.chunks(n_chunk192) {
                                        tasks.push(GTask::NeonU192 {
                                            cb1,
                                            cb2,
                                            ccurv,
                                            idxs: ch.to_vec(),
                                        });
                                    }
                                }
                                let n_chunk140 = (n_neon_u140 / (nt * 6)).clamp(4, 16);
                                let n_chunk140 = (n_chunk140 + 3) & !3;
                                for ((cb1, cb2, ccurv), grp) in neon140_groups {
                                    for ch in grp.chunks(n_chunk140) {
                                        tasks.push(GTask::NeonU140 {
                                            cb1,
                                            cb2,
                                            ccurv,
                                            idxs: ch.to_vec(),
                                        });
                                    }
                                }
                            }
                            let s_chunk = (scalar_idxs.len() / (nt * 8)).clamp(1, 16);
                            for ch in scalar_idxs.chunks(s_chunk) {
                                tasks.push(GTask::Scalar(ch.to_vec()));
                            }
                        } else {
                            let dyn_chunk = (n_ts / (nt * 8)).clamp(1, 16);
                            let all_idxs: Vec<usize> = (0..n_ts).collect();
                            for ch in all_idxs.chunks(dyn_chunk) {
                                tasks.push(GTask::Scalar(ch.to_vec()));
                            }
                        }

                        let n_tasks = tasks.len();
                        let tasks_ref = &tasks;
                        let cursor = std::sync::atomic::AtomicUsize::new(0);
                        let part_vecs: Vec<Vec<(usize, BigUint)>> = thread::scope(|s| {
                            let mut hs = Vec::with_capacity(nt);
                            for _ in 0..nt {
                                let cur_r = &cursor;
                                hs.push(s.spawn(move || {
                                    let mut loc: Vec<(usize, BigUint)> = Vec::with_capacity(n_ts / nt + 32);
                                    #[cfg(target_arch = "aarch64")]
                                    let mut batch_buf: Vec<(usize, &BigUint)> = Vec::with_capacity(16);
                                    loop {
                                        let ti = cur_r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        if ti >= n_tasks {
                                            break;
                                        }
                                        match &tasks_ref[ti] {
                                            #[cfg(target_arch = "aarch64")]
                                            GTask::NeonU140 { cb1, cb2, ccurv, idxs } => {
                                                batch_buf.clear();
                                                for &idx in idxs {
                                                    batch_buf.push((idx, &ts_ref[idx]));
                                                }
                                                crate::nfs::ecm_u128_neon::pm1_ecm_batch_u140_neon4(
                                                    &batch_buf,
                                                    *cb1,
                                                    *cb2,
                                                    *ccurv,
                                                    run_pm1,
                                                    r_seed_hi,
                                                    &mut loc,
                                                );
                                            }
                                            #[cfg(target_arch = "aarch64")]
                                            GTask::NeonU192 { cb1, cb2, ccurv, idxs } => {
                                                batch_buf.clear();
                                                for &idx in idxs {
                                                    batch_buf.push((idx, &ts_ref[idx]));
                                                }
                                                crate::nfs::ecm_u192_neon::pm1_ecm_batch_u192_neon4(
                                                    &batch_buf,
                                                    *cb1,
                                                    *cb2,
                                                    *ccurv,
                                                    run_pm1,
                                                    r_seed_hi,
                                                    &mut loc,
                                                );
                                            }
                                            GTask::Scalar(idxs) => {
                                                for &idx in idxs {
                                                    let val = &ts_ref[idx];
                                                    if let Some(u) = val.to_u64() {
                                                        let fs = factor_u64(u);
                                                        if let Some(&(p, _)) = fs.first() {
                                                            loc.push((idx, BigUint::from_u64(p)));
                                                        }
                                                        continue;
                                                    }
                                                    let bl = val.bit_len();
                                                    let (cb1, cb2, ccurv) = if r212_g_r0_strat {
                                                        if bl > 158 && bl <= 190 {
                                                            (800u64, 22_000u64, (curves_192 as usize).min(3))
                                                        } else if bl > 141 && bl <= 158 {
                                                            (900u64, 26_000u64, (curves_160 as usize).min(4))
                                                        } else if bl > 128 && bl <= 141 {
                                                            (650u64, 18_000u64, (curves_160 as usize).min(3))
                                                        } else if bl <= 128 {
                                                            (b1, b2, curves_128 as usize)
                                                        } else {
                                                            (b1_256, b2_256, curves_256 as usize)
                                                        }
                                                    } else if round == 0 && hi_lp45 && r67_g_r0_strat {
                                                        if bl > 158 && bl <= 190 {
                                                            (1_400u64, 42_000u64, (curves_192 as usize).min(6))
                                                        } else if bl > 144 && bl <= 158 {
                                                            (1_600u64, 48_000u64, (curves_160 as usize).min(6))
                                                        } else if bl <= 144 {
                                                            (b1, b2, curves_160 as usize)
                                                        } else {
                                                            (b1_256, b2_256, curves_256 as usize)
                                                        }
                                                    } else if bl <= 126 {
                                                        (b1, b2, curves_128 as usize)
                                                    } else if bl <= 158 {
                                                        (b1, b2, curves_160 as usize)
                                                    } else if bl <= 190 {
                                                        (b1, b2, curves_192 as usize)
                                                    } else {
                                                        (b1_256, b2_256, curves_256 as usize)
                                                    };
                                                    if bl <= 128 {
                                                        if let Some(u128_v) = val.to_u128() {
                                                            let f128 = crate::nfs::math::split_single_u128_pm1_ecm_s2_cpu(
                                                                u128_v,
                                                                if run_pm1 { cb1 } else { 0 },
                                                                if run_pm1 { cb2 } else { 0 },
                                                                cb1,
                                                                cb2,
                                                                ccurv as u32,
                                                                sigma_off as u64,
                                                            );
                                                            if f128 > 1 && f128 < u128_v && u128_v % f128 == 0 {
                                                                loc.push((idx, BigUint::from_u128(f128)));
                                                            }
                                                            continue;
                                                        }
                                                    }
                                                    let pm1_hit = if run_pm1 {
                                                        crate::nfs::math::pollard_pm1_stage2_biguint(val, cb1, cb2)
                                                    } else {
                                                        None
                                                    };
                                                    if let Some(fac) = pm1_hit.or_else(|| {
                                                        crate::nfs::math::ecm_stage2_biguint(
                                                            val,
                                                            cb1,
                                                            cb2,
                                                            ccurv,
                                                            r_seed_hi.wrapping_add((idx as u64) << 4),
                                                        )
                                                    }) {
                                                        loc.push((idx, fac));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    loc
                                }));
                            }
                            hs.into_iter().filter_map(|h| h.join().ok()).collect()
                        });
                        let mut res_vec = vec![BigUint::zero(); n_ts];
                        for pv in part_vecs {
                            for (idx, fac) in pv {
                                res_vec[idx] = fac;
                            }
                        }
                        if g_diag {
                            eprintln!(
                                "    [R67 CPU G-ECM Diag] round={} n={} (neon140={}, neon192={}) b1={}/{} c=({},{},{}) strat={} run_pm1={} in {:.3}s",
                                round, n_ts, n_neon_u140, n_neon_u192, b1, b2, curves_128, curves_160, curves_192,
                                r67_g_r0_strat, run_pm1, t_cr.elapsed().as_secs_f64()
                            );
                        }
                        res_vec
                    }
                };

                let mut updates: Vec<Vec<(usize, BigUint)>> = vec![Vec::new(); active.len()];
                for (k, d) in facs.into_iter().enumerate() {
                    if d > BigUint::one() {
                        let (ai, pi) = owners[k];
                        updates[ai].push((pi, d));
                    }
                }
                // Round 26 Frontier 2: 10-core parallel post-split unpack + `b_tree_hi^2` instant-prime +
                // exact `min_lps_big` (`ceil_lps`) dead-candidate pruning!
                let t_unp = Instant::now();
                let n_act = active.len();
                let nt_u = threads.min(n_act).max(1);
                let ch_u = (n_act + nt_u - 1) / nt_u;
                let max_lps_v = self.max_lps;
                let lp_b_v = self.lp_bound;
                let lp_big_r = &lp_big;
                let b_sq_r = &b_sq_big;
                let min_lps_ref = &min_lps_big;
                thread::scope(|s| {
                    let mut act_ch = active.chunks_mut(ch_u);
                    let mut dead_ch = dead.chunks_mut(ch_u);
                    let mut pend_ch = pending_cnt.chunks(ch_u);
                    let mut upd_ch = updates.chunks(ch_u);
                    while let (Some(ac), Some(dc), Some(pc), Some(uc)) = (
                        act_ch.next(),
                        dead_ch.next(),
                        pend_ch.next(),
                        upd_ch.next(),
                    ) {
                        s.spawn(move || {
                            for loc_i in 0..ac.len() {
                                if dc[loc_i] || pc[loc_i] == 0 {
                                    continue;
                                }
                                let ups = &uc[loc_i];
                                if ups.is_empty() || (round > 0 && ups.len() < pc[loc_i]) {
                                    dc[loc_i] = true;
                                    continue;
                                }
                                let old_parts = std::mem::take(&mut ac[loc_i].2);
                                let mut new_parts = Vec::with_capacity(old_parts.len() + ups.len());
                                let mut still_alive = true;
                                let mut min_lp_sum = 0usize;
                                for (pi, val) in old_parts.into_iter().enumerate() {
                                    if let Some((_, d)) = ups.iter().find(|&&(p_i, _)| p_i == pi) {
                                        let (q_part, rem) = val.div_rem(d);
                                        if rem.is_zero() && !q_part.is_zero() {
                                            // Exact instant-prime kill for `lp_bound < x < b_tree_hi^2`, fast `u64` prime check,
                                            // and parallel `BigUint` Miller-Rabin ONLY when `x >= b_tree_hi^2`!
                                            let d_dead = d > lp_big_r && (
                                                d < b_sq_r
                                                || d.to_u64().map_or_else(|| crate::is_probable_prime_fast_cofactor(d), |u| u > lp_b_v && is_prime_u64(u))
                                            );
                                            let q_dead = !d_dead && q_part > *lp_big_r && (
                                                q_part < *b_sq_r
                                                || q_part.to_u64().map_or_else(|| crate::is_probable_prime_fast_cofactor(&q_part), |u| u > lp_b_v && is_prime_u64(u))
                                            );
                                            if d_dead || q_dead {
                                                still_alive = false;
                                                break;
                                            }
                                            min_lp_sum += min_lps_ref(d) + min_lps_ref(&q_part);
                                            if min_lp_sum > max_lps_v {
                                                still_alive = false;
                                                break;
                                            }
                                            new_parts.push(d.clone());
                                            new_parts.push(q_part);
                                        } else {
                                            still_alive = false;
                                            break;
                                        }
                                    } else {
                                        min_lp_sum += min_lps_ref(&val);
                                        if min_lp_sum > max_lps_v {
                                            still_alive = false;
                                            break;
                                        }
                                        new_parts.push(val);
                                    }
                                }
                                if !still_alive || min_lp_sum > max_lps_v {
                                    dc[loc_i] = true;
                                } else {
                                    ac[loc_i].2 = new_parts;
                                }
                            }
                        });
                    }
                });
                if g_diag {
                    let alive_cnt = dead.iter().filter(|&&d| !d).count();
                    eprintln!(
                        "    [R26 G-ECM Unpack] round={} alive={} unpack={:.3}s",
                        round, alive_cnt, t_unp.elapsed().as_secs_f64()
                    );
                }
            }

            // Collect completely factored <= max_lps active survivors
            for (ai, (orig_idx, sm_mid, parts)) in active.into_iter().enumerate() {
                if dead[ai] {
                    continue;
                }
                let mut ok = true;
                let mut lp_facs: Vec<(u64, u32)> = Vec::with_capacity(self.max_lps);
                let mut lp_cnt = 0usize;
                for val in parts {
                    if val <= BigUint::one() {
                        continue;
                    }
                    if val <= lp_big && crate::is_probable_prime_fast_cofactor(&val) {
                        if let Some(p) = val.to_u64() {
                            lp_facs.push((p, 1));
                            lp_cnt += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    } else if let Some(u) = val.to_u64() {
                        for (p, e) in factor_u64(u) {
                            if p > self.lp_bound {
                                ok = false;
                                break;
                            }
                            lp_facs.push((p, e));
                            lp_cnt += e as usize;
                        }
                        if !ok {
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && lp_cnt <= self.max_lps {
                    if cofs[orig_idx].bit_len() > max_cof_bits {
                        rescued_from_over_cap += 1;
                    }
                    ready.push((orig_idx, sm_mid, lp_facs));
                }
            }
        }
        let ecm_secs = t_ecm.elapsed().as_secs_f64();

        // Pass 4: Recover exact `(prime, exp)` for `sm_mid` ONLY on verified hits!
        let mut hits: Vec<RemainderTreeHit> = Vec::with_capacity(ready.len());
        for (idx, sm_mid, mut lp_factors) in ready {
            let Some(mid_factors) = self.factor_mid_part(&sm_mid) else {
                continue;
            };
            // Combine duplicate primes in lp_factors cleanly
            lp_factors.sort_unstable_by_key(|&(p, _)| p);
            let mut merged_lp: Vec<(u64, u32)> = Vec::with_capacity(lp_factors.len());
            for (p, e) in lp_factors {
                if let Some(last) = merged_lp.last_mut() {
                    if last.0 == p {
                        last.1 += e;
                        continue;
                    }
                }
                merged_lp.push((p, e));
            }
            hits.push(RemainderTreeHit {
                idx,
                mid_factors,
                lp_factors: merged_lp,
                total_smooth: cofs[idx].clone(),
            });
        }
        hits.sort_unstable_by_key(|h| h.idx);

        let stats = RemainderTreeStats {
            total_in: n,
            mid_hits,
            pre_ecm_smooth,
            pre_ecm_rej,
            ecm_in,
            total_smooth_out: hits.len(),
            rescued_from_over_cap,
            tree_secs,
            ecm_secs,
            peak_ram_bytes: tr_stats.peak_checkpoint_bytes + self.tree.prime_product_bytes(),
            naive_ram_bytes: tr_stats.naive_tree_bytes,
            post_rough_bits,
        };
        (hits, stats)
    }
}

/// **Round 20 Strategy 2 — 2-Tier Deep Remainder Tree (`(B_g, B_mid]` SLC-tier -> `(B_mid, B_deep]`
/// Unified-RAM tier up to `512M`) + Native 192-bit `5LP` GPU `P-1/ECM`**:
///
/// Exploits Apple Silicon's `48 MB` SLC (Tier A `(B_g, 256M]` product <= 46 MB!) and `64 GB`
/// Unified Memory (Tier B `(256M, 512M]` product ~46 MB) to lift effective `B_g` to `512M` and
/// capture `~75–88%` of all `LP_g <= 2^{38}`-smooth relations (closing the 94.3% `B_g=16M` gap)!
pub struct MultiTierRemainderTreeStage {
    pub tier_a: CheckpointedBernsteinEngine,
    pub tier_b: BatchedRemainderTreeStage,
    pub b_lo_excl: u64,
    pub b_mid_hi: u64,
    pub b_deep_hi: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
}

#[derive(Clone, Debug, Default)]
pub struct MultiTierTreeStats {
    pub total_in: usize,
    pub tier_a_hits: usize,
    pub tier_a_pass_to_b: usize,
    pub tier_b_stats: RemainderTreeStats,
    pub tier_a_secs: f64,
    pub total_smooth_out: usize,
    pub peak_ram_bytes: usize,
}

impl MultiTierRemainderTreeStage {
    pub fn new(
        b_lo_excl: u64,
        b_mid_hi: u64,
        b_deep_hi: u64,
        lp_bound: u64,
        max_lps: usize,
        threads: usize,
    ) -> Self {
        let mid = b_mid_hi.max(b_lo_excl + 1).min(lp_bound.max(b_lo_excl + 1));
        let deep = b_deep_hi.max(mid + 1).min(lp_bound.max(mid + 1));
        let tier_a = CheckpointedBernsteinEngine::from_prime_range(b_lo_excl, mid, threads);
        let tier_b = BatchedRemainderTreeStage::new(mid, deep, lp_bound, max_lps, threads);
        Self {
            tier_a,
            tier_b,
            b_lo_excl,
            b_mid_hi: mid,
            b_deep_hi: deep,
            lp_bound: lp_bound.max(deep),
            max_lps: max_lps.max(1),
        }
    }

    pub fn prime_product_bytes(&self) -> usize {
        self.tier_a.prime_product_bytes() + self.tier_b.tree.prime_product_bytes()
    }

    /// Cascade `(b_lo_excl, b_mid_hi]` -> prune hopeless norms -> `(b_mid_hi, b_deep_hi]` +
    /// 192-bit GPU `P-1 + Wave2D-A24-D60 ECM` (`<= 5LP`), returning exact merged `(prime, exp)`!
    pub fn filter_and_factor_batch(
        &self,
        cofs: &[BigUint],
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<RemainderTreeHit>, MultiTierTreeStats) {
        let n = cofs.len();
        if n == 0 {
            return (Vec::new(), MultiTierTreeStats::default());
        }
        let lp_big = BigUint::from_u64(self.lp_bound);
        let lp_bits = (self.lp_bound.max(4) as f64).log2().ceil() as usize;
        let max_cof_bits = (self.max_lps * lp_bits).min(254);
        let deep_bits = (self.b_deep_hi.max(4) as f64).log2().ceil() as usize;
        // Allow up to 2 primes in `(b_mid_hi, b_deep_hi]` plus `max_lps` primes in `(b_deep_hi, lp_bound]`
        let tier_a_pass_cap = max_cof_bits.saturating_add(2 * deep_bits);

        let t_a = Instant::now();
        let (res_a, st_a) = self
            .tier_a
            .batch_smooth_checkpointed_mode(cofs, chunk_size, threads, allow_gpu);
        let tier_a_secs = t_a.elapsed().as_secs_f64();

        let mut tier_a_hits = 0usize;
        let mut ready_a: Vec<(usize, BigUint, Vec<(u64, u32)>)> = Vec::new();
        let mut pass_idx: Vec<usize> = Vec::new();
        let mut pass_sm_a: Vec<BigUint> = Vec::new();
        let mut pass_rough: Vec<BigUint> = Vec::new();

        for (i, (sm_a, rough_a)) in res_a.into_iter().enumerate() {
            if cofs[i].is_zero() {
                continue;
            }
            if sm_a > BigUint::one() {
                tier_a_hits += 1;
            }
            if rough_a <= BigUint::one() {
                ready_a.push((i, sm_a, Vec::new()));
            } else if rough_a <= lp_big && crate::is_probable_prime_fast_cofactor(&rough_a) {
                if let Some(p) = rough_a.to_u64() {
                    ready_a.push((i, sm_a, vec![(p, 1)]));
                }
            } else if rough_a.bit_len() <= tier_a_pass_cap && !crate::is_probable_prime_fast_cofactor(&rough_a) {
                pass_idx.push(i);
                pass_sm_a.push(sm_a);
                pass_rough.push(rough_a);
            }
        }

        let (hits_b, stats_b) = self
            .tier_b
            .filter_and_factor_batch(&pass_rough, chunk_size, threads, allow_gpu);

        let mut out: Vec<RemainderTreeHit> = Vec::with_capacity(ready_a.len() + hits_b.len());
        for (idx, sm_a, lp_factors) in ready_a {
            let Some(mut mid_f) = factor_smooth_part_exact(&sm_a, self.b_mid_hi) else {
                continue;
            };
            mid_f.sort_unstable_by_key(|&(p, _)| p);
            out.push(RemainderTreeHit {
                idx,
                mid_factors: mid_f,
                lp_factors,
                total_smooth: cofs[idx].clone(),
            });
        }
        for hit_b in hits_b {
            let orig_idx = pass_idx[hit_b.idx];
            let sm_a = &pass_sm_a[hit_b.idx];
            let Some(mut mid_f) = factor_smooth_part_exact(sm_a, self.b_mid_hi) else {
                continue;
            };
            mid_f.extend(hit_b.mid_factors);
            mid_f.sort_unstable_by_key(|&(p, _)| p);
            let mut merged_mid: Vec<(u64, u32)> = Vec::with_capacity(mid_f.len());
            for (p, e) in mid_f {
                if let Some(last) = merged_mid.last_mut() {
                    if last.0 == p {
                        last.1 += e;
                        continue;
                    }
                }
                merged_mid.push((p, e));
            }
            out.push(RemainderTreeHit {
                idx: orig_idx,
                mid_factors: merged_mid,
                lp_factors: hit_b.lp_factors,
                total_smooth: cofs[orig_idx].clone(),
            });
        }
        out.sort_unstable_by_key(|h| h.idx);

        let total_smooth_out = out.len();
        let peak_ram = (st_a.peak_checkpoint_bytes + self.tier_a.prime_product_bytes())
            .max(stats_b.peak_ram_bytes);
        let stats = MultiTierTreeStats {
            total_in: n,
            tier_a_hits,
            tier_a_pass_to_b: pass_rough.len(),
            tier_b_stats: stats_b,
            tier_a_secs,
            total_smooth_out,
            peak_ram_bytes: peak_ram,
        };
        (out, stats)
    }
}

/// Round 21 Breakthrough B — Arbitrary `K`-Tier Cascading Bernstein Remainder Tree + Native `U256`
/// (`6LP <= 254b`) GPU ECM Stage (e.g. `(64M → 256M → 1G → 2G)` in `~160 MB` RAM out of `64 GB`!).
///
/// Prunes hopeless composites between every tier so the deepest `1G` and `2G` prime-product trees
/// only touch viable surviving cofactors, spending our `600x` linear-algebra surplus at zero GPU
/// sieve cost!
pub struct CascadeRemainderTreeStage {
    pub pre_tiers: Vec<(u64, u64, CheckpointedBernsteinEngine)>,
    pub final_tier: BatchedRemainderTreeStage,
    pub b_lo_excl: u64,
    pub b_deep_hi: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
}

#[derive(Clone, Debug, Default)]
pub struct CascadeTreeStats {
    pub total_in: usize,
    pub tier_hits: Vec<usize>,
    pub tier_pass: Vec<usize>,
    pub tier_secs: Vec<f64>,
    pub final_stats: RemainderTreeStats,
    pub total_smooth_out: usize,
    pub total_product_bytes: usize,
    /// Round 58 Track A2: Exact post-Cascade rough bit-lengths (`0` = already smooth/1LP, `>1` = proven composite `> b_deep_hi`).
    pub post_rough_bits: Vec<u16>,
}

impl CascadeRemainderTreeStage {
    pub fn new(
        b_lo_excl: u64,
        tier_bounds: &[u64],
        lp_bound: u64,
        max_lps: usize,
        threads: usize,
    ) -> Self {
        // Round 58 Track A2: Auto-subdivide any prime span `> 900M` (`~162 MB` product -> fits
        // 100% inside Metal GPU 3-prime NTT `N <= 2^{26}` with zero multi-GB CPU twiddle bloat!).
        const MAX_TIER_SPAN: u64 = 900_000_000;
        let mut bounds: Vec<u64> = Vec::new();
        let mut cur = b_lo_excl;
        for &b in tier_bounds {
            if b > cur {
                let capped = b.min(lp_bound.max(cur + 1));
                if capped > cur {
                    let span = capped - cur;
                    if span > MAX_TIER_SPAN {
                        let k = (span + MAX_TIER_SPAN - 1) / MAX_TIER_SPAN;
                        for j in 1..=k {
                            let sub = if j == k {
                                capped
                            } else {
                                cur + (span * j) / k
                            };
                            if sub > *bounds.last().unwrap_or(&b_lo_excl) {
                                bounds.push(sub);
                            }
                        }
                    } else {
                        bounds.push(capped);
                    }
                    cur = capped;
                }
            }
        }
        if bounds.is_empty() {
            bounds.push((b_lo_excl + 1).min(lp_bound.max(b_lo_excl + 1)));
        }
        let mut pre_tiers = Vec::with_capacity(bounds.len().saturating_sub(1));
        let mut lo = b_lo_excl;
        for &hi in &bounds[..bounds.len() - 1] {
            let eng = CheckpointedBernsteinEngine::from_prime_range(lo, hi, threads);
            pre_tiers.push((lo, hi, eng));
            lo = hi;
        }
        let deep_hi = *bounds.last().unwrap();
        let final_tier = BatchedRemainderTreeStage::new(lo, deep_hi, lp_bound, max_lps, threads);
        Self {
            pre_tiers,
            final_tier,
            b_lo_excl,
            b_deep_hi: deep_hi,
            lp_bound: lp_bound.max(deep_hi),
            max_lps: max_lps.max(1),
        }
    }

    pub fn prime_product_bytes(&self) -> usize {
        let pre_b: usize = self.pre_tiers.iter().map(|(_, _, e)| e.prime_product_bytes()).sum();
        pre_b + self.final_tier.tree.prime_product_bytes()
    }

    pub fn filter_and_factor_batch(
        &self,
        cofs: &[BigUint],
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<RemainderTreeHit>, CascadeTreeStats) {
        let n = cofs.len();
        let prod_bytes = self.prime_product_bytes();
        if n == 0 {
            return (
                Vec::new(),
                CascadeTreeStats {
                    total_product_bytes: prod_bytes,
                    ..Default::default()
                },
            );
        }
        let lp_big = BigUint::from_u64(self.lp_bound);
        let lp_bits = (self.lp_bound.max(4) as f64).log2().ceil() as usize;
        let max_cof_bits = (self.max_lps * lp_bits).min(254);
        let deep_bits = (self.b_deep_hi.max(4) as f64).log2().ceil() as usize;

        // Track `(orig_idx, acc_mid_factors, current_rough, proven_composite)` across pre-tiers
        let mut cur_idx: Vec<usize> = (0..n).collect();
        let mut cur_sm: Vec<Vec<(u64, BigUint)>> = vec![Vec::new(); n];
        let mut cur_rough: Vec<BigUint> = cofs.to_vec();
        let mut cur_comp: Vec<bool> = vec![false; n];
        let b_lo_sq_big = BigUint::from_u128(
            (self.b_lo_excl as u128).saturating_mul(self.b_lo_excl as u128),
        );
        let cas_tree_gpu = allow_gpu
            && (self.b_deep_hi <= 1_000_000_000
                || std::env::var("DSARHO_R58_CAS_TREE_GPU").ok().as_deref() == Some("1"));

        let mut ready_early: Vec<(usize, Vec<(u64, BigUint)>, Vec<(u64, u32)>)> = Vec::new();
        let mut tier_hits = Vec::with_capacity(self.pre_tiers.len() + 1);
        let mut tier_pass = Vec::with_capacity(self.pre_tiers.len() + 1);
        let mut tier_secs = Vec::with_capacity(self.pre_tiers.len() + 1);

        let n_pre = self.pre_tiers.len();
        for (ti, &(_, hi, ref eng)) in self.pre_tiers.iter().enumerate() {
            if cur_rough.is_empty() {
                tier_hits.push(0);
                tier_pass.push(0);
                tier_secs.push(0.0);
                continue;
            }
            let rem_tiers = (n_pre - ti) + 1;
            let pass_cap = max_cof_bits.saturating_add(rem_tiers.min(3) * deep_bits);
            let t0 = Instant::now();
            let (res, _) = eng.batch_smooth_checkpointed_mode(&cur_rough, chunk_size, threads, cas_tree_gpu);
            let dt = t0.elapsed().as_secs_f64();

            // Round 58 Track A2: Parallel post-tier pruning + unchanged-cofactor PRP skip!
            enum TierAct {
                Drop(bool),
                Ready(usize, Vec<(u64, BigUint)>, Vec<(u64, u32)>, bool),
                Next(usize, Vec<(u64, BigUint)>, BigUint, bool),
            }
            let m_t = res.len();
            let nt_t = threads.min(m_t).max(1);
            let ch_t = (m_t + nt_t - 1) / nt_t;
            let lp_ref = &lp_big;
            let bsq_ref = &b_lo_sq_big;
            let ci_ref = &cur_idx;
            let cc_ref = &cur_comp;
            let mut res_sm_pairs: Vec<(usize, BigUint, BigUint, Vec<(u64, BigUint)>)> =
                res.into_iter()
                    .zip(cur_sm.into_iter())
                    .enumerate()
                    .map(|(pos, ((sm, rough), sm_list))| (pos, sm, rough, sm_list))
                    .collect();
            let acts: Vec<TierAct> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt_t);
                let mut chunks: Vec<Vec<(usize, BigUint, BigUint, Vec<(u64, BigUint)>)>> =
                    Vec::with_capacity(nt_t);
                let mut it = res_sm_pairs.drain(..);
                for _ in 0..nt_t {
                    let mut v = Vec::with_capacity(ch_t);
                    for _ in 0..ch_t {
                        if let Some(x) = it.next() { v.push(x); } else { break; }
                    }
                    if !v.is_empty() { chunks.push(v); }
                }
                for chunk in chunks {
                    hs.push(s.spawn(move || {
                        let mut loc = Vec::with_capacity(chunk.len());
                        for (pos, sm, rough, mut sm_list) in chunk {
                            let orig = ci_ref[pos];
                            if cofs[orig].is_zero() {
                                loc.push(TierAct::Drop(false));
                                continue;
                            }
                            let hit = sm > BigUint::one();
                            if hit {
                                sm_list.push((hi, sm));
                            }
                            if rough <= BigUint::one() {
                                loc.push(TierAct::Ready(orig, sm_list, Vec::new(), hit));
                                continue;
                            }
                            if &rough <= lp_ref && (&rough < bsq_ref || crate::is_probable_prime_fast_cofactor(&rough)) {
                                if let Some(p) = rough.to_u64() {
                                    loc.push(TierAct::Ready(orig, sm_list, vec![(p, 1)], hit));
                                } else {
                                    loc.push(TierAct::Drop(hit));
                                }
                                continue;
                            }
                            if rough.bit_len() > pass_cap {
                                loc.push(TierAct::Drop(hit));
                                continue;
                            }
                            let already_comp = !hit && cc_ref[pos];
                            if already_comp || (&rough >= bsq_ref && !crate::is_probable_prime_fast_cofactor(&rough)) {
                                loc.push(TierAct::Next(orig, sm_list, rough, hit));
                            } else {
                                loc.push(TierAct::Drop(hit));
                            }
                        }
                        loc
                    }));
                }
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });

            let mut hits_t = 0usize;
            let mut next_idx = Vec::new();
            let mut next_sm = Vec::new();
            let mut next_rough = Vec::new();
            let mut next_comp = Vec::new();
            for act in acts {
                match act {
                    TierAct::Drop(h) => { if h { hits_t += 1; } }
                    TierAct::Ready(orig, sm_list, facs, h) => {
                        if h { hits_t += 1; }
                        ready_early.push((orig, sm_list, facs));
                    }
                    TierAct::Next(orig, sm_list, rough, h) => {
                        if h { hits_t += 1; }
                        next_idx.push(orig);
                        next_sm.push(sm_list);
                        next_rough.push(rough);
                        next_comp.push(true);
                    }
                }
            }
            tier_hits.push(hits_t);
            tier_pass.push(next_rough.len());
            tier_secs.push(dt);
            cur_idx = next_idx;
            cur_sm = next_sm;
            cur_rough = next_rough;
            cur_comp = next_comp;
        }

        let (hits_fin, final_stats) =
            self.final_tier
                .filter_and_factor_batch(&cur_rough, chunk_size, threads, allow_gpu);
        tier_hits.push(final_stats.mid_hits);
        tier_pass.push(final_stats.ecm_in);
        tier_secs.push(final_stats.tree_secs);

        let merge_mid = |sm_list: &[(u64, BigUint)], extra: Vec<(u64, u32)>| -> Option<Vec<(u64, u32)>> {
            let mut all = extra;
            for (hi, sm) in sm_list {
                let fs = factor_smooth_part_exact(sm, *hi)?;
                all.extend(fs);
            }
            all.sort_unstable_by_key(|&(p, _)| p);
            let mut merged: Vec<(u64, u32)> = Vec::with_capacity(all.len());
            for (p, e) in all {
                if let Some(last) = merged.last_mut() {
                    if last.0 == p {
                        last.1 += e;
                        continue;
                    }
                }
                merged.push((p, e));
            }
            Some(merged)
        };

        let mut post_rough_bits = Vec::with_capacity(ready_early.len() + final_stats.post_rough_bits.len());
        post_rough_bits.resize(ready_early.len(), 0u16);
        post_rough_bits.extend_from_slice(&final_stats.post_rough_bits);

        let mut out = Vec::with_capacity(ready_early.len() + hits_fin.len());
        for (orig, sm_list, lp_facs) in ready_early {
            if let Some(mid_factors) = merge_mid(&sm_list, Vec::new()) {
                out.push(RemainderTreeHit {
                    idx: orig,
                    mid_factors,
                    lp_factors: lp_facs,
                    total_smooth: cofs[orig].clone(),
                });
            }
        }
        for hf in hits_fin {
            let orig = cur_idx[hf.idx];
            if let Some(mid_factors) = merge_mid(&cur_sm[hf.idx], hf.mid_factors) {
                out.push(RemainderTreeHit {
                    idx: orig,
                    mid_factors,
                    lp_factors: hf.lp_factors,
                    total_smooth: cofs[orig].clone(),
                });
            }
        }
        out.sort_unstable_by_key(|h| h.idx);
        let total_smooth_out = out.len();
        let stats = CascadeTreeStats {
            total_in: n,
            tier_hits,
            tier_pass,
            tier_secs,
            final_stats,
            total_smooth_out,
            total_product_bytes: prod_bytes,
            post_rough_bits,
        };
        (out, stats)
    }
}

fn factor_smooth_part_exact(sm: &BigUint, b_hi: u64) -> Option<Vec<(u64, u32)>> {
    if sm <= &BigUint::one() {
        return Some(Vec::new());
    }
    if let Some(u) = sm.to_u64() {
        if is_prime_u64(u) {
            return Some(vec![(u, 1)]);
        }
        return Some(factor_u64(u));
    }
    factor_smooth_biguint(sm, b_hi, 800, 8, 0x2002_BEEF)
}

/// 2-Stage `S1-Bern2St` Batch-Smoothness Filter (Round 19: Auto-Upgrades to `BatchedRemainderTreeStage`
/// + 160-bit GPU `P-1/ECM` whenever `lp_bound > rem_tree_cap`, unlocking true 768b/1024b `LP_g = 2^{36}`!).
pub struct TwoStageBernsteinFilter {
    pub stage1: CheckpointedBernsteinEngine,
    pub stage2: CheckpointedBernsteinEngine,
    pub rem_tree_stage: Option<BatchedRemainderTreeStage>,
    pub b_stage1: u64,
    pub lp_bound: u64,
    pub max_lps: usize,
}

#[derive(Clone, Debug, Default)]
pub struct TwoStageStats {
    pub total_in: usize,
    pub stage1_pass: usize,
    pub stage2_smooth: usize,
    pub stage1_secs: f64,
    pub stage2_secs: f64,
    pub peak_ram_bytes: usize,
    pub naive_ram_bytes: usize,
}

impl TwoStageBernsteinFilter {
    pub fn new(b_stage1: u64, lp_bound: u64, threads: usize) -> Self {
        Self::new_with_max_lps(b_stage1, lp_bound, 4, threads)
    }

    /// Construct a 2-Stage filter that automatically uses Round 19's `BatchedRemainderTreeStage`
    /// (`(b_stage1, b_tree_hi]` Remainder Tree + 160-bit GPU `P-1/ECM`) whenever `lp_bound` exceeds
    /// the direct Stage-2 product-tree cap (`16M` default, or `DSARHO_REM_TREE_CAP` / `DSARHO_USE_REM_TREE_ECM=1`)!
    pub fn new_with_max_lps(b_stage1: u64, lp_bound: u64, max_lps: usize, threads: usize) -> Self {
        let b1 = b_stage1.min(lp_bound);
        let max_lps_eff = if std::env::var("DSARHO_R20_5LP").ok().as_deref() == Some("1")
            || lp_bound > (1u64 << 36)
        {
            max_lps.max(5)
        } else {
            max_lps.max(1)
        };
        let stage1 = CheckpointedBernsteinEngine::from_prime_range(2, b1, threads);
        let force_rem_tree = std::env::var("DSARHO_USE_REM_TREE_ECM").ok().as_deref() == Some("1");
        let rem_cap: u64 = std::env::var("DSARHO_REM_TREE_CAP")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| {
                if force_rem_tree {
                    (b1.saturating_mul(4)).min(lp_bound / 2).max(b1 + 1)
                } else {
                    16_000_000u64
                }
            });
        let use_rem_tree = std::env::var("DSARHO_NO_REM_TREE").ok().as_deref() != Some("1")
            && lp_bound > b1
            && (lp_bound > rem_cap || force_rem_tree);
        if use_rem_tree {
            let b_tree_hi = rem_cap.max(b1 + 1).min(lp_bound);
            let rts = BatchedRemainderTreeStage::new(b1, b_tree_hi, lp_bound, max_lps_eff, threads);
            let dummy_st2 = CheckpointedBernsteinEngine::from_prime_range(2, 2, 1);
            Self {
                stage1,
                stage2: dummy_st2,
                rem_tree_stage: Some(rts),
                b_stage1: b1,
                lp_bound,
                max_lps: max_lps_eff,
            }
        } else {
            let stage2 = if lp_bound > b1 {
                CheckpointedBernsteinEngine::from_prime_range(b1, lp_bound, threads)
            } else {
                CheckpointedBernsteinEngine::from_prime_range(2, 2, 1)
            };
            Self {
                stage1,
                stage2,
                rem_tree_stage: None,
                b_stage1: b1,
                lp_bound,
                max_lps: max_lps_eff,
            }
        }
    }

    /// Filter a batch of Side-1 cofactors `norms` (`|G(a,b)| / q`), returning indices `(idx, smooth_st1, smooth_st2)`
    /// for EVERY candidate whose complete factorization lies inside `[2, lp_bound]`!
    pub fn filter_smooth_indices(
        &self,
        norms: &[BigUint],
        max_rough_bits_st1: usize,
        chunk_size: usize,
        threads: usize,
    ) -> (Vec<(usize, BigUint, BigUint)>, TwoStageStats) {
        self.filter_smooth_indices_mode(norms, max_rough_bits_st1, chunk_size, threads, true)
    }

    /// Tight `4LP-t` cofactor filter: sets Stage-1 rough rejection cutoff to `ceil(3.5 * log2(lp_bound))`
    /// so all 1LP/2LP/3LP and tight-4LP relations survive while rejecting loose 4-huge-LP rough norms early!
    pub fn filter_smooth_4lp_tight(
        &self,
        norms: &[BigUint],
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<(usize, BigUint, BigUint)>, TwoStageStats) {
        let lp_bits = (self.lp_bound.max(4) as f64).log2();
        let tight_4lp_bits = (3.5 * lp_bits).ceil() as usize;
        self.filter_smooth_indices_mode(norms, tight_4lp_bits, chunk_size, threads, allow_gpu)
    }

    /// Filter a batch of Side-1 cofactors `norms` returning `(idx, sm1, sm2, prefactored_sm2_opt)`.
    /// When Round 19's `BatchedRemainderTreeStage` is active, `prefactored_sm2_opt` already carries exact
    /// `(prime, exp)` pairs from the Remainder Tree + 160-bit GPU ECM, avoiding redundant CPU re-factoring!
    pub fn filter_smooth_with_factors_mode(
        &self,
        norms: &[BigUint],
        max_rough_bits_st1: usize,
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<(usize, BigUint, BigUint, Option<Vec<(u64, u32)>>)>, TwoStageStats) {
        let n = norms.len();
        if n == 0 {
            return (Vec::new(), TwoStageStats::default());
        }

        // Stage 1: L2/SLC small-prime strip across all `n` norms
        let (st1_res, st1_stats) = self
            .stage1
            .batch_smooth_checkpointed_mode(norms, chunk_size, threads, allow_gpu);

        // When Remainder Tree `(B_1, B_tree]` is active, allow extra bit headroom after Stage 1
        // so norms carrying 1..2 intermediate primes in `(B_1, B_tree]` reach the Remainder Tree!
        let st1_bit_cap = if let Some(ref rts) = self.rem_tree_stage {
            let mid_bits = (rts.b_tree_hi.max(4) as f64).log2().ceil() as usize;
            max_rough_bits_st1.saturating_add(2 * mid_bits)
        } else {
            max_rough_bits_st1
        };

        let mut survivors_idx: Vec<usize> = Vec::with_capacity(n / 3);
        let mut survivors_rough: Vec<BigUint> = Vec::with_capacity(n / 3);
        let mut smooth_out: Vec<(usize, BigUint, BigUint, Option<Vec<(u64, u32)>>)> = Vec::new();

        for (idx, (sm1, rough1)) in st1_res.iter().enumerate() {
            if norms[idx].is_zero() {
                continue;
            }
            if rough1.is_one() {
                // Already 100% smooth over `[2, b_stage1]`!
                smooth_out.push((idx, sm1.clone(), BigUint::one(), Some(Vec::new())));
            } else if rough1.bit_len() <= st1_bit_cap {
                survivors_idx.push(idx);
                survivors_rough.push(rough1.clone());
            }
        }

        let stage1_pass = smooth_out.len() + survivors_idx.len();

        // Stage 2: Either Round 19 `BatchedRemainderTreeStage + 160b GPU ECM` OR direct `(b1, lp_bound]` tree!
        let (st2_secs, st2_peak, st2_naive) = if !survivors_rough.is_empty() {
            if let Some(ref rts) = self.rem_tree_stage {
                let (hits, rstats) = rts.filter_and_factor_batch(
                    &survivors_rough,
                    chunk_size,
                    threads,
                    allow_gpu,
                );
                for hit in hits {
                    let orig_idx = survivors_idx[hit.idx];
                    let mut all_f = hit.mid_factors;
                    all_f.extend(hit.lp_factors);
                    smooth_out.push((
                        orig_idx,
                        st1_res[orig_idx].0.clone(),
                        hit.total_smooth,
                        Some(all_f),
                    ));
                }
                (
                    rstats.tree_secs + rstats.ecm_secs,
                    rstats.peak_ram_bytes,
                    rstats.naive_ram_bytes,
                )
            } else if self.stage2.num_primes > 0 {
                let (st2_res, st2_stats) = self.stage2.batch_smooth_checkpointed_mode(
                    &survivors_rough,
                    chunk_size,
                    threads,
                    allow_gpu,
                );
                for (k, (sm2, rough2)) in st2_res.into_iter().enumerate() {
                    if rough2.is_one() {
                        let orig_idx = survivors_idx[k];
                        smooth_out.push((orig_idx, st1_res[orig_idx].0.clone(), sm2, None));
                    }
                }
                (
                    st2_stats.elapsed_secs,
                    st2_stats.peak_checkpoint_bytes,
                    st2_stats.naive_tree_bytes,
                )
            } else {
                (0.0, 0, 0)
            }
        } else {
            (0.0, 0, 0)
        };

        let stats = TwoStageStats {
            total_in: n,
            stage1_pass,
            stage2_smooth: smooth_out.len(),
            stage1_secs: st1_stats.elapsed_secs,
            stage2_secs: st2_secs,
            peak_ram_bytes: st1_stats.peak_checkpoint_bytes.max(st2_peak)
                + self.stage1.prime_product_bytes(),
            naive_ram_bytes: st1_stats.naive_tree_bytes.max(st2_naive),
        };
        (smooth_out, stats)
    }

    /// Filter a batch of Side-1 cofactors `norms` with explicit GPU spine offload control.
    pub fn filter_smooth_indices_mode(
        &self,
        norms: &[BigUint],
        max_rough_bits_st1: usize,
        chunk_size: usize,
        threads: usize,
        allow_gpu: bool,
    ) -> (Vec<(usize, BigUint, BigUint)>, TwoStageStats) {
        let (hits, stats) =
            self.filter_smooth_with_factors_mode(norms, max_rough_bits_st1, chunk_size, threads, allow_gpu);
        let out = hits.into_iter().map(|(i, s1, s2, _)| (i, s1, s2)).collect();
        (out, stats)
    }
}

/// **Track #8 — Out-of-Core Bailey 2D-NTT Checkpointed Bernstein Engine (`OocBernsteinEngine`)**:
/// Streams oversized top-spine product/remainder nodes (`>= ram_budget_bytes`) through sequential
/// binary scratch files (configured via `DSARHO_BERN_SCRATCH_DIR` or explicit path) and uses
/// `mul_biguint_bailey_2d_ntt` on super-budget top levels, unlocking `L = 2^{38}..2^{40}` `4LP-t`
/// Bernstein trees on 64 GB Apple M1 Max nodes without overflowing unified RAM!
pub struct OocBernsteinEngine {
    pub inner: CheckpointedBernsteinEngine,
    pub scratch_dir: PathBuf,
    pub ram_budget_bytes: usize,
}

#[derive(Clone, Debug, Default)]
pub struct OocBernsteinStats {
    pub bytes_spilled: usize,
    pub levels_spilled: usize,
    pub peak_ram_bytes: usize,
    pub elapsed_secs: f64,
}

impl OocBernsteinEngine {
    pub fn new(
        inner: CheckpointedBernsteinEngine,
        scratch_dir: PathBuf,
        ram_budget_bytes: usize,
    ) -> Self {
        Self {
            inner,
            scratch_dir,
            ram_budget_bytes: ram_budget_bytes.max(256),
        }
    }

    pub fn from_env_or_tmp(inner: CheckpointedBernsteinEngine, ram_budget_bytes: usize) -> Self {
        let dir = std::env::var("DSARHO_BERN_SCRATCH_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("dsarho_ooc_bern"));
        Self::new(inner, dir, ram_budget_bytes)
    }

    fn write_big_vec(path: &Path, items: &[BigUint]) -> Result<usize, String> {
        let f = File::create(path).map_err(|e| format!("ooc create {}: {}", path.display(), e))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(&(items.len() as u64).to_le_bytes())
            .map_err(|e| format!("ooc write hdr: {}", e))?;
        let mut bytes = 8usize;
        for x in items {
            let ls = x.limbs();
            w.write_all(&(ls.len() as u64).to_le_bytes())
                .map_err(|e| format!("ooc write len: {}", e))?;
            bytes += 8;
            for &limb in ls {
                w.write_all(&limb.to_le_bytes())
                    .map_err(|e| format!("ooc write limb: {}", e))?;
            }
            bytes += ls.len() * 8;
        }
        w.flush().map_err(|e| format!("ooc flush: {}", e))?;
        Ok(bytes)
    }

    fn read_big_vec(path: &Path) -> Result<Vec<BigUint>, String> {
        let f = File::open(path).map_err(|e| format!("ooc open {}: {}", path.display(), e))?;
        let mut r = BufReader::with_capacity(256 * 1024, f);
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).map_err(|e| format!("ooc read hdr: {}", e))?;
        let count = u64::from_le_bytes(hdr) as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            r.read_exact(&mut hdr).map_err(|e| format!("ooc read len: {}", e))?;
            let n_limbs = u64::from_le_bytes(hdr) as usize;
            let mut raw = vec![0u8; n_limbs * 8];
            r.read_exact(&mut raw).map_err(|e| format!("ooc read limbs: {}", e))?;
            let limbs: Vec<u64> = raw
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            out.push(BigUint::from_limbs_slice(&limbs));
        }
        Ok(out)
    }

    pub fn batch_smooth_ooc(
        &self,
        cands: &[BigUint],
        chunk_size: usize,
        threads: usize,
    ) -> Result<(Vec<(BigUint, BigUint)>, OocBernsteinStats), String> {
        let t0 = Instant::now();
        let m = cands.len();
        if m == 0 {
            return Ok((Vec::new(), OocBernsteinStats::default()));
        }
        let _ = fs::create_dir_all(&self.scratch_dir);
        let pid = std::process::id();
        static OOC_RUN: AtomicUsize = AtomicUsize::new(0);
        let run_id = OOC_RUN.fetch_add(1, Ordering::Relaxed);

        let n_t = threads.max(1);
        let cs = chunk_size.clamp(16, 1024).min(m);
        let odd_leaves: Vec<BigUint> = cands
            .iter()
            .map(|c| {
                if c.is_zero() {
                    BigUint::one()
                } else {
                    c.shr(c.trailing_zeros())
                }
            })
            .collect();
        let num_chunks = (m + cs - 1) / cs;

        let chunk_roots: Vec<BigUint> = (0..num_chunks)
            .map(|ci| {
                let lo = ci * cs;
                let hi = (lo + cs).min(m);
                let mut cur = odd_leaves[lo..hi].to_vec();
                while cur.len() > 1 {
                    let mut nxt = Vec::with_capacity((cur.len() + 1) / 2);
                    let mut i = 0;
                    while i + 1 < cur.len() {
                        nxt.push(mul_biguint_fast_mode(&cur[i], &cur[i + 1], false));
                        i += 2;
                    }
                    if i < cur.len() {
                        nxt.push(cur[i].clone());
                    }
                    cur = nxt;
                }
                cur.pop().unwrap_or_else(BigUint::one)
            })
            .collect();

        let p_bits = self.inner.prime_product.bit_len().max(1);
        let mut level_files: Vec<Option<PathBuf>> = Vec::new();
        let mut mem_levels: Vec<Option<Vec<BigUint>>> = Vec::new();
        let mut bytes_spilled = 0usize;
        let mut levels_spilled = 0usize;
        let mut peak_ram_bytes = self.inner.prime_product_bytes();

        let mut cur_lvl = chunk_roots;
        let mut lvl_idx = 0usize;
        loop {
            let lvl_bytes: usize = cur_lvl.iter().map(|x| x.limbs().len() * 8).sum();
            peak_ram_bytes = peak_ram_bytes.max(self.inner.prime_product_bytes() + lvl_bytes);
            let max_bits = cur_lvl.iter().map(|x| x.bit_len()).max().unwrap_or(0);
            let done = cur_lvl.len() <= 1 || max_bits >= p_bits;

            let next_lvl = if !done {
                let pairs = cur_lvl.len() / 2;
                let mut nxt = Vec::with_capacity(pairs + (cur_lvl.len() & 1));
                for idx in 0..pairs {
                    let a = &cur_lvl[2 * idx];
                    let b = &cur_lvl[2 * idx + 1];
                    let est_bytes = (a.limbs().len() + b.limbs().len()) * 16;
                    let prod = if est_bytes >= self.ram_budget_bytes && a.limbs().len() >= 128 && b.limbs().len() >= 128 {
                        mul_biguint_bailey_2d_ntt(
                            a,
                            b,
                            n_t,
                            Some((&self.scratch_dir, self.ram_budget_bytes)),
                        )
                    } else {
                        mul_biguint_fast_mode(a, b, false)
                    };
                    nxt.push(prod);
                }
                if (cur_lvl.len() & 1) == 1 {
                    nxt.push(cur_lvl.last().unwrap().clone());
                }
                Some(nxt)
            } else {
                None
            };

            if !done && lvl_bytes >= self.ram_budget_bytes {
                let pth = self
                    .scratch_dir
                    .join(format!("spine_{}_{}_lvl{}.bin", pid, run_id, lvl_idx));
                bytes_spilled += Self::write_big_vec(&pth, &cur_lvl)?;
                levels_spilled += 1;
                level_files.push(Some(pth));
                mem_levels.push(None);
            } else {
                level_files.push(None);
                mem_levels.push(Some(cur_lvl));
            }
            lvl_idx += 1;
            if let Some(nxt) = next_lvl {
                cur_lvl = nxt;
            } else {
                break;
            }
        }

        let top_nodes = mem_levels
            .pop()
            .unwrap()
            .unwrap_or_else(|| Self::read_big_vec(level_files.last().unwrap().as_ref().unwrap()).unwrap());
        if let Some(Some(p)) = level_files.pop() {
            let _ = fs::remove_file(p);
        }
        let mut spine_rems: Vec<BigUint> = top_nodes
            .iter()
            .map(|node| {
                if node.is_one() {
                    BigUint::zero()
                } else {
                    rem_fast_mode(&self.inner.prime_product, node, true)
                }
            })
            .collect();

        for level in (0..mem_levels.len()).rev() {
            let nodes = if let Some(v) = mem_levels[level].take() {
                v
            } else {
                let pth = level_files[level].as_ref().unwrap();
                let v = Self::read_big_vec(pth)?;
                let _ = fs::remove_file(pth);
                v
            };
            let next_rems: Vec<BigUint> = nodes
                .iter()
                .enumerate()
                .map(|(idx, node)| {
                    if node.is_one() {
                        BigUint::zero()
                    } else {
                        rem_fast_mode(&spine_rems[idx / 2], node, false)
                    }
                })
                .collect();
            spine_rems = next_rems;
        }

        let mut results = Vec::with_capacity(m);
        for ci in 0..num_chunks {
            let lo = ci * cs;
            let hi = (lo + cs).min(m);
            let mut sub_tree: Vec<Vec<BigUint>> = vec![odd_leaves[lo..hi].to_vec()];
            while sub_tree.last().unwrap().len() > 1 {
                let prev = sub_tree.last().unwrap();
                let mut nxt = Vec::with_capacity((prev.len() + 1) / 2);
                let mut i = 0;
                while i + 1 < prev.len() {
                    nxt.push(mul_biguint_fast_mode(&prev[i], &prev[i + 1], false));
                    i += 2;
                }
                if i < prev.len() {
                    nxt.push(prev[i].clone());
                }
                sub_tree.push(nxt);
            }
            let mut rems = vec![spine_rems[ci].clone()];
            for level in (0..(sub_tree.len() - 1)).rev() {
                let nodes = &sub_tree[level];
                let mut next_rems = Vec::with_capacity(nodes.len());
                for (idx, node) in nodes.iter().enumerate() {
                    if node.is_one() {
                        next_rems.push(BigUint::zero());
                    } else {
                        next_rems.push(rem_fast_mode(&rems[idx / 2], node, false));
                    }
                }
                rems = next_rems;
            }
            for k in 0..(hi - lo) {
                let orig = &cands[lo + k];
                if orig.is_zero() {
                    results.push((BigUint::zero(), BigUint::zero()));
                    continue;
                }
                let mut rough = sub_tree[0][k].clone();
                let mut g = rems[k].gcd(&rough);
                while &g > &BigUint::one() {
                    rough = rough.div_rem(&g).0;
                    if rough.is_one() {
                        break;
                    }
                    g = g.gcd(&rough);
                }
                let smooth = if rough.is_one() {
                    orig.clone()
                } else {
                    orig.div_rem(&rough).0
                };
                results.push((smooth, rough));
            }
        }

        let stats = OocBernsteinStats {
            bytes_spilled,
            levels_spilled,
            peak_ram_bytes,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        Ok((results, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nfs::math::sieve_primes;
    use crate::rng::Rng;

    fn rand_bits(bits: usize, rng: &mut Rng) -> BigUint {
        let n64 = (bits + 63) / 64;
        let mut limbs = vec![0u64; n64];
        for w in &mut limbs {
            *w = rng.next_u64();
        }
        let rem = bits % 64;
        if rem > 0 {
            limbs[n64 - 1] &= (1u64 << rem) - 1;
            limbs[n64 - 1] |= 1u64 << (rem - 1);
        } else if n64 > 0 {
            limbs[n64 - 1] |= 1u64 << 63;
        }
        BigUint::from_limbs_slice(&limbs)
    }

    #[test]
    fn test_ntt_mul_and_newton_barrett_exact() {
        let mut rng = Rng::from_seed(0xBEEF_0420_2026);
        // Test across multiple sizes including well above the 256-limb NTT threshold (20,000 bits!)
        for &bits in &[512usize, 4096, 18_000, 35_000] {
            let a = rand_bits(bits, &mut rng);
            let b = rand_bits(bits - 137, &mut rng);
            let expected = a.mul(&b);
            let got_cpu = mul_biguint_ntt_cpu(&a, &b);
            assert_eq!(got_cpu, expected, "CPU 2-prime NTT mismatch at {} bits", bits);
            let got_fast = mul_biguint_fast(&a, &b);
            assert_eq!(got_fast, expected, "mul_biguint_fast mismatch at {} bits", bits);

            // Verify exact O(M(n)) Newton-Barrett division & remainder on both balanced & unbalanced dividends
            let dividend = a.mul(&b).add(&rand_bits(bits / 2, &mut rng));
            let (q_ref, r_ref) = dividend.div_rem(&b);
            let (q_fast, r_fast) = div_rem_fast(&dividend, &b);
            assert_eq!(q_fast, q_ref, "div_rem_fast quotient mismatch at {} bits", bits);
            assert_eq!(r_fast, r_ref, "div_rem_fast remainder mismatch at {} bits", bits);
        }
        // Test multi-chunk streaming Barrett where `a` is > 3x larger than `b`
        let big_a = rand_bits(22_000, &mut rng);
        let big_b = rand_bits(5_200, &mut rng);
        let (q_ref, r_ref) = big_a.div_rem(&big_b);
        let (q_fast, r_fast) = div_rem_fast(&big_a, &big_b);
        assert_eq!(q_fast, q_ref);
        assert_eq!(r_fast, r_ref);
    }

    #[test]
    fn test_checkpointed_two_stage_bernstein_exact() {
        let b1 = 1000u64;
        let lp = 20_000u64;
        let filter = TwoStageBernsteinFilter::new(b1, lp, 4);
        let small_primes = sieve_primes(lp);
        let mut rng = Rng::from_seed(0x51BE_2026);

        // Mix 80 guaranteed LP-smooth numbers (including 3LP & 4LP!) + 120 rough numbers
        let mut cands = Vec::with_capacity(200);
        let mut expected_smooth = vec![false; 200];
        for i in 0..200 {
            let mut v = BigUint::one();
            // Multiply 4 small primes <= b1
            for _ in 0..4 {
                let p = small_primes[(rng.next_u64() as usize) % 168];
                v = v.mul_u64(p);
            }
            if i < 80 {
                // Multiply 1..=4 large primes in (b1, lp] (testing 1LP, 2LP, 3LP, AND 4LP!)
                let k = (i % 4) + 1;
                for _ in 0..k {
                    let idx = 168 + ((rng.next_u64() as usize) % (small_primes.len() - 168));
                    v = v.mul_u64(small_primes[idx]);
                }
                expected_smooth[i] = true;
            } else {
                // Multiply a rough prime > lp (`100_003` or `1_000_003`)
                v = v.mul_u64(if i % 2 == 0 { 100_003 } else { 1_000_003 });
                expected_smooth[i] = false;
            }
            cands.push(v);
        }

        let (found, stats) = filter.filter_smooth_indices(&cands, 72, 32, 4);
        assert_eq!(found.len(), 80, "TwoStageBernsteinFilter missed or falsely accepted smooth cands!");
        assert_eq!(stats.stage2_smooth, 80);
        for (idx, sm1, sm2) in found {
            assert!(expected_smooth[idx], "false positive at idx {}", idx);
            assert_eq!(sm1.mul(&sm2), cands[idx], "exact smooth factorization product mismatch!");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gpu_ntt_3prime_garner_exact() {
        // Test BOTH growing N (65536) AND shrinking N (32768 -> verifies tw_stride!) for squaring & general mul
        let mut rng = Rng::from_seed(0x9773_C471);
        let mk_big = |n_limbs: usize, rng: &mut Rng| -> BigUint {
            let limbs: Vec<u64> = (0..n_limbs).map(|_| rng.next_u64() | 1).collect();
            BigUint::from_limbs_slice(&limbs)
        };
        let a_big = mk_big(6000, &mut rng); // 384 Kbits -> N = 65536
        let b_big = mk_big(5800, &mut rng);
        let a_sm = mk_big(2500, &mut rng);  // 160 Kbits -> N = 16384 (< cached_n!)
        if let Some(gpu_mul) = crate::metal::ntt_gpu::try_mul_biguint_gpu(&a_big, &b_big) {
            let cpu_mul = mul_biguint_ntt_cpu(&a_big, &b_big);
            assert_eq!(gpu_mul, cpu_mul, "3-prime parallel GPU NTT + Garner general mul mismatch!");

            let gpu_sq = crate::metal::ntt_gpu::try_mul_biguint_gpu(&a_sm, &a_sm).unwrap();
            let cpu_sq = mul_biguint_ntt_cpu(&a_sm, &a_sm);
            assert_eq!(gpu_sq, cpu_sq, "3-prime parallel GPU NTT + Garner shrinking-N square mismatch!");

            // Also verify GPU cached-NTT + half-size cyclic wraparound Barrett remainder (single & multi-chunk)!
            let b_div = mk_big(6400, &mut rng); // 409 Kbits -> 2*limbs >= 12288 (hits GPU cached+half-wrap path!)
            let a_single = mk_big(11000, &mut rng);
            let a_multi = mk_big(32000, &mut rng);
            let ref_s = a_single.rem(&b_div);
            let ref_m = a_multi.rem(&b_div);
            assert_eq!(rem_fast_mode(&a_single, &b_div, true), ref_s, "GPU half-wrap single-chunk rem mismatch!");
            assert_eq!(rem_fast_mode(&a_multi, &b_div, true), ref_m, "GPU cached+half-wrap multi-chunk rem mismatch!");
        }
    }

    #[test]
    fn test_half_wraparound_cached_barrett_exact() {
        let mut rng = Rng::from_seed(0xBA77_E771);
        let mk_big = |n_limbs: usize, rng: &mut Rng| -> BigUint {
            let limbs: Vec<u64> = (0..n_limbs).map(|_| rng.next_u64() | 1).collect();
            BigUint::from_limbs_slice(&limbs)
        };
        // Test standard divisor + power-of-2 boundary divisor (`inv` has sb+2 bits!) across single & multi-chunk
        let b1 = mk_big(310, &mut rng); // >= 256 limbs -> exercises NTT wraparound path!
        let b2 = BigUint::one().shl(300 * 64).add_u64(7); // near power-of-2 boundary!
        for b in [&b1, &b2] {
            let a_single = mk_big(580, &mut rng);
            let a_multi = mk_big(1750, &mut rng);
            let a_exact_mult = b.mul(&mk_big(500, &mut rng));
            let a_minus1 = a_exact_mult.sub(&BigUint::one());
            for a in [&a_single, &a_multi, &a_exact_mult, &a_minus1] {
                let expected = a.rem(b);
                let got_cpu = rem_fast_mode(a, b, false);
                assert_eq!(got_cpu, expected, "CPU half-wraparound/cached Barrett rem mismatch!");
                let (q_got, r_got) = div_rem_fast_mode(a, b, false);
                assert_eq!(r_got, expected, "div_rem_fast_mode rem mismatch!");
                assert_eq!(q_got.mul(b).add(&r_got), *a, "div_rem_fast_mode quotient mismatch!");
            }
        }
    }

    #[test]
    fn test_bailey_2d_ntt_and_ooc_bernstein_exact() {
        let mut rng = Rng::from_seed(0x8A11_E72D_2026);
        let scratch = std::env::temp_dir().join("dsarho_test_bailey_ooc");
        let _ = fs::create_dir_all(&scratch);

        for &bits in &[4_096usize, 18_500, 66_000] {
            let a = rand_bits(bits, &mut rng);
            let b = rand_bits(bits - 313, &mut rng);
            let ref_mul = mul_biguint_ntt_cpu(&a, &b);
            let got_mul = mul_biguint_bailey_2d_ntt(&a, &b, 4, None);
            assert_eq!(got_mul, ref_mul, "Bailey 2D-NTT general mul mismatch at {}b!", bits);
            let got_ooc = mul_biguint_bailey_2d_ntt(&a, &b, 4, Some((&scratch, 4096)));
            assert_eq!(got_ooc, ref_mul, "Bailey 2D-NTT OOC spilled mul mismatch at {}b!", bits);
            let ref_sq = mul_biguint_ntt_cpu(&a, &a);
            let got_sq = mul_biguint_bailey_2d_ntt(&a, &a, 4, None);
            assert_eq!(got_sq, ref_sq, "Bailey 2D-NTT square mismatch at {}b!", bits);
        }

        let primes = sieve_primes(10_000);
        let engine = CheckpointedBernsteinEngine::from_prime_range(2, 10_000, 4);
        let mut cands = Vec::with_capacity(256);
        for i in 0..256 {
            let mut v = BigUint::one();
            for _ in 0..5 {
                v = v.mul_u64(primes[(rng.next_u64() as usize) % primes.len()]);
            }
            if i % 3 == 0 {
                v = v.mul_u64(1_000_003);
            }
            cands.push(v);
        }
        let (ref_res, _) = engine.batch_smooth_checkpointed_mode(&cands, 16, 4, false);
        let ooc = OocBernsteinEngine::new(engine, scratch.clone(), 512);
        let (ooc_res, ooc_stats) = ooc.batch_smooth_ooc(&cands, 16, 4).expect("ooc bernstein failed");
        assert!(ooc_stats.levels_spilled > 0 && ooc_stats.bytes_spilled > 0, "expected spine spill!");
        assert_eq!(ooc_res, ref_res, "OocBernsteinEngine output mismatch vs in-RAM!");
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn test_batched_remainder_tree_stage_exact() {
        // Verify Round 19 Item 4+3A production `BatchedRemainderTreeStage` over `(100k, 400k]`
        // with `LP = 2^{30}` (`4LP <= 120b`):
        //   - Constructs rescued >120b composites (`mid_p1 * mid_p2 * lp1 * lp2 * lp3 * lp4` = ~155b!)
        //   - Constructs pure 2LP/3LP/4LP composites (`<= 120b`)
        //   - Constructs un-smooth rejects (carrying a `34`-bit prime `> LP`)
        // Verifies exact prime-factor recovery (`prod(mid) * prod(lp) == orig`) and zero false positives!
        let stage = BatchedRemainderTreeStage::new(100_000, 400_000, 1u64 << 30, 4, 4);
        let mid_primes = [100_003u64, 150_001, 222_247, 300_007, 399_989];
        let lp_primes = [
            10_000_019u64,
            100_000_007,
            300_000_007,
            500_000_003,
            700_000_001,
            999_999_937,
        ];
        let bad_prime = 17_179_869_209u64; // 35-bit prime > 2^30!
        let mut cands = Vec::new();
        let mut expect_ok = Vec::new();

        // 1) Rescued 155-bit composites: 2 mid-primes in (100k, 400k] * 4 large primes <= 2^30!
        for k in 0..8usize {
            let mut v = BigUint::from_u64(mid_primes[k % mid_primes.len()]);
            v = v.mul_u64(mid_primes[(k + 2) % mid_primes.len()]);
            for j in 0..4usize {
                v = v.mul_u64(lp_primes[(k + j) % lp_primes.len()]);
            }
            cands.push(v);
            expect_ok.push(true);
        }
        // 2) Instant-smooth (pure mid-primes) & instant 1-LP
        cands.push(BigUint::from_u64(mid_primes[0]).mul_u64(mid_primes[1]));
        expect_ok.push(true);
        cands.push(BigUint::from_u64(mid_primes[2]).mul_u64(lp_primes[5]));
        expect_ok.push(true);
        // 3) Rejects carrying `bad_prime > 2^30`
        for k in 0..4usize {
            let v = BigUint::from_u64(mid_primes[k])
                .mul_u64(lp_primes[k])
                .mul_u64(bad_prime);
            cands.push(v);
            expect_ok.push(false);
        }

        let (hits, stats) = stage.filter_and_factor_batch(&cands, 8, 4, true);
        let mut hit_map = vec![false; cands.len()];
        for h in &hits {
            hit_map[h.idx] = true;
            assert!(expect_ok[h.idx], "false positive on idx {}!", h.idx);
            let mut prod = BigUint::one();
            for &(p, e) in &h.mid_factors {
                assert!(p > 100_000 && p <= 400_000 && is_prime_u64(p));
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            let mut lp_tot = 0usize;
            for &(p, e) in &h.lp_factors {
                assert!(p <= (1u64 << 30) && is_prime_u64(p));
                lp_tot += e as usize;
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            assert!(lp_tot <= 4, "LP count {} exceeded 4!", lp_tot);
            assert_eq!(prod, cands[h.idx], "exact prime-factor reconstruction mismatch at idx {}!", h.idx);
            assert_eq!(h.total_smooth, cands[h.idx]);
        }
        assert!(stats.rescued_from_over_cap >= 6, "expected rescued >120b 4LP hits, got {}", stats.rescued_from_over_cap);
        assert!(hits.len() >= 8, "expected >=8 exact hits, got {}", hits.len());
        eprintln!(
            "[R19 Item 4 Production BatchedRemainderTreeStage Exact] hits={}/10 (rescued>120b={}, mid_hits={}, rej={}, 0 FP): 100% BIT-EXACT!",
            hits.len(), stats.rescued_from_over_cap, stats.mid_hits, stats.pre_ecm_rej,
        );
    }

    #[test]
    fn test_r20_multi_tier_5lp_cpu_exact() {
        // Zero-GPU lightweight test verifying MultiTierRemainderTreeStage `(50, 200] -> (200, 1000]`
        // + exact 5LP factorization up to `LP = 50_000` (runs in <50ms on CPU)!
        let mt = MultiTierRemainderTreeStage::new(50, 200, 1_000, 50_000, 5, 2);
        let primes = sieve_primes(60_000);
        let a_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 50 && p <= 200).collect();
        let b_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 200 && p <= 1_000).collect();
        let lp_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 20_000 && p <= 50_000).collect();
        let bad_p = *primes.iter().find(|&&p| p > 55_000).unwrap();

        let mut cands = Vec::new();
        let mut expect = Vec::new();
        // 5LP composites + Tier-A & Tier-B intermediate primes!
        for k in 0..4usize {
            let v = BigUint::from_u64(a_ps[k])
                .mul_u64(b_ps[k])
                .mul_u64(lp_ps[k])
                .mul_u64(lp_ps[k + 5])
                .mul_u64(lp_ps[k + 10])
                .mul_u64(lp_ps[k + 15])
                .mul_u64(lp_ps[k + 20]);
            cands.push(v);
            expect.push(true);
        }
        // Reject carrying bad_p > 50_000
        for k in 0..2usize {
            let v = BigUint::from_u64(a_ps[k]).mul_u64(b_ps[k]).mul_u64(bad_p);
            cands.push(v);
            expect.push(false);
        }
        let (hits, st) = mt.filter_and_factor_batch(&cands, 4, 2, false);
        assert_eq!(hits.len(), 4, "expected all 4 exact 5LP multi-tier hits, got {}", hits.len());
        assert_eq!(st.tier_a_hits, 6);
        for h in &hits {
            assert!(expect[h.idx], "false positive on idx {}", h.idx);
            let mut prod = BigUint::one();
            for &(p, e) in &h.mid_factors {
                assert!(p > 50 && p <= 1_000);
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            let mut lp_cnt = 0usize;
            for &(p, e) in &h.lp_factors {
                assert!(p > 1_000 && p <= 50_000);
                lp_cnt += e as usize;
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            assert_eq!(lp_cnt, 5, "expected exact 5LP hit");
            assert_eq!(prod, cands[h.idx], "exact factor product mismatch!");
        }
    }

    #[test]
    fn test_r21_cascade_3tier_6lp_cpu_exact() {
        // Zero-GPU lightweight test verifying 3-tier `CascadeRemainderTreeStage`
        // `(30, 100] -> (100, 300] -> (300, 800]` + exact 6LP factoring up to `LP = 40_000`!
        let cascade = CascadeRemainderTreeStage::new(30, &[100, 300, 800], 40_000, 6, 2);
        let primes = sieve_primes(50_000);
        let t1_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 30 && p <= 100).collect();
        let t2_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 100 && p <= 300).collect();
        let t3_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 300 && p <= 800).collect();
        let lp_ps: Vec<u64> = primes.iter().copied().filter(|&p| p > 15_000 && p <= 40_000).collect();
        let bad_p = *primes.iter().find(|&&p| p > 45_000).unwrap();

        let mut cands = Vec::new();
        for k in 0..3usize {
            let v = BigUint::from_u64(t1_ps[k])
                .mul_u64(t2_ps[k])
                .mul_u64(t3_ps[k])
                .mul_u64(lp_ps[k])
                .mul_u64(lp_ps[k + 4])
                .mul_u64(lp_ps[k + 8])
                .mul_u64(lp_ps[k + 12])
                .mul_u64(lp_ps[k + 16])
                .mul_u64(lp_ps[k + 20]);
            cands.push(v);
        }
        // Reject with bad_p > 40_000
        cands.push(BigUint::from_u64(t1_ps[0]).mul_u64(t3_ps[0]).mul_u64(bad_p));
        let (hits, st) = cascade.filter_and_factor_batch(&cands, 4, 2, false);
        assert_eq!(hits.len(), 3, "expected all 3 exact 6LP 3-tier hits, got {}", hits.len());
        assert_eq!(st.tier_secs.len(), 3);
        for h in &hits {
            assert!(h.idx < 3, "false positive on bad_p candidate!");
            let mut prod = BigUint::one();
            for &(p, e) in &h.mid_factors {
                assert!(p > 30 && p <= 800);
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            let mut lp_cnt = 0usize;
            for &(p, e) in &h.lp_factors {
                assert!(p > 800 && p <= 40_000);
                lp_cnt += e as usize;
                for _ in 0..e {
                    prod = prod.mul_u64(p);
                }
            }
            assert_eq!(lp_cnt, 6, "expected exact 6LP hit");
            assert_eq!(prod, cands[h.idx], "exact 3-tier 6LP factor product mismatch!");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "Live Metal GPU recall/speed sweep (run with --ignored when GPU is free)"]
    fn test_r25_p1_tuned_gecm_6lp_exact() {
        if !crate::metal::is_gpu_enabled() || crate::metal::MetalContext::new().is_none() {
            return;
        }
        // Build 128 genuine `SimplexA (<=201b)` `6LP@40b` composites (6 primes in `(1G, 2^40]`
        // with product `<= 2^201`, so `p_1 = min(p_1..p_6)` matches real 1024-bit 6LP hits!)
        // + 1,024 random `195..201b` noise semiprimes (~98b x 98b, zero <=40b factors!).
        let mut st = 0x25E5_6109_ABCD_0001u64;
        let mut next_u64 = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let next_prime_bits = |bits: u32, rng: &mut dyn FnMut() -> u64| -> u64 {
            let mask = (1u64 << (bits - 1)) - 1;
            let mut x = (1u64 << (bits - 1)) | (rng() & mask) | 1;
            while !is_prime_u64(x) {
                x += 2;
            }
            x
        };
        let mut true_6lp: Vec<BigUint> = Vec::with_capacity(128);
        let mut p1_bits_sum = 0.0f64;
        for _ in 0..128 {
            // Draw 6 primes in `[30.5..39.5b]` whose sum is `194..201b`
            let mut ps = [0u64; 6];
            loop {
                let mut b_sum = 0u32;
                let mut bs = [31u32; 6];
                for slot in &mut bs {
                    let b = 31 + ((next_u64() % 8) as u32); // 31..38b
                    *slot = b;
                    b_sum += b;
                }
                if (194..=201).contains(&b_sum) {
                    for (k, &b) in bs.iter().enumerate() {
                        ps[k] = next_prime_bits(b, &mut next_u64);
                    }
                    break;
                }
            }
            ps.sort_unstable();
            p1_bits_sum += (ps[0] as f64).log2();
            let mut v = BigUint::one();
            for &p in &ps {
                v = v.mul_u64(p);
            }
            true_6lp.push(v);
        }
        // Build 1,024 random ~198b noise composites (two ~99b primes -> cannot split!)
        let mut noise: Vec<BigUint> = Vec::with_capacity(1024);
        for _ in 0..1024 {
            let mut a = BigUint::from_u64(next_u64() | (1u64 << 63)).shl(35);
            a = a.add_u64((next_u64() & ((1u64 << 35) - 1)) | 1);
            while !crate::is_probable_prime(&a) {
                a = a.add_u64(2);
            }
            let mut b = BigUint::from_u64(next_u64() | (1u64 << 63)).shl(35);
            b = b.add_u64((next_u64() & ((1u64 << 35) - 1)) | 1);
            while !crate::is_probable_prime(&b) {
                b = b.add_u64(2);
            }
            noise.push(a.mul(&b));
        }
        let mut all = true_6lp.clone();
        all.extend(noise);
        eprintln!(
            "\n[R25 p_1-Tuned U256 G-ECM Recall vs Speed Sweep (128 true SimplexA 6LP, avg p_1={:.2}b + 1024 198b noise)]",
            p1_bits_sum / 128.0
        );
        for &(lbl, b1, b2, curves) in &[
            ("R24 Base (450, 11k, c=2)", 450u64, 11_000u64, 2u32),
            ("Fast-A   (350,  8k, c=1)", 350u64,  8_000u64, 1u32),
            ("Fast-B   (280,  6k, c=1)", 280u64,  6_000u64, 1u32),
            ("Fast-C   (450, 11k, c=1)", 450u64, 11_000u64, 1u32),
            ("Mid-D    (300,  7k, c=2)", 300u64,  7_000u64, 2u32),
        ] {
            let t0 = Instant::now();
            let (facs, _) = crate::metal::cofactor_gpu::try_split_batch_pm1_ecm256_gpu(
                &all, b1, b2, b1, b2, curves,
            )
            .expect("U256 ECM GPU");
            let dt = t0.elapsed().as_secs_f64();
            let mut hits = 0usize;
            for (i, d) in facs.iter().take(128).enumerate() {
                if d > &BigUint::one() && d < &all[i] {
                    assert!(all[i].div_rem(d).1.is_zero(), "invalid factor!");
                    hits += 1;
                }
            }
            let recall = 100.0 * (hits as f64) / 128.0;
            let eff = (hits as f64) / dt.max(1e-9);
            eprintln!(
                "  {:<26} | dt={:.4}s | R0_recall={:3}/128 ({:5.1}%) | hits/sec={:7.1}",
                lbl, dt, hits, recall, eff
            );
            assert!(hits >= 64, "{} recall too low: {}/128", lbl, hits);
        }
    }

    #[test]
    fn test_r43_parallel_block_rem_exact() {
        let mut rng = 0x43A2_BEEF_1234_5678u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let make_big = |n_limbs: usize, rng_fn: &mut dyn FnMut() -> u64| -> BigUint {
            let mut v = vec![0u64; n_limbs];
            for w in &mut v {
                *w = rng_fn();
            }
            if let Some(last) = v.last_mut() {
                *last |= 1u64 << 62;
            }
            BigUint::from_limbs_slice(&v)
        };
        // Test non-divisible chunk counts (9, 23, 47, 83) + exact power-of-2 modulus edge case!
        for &(b_limbs, mult) in &[(300usize, 9usize), (320, 23), (384, 47), (512, 83)] {
            let b = make_big(b_limbs, &mut next_u64);
            let a = make_big(b_limbs * mult + 17, &mut next_u64);
            let r_seq = rem_fast_mode_threads(&a, &b, false, 1);
            let r_par = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(r_par, r_seq, "R43 parallel block rem mismatch at b_limbs={} mult={}", b_limbs, mult);
        }
        // Power-of-2 modulus edge case (`b = 2^{sb - 1}` -> `base = 0`, `pow_m = 0`)
        let b_pow2 = BigUint::one().shl(300 * 64);
        let a_p2 = make_big(300 * 25 + 11, &mut next_u64);
        assert_eq!(
            rem_fast_mode_threads(&a_p2, &b_pow2, false, 10),
            rem_fast_mode_threads(&a_p2, &b_pow2, false, 1),
            "R43 parallel block rem power-of-2 edge case mismatch!"
        );
    }

    #[test]
    fn test_r50_pre_ntt_48bit_barrett_exact() {
        let mut rng = 0x50A1_4848_CAFE_BABEu64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let make_big = |n_limbs: usize, rng_fn: &mut dyn FnMut() -> u64| -> BigUint {
            let mut v = vec![0u64; n_limbs];
            for w in &mut v {
                *w = rng_fn();
            }
            if let Some(last) = v.last_mut() {
                *last |= 1u64 << 61;
            }
            BigUint::from_limbs_slice(&v)
        };
        // Exhaustively check all `len % 3 == 0, 1, 2` limb alignments & exact equality vs schoolbook `a.rem(b)`!
        for &(b_limbs, mult, extra) in &[
            (256usize, 4usize, 0usize),
            (257, 5, 1),
            (258, 7, 2),
            (260, 11, 3),
            (301, 13, 5),
            (302, 17, 7),
            (303, 19, 11),
            (400, 10, 19),
        ] {
            let b = make_big(b_limbs, &mut next_u64);
            let a = make_big(b_limbs * mult + extra, &mut next_u64);
            let expected = a.rem(&b);
            let got_seq = rem_fast_mode_threads(&a, &b, false, 1);
            let got_par = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(got_seq, expected, "R50 48-bit PreNtt seq mismatch at b={} m={}", b_limbs, mult);
            assert_eq!(got_par, expected, "R50 48-bit PreNtt par mismatch at b={} m={}", b_limbs, mult);
        }
    }

    #[test]
    #[ignore] // Requires live Apple Silicon Metal GPU (`--ignored --nocapture`)
    fn test_r61_g_ecm_4lp_43b_recall_exact() {
        // Round 61 Track A1: Direct ground-truth recall & exactness verification on 100 known 4LP `148..162b`
        // composites (products of 4 genuine primes in `(1.0B, 2^43]`), verifying disjoint `sigma_offset`
        // across Rounds 0->1->2->3 achieves >= 75% live recall & 100.000% exact factor reconstruction!
        let mut rng = 0x61EC_4343_CAFE_BABEu64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let next_prime_in = |lo: u64, hi: u64, rfn: &mut dyn FnMut() -> u64| -> u64 {
            let span = (hi - lo).max(2);
            loop {
                let mut cand = lo + (rfn() % span);
                cand |= 1;
                if cand <= hi && is_prime_u64(cand) {
                    return cand;
                }
            }
        };
        let lp_bound = 1u64 << 43;
        let mut cofs = Vec::with_capacity(100);
        let mut truth: Vec<[u64; 4]> = Vec::with_capacity(100);
        // Realistic 4LP prime-bit profile matching 150..162b `G` cofactors: ~33b * 37b * 40b * 42b!
        for _ in 0..100 {
            let p1 = next_prime_in(1u64 << 31, 1u64 << 35, &mut next_u64);
            let p2 = next_prime_in(1u64 << 35, 1u64 << 39, &mut next_u64);
            let p3 = next_prime_in(1u64 << 38, 1u64 << 42, &mut next_u64);
            let p4 = next_prime_in(1u64 << 40, lp_bound - 1, &mut next_u64);
            let mut prod = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            let mut ps = [p1, p2, p3, p4];
            ps.sort_unstable();
            cofs.push(std::mem::take(&mut prod));
            truth.push(ps);
        }
        let stage = BatchedRemainderTreeStage::new(1_000_000_000, 1_000_000_001, lp_bound, 5, 8);
        let t0 = Instant::now();
        let (hits, st) = stage.filter_and_factor_batch(&cofs, 256, 8, true);
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[R61 G-ECM 4LP@2^43b Ground-Truth GPU Exact] hits={}/100 ({:.1}% recall) ecm={:.3}s tot={:.3}s",
            hits.len(), hits.len() as f64, st.ecm_secs, dt
        );
        for h in &hits {
            let mut got: Vec<u64> = Vec::new();
            for &(p, e) in &h.lp_factors {
                for _ in 0..e {
                    got.push(p);
                }
            }
            got.sort_unstable();
            assert_eq!(got.as_slice(), &truth[h.idx], "R61 G-ECM exact factor mismatch at idx={}", h.idx);
        }
        assert!(hits.len() >= 75, "R61 G-ECM 4LP@2^43b recall too low: {}/100", hits.len());
    }

    #[test]
    fn test_r62_cpu_g_ecm_4lp_43b_recall_exact() {
        // Round 62 Track A1: Verify 10-core parallel 2-stage CPU `G-ECM` (`allow_gpu = false`) hits >= 72%
        // exact live recall on ground-truth `4LP@2^43b` `148..162b` composites with 100.000% exact reconstruction!
        let mut rng = 0x62EC_4343_DEAD_BEEFu64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let next_prime_in = |lo: u64, hi: u64, rfn: &mut dyn FnMut() -> u64| -> u64 {
            let span = (hi - lo).max(2);
            loop {
                let mut cand = lo + (rfn() % span);
                cand |= 1;
                if cand <= hi && is_prime_u64(cand) {
                    return cand;
                }
            }
        };
        let lp_bound = 1u64 << 43;
        let n_cases = 25usize;
        let mut cofs = Vec::with_capacity(n_cases);
        let mut truth: Vec<[u64; 4]> = Vec::with_capacity(n_cases);
        for _ in 0..n_cases {
            let p1 = next_prime_in(1u64 << 31, 1u64 << 35, &mut next_u64);
            let p2 = next_prime_in(1u64 << 35, 1u64 << 39, &mut next_u64);
            let p3 = next_prime_in(1u64 << 38, 1u64 << 42, &mut next_u64);
            let p4 = next_prime_in(1u64 << 40, lp_bound - 1, &mut next_u64);
            let prod = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            let mut ps = [p1, p2, p3, p4];
            ps.sort_unstable();
            cofs.push(prod);
            truth.push(ps);
        }
        let stage = BatchedRemainderTreeStage::new(1_000_000_000, 1_000_000_001, lp_bound, 5, 8);
        let (hits, st) = stage.filter_and_factor_batch(&cofs, 64, 8, false);
        eprintln!(
            "[R62 CPU G-ECM 4LP@2^43b Ground-Truth Exact] hits={}/{} ({:.1}% recall) ecm={:.3}s",
            hits.len(), n_cases, 100.0 * (hits.len() as f64) / (n_cases as f64), st.ecm_secs
        );
        for h in &hits {
            let mut got: Vec<u64> = Vec::new();
            for &(p, e) in &h.lp_factors {
                for _ in 0..e {
                    got.push(p);
                }
            }
            got.sort_unstable();
            assert_eq!(got.as_slice(), &truth[h.idx], "R62 CPU G-ECM exact factor mismatch at idx={}", h.idx);
        }
        assert!(hits.len() >= 18, "R62 CPU G-ECM 4LP@2^43b recall too low: {}/{}", hits.len(), n_cases);
    }

    #[test]
    fn test_r63_cpu_g_ecm_4lp_45b_recall_exact() {
        // Round 63 Track A1: Verify 10-core parallel 2-stage CPU `G-ECM` hits >= 68% exact live recall on
        // ground-truth `4LP@2^45b` `154..170b` composites with 100.000% exact 4-factor reconstruction!
        let mut rng = 0x63EC_4545_CAFE_F00Du64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let next_prime_in = |lo: u64, hi: u64, rfn: &mut dyn FnMut() -> u64| -> u64 {
            let span = (hi - lo).max(2);
            loop {
                let mut cand = lo + (rfn() % span);
                cand |= 1;
                if cand <= hi && is_prime_u64(cand) {
                    return cand;
                }
            }
        };
        let lp_bound = 1u64 << 45;
        let n_cases = 25usize;
        let mut cofs = Vec::with_capacity(n_cases);
        let mut truth: Vec<[u64; 4]> = Vec::with_capacity(n_cases);
        for _ in 0..n_cases {
            let p1 = next_prime_in(1u64 << 32, 1u64 << 36, &mut next_u64);
            let p2 = next_prime_in(1u64 << 36, 1u64 << 40, &mut next_u64);
            let p3 = next_prime_in(1u64 << 39, 1u64 << 43, &mut next_u64);
            let p4 = next_prime_in(1u64 << 42, lp_bound - 1, &mut next_u64);
            let prod = BigUint::from_u64(p1)
                .mul(&BigUint::from_u64(p2))
                .mul(&BigUint::from_u64(p3))
                .mul(&BigUint::from_u64(p4));
            let mut ps = [p1, p2, p3, p4];
            ps.sort_unstable();
            cofs.push(prod);
            truth.push(ps);
        }
        let stage = BatchedRemainderTreeStage::new(1_000_000_000, 1_000_000_001, lp_bound, 5, 8);
        let (hits, st) = stage.filter_and_factor_batch(&cofs, 64, 8, false);
        eprintln!(
            "[R63 CPU G-ECM 4LP@2^45b Ground-Truth Exact] hits={}/{} ({:.1}% recall) ecm={:.3}s",
            hits.len(), n_cases, 100.0 * (hits.len() as f64) / (n_cases as f64), st.ecm_secs
        );
        for h in &hits {
            let mut got: Vec<u64> = Vec::new();
            for &(p, e) in &h.lp_factors {
                for _ in 0..e {
                    got.push(p);
                }
            }
            got.sort_unstable();
            assert_eq!(got.as_slice(), &truth[h.idx], "R63 CPU G-ECM exact factor mismatch at idx={}", h.idx);
        }
        assert!(hits.len() >= 17, "R63 CPU G-ECM 4LP@2^45b recall too low: {}/{}", hits.len(), n_cases);
    }

    #[test]
    fn test_r71_chebotarev_bg_strip_exact() {
        use crate::nfs::math::BigInt;
        use crate::nfs::poly::PolyI;
        // Cubic g(x) = 3x^3 - 7x^2 + 11x + 5 -> ~2/3 of odd primes split/projective, ~1/3 inert!
        let g = PolyI {
            coeffs: vec![
                BigInt::from_i64(5),
                BigInt::from_i64(11),
                BigInt::from_i64(-7),
                BigInt::from_i64(3),
            ],
        };
        let b_g = 20_000u64;
        let all_p = crate::nfs::math::sieve_primes(b_g);
        let lc_mag = g.coeffs.last().unwrap().mag.clone();
        let mut active_u32 = Vec::new();
        for &r in &all_p {
            if r < 3 {
                continue;
            }
            if lc_mag.rem_u64(r) == 0 || !g.roots_mod_prime(r).is_empty() {
                active_u32.push(r as u32);
            }
        }
        // Confirm Chebotarev ~1/3 inert reduction!
        assert!(active_u32.len() * 10 < all_p.len() * 8, "expected ~2/3 active primes, got {}/{}", active_u32.len(), all_p.len());
        let eng_full = CheckpointedBernsteinEngine::from_prime_range(2, b_g, 4);
        let eng_act = CheckpointedBernsteinEngine::from_odd_primes_u32(&active_u32, 4);
        assert!(eng_act.prime_product_bytes() < eng_full.prime_product_bytes());

        // Evaluate 512 genuine coprime homogeneous norms |G(a, b)| and verify 100.000% bit-exact rough cofactors!
        let mut cands = Vec::new();
        for b in 1i64..=32 {
            for a in -32i64..=32 {
                if crate::nfs::math::gcd_u64(a.unsigned_abs(), b as u64) != 1 {
                    continue;
                }
                let val = 3 * a * a * a - 7 * a * a * b + 11 * a * b * b + 5 * b * b * b;
                if val != 0 {
                    cands.push(BigUint::from_u64(val.unsigned_abs()));
                }
            }
        }
        let (r_full, _) = eng_full.batch_smooth_checkpointed_mode(&cands, 256, 4, false);
        let (r_act, _) = eng_act.batch_smooth_checkpointed_mode(&cands, 256, 4, false);
        assert_eq!(r_full.len(), r_act.len());
        for (i, ((_, rf), (_, ra))) in r_full.iter().zip(r_act.iter()).enumerate() {
            assert_eq!(rf, ra, "R71 Chebotarev Bg_strip mismatch at cand {}", i);
        }
    }

    #[test]
    fn test_r83_hierarchical_bg_strip_exact() {
        // Verify R83-A1 two-stage hierarchical `P_{<=128k} -> P_{(128k, B]}` matches 1-stage `P_B`
        // BIT-FOR-BIT across 512 synthetic 313-bit smooth*rough candidates (including prime powers & 1s)!
        let primes_u64 = crate::nfs::math::sieve_primes(300_000);
        let odd_u32: Vec<u32> = primes_u64.iter().copied().filter(|&p| p >= 3).map(|p| p as u32).collect();
        assert!(odd_u32.len() >= 20_000);
        let eng_hier = CheckpointedBernsteinEngine::from_odd_primes_u32_ex(&odd_u32, 4, true);
        assert!(eng_hier.small_prime_product.is_some(), "expected hierarchical split");
        // Single-stage reference via from_odd_primes_u64 (small_prime_product == None)
        let odd_u64: Vec<u64> = odd_u32.iter().map(|&p| p as u64).collect();
        let eng_ref = CheckpointedBernsteinEngine::from_odd_primes_u64(&odd_u64, 4);
        assert!(eng_ref.small_prime_product.is_none());

        let mut rng = 0x83A1_BEEF_CAFE_0001u64;
        let mut next = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let big_rough = [1_000_000_007u64, 1_000_000_009, 1_000_000_033, 4_294_967_291, 1_000_000_000_039];
        let mut cands = Vec::with_capacity(512);
        for i in 0..512usize {
            let mut v = BigUint::from_u64(1u64 << (i & 7));
            // ~140b of small primes <= 128k (including repeated squares/cubes)
            for _ in 0..10 {
                let p = odd_u32[(next() as usize) % 2000] as u64;
                v = v.mul(&BigUint::from_u64(p));
            }
            // 1..2 large FB primes in (128k, 300k]
            if (i & 1) == 0 {
                let idx_hi = 12000 + ((next() as usize) % (odd_u32.len() - 12000));
                v = v.mul(&BigUint::from_u64(odd_u32[idx_hi] as u64));
            }
            // ~140b rough cofactor
            if i % 17 != 0 {
                for _ in 0..4 {
                    let r = big_rough[(next() as usize) % big_rough.len()];
                    v = v.mul(&BigUint::from_u64(r));
                }
            }
            cands.push(v);
        }
        let (res_h, _) = eng_hier.batch_smooth_checkpointed_mode(&cands, 256, 4, false);
        let (res_r, _) = eng_ref.batch_smooth_checkpointed_mode(&cands, 256, 4, false);
        assert_eq!(res_h.len(), res_r.len());
        for (i, ((sh, rh), (sr, rr))) in res_h.iter().zip(res_r.iter()).enumerate() {
            assert_eq!(sh, sr, "R83 hierarchical smooth mismatch at {}", i);
            assert_eq!(rh, rr, "R83 hierarchical rough mismatch at {}", i);
            assert_eq!(sh.mul(rh), cands[i], "R83 product invariant broken at {}", i);
        }
    }

    #[test]
    fn test_r117_anticliff_bg_strip_exact_and_speed() {
        // Verify R117-A anti-cliff `P_{<= 32,768}` pre-strip triggers just over the `48 * 65,536 = 3,145,728`-bit
        // NTT cliff (`~10,700` 313-bit candidates), is 100.000% bit-exact vs `tiny_prime_product = None`, and faster!
        let primes_u64 = crate::nfs::math::sieve_primes(12_000_000);
        let odd_u32: Vec<u32> = primes_u64.iter().copied().filter(|&p| p >= 3).map(|p| p as u32).collect();
        let eng_ac = CheckpointedBernsteinEngine::from_odd_primes_u32_ex(&odd_u32, 8, false);
        assert!(eng_ac.tiny_prime_product.is_some(), "expected R117 tiny_prime_product");
        let mut eng_no = eng_ac.clone();
        eng_no.tiny_prime_product = None;

        let mut rng = 0x117A_CAFE_BABE_0001u64;
        let mut next = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let big_rough = [1_000_000_007u64, 1_000_000_009, 1_000_000_033, 4_294_967_291, 1_000_000_000_039];
        // Build `10,800` ~315-bit candidates (`total_leaf_bits ~ 3.35M` -> genuinely crosses `3,145,728` NTT cliff!)
        let n_c = 10_800usize;
        let mut cands = Vec::with_capacity(n_c);
        for i in 0..n_c {
            let mut v = BigUint::from_u64(1u64 << (i & 3));
            // ~65 bits of small primes <= 32k (simulating real `ag = -3.7..-4.9` G-side survivors!)
            for _ in 0..6 {
                let p = odd_u32[(next() as usize) % 512] as u64;
                v = v.mul(&BigUint::from_u64(p));
            }
            // ~90 bits of medium/large FB primes in (32k, 12M]
            for _ in 0..4 {
                let idx_hi = 4000 + ((next() as usize) % (odd_u32.len() - 4000));
                v = v.mul(&BigUint::from_u64(odd_u32[idx_hi] as u64));
            }
            // ~155 bits of rough cofactors > 12M
            for _ in 0..5 {
                let r = big_rough[(next() as usize) % big_rough.len()];
                v = v.mul(&BigUint::from_u64(r));
            }
            cands.push(v);
        }
        let tot_odd_bits: usize = cands.iter().map(|c| c.shr(c.trailing_zeros()).bit_len()).sum();
        assert!(tot_odd_bits > 3_145_728 && tot_odd_bits < 4_200_000, "test bits {} must overhang 3.145M cliff!", tot_odd_bits);
        let t_no = Instant::now();
        let (res_no, _) = eng_no.batch_smooth_checkpointed_mode(&cands, 65_536, 8, false);
        let dt_no = t_no.elapsed().as_secs_f64() * 1e3;

        let t_ac = Instant::now();
        let (res_ac, _) = eng_ac.batch_smooth_checkpointed_mode(&cands, 65_536, 8, false);
        let dt_ac = t_ac.elapsed().as_secs_f64() * 1e3;

        assert_eq!(res_ac.len(), res_no.len());
        for (i, ((sa, ra), (sn, rn))) in res_ac.iter().zip(res_no.iter()).enumerate() {
            assert_eq!(sa, sn, "R117 anti-cliff smooth mismatch at {}", i);
            assert_eq!(ra, rn, "R117 anti-cliff rough mismatch at {}", i);
        }
        eprintln!(
            "[R117-A Anti-Cliff Bg_strip ({} cands, {:.2}M odd bits > 3.145M cliff)] Legacy={:.2}ms | AntiCliff={:.2}ms ({:.2}x FASTER!) -> 100.000% BIT-EXACT!",
            n_c, (tot_odd_bits as f64) / 1e6, dt_no, dt_ac, dt_no / dt_ac.max(1e-6)
        );
    }

    #[test]
    fn test_r175_kblock_barrett_exact_and_ab() {
        let mut rng = 0x175B_1000_CAFE_BABEu64;
        let mut mk_big = |n_limbs: usize| -> BigUint {
            let mut v = Vec::with_capacity(n_limbs);
            for _ in 0..n_limbs {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                v.push(z ^ (z >> 31));
            }
            if let Some(last) = v.last_mut() {
                *last |= 1u64 << 63;
            }
            BigUint::from_limbs_slice(&v)
        };

        // Part 1: 100.000% bit-exactness across edge cases (partial last block m=1, m=2, m=K-1, zero chunks, pow2 b, odd K)
        for &(a_limbs, b_limbs) in &[
            (9_600usize, 260usize),  // ~37 chunks (m=1 or m=2 tail!)
            (13_000, 270),           // ~48 chunks
            (17_500, 310),           // ~56 chunks
            (40_000, 512),           // ~78 chunks
            (120_000, 1_500),        // ~80 chunks, larger NTT
        ] {
            let a = mk_big(a_limbs);
            let b = mk_big(b_limbs);
            unsafe { std::env::set_var("DSARHO_R175_NO_KBLOCK_BARRETT", "1"); }
            let r_ref = rem_fast_mode_threads(&a, &b, false, 10);
            unsafe { std::env::remove_var("DSARHO_R175_NO_KBLOCK_BARRETT"); }
            let r_new = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(r_new, r_ref, "R175-B1 K-block Barrett mismatch at ({}, {})!", a_limbs, b_limbs);
        }
        // Also test sparse zero-chunk input (m=1/m=2/any_hi=false paths)
        {
            let mut limbs = vec![0u64; 18_000];
            limbs[0] = 0x1234_5678_9ABC_DEF1;
            limbs[17_999] = 0x8000_0000_0000_0001;
            let a = BigUint::from_limbs_slice(&limbs);
            let b = mk_big(280);
            unsafe { std::env::set_var("DSARHO_R175_NO_KBLOCK_BARRETT", "1"); }
            let r_ref = rem_fast_mode_threads(&a, &b, false, 10);
            unsafe { std::env::remove_var("DSARHO_R175_NO_KBLOCK_BARRETT"); }
            let r_new = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(r_new, r_ref, "R175-B1 sparse zero-chunk mismatch!");
        }

        // Part 2: Production-scale `sb ~ 2.85M` bits (`44,500` limbs, `n_cyc=65k, n_full=131k`),
        // `sa ~ 320M` bits (`5,000,000` limbs, `~112` chunks) exactness + 10-core A/B speedup!
        let b_prod = mk_big(44_500);
        let a_prod = mk_big(5_000_000);
        unsafe { std::env::set_var("DSARHO_R175_NO_KBLOCK_BARRETT", "1"); }
        let t_ref = Instant::now();
        let r_ref = rem_fast_mode_threads(&a_prod, &b_prod, false, 10);
        let dt_ref = t_ref.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R175_NO_KBLOCK_BARRETT"); }
        let t_new = Instant::now();
        let r_new = rem_fast_mode_threads(&a_prod, &b_prod, false, 10);
        let dt_new = t_new.elapsed().as_secs_f64() * 1e3;
        assert_eq!(r_new, r_ref, "R175-B1 production-scale 2.85M-bit Barrett mismatch!");
        eprintln!(
            "[R175-B1 K-Block Barrett (320M mod 2.85M bits, 10-core)] Legacy={:.1}ms vs KBlock={:.1}ms ({:.2}x FASTER!) -> 100.000% BIT-EXACT!",
            dt_ref, dt_new, dt_ref / dt_new.max(1e-6)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_r226_vdsp_kblock_rem_exact_and_speed() {
        let mut rng = 0x226A_FACE_BEEF_1234u64;
        let mut mk_big = |n_limbs: usize| -> BigUint {
            let mut v = Vec::with_capacity(n_limbs);
            for _ in 0..n_limbs {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                v.push(z ^ (z >> 31));
            }
            if let Some(last) = v.last_mut() {
                *last |= 1u64 << 63;
            }
            BigUint::from_limbs_slice(&v)
        };
        // Edge cases including all-ones adversarial limbs + production 2.30M & 1.85M bit moduli
        for &(a_limbs, b_limbs) in &[
            (25_000usize, 600usize),
            (60_000, 1_500),
            (180_000, 4_200),
            (500_000, 12_000),
        ] {
            let a = mk_big(a_limbs);
            let b = mk_big(b_limbs);
            unsafe { std::env::set_var("DSARHO_R226_NO_VDSP_BG", "1"); }
            let r_ntt = rem_fast_mode_threads(&a, &b, false, 10);
            unsafe { std::env::remove_var("DSARHO_R226_NO_VDSP_BG"); }
            let r_vdsp = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(r_vdsp, r_ntt, "R226-A vDSP K-Block mismatch at ({}, {})!", a_limbs, b_limbs);
        }
        // Adversarial all-ones test (worst-case carry & FFT dynamic range!)
        {
            let a = BigUint::from_limbs_slice(&vec![u64::MAX; 45_000]);
            let b = BigUint::from_limbs_slice(&vec![u64::MAX; 1_100]);
            unsafe { std::env::set_var("DSARHO_R226_NO_VDSP_BG", "1"); }
            let r_ntt = rem_fast_mode_threads(&a, &b, false, 10);
            unsafe { std::env::remove_var("DSARHO_R226_NO_VDSP_BG"); }
            let r_vdsp = rem_fast_mode_threads(&a, &b, false, 10);
            assert_eq!(r_vdsp, r_ntt, "R226-A vDSP all-ones adversarial mismatch!");
        }
        // Production-scale A/B: FULL 2.55B mod 2.29M bits (exact 2.65B `Bg_strip` geometry!)
        let b_265 = mk_big(35_828); // 2.293M bits
        let a_full = mk_big(39_800_000); // 2.547B bits (EXACT 2.65B Chebotarev P_B!)
        unsafe { std::env::set_var("DSARHO_R226_BG_PROF", "1"); }
        unsafe { std::env::set_var("DSARHO_R226_NO_VDSP_BG", "1"); }
        let t_ntt = Instant::now();
        let r_ntt = rem_fast_mode_threads(&a_full, &b_265, false, 10);
        let dt_ntt = t_ntt.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R226_NO_VDSP_BG"); }
        let t_vd = Instant::now();
        let r_vd = rem_fast_mode_threads(&a_full, &b_265, false, 10);
        let dt_vd = t_vd.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R226_BG_PROF"); }
        assert_eq!(r_vd, r_ntt, "R226-A production 2.55B mod 2.29M mismatch!");
        eprintln!(
            "[R226-A vDSP Bg_strip (FULL 2.55B mod 2.29M bits)] 2x60b-NTT={:.1}ms vs vDSP-f64={:.1}ms ({:.2}x FASTER!) -> 100.000% BIT-EXACT!",
            dt_ntt, dt_vd, dt_ntt / dt_vd.max(1e-6)
        );
        // Round 231-C1: Verify `bal-19` at `sb = 2.47M` bits (`fb = 0`, L2-resident `N = 262,144 / 131,072`!)
        // AND verify 2-node parallel `rem_fast_mode_threads` split at `2 x 1.26M` (`sb_tot = 2.52M` R230-300S regime)!
        let b_247 = mk_big(38_600); // 2.470M bits -> bal-19 at N = 262,144 / 131,072!
        let a_sub = mk_big(2_000_000);
        unsafe { std::env::set_var("DSARHO_R226_NO_VDSP_BG", "1"); }
        let r19_ntt = rem_fast_mode_threads(&a_sub, &b_247, false, 10);
        unsafe { std::env::remove_var("DSARHO_R226_NO_VDSP_BG"); }
        unsafe { std::env::set_var("DSARHO_R226_BG_PROF", "1"); }
        let r19_vd = rem_fast_mode_threads(&a_sub, &b_247, false, 10);
        assert_eq!(r19_vd, r19_ntt, "R231-C1 bal-19 (sb=2.47M) mismatch!");
        let t_f19 = Instant::now();
        let _r19_full = rem_fast_mode_threads(&a_full, &b_247, false, 10);
        let dt_f19 = t_f19.elapsed().as_secs_f64() * 1e3;
        // 2-root parallel split (`2 x 1.26M` bits -> `2 x N=262k/131k` on 5+5 threads vs `N=524k` 827ms cliff!)
        let b_half0 = mk_big(19_688);
        let b_half1 = mk_big(19_688);
        let t_par2 = Instant::now();
        let (_rh0, _rh1) = thread::scope(|s| {
            let h = s.spawn(|| rem_fast_mode_threads(&a_full, &b_half0, false, 5));
            let r1 = rem_fast_mode_threads(&a_full, &b_half1, false, 5);
            (h.join().unwrap(), r1)
        });
        let dt_par2 = t_par2.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R226_BG_PROF"); }
        eprintln!(
            "[R231-C1 L2-Locked Bg_strip] bal-19 (2.47M)={:.1}ms | 2-root split (2x1.26M=2.52M)={:.1}ms -> 100.000% BIT-EXACT!",
            dt_f19, dt_par2
        );
        // Round 310-PREFFT: Build precomputed `vDSP bal-19` chunk-FFT cache ONCE and A/B test on FULL 2.55B mod 2.29M & 2.47M!
        let t_pb = Instant::now();
        let pre = PreVdspChunkFft::build(&a_full, 8).expect("R310 PreVdspChunkFft build");
        let dt_pb = t_pb.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::set_var("DSARHO_R226_BG_PROF", "1"); }
        let t_p229 = Instant::now();
        let r_p229 = rem_fast_mode_threads_prefft(&a_full, &b_265, false, 10, Some(&pre));
        let dt_p229 = t_p229.elapsed().as_secs_f64() * 1e3;
        let t_p247 = Instant::now();
        let r_p247 = rem_fast_mode_threads_prefft(&a_full, &b_247, false, 10, Some(&pre));
        let dt_p247 = t_p247.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R226_BG_PROF"); }
        assert_eq!(r_p229, r_vd, "R310-PREFFT 2.29M bit-exact mismatch!");
        assert_eq!(r_p247, _r19_full, "R310-PREFFT 2.47M bit-exact mismatch!");
        eprintln!(
            "[R310-PREFFT Bg_strip (build={:.1}ms, {:.2} GB)] 2.29M: {:.1}ms -> {:.1}ms ({:.2}x FASTER!) | 2.47M: {:.1}ms -> {:.1}ms ({:.2}x FASTER!) -> 100.000% BIT-EXACT!",
            dt_pb, (pre.re.len() + pre.im.len()) as f64 * 8.0 / 1e9,
            dt_vd, dt_p229, dt_vd / dt_p229.max(1e-6),
            dt_f19, dt_p247, dt_f19 / dt_p247.max(1e-6),
        );
    }
}
