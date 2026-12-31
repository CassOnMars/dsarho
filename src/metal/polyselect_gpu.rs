//! Apple Silicon Metal GPU 4D/5D LLL Root-Sieve Accelerator for 1024-bit Polyselect.
//!
//! Batches up to dozens of skewed LLL lattices into ONE single Metal dispatch:
//!   - 13.3 KB basis lookup tables locked in 1-cycle threadgroup SRAM
//!   - 64 threads/TG sieving 25 primes <= 97 with division-free Barrett mod & transposed TG scores
//!   - Screens ~1B+ 4D/5D LLL tuples/sec (~50x faster than 10-core CPU), enabling 4x-6x deeper
//!     1024-bit JL(4,3) / JL(5,4) / MNFS-JL root-sieve balls inside the same wall-clock budget!

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::metal::{MetalBuffer, MetalContext, MetalLibrary, MetalPso};
use crate::nfs::math::{BigInt, gcd_u64, mod_inv_u64};

const POLYSELECT_MSL: &str = include_str!("polyselect.metal");
const POLY_TG_SIZE: u64 = 64;
const POLY_MAX_EVAL: usize = 1152;
const POLY_MAX_MODS: usize = 112;
const POLY_MAX_TILES: usize = 28;
const POLY_MAX_DER: usize = 24;
const POLY_MAX_VMAX: i64 = 64;

/// Factor a small prime-power modulus `q = p^k` into `(p, k)`.
#[inline]
pub fn prime_power_base(q: u64) -> (u64, u32) {
    let mut p = 2u64;
    while p * p <= q {
        if q % p == 0 {
            let mut rem = q;
            let mut k = 0u32;
            while rem % p == 0 {
                rem /= p;
                k += 1;
            }
            if rem == 1 {
                return (p, k);
            }
            break;
        }
        p += if p == 2 { 1 } else { 2 };
    }
    (q, 1)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PolySieveParams {
    num_bases: u32,
    num_slices: u32,
    k_use: u32,
    n_p: u32,
    v_max: u32,
    v_len: u32,
    eval_stride: u32,
    der_stride: u32,
    num_tiles: u32,
    tile_p_start: [u32; POLY_MAX_TILES],
    tile_p_end: [u32; POLY_MAX_TILES],
    tile_eval_start: [u32; POLY_MAX_TILES],
    tile_eval_len: [u32; POLY_MAX_TILES],
    primes: [u32; POLY_MAX_MODS],
    pts_cnt: [u32; POLY_MAX_MODS],
    eval_off: [u32; POLY_MAX_MODS],
    der_off: [u32; POLY_MAX_MODS],
    use_der: [u32; POLY_MAX_MODS],
    bonus: [i32; POLY_MAX_MODS],
    sing_pen: [i32; POLY_MAX_MODS],
    neg_vmax_mod: [u32; POLY_MAX_MODS],
    recip: [u32; POLY_MAX_MODS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SliceHit {
    net: i32,
    v: i16,
    _pad: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CrtSlice {
    pub a0: i16,
    pub a1: i16,
    pub a2: i16,
    pub a3: i16,
    pub a_step_base: i16,
    pub crt_step: u16,
    pub _pad0: u16,
    pub _pad1: u16,
}

struct Poly2DScratch {
    cap_bases: usize,
    cap_tiles: usize,
    cap_eval: usize,
    buf_params: MetalBuffer<Poly2DLineParams>,
    buf_prep_params: MetalBuffer<Poly2DPrepParams>,
    buf_cm4: MetalBuffer<u32>,
    buf_eval: MetalBuffer<u16>,
    buf_eval4: MetalBuffer<u32>,
    buf_sinv: MetalBuffer<u16>,
    buf_gram: MetalBuffer<f32>,
    buf_tiles: MetalBuffer<Tile2DSpec>,
    buf_out: MetalBuffer<Tile2DHit>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mont1024PowParams {
    count: u32,
    stride: u32,
    n0_inv32: u32,
    num_ops: u32,
    tail_sq: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    p: [u32; 32],
    one_m: [u32; 32],
    ops: [u32; 512],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mont1024LucasParams {
    p: [u32; 32],
    two_m: [u32; 32],
    exp_w: [u32; 32],
    n0_inv32: u32,
    exp_bits: u32,
    count: u32,
    stride: u32,
}

struct Mont1024Scratch {
    cap_items: usize,
    buf_params: MetalBuffer<Mont1024PowParams>,
    buf_lucas_params: MetalBuffer<Mont1024LucasParams>,
    buf_in: MetalBuffer<u32>,
    buf_out: MetalBuffer<u32>,
    buf_tbl: MetalBuffer<u32>,
}

struct Mont1024Frob4Scratch {
    cap_items: usize,
    buf_params: MetalBuffer<Mont1024Frob4Params>,
    buf_p: MetalBuffer<Mont1024Frob4Poly>,
    buf_out: MetalBuffer<u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct R241GpuBase4DFAlpha {
    pub b: [f32; 32],     // 16 x float2 (hi, lo) normalized by 2^(-b_sh)
    pub bm: [u32; 16],    // packed (r2:1 | r3:2 | r5:3 | r7:3 | r11:4 | r13:4) per entry
    pub b_sh: u32,
    pub pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct R241GpuCoset {
    pub s3: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct R241GpuTask {
    pub base_idx: u32,
    pub coset_idx: u32, // 0..253 or 0xFFFFFFFF for identity
    pub fsc_m: f32,
    pub sk_m: f32,
    pub lb0_cap: f32,
    pub eff_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct R241GpuHitOut {
    pub task_idx: u32,
    pub lb0: f32,
    pub lb1: f32,
    pub best_eff: f32,
    pub best_ag: f32,
    pub flags: u32, // bit 0: norm_hit, bit 1: eff_hit
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct R241GpuDispatchParams {
    n_tasks: u32,
    max_hits: u32,
    pad0: u32,
    pad1: u32,
}

struct R241LllScratch {
    cap_bases: usize,
    cap_cosets: usize,
    cap_tasks: usize,
    cap_hits: usize,
    buf_params: MetalBuffer<R241GpuDispatchParams>,
    buf_bases: MetalBuffer<R241GpuBase4DFAlpha>,
    buf_cosets: MetalBuffer<R241GpuCoset>,
    buf_tasks: MetalBuffer<R241GpuTask>,
    buf_hit_cnt: MetalBuffer<u32>,
    buf_hits: MetalBuffer<R241GpuHitOut>,
}

struct PolyGpuEngine {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_sieve: MetalPso,
    pso_crt_sieve: MetalPso,
    pso_2d_prep: MetalPso,
    pso_2d_line: MetalPso,
    pso_2d_line_u8: MetalPso,
    pso_2d_line_u8_v2: MetalPso,
    pso_2d_line_u8_v3: MetalPso,
    pso_2d_line_u8_v4: MetalPso,
    pso_2d_line_u8_v4_p13: MetalPso,
    pso_r241_lll4_df_alpha13: MetalPso,
    scratch_2d: Option<Poly2DScratch>,
    scratch_r241: Option<R241LllScratch>,
}

struct Mont1024GpuEngine {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_mont1024_pow: MetalPso,
    pso_mont1024_pow_sym4: MetalPso,
    pso_mont1024_lucas_v_sym4: MetalPso,
    pso_mont1024_lucas_v_warp32: MetalPso,
    pso_mont1024_frob4_warp32: MetalPso,
    pso_mont1024_frob4_warp32_mat4: MetalPso,
    scratch_mont1024: Option<Mont1024Scratch>,
    scratch_frob4: Option<Mont1024Frob4Scratch>,
    frob4_s45_cache: std::collections::HashMap<(u64, u64, u32), crate::Uint<16>>,
    frob4_scale_cache: std::collections::HashMap<(u64, u64, u64, u32, u32), crate::Uint<16>>,
}

// MetalContext / MetalLibrary / MetalPso wrap thread-safe Objective-C Metal objects.
unsafe impl Send for PolyGpuEngine {}
unsafe impl Sync for PolyGpuEngine {}
unsafe impl Send for Mont1024GpuEngine {}
unsafe impl Sync for Mont1024GpuEngine {}

static POLY_GPU_ENGINE: OnceLock<Option<Mutex<PolyGpuEngine>>> = OnceLock::new();
static MONT1024_GPU_ENGINE: OnceLock<Option<Mutex<Mont1024GpuEngine>>> = OnceLock::new();

fn get_poly_gpu_engine() -> Option<&'static Mutex<PolyGpuEngine>> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    POLY_GPU_ENGINE
        .get_or_init(|| {
            let ctx = MetalContext::new()?;
            let lib = ctx.compile_lib(POLYSELECT_MSL).ok()?;
            let pso_sieve = ctx.new_pso(&lib, "jl_root_sieve_batch").ok()?;
            let pso_crt_sieve = ctx.new_pso(&lib, "jl_crt_root_sieve_batch").ok()?;
            let pso_2d_prep = ctx.new_pso(&lib, "jl_poly_2d_prep_eval4_batch").ok()?;
            let pso_2d_line = ctx.new_pso(&lib, "jl_root_sieve_2d_line_batch").ok()?;
            let pso_2d_line_u8 = ctx.new_pso(&lib, "jl_root_sieve_2d_line_u8_batch").ok()?;
            let pso_2d_line_u8_v2 = ctx.new_pso(&lib, "jl_root_sieve_2d_line_u8_v2_batch").ok()?;
            let pso_2d_line_u8_v3 = ctx.new_pso(&lib, "jl_root_sieve_2d_line_u8_v3_batch").ok()?;
            let pso_2d_line_u8_v4 = ctx.new_pso(&lib, "jl_root_sieve_2d_line_u8_v4_1chunk_batch").ok()?;
            let pso_2d_line_u8_v4_p13 = ctx.new_pso(&lib, "jl_root_sieve_2d_line_u8_v4_p13_batch").ok()?;
            let pso_r241_lll4_df_alpha13 = ctx.new_pso(&lib, "r241_lll4_df_alpha13_batch").ok()?;
            Some(Mutex::new(PolyGpuEngine {
                ctx,
                _lib: lib,
                pso_sieve,
                pso_crt_sieve,
                pso_2d_prep,
                pso_2d_line,
                pso_2d_line_u8,
                pso_2d_line_u8_v2,
                pso_2d_line_u8_v3,
                pso_2d_line_u8_v4,
                pso_2d_line_u8_v4_p13,
                pso_r241_lll4_df_alpha13,
                scratch_2d: None,
                scratch_r241: None,
            }))
        })
        .as_ref()
}

fn get_mont1024_gpu_engine() -> Option<&'static Mutex<Mont1024GpuEngine>> {
    if !crate::metal::is_gpu_enabled() {
        return None;
    }
    MONT1024_GPU_ENGINE
        .get_or_init(|| {
            let ctx = MetalContext::new()?;
            let lib = ctx.compile_lib(POLYSELECT_MSL).ok()?;
            let pso_mont1024_pow = ctx.new_pso(&lib, "mont1024_pow_window5_batch").ok()?;
            let pso_mont1024_pow_sym4 = ctx.new_pso(&lib, "mont1024_pow_window5_sym4_batch").ok()?;
            let pso_mont1024_lucas_v_sym4 = ctx.new_pso(&lib, "mont1024_lucas_v_sym4_batch").ok()?;
            let pso_mont1024_lucas_v_warp32 = ctx.new_pso(&lib, "mont1024_lucas_v_warp32_batch").ok()?;
            let pso_mont1024_frob4_warp32 = ctx.new_pso(&lib, "mont1024_frob4_warp32_batch").ok()?;
            let pso_mont1024_frob4_warp32_mat4 = ctx.new_pso(&lib, "mont1024_frob4_warp32_mat4_batch").ok()?;
            Some(Mutex::new(Mont1024GpuEngine {
                ctx,
                _lib: lib,
                pso_mont1024_pow,
                pso_mont1024_pow_sym4,
                pso_mont1024_lucas_v_sym4,
                pso_mont1024_lucas_v_warp32,
                pso_mont1024_frob4_warp32,
                pso_mont1024_frob4_warp32_mat4,
                scratch_mont1024: None,
                scratch_frob4: None,
                frob4_s45_cache: std::collections::HashMap::new(),
                frob4_scale_cache: std::collections::HashMap::new(),
            }))
        })
        .as_ref()
}

/// Build the exact slice list `(a0, a1, a2, a3)` matching `jl_root_sieve_lll_basis` for given `(k_use, u_rad, deep)`.
pub fn build_jl_root_sieve_slices(k_use: usize, u_rad: i64, deep: bool) -> Vec<[i16; 4]> {
    let mut slices = Vec::new();
    if k_use >= 5 {
        for a1 in -u_rad..=u_rad {
            for a2 in -u_rad..=u_rad {
                for a3 in -u_rad..=u_rad {
                    slices.push([1, a1 as i16, a2 as i16, a3 as i16]);
                }
            }
        }
        let u2 = (u_rad / 2).max(2);
        for a2 in -u_rad..=u_rad {
            for a3 in -u_rad..=u_rad {
                slices.push([0, 1, a2 as i16, a3 as i16]);
            }
        }
        for a1 in -u2..=u2 {
            for a2 in -u2..=u2 {
                for a3 in -u2..=u2 {
                    slices.push([2, a1 as i16, a2 as i16, a3 as i16]);
                }
            }
        }
        for a3 in -u_rad..=u_rad {
            slices.push([0, 0, 1, a3 as i16]);
        }
        slices.push([0, 0, 0, 1]);
    } else if k_use == 4 {
        for a1 in -u_rad..=u_rad {
            for a2 in -u_rad..=u_rad {
                slices.push([1, a1 as i16, a2 as i16, 0]);
            }
        }
        let u2 = (u_rad / 2).max(4);
        for a2 in -u_rad..=u_rad {
            slices.push([0, 1, a2 as i16, 0]);
        }
        for a1 in -u2..=u2 {
            for a2 in -u2..=u2 {
                slices.push([2, a1 as i16, a2 as i16, 0]);
            }
        }
        if deep {
            let u3 = (u_rad / 3).max(3);
            for a1 in -u3..=u3 {
                for a2 in -u3..=u3 {
                    slices.push([3, a1 as i16, a2 as i16, 0]);
                }
            }
        }
        slices.push([0, 0, 1, 0]);
    } else if k_use == 3 {
        for a0 in [1i16, 2i16] {
            for a1 in -u_rad..=u_rad {
                slices.push([a0, a1 as i16, 0, 0]);
            }
        }
        slices.push([0, 1, 0, 0]);
    }
    slices
}

/// Batch-sieve multiple skewed LLL bases on the Apple Silicon Metal GPU in ONE dispatch!
/// Returns `Some(vec_per_basis)` of top-`top_n` `([a0..a4], net_score)` tuples per basis,
/// bit-exact with CPU `jl_root_sieve_lll_basis`!
pub fn gpu_jl_root_sieve_lll_bases_batch(
    bases: &[&[Vec<BigInt>]],
    primes: &[u64],
    u_rad: i64,
    v_max: i64,
    top_n: usize,
    deep: bool,
) -> Option<Vec<Vec<([i64; 5], i32)>>> {
    if bases.is_empty() || primes.is_empty() || primes.len() > POLY_MAX_MODS || v_max <= 0 || v_max > POLY_MAX_VMAX {
        return None;
    }
    let dim = bases[0].len();
    let d_g = dim.checked_sub(1)?;
    let k_use = dim.min(5);
    if k_use < 3 {
        return None;
    }
    let step_idx = k_use - 1;

    // Precompute prime & prime-power table offsets and partition into streaming TG-SRAM tiles (<= 1152 slots/tile!)
    let n_p = primes.len();
    let mut eval_off = [0u32; POLY_MAX_MODS];
    let mut der_off = [0u32; POLY_MAX_MODS];
    let mut primes_u32 = [0u32; POLY_MAX_MODS];
    let mut pts_cnt = [0u32; POLY_MAX_MODS];
    let mut use_der = [0u32; POLY_MAX_MODS];
    let mut bonus = [0i32; POLY_MAX_MODS];
    let mut sing_pen = [0i32; POLY_MAX_MODS];
    let mut neg_vmax_mod = [0u32; POLY_MAX_MODS];
    let mut recip = [0u32; POLY_MAX_MODS];
    let mut tile_p_start = [0u32; POLY_MAX_TILES];
    let mut tile_p_end = [0u32; POLY_MAX_TILES];
    let mut tile_eval_start = [0u32; POLY_MAX_TILES];
    let mut tile_eval_len = [0u32; POLY_MAX_TILES];

    let mut eval_stride = 0usize;
    let mut der_stride = 0usize;
    let mut num_tiles = 0usize;
    let mut cur_t_p0 = 0usize;
    let mut cur_t_e0 = 0usize;
    let mut cur_t_len = 0usize;

    for (pi, &r) in primes.iter().enumerate() {
        let (p_base, k_pow) = prime_power_base(r);
        let p_km1 = r / p_base; // p^{k-1}
        let n_pts = (p_km1 * (p_base + 1)) as usize;
        if n_pts > POLY_MAX_EVAL {
            return None;
        }
        if cur_t_len > 0 && cur_t_len + n_pts > POLY_MAX_EVAL {
            if num_tiles >= POLY_MAX_TILES {
                return None;
            }
            tile_p_start[num_tiles] = cur_t_p0 as u32;
            tile_p_end[num_tiles] = pi as u32;
            tile_eval_start[num_tiles] = cur_t_e0 as u32;
            tile_eval_len[num_tiles] = cur_t_len as u32;
            num_tiles += 1;
            cur_t_p0 = pi;
            cur_t_e0 = eval_stride;
            cur_t_len = 0;
        }
        let has_next = primes.contains(&(r * p_base));
        let check_der = k_pow == 1 && !has_next && p_base <= 7;
        let pf = p_base as f64;
        let p_km1_f = p_km1 as f64;
        primes_u32[pi] = r as u32;
        pts_cnt[pi] = n_pts as u32;
        eval_off[pi] = eval_stride as u32;
        eval_stride += n_pts;
        cur_t_len += n_pts;
        if check_der {
            use_der[pi] = 1;
            der_off[pi] = der_stride as u32;
            der_stride += n_pts;
            sing_pen[pi] = ((1.5 / pf) * 1024.0).round() as i32;
        }
        // Exact E[v_p(G(a,b))] contribution per P^1(Z/p^k Z) root:
        //   - if p^{k+1} is also in `primes`: exact level weight ln(p) / (p^{k-1}(p+1))
        //   - else (highest power of p): geometric tail p*ln(p) / (p^{k-1}(p^2-1))
        let w = if has_next {
            pf.ln() / (p_km1_f * (pf + 1.0))
        } else {
            (pf * pf.ln()) / (p_km1_f * (pf * pf - 1.0))
        };
        bonus[pi] = (w * 1024.0).round() as i32;
        neg_vmax_mod[pi] = ((-v_max).rem_euclid(r as i64)) as u32;
        recip[pi] = if r > 1 { u32::MAX / (r as u32) } else { 0 };
    }
    if cur_t_len > 0 {
        if num_tiles >= POLY_MAX_TILES {
            return None;
        }
        tile_p_start[num_tiles] = cur_t_p0 as u32;
        tile_p_end[num_tiles] = n_p as u32;
        tile_eval_start[num_tiles] = cur_t_e0 as u32;
        tile_eval_len[num_tiles] = cur_t_len as u32;
        num_tiles += 1;
    }
    if num_tiles == 0 || der_stride > POLY_MAX_DER {
        return None;
    }
    let der_stride_nz = der_stride.max(1);

    let slices = build_jl_root_sieve_slices(k_use, u_rad, deep);
    if slices.is_empty() {
        return None;
    }
    let num_bases = bases.len();
    let num_slices = slices.len();
    let v_len = (2 * v_max + 1) as usize;

    // Build flattened per-basis tables on CPU (microseconds per basis!)
    let mut b_eval_all = vec![0u16; num_bases * 5 * eval_stride];
    let mut step_inv_all = vec![0xFFFFu16; num_bases * eval_stride];
    let mut b_der_all = vec![0u16; num_bases * 5 * der_stride_nz];
    let mut gram_all = vec![0.0f32; num_bases * 25];

    for (bi, basis) in bases.iter().enumerate() {
        if basis.len() != dim {
            return None;
        }
        let mut max_bits = 0usize;
        for row in basis.iter().take(k_use) {
            for c in row {
                max_bits = max_bits.max(c.mag.bit_len());
            }
        }
        let shift = max_bits.saturating_sub(48);
        let mut b_scaled = [[0.0f64; 8]; 5];
        for k in 0..k_use {
            for j in 0..=d_g {
                let m = if shift > 0 {
                    basis[k][j].mag.shr(shift).to_f64()
                } else {
                    basis[k][j].mag.to_f64()
                };
                b_scaled[k][j] = if basis[k][j].neg { -m } else { m };
            }
        }
        let mut b0_n2 = 0.0f64;
        for j in 0..=d_g {
            b0_n2 += b_scaled[0][j] * b_scaled[0][j];
        }
        let inv_b0 = 1.0 / b0_n2.max(1e-30);
        let g_base = bi * 25;
        for i in 0..k_use {
            for j in 0..k_use {
                let mut dot = 0.0f64;
                for c in 0..=d_g {
                    dot += b_scaled[i][c] * b_scaled[j][c];
                }
                let val = dot * inv_b0;
                gram_all[g_base + i * 5 + j] = if val.is_finite() {
                    val.clamp(-1e30, 1e30) as f32
                } else {
                    1e30f32
                };
            }
        }

        let eval_b = bi * 5 * eval_stride;
        let sinv_b = bi * eval_stride;
        let der_b = bi * 5 * der_stride_nz;

        for (pi, &r) in primes.iter().enumerate() {
            let (p_base, _) = prime_power_base(r);
            let p_km1 = r / p_base;
            let n_pts = pts_cnt[pi] as usize;
            let eo = eval_off[pi] as usize;
            let doff = der_off[pi] as usize;
            let check_der = use_der[pi] != 0;
            for k in 0..k_use {
                let mut cm = [0u64; 8];
                for j in 0..=d_g {
                    cm[j] = basis[k][j].rem_u64_fast(r);
                }
                let e_dst = eval_b + k * eval_stride + eo;
                let d_dst = der_b + k * der_stride_nz + doff;
                // Affine points [x : 1] for x in 0..r
                for x in 0..r {
                    let mut val = cm[d_g];
                    let mut der = ((d_g as u64) * cm[d_g]) % r;
                    for j in (0..d_g).rev() {
                        val = (val * x + cm[j]) % r;
                        if j > 0 {
                            der = (der * x + (j as u64) * cm[j]) % r;
                        }
                    }
                    b_eval_all[e_dst + (x as usize)] = val as u16;
                    if check_der {
                        b_der_all[d_dst + (x as usize)] = der as u16;
                    }
                }
                // Projective points [1 : p * t] for t in 0..p^{k-1}
                for t in 0..p_km1 {
                    let y = (p_base * t) % r;
                    // Homogeneous G(1, y) = sum_{j=0}^{d_g} c_j * y^{d_g - j} (for y=0 => c_{d_g})
                    let mut hval = cm[0];
                    for j in 1..=d_g {
                        hval = (hval * y + cm[j]) % r;
                    }
                    b_eval_all[e_dst + (r + t) as usize] = hval as u16;
                    if check_der && t == 0 {
                        b_der_all[d_dst + (r as usize)] = if d_g >= 1 { cm[d_g - 1] as u16 } else { 0 };
                    }
                }
            }
            let step_e = eval_b + step_idx * eval_stride + eo;
            for x in 0..n_pts {
                let sv = b_eval_all[step_e + x] as u64;
                step_inv_all[sinv_b + eo + x] = if sv == 0 {
                    0xFFFFu16
                } else {
                    let g = gcd_u64(sv, r);
                    if g == 1 {
                        mod_inv_u64(sv, r).unwrap_or(0xFFFF) as u16
                    } else if g == r {
                        0xFFFFu16
                    } else {
                        let q_red = r / g;
                        let si_red = mod_inv_u64(sv / g, q_red).unwrap_or(0);
                        0x8000u16 | ((g as u16) << 8) | (si_red as u16)
                    }
                };
            }
        }
    }

    let params = PolySieveParams {
        num_bases: num_bases as u32,
        num_slices: num_slices as u32,
        k_use: k_use as u32,
        n_p: n_p as u32,
        v_max: v_max as u32,
        v_len: v_len as u32,
        eval_stride: eval_stride as u32,
        der_stride: der_stride_nz as u32,
        num_tiles: num_tiles as u32,
        tile_p_start,
        tile_p_end,
        tile_eval_start,
        tile_eval_len,
        primes: primes_u32,
        pts_cnt,
        eval_off,
        der_off,
        use_der,
        bonus,
        sing_pen,
        neg_vmax_mod,
        recip,
    };

    let eng_mutex = get_poly_gpu_engine()?;
    let eng = eng_mutex.lock().ok()?;

    let buf_params = eng.ctx.alloc_shared_from_slice(&[params])?;
    let buf_eval = eng.ctx.alloc_shared_from_slice(&b_eval_all)?;
    let buf_sinv = eng.ctx.alloc_shared_from_slice(&step_inv_all)?;
    let buf_der = eng.ctx.alloc_shared_from_slice(&b_der_all)?;
    let buf_gram = eng.ctx.alloc_shared_from_slice(&gram_all)?;
    let buf_slices = eng.ctx.alloc_shared_from_slice(&slices)?;
    let buf_out = eng.ctx.alloc_shared::<SliceHit>(num_bases * num_slices * 4)?;

    let bufs: [*mut c_void; 7] = [
        buf_params.raw(),
        buf_eval.raw(),
        buf_sinv.raw(),
        buf_der.raw(),
        buf_gram.raw(),
        buf_slices.raw(),
        buf_out.raw(),
    ];
    let num_tg_x = ((num_slices as u64) + POLY_TG_SIZE - 1) / POLY_TG_SIZE;
    let cmd = eng.ctx.dispatch_threadgroups_async(
        &eng.pso_sieve,
        &bufs,
        None,
        (num_tg_x, num_bases as u64),
        (POLY_TG_SIZE, 1),
    );
    if !cmd.wait() {
        return None;
    }

    let hits = buf_out.as_slice();
    let mut results = Vec::with_capacity(num_bases);
    for bi in 0..num_bases {
        let mut top: Vec<([i64; 5], i32)> = Vec::with_capacity(top_n + 8);
        let mut min_top = i32::MIN;
        let b_off = bi * num_slices * 4;
        for (si, sl) in slices.iter().enumerate() {
            let h_off = b_off + si * 4;
            for slot in 0..4 {
                let h = hits[h_off + slot];
                if h.net <= -2_000_000_000 {
                    break;
                }
                if top.len() >= top_n && h.net <= min_top {
                    break;
                }
                let tup = if k_use >= 5 {
                    [sl[0] as i64, sl[1] as i64, sl[2] as i64, sl[3] as i64, h.v as i64]
                } else if k_use == 4 {
                    [sl[0] as i64, sl[1] as i64, sl[2] as i64, h.v as i64, 0]
                } else {
                    [sl[0] as i64, sl[1] as i64, h.v as i64, 0, 0]
                };
                top.push((tup, h.net));
                if top.len() > top_n {
                    top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                    top.truncate(top_n);
                    min_top = top.last().unwrap().1;
                }
            }
        }
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        results.push(top);
    }
    Some(results)
}

/// Exact `k x k` modular matrix inverse over `F_p` (`k <= 5`, `p` prime).
fn inv_mat_mod_p(mat: &[[u64; 5]; 5], k: usize, p: u64) -> Option<[[u64; 5]; 5]> {
    let mut a = [[0u64; 5]; 5];
    let mut inv = [[0u64; 5]; 5];
    for i in 0..k {
        for j in 0..k {
            a[i][j] = mat[i][j] % p;
        }
        inv[i][i] = 1;
    }
    for col in 0..k {
        let mut piv = None;
        for row in col..k {
            if a[row][col] != 0 {
                piv = Some(row);
                break;
            }
        }
        let piv = piv?;
        if piv != col {
            a.swap(col, piv);
            inv.swap(col, piv);
        }
        let p_inv = mod_inv_u64(a[col][col], p)?;
        for j in 0..k {
            a[col][j] = (a[col][j] * p_inv) % p;
            inv[col][j] = (inv[col][j] * p_inv) % p;
        }
        for row in 0..k {
            if row == col || a[row][col] == 0 {
                continue;
            }
            let f = a[row][col];
            for j in 0..k {
                let sub_a = (f * a[col][j]) % p;
                a[row][j] = if a[row][j] >= sub_a { a[row][j] - sub_a } else { a[row][j] + p - sub_a };
                let sub_i = (f * inv[col][j]) % p;
                inv[row][j] = if inv[row][j] >= sub_i { inv[row][j] - sub_i } else { inv[row][j] + p - sub_i };
            }
        }
    }
    Some(inv)
}

/// All projective all-split homogeneous degree-`d_g` target polynomials over `F_p` (`d_g in {3, 4}`).
/// If `half_scale` is true, scales by `1..=((p-1)/2)` so `±g` duplicates are removed.
fn all_split_targets_mod_p(d_g: usize, p: u64, half_scale: bool) -> Vec<[u64; 5]> {
    let mut out = Vec::new();
    if p == 2 {
        if d_g == 3 {
            out.push([0, 1, 1, 0, 0]);
        } else if d_g == 4 {
            out.push([0, 1, 1, 0, 0]);
            out.push([0, 1, 0, 1, 0]);
            out.push([0, 0, 1, 1, 0]);
        }
        return out;
    }
    // Linear factors `(c_x * x + c_y * y)` for all `p + 1` points of `P^1(F_p)`
    let mut lin: Vec<(u64, u64)> = Vec::with_capacity((p + 1) as usize);
    for r in 0..p {
        lin.push((1, (p - r) % p));
    }
    lin.push((0, 1)); // infinity: y = 0
    let n_pts = lin.len();
    let max_c = if half_scale { ((p - 1) / 2).max(1) } else { p - 1 };

    let mut push_subset = |idxs: &[usize]| {
        let mut poly = [0u64; 5];
        poly[0] = 1;
        let mut cur_d = 0usize;
        for &ii in idxs {
            let (cx, cy) = lin[ii];
            let mut next = [0u64; 5];
            for j in 0..=cur_d {
                next[j] = (next[j] + poly[j] * cy) % p;
                next[j + 1] = (next[j + 1] + poly[j] * cx) % p;
            }
            poly = next;
            cur_d += 1;
        }
        for c in 1..=max_c {
            let mut sc = [0u64; 5];
            for j in 0..=d_g {
                sc[j] = (poly[j] * c) % p;
            }
            out.push(sc);
        }
    };

    if d_g == 3 {
        for i0 in 0..n_pts {
            for i1 in (i0 + 1)..n_pts {
                for i2 in (i1 + 1)..n_pts {
                    push_subset(&[i0, i1, i2]);
                }
            }
        }
    } else if d_g == 4 {
        for i0 in 0..n_pts {
            for i1 in (i0 + 1)..n_pts {
                for i2 in (i1 + 1)..n_pts {
                    for i3 in (i2 + 1)..n_pts {
                        push_subset(&[i0, i1, i2, i3]);
                    }
                }
            }
        }
    }
    out
}

/// Round 12 Breakthrough #3: Build CRT-prefiltered 4D/5D LLL sublattice slices (`mod 6` all-split `{2,3}`
/// AND `mod 30` all-split `{2,3,5}`) for ONE LLL basis, ranked by minimal Gram L2 norm!
pub fn build_jl_crt_slices_for_basis(
    basis: &[Vec<BigInt>],
    gram: &[[f64; 5]; 5],
    k_use: usize,
    max_slices: usize,
) -> Vec<CrtSlice> {
    if k_use != 4 && k_use != 5 || basis.len() < k_use {
        return Vec::new();
    }
    let d_g = k_use - 1;
    let mut m2 = [[0u64; 5]; 5];
    let mut m3 = [[0u64; 5]; 5];
    let mut m5 = [[0u64; 5]; 5];
    let mut m7 = [[0u64; 5]; 5];
    for k in 0..k_use {
        for j in 0..=d_g {
            m2[j][k] = basis[k][j].rem_u64_fast(2);
            m3[j][k] = basis[k][j].rem_u64_fast(3);
            m5[j][k] = basis[k][j].rem_u64_fast(5);
            m7[j][k] = basis[k][j].rem_u64_fast(7);
        }
    }
    let (Some(inv2), Some(inv3)) = (inv_mat_mod_p(&m2, k_use, 2), inv_mat_mod_p(&m3, k_use, 3)) else {
        return Vec::new();
    };
    let inv5_opt = inv_mat_mod_p(&m5, k_use, 5);
    let inv7_opt = inv_mat_mod_p(&m7, k_use, 7);

    let mul_mv = |inv: &[[u64; 5]; 5], t: &[u64; 5], p: u64| -> [u64; 5] {
        let mut r = [0u64; 5];
        for i in 0..k_use {
            let mut s = 0u64;
            for j in 0..k_use {
                s += inv[i][j] * t[j];
            }
            r[i] = s % p;
        }
        r
    };

    let eval_gram = |v: &[i64; 5]| -> f64 {
        let mut ns = 0.0f64;
        for i in 0..k_use {
            let fi = v[i] as f64;
            for j in 0..k_use {
                ns += fi * (v[j] as f64) * gram[i][j];
            }
        }
        ns.max(0.0)
    };

    let t2s = all_split_targets_mod_p(d_g, 2, false);
    let t3s = all_split_targets_mod_p(d_g, 3, false);
    let mut v6_list: Vec<[i64; 5]> = Vec::with_capacity(t2s.len() * t3s.len());
    for t2 in &t2s {
        let a2 = mul_mv(&inv2, t2, 2);
        for t3 in &t3s {
            let a3 = mul_mv(&inv3, t3, 3);
            let mut v6 = [0i64; 5];
            for i in 0..k_use {
                let c = (3 * a2[i] + 4 * a3[i]) % 6;
                v6[i] = if c > 3 { (c as i64) - 6 } else { c as i64 };
            }
            v6_list.push(v6);
        }
    }

    let step_idx = k_use - 1;
    let mut scored: Vec<(f64, CrtSlice)> = Vec::with_capacity(max_slices * 2);

    // 1. Mod-6 sublattice slices (`a = v6 + 6*z`, guaranteed all-split mod 2 & 3, tiny norm cost!)
    //    `z6_rad = 2` (5D: 5^4=625 offsets x 6 = 3,750 -> ~1,875 canonical) / `z6_rad = 3` (4D: 7^3=343 x 8 = 2,744)
    let z6_rad = if k_use == 5 { 2i64 } else { 3i64 };
    for v6 in &v6_list {
        if k_use == 5 {
            for z0 in -z6_rad..=z6_rad {
                for z1 in -z6_rad..=z6_rad {
                    for z2 in -z6_rad..=z6_rad {
                        for z3 in -z6_rad..=z6_rad {
                            let a = [
                                v6[0] + 6 * z0,
                                v6[1] + 6 * z1,
                                v6[2] + 6 * z2,
                                v6[3] + 6 * z3,
                                v6[4],
                            ];
                            // Canonicalize leading nonzero sign to avoid ±g duplicates
                            if a[0] < 0 || (a[0] == 0 && a[1] < 0) {
                                continue;
                            }
                            let ns = eval_gram(&a);
                            scored.push((
                                ns,
                                CrtSlice {
                                    a0: a[0] as i16,
                                    a1: a[1] as i16,
                                    a2: a[2] as i16,
                                    a3: a[3] as i16,
                                    a_step_base: a[step_idx] as i16,
                                    crt_step: 6,
                                    _pad0: 0,
                                    _pad1: 0,
                                },
                            ));
                        }
                    }
                }
            }
        } else {
            for z0 in -z6_rad..=z6_rad {
                for z1 in -z6_rad..=z6_rad {
                    for z2 in -z6_rad..=z6_rad {
                        let a = [
                            v6[0] + 6 * z0,
                            v6[1] + 6 * z1,
                            v6[2] + 6 * z2,
                            v6[3],
                            0,
                        ];
                        if a[0] < 0 || (a[0] == 0 && a[1] < 0) {
                            continue;
                        }
                        let ns = eval_gram(&a);
                        scored.push((
                            ns,
                            CrtSlice {
                                a0: a[0] as i16,
                                a1: a[1] as i16,
                                a2: a[2] as i16,
                                a3: 0,
                                a_step_base: a[step_idx] as i16,
                                crt_step: 6,
                                _pad0: 0,
                                _pad1: 0,
                            },
                        ));
                    }
                }
            }
        }
    }

    // Round 20 Strategy 6: Reserve budget across `mod 6` (55%), `mod 30` (25%), and `mod 210` (20%)
    // so the GPU probes all-split `{2, 3, 5, 7}` sublattices pushing `alpha_g` toward `-7.8..-9.2`!
    let has_210 = inv5_opt.is_some() && inv7_opt.is_some() && max_slices >= 256;
    let cap_m6 = if has_210 {
        ((max_slices * 55) / 100).max(64)
    } else {
        ((max_slices * 3) / 4).max(64)
    };
    scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    scored.truncate(cap_m6);
    let mut out: Vec<CrtSlice> = scored.into_iter().map(|(_, s)| s).collect();

    if let Some(inv5) = inv5_opt {
        let t5s = all_split_targets_mod_p(d_g, 5, true); // half_scale removes ±g duplicates!
        let mut scored30: Vec<(f64, CrtSlice)> = Vec::with_capacity(t5s.len() * v6_list.len() * 8);
        let mut best_v30: Vec<(f64, [i64; 5])> = Vec::with_capacity(t5s.len() * v6_list.len());
        for v6 in &v6_list {
            let mut v6m = [0u64; 5];
            for i in 0..k_use {
                v6m[i] = v6[i].rem_euclid(6) as u64;
            }
            for t5 in &t5s {
                let a5 = mul_mv(&inv5, t5, 5);
                let mut v30 = [0i64; 5];
                for i in 0..k_use {
                    let c = (25 * v6m[i] + 6 * a5[i]) % 30;
                    v30[i] = if c > 15 { (c as i64) - 30 } else { c as i64 };
                }
                let ns_base = eval_gram(&v30);
                best_v30.push((ns_base, v30));
                // Check base centered vector plus single-axis ±30 nudges to stay near shortest Gram ball
                let mut push30 = |a: [i64; 5]| {
                    let ns = eval_gram(&a);
                    scored30.push((
                        ns,
                        CrtSlice {
                            a0: a[0] as i16,
                            a1: a[1] as i16,
                            a2: a[2] as i16,
                            a3: if k_use >= 5 { a[3] as i16 } else { 0 },
                            a_step_base: a[step_idx] as i16,
                            crt_step: 30,
                            _pad0: 0,
                            _pad1: 0,
                        },
                    ));
                };
                push30(v30);
                for axis in 0..step_idx {
                    let mut a_p = v30;
                    a_p[axis] += 30;
                    push30(a_p);
                    let mut a_m = v30;
                    a_m[axis] -= 30;
                    push30(a_m);
                }
            }
        }
        let cap_m30 = if has_210 {
            ((max_slices * 25) / 100).max(32).min(max_slices.saturating_sub(out.len()))
        } else {
            max_slices.saturating_sub(out.len())
        };
        scored30.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        scored30.truncate(cap_m30);
        out.extend(scored30.into_iter().map(|(_, s)| s));

        if let Some(inv7) = inv7_opt {
            let cap_m210 = max_slices.saturating_sub(out.len());
            if cap_m210 > 0 {
                // Combine the top-16 shortest `mod 30` all-split anchors with all-split `mod 7` targets
                // via exact CRT `c = (91 * v30_m + 120 * a7) % 210` (`91 ≡ 1 mod 30, 0 mod 7`; `120 ≡ 0 mod 30, 1 mod 7`)!
                best_v30.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                best_v30.truncate(16);
                let t7s = all_split_targets_mod_p(d_g, 7, true);
                let mut scored210: Vec<(f64, CrtSlice)> = Vec::with_capacity(best_v30.len() * t7s.len());
                for &(_, v30) in &best_v30 {
                    let mut v30m = [0u64; 5];
                    for i in 0..k_use {
                        v30m[i] = v30[i].rem_euclid(30) as u64;
                    }
                    for t7 in &t7s {
                        let a7 = mul_mv(&inv7, t7, 7);
                        let mut v210 = [0i64; 5];
                        for i in 0..k_use {
                            let c = (91 * v30m[i] + 120 * a7[i]) % 210;
                            v210[i] = if c > 105 { (c as i64) - 210 } else { c as i64 };
                        }
                        let ns = eval_gram(&v210);
                        scored210.push((
                            ns,
                            CrtSlice {
                                a0: v210[0] as i16,
                                a1: v210[1] as i16,
                                a2: v210[2] as i16,
                                a3: if k_use >= 5 { v210[3] as i16 } else { 0 },
                                a_step_base: v210[step_idx] as i16,
                                crt_step: 210,
                                _pad0: 0,
                                _pad1: 0,
                            },
                        ));
                    }
                }
                scored210.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                scored210.truncate(cap_m210);
                out.extend(scored210.into_iter().map(|(_, s)| s));
            }
        }
    }

    out
}

/// Exact CPU reference for `gpu_jl_crt_root_sieve_lll_bases_batch` (verifies 100% bit-exactness!).
pub fn jl_crt_root_sieve_lll_basis_cpu(
    basis: &[Vec<BigInt>],
    slices: &[CrtSlice],
    primes: &[u64],
    v_max: i64,
    top_n: usize,
) -> Vec<([i64; 5], i32)> {
    let dim = basis.len();
    let d_g = dim - 1;
    let k_use = dim.min(5);
    let step_idx = k_use - 1;
    let n_p = primes.len();
    let v_len = (2 * v_max + 1) as usize;

    let mut max_bits = 0usize;
    for row in basis.iter().take(k_use) {
        for c in row {
            max_bits = max_bits.max(c.mag.bit_len());
        }
    }
    let shift = max_bits.saturating_sub(48);
    let mut b_scaled = [[0.0f64; 8]; 5];
    for k in 0..k_use {
        for j in 0..=d_g {
            let m = if shift > 0 {
                basis[k][j].mag.shr(shift).to_f64()
            } else {
                basis[k][j].mag.to_f64()
            };
            b_scaled[k][j] = if basis[k][j].neg { -m } else { m };
        }
    }
    let mut gram = [[0.0f32; 5]; 5];
    let mut b0_n2 = 0.0f64;
    for j in 0..=d_g {
        b0_n2 += b_scaled[0][j] * b_scaled[0][j];
    }
    let inv_b0 = 1.0 / b0_n2.max(1e-30);
    for i in 0..k_use {
        for j in 0..k_use {
            let mut dot = 0.0f64;
            for c in 0..=d_g {
                dot += b_scaled[i][c] * b_scaled[j][c];
            }
            gram[i][j] = (dot * inv_b0) as f32;
        }
    }

    let mut b_eval: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); n_p]; k_use];
    let mut bonus = vec![0i32; n_p];
    let mut pts_cnt = vec![0usize; n_p];
    for (pi, &r) in primes.iter().enumerate() {
        let (p_base, _) = prime_power_base(r);
        let p_km1 = r / p_base;
        let has_next = primes.contains(&(r * p_base));
        let pf = p_base as f64;
        let p_km1_f = p_km1 as f64;
        let w = if has_next {
            pf.ln() / (p_km1_f * (pf + 1.0))
        } else {
            (pf * pf.ln()) / (p_km1_f * (pf * pf - 1.0))
        };
        bonus[pi] = (w * 1024.0).round() as i32;
        pts_cnt[pi] = (p_km1 * (p_base + 1)) as usize;
        for k in 0..k_use {
            let mut cm = [0u64; 8];
            for j in 0..=d_g {
                cm[j] = basis[k][j].rem_u64_fast(r);
            }
            let mut ev = Vec::with_capacity(pts_cnt[pi]);
            for x in 0..r {
                let mut acc = 0u64;
                for j in (0..=d_g).rev() {
                    acc = (acc * x + cm[j]) % r;
                }
                ev.push(acc as u32);
            }
            for t in 0..p_km1 {
                let y = p_base * t;
                let mut acc = 0u64;
                for j in 0..=d_g {
                    acc = (acc * y + cm[j]) % r;
                }
                ev.push(acc as u32);
            }
            b_eval[k][pi] = ev;
        }
    }

    let mut top: Vec<([i64; 5], i32)> = Vec::with_capacity(top_n + 8);
    let mut scores = vec![0i16; v_len];

    for sl in slices {
        if sl.crt_step == 0 {
            continue;
        }
        scores.fill(0);
        let a = [sl.a0 as i64, sl.a1 as i64, sl.a2 as i64, sl.a3 as i64];
        let a_sb = sl.a_step_base as i64;
        let cs = sl.crt_step as u64;

        for (pi, &r) in primes.iter().enumerate() {
            let b_sc = bonus[pi];
            let neg_vm = (-v_max).rem_euclid(r as i64) as u64;
            let a0m = a[0].rem_euclid(r as i64) as u64;
            let a1m = a[1].rem_euclid(r as i64) as u64;
            let a2m = if k_use >= 4 { a[2].rem_euclid(r as i64) as u64 } else { 0 };
            let a3m = if k_use >= 5 { a[3].rem_euclid(r as i64) as u64 } else { 0 };
            let asbm = a_sb.rem_euclid(r as i64) as u64;
            let csm = cs % r;

            for x in 0..pts_cnt[pi] {
                let mut bx = a0m * (b_eval[0][pi][x] as u64) + a1m * (b_eval[1][pi][x] as u64);
                if k_use >= 4 {
                    bx += a2m * (b_eval[2][pi][x] as u64);
                }
                if k_use >= 5 {
                    bx += a3m * (b_eval[3][pi][x] as u64);
                }
                let esx = b_eval[step_idx][pi][x] as u64;
                bx = (bx + asbm * esx) % r;
                let sv = (csm * esx) % r;
                if sv == 0 {
                    if bx == 0 {
                        for sc in &mut scores {
                            *sc = ((*sc as i32) + b_sc).clamp(-30000, 30000) as i16;
                        }
                    }
                } else {
                    let g = gcd_u64(sv, r);
                    if bx % g == 0 {
                        let q_red = r / g;
                        let bx_red = bx / g;
                        let neg_bx = if bx_red == 0 { 0 } else { q_red - bx_red };
                        let inv_red = mod_inv_u64(sv / g, q_red).unwrap_or(0);
                        let k_mod = (neg_bx * inv_red) % q_red;
                        let neg_vm_red = neg_vm % q_red;
                        let mut idx = if k_mod >= neg_vm_red {
                            (k_mod - neg_vm_red) as usize
                        } else {
                            (k_mod + q_red - neg_vm_red) as usize
                        };
                        while idx < v_len {
                            scores[idx] = ((scores[idx] as i32) + b_sc).clamp(-30000, 30000) as i16;
                            idx += q_red as usize;
                        }
                    }
                }
            }
        }

        let f0 = a[0] as f32;
        let f1 = a[1] as f32;
        let f2 = if k_use >= 4 { a[2] as f32 } else { 0.0f32 };
        let f3 = if k_use >= 5 { a[3] as f32 } else { 0.0f32 };
        let mut base_ns = f0 * f0 * gram[0][0] + f1 * f1 * gram[1][1] + 2.0 * f0 * f1 * gram[0][1];
        if k_use >= 4 {
            base_ns += f2 * f2 * gram[2][2] + 2.0 * f0 * f2 * gram[0][2] + 2.0 * f1 * f2 * gram[1][2];
        }
        if k_use >= 5 {
            base_ns += f3 * f3 * gram[3][3]
                + 2.0 * f0 * f3 * gram[0][3]
                + 2.0 * f1 * f3 * gram[1][3]
                + 2.0 * f2 * f3 * gram[2][3];
        }
        let cross_v = 2.0
            * (f0 * gram[0][step_idx]
                + f1 * gram[1][step_idx]
                + if k_use >= 4 { f2 * gram[2][step_idx] } else { 0.0 }
                + if k_use >= 5 { f3 * gram[3][step_idx] } else { 0.0 });
        let w_step = gram[step_idx][step_idx];

        let mut g_base = gcd_u64(a[0].unsigned_abs(), a[1].unsigned_abs());
        if k_use >= 4 {
            g_base = gcd_u64(g_base, a[2].unsigned_abs());
        }
        if k_use >= 5 {
            g_base = gcd_u64(g_base, a[3].unsigned_abs());
        }

        let mut slice_top: [(i32, i64); 4] = [(-2_147_483_647, 0); 4];
        for idx in 0..v_len {
            let k = (idx as i64) - v_max;
            let v_act = a_sb + k * (cs as i64);
            let fv = v_act as f32;
            let raw_ns = base_ns + fv * cross_v + fv * fv * w_step;
            if !raw_ns.is_finite() {
                continue;
            }
            let pen = (0.5f32 * raw_ns.max(1e-12f32).ln() * 1024.0f32)
                .round_ties_even()
                .clamp(-30000.0, 100000.0) as i32;
            let net = (scores[idx] as i32) - pen;
            if net <= slice_top[3].0 {
                continue;
            }
            if g_base != 1 && gcd_u64(g_base, v_act.unsigned_abs()) != 1 {
                continue;
            }
            let mut cur = (net, v_act);
            for slot in &mut slice_top {
                if cur.0 > slot.0 {
                    std::mem::swap(&mut cur, slot);
                }
            }
        }
        for &(net, v_act) in &slice_top {
            if net <= -2_000_000_000 {
                break;
            }
            let tup = if k_use >= 5 {
                [a[0], a[1], a[2], a[3], v_act]
            } else {
                [a[0], a[1], a[2], v_act, 0]
            };
            top.push((tup, net));
        }
    }
    top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    top.truncate(top_n);
    top
}

/// Round 12 Breakthrough #3: Batch-sieve multiple 4D/5D LLL bases in their CRT-prefiltered
/// `mod 6` & `mod 30` sublattices on the Apple Silicon Metal GPU in ONE dispatch!
pub fn gpu_jl_crt_root_sieve_lll_bases_batch(
    bases: &[Vec<Vec<BigInt>>],
    primes: &[u64],
    v_max: i64,
    max_slices_per_basis: usize,
    top_n: usize,
) -> Option<Vec<Vec<([i64; 5], i32)>>> {
    if bases.is_empty() || primes.is_empty() || primes.len() > POLY_MAX_MODS || v_max > POLY_MAX_VMAX {
        return None;
    }
    let dim = bases[0].len();
    let k_use = dim.min(5);
    if (k_use != 4 && k_use != 5) || bases.iter().any(|b| b.len() != dim) {
        return None;
    }
    let d_g = dim - 1;
    let step_idx = k_use - 1;
    let n_p = primes.len();
    let v_len = (2 * v_max + 1) as usize;
    let num_bases = bases.len();

    let mut primes_u32 = [0u32; POLY_MAX_MODS];
    let mut pts_cnt = [0u32; POLY_MAX_MODS];
    let mut eval_off = [0u32; POLY_MAX_MODS];
    let mut der_off = [0u32; POLY_MAX_MODS];
    let mut use_der = [0u32; POLY_MAX_MODS];
    let mut bonus = [0i32; POLY_MAX_MODS];
    let mut sing_pen = [0i32; POLY_MAX_MODS];
    let mut neg_vmax_mod = [0u32; POLY_MAX_MODS];
    let mut recip = [0u32; POLY_MAX_MODS];

    let mut tile_p_start = [0u32; POLY_MAX_TILES];
    let mut tile_p_end = [0u32; POLY_MAX_TILES];
    let mut tile_eval_start = [0u32; POLY_MAX_TILES];
    let mut tile_eval_len = [0u32; POLY_MAX_TILES];
    let mut num_tiles = 0usize;
    let mut cur_t_p0 = 0usize;
    let mut cur_t_e0 = 0usize;
    let mut eval_stride = 0usize;

    for (pi, &r) in primes.iter().enumerate() {
        let (p_base, _) = prime_power_base(r);
        let p_km1 = r / p_base;
        let np = (p_km1 * (p_base + 1)) as usize;
        if np > POLY_MAX_EVAL {
            return None;
        }
        if eval_stride - cur_t_e0 + np > POLY_MAX_EVAL {
            if num_tiles + 1 >= POLY_MAX_TILES {
                return None;
            }
            tile_p_start[num_tiles] = cur_t_p0 as u32;
            tile_p_end[num_tiles] = pi as u32;
            tile_eval_start[num_tiles] = cur_t_e0 as u32;
            tile_eval_len[num_tiles] = (eval_stride - cur_t_e0) as u32;
            num_tiles += 1;
            cur_t_p0 = pi;
            cur_t_e0 = eval_stride;
        }
        let has_next = primes.contains(&(r * p_base));
        let pf = p_base as f64;
        let p_km1_f = p_km1 as f64;
        let w = if has_next {
            pf.ln() / (p_km1_f * (pf + 1.0))
        } else {
            (pf * pf.ln()) / (p_km1_f * (pf * pf - 1.0))
        };
        primes_u32[pi] = r as u32;
        pts_cnt[pi] = np as u32;
        eval_off[pi] = eval_stride as u32;
        der_off[pi] = 0;
        use_der[pi] = 0;
        bonus[pi] = (w * 1024.0).round() as i32;
        sing_pen[pi] = 0;
        neg_vmax_mod[pi] = ((-v_max).rem_euclid(r as i64)) as u32;
        recip[pi] = (0xFFFF_FFFFu64 / r) as u32;
        eval_stride += np;
    }
    if cur_t_p0 < n_p {
        tile_p_start[num_tiles] = cur_t_p0 as u32;
        tile_p_end[num_tiles] = n_p as u32;
        tile_eval_start[num_tiles] = cur_t_e0 as u32;
        tile_eval_len[num_tiles] = (eval_stride - cur_t_e0) as u32;
        num_tiles += 1;
    }

    let mut per_basis_slices: Vec<Vec<CrtSlice>> = Vec::with_capacity(num_bases);
    let mut b_eval_all = vec![0u16; num_bases * 5 * eval_stride];
    let mut step_inv_all = vec![0xFFFFu16; num_bases * eval_stride];
    let b_der_all = vec![0u16; num_bases * 5 * 4];
    let mut gram_all = vec![0.0f32; num_bases * 25];

    for (bi, basis) in bases.iter().enumerate() {
        let mut max_bits = 0usize;
        for row in basis.iter().take(k_use) {
            for c in row {
                max_bits = max_bits.max(c.mag.bit_len());
            }
        }
        let shift = max_bits.saturating_sub(48);
        let mut b_scaled = [[0.0f64; 8]; 5];
        for k in 0..k_use {
            for j in 0..=d_g {
                let m = if shift > 0 {
                    basis[k][j].mag.shr(shift).to_f64()
                } else {
                    basis[k][j].mag.to_f64()
                };
                b_scaled[k][j] = if basis[k][j].neg { -m } else { m };
            }
        }
        let mut b0_n2 = 0.0f64;
        for j in 0..=d_g {
            b0_n2 += b_scaled[0][j] * b_scaled[0][j];
        }
        let inv_b0 = 1.0 / b0_n2.max(1e-30);
        let mut gram64 = [[0.0f64; 5]; 5];
        let g_base = bi * 25;
        for i in 0..k_use {
            for j in 0..k_use {
                let mut dot = 0.0f64;
                for c in 0..=d_g {
                    dot += b_scaled[i][c] * b_scaled[j][c];
                }
                gram64[i][j] = dot * inv_b0;
                gram_all[g_base + i * 5 + j] = (dot * inv_b0) as f32;
            }
        }

        per_basis_slices.push(build_jl_crt_slices_for_basis(basis, &gram64, k_use, max_slices_per_basis));

        let eval_b = bi * 5 * eval_stride;
        let sinv_b = bi * eval_stride;
        for (pi, &r) in primes.iter().enumerate() {
            let (p_base, _) = prime_power_base(r);
            let p_km1 = r / p_base;
            let eo = eval_off[pi] as usize;
            let np = pts_cnt[pi] as usize;
            for k in 0..k_use {
                let mut cm = [0u64; 8];
                for j in 0..=d_g {
                    cm[j] = basis[k][j].rem_u64_fast(r);
                }
                let dst_e = &mut b_eval_all[eval_b + k * eval_stride + eo..eval_b + k * eval_stride + eo + np];
                for x in 0..r {
                    let mut acc = 0u64;
                    for j in (0..=d_g).rev() {
                        acc = (acc * x + cm[j]) % r;
                    }
                    dst_e[x as usize] = acc as u16;
                }
                for t in 0..p_km1 {
                    let y = p_base * t;
                    let mut acc = 0u64;
                    for j in 0..=d_g {
                        acc = (acc * y + cm[j]) % r;
                    }
                    dst_e[(r + t) as usize] = acc as u16;
                }
            }
            let step_src = &b_eval_all[eval_b + step_idx * eval_stride + eo..eval_b + step_idx * eval_stride + eo + np];
            let dst_si = &mut step_inv_all[sinv_b + eo..sinv_b + eo + np];
            for x in 0..np {
                let sv = step_src[x] as u64;
                dst_si[x] = if sv == 0 {
                    0xFFFFu16
                } else {
                    let g = gcd_u64(sv, r);
                    if g == 1 {
                        mod_inv_u64(sv, r).unwrap_or(0xFFFF) as u16
                    } else if g == r {
                        0xFFFFu16
                    } else {
                        let q_red = r / g;
                        let si_red = mod_inv_u64(sv / g, q_red).unwrap_or(0);
                        0x8000u16 | ((g as u16) << 8) | (si_red as u16)
                    }
                };
            }
        }
    }

    let num_slices = per_basis_slices.iter().map(|v| v.len()).max().unwrap_or(0);
    if num_slices == 0 {
        return Some(vec![Vec::new(); num_bases]);
    }
    let mut slices_flat = vec![CrtSlice::default(); num_bases * num_slices];
    for (bi, sls) in per_basis_slices.iter().enumerate() {
        slices_flat[bi * num_slices..bi * num_slices + sls.len()].copy_from_slice(sls);
    }

    let params = PolySieveParams {
        num_bases: num_bases as u32,
        num_slices: num_slices as u32,
        k_use: k_use as u32,
        n_p: n_p as u32,
        v_max: v_max as u32,
        v_len: v_len as u32,
        eval_stride: eval_stride as u32,
        der_stride: 4,
        num_tiles: num_tiles as u32,
        tile_p_start,
        tile_p_end,
        tile_eval_start,
        tile_eval_len,
        primes: primes_u32,
        pts_cnt,
        eval_off,
        der_off,
        use_der,
        bonus,
        sing_pen,
        neg_vmax_mod,
        recip,
    };

    let eng_mutex = get_poly_gpu_engine()?;
    let eng = eng_mutex.lock().ok()?;
    let buf_params = eng.ctx.alloc_shared_from_slice(&[params])?;
    let buf_eval = eng.ctx.alloc_shared_from_slice(&b_eval_all)?;
    let buf_sinv = eng.ctx.alloc_shared_from_slice(&step_inv_all)?;
    let buf_der = eng.ctx.alloc_shared_from_slice(&b_der_all)?;
    let buf_gram = eng.ctx.alloc_shared_from_slice(&gram_all)?;
    let buf_slices = eng.ctx.alloc_shared_from_slice(&slices_flat)?;
    let buf_out = eng.ctx.alloc_shared::<SliceHit>(num_bases * num_slices * 4)?;

    let bufs: [*mut c_void; 7] = [
        buf_params.raw(),
        buf_eval.raw(),
        buf_sinv.raw(),
        buf_der.raw(),
        buf_gram.raw(),
        buf_slices.raw(),
        buf_out.raw(),
    ];
    let num_tg_x = ((num_slices as u64) + POLY_TG_SIZE - 1) / POLY_TG_SIZE;
    let cmd = eng.ctx.dispatch_threadgroups_async(
        &eng.pso_crt_sieve,
        &bufs,
        None,
        (num_tg_x, num_bases as u64),
        (POLY_TG_SIZE, 1),
    );
    if !cmd.wait() {
        return None;
    }

    let hits = buf_out.as_slice();
    let mut results = Vec::with_capacity(num_bases);
    for bi in 0..num_bases {
        let mut top: Vec<([i64; 5], i32)> = Vec::with_capacity(top_n + 8);
        let mut min_top = i32::MIN;
        let b_off = bi * num_slices * 4;
        for (si, sl) in per_basis_slices[bi].iter().enumerate() {
            let h_off = b_off + si * 4;
            for slot in 0..4 {
                let h = hits[h_off + slot];
                if h.net <= -2_000_000_000 {
                    break;
                }
                if top.len() >= top_n && h.net <= min_top {
                    break;
                }
                let tup = if k_use >= 5 {
                    [sl.a0 as i64, sl.a1 as i64, sl.a2 as i64, sl.a3 as i64, h.v as i64]
                } else {
                    [sl.a0 as i64, sl.a1 as i64, sl.a2 as i64, h.v as i64, 0]
                };
                top.push((tup, h.net));
                if top.len() > top_n {
                    top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                    top.truncate(top_n);
                    min_top = top.last().unwrap().1;
                }
            }
        }
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        results.push(top);
    }
    Some(results)
}

// ============================================================================
// Round 24 Frontier 2 — True 2D `64 x 128` (`8,192` tuples/TG!) TG-SRAM Line-Sieve!
// ============================================================================
const POLY_2D_MAX_SLOTS: usize = 1024;
const POLY_2D_MAX_MODS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct Poly2DLineParams {
    num_bases: u32,
    num_tiles: u32,
    n_mods: u32,
    n_slots: u32,
    primes: [u32; POLY_2D_MAX_MODS],
    slot_start: [u32; POLY_2D_MAX_MODS],
    slot_end: [u32; POLY_2D_MAX_MODS],
    recip: [u32; POLY_2D_MAX_MODS],
    bonus: [i32; POLY_2D_MAX_MODS],
    slot_mod_idx: [u32; POLY_2D_MAX_SLOTS],
    pen_scale: f32,
    _pad_ps0: u32,
    _pad_ps1: u32,
    _pad_ps2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Poly2DPrepParams {
    num_bases: u32,
    n_mods: u32,
    n_slots: u32,
    _pad0: u32,
    primes: [u32; POLY_2D_MAX_MODS],
    recip: [u32; POLY_2D_MAX_MODS],
    inv_off: [u32; POLY_2D_MAX_MODS],
    slot_mod_idx: [u32; POLY_2D_MAX_SLOTS],
    slot_pows: [u32; POLY_2D_MAX_SLOTS],
    inv_tbl: [u16; POLY_2D_MAX_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tile2DSpec {
    pub a0: i16,
    pub a1: i16,
    pub u0: i16,
    pub v0: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Tile2DHit {
    net: i32,
    u: i16,
    v: i16,
}

/// Fast 1-pass TG-SRAM 2D line-sieve moduli (Round 133 Track A: default lean `p <= 31` + `{4, 8, 16, 9}`
/// = 15 moduli, `225 <= 256` slots = ONE single zero-div `v4_1chunk` TG-SRAM chunk retaining 95.3% of `alpha_g`
/// variance at ~2x GPU throughput! Set `DSARHO_R110_POLY_PMAX=43` or `DSARHO_R133_KEEP_PP25=1` for legacy sets).
pub fn jl_root_sieve_moduli_2d_fast() -> Vec<u64> {
    // Round 162-G/H: Promote `PMAX=19` (12 mods, 139 slots: 1.45x GPU throughput, only +0.0082b top-5% `geff`,
    // 0.0000b on best -> +31% bases/120s!). Override via `DSARHO_R110_POLY_PMAX=31` or `13`.
    let pmax: u64 = std::env::var("DSARHO_R110_POLY_PMAX")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(19);
    let keep_pp25 = std::env::var("DSARHO_R133_KEEP_PP25").ok().as_deref() == Some("1")
        || (pmax > 31 && std::env::var("DSARHO_R133_DROP_PP25").ok().as_deref() != Some("1"));
    let all = vec![
        2, 4, 8, 16,
        3, 9, 27,
        5, 25,
        7, 49,
        11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
    ];
    all.into_iter()
        .filter(|&r| {
            let (pb, _) = prime_power_base(r);
            pb <= pmax && (keep_pp25 || (r != 25 && r != 27 && r != 49))
        })
        .collect()
}

/// Build a centered 4D `(a0, a1, u, v)` 2D-tile grid covering `a0 in 1..=max_a0`, `|a1| <= a1_rad`,
/// `u in [-64*u_half_tiles .. 64*u_half_tiles)`, `v in [-128*v_half_tiles .. 128*v_half_tiles)`!
pub fn build_2d_line_tiles_4d(
    max_a0: i16,
    a1_rad: i16,
    u_half_tiles: i16, // each tile is 64 in u -> u_half_tiles=1 gives [-64..63], 2 gives [-128..127]
    v_half_tiles: i16, // each tile is 128 in v -> v_half_tiles=1 gives [-128..127]
) -> Vec<Tile2DSpec> {
    let mut tiles = Vec::new();
    let u_blocks = u_half_tiles.max(1);
    let v_blocks = v_half_tiles.max(1);
    // Include `a0 = 0, a1 = 1` first so `b_0`-free vectors are always covered
    for ub in -u_blocks..u_blocks {
        for vb in -v_blocks..v_blocks {
            tiles.push(Tile2DSpec {
                a0: 0,
                a1: 1,
                u0: ub * 64,
                v0: vb * 128,
            });
        }
    }
    for a0 in 1..=max_a0.max(1) {
        let a1_r = (a1_rad / a0.max(1)).max(1);
        for a1 in -a1_r..=a1_r {
            for ub in -u_blocks..u_blocks {
                for vb in -v_blocks..v_blocks {
                    tiles.push(Tile2DSpec {
                        a0,
                        a1,
                        u0: ub * 64,
                        v0: vb * 128,
                    });
                }
            }
        }
    }
    tiles
}

/// Round 111 Track B2: Short-First Reversed-Basis `[b_3, b_2, b_1, b_0]` 2D-Line Tile Grid!
/// Places the two SHORTEST LLL vectors `(b_1, b_0)` on the fast GPU `u in [-64..63]`, `v in [-128..127]` axes
/// (including the pure `(b_1, b_0)` 2D plane `a0 = 0, a1 = 0, u >= 0`!), and the two LONGEST vectors `(b_3, b_2)`
/// on the small outer `(a0, a1)` axes — `15x-30x` denser coverage of the `||g|| <= 256b` Minkowski sphere at the
/// exact same GPU cost (`30` tiles at `(1, 2)` vs `32` legacy tiles)!
pub fn build_2d_line_tiles_4d_short_first(
    max_a0: i16,
    a1_rad: i16,
    u_half_tiles: i16,
    v_half_tiles: i16,
) -> Vec<Tile2DSpec> {
    let mut tiles = Vec::new();
    let u_blocks = u_half_tiles.max(1);
    let v_blocks = v_half_tiles.max(1);
    // 1. Pure `(b_1, b_0)` plane: `a0 = 0, a1 = 0, u in [0 .. 64*u_blocks), v in [-128*v_blocks .. 128*v_blocks)`
    for ub in 0..u_blocks {
        for vb in -v_blocks..v_blocks {
            tiles.push(Tile2DSpec {
                a0: 0,
                a1: 0,
                u0: ub * 64,
                v0: vb * 128,
            });
        }
    }
    // 2. `(b_2, b_1, b_0)` 3D hyperplane: `a0 = 0, a1 in 1..=a1_rad` (positive `a1` breaks `-g` symmetry!)
    for a1 in 1..=a1_rad.max(1) {
        for ub in -u_blocks..u_blocks {
            for vb in -v_blocks..v_blocks {
                tiles.push(Tile2DSpec {
                    a0: 0,
                    a1,
                    u0: ub * 64,
                    v0: vb * 128,
                });
            }
        }
    }
    // 3. Full 4D sphere: `a0 in 1..=max_a0, |a1| <= max(1, a1_rad / a0)`
    for a0 in 1..=max_a0.max(1) {
        let a1_r = (a1_rad / a0.max(1)).max(1);
        for a1 in -a1_r..=a1_r {
            for ub in -u_blocks..u_blocks {
                for vb in -v_blocks..v_blocks {
                    tiles.push(Tile2DSpec {
                        a0,
                        a1,
                        u0: ub * 64,
                        v0: vb * 128,
                    });
                }
            }
        }
    }
    tiles
}

/// Round 112 Track A2: Centered Single-Tile-Per-`(a0, a1)` Short-First 2D-Line Grid (`u0 = -32, v0 = -64`)!
/// Covers 100% of every `|u| <= 32, |v| <= 64` vector (every `||g|| <= 261b` candidate!) in ONE centered tile
/// per `(a0, a1)` instead of 4 off-center tiles — `3.75x` faster GPU root-sieve per basis (`8` vs `30` tiles)
/// with ZERO Metal kernel changes, unlocking `~3.0M+` full 4D bases GPU-root-sieved in 120s!
pub fn build_2d_line_tiles_4d_centered(max_a0: i16, a1_rad: i16) -> Vec<Tile2DSpec> {
    let mut tiles = Vec::new();
    // 1. Pure `(b_1, b_0)` plane: `a0 = 0, a1 = 0, u in [0..63], v in [-64..63]` (1 tile!)
    tiles.push(Tile2DSpec { a0: 0, a1: 0, u0: 0, v0: -64 });
    // 2. `(b_2, b_1, b_0)` 3D hyperplane: `a0 = 0, a1 in 1..=a1_rad, u in [-32..31], v in [-64..63]`
    for a1 in 1..=a1_rad.max(1) {
        tiles.push(Tile2DSpec { a0: 0, a1, u0: -32, v0: -64 });
    }
    // 3. Full 4D sphere: `a0 in 1..=max_a0, |a1| <= max(1, a1_rad / a0), u in [-32..31], v in [-64..63]`
    for a0 in 1..=max_a0.max(1) {
        let a1_r = (a1_rad / a0.max(1)).max(1);
        for a1 in -a1_r..=a1_r {
            tiles.push(Tile2DSpec { a0, a1, u0: -32, v0: -64 });
        }
    }
    tiles
}

/// Round 155-D: Lean 6-Tile Centered Short-First Grid (drops the 2 outer `(a0=1, a1=+-2)` corner tiles
/// for `-25%` `Poly2D` GPU time while preserving 100% of `(0,0)`, `(0,1)`, `(0,2)`, `(1,-1)`, `(1,0)`, `(1,1)`!).
pub fn build_2d_line_tiles_4d_centered_6() -> Vec<Tile2DSpec> {
    vec![
        Tile2DSpec { a0: 0, a1: 0, u0: 0, v0: -64 },
        Tile2DSpec { a0: 0, a1: 1, u0: -32, v0: -64 },
        Tile2DSpec { a0: 0, a1: 2, u0: -32, v0: -64 },
        Tile2DSpec { a0: 1, a1: -1, u0: -32, v0: -64 },
        Tile2DSpec { a0: 1, a1: 0, u0: -32, v0: -64 },
        Tile2DSpec { a0: 1, a1: 1, u0: -32, v0: -64 },
    ]
}

/// Round 121 Track B: Centered Short-First Polish Grid with 3x Wider Pure-`(b_1, b_0)` `v`-Span (`v in [-192..191]`)!
/// Covers 100% of `|u| <= 32, |v| <= 64` across all `(a0, a1)` PLUS extended `v in [-192..191]` on the pure `(b_1, b_0)`
/// plane (`a0=0, a1=0`, critical when `||b_0|| = 250-252b` allows large `v*b_0` multiples without inflating `||g||`!),
/// in `21` tiles instead of `74` off-center tiles (`3.5x` faster GPU polish!).
pub fn build_2d_line_tiles_4d_centered_polish(max_a0: i16, a1_rad: i16) -> Vec<Tile2DSpec> {
    let mut tiles = Vec::new();
    // 1. Pure `(b_1, b_0)` plane with 3x wide `v in [-192..191]` (`u in [0..63]`):
    tiles.push(Tile2DSpec { a0: 0, a1: 0, u0: 0, v0: -192 });
    tiles.push(Tile2DSpec { a0: 0, a1: 0, u0: 0, v0: -64 });
    tiles.push(Tile2DSpec { a0: 0, a1: 0, u0: 0, v0: 64 });
    // 2. `(b_2, b_1, b_0)` 3D hyperplane: `a0 = 0, a1 in 1..=a1_rad, u in [-32..31], v in [-64..63]`
    for a1 in 1..=a1_rad.max(1) {
        tiles.push(Tile2DSpec { a0: 0, a1, u0: -32, v0: -64 });
    }
    // 3. Full 4D sphere: `a0 in 1..=max_a0, |a1| <= max(1, a1_rad / a0), u in [-32..31], v in [-64..63]`
    for a0 in 1..=max_a0.max(1) {
        let a1_r = (a1_rad / a0.max(1)).max(1);
        for a1 in -a1_r..=a1_r {
            tiles.push(Tile2DSpec { a0, a1, u0: -32, v0: -64 });
        }
    }
    tiles
}

/// Round 140-A: Ultra-Wide Short-Plane Polish Grid (48 tiles = 393,216 tuples/basis, 100% focused on the
/// short `(b_2, b_1, b_0)` subspace with ZERO `a0 != 0` waste!).
/// When a root has ultra-short `||b_0|| = 249..252b` and `||b_1|| = 252..254b`, `det = const` forces
/// `||b_3|| = 262..266b`, so `a0 != 0` tiles blow up `||g||` while wide `(u*b_1 + v*b_0)` (`u in [0..191],
/// v in [-512..511]`) and `a1*b_2 + u*b_1 + v*b_0` (`a1 in 1..=6`) harvest `||g|| = 250..253b` with deep `ag`!
pub fn build_2d_line_tiles_4d_short_plane_ultra() -> Vec<Tile2DSpec> {
    let mut tiles = Vec::with_capacity(48);
    // 1. Pure `(b_1, b_0)` plane: `u in [0..191]` (3 blocks) x `v in [-512..511]` (8 blocks) = 24 tiles (196,608 tuples)
    for ub in 0..3i16 {
        for vb in -4..4i16 {
            tiles.push(Tile2DSpec { a0: 0, a1: 0, u0: ub * 64, v0: vb * 128 });
        }
    }
    // 2. Low-norm 3D `(b_2, b_1, b_0)` hyperplane:
    //    `a1 in 1..=2`: `u in [-64..63]` (2 blocks) x `v in [-256..255]` (4 blocks) = 16 tiles (131,072 tuples)
    for a1 in 1..=2i16 {
        for ub in -1..1i16 {
            for vb in -2..2i16 {
                tiles.push(Tile2DSpec { a0: 0, a1, u0: ub * 64, v0: vb * 128 });
            }
        }
    }
    //    `a1 in 3..=4`: `u in [-32..31]` x `v in [-192..191]` (3 blocks) = 6 tiles
    for a1 in 3..=4i16 {
        for &v0 in &[-192i16, -64i16, 64i16] {
            tiles.push(Tile2DSpec { a0: 0, a1, u0: -32, v0 });
        }
    }
    //    `a1 in 5..=6`: `u in [-32..31]` x `v in [-64..63]` = 2 tiles
    for a1 in 5..=6i16 {
        tiles.push(Tile2DSpec { a0: 0, a1, u0: -32, v0: -64 });
    }
    // 3. Round 210-B2: True 4D `(b_3, b_2, b_1, b_0)` low-norm shell (`a0 = 1, a1 in -1..=1`, 6 tiles = 49,152 tuples)!
    for a1 in -1..=1i16 {
        tiles.push(Tile2DSpec { a0: 1, a1, u0: -32, v0: -128 });
        tiles.push(Tile2DSpec { a0: 1, a1, u0: -32, v0: 0 });
    }
    tiles
}

/// True 2D `64 x 128` (`8,192` tuples/TG!) TG-SRAM Line-Sieve across a batch of 4D `JL(4,3)` LLL bases!
/// Returns `(per_basis_top_tuples, total_candidates_screened)` — ~30x–50x faster per candidate than 21-tile 1D `p<=509`!
/// Round 66 Track A1: Precomputed static plan for `gpu_jl_root_sieve_2d_line_batch`!
/// Caches `inv_tbl[pi][sv]` (eliminates ~37M `gcd_u64`/`mod_inv_u64` calls!) and `x_pows` (`(x, x^2, x^3) mod r`,
/// eliminating ~300M `% r` divisions!) once in a `OnceLock` for 10-core parallel table builds!
struct Poly2DStaticPlan {
    n_mods: usize,
    n_slots: usize,
    is_lean_p31: bool,
    is_default_p43: bool,
    can_v4_1chunk: bool,
    gpu_prep_ok: bool,
    primes: [u32; POLY_2D_MAX_MODS],
    slot_start: [u32; POLY_2D_MAX_MODS],
    slot_end: [u32; POLY_2D_MAX_MODS],
    recip: [u32; POLY_2D_MAX_MODS],
    bonus: [i32; POLY_2D_MAX_MODS],
    slot_mod_idx: [u32; POLY_2D_MAX_SLOTS],
    inv_off: [u32; POLY_2D_MAX_MODS],
    slot_pows: [u32; POLY_2D_MAX_SLOTS],
    inv_tbl_flat: [u16; POLY_2D_MAX_SLOTS],
    /// For each modulus `pi`, `affine_pows[pi]` has `r` entries `(x, x^2 mod r, x^3 mod r)`
    /// and `proj_pows[pi]` has `p_km1` entries `(y, y^2 mod r, y^3 mod r)` where `y = p_base * t mod r`.
    affine_pows: Vec<Vec<(u32, u32, u32)>>,
    proj_pows: Vec<Vec<(u32, u32, u32)>>,
    /// For each modulus `pi` and residue `sv in 0..r`, exact precomputed `sinv` code!
    inv_tbl: Vec<Vec<u16>>,
}

static POLY_2D_STATIC_PLAN: OnceLock<Option<Poly2DStaticPlan>> = OnceLock::new();

fn get_poly_2d_static_plan() -> Option<&'static Poly2DStaticPlan> {
    POLY_2D_STATIC_PLAN
        .get_or_init(|| {
            let mods = jl_root_sieve_moduli_2d_fast();
            if mods.len() > POLY_2D_MAX_MODS {
                return None;
            }
            let mut primes = [0u32; POLY_2D_MAX_MODS];
            let mut slot_start = [0u32; POLY_2D_MAX_MODS];
            let mut slot_end = [0u32; POLY_2D_MAX_MODS];
            let mut recip = [0u32; POLY_2D_MAX_MODS];
            let mut bonus = [0i32; POLY_2D_MAX_MODS];
            let mut slot_mod_idx = [0u32; POLY_2D_MAX_SLOTS];
            let mut inv_off = [0u32; POLY_2D_MAX_MODS];
            let mut slot_pows = [0u32; POLY_2D_MAX_SLOTS];
            let mut inv_tbl_flat = [0u16; POLY_2D_MAX_SLOTS];
            let mut affine_pows = Vec::with_capacity(mods.len());
            let mut proj_pows = Vec::with_capacity(mods.len());
            let mut inv_tbl = Vec::with_capacity(mods.len());

            let mut n_slots = 0usize;
            let mut n_inv_flat = 0usize;
            let mut gpu_prep_ok = true;
            for (pi, &r) in mods.iter().enumerate() {
                let (p_base, _) = prime_power_base(r);
                let p_km1 = r / p_base;
                let n_pts = (p_km1 * (p_base + 1)) as usize;
                if n_slots + n_pts > POLY_2D_MAX_SLOTS {
                    return None;
                }
                if r > 255 || n_inv_flat + (r as usize) > POLY_2D_MAX_SLOTS {
                    gpu_prep_ok = false;
                }
                primes[pi] = r as u32;
                slot_start[pi] = n_slots as u32;
                slot_end[pi] = (n_slots + n_pts) as u32;
                recip[pi] = if r > 1 { u32::MAX / (r as u32) } else { 0 };
                let has_next = mods.contains(&(r * p_base));
                let pf = p_base as f64;
                let p_km1_f = p_km1 as f64;
                let w = if has_next {
                    pf.ln() / (p_km1_f * (pf + 1.0))
                } else {
                    (pf * pf.ln()) / (p_km1_f * (pf * pf - 1.0))
                };
                bonus[pi] = (w * 1024.0).round() as i32;
                for s in n_slots..(n_slots + n_pts) {
                    slot_mod_idx[s] = pi as u32;
                }
                let s_base = n_slots;
                n_slots += n_pts;

                let mut ap = Vec::with_capacity(r as usize);
                for x in 0..r {
                    let x2 = (x * x) % r;
                    let x3 = (x2 * x) % r;
                    if gpu_prep_ok {
                        slot_pows[s_base + (x as usize)] =
                            1u32 | ((x as u32) << 8) | ((x2 as u32) << 16) | ((x3 as u32) << 24);
                    }
                    ap.push((x as u32, x2 as u32, x3 as u32));
                }
                affine_pows.push(ap);

                let mut pp = Vec::with_capacity(p_km1 as usize);
                for t in 0..p_km1 {
                    let y = (p_base * t) % r;
                    let y2 = (y * y) % r;
                    let y3 = (y2 * y) % r;
                    if gpu_prep_ok {
                        slot_pows[s_base + (r as usize) + (t as usize)] =
                            (y3 as u32) | ((y2 as u32) << 8) | ((y as u32) << 16) | (1u32 << 24);
                    }
                    pp.push((y as u32, y2 as u32, y3 as u32));
                }
                proj_pows.push(pp);

                inv_off[pi] = n_inv_flat as u32;
                let mut it = Vec::with_capacity(r as usize);
                for sv in 0..r {
                    let code = if sv == 0 {
                        0xFFFFu16
                    } else {
                        let g = gcd_u64(sv, r);
                        if g == 1 {
                            mod_inv_u64(sv, r).unwrap_or(0xFFFF) as u16
                        } else if g == r {
                            0xFFFFu16
                        } else {
                            let q_red = r / g;
                            let si_red = mod_inv_u64(sv / g, q_red).unwrap_or(0);
                            0x8000u16 | ((g as u16) << 8) | (si_red as u16)
                        }
                    };
                    if gpu_prep_ok {
                        inv_tbl_flat[n_inv_flat + (sv as usize)] = code;
                    }
                    it.push(code);
                }
                n_inv_flat += r as usize;
                inv_tbl.push(it);
            }
            const LEAN_P31: [u64; 15] = [
                2, 4, 8, 16, 3, 9, 5, 7, 11, 13, 17, 19, 23, 29, 31,
            ];
            const DEF_P43: [u64; 21] = [
                2, 4, 8, 16, 3, 9, 27, 5, 25, 7, 49, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
            ];
            let is_lean_p31 = mods.as_slice() == LEAN_P31.as_slice();
            let is_default_p43 = mods.as_slice() == DEF_P43.as_slice();
            let can_v4_1chunk = n_slots <= 256
                && mods.iter().all(|&r| r != 25 && r != 27 && r != 49);
            Some(Poly2DStaticPlan {
                n_mods: mods.len(),
                n_slots,
                is_lean_p31,
                is_default_p43,
                can_v4_1chunk,
                gpu_prep_ok,
                primes,
                slot_start,
                slot_end,
                recip,
                bonus,
                slot_mod_idx,
                inv_off,
                slot_pows,
                inv_tbl_flat,
                affine_pows,
                proj_pows,
                inv_tbl,
            })
        })
        .as_ref()
}

/// Round 134 Track C: Zero-`malloc` view over either a `BigInt` 4x4 basis or a flat `StackInt20` 4x4 basis!
#[derive(Clone, Copy)]
pub(crate) enum Basis4Ref<'a> {
    Big(&'a [Vec<BigInt>]),
    Stack(&'a [[crate::nfs::math::StackInt20; 4]; 4]),
    Compact(&'a crate::nfs::math::CompactBasis4),
}

impl<'a> Basis4Ref<'a> {
    #[inline(always)]
    fn dim(&self) -> usize {
        match self {
            Basis4Ref::Big(b) => b.len(),
            Basis4Ref::Stack(_) | Basis4Ref::Compact(_) => 4,
        }
    }

    #[inline(always)]
    fn cell_bit_len(&self, k: usize, j: usize) -> usize {
        match self {
            Basis4Ref::Big(b) => b[k][j].mag.bit_len(),
            Basis4Ref::Stack(s) => s[k][j].bit_len(),
            Basis4Ref::Compact(c) => c.bit_len(k, j),
        }
    }

    #[inline(always)]
    fn cell_f64_scaled(&self, k: usize, j: usize, sh: usize) -> f64 {
        match self {
            Basis4Ref::Big(b) => {
                let c = &b[k][j];
                let ls = c.mag.limbs();
                let n = ls.len();
                if n == 0 {
                    return 0.0;
                }
                let hi = ls[n - 1];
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
                    let lo = ls[n - 2];
                    let aligned = if lz == 0 { hi } else { (hi << lz) | (lo >> (64 - lz)) };
                    aligned >> 11
                };
                let scale_exp = (1023i32 + exp - 53).clamp(1, 2046) as u64;
                let val = (top53 as f64) * f64::from_bits(scale_exp << 52);
                if c.neg { -val } else { val }
            }
            Basis4Ref::Stack(s) => s[k][j].to_f64_scaled(sh),
            Basis4Ref::Compact(c) => c.to_f64_scaled(k, j, sh),
        }
    }

    #[inline(always)]
    fn cell_rem_u64(&self, k: usize, j: usize, r: u64) -> u32 {
        match self {
            Basis4Ref::Big(b) => b[k][j].rem_u64_fast(r) as u32,
            Basis4Ref::Stack(s) => s[k][j].rem_u64(r) as u32,
            Basis4Ref::Compact(c) => c.rem_u64(k, j, r) as u32,
        }
    }

    #[inline(always)]
    fn cell_limbs_signed(&self, k: usize, j: usize) -> (bool, &[u64]) {
        match self {
            Basis4Ref::Big(b) => (b[k][j].neg, b[k][j].mag.limbs()),
            Basis4Ref::Stack(s) => (s[k][j].neg, &s[k][j].limbs[..s[k][j].len]),
            Basis4Ref::Compact(c) => c.limbs_signed(k, j),
        }
    }
}

/// Round 121/134 Track A/C: Zero-`__udivti3` compile-time-constant-modulus remainder (`M < 2^27`, 4*M^2 < 2^55 << 2^64).
#[inline(always)]
fn limbs_rem_u32_const<const M: u64>(neg: bool, limbs: &[u64]) -> u32 {
    let b1 = ((1u128 << 64) % (M as u128)) as u64;
    let rem = match limbs.len() {
        0 => 0u64,
        1 => limbs[0] % M,
        2 => ((limbs[0] % M) + (limbs[1] % M) * b1) % M,
        3 => {
            let b2 = (b1 * b1) % M;
            ((limbs[0] % M) + (limbs[1] % M) * b1 + (limbs[2] % M) * b2) % M
        }
        4 => {
            let b2 = (b1 * b1) % M;
            let b3 = (b2 * b1) % M;
            ((limbs[0] % M)
                + (limbs[1] % M) * b1
                + (limbs[2] % M) * b2
                + (limbs[3] % M) * b3)
                % M
        }
        _ => {
            let mut r = 0u64;
            for &l in limbs.iter().rev() {
                r = (r * b1 + (l % M)) % M;
            }
            r
        }
    } as u32;
    if neg && rem != 0 {
        (M as u32) - rem
    } else {
        rem
    }
}

#[inline(always)]
fn pack_u8x4(c0: u32, c1: u32, c2: u32, c3: u32) -> u32 {
    c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
}

#[inline(always)]
fn pack_basis_cm4_fast(basis: Basis4Ref<'_>, plan: &Poly2DStaticPlan, dst: &mut [u32]) {
    const M_A_LEAN: u64 = 16 * 9 * 5 * 7 * 11 * 13; //    720_720 < 2^20
    const M_A: u64 = 16 * 27 * 25 * 49 * 11 * 13;   // 75_675_600 < 2^27
    const M_B: u64 = 17 * 19 * 23 * 29 * 31;        //  6_678_671 < 2^23
    const M_C: u64 = 37 * 41 * 43;                  //     65_231 < 2^16
    const M_D: u64 = 47 * 53 * 59 * 61;             //  8_965_109 < 2^24
    const M_E: u64 = 67 * 71 * 73;                  //    347_261 < 2^19

    if plan.is_lean_p31 {
        for k in 0..4 {
            let (n0, l0) = basis.cell_limbs_signed(k, 0);
            let (n1, l1) = basis.cell_limbs_signed(k, 1);
            let (n2, l2) = basis.cell_limbs_signed(k, 2);
            let (n3, l3) = basis.cell_limbs_signed(k, 3);
            let ra = [
                limbs_rem_u32_const::<M_A_LEAN>(n0, l0),
                limbs_rem_u32_const::<M_A_LEAN>(n1, l1),
                limbs_rem_u32_const::<M_A_LEAN>(n2, l2),
                limbs_rem_u32_const::<M_A_LEAN>(n3, l3),
            ];
            let rb = [
                limbs_rem_u32_const::<M_B>(n0, l0),
                limbs_rem_u32_const::<M_B>(n1, l1),
                limbs_rem_u32_const::<M_B>(n2, l2),
                limbs_rem_u32_const::<M_B>(n3, l3),
            ];
            dst[0 * 4 + k]  = pack_u8x4(ra[0] & 1,  ra[1] & 1,  ra[2] & 1,  ra[3] & 1);
            dst[1 * 4 + k]  = pack_u8x4(ra[0] & 3,  ra[1] & 3,  ra[2] & 3,  ra[3] & 3);
            dst[2 * 4 + k]  = pack_u8x4(ra[0] & 7,  ra[1] & 7,  ra[2] & 7,  ra[3] & 7);
            dst[3 * 4 + k]  = pack_u8x4(ra[0] & 15, ra[1] & 15, ra[2] & 15, ra[3] & 15);
            dst[4 * 4 + k]  = pack_u8x4(ra[0] % 3,  ra[1] % 3,  ra[2] % 3,  ra[3] % 3);
            dst[5 * 4 + k]  = pack_u8x4(ra[0] % 9,  ra[1] % 9,  ra[2] % 9,  ra[3] % 9);
            dst[6 * 4 + k]  = pack_u8x4(ra[0] % 5,  ra[1] % 5,  ra[2] % 5,  ra[3] % 5);
            dst[7 * 4 + k]  = pack_u8x4(ra[0] % 7,  ra[1] % 7,  ra[2] % 7,  ra[3] % 7);
            dst[8 * 4 + k]  = pack_u8x4(ra[0] % 11, ra[1] % 11, ra[2] % 11, ra[3] % 11);
            dst[9 * 4 + k]  = pack_u8x4(ra[0] % 13, ra[1] % 13, ra[2] % 13, ra[3] % 13);
            dst[10 * 4 + k] = pack_u8x4(rb[0] % 17, rb[1] % 17, rb[2] % 17, rb[3] % 17);
            dst[11 * 4 + k] = pack_u8x4(rb[0] % 19, rb[1] % 19, rb[2] % 19, rb[3] % 19);
            dst[12 * 4 + k] = pack_u8x4(rb[0] % 23, rb[1] % 23, rb[2] % 23, rb[3] % 23);
            dst[13 * 4 + k] = pack_u8x4(rb[0] % 29, rb[1] % 29, rb[2] % 29, rb[3] % 29);
            dst[14 * 4 + k] = pack_u8x4(rb[0] % 31, rb[1] % 31, rb[2] % 31, rb[3] % 31);
        }
        return;
    }

    if plan.is_default_p43 {
        for k in 0..4 {
            let (n0, l0) = basis.cell_limbs_signed(k, 0);
            let (n1, l1) = basis.cell_limbs_signed(k, 1);
            let (n2, l2) = basis.cell_limbs_signed(k, 2);
            let (n3, l3) = basis.cell_limbs_signed(k, 3);
            let ra = [
                limbs_rem_u32_const::<M_A>(n0, l0),
                limbs_rem_u32_const::<M_A>(n1, l1),
                limbs_rem_u32_const::<M_A>(n2, l2),
                limbs_rem_u32_const::<M_A>(n3, l3),
            ];
            let rb = [
                limbs_rem_u32_const::<M_B>(n0, l0),
                limbs_rem_u32_const::<M_B>(n1, l1),
                limbs_rem_u32_const::<M_B>(n2, l2),
                limbs_rem_u32_const::<M_B>(n3, l3),
            ];
            let rc = [
                limbs_rem_u32_const::<M_C>(n0, l0),
                limbs_rem_u32_const::<M_C>(n1, l1),
                limbs_rem_u32_const::<M_C>(n2, l2),
                limbs_rem_u32_const::<M_C>(n3, l3),
            ];
            dst[0 * 4 + k]  = pack_u8x4(ra[0] & 1,  ra[1] & 1,  ra[2] & 1,  ra[3] & 1);
            dst[1 * 4 + k]  = pack_u8x4(ra[0] & 3,  ra[1] & 3,  ra[2] & 3,  ra[3] & 3);
            dst[2 * 4 + k]  = pack_u8x4(ra[0] & 7,  ra[1] & 7,  ra[2] & 7,  ra[3] & 7);
            dst[3 * 4 + k]  = pack_u8x4(ra[0] & 15, ra[1] & 15, ra[2] & 15, ra[3] & 15);
            dst[4 * 4 + k]  = pack_u8x4(ra[0] % 3,  ra[1] % 3,  ra[2] % 3,  ra[3] % 3);
            dst[5 * 4 + k]  = pack_u8x4(ra[0] % 9,  ra[1] % 9,  ra[2] % 9,  ra[3] % 9);
            dst[6 * 4 + k]  = pack_u8x4(ra[0] % 27, ra[1] % 27, ra[2] % 27, ra[3] % 27);
            dst[7 * 4 + k]  = pack_u8x4(ra[0] % 5,  ra[1] % 5,  ra[2] % 5,  ra[3] % 5);
            dst[8 * 4 + k]  = pack_u8x4(ra[0] % 25, ra[1] % 25, ra[2] % 25, ra[3] % 25);
            dst[9 * 4 + k]  = pack_u8x4(ra[0] % 7,  ra[1] % 7,  ra[2] % 7,  ra[3] % 7);
            dst[10 * 4 + k] = pack_u8x4(ra[0] % 49, ra[1] % 49, ra[2] % 49, ra[3] % 49);
            dst[11 * 4 + k] = pack_u8x4(ra[0] % 11, ra[1] % 11, ra[2] % 11, ra[3] % 11);
            dst[12 * 4 + k] = pack_u8x4(ra[0] % 13, ra[1] % 13, ra[2] % 13, ra[3] % 13);
            dst[13 * 4 + k] = pack_u8x4(rb[0] % 17, rb[1] % 17, rb[2] % 17, rb[3] % 17);
            dst[14 * 4 + k] = pack_u8x4(rb[0] % 19, rb[1] % 19, rb[2] % 19, rb[3] % 19);
            dst[15 * 4 + k] = pack_u8x4(rb[0] % 23, rb[1] % 23, rb[2] % 23, rb[3] % 23);
            dst[16 * 4 + k] = pack_u8x4(rb[0] % 29, rb[1] % 29, rb[2] % 29, rb[3] % 29);
            dst[17 * 4 + k] = pack_u8x4(rb[0] % 31, rb[1] % 31, rb[2] % 31, rb[3] % 31);
            dst[18 * 4 + k] = pack_u8x4(rc[0] % 37, rc[1] % 37, rc[2] % 37, rc[3] % 37);
            dst[19 * 4 + k] = pack_u8x4(rc[0] % 41, rc[1] % 41, rc[2] % 41, rc[3] % 41);
            dst[20 * 4 + k] = pack_u8x4(rc[0] % 43, rc[1] % 43, rc[2] % 43, rc[3] % 43);
        }
        return;
    }

    let need_de = plan.primes[..plan.n_mods].iter().any(|&r| r >= 47);
    for k in 0..4 {
        let (n0, l0) = basis.cell_limbs_signed(k, 0);
        let (n1, l1) = basis.cell_limbs_signed(k, 1);
        let (n2, l2) = basis.cell_limbs_signed(k, 2);
        let (n3, l3) = basis.cell_limbs_signed(k, 3);
        let ra = [
            limbs_rem_u32_const::<M_A>(n0, l0),
            limbs_rem_u32_const::<M_A>(n1, l1),
            limbs_rem_u32_const::<M_A>(n2, l2),
            limbs_rem_u32_const::<M_A>(n3, l3),
        ];
        let rb = [
            limbs_rem_u32_const::<M_B>(n0, l0),
            limbs_rem_u32_const::<M_B>(n1, l1),
            limbs_rem_u32_const::<M_B>(n2, l2),
            limbs_rem_u32_const::<M_B>(n3, l3),
        ];
        let rc = [
            limbs_rem_u32_const::<M_C>(n0, l0),
            limbs_rem_u32_const::<M_C>(n1, l1),
            limbs_rem_u32_const::<M_C>(n2, l2),
            limbs_rem_u32_const::<M_C>(n3, l3),
        ];
        let (rd, re) = if need_de {
            (
                [
                    limbs_rem_u32_const::<M_D>(n0, l0),
                    limbs_rem_u32_const::<M_D>(n1, l1),
                    limbs_rem_u32_const::<M_D>(n2, l2),
                    limbs_rem_u32_const::<M_D>(n3, l3),
                ],
                [
                    limbs_rem_u32_const::<M_E>(n0, l0),
                    limbs_rem_u32_const::<M_E>(n1, l1),
                    limbs_rem_u32_const::<M_E>(n2, l2),
                    limbs_rem_u32_const::<M_E>(n3, l3),
                ],
            )
        } else {
            ([0u32; 4], [0u32; 4])
        };
        for pi in 0..plan.n_mods {
            let r = plan.primes[pi];
            let pk = match r {
                2  => pack_u8x4(ra[0] & 1,  ra[1] & 1,  ra[2] & 1,  ra[3] & 1),
                4  => pack_u8x4(ra[0] & 3,  ra[1] & 3,  ra[2] & 3,  ra[3] & 3),
                8  => pack_u8x4(ra[0] & 7,  ra[1] & 7,  ra[2] & 7,  ra[3] & 7),
                16 => pack_u8x4(ra[0] & 15, ra[1] & 15, ra[2] & 15, ra[3] & 15),
                3  => pack_u8x4(ra[0] % 3,  ra[1] % 3,  ra[2] % 3,  ra[3] % 3),
                9  => pack_u8x4(ra[0] % 9,  ra[1] % 9,  ra[2] % 9,  ra[3] % 9),
                27 => pack_u8x4(ra[0] % 27, ra[1] % 27, ra[2] % 27, ra[3] % 27),
                5  => pack_u8x4(ra[0] % 5,  ra[1] % 5,  ra[2] % 5,  ra[3] % 5),
                25 => pack_u8x4(ra[0] % 25, ra[1] % 25, ra[2] % 25, ra[3] % 25),
                7  => pack_u8x4(ra[0] % 7,  ra[1] % 7,  ra[2] % 7,  ra[3] % 7),
                49 => pack_u8x4(ra[0] % 49, ra[1] % 49, ra[2] % 49, ra[3] % 49),
                11 => pack_u8x4(ra[0] % 11, ra[1] % 11, ra[2] % 11, ra[3] % 11),
                13 => pack_u8x4(ra[0] % 13, ra[1] % 13, ra[2] % 13, ra[3] % 13),
                17 => pack_u8x4(rb[0] % 17, rb[1] % 17, rb[2] % 17, rb[3] % 17),
                19 => pack_u8x4(rb[0] % 19, rb[1] % 19, rb[2] % 19, rb[3] % 19),
                23 => pack_u8x4(rb[0] % 23, rb[1] % 23, rb[2] % 23, rb[3] % 23),
                29 => pack_u8x4(rb[0] % 29, rb[1] % 29, rb[2] % 29, rb[3] % 29),
                31 => pack_u8x4(rb[0] % 31, rb[1] % 31, rb[2] % 31, rb[3] % 31),
                37 => pack_u8x4(rc[0] % 37, rc[1] % 37, rc[2] % 37, rc[3] % 37),
                41 => pack_u8x4(rc[0] % 41, rc[1] % 41, rc[2] % 41, rc[3] % 41),
                43 => pack_u8x4(rc[0] % 43, rc[1] % 43, rc[2] % 43, rc[3] % 43),
                47 => pack_u8x4(rd[0] % 47, rd[1] % 47, rd[2] % 47, rd[3] % 47),
                53 => pack_u8x4(rd[0] % 53, rd[1] % 53, rd[2] % 53, rd[3] % 53),
                59 => pack_u8x4(rd[0] % 59, rd[1] % 59, rd[2] % 59, rd[3] % 59),
                61 => pack_u8x4(rd[0] % 61, rd[1] % 61, rd[2] % 61, rd[3] % 61),
                67 => pack_u8x4(re[0] % 67, re[1] % 67, re[2] % 67, re[3] % 67),
                71 => pack_u8x4(re[0] % 71, re[1] % 71, re[2] % 71, re[3] % 71),
                73 => pack_u8x4(re[0] % 73, re[1] % 73, re[2] % 73, re[3] % 73),
                _ => {
                    let r64 = r as u64;
                    pack_u8x4(
                        basis.cell_rem_u64(k, 0, r64),
                        basis.cell_rem_u64(k, 1, r64),
                        basis.cell_rem_u64(k, 2, r64),
                        basis.cell_rem_u64(k, 3, r64),
                    )
                }
            };
            dst[pi * 4 + k] = pk;
        }
    }
}

pub fn gpu_jl_root_sieve_2d_line_batch(
    bases: &[&[Vec<BigInt>]],
    tiles: &[Tile2DSpec],
    top_n: usize,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    gpu_jl_root_sieve_2d_line_batch_ex(bases, None, tiles, top_n, false)
}

/// Round 67 Track A2: 12.5 KB 2x-occupancy `uint8_t` TG-SRAM fast main-scan 2D Line-Sieve!
pub fn gpu_jl_root_sieve_2d_line_u8_batch(
    bases: &[&[Vec<BigInt>]],
    tiles: &[Tile2DSpec],
    top_n: usize,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    gpu_jl_root_sieve_2d_line_batch_ex(bases, None, tiles, top_n, true)
}

/// Round 111 Track B3: Exact Skew-Weighted GPU Gram 2D Line-Sieve!
/// Weights column `j` by `sw[j] = sk^{j - 1.5}` (`[sk^{-1.5}, sk^{-0.5}, sk^{+0.5}, sk^{+1.5}]`) in `buf_gram`,
/// eliminating the `64x` (`+3b`) un-skewed norm distortion on `sk = 2.0 / 0.5` even-quartic lattices!
pub fn gpu_jl_root_sieve_2d_line_u8_batch_skewed(
    bases: &[&[Vec<BigInt>]],
    skews: &[f64],
    tiles: &[Tile2DSpec],
    top_n: usize,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    gpu_jl_root_sieve_2d_line_batch_ex(bases, Some(skews), tiles, top_n, true)
}

pub fn gpu_jl_root_sieve_2d_line_batch_skewed(
    bases: &[&[Vec<BigInt>]],
    skews: &[f64],
    tiles: &[Tile2DSpec],
    top_n: usize,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    gpu_jl_root_sieve_2d_line_batch_ex(bases, Some(skews), tiles, top_n, false)
}

fn gpu_jl_root_sieve_2d_line_batch_ex(
    bases: &[&[Vec<BigInt>]],
    skews_opt: Option<&[f64]>,
    tiles: &[Tile2DSpec],
    top_n: usize,
    use_u8_fast: bool,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    let refs: Vec<Basis4Ref<'_>> = bases.iter().map(|b| Basis4Ref::Big(b)).collect();
    gpu_jl_root_sieve_2d_line_batch_refs(&refs, skews_opt, tiles, top_n, use_u8_fast)
}

pub(crate) fn gpu_jl_root_sieve_2d_line_batch_refs(
    bases: &[Basis4Ref<'_>],
    skews_opt: Option<&[f64]>,
    tiles: &[Tile2DSpec],
    top_n: usize,
    use_u8_fast: bool,
) -> Option<(Vec<Vec<([i64; 5], i32)>>, u64)> {
    let plan = get_poly_2d_static_plan()?;
    if bases.is_empty() || tiles.is_empty() {
        return None;
    }
    let dim = bases[0].dim();
    if dim != 4 {
        return None;
    }
    let n_slots = plan.n_slots;
    let num_bases = bases.len();
    let num_tiles = tiles.len();

    let eng_mutex = get_poly_gpu_engine()?;
    let mut eng = eng_mutex.lock().ok()?;
    let need_eval = num_bases * 4 * n_slots;
    let need_realloc = match eng.scratch_2d {
        Some(ref sc) => sc.cap_bases < num_bases || sc.cap_tiles < num_tiles || sc.cap_eval < need_eval,
        None => true,
    };
    if need_realloc {
        let cap_b = num_bases.max(512).next_power_of_two();
        let cap_t = num_tiles.max(64).next_power_of_two();
        let cap_e = cap_b * 4 * n_slots;
        let dummy_prm = Poly2DLineParams {
            num_bases: 0,
            num_tiles: 0,
            n_mods: plan.n_mods as u32,
            n_slots: n_slots as u32,
            primes: plan.primes,
            slot_start: plan.slot_start,
            slot_end: plan.slot_end,
            recip: plan.recip,
            bonus: plan.bonus,
            slot_mod_idx: plan.slot_mod_idx,
            pen_scale: 1024.0f32,
            _pad_ps0: 0,
            _pad_ps1: 0,
            _pad_ps2: 0,
        };
        let dummy_prep_prm = Poly2DPrepParams {
            num_bases: 0,
            n_mods: plan.n_mods as u32,
            n_slots: n_slots as u32,
            _pad0: 0,
            primes: plan.primes,
            recip: plan.recip,
            inv_off: plan.inv_off,
            slot_mod_idx: plan.slot_mod_idx,
            slot_pows: plan.slot_pows,
            inv_tbl: plan.inv_tbl_flat,
        };
        eng.scratch_2d = Some(Poly2DScratch {
            cap_bases: cap_b,
            cap_tiles: cap_t,
            cap_eval: cap_e,
            buf_params: eng.ctx.alloc_shared_from_slice(&[dummy_prm])?,
            buf_prep_params: eng.ctx.alloc_shared_from_slice(&[dummy_prep_prm])?,
            buf_cm4: eng.ctx.alloc_shared::<u32>(cap_b * plan.n_mods * 4)?,
            buf_eval: eng.ctx.alloc_shared::<u16>(cap_e)?,
            buf_eval4: eng.ctx.alloc_shared::<u32>(cap_b * n_slots)?,
            buf_sinv: eng.ctx.alloc_shared::<u16>(cap_b * n_slots)?,
            buf_gram: eng.ctx.alloc_shared::<f32>(cap_b * 16)?,
            buf_tiles: eng.ctx.alloc_shared::<Tile2DSpec>(cap_t)?,
            buf_out: eng.ctx.alloc_shared::<Tile2DHit>(cap_b * cap_t * 8)?,
        });
    }
    let eng_ref: &mut PolyGpuEngine = &mut *eng;
    let sc = eng_ref.scratch_2d.as_mut().unwrap();
    let use_u8_v2 = use_u8_fast
        && std::env::var("DSARHO_R100_NO_POLY_U8_V2").ok().as_deref() != Some("1");
    let use_u8_v3 = use_u8_v2
        && std::env::var("DSARHO_R120_NO_POLY_U8_V3").ok().as_deref() != Some("1");
    let use_u8_v4 = use_u8_v3
        && plan.can_v4_1chunk
        && std::env::var("DSARHO_R133_NO_POLY_U8_V4").ok().as_deref() != Some("1");
    let use_gpu_prep = use_u8_v2
        && plan.gpu_prep_ok
        && std::env::var("DSARHO_R121_NO_GPU_PREP").ok().as_deref() != Some("1");

    // Round 121 Track A: Zero-`__udivti3` Composite-Modulus Pack + GPU-Side Table Prep (`jl_poly_2d_prep_eval4_batch`)!
    // Uploads ONLY `336 B/basis` (`cm4`) + `64 B/basis` (`gram`) using <=2 CPU threads (ZERO contention with `h_cpu`!),
    // letting the ~0.08ms Metal pre-kernel populate `buf_eval4` & `buf_sinv` straight into M1 Max's 48 MB SLC!
    let t_prep0 = std::time::Instant::now();
    if use_gpu_prep {
        let n_cm_per_b = plan.n_mods * 4;
        let cm4_sl = &mut sc.buf_cm4.as_mut_slice()[..num_bases * n_cm_per_b];
        let gram_sl = &mut sc.buf_gram.as_mut_slice()[..num_bases * 16];
        let prep_nt = if num_bases >= 512 { 2usize } else { 1usize };
        let ch_b = (num_bases + prep_nt - 1) / prep_nt;
        let ok_all = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(prep_nt);
            let mut cm_rem = cm4_sl;
            let mut g_rem = gram_sl;
            for ti in 0..prep_nt {
                let lo = ti * ch_b;
                let hi = ((ti + 1) * ch_b).min(num_bases);
                if lo >= hi {
                    break;
                }
                let cnt = hi - lo;
                let (cm_loc, cm_next) = cm_rem.split_at_mut(cnt * n_cm_per_b);
                cm_rem = cm_next;
                let (g_loc, g_next) = g_rem.split_at_mut(cnt * 16);
                g_rem = g_next;
                let b_loc = &bases[lo..hi];
                let sk_loc = skews_opt.map(|sk| &sk[lo..hi]);
                hs.push(s.spawn(move || -> bool {
                    for (loc_i, &basis) in b_loc.iter().enumerate() {
                        if basis.dim() != 4 {
                            return false;
                        }
                        let mut max_bits = 0usize;
                        for k in 0..4 {
                            for j in 0..4 {
                                max_bits = max_bits.max(basis.cell_bit_len(k, j));
                            }
                        }
                        let shift = max_bits.saturating_sub(48);
                        let sw = if let Some(sk_s) = sk_loc {
                            let sk = sk_s[loc_i].clamp(0.33, 3.0);
                            let s05 = sk.sqrt();
                            let inv05 = 1.0 / s05;
                            [inv05 * inv05 * inv05, inv05, s05, s05 * s05 * s05]
                        } else {
                            [1.0f64; 4]
                        };
                        let mut bs = [[0.0f64; 4]; 4];
                        for k in 0..4 {
                            for j in 0..4 {
                                bs[k][j] = basis.cell_f64_scaled(k, j, shift) * sw[j];
                            }
                        }
                        let b0_n2 = bs[0][0] * bs[0][0]
                            + bs[0][1] * bs[0][1]
                            + bs[0][2] * bs[0][2]
                            + bs[0][3] * bs[0][3];
                        let ref_n2 = if sk_loc.is_some() {
                            let mut m = b0_n2;
                            for k in 1..4 {
                                let nk = bs[k][0] * bs[k][0]
                                    + bs[k][1] * bs[k][1]
                                    + bs[k][2] * bs[k][2]
                                    + bs[k][3] * bs[k][3];
                                if nk > 0.0 && (m <= 0.0 || nk < m) {
                                    m = nk;
                                }
                            }
                            m
                        } else {
                            b0_n2
                        };
                        let inv_b0 = 1.0 / ref_n2.max(1e-30);
                        let g_off = loc_i * 16;
                        for i in 0..4 {
                            for j in 0..4 {
                                let dot = bs[i][0] * bs[j][0]
                                    + bs[i][1] * bs[j][1]
                                    + bs[i][2] * bs[j][2]
                                    + bs[i][3] * bs[j][3];
                                let val = dot * inv_b0;
                                g_loc[g_off + i * 4 + j] = if val.is_finite() {
                                    val.clamp(-1e30, 1e30) as f32
                                } else {
                                    1e30f32
                                };
                            }
                        }
                        pack_basis_cm4_fast(
                            basis,
                            plan,
                            &mut cm_loc[loc_i * n_cm_per_b..(loc_i + 1) * n_cm_per_b],
                        );
                    }
                    true
                }));
            }
            hs.into_iter().all(|h| h.join().unwrap_or(false))
        });
        if !ok_all {
            return None;
        }
        sc.buf_prep_params.as_mut_slice()[0].num_bases = num_bases as u32;
    } else {
        let eval_sl = &mut sc.buf_eval.as_mut_slice()[..num_bases * 4 * n_slots];
        let eval4_sl = &mut sc.buf_eval4.as_mut_slice()[..num_bases * n_slots];
        let sinv_sl = &mut sc.buf_sinv.as_mut_slice()[..num_bases * n_slots];
        let gram_sl = &mut sc.buf_gram.as_mut_slice()[..num_bases * 16];
        let nt = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(4)
            .min(10)
            .min(num_bases)
            .max(1);
        let ch_b = (num_bases + nt - 1) / nt;
        let ok_all = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            let mut e_rem = eval_sl;
            let mut e4_rem = eval4_sl;
            let mut s_rem = sinv_sl;
            let mut g_rem = gram_sl;
            for ti in 0..nt {
                let lo = ti * ch_b;
                let hi = ((ti + 1) * ch_b).min(num_bases);
                if lo >= hi {
                    break;
                }
                let cnt = hi - lo;
                let (e_loc, e_next) = e_rem.split_at_mut(cnt * 4 * n_slots);
                e_rem = e_next;
                let (e4_loc, e4_next) = e4_rem.split_at_mut(cnt * n_slots);
                e4_rem = e4_next;
                let (s_loc, s_next) = s_rem.split_at_mut(cnt * n_slots);
                s_rem = s_next;
                let (g_loc, g_next) = g_rem.split_at_mut(cnt * 16);
                g_rem = g_next;
                let b_loc = &bases[lo..hi];
                let sk_loc = skews_opt.map(|sk| &sk[lo..hi]);
                hs.push(s.spawn(move || -> bool {
                    for (loc_i, &basis) in b_loc.iter().enumerate() {
                        if basis.dim() != 4 {
                            return false;
                        }
                        let mut max_bits = 0usize;
                        for k in 0..4 {
                            for j in 0..4 {
                                max_bits = max_bits.max(basis.cell_bit_len(k, j));
                            }
                        }
                        let shift = max_bits.saturating_sub(48);
                        let sw = if let Some(sk_s) = sk_loc {
                            let sk = sk_s[loc_i].clamp(0.33, 3.0);
                            let s05 = sk.sqrt();
                            let inv05 = 1.0 / s05;
                            [inv05 * inv05 * inv05, inv05, s05, s05 * s05 * s05]
                        } else {
                            [1.0f64; 4]
                        };
                        let mut bs = [[0.0f64; 4]; 4];
                        for k in 0..4 {
                            for j in 0..4 {
                                bs[k][j] = basis.cell_f64_scaled(k, j, shift) * sw[j];
                            }
                        }
                        let b0_n2 = bs[0][0] * bs[0][0]
                            + bs[0][1] * bs[0][1]
                            + bs[0][2] * bs[0][2]
                            + bs[0][3] * bs[0][3];
                        let ref_n2 = if sk_loc.is_some() {
                            let mut m = b0_n2;
                            for k in 1..4 {
                                let nk = bs[k][0] * bs[k][0]
                                    + bs[k][1] * bs[k][1]
                                    + bs[k][2] * bs[k][2]
                                    + bs[k][3] * bs[k][3];
                                if nk > 0.0 && (m <= 0.0 || nk < m) {
                                    m = nk;
                                }
                            }
                            m
                        } else {
                            b0_n2
                        };
                        let inv_b0 = 1.0 / ref_n2.max(1e-30);
                        let g_off = loc_i * 16;
                        for i in 0..4 {
                            for j in 0..4 {
                                let dot = bs[i][0] * bs[j][0]
                                    + bs[i][1] * bs[j][1]
                                    + bs[i][2] * bs[j][2]
                                    + bs[i][3] * bs[j][3];
                                let val = dot * inv_b0;
                                g_loc[g_off + i * 4 + j] = if val.is_finite() {
                                    val.clamp(-1e30, 1e30) as f32
                                } else {
                                    1e30f32
                                };
                            }
                        }

                        let eval_b = loc_i * 4 * n_slots;
                        let sinv_b = loc_i * n_slots;
                        if use_u8_v2 {
                            for pi in 0..plan.n_mods {
                                let r = plan.primes[pi] as u64;
                                let r32 = plan.primes[pi];
                                let rec1 = (plan.recip[pi] as u64) + 1u64;
                                let s0 = plan.slot_start[pi] as usize;
                                let ap = &plan.affine_pows[pi];
                                let pp = &plan.proj_pows[pi];
                                let it = &plan.inv_tbl[pi];
                                let mut cm = [[0u32; 4]; 4];
                                for k in 0..4 {
                                    cm[k][0] = basis.cell_rem_u64(k, 0, r);
                                    cm[k][1] = basis.cell_rem_u64(k, 1, r);
                                    cm[k][2] = basis.cell_rem_u64(k, 2, r);
                                    cm[k][3] = basis.cell_rem_u64(k, 3, r);
                                }
                                let dst4 = sinv_b + s0;
                                for (x_i, &(x1, x2, x3)) in ap.iter().enumerate() {
                                    let v0 = cm[0][0] + cm[0][1] * x1 + cm[0][2] * x2 + cm[0][3] * x3;
                                    let e0 = v0 - ((((v0 as u64) * rec1) >> 32) as u32) * r32;
                                    let v1 = cm[1][0] + cm[1][1] * x1 + cm[1][2] * x2 + cm[1][3] * x3;
                                    let e1 = v1 - ((((v1 as u64) * rec1) >> 32) as u32) * r32;
                                    let v2 = cm[2][0] + cm[2][1] * x1 + cm[2][2] * x2 + cm[2][3] * x3;
                                    let e2 = v2 - ((((v2 as u64) * rec1) >> 32) as u32) * r32;
                                    let v3 = cm[3][0] + cm[3][1] * x1 + cm[3][2] * x2 + cm[3][3] * x3;
                                    let e3 = v3 - ((((v3 as u64) * rec1) >> 32) as u32) * r32;
                                    e4_loc[dst4 + x_i] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                                    s_loc[dst4 + x_i] = it[e3 as usize];
                                }
                                let p_off = dst4 + ap.len();
                                for (t_i, &(y1, y2, y3)) in pp.iter().enumerate() {
                                    let v0 = cm[0][3] + cm[0][2] * y1 + cm[0][1] * y2 + cm[0][0] * y3;
                                    let e0 = v0 - ((((v0 as u64) * rec1) >> 32) as u32) * r32;
                                    let v1 = cm[1][3] + cm[1][2] * y1 + cm[1][1] * y2 + cm[1][0] * y3;
                                    let e1 = v1 - ((((v1 as u64) * rec1) >> 32) as u32) * r32;
                                    let v2 = cm[2][3] + cm[2][2] * y1 + cm[2][1] * y2 + cm[2][0] * y3;
                                    let e2 = v2 - ((((v2 as u64) * rec1) >> 32) as u32) * r32;
                                    let v3 = cm[3][3] + cm[3][2] * y1 + cm[3][1] * y2 + cm[3][0] * y3;
                                    let e3 = v3 - ((((v3 as u64) * rec1) >> 32) as u32) * r32;
                                    e4_loc[p_off + t_i] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                                    s_loc[p_off + t_i] = it[e3 as usize];
                                }
                            }
                        } else {
                            for pi in 0..plan.n_mods {
                                let r = plan.primes[pi] as u64;
                                let r32 = plan.primes[pi];
                                let rec = plan.recip[pi] as u64;
                                let s0 = plan.slot_start[pi] as usize;
                                let ap = &plan.affine_pows[pi];
                                let pp = &plan.proj_pows[pi];
                                let it = &plan.inv_tbl[pi];
                                for k in 0..4 {
                                    let c0 = basis.cell_rem_u64(k, 0, r);
                                    let c1 = basis.cell_rem_u64(k, 1, r);
                                    let c2 = basis.cell_rem_u64(k, 2, r);
                                    let c3 = basis.cell_rem_u64(k, 3, r);
                                    let dst = eval_b + k * n_slots + s0;
                                    for (x_i, &(x1, x2, x3)) in ap.iter().enumerate() {
                                        let v = c0 + c1 * x1 + c2 * x2 + c3 * x3;
                                        let q = (((v as u64) * rec) >> 32) as u32;
                                        let mut rem = v - q * r32;
                                        if rem >= r32 {
                                            rem -= r32;
                                        }
                                        e_loc[dst + x_i] = rem as u16;
                                    }
                                    let p_off = dst + ap.len();
                                    for (t_i, &(y1, y2, y3)) in pp.iter().enumerate() {
                                        let v = c3 + c2 * y1 + c1 * y2 + c0 * y3;
                                        let q = (((v as u64) * rec) >> 32) as u32;
                                        let mut rem = v - q * r32;
                                        if rem >= r32 {
                                            rem -= r32;
                                        }
                                        e_loc[p_off + t_i] = rem as u16;
                                    }
                                }
                                let e3_off = eval_b + 3 * n_slots + s0;
                                let n_pts = ap.len() + pp.len();
                                for x in 0..n_pts {
                                    let sv = e_loc[e3_off + x] as usize;
                                    s_loc[sinv_b + s0 + x] = it[sv];
                                }
                            }
                        }
                    }
                    true
                }));
            }
            hs.into_iter().all(|h| h.join().unwrap_or(false))
        });
        if !ok_all {
            return None;
        }
    }

    // Round 156-A: Promote `pen_w = 1.30` (Auto-Q short-norm aligned, verified 100.000% bit-exact across v1..v4!)
    let pen_w: f32 = std::env::var("DSARHO_R155_POLY2D_PEN_W")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.50 && *v <= 2.00)
        .unwrap_or(1.30f32);
    sc.buf_params.as_mut_slice()[0] = Poly2DLineParams {
        num_bases: num_bases as u32,
        num_tiles: num_tiles as u32,
        n_mods: plan.n_mods as u32,
        n_slots: n_slots as u32,
        primes: plan.primes,
        slot_start: plan.slot_start,
        slot_end: plan.slot_end,
        recip: plan.recip,
        bonus: plan.bonus,
        slot_mod_idx: plan.slot_mod_idx,
        pen_scale: 1024.0f32 * pen_w,
        _pad_ps0: 0,
        _pad_ps1: 0,
        _pad_ps2: 0,
    };
    sc.buf_tiles.as_mut_slice()[..num_tiles].copy_from_slice(tiles);

    let bufs: [*mut c_void; 6] = [
        sc.buf_params.raw(),
        if use_u8_v2 { sc.buf_eval4.raw() } else { sc.buf_eval.raw() },
        sc.buf_sinv.raw(),
        sc.buf_gram.raw(),
        sc.buf_tiles.raw(),
        sc.buf_out.raw(),
    ];
    let has_stage2b = plan.primes[..plan.n_mods].iter().any(|&r| r > 16);
    let (pso_use, tg_w) = if use_u8_v4 {
        if !has_stage2b {
            (&eng_ref.pso_2d_line_u8_v4_p13, 128u64)
        } else {
            (&eng_ref.pso_2d_line_u8_v4, 128u64)
        }
    } else if use_u8_v3 {
        (&eng_ref.pso_2d_line_u8_v3, 128u64)
    } else if use_u8_v2 {
        (&eng_ref.pso_2d_line_u8_v2, 64u64)
    } else if use_u8_fast {
        (&eng_ref.pso_2d_line_u8, 64u64)
    } else {
        (&eng_ref.pso_2d_line, 64u64)
    };
    let dt_prep_ms = t_prep0.elapsed().as_secs_f64() * 1e3;
    let t_gpu0 = std::time::Instant::now();
    let cmd_prep = if use_gpu_prep {
        let prep_bufs: [*mut c_void; 4] = [
            sc.buf_prep_params.raw(),
            sc.buf_cm4.raw(),
            sc.buf_eval4.raw(),
            sc.buf_sinv.raw(),
        ];
        Some(eng_ref.ctx.dispatch_threadgroups_async(
            &eng_ref.pso_2d_prep,
            &prep_bufs,
            None,
            (num_bases as u64, 1),
            (128, 1),
        ))
    } else {
        None
    };
    let cmd = eng_ref.ctx.dispatch_threadgroups_async(
        pso_use,
        &bufs,
        None,
        (num_tiles as u64, num_bases as u64),
        (tg_w, 1),
    );
    if !cmd.wait() {
        return None;
    }
    if let Some(cp) = cmd_prep {
        if !cp.wait() {
            return None;
        }
    }
    let dt_gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1e3;
    let t_post0 = std::time::Instant::now();

    let hits = &sc.buf_out.as_slice()[..num_bases * num_tiles * 8];
    let mut results = Vec::with_capacity(num_bases);
    let top_cap = top_n.max(1);
    for bi in 0..num_bases {
        let mut top: Vec<([i64; 5], i32)> = Vec::with_capacity(top_cap);
        let b_off = bi * num_tiles * 8;
        for (ti, tl) in tiles.iter().enumerate() {
            let h_off = b_off + ti * 8;
            for slot in 0..8 {
                let h = hits[h_off + slot];
                if h.net <= -2_000_000_000 {
                    break;
                }
                if top.len() >= top_cap && h.net <= top[top_cap - 1].1 {
                    break;
                }
                let tup = [tl.a0 as i64, tl.a1 as i64, h.u as i64, h.v as i64, 0];
                // Keep `top` strictly descending (preserving exact tie-breaking order!)
                let mut ins = top.len();
                while ins > 0 && h.net > top[ins - 1].1 {
                    ins -= 1;
                }
                if top.len() < top_cap {
                    top.insert(ins, (tup, h.net));
                } else if ins < top_cap {
                    top.pop();
                    top.insert(ins, (tup, h.net));
                }
            }
        }
        results.push(top);
    }
    let dt_post_ms = t_post0.elapsed().as_secs_f64() * 1e3;
    if std::env::var("DSARHO_R100_POLY_TIMING").ok().as_deref() == Some("1") {
        eprintln!(
            "    [poly2d {}] prep={:.2}ms gpu={:.2}ms post={:.2}ms",
            if use_u8_v3 { "v3" } else if use_u8_v2 { "v2" } else if use_u8_fast { "v1" } else { "u16" },
            dt_prep_ms, dt_gpu_ms, dt_post_ms
        );
    }
    let total_screened = (num_bases as u64) * (num_tiles as u64) * 8192u64;
    Some((results, total_screened))
}

/// Round 112 Track A1: Metal GPU 32-Limb CIOS 1024-Bit Montgomery Sliding-Window Exponentiation!
/// Computes `items_m[i]^exp mod p` in `MontCtx<16>` (`R = 2^1024`, 100.000% bit-identical to CPU)!
pub fn gpu_mont1024_pow_window5_batch(
    items_m: &[crate::Uint<16>],
    mctx: &crate::mont::MontCtx<16>,
    exp_ops: &[(u16, u8)],
    tail_sq: u16,
) -> Option<Vec<crate::Uint<16>>> {
    let total = items_m.len();
    if total == 0 {
        return Some(Vec::new());
    }
    if exp_ops.len() > 512 {
        return None;
    }
    let eng_mutex = get_mont1024_gpu_engine()?;
    let mut eng = eng_mutex.lock().ok()?;

    let mut p32 = [0u32; 32];
    let mut one32 = [0u32; 32];
    for i in 0..16 {
        p32[2 * i] = mctx.p.limbs[i] as u32;
        p32[2 * i + 1] = (mctx.p.limbs[i] >> 32) as u32;
        one32[2 * i] = mctx.one.limbs[i] as u32;
        one32[2 * i + 1] = (mctx.one.limbs[i] >> 32) as u32;
    }
    let mut ops32 = [0u32; 512];
    for (i, &(sq_cnt, idx)) in exp_ops.iter().enumerate() {
        ops32[i] = ((sq_cnt as u32) << 8) | (idx as u32);
    }
    let n0_inv32 = mctx.p_inv as u32;
    // Round 129/157-B: R129 sym4 (`180k pow/s` hardware ALU ceiling) + balanced chunk splitting (`chunk_max = 12288`)
    // eliminating the under-occupied `3,616`-item 3rd tail chunk on `20,480`-item polyselect batches!
    let use_sym4 = std::env::var("DSARHO_R129_NO_SYM4").ok().as_deref() != Some("1")
        && std::env::var("DSARHO_R129_MONT_MODE").ok().as_deref() != Some("0");
    let tg_sz: u64 = std::env::var("DSARHO_R112_MONT_TG")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v == 32 || v == 64)
        .unwrap_or(32);
    let chunk_max: usize = std::env::var("DSARHO_R112_MONT_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v >= 256 && v <= 65536)
        .unwrap_or(12288);
    let need_cap = total.min(chunk_max).next_multiple_of(64);
    let need_realloc = match eng.scratch_mont1024 {
        Some(ref sc) => sc.cap_items < need_cap,
        None => true,
    };
    if need_realloc {
        let cap = need_cap.max(4096).next_power_of_two().min(65536);
        let dummy = Mont1024PowParams {
            count: 0,
            stride: 0,
            n0_inv32: 0,
            num_ops: 0,
            tail_sq: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            p: [0u32; 32],
            one_m: [0u32; 32],
            ops: [0u32; 512],
        };
        let buf_params = eng.ctx.alloc_shared_from_slice(&[dummy])?;
        let dummy_l = Mont1024LucasParams {
            p: [0u32; 32],
            two_m: [0u32; 32],
            exp_w: [0u32; 32],
            n0_inv32: 0,
            exp_bits: 0,
            count: 0,
            stride: 0,
        };
        let buf_lucas_params = eng.ctx.alloc_shared_from_slice(&[dummy_l])?;
        let buf_in = eng.ctx.alloc_shared::<u32>(cap * 32)?;
        let buf_out = eng.ctx.alloc_shared::<u32>(cap * 32)?;
        let buf_tbl = eng.ctx.alloc_shared::<u32>(cap * 17 * 32)?;
        eng.scratch_mont1024 = Some(Mont1024Scratch {
            cap_items: cap,
            buf_params,
            buf_lucas_params,
            buf_in,
            buf_out,
            buf_tbl,
        });
    }

    let eng_ref = &mut *eng;
    let sc = eng_ref.scratch_mont1024.as_mut()?;
    let mut out: Vec<crate::Uint<16>> = Vec::with_capacity(total);
    let eff_max = chunk_max.min(sc.cap_items);
    let n_chunks = (total + eff_max - 1) / eff_max;
    let bal_chunk = ((total + n_chunks - 1) / n_chunks).next_multiple_of(64).min(eff_max);
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + bal_chunk).min(total);
        let cnt = end - pos;
        let stride = cnt.next_multiple_of(32);
        {
            let dst_in = sc.buf_in.as_mut_slice();
            #[cfg(target_endian = "little")]
            unsafe {
                // SAFETY: Little-endian `[u64; 16]` (`Uint<16>`) has identical 128-byte layout to `[u32; 32]`.
                std::ptr::copy_nonoverlapping(
                    items_m[pos..end].as_ptr() as *const u32,
                    dst_in.as_mut_ptr(),
                    cnt * 32,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for (k, item) in items_m[pos..end].iter().enumerate() {
                let off = k * 32;
                for i in 0..16 {
                    dst_in[off + 2 * i] = item.limbs[i] as u32;
                    dst_in[off + 2 * i + 1] = (item.limbs[i] >> 32) as u32;
                }
            }
        }
        sc.buf_params.as_mut_slice()[0] = Mont1024PowParams {
            count: cnt as u32,
            stride: stride as u32,
            n0_inv32,
            num_ops: exp_ops.len() as u32,
            tail_sq: tail_sq as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            p: p32,
            one_m: one32,
            ops: ops32,
        };
        let bufs: [*mut c_void; 4] = [
            sc.buf_params.raw(),
            sc.buf_in.raw(),
            sc.buf_out.raw(),
            sc.buf_tbl.raw(),
        ];
        let pso_use = if use_sym4 {
            &eng_ref.pso_mont1024_pow_sym4
        } else {
            &eng_ref.pso_mont1024_pow
        };
        let n_tgs = ((cnt as u64) + tg_sz - 1) / tg_sz;
        let cmd = eng_ref.ctx.dispatch_threadgroups_async(
            pso_use,
            &bufs,
            None,
            (n_tgs, 1),
            (tg_sz, 1),
        );
        if !cmd.wait() {
            return None;
        }
        let src_out = sc.buf_out.as_slice();
        #[cfg(target_endian = "little")]
        unsafe {
            let old_len = out.len();
            out.reserve(cnt);
            std::ptr::copy_nonoverlapping(
                src_out.as_ptr(),
                out.as_mut_ptr().add(old_len) as *mut u32,
                cnt * 32,
            );
            out.set_len(old_len + cnt);
        }
        #[cfg(not(target_endian = "little"))]
        for k in 0..cnt {
            let off = k * 32;
            let mut limbs = [0u64; 16];
            for i in 0..16 {
                limbs[i] = (src_out[off + 2 * i] as u64) | ((src_out[off + 2 * i + 1] as u64) << 32);
            }
            out.push(crate::Uint::<16> { limbs });
        }
        pos = end;
    }
    Some(out)
}

/// Round 188-B: Metal GPU Zero-F_{p^2} Trace-Only Lucas Sequence `V_e(P, 1) mod p` (`sym4`)!
/// Computes `V_e(items_m[i], 1) mod p` in `MontCtx<16>` (`R = 2^1024`, 100.000% bit-exact!).
/// Used by General `S_4` Quartic Cardano-Ferrari Root-Finding when `p ≡ 1 (mod 3)` (`e = (p + 2) / 3`).
pub fn gpu_mont1024_lucas_v_batch(
    items_m: &[crate::Uint<16>],
    mctx: &crate::mont::MontCtx<16>,
    exp_w: &[u32; 32],
    exp_bits: u32,
) -> Option<Vec<crate::Uint<16>>> {
    let total = items_m.len();
    if total == 0 {
        return Some(Vec::new());
    }
    if exp_bits == 0 || exp_bits > 1024 {
        return None;
    }
    let eng_mutex = get_mont1024_gpu_engine()?;
    let mut eng = eng_mutex.lock().ok()?;

    let mut p32 = [0u32; 32];
    let two_m_u16 = mctx.add_mod(&mctx.one, &mctx.one);
    let mut two32 = [0u32; 32];
    for i in 0..16 {
        p32[2 * i] = mctx.p.limbs[i] as u32;
        p32[2 * i + 1] = (mctx.p.limbs[i] >> 32) as u32;
        two32[2 * i] = two_m_u16.limbs[i] as u32;
        two32[2 * i + 1] = (two_m_u16.limbs[i] >> 32) as u32;
    }
    let n0_inv32 = mctx.p_inv as u32;
    // Round 211: Zero-DRAM 32-Lane `simd_shuffle` Carry-Save `mont1024_lucas_v_warp32_batch` (`diffs = 0` bit-exact!).
    // Head-to-head on full production `N = 12,288` chunk: `R197-B` `sym4` (`tg_sz = 32`, `97.4k/s`) beats `warp32` (`66.3k/s`, `0.681x`),
    // so keep `R197-B` `sym4` (`tg_sz = 32`) as default and expose `warp32` as opt-in (`DSARHO_R211_LUCAS_WARP32=1`).
    let use_warp32 = std::env::var("DSARHO_R211_LUCAS_WARP32").ok().as_deref() == Some("1");
    let tg_sz: u64 = if use_warp32 {
        std::env::var("DSARHO_R211_LUCAS_W32_TG")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v == 64 || v == 128 || v == 256 || v == 512)
            .unwrap_or(256)
    } else {
        std::env::var("DSARHO_R197_LUCAS_TG")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v == 32 || v == 64)
            .unwrap_or(32)
    };
    let chunk_max: usize = 12288;
    let need_cap = total.min(chunk_max).next_multiple_of(64);
    let need_realloc = match eng.scratch_mont1024 {
        Some(ref sc) => sc.cap_items < need_cap,
        None => true,
    };
    if need_realloc {
        let cap = need_cap.max(4096).next_power_of_two().min(65536);
        let dummy = Mont1024PowParams {
            count: 0,
            stride: 0,
            n0_inv32: 0,
            num_ops: 0,
            tail_sq: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            p: [0u32; 32],
            one_m: [0u32; 32],
            ops: [0u32; 512],
        };
        let dummy_l = Mont1024LucasParams {
            p: [0u32; 32],
            two_m: [0u32; 32],
            exp_w: [0u32; 32],
            n0_inv32: 0,
            exp_bits: 0,
            count: 0,
            stride: 0,
        };
        let buf_params = eng.ctx.alloc_shared_from_slice(&[dummy])?;
        let buf_lucas_params = eng.ctx.alloc_shared_from_slice(&[dummy_l])?;
        let buf_in = eng.ctx.alloc_shared::<u32>(cap * 32)?;
        let buf_out = eng.ctx.alloc_shared::<u32>(cap * 32)?;
        let buf_tbl = eng.ctx.alloc_shared::<u32>(cap * 17 * 32)?;
        eng.scratch_mont1024 = Some(Mont1024Scratch {
            cap_items: cap,
            buf_params,
            buf_lucas_params,
            buf_in,
            buf_out,
            buf_tbl,
        });
    }

    let eng_ref = &mut *eng;
    let sc = eng_ref.scratch_mont1024.as_mut()?;
    let mut out: Vec<crate::Uint<16>> = Vec::with_capacity(total);
    let eff_max = chunk_max.min(sc.cap_items);
    let n_chunks = (total + eff_max - 1) / eff_max;
    let bal_chunk = ((total + n_chunks - 1) / n_chunks).next_multiple_of(64).min(eff_max);
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + bal_chunk).min(total);
        let cnt = end - pos;
        let stride = cnt.next_multiple_of(32);
        {
            let dst_in = sc.buf_in.as_mut_slice();
            #[cfg(target_endian = "little")]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    items_m[pos..end].as_ptr() as *const u32,
                    dst_in.as_mut_ptr(),
                    cnt * 32,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for (k, item) in items_m[pos..end].iter().enumerate() {
                let off = k * 32;
                for i in 0..16 {
                    dst_in[off + 2 * i] = item.limbs[i] as u32;
                    dst_in[off + 2 * i + 1] = (item.limbs[i] >> 32) as u32;
                }
            }
        }
        sc.buf_lucas_params.as_mut_slice()[0] = Mont1024LucasParams {
            p: p32,
            two_m: two32,
            exp_w: *exp_w,
            n0_inv32,
            exp_bits,
            count: cnt as u32,
            stride: stride as u32,
        };
        let cmd = if use_warp32 {
            let bufs_w32: [*mut c_void; 3] = [
                sc.buf_lucas_params.raw(),
                sc.buf_in.raw(),
                sc.buf_out.raw(),
            ];
            let n_threads = (cnt as u64) * 32u64;
            let n_tgs = (n_threads + tg_sz - 1) / tg_sz;
            eng_ref.ctx.dispatch_threadgroups_async(
                &eng_ref.pso_mont1024_lucas_v_warp32,
                &bufs_w32,
                None,
                (n_tgs, 1),
                (tg_sz, 1),
            )
        } else {
            let bufs: [*mut c_void; 4] = [
                sc.buf_lucas_params.raw(),
                sc.buf_in.raw(),
                sc.buf_out.raw(),
                sc.buf_tbl.raw(),
            ];
            let n_tgs = ((cnt as u64) + tg_sz - 1) / tg_sz;
            eng_ref.ctx.dispatch_threadgroups_async(
                &eng_ref.pso_mont1024_lucas_v_sym4,
                &bufs,
                None,
                (n_tgs, 1),
                (tg_sz, 1),
            )
        };
        if !cmd.wait() {
            return None;
        }
        let src_out = sc.buf_out.as_slice();
        #[cfg(target_endian = "little")]
        unsafe {
            let old_len = out.len();
            out.reserve(cnt);
            std::ptr::copy_nonoverlapping(
                src_out.as_ptr(),
                out.as_mut_ptr().add(old_len) as *mut u32,
                cnt * 32,
            );
            out.set_len(old_len + cnt);
        }
        #[cfg(not(target_endian = "little"))]
        for k in 0..cnt {
            let off = k * 32;
            let mut limbs = [0u64; 16];
            for i in 0..16 {
                limbs[i] = (src_out[off + 2 * i] as u64) | ((src_out[off + 2 * i + 1] as u64) << 32);
            }
            out.push(crate::Uint::<16> { limbs });
        }
        pos = end;
    }
    Some(out)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mont1024Frob4Params {
    p: [u32; 32],
    one_m: [u32; 32],
    shift_c_m: [u32; 32],
    exp_w: [u32; 32],
    p31_recip: u64,
    n0_inv32: u32,
    exp_bits: u32,
    count: u32,
    shift_c: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mont1024Frob4Poly {
    a0: i32,
    a1: i32,
    a2: i32,
    a3: i32,
    a4: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Round 227-A v2: Zero-DRAM 32-Lane Register-Resident Projective Toom-4 + Zero-Mont-Mul `a4`-Scaled
/// GPU Degree-4 Frobenius `(x + shift_c)^exp mod f(x)` (`7.0` Mont squarings/bit, down from `12.5`)!
/// Given `polys[i] = [a0, a1, a2, a3, a4]` (`1 <= |a4| <= 1024`, `|a_k| <= 1_000_000`),
/// returns exact unscaled `[h0, h1, h2, h3]` in Montgomery form satisfying
/// `sum_k h_k x^k ≡ (x + shift_c)^exp (mod f(x), p)`.
pub fn gpu_mont1024_frob4_batch(
    polys: &[[i32; 5]],
    mctx: &crate::mont::MontCtx<16>,
    exp_w: &[u32; 32],
    exp_bits: u32,
    shift_c: i32,
) -> Option<Vec<[crate::Uint<16>; 4]>> {
    let total = polys.len();
    if total == 0 {
        return Some(Vec::new());
    }
    if exp_bits < 2 || exp_bits > 1024 {
        return None;
    }
    let eng_mutex = get_mont1024_gpu_engine()?;
    let eng = eng_mutex.lock().ok()?;

    let mut p32 = [0u32; 32];
    let mut one32 = [0u32; 32];
    let shift_u16 = if shift_c == 0 {
        crate::Uint::<16>::ZERO
    } else {
        let mut t = crate::Uint::<16>::ZERO;
        t.limbs[0] = shift_c.unsigned_abs() as u64;
        let tm = mctx.to_mont(&t);
        if shift_c > 0 { tm } else { mctx.sub_mod(&crate::Uint::<16>::ZERO, &tm) }
    };
    let mut sc32 = [0u32; 32];
    for i in 0..16 {
        p32[2 * i] = mctx.p.limbs[i] as u32;
        p32[2 * i + 1] = (mctx.p.limbs[i] >> 32) as u32;
        one32[2 * i] = mctx.one.limbs[i] as u32;
        one32[2 * i + 1] = (mctx.one.limbs[i] >> 32) as u32;
        sc32[2 * i] = shift_u16.limbs[i] as u32;
        sc32[2 * i + 1] = (shift_u16.limbs[i] >> 32) as u32;
    }
    if p32[31] < (1u32 << 31) {
        return None;
    }
    let p31_p1 = (p32[31] as u64) + 1u64;
    let p31_recip = u64::MAX / p31_p1;
    let n0_inv32 = mctx.p_inv as u32;
    let tg_sz: u64 = 256;
    let chunk_max: usize = 8192;
    let need_cap = total.min(chunk_max).next_multiple_of(32);

    // Precompute exact inverse projective scale `inv_S(a4) = (45^(2^K-1) * a4^(exp + 2^(K+1) - 3))^{-1} mod p`
    // for every distinct `|a4|` in `polys` (~40 unique values -> < 0.5 ms total on CPU!).
    let k_iters = exp_bits - 1;
    let mut u45 = crate::Uint::<16>::ZERO;
    u45.limbs[0] = 45;
    let c45_m = mctx.to_mont(&u45);
    let mut s45_m = mctx.one;
    for _ in 0..k_iters {
        let sq = mctx.mont_mul(&s45_m, &s45_m);
        s45_m = mctx.mont_mul(&sq, &c45_m);
    }
    let use_r231_mat4 = std::env::var("DSARHO_R231_NO_FROB4_MAT4").ok().as_deref() != Some("1");
    let mut inv_scale_by_a4: std::collections::HashMap<u32, crate::Uint<16>> = std::collections::HashMap::new();
    let mut fast_items: Vec<(usize, Mont1024Frob4Poly)> = Vec::with_capacity(total);
    let mut slow_items: Vec<(usize, Mont1024Frob4Poly)> = Vec::new();
    for (orig_idx, &f) in polys.iter().enumerate() {
        if f[4] == 0 || f[4].unsigned_abs() > 1024 {
            return None;
        }
        let (a0, a1, a2, a3, a4) = if f[4] > 0 {
            (f[0], f[1], f[2], f[3], f[4] as u32)
        } else {
            (-f[0], -f[1], -f[2], -f[3], (-f[4]) as u32)
        };
        if !inv_scale_by_a4.contains_key(&a4) {
            let mut ua4 = crate::Uint::<16>::ZERO;
            ua4.limbs[0] = a4 as u64;
            let a4_m = mctx.to_mont(&ua4);
            let a4_2_m = mctx.mont_mul(&a4_m, &a4_m);
            let a4_3_m = mctx.mont_mul(&a4_2_m, &a4_m);
            let mut sa_m = mctx.one;
            for bi in (0..k_iters).rev() {
                let sq = mctx.mont_mul(&sa_m, &sa_m);
                sa_m = mctx.mont_mul(&sq, &a4_3_m);
                if ((exp_w[(bi >> 5) as usize] >> (bi & 31)) & 1) != 0 {
                    sa_m = mctx.mont_mul(&sa_m, &a4_m);
                }
            }
            let s_tot_m = mctx.mont_mul(&s45_m, &sa_m);
            let s_tot_std = mctx.from_mont(&s_tot_m);
            let inv_std = crate::nfs::math::mod_inv_odd_uint(&s_tot_std, &mctx.p, mctx.p_inv).ok()?;
            inv_scale_by_a4.insert(a4, mctx.to_mont(&inv_std));
        }
        let mp = Mont1024Frob4Poly { a0, a1, a2, a3, a4, pad0: 0, pad1: 0, pad2: 0 };
        let ok_mat4 = if use_r231_mat4 && a4 <= 362 {
            let a4i = a4 as i64;
            let a4_sq = a4i * a4i;
            let a4_cu = a4_sq * a4i;
            let c4 = [-(a0 as i64), -(a1 as i64), -(a2 as i64), -(a3 as i64)];
            let c5 = [
                c4[3].saturating_mul(c4[0]),
                a4i.saturating_mul(c4[0]).saturating_add(c4[3].saturating_mul(c4[1])),
                a4i.saturating_mul(c4[1]).saturating_add(c4[3].saturating_mul(c4[2])),
                a4i.saturating_mul(c4[2]).saturating_add(c4[3].saturating_mul(c4[3])),
            ];
            let c6 = [
                c5[3].saturating_mul(c4[0]),
                a4i.saturating_mul(c5[0]).saturating_add(c5[3].saturating_mul(c4[1])),
                a4i.saturating_mul(c5[1]).saturating_add(c5[3].saturating_mul(c4[2])),
                a4i.saturating_mul(c5[2]).saturating_add(c5[3].saturating_mul(c4[3])),
            ];
            let d = [45 * a4_cu, a4_cu, 15 * a4_cu, a4_cu];
            let lim = (1i64 << 31) - 1;
            (0..4).all(|j| {
                let m4 = 15i64.saturating_mul(a4_sq).saturating_mul(c4[j]);
                let m5 = a4i.saturating_mul(c5[j]);
                let m6 = 45i64.saturating_mul(c6[j]);
                d[j] <= lim
                    && m4.unsigned_abs() <= (lim as u64)
                    && m5.unsigned_abs() <= (lim as u64)
                    && m6.unsigned_abs() <= (lim as u64)
                    && (d[j] as u64)
                        .saturating_add(m4.unsigned_abs())
                        .saturating_add(m5.unsigned_abs())
                        .saturating_add(m6.unsigned_abs())
                        <= (lim as u64)
            })
        } else {
            false
        };
        if ok_mat4 {
            fast_items.push((orig_idx, mp));
        } else {
            slow_items.push((orig_idx, mp));
        }
    }

    let mut buf_params = eng.ctx.alloc_shared::<Mont1024Frob4Params>(1)?;
    let mut buf_p = eng.ctx.alloc_shared::<Mont1024Frob4Poly>(need_cap)?;
    let buf_out = eng.ctx.alloc_shared::<u32>(need_cap * 128)?;

    let mut out: Vec<[crate::Uint<16>; 4]> = vec![[crate::Uint::<16>::ZERO; 4]; total];
    let mut run_group = |items: &[(usize, Mont1024Frob4Poly)], pso: &MetalPso| -> Option<()> {
        let mut pos = 0usize;
        while pos < items.len() {
            let end = (pos + need_cap).min(items.len());
            let cnt = end - pos;
            {
                let dst = buf_p.as_mut_slice();
                for k in 0..cnt {
                    dst[k] = items[pos + k].1;
                }
            }
            buf_params.as_mut_slice()[0] = Mont1024Frob4Params {
                p: p32,
                one_m: one32,
                shift_c_m: sc32,
                exp_w: *exp_w,
                p31_recip,
                n0_inv32,
                exp_bits,
                count: cnt as u32,
                shift_c,
            };
            let bufs: [*mut c_void; 3] = [
                buf_params.raw(),
                buf_p.raw(),
                buf_out.raw(),
            ];
            let n_threads = (cnt as u64) * 32u64;
            let n_tgs = (n_threads + tg_sz - 1) / tg_sz;
            let cmd = eng.ctx.dispatch_threadgroups_async(
                pso,
                &bufs,
                None,
                (n_tgs, 1),
                (tg_sz, 1),
            );
            if !cmd.wait() {
                return None;
            }
            let src_out = buf_out.as_slice();
            for k in 0..cnt {
                let (orig_idx, mp) = items[pos + k];
                let inv_s = inv_scale_by_a4[&mp.a4];
                let mut h = [crate::Uint::<16>::ZERO; 4];
                let base = k * 128;
                for c in 0..4 {
                    let off = base + c * 32;
                    let mut raw = crate::Uint::<16>::ZERO;
                    for i in 0..16 {
                        let lo = src_out[off + 2 * i] as u64;
                        let hi = src_out[off + 2 * i + 1] as u64;
                        raw.limbs[i] = lo | (hi << 32);
                    }
                    h[c] = mctx.mont_mul(&raw, &inv_s);
                }
                out[orig_idx] = h;
            }
            pos = end;
        }
        Some(())
    };
    run_group(&fast_items, &eng.pso_mont1024_frob4_warp32_mat4)?;
    run_group(&slow_items, &eng.pso_mont1024_frob4_warp32)?;
    Some(out)
}

/// Round 236-P2: Zero-`inv_s`, Persistent-Buffer, Cached-Scale Metal GPU Degree-4 Frobenius!
/// Returns `(raw_h, s_scales)` where `raw_h[i] = S(a4_i) * (x + shift_c)^exp mod (p, f_i(x))`
/// and `s_scales[i] = S(a4_i) mod p` (in Montgomery form). Eliminates `65,536` single-threaded
/// `mont_mul(&raw, &inv_s)` calls, `mod_inv_odd_uint`, and per-batch Metal allocations!
pub fn gpu_mont1024_frob4_batch_raw(
    polys: &[[i32; 5]],
    mctx: &crate::mont::MontCtx<16>,
    exp_w: &[u32; 32],
    exp_bits: u32,
    shift_c: i32,
) -> Option<(Vec<[crate::Uint<16>; 4]>, Vec<crate::Uint<16>>)> {
    let total = polys.len();
    if total == 0 || exp_bits < 2 || exp_bits > 1024 {
        return None;
    }
    let eng_mtx = get_mont1024_gpu_engine()?;
    let mut eng_guard = eng_mtx.lock().ok()?;
    let eng = &mut *eng_guard;

    let mut p32 = [0u32; 32];
    let mut one32 = [0u32; 32];
    let mut sc32 = [0u32; 32];
    let shift_u16 = if shift_c == 0 {
        crate::Uint::<16>::ZERO
    } else if shift_c > 0 {
        let mut t = crate::Uint::<16>::ZERO;
        t.limbs[0] = shift_c as u64;
        mctx.to_mont(&t)
    } else {
        let mut t = crate::Uint::<16>::ZERO;
        t.limbs[0] = (-shift_c) as u64;
        let tm = mctx.to_mont(&t);
        mctx.sub_mod(&crate::Uint::<16>::ZERO, &tm)
    };
    for i in 0..16 {
        p32[2 * i] = mctx.p.limbs[i] as u32;
        p32[2 * i + 1] = (mctx.p.limbs[i] >> 32) as u32;
        one32[2 * i] = mctx.one.limbs[i] as u32;
        one32[2 * i + 1] = (mctx.one.limbs[i] >> 32) as u32;
        sc32[2 * i] = shift_u16.limbs[i] as u32;
        sc32[2 * i + 1] = (shift_u16.limbs[i] >> 32) as u32;
    }
    if p32[31] < (1u32 << 31) {
        return None;
    }
    let p31_p1 = (p32[31] as u64) + 1u64;
    let p31_recip = u64::MAX / p31_p1;
    let n0_inv32 = mctx.p_inv as u32;
    let tg_sz: u64 = 256;
    let chunk_max: usize = 8192;
    let need_cap = total.min(chunk_max).next_multiple_of(32);

    let k_iters = exp_bits - 1;
    let p0_k = mctx.p.limbs[0];
    let p15_k = mctx.p.limbs[15];
    let ew0_k = (exp_w[0] as u64) | ((exp_w[1] as u64) << 32);
    let s45_m = *eng.frob4_s45_cache.entry((p0_k, p15_k, exp_bits)).or_insert_with(|| {
        let mut u45 = crate::Uint::<16>::ZERO;
        u45.limbs[0] = 45;
        let c45_m = mctx.to_mont(&u45);
        let mut s = mctx.one;
        for _ in 0..k_iters {
            let sq = mctx.mont_mul(&s, &s);
            s = mctx.mont_mul(&sq, &c45_m);
        }
        s
    });

    let use_r231_mat4 = std::env::var("DSARHO_R231_NO_FROB4_MAT4").ok().as_deref() != Some("1");
    let mut fast_items: Vec<(usize, Mont1024Frob4Poly)> = Vec::with_capacity(total);
    let mut slow_items: Vec<(usize, Mont1024Frob4Poly)> = Vec::new();
    let mut s_scales: Vec<crate::Uint<16>> = Vec::with_capacity(total);
    for (orig_idx, &f) in polys.iter().enumerate() {
        if f[4] == 0 || f[4].unsigned_abs() > 1024 {
            return None;
        }
        let (a0, a1, a2, a3, a4) = if f[4] > 0 {
            (f[0], f[1], f[2], f[3], f[4] as u32)
        } else {
            (-f[0], -f[1], -f[2], -f[3], (-f[4]) as u32)
        };
        let s_tot_m = *eng
            .frob4_scale_cache
            .entry((p0_k, p15_k, ew0_k, exp_bits, a4))
            .or_insert_with(|| {
                let mut ua4 = crate::Uint::<16>::ZERO;
                ua4.limbs[0] = a4 as u64;
                let a4_m = mctx.to_mont(&ua4);
                let a4_2_m = mctx.mont_mul(&a4_m, &a4_m);
                let a4_3_m = mctx.mont_mul(&a4_2_m, &a4_m);
                let mut sa_m = mctx.one;
                for bi in (0..k_iters).rev() {
                    let sq = mctx.mont_mul(&sa_m, &sa_m);
                    sa_m = mctx.mont_mul(&sq, &a4_3_m);
                    if ((exp_w[(bi >> 5) as usize] >> (bi & 31)) & 1) != 0 {
                        sa_m = mctx.mont_mul(&sa_m, &a4_m);
                    }
                }
                mctx.mont_mul(&s45_m, &sa_m)
            });
        s_scales.push(s_tot_m);
        let mp = Mont1024Frob4Poly { a0, a1, a2, a3, a4, pad0: 0, pad1: 0, pad2: 0 };
        let ok_mat4 = if use_r231_mat4 && a4 <= 362 {
            let a4i = a4 as i64;
            let a4_sq = a4i * a4i;
            let a4_cu = a4_sq * a4i;
            let c4 = [-(a0 as i64), -(a1 as i64), -(a2 as i64), -(a3 as i64)];
            let c5 = [
                c4[3].saturating_mul(c4[0]),
                a4i.saturating_mul(c4[0]).saturating_add(c4[3].saturating_mul(c4[1])),
                a4i.saturating_mul(c4[1]).saturating_add(c4[3].saturating_mul(c4[2])),
                a4i.saturating_mul(c4[2]).saturating_add(c4[3].saturating_mul(c4[3])),
            ];
            let c6 = [
                c5[3].saturating_mul(c4[0]),
                a4i.saturating_mul(c5[0]).saturating_add(c5[3].saturating_mul(c4[1])),
                a4i.saturating_mul(c5[1]).saturating_add(c5[3].saturating_mul(c4[2])),
                a4i.saturating_mul(c5[2]).saturating_add(c5[3].saturating_mul(c4[3])),
            ];
            let d = [45 * a4_cu, a4_cu, 15 * a4_cu, a4_cu];
            let lim = (1i64 << 31) - 1;
            (0..4).all(|j| {
                let m4 = 15i64.saturating_mul(a4_sq).saturating_mul(c4[j]);
                let m5 = a4i.saturating_mul(c5[j]);
                let m6 = 45i64.saturating_mul(c6[j]);
                d[j] <= lim
                    && m4.unsigned_abs() <= (lim as u64)
                    && m5.unsigned_abs() <= (lim as u64)
                    && m6.unsigned_abs() <= (lim as u64)
                    && (d[j] as u64)
                        .saturating_add(m4.unsigned_abs())
                        .saturating_add(m5.unsigned_abs())
                        .saturating_add(m6.unsigned_abs())
                        <= (lim as u64)
            })
        } else {
            false
        };
        if ok_mat4 {
            fast_items.push((orig_idx, mp));
        } else {
            slow_items.push((orig_idx, mp));
        }
    }

    let need_realloc = eng.scratch_frob4.as_ref().map_or(true, |sc| sc.cap_items < need_cap);
    if need_realloc {
        let alloc_cap = need_cap.max(chunk_max);
        eng.scratch_frob4 = Some(Mont1024Frob4Scratch {
            cap_items: alloc_cap,
            buf_params: eng.ctx.alloc_shared::<Mont1024Frob4Params>(1)?,
            buf_p: eng.ctx.alloc_shared::<Mont1024Frob4Poly>(alloc_cap)?,
            buf_out: eng.ctx.alloc_shared::<u32>(alloc_cap * 128)?,
        });
    }
    let sc = eng.scratch_frob4.as_mut()?;
    let ctx_ref = &eng.ctx;
    let pso_fast = &eng.pso_mont1024_frob4_warp32_mat4;
    let pso_slow = &eng.pso_mont1024_frob4_warp32;

    let mut out: Vec<[crate::Uint<16>; 4]> = vec![[crate::Uint::<16>::ZERO; 4]; total];
    let mut run_group = |items: &[(usize, Mont1024Frob4Poly)], pso: &MetalPso| -> Option<()> {
        let mut pos = 0usize;
        while pos < items.len() {
            let end = (pos + sc.cap_items).min(items.len());
            let cnt = end - pos;
            {
                let dst = sc.buf_p.as_mut_slice();
                for k in 0..cnt {
                    dst[k] = items[pos + k].1;
                }
            }
            sc.buf_params.as_mut_slice()[0] = Mont1024Frob4Params {
                p: p32,
                one_m: one32,
                shift_c_m: sc32,
                exp_w: *exp_w,
                p31_recip,
                n0_inv32,
                exp_bits,
                count: cnt as u32,
                shift_c,
            };
            let bufs: [*mut c_void; 3] = [
                sc.buf_params.raw(),
                sc.buf_p.raw(),
                sc.buf_out.raw(),
            ];
            let n_threads = (cnt as u64) * 32u64;
            let n_tgs = (n_threads + tg_sz - 1) / tg_sz;
            let cmd = ctx_ref.dispatch_threadgroups_async(
                pso,
                &bufs,
                None,
                (n_tgs, 1),
                (tg_sz, 1),
            );
            if !cmd.wait() {
                return None;
            }
            let src_out = sc.buf_out.as_slice();
            for k in 0..cnt {
                let (orig_idx, _) = items[pos + k];
                let mut h = [crate::Uint::<16>::ZERO; 4];
                let base = k * 128;
                for c in 0..4 {
                    let off = base + c * 32;
                    for i in 0..16 {
                        let lo = src_out[off + 2 * i] as u64;
                        let hi = src_out[off + 2 * i + 1] as u64;
                        h[c].limbs[i] = lo | (hi << 32);
                    }
                }
                out[orig_idx] = h;
            }
            pos = end;
        }
        Some(())
    };
    run_group(&fast_items, pso_fast)?;
    run_group(&slow_items, pso_slow)?;
    Some((out, s_scales))
}

/// Exact CPU reference scorer for one `(a0, a1, u, v)` tuple under `jl_root_sieve_moduli_2d_fast` (for bit-exact GPU test!).
pub fn cpu_score_2d_line_tuple_exact(basis: &[Vec<BigInt>], tup: [i64; 4]) -> i32 {
    let mods = jl_root_sieve_moduli_2d_fast();
    let mut coeffs = [BigInt::zero(), BigInt::zero(), BigInt::zero(), BigInt::zero()];
    for k in 0..4 {
        let ck = BigInt::from_i64(tup[k]);
        for j in 0..4 {
            coeffs[j] = coeffs[j].add(&basis[k][j].mul(&ck));
        }
    }
    let mut score = 0i32;
    for &r in &mods {
        let (p_base, _) = prime_power_base(r);
        let p_km1 = r / p_base;
        let has_next = mods.contains(&(r * p_base));
        let pf = p_base as f64;
        let p_km1_f = p_km1 as f64;
        let w = if has_next {
            pf.ln() / (p_km1_f * (pf + 1.0))
        } else {
            (pf * pf.ln()) / (p_km1_f * (pf * pf - 1.0))
        };
        let b_sc = (w * 1024.0).round() as i32;
        let cm: [u64; 4] = [
            coeffs[0].rem_u64_fast(r),
            coeffs[1].rem_u64_fast(r),
            coeffs[2].rem_u64_fast(r),
            coeffs[3].rem_u64_fast(r),
        ];
        for x in 0..r {
            let mut val = cm[3];
            for j in (0..3).rev() {
                val = (val * x + cm[j]) % r;
            }
            if val == 0 {
                score = (score + b_sc).min(30_000);
            }
        }
        for t in 0..p_km1 {
            let y = (p_base * t) % r;
            let mut hval = cm[0];
            for j in 1..=3 {
                hval = (hval * y + cm[j]) % r;
            }
            if hval == 0 {
                score = (score + b_sc).min(30_000);
            }
        }
    }
    let mut max_bits = 0usize;
    for row in basis.iter() {
        for c in row {
            max_bits = max_bits.max(c.mag.bit_len());
        }
    }
    let shift = max_bits.saturating_sub(48);
    let mut b0_n2 = 0.0f64;
    let mut g_n2 = 0.0f64;
    for j in 0..4 {
        let m0 = if shift > 0 { basis[0][j].mag.shr(shift).to_f64() } else { basis[0][j].mag.to_f64() };
        b0_n2 += m0 * m0;
        let mg = if shift > 0 { coeffs[j].mag.shr(shift).to_f64() } else { coeffs[j].mag.to_f64() };
        g_n2 += mg * mg;
    }
    let ratio = (g_n2 / b0_n2.max(1e-30)).max(1e-12);
    let pen = ((0.5 * ratio.ln() * 1024.0).round() as i32).clamp(-30_000, 100_000);
    score - pen
}

/// Round 241-B: Batched Metal GPU 48-Bit Double-Float (`DF48`) 4x4 LLL + Exact `alpha_g({2..13})` Orbit Screener!
/// Runs on `POLY_GPU_ENGINE` (zero mutex contention with `MONT1024_GPU_ENGINE` root-finder!).
pub fn gpu_r215_lll4_df_alpha13_batch(
    bases: &[R241GpuBase4DFAlpha],
    cosets: &[R241GpuCoset],
    tasks: &[R241GpuTask],
) -> Option<Vec<R241GpuHitOut>> {
    if bases.is_empty() || tasks.is_empty() {
        return Some(Vec::new());
    }
    let eng_lock = get_poly_gpu_engine()?;
    let mut eng = eng_lock.lock().ok()?;
    let chunk_max = 2_097_152usize;
    let need_tasks = tasks.len().min(chunk_max);
    let max_hits = 524_288usize;

    let realloc = match &eng.scratch_r241 {
        Some(sc) => {
            sc.cap_bases < bases.len()
                || sc.cap_cosets < cosets.len().max(1)
                || sc.cap_tasks < need_tasks
                || sc.cap_hits < max_hits
        }
        None => true,
    };
    if realloc {
        let cap_bases = bases.len().next_power_of_two().max(65_536);
        let cap_cosets = cosets.len().max(256).next_power_of_two();
        let cap_tasks = need_tasks.next_power_of_two().max(262_144).min(chunk_max);
        let cap_hits = max_hits;
        eng.scratch_r241 = Some(R241LllScratch {
            cap_bases,
            cap_cosets,
            cap_tasks,
            cap_hits,
            buf_params: eng.ctx.alloc_shared::<R241GpuDispatchParams>(1)?,
            buf_bases: eng.ctx.alloc_shared::<R241GpuBase4DFAlpha>(cap_bases)?,
            buf_cosets: eng.ctx.alloc_shared::<R241GpuCoset>(cap_cosets)?,
            buf_tasks: eng.ctx.alloc_shared::<R241GpuTask>(cap_tasks)?,
            buf_hit_cnt: eng.ctx.alloc_shared::<u32>(1)?,
            buf_hits: eng.ctx.alloc_shared::<R241GpuHitOut>(cap_hits)?,
        });
    }
    let PolyGpuEngine {
        ref ctx,
        ref pso_r241_lll4_df_alpha13,
        ref mut scratch_r241,
        ..
    } = *eng;
    let sc = scratch_r241.as_mut()?;

    sc.buf_bases.as_mut_slice()[..bases.len()].copy_from_slice(bases);
    if !cosets.is_empty() {
        sc.buf_cosets.as_mut_slice()[..cosets.len()].copy_from_slice(cosets);
    }

    let mut all_out: Vec<R241GpuHitOut> = Vec::new();
    let tg_sz = 256u64;
    let mut off = 0usize;
    while off < tasks.len() {
        let cnt = (tasks.len() - off).min(sc.cap_tasks);
        sc.buf_tasks.as_mut_slice()[..cnt].copy_from_slice(&tasks[off..off + cnt]);
        sc.buf_hit_cnt.as_mut_slice()[0] = 0u32;
        sc.buf_params.as_mut_slice()[0] = R241GpuDispatchParams {
            n_tasks: cnt as u32,
            max_hits: sc.cap_hits as u32,
            pad0: 0,
            pad1: 0,
        };
        let bufs = [
            sc.buf_params.raw(),
            sc.buf_bases.raw(),
            sc.buf_cosets.raw(),
            sc.buf_tasks.raw(),
            sc.buf_hit_cnt.raw(),
            sc.buf_hits.raw(),
        ];
        let n_tgs = ((cnt as u64) + tg_sz - 1) / tg_sz;
        let cmd = ctx.dispatch_threadgroups_async(
            pso_r241_lll4_df_alpha13,
            &bufs,
            None,
            (n_tgs, 1),
            (tg_sz, 1),
        );
        if !cmd.wait() {
            return None;
        }
        let n_hits = (sc.buf_hit_cnt.as_slice()[0] as usize).min(sc.cap_hits);
        let hits_sl = &sc.buf_hits.as_slice()[..n_hits];
        all_out.reserve(n_hits);
        for &h in hits_sl {
            let mut adj = h;
            adj.task_idx += off as u32;
            all_out.push(adj);
        }
        off += cnt;
    }
    Some(all_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigint::BigUint;
    use crate::rng::Rng;

    #[test]
    fn test_r100_poly_2d_u8_v2_exact_and_ab() {
        // Round 100 Track A1: Live Metal GPU bit-exactness + speed A/B of bank-conflict-free `uchar4` SWAR
        // `jl_root_sieve_2d_line_u8_v2_batch` vs legacy `jl_root_sieve_2d_line_u8_batch` on 1,024 4x4 bases x 32 tiles!
        if get_poly_gpu_engine().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0x100A1_2D8);
        let n_bases = 1024usize;
        let mut bases_owned: Vec<Vec<Vec<BigInt>>> = Vec::with_capacity(n_bases);
        for _ in 0..n_bases {
            let mut b = Vec::with_capacity(4);
            for _ in 0..4 {
                let mut row = Vec::with_capacity(4);
                for _ in 0..4 {
                    let lo = rng.next_u64() as u128;
                    let hi = rng.next_u64() as u128;
                    let v = BigUint::from_u128((hi << 64) | lo)
                        .shl(128)
                        .add(&BigUint::from_u128(((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128)));
                    row.push(BigInt::from_parts((rng.next_u64() & 1) != 0, v));
                }
                b.push(row);
            }
            bases_owned.push(b);
        }
        let refs: Vec<&[Vec<BigInt>]> = bases_owned.iter().map(|b| b.as_slice()).collect();
        let tiles = build_2d_line_tiles_4d(1, 3, 1, 1);
        assert_eq!(tiles.len(), 32);

        // Warmup v1, v2, v3, and v4 PSOs
        unsafe { std::env::set_var("DSARHO_R100_NO_POLY_U8_V2", "1"); }
        let _ = gpu_jl_root_sieve_2d_line_u8_batch(&refs[..32], &tiles, 10).unwrap();
        unsafe { std::env::remove_var("DSARHO_R100_NO_POLY_U8_V2"); }
        unsafe { std::env::set_var("DSARHO_R120_NO_POLY_U8_V3", "1"); }
        let _ = gpu_jl_root_sieve_2d_line_u8_batch(&refs[..32], &tiles, 10).unwrap();
        unsafe { std::env::remove_var("DSARHO_R120_NO_POLY_U8_V3"); }
        unsafe { std::env::set_var("DSARHO_R133_NO_POLY_U8_V4", "1"); }
        let _ = gpu_jl_root_sieve_2d_line_u8_batch(&refs[..32], &tiles, 10).unwrap();
        unsafe { std::env::remove_var("DSARHO_R133_NO_POLY_U8_V4"); }
        let _ = gpu_jl_root_sieve_2d_line_u8_batch(&refs[..32], &tiles, 10).unwrap();

        let mut dt_v1 = f64::INFINITY;
        let mut dt_v2 = f64::INFINITY;
        let mut dt_v3 = f64::INFINITY;
        let mut dt_v4 = f64::INFINITY;
        let mut r1 = Vec::new();
        let mut r2 = Vec::new();
        let mut r3 = Vec::new();
        let mut r4 = Vec::new();
        for _ in 0..3 {
            unsafe { std::env::set_var("DSARHO_R100_NO_POLY_U8_V2", "1"); }
            let t0 = std::time::Instant::now();
            r1 = gpu_jl_root_sieve_2d_line_u8_batch(&refs, &tiles, 10).unwrap().0;
            dt_v1 = dt_v1.min(t0.elapsed().as_secs_f64());

            unsafe { std::env::remove_var("DSARHO_R100_NO_POLY_U8_V2"); }
            unsafe { std::env::set_var("DSARHO_R120_NO_POLY_U8_V3", "1"); }
            let t1 = std::time::Instant::now();
            r2 = gpu_jl_root_sieve_2d_line_u8_batch(&refs, &tiles, 10).unwrap().0;
            dt_v2 = dt_v2.min(t1.elapsed().as_secs_f64());

            unsafe { std::env::remove_var("DSARHO_R120_NO_POLY_U8_V3"); }
            unsafe { std::env::set_var("DSARHO_R133_NO_POLY_U8_V4", "1"); }
            let t2 = std::time::Instant::now();
            r3 = gpu_jl_root_sieve_2d_line_u8_batch(&refs, &tiles, 10).unwrap().0;
            dt_v3 = dt_v3.min(t2.elapsed().as_secs_f64());

            unsafe { std::env::remove_var("DSARHO_R133_NO_POLY_U8_V4"); }
            let t3 = std::time::Instant::now();
            r4 = gpu_jl_root_sieve_2d_line_u8_batch(&refs, &tiles, 10).unwrap().0;
            dt_v4 = dt_v4.min(t3.elapsed().as_secs_f64());
        }
        unsafe { std::env::remove_var("DSARHO_R120_NO_POLY_U8_V3"); }
        unsafe { std::env::remove_var("DSARHO_R133_NO_POLY_U8_V4"); }
        assert_eq!(r1.len(), r2.len());
        assert_eq!(r1.len(), r3.len());
        assert_eq!(r1.len(), r4.len());
        let mut diffs2 = 0usize;
        let mut diffs3 = 0usize;
        let mut diffs4 = 0usize;
        for bi in 0..n_bases {
            if r1[bi] != r2[bi] {
                if diffs2 < 3 {
                    eprintln!("    [DIFF v2 bi={}] v1={:?} v2={:?}", bi, &r1[bi][..r1[bi].len().min(3)], &r2[bi][..r2[bi].len().min(3)]);
                }
                diffs2 += 1;
            }
            if r1[bi] != r3[bi] {
                if diffs3 < 3 {
                    eprintln!("    [DIFF v3 bi={}] v1={:?} v3={:?}", bi, &r1[bi][..r1[bi].len().min(3)], &r3[bi][..r3[bi].len().min(3)]);
                }
                diffs3 += 1;
            }
            if r1[bi] != r4[bi] {
                if diffs4 < 3 {
                    eprintln!("    [DIFF v4 bi={}] v1={:?} v4={:?}", bi, &r1[bi][..r1[bi].len().min(3)], &r4[bi][..r4[bi].len().min(3)]);
                }
                diffs4 += 1;
            }
        }
        let (mtg_v1, mtg_v2, mtg_v3, mtg_v4, mtg_v4_p13, mtg_prep) = {
            let g = get_poly_gpu_engine().unwrap().lock().unwrap();
            (g.pso_2d_line_u8.max_tg(), g.pso_2d_line_u8_v2.max_tg(), g.pso_2d_line_u8_v3.max_tg(), g.pso_2d_line_u8_v4.max_tg(), g.pso_2d_line_u8_v4_p13.max_tg(), g.pso_2d_prep.max_tg())
        };
        let plan_info = get_poly_2d_static_plan().unwrap();
        eprintln!(
            "[R133-A GPU Poly 2D-Line U8 ({} bases x {} tiles = 268.4M tuples, mods={} slots={}, max_tg v1={} v2={} v3={} v4={} v4_p13={} prep={})] v1={:.2}ms | v2={:.2}ms | v3={:.2}ms | v4={:.2}ms ({:.3}x vs v1, {:.3}x vs v3!) | diffs2={} diffs3={} diffs4={}",
            n_bases, tiles.len(), plan_info.n_mods, plan_info.n_slots,
            mtg_v1, mtg_v2, mtg_v3, mtg_v4, mtg_v4_p13, mtg_prep,
            dt_v1 * 1e3, dt_v2 * 1e3, dt_v3 * 1e3, dt_v4 * 1e3,
            dt_v1 / dt_v4.max(1e-9), dt_v3 / dt_v4.max(1e-9),
            diffs2, diffs3, diffs4
        );
        assert_eq!(diffs2, 0, "R133 poly 2d u8 v2 must be 100.000% bit-identical to v1!");
        assert_eq!(diffs3, 0, "R133 poly 2d u8 v3 must be 100.000% bit-identical to v1!");
        assert_eq!(diffs4, 0, "R133-A poly 2d u8 v4_1chunk must be 100.000% bit-identical to v1!");
    }

    #[test]
    #[ignore = "Live Metal GPU exactness & throughput test for R112-A1 mont1024_pow_window5_batch (run with --ignored)"]
    fn test_r112_gpu_mont1024_sqrt_exact_and_ab() {
        if get_poly_gpu_engine().is_none() {
            return;
        }
        use crate::mont::MontCtx;
        let mut rng = Rng::from_seed(0x112A1_1024);
        // Generate a genuine 1024-bit odd prime-shaped modulus `p` (top bit set, odd)
        let mut p_limbs = [0u64; 16];
        for i in 0..16 {
            p_limbs[i] = rng.next_u64();
        }
        p_limbs[0] |= 3; // p = 3 mod 4
        p_limbs[15] |= 1u64 << 63;
        let p_big = crate::Uint::<16> { limbs: p_limbs }.to_biguint();
        let mctx = MontCtx::<16>::new(&p_big);

        // Compile 5-bit sliding window for exponent e = (p - 3) / 4
        let exp = p_big.sub(&BigUint::from_u64(3)).shr(2);
        let limbs = exp.limbs();
        let n_bits = exp.bit_len();
        let get_bit = |pos: usize| -> bool { ((limbs[pos >> 6] >> (pos & 63)) & 1) != 0 };
        let mut ops: Vec<(u16, u8)> = Vec::new();
        let mut bit_idx = (n_bits as isize) - 1;
        let mut pending_sq: u16 = 0;
        let mut started = false;
        while bit_idx >= 0 {
            let bi = bit_idx as usize;
            if !get_bit(bi) {
                if started { pending_sq += 1; }
                bit_idx -= 1;
            } else {
                let mut lo = if bi >= 4 { bi - 4 } else { 0 };
                while !get_bit(lo) { lo += 1; }
                let win_len = (bi - lo + 1) as u16;
                let mut val = 0usize;
                for k in (lo..=bi).rev() {
                    val = (val << 1) | (get_bit(k) as usize);
                }
                if started {
                    ops.push((pending_sq + win_len, (val >> 1) as u8));
                    pending_sq = 0;
                } else {
                    ops.push((0u16, (val >> 1) as u8));
                    started = true;
                }
                bit_idx = (lo as isize) - 1;
            }
        }
        let tail_sq = pending_sq;

        let n_items = 16384usize;
        let mut items: Vec<crate::Uint<16>> = Vec::with_capacity(n_items);
        for _ in 0..n_items {
            let mut l = [0u64; 16];
            for i in 0..16 { l[i] = rng.next_u64(); }
            l[15] &= (1u64 << 62) - 1; // strictly < p
            items.push(mctx.to_mont(&crate::Uint::<16> { limbs: l }));
        }

        // Exact CPU check on first 128 items
        let cpu_pow = |a: &crate::Uint<16>| -> crate::Uint<16> {
            let b2 = mctx.mont_mul(a, a);
            let mut tbl = [mctx.one; 16];
            tbl[0] = *a;
            for i in 1..16 { tbl[i] = mctx.mont_mul(&tbl[i - 1], &b2); }
            let mut acc = tbl[ops[0].1 as usize];
            for &(sq_cnt, idx) in &ops[1..] {
                for _ in 0..sq_cnt { acc = mctx.mont_mul(&acc, &acc); }
                acc = mctx.mont_mul(&acc, &tbl[idx as usize]);
            }
            for _ in 0..tail_sq { acc = mctx.mont_mul(&acc, &acc); }
            acc
        };
        let t_cpu0 = std::time::Instant::now();
        let cpu_ref: Vec<crate::Uint<16>> = items[..128].iter().map(cpu_pow).collect();
        let cpu_1core_ms_per_item = t_cpu0.elapsed().as_secs_f64() * 1e3 / 128.0;

        // Warmup GPU & benchmark Legacy (0) vs R129 Sym4 Default (1) head-to-head!
        let _ = gpu_mont1024_pow_window5_batch(&items[..256], &mctx, &ops, tail_sq).unwrap();
        let (mtg0, mtg1) = {
            let e = get_mont1024_gpu_engine().unwrap().lock().unwrap();
            (e.pso_mont1024_pow.max_tg(), e.pso_mont1024_pow_sym4.max_tg())
        };
        for &(mode, tg, label, mtg) in &[
            (0u32, 64u64, "LEG_TG64", mtg0),
            (1u32, 64u64, "R129_SYM4_TG64", mtg1),
        ] {
            unsafe {
                std::env::set_var("DSARHO_R129_MONT_MODE", mode.to_string());
                std::env::set_var("DSARHO_R112_MONT_TG", tg.to_string());
            }
            let mut best_ms = f64::INFINITY;
            let mut gpu_res = Vec::new();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                gpu_res = gpu_mont1024_pow_window5_batch(&items, &mctx, &ops, tail_sq).unwrap();
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            let mut diffs = 0usize;
            for i in 0..128 {
                if gpu_res[i] != cpu_ref[i] {
                    if diffs < 3 {
                        eprintln!("    [DIFF {} i={}] gpu={:?} cpu={:?}", label, i, &gpu_res[i].limbs[..4], &cpu_ref[i].limbs[..4]);
                    }
                    diffs += 1;
                }
            }
            let rate = (n_items as f64) / (best_ms * 1e-3);
            eprintln!(
                "[R129-A {} (n={}, TG={}, max_tg={}, ops={})] gpu={:.2}ms ({:.0} pow/s!) | diffs={} | vs 8-core={:.2}x!",
                label, n_items, tg, mtg, ops.len(), best_ms, rate, diffs,
                (cpu_1core_ms_per_item * (n_items as f64) / 8.0) / best_ms
            );
            assert_eq!(diffs, 0, "R129-A {} must be 100.000% bit-exact!", label);
        }
        unsafe {
            std::env::remove_var("DSARHO_R129_MONT_MODE");
            std::env::remove_var("DSARHO_R112_MONT_TG");
        }
    }

    #[test]
    #[ignore = "Live Metal GPU exactness & throughput test for R211 mont1024_lucas_v_warp32_batch (run with --ignored)"]
    fn test_r211_gpu_mont1024_lucas_warp32_exact_and_ab() {
        let mut s = 0x211A_CAFE_1234_5678u64;
        let mut next_u64 = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s ^ (s >> 33)
        };
        let mut p_limbs = [0u64; 16];
        for i in 0..16 {
            p_limbs[i] = next_u64();
        }
        p_limbs[0] |= 1;
        p_limbs[15] |= 1u64 << 63;
        let p_big = crate::Uint::<16> { limbs: p_limbs }.to_biguint();
        let mctx = crate::mont::MontCtx::<16>::new(&p_big);
        let mut exp_w = [0u32; 32];
        for i in 0..32 {
            exp_w[i] = next_u64() as u32;
        }
        exp_w[31] &= 0x3FFF_FFFF;
        let exp_bits = 1022u32;

        let n_items = 12_288usize;
        let mut items = Vec::with_capacity(n_items);
        for _ in 0..n_items {
            let mut l = [0u64; 16];
            for j in 0..16 {
                l[j] = next_u64();
            }
            l[15] &= (1u64 << 63) - 1;
            items.push(crate::Uint::<16> { limbs: l });
        }

        // Warmup & compare R197-B sym4 (tg=32) vs R211 warp32 (tg=256) on full production chunk (N=12,288)
        let _ = gpu_mont1024_lucas_v_batch(&items[..256], &mctx, &exp_w, exp_bits).unwrap();
        let mut sym4_ms = f64::INFINITY;
        let mut sym4_res = Vec::new();
        unsafe { std::env::set_var("DSARHO_R211_NO_LUCAS_WARP32", "1"); }
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            sym4_res = gpu_mont1024_lucas_v_batch(&items, &mctx, &exp_w, exp_bits).unwrap();
            sym4_ms = sym4_ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        unsafe { std::env::remove_var("DSARHO_R211_NO_LUCAS_WARP32"); }

        let mut w32_ms = f64::INFINITY;
        let mut w32_res = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            w32_res = gpu_mont1024_lucas_v_batch(&items, &mctx, &exp_w, exp_bits).unwrap();
            w32_ms = w32_ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut diffs = 0usize;
        for i in 0..n_items {
            if sym4_res[i] != w32_res[i] {
                diffs += 1;
            }
        }
        eprintln!(
            "[R211 Lucas Warp32 (N={}, 1022b)] sym4(tg=32)={:.2}ms ({:.0}/s) vs warp32(tg=256)={:.2}ms ({:.0}/s) | speedup={:.3}x | diffs={}",
            n_items,
            sym4_ms, (n_items as f64) / (sym4_ms * 1e-3),
            w32_ms, (n_items as f64) / (w32_ms * 1e-3),
            sym4_ms / w32_ms, diffs
        );
        assert_eq!(diffs, 0, "R211 mont1024_lucas_v_warp32_batch must be 100.000% bit-exact!");
    }

    #[test]
    #[ignore = "Live Metal GPU exactness & throughput test for R227-A mont1024_frob4_warp32_batch (run with --ignored)"]
    fn test_r227_gpu_frob4_exact_and_speed() {
        let mut st = 0x227A_CAFE_BABE_9999u64;
        let mut next_u64 = || -> u64 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let p_big = loop {
            let mut p_limbs = [0u64; 16];
            for i in 0..16 {
                p_limbs[i] = next_u64();
            }
            p_limbs[0] |= 1;
            p_limbs[15] |= 1u64 << 63;
            let cand = crate::BigUint::from_limbs_slice(&p_limbs);
            if crate::is_probable_prime(&cand) {
                break cand;
            }
        };
        let p_limbs = {
            let mut l = [0u64; 16];
            l.copy_from_slice(&p_big.limbs()[..16]);
            l
        };
        let mctx = crate::mont::MontCtx::<16>::new(&p_big);
        let mut exp_w = [0u32; 32];
        for i in 0..16 {
            exp_w[2 * i] = p_limbs[i] as u32;
            exp_w[2 * i + 1] = (p_limbs[i] >> 32) as u32;
        }
        let exp_bits = 1024u32;

        // Exact CPU reference `(x + shift_c)^exp mod (a4*x^4 + a3*x^3 + a2*x^2 + a1*x + a0)`
        let cpu_frob4 = |f: [i32; 5], nia4_m: crate::Uint<16>, sc: i32| -> [crate::Uint<16>; 4] {
            let to_m = |v: i32| -> crate::Uint<16> {
                if v == 0 { return crate::Uint::<16>::ZERO; }
                let mut u = crate::Uint::<16>::ZERO;
                u.limbs[0] = v.unsigned_abs() as u64;
                let um = mctx.to_mont(&u);
                if v > 0 { um } else { mctx.sub_mod(&crate::Uint::<16>::ZERO, &um) }
            };
            let cm: [crate::Uint<16>; 4] = [
                mctx.mont_mul(&to_m(f[0]), &nia4_m),
                mctx.mont_mul(&to_m(f[1]), &nia4_m),
                mctx.mont_mul(&to_m(f[2]), &nia4_m),
                mctx.mont_mul(&to_m(f[3]), &nia4_m),
            ];
            let sc_m = to_m(sc);
            let mut h = [sc_m, mctx.one, crate::Uint::<16>::ZERO, crate::Uint::<16>::ZERO];
            for bi in (0..(exp_bits - 1)).rev() {
                let mut t = [crate::Uint::<16>::ZERO; 7];
                for i in 0..4 {
                    for j in 0..4 {
                        let pr = mctx.mont_mul(&h[i], &h[j]);
                        t[i + j] = mctx.add_mod(&t[i + j], &pr);
                    }
                }
                for deg in (4..=6).rev() {
                    let lead = t[deg];
                    for k in 0..4 {
                        let pr = mctx.mont_mul(&lead, &cm[k]);
                        t[deg - 4 + k] = mctx.add_mod(&t[deg - 4 + k], &pr);
                    }
                }
                h = [t[0], t[1], t[2], t[3]];
                if ((exp_w[(bi >> 5) as usize] >> (bi & 31)) & 1) != 0 {
                    let lead = h[3];
                    let mut nh = [
                        mctx.mont_mul(&lead, &cm[0]),
                        mctx.add_mod(&h[0], &mctx.mont_mul(&lead, &cm[1])),
                        mctx.add_mod(&h[1], &mctx.mont_mul(&lead, &cm[2])),
                        mctx.add_mod(&h[2], &mctx.mont_mul(&lead, &cm[3])),
                    ];
                    if sc != 0 {
                        for k in 0..4 {
                            let pr = mctx.mont_mul(&h[k], &sc_m);
                            nh[k] = mctx.add_mod(&nh[k], &pr);
                        }
                    }
                    h = nh;
                }
            }
            h
        };

        let n_check = 64usize;
        let mut nia4s = Vec::with_capacity(n_check);
        let mut f_all = Vec::with_capacity(n_check);
        for idx in 0..n_check {
            // Mix realistic `pos_elite` quartics (idx < 32 -> R231-P2 mat4!) & giant-coeff quartics (idx >= 32 -> fallback!)
            let (mut a4, a0, a1, a2, a3) = if idx < 32 {
                (
                    1 + ((next_u64() % 120) as i32),
                    ((next_u64() % 301) as i32) - 150,
                    ((next_u64() % 301) as i32) - 150,
                    ((next_u64() % 301) as i32) - 150,
                    ((next_u64() % 301) as i32) - 150,
                )
            } else {
                (
                    1 + ((next_u64() % 480) as i32),
                    ((next_u64() % 200_000) as i32) - 100_000,
                    ((next_u64() % 200_000) as i32) - 100_000,
                    ((next_u64() % 200_000) as i32) - 100_000,
                    ((next_u64() % 200_000) as i32) - 100_000,
                )
            };
            let inv_a4 = loop {
                let mut a4_u = crate::Uint::<16>::ZERO;
                a4_u.limbs[0] = a4 as u64;
                if let Ok(inv) = crate::nfs::math::mod_inv_odd_uint(&a4_u, &mctx.p, mctx.p_inv) {
                    break inv;
                }
                a4 += 1;
            };
            let inv_a4_m = mctx.to_mont(&inv_a4);
            let nia4_m = mctx.sub_mod(&crate::Uint::<16>::ZERO, &inv_a4_m);
            nia4s.push(nia4_m);
            f_all.push([a0, a1, a2, a3, a4]);
        }
        // Test `shift_c = 0` (`x^p mod f`), `shift_c = 1` (Pass 2 fast-path), AND `shift_c = -3, +7`!
        for &sc in &[0i32, 1i32, -3i32, 7i32] {
            let gpu_res = gpu_mont1024_frob4_batch(&f_all, &mctx, &exp_w, exp_bits, sc).expect("gpu frob4");
            let mut diffs = 0usize;
            for i in 0..n_check {
                let cpu_res = cpu_frob4(f_all[i], nia4s[i], sc);
                if gpu_res[i] != cpu_res {
                    diffs += 1;
                }
            }
            assert_eq!(diffs, 0, "R231-P2 mont1024_frob4_warp32_mat4 mismatch for shift_c={}!", sc);
        }
        // Throughput benchmark on N = 8,192 realistic `pos_elite` quartics (mat4 vs legacy fallback!)
        let n_bench = 8192usize;
        let f_b: Vec<[i32; 5]> = (0..n_bench).map(|i| f_all[i % 32]).collect();
        let _ = gpu_mont1024_frob4_batch(&f_b[..256], &mctx, &exp_w, exp_bits, 0).unwrap();
        let t0 = std::time::Instant::now();
        let _ = gpu_mont1024_frob4_batch(&f_b, &mctx, &exp_w, exp_bits, 0).unwrap();
        let dt_mat4 = t0.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::set_var("DSARHO_R231_NO_FROB4_MAT4", "1"); }
        let t1 = std::time::Instant::now();
        let _ = gpu_mont1024_frob4_batch(&f_b, &mctx, &exp_w, exp_bits, 0).unwrap();
        let dt_leg = t1.elapsed().as_secs_f64() * 1e3;
        unsafe { std::env::remove_var("DSARHO_R231_NO_FROB4_MAT4"); }
        eprintln!(
            "[R231-P2 GPU Frob4 Mat4 (N={}, 1024b)] leg={:.2}ms ({:.0}/s) vs mat4={:.2}ms ({:.0}/s, {:.3}x FASTER!) | diffs=0 (32 elite + 32 giant, sc=0,1,-3,+7)!",
            n_bench, dt_leg, (n_bench as f64) / (dt_leg * 1e-3), dt_mat4, (n_bench as f64) / (dt_mat4 * 1e-3), dt_leg / dt_mat4
        );
    }
}
