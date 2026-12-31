//! Apple Silicon Metal GPU Wiedemann Linear Algebra Engine over F_q.
//!
//! Supports scalar Wiedemann, Block-4 Wiedemann, and Block-8 Wiedemann over F_q with:
//! - Separated `+1`, `-1`, packed `small_i8` (`±2..±127`, 4 bytes/entry, ZERO CIOS multiplies),
//!   and general Montgomery CSR buckets.
//! - 512-step single-command-buffer Krylov & Horner batching with zero CPU-GPU sync inside batches.

use std::ffi::c_void;

use crate::bigint::BigUint;
use crate::metal::rho_gpu::mont_inv32;
use crate::metal::{
    MetalBuffer, MetalContext, MetalLibrary, MetalPso, dsarho_mtl_run_block16_schur_fr_steps,
    dsarho_mtl_run_block16_schur_soa20_steps, dsarho_mtl_run_block16_schur_steps,
    dsarho_mtl_run_block16_sparse_lu_schur_steps, dsarho_mtl_run_block16_sparse_lu_soa20_bw,
    dsarho_mtl_run_block_horner_batch, dsarho_mtl_run_block_krylov_batch,
    dsarho_mtl_run_block_sparse_v_horner_batch, dsarho_mtl_run_block_tiled_horner_batch,
    dsarho_mtl_run_block_tiled_krylov_batch, dsarho_mtl_run_block_tiled_sparse_v_horner_batch,
    dsarho_mtl_run_krylov_batch, dsarho_mtl_run_polyeval_batch,
};
use crate::mont::{MontCtx, Uint};

const LINALG_MSL: &str = include_str!("linalg.metal");
const LA_TG_SIZE: u32 = 128;
const LA_BATCH_SIZE: usize = 512;

#[repr(C)]
#[derive(Clone, Copy)]
struct LinalgParams {
    q: [u32; 16],
    q_inv32: u32,
    n: u32,
    num_tg: u32,
    _pad: u32,
}

#[inline]
fn pack_uint_vec_l<const Q: usize>(src: &[Uint<Q>], l32: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(src.len() * l32);
    for v in src {
        for w in 0..l32 {
            let limb = v.limbs[w >> 1];
            out.push(if (w & 1) == 0 {
                limb as u32
            } else {
                (limb >> 32) as u32
            });
        }
    }
    out
}

#[inline]
fn pack_scaled_uint_vec_l<const Q: usize>(
    src: &[Uint<Q>],
    mont: &MontCtx<Q>,
    scale: &Uint<Q>,
    need_scale: bool,
    l32: usize,
) -> Vec<u32> {
    if !need_scale {
        return pack_uint_vec_l(src, l32);
    }
    let mut out = Vec::with_capacity(src.len() * l32);
    for v in src {
        let vs = mont.mont_mul(v, scale);
        for w in 0..l32 {
            let limb = vs.limbs[w >> 1];
            out.push(if (w & 1) == 0 {
                limb as u32
            } else {
                (limb >> 32) as u32
            });
        }
    }
    out
}

#[inline]
fn unpack_uint_vec_l<const Q: usize>(src: &[u32], count: usize, l32: usize) -> Vec<Uint<Q>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * l32;
        let mut limbs = [0u64; Q];
        for w in 0..l32 {
            let word = src[base + w] as u64;
            if (w & 1) == 0 {
                limbs[w >> 1] |= word;
            } else {
                limbs[w >> 1] |= word << 32;
            }
        }
        out.push(Uint { limbs });
    }
    out
}

#[inline]
fn pack_uint_vec_soa<const Q: usize>(src: &[Uint<Q>], n: usize, b_width: usize, l32: usize) -> Vec<u32> {
    let mut out = vec![0u32; n * b_width * l32];
    for r in 0..n {
        let row_src = r * b_width;
        let row_dst = r * l32 * b_width;
        for col in 0..b_width {
            let v = &src[row_src + col];
            for w in 0..l32 {
                let limb = v.limbs.get(w >> 1).copied().unwrap_or(0);
                let word = if (w & 1) == 0 {
                    limb as u32
                } else {
                    (limb >> 32) as u32
                };
                out[row_dst + w * b_width + col] = word;
            }
        }
    }
    out
}

#[inline]
fn unpack_uint_vec_soa<const Q: usize>(src: &[u32], n: usize, b_width: usize, l32: usize) -> Vec<Uint<Q>> {
    let mut out = Vec::with_capacity(n * b_width);
    for r in 0..n {
        let row_src = r * l32 * b_width;
        for col in 0..b_width {
            let mut limbs = [0u64; Q];
            for w in 0..l32 {
                let qi = w >> 1;
                if qi < Q {
                    let word = src[row_src + w * b_width + col] as u64;
                    if (w & 1) == 0 {
                        limbs[qi] |= word;
                    } else {
                        limbs[qi] |= word << 32;
                    }
                }
            }
            out.push(Uint { limbs });
        }
    }
    out
}

#[inline]
fn pack_uint_vec_r27<const Q: usize>(src: &[Uint<Q>]) -> Vec<u32> {
    let mut out = Vec::with_capacity(src.len() * 6);
    for v in src {
        let l0 = v.limbs.first().copied().unwrap_or(0);
        let l1 = v.limbs.get(1).copied().unwrap_or(0);
        let l2 = v.limbs.get(2).copied().unwrap_or(0);
        let u0 = l0 as u32;
        let u1 = (l0 >> 32) as u32;
        let u2 = l1 as u32;
        let u3 = (l1 >> 32) as u32;
        let u4 = l2 as u32;
        out.push(u0 & 0x07FF_FFFF);
        out.push(((u0 >> 27) | (u1 << 5)) & 0x07FF_FFFF);
        out.push(((u1 >> 22) | (u2 << 10)) & 0x07FF_FFFF);
        out.push(((u2 >> 17) | (u3 << 15)) & 0x07FF_FFFF);
        out.push(((u3 >> 12) | (u4 << 20)) & 0x07FF_FFFF);
        out.push(u4 >> 7);
    }
    out
}

#[inline]
fn unpack_uint_vec_r27<const Q: usize>(src: &[u32], count: usize) -> Vec<Uint<Q>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * 6;
        let r0 = src[base];
        let r1 = src[base + 1];
        let r2 = src[base + 2];
        let r3 = src[base + 3];
        let r4 = src[base + 4];
        let r5 = src[base + 5];
        let u0 = r0 | (r1 << 27);
        let u1 = (r1 >> 5) | (r2 << 22);
        let u2 = (r2 >> 10) | (r3 << 17);
        let u3 = (r3 >> 15) | (r4 << 12);
        let u4 = (r4 >> 20) | (r5 << 7);
        let mut limbs = [0u64; Q];
        if let Some(slot) = limbs.get_mut(0) {
            *slot = (u0 as u64) | ((u1 as u64) << 32);
        }
        if let Some(slot) = limbs.get_mut(1) {
            *slot = (u2 as u64) | ((u3 as u64) << 32);
        }
        if let Some(slot) = limbs.get_mut(2) {
            *slot = u4 as u64;
        }
        out.push(Uint { limbs });
    }
    out
}

enum ColBuf {
    U16(MetalBuffer<u16>),
    U32(MetalBuffer<u32>),
}

impl ColBuf {
    #[inline]
    fn raw(&self) -> *mut c_void {
        match self {
            ColBuf::U16(b) => b.raw(),
            ColBuf::U32(b) => b.raw(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MetalWiedemannMode {
    Scalar,
    Block4,
    Block8,
    Block16,
    Block32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MetalCsrMode {
    /// Pure 2-byte `u16` indices for all `±1` entries (automatic when `N <= 65,536`).
    U16,
    /// Hybrid `u16`-Hot (`col < 65,536`) + `u32`-Cold (`col >= 65,536`) CSR.
    HybridU16U32,
    /// 3-Tier `u8`-SuperHot (`col < 256`, 1B!) + `u16`-Warm (`256..65536`, 2B) + `u32`-Cold (`>= 65536`, 4B)!
    /// Cuts `N=200M, nnz=40B` 1024-bit CSR RAM from 160 GB -> ~94 GB (fits completely in 2x M1 Max 106 GB!).
    Tier3U8U16U32,
    /// 2D Vertical-Stripe SLC-Locked `u8/u16` Cache-Tiled CSR (ZERO `u32` column indices!):
    /// Partitions columns into stripes of width `S` (`65536` for `B=16`, `32768` for `B=32`) so
    /// BOTH `x_in[stripe]` (21 MB) and `x_out[row_tile]` (21 MB) lock inside M1 Max's 48 MB SLC!
    TiledStripe2D,
    /// Pure 4-byte `u32` indices for all `±1` entries (for direct A/B benchmarking).
    PureU32,
}

/// GPU-resident CSR representation of the square Wiedemann operator `A = D * C * M`.
pub struct MetalWiedemannCtx<const Q: usize> {
    ctx: MetalContext,
    lib: MetalLibrary,
    mont: MontCtx<Q>,
    l32: usize,
    use_radix27: bool,
    use_soa_vec: bool,
    use_horner_align32: bool,
    csr_mode: MetalCsrMode,
    csr_index_bytes: usize,
    hot8_pm1_nnz: usize,
    hot_pm1_nnz: usize,
    total_pm1_nnz: usize,
    need_r_scale: bool,
    scale_r_gpu: Uint<Q>,
    pso_spmv_dot: Option<MetalPso>,
    pso_reduce: Option<MetalPso>,
    pso_polyeval: Option<MetalPso>,
    pso_block4_krylov: Option<MetalPso>,
    pso_block8_krylov: Option<MetalPso>,
    pso_block16_krylov: Option<MetalPso>,
    pso_block32_krylov: Option<MetalPso>,
    pso_tiled_interior: Option<MetalPso>,
    pso_horner_zero: Option<MetalPso>,
    pso_horner_vadd: Option<MetalPso>,
    pso_horner_b1_spmv: Option<MetalPso>,
    pso_horner_tiled_spmv: Option<MetalPso>,
    pso_horner_tiled_int: Option<MetalPso>,
    buf_params: MetalBuffer<LinalgParams>,
    buf_pos1_off: MetalBuffer<u32>,
    buf_pos1_col: ColBuf,
    buf_neg1_off: MetalBuffer<u32>,
    buf_neg1_col: ColBuf,
    buf_pos1_cold_off: Option<MetalBuffer<u32>>,
    buf_pos1_cold_col: Option<MetalBuffer<u32>>,
    buf_neg1_cold_off: Option<MetalBuffer<u32>>,
    buf_neg1_cold_col: Option<MetalBuffer<u32>>,
    buf_pos1_hot8_off: Option<MetalBuffer<u32>>,
    buf_pos1_hot8_col: Option<MetalBuffer<u8>>,
    buf_neg1_hot8_off: Option<MetalBuffer<u32>>,
    buf_neg1_hot8_col: Option<MetalBuffer<u8>>,
    buf_small_off: MetalBuffer<u32>,
    buf_small_ent: MetalBuffer<u32>,
    buf_oth_off: MetalBuffer<u32>,
    buf_oth_col: MetalBuffer<u32>,
    buf_oth_val: MetalBuffer<u32>,
    buf_diag: MetalBuffer<u32>,
    n: usize,
    num_tg: usize,
    stripe_w: usize,
    num_stripes: usize,
    row_tile_h: usize,
    snake_order: bool,
    /// Per-stripe sorted active row lists (for hyper-sparse DCSR active-row tiling in `TiledStripe2D`).
    dcsr_stripe_rows: Vec<Vec<u32>>,
    dcsr_stripe_bases: Vec<u32>,
}

impl<const Q: usize> MetalWiedemannCtx<Q> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mode: MetalWiedemannMode,
        mont: &MontCtx<Q>,
        q_big: &BigUint,
        n: usize,
        pos1: &[Vec<usize>],
        neg1: &[Vec<usize>],
        small: &[Vec<(usize, i8)>],
        other: &[Vec<(usize, Uint<Q>)>],
        diag: &[Uint<Q>],
    ) -> Result<Self, String> {
        let csr_mode = if n <= 65_536 {
            MetalCsrMode::U16
        } else if std::env::var("DSARHO_PURE_U32_CSR").ok().as_deref() == Some("1") {
            MetalCsrMode::PureU32
        } else {
            MetalCsrMode::HybridU16U32
        };
        Self::new_with_csr_mode(mode, csr_mode, mont, q_big, n, pos1, neg1, small, other, diag)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_csr_mode(
        mode: MetalWiedemannMode,
        csr_mode_req: MetalCsrMode,
        mont: &MontCtx<Q>,
        q_big: &BigUint,
        n: usize,
        pos1: &[Vec<usize>],
        neg1: &[Vec<usize>],
        small: &[Vec<(usize, i8)>],
        other: &[Vec<(usize, Uint<Q>)>],
        diag: &[Uint<Q>],
    ) -> Result<Self, String> {
        let disable_soa = std::env::var("DSARHO_NO_SOA_VEC").ok().as_deref() == Some("1");
        let env_soa_r27 = std::env::var("DSARHO_SOA_R27").ok().as_deref() == Some("1");
        Self::new_with_csr_mode_soa(
            mode,
            csr_mode_req,
            !disable_soa || env_soa_r27,
            env_soa_r27,
            mont,
            q_big,
            n,
            pos1,
            neg1,
            small,
            other,
            diag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_csr_mode_soa(
        mode: MetalWiedemannMode,
        csr_mode_req: MetalCsrMode,
        soa_vec_req: bool,
        soa_r27_req: bool,
        mont: &MontCtx<Q>,
        q_big: &BigUint,
        n: usize,
        pos1: &[Vec<usize>],
        neg1: &[Vec<usize>],
        small: &[Vec<(usize, i8)>],
        other: &[Vec<(usize, Uint<Q>)>],
        diag: &[Uint<Q>],
    ) -> Result<Self, String> {
        let l32 = ((q_big.bit_len() + 31) / 32).clamp(1, 2 * Q);
        if l32 > 16 {
            return Err(format!("unsupported Metal Fq limb width L32={}", l32));
        }
        let csr_mode = if n <= 65_536 && matches!(csr_mode_req, MetalCsrMode::HybridU16U32 | MetalCsrMode::Tier3U8U16U32 | MetalCsrMode::TiledStripe2D) {
            MetalCsrMode::U16
        } else if n > 65_536 && csr_mode_req == MetalCsrMode::U16 {
            MetalCsrMode::Tier3U8U16U32
        } else if csr_mode_req == MetalCsrMode::TiledStripe2D
            && !matches!(mode, MetalWiedemannMode::Block16 | MetalWiedemannMode::Block32)
        {
            MetalCsrMode::Tier3U8U16U32
        } else {
            csr_mode_req
        };
        let default_stripe_w = if mode == MetalWiedemannMode::Block32 { 32_768 } else { 65_536 };
        let stripe_w = std::env::var("DSARHO_STRIPE_W")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|w| w.clamp(1024, 65_536))
            .unwrap_or(default_stripe_w);
        let num_stripes = (n + stripe_w - 1) / stripe_w;
        let row_tile_h = stripe_w.min(n);
        let snake_order = true;
        let need_r_scale = l32 != 2 * Q;
        let scale_r_gpu = Uint::<Q>::from_biguint(&BigUint::pow2_mod(32 * l32, q_big));
        let scale_oth_gpu = Uint::<Q>::from_biguint(&BigUint::pow2_mod(32 * (l32 - 1), q_big));
        let scale_diag_gpu = Uint::<Q>::from_biguint(&BigUint::pow2_mod(32 * (l32 + 1), q_big));

        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let mode_define = match mode {
            MetalWiedemannMode::Scalar => "#define LINALG_MODE_SCALAR 1",
            MetalWiedemannMode::Block4 => "#define LINALG_MODE_BLOCK4 1",
            MetalWiedemannMode::Block8 => "#define LINALG_MODE_BLOCK8 1",
            MetalWiedemannMode::Block16 => "#define LINALG_MODE_BLOCK16 1",
            MetalWiedemannMode::Block32 => "#define LINALG_MODE_BLOCK32 1",
        };
        let col_define = match csr_mode {
            MetalCsrMode::U16 => "#define LINALG_U16_COLS 1",
            MetalCsrMode::HybridU16U32 => "#define LINALG_U16_COLS 1\n#define LINALG_HYBRID_COLS 1",
            MetalCsrMode::Tier3U8U16U32 => {
                "#define LINALG_U16_COLS 1\n#define LINALG_HYBRID_COLS 1\n#define LINALG_TIER3_COLS 1"
            }
            MetalCsrMode::TiledStripe2D => {
                "#define LINALG_U16_COLS 1\n#define LINALG_TILED_STRIPE2D 1"
            }
            MetalCsrMode::PureU32 => "",
        };
        // Radix-2^27 carry-free 6-limb SpMV wins strongly (+15%..+27%) on ALU/carry-bound
        // small block widths (B=4, B=8), while B=16/B=32 are SLC/DRAM-bandwidth-bound and
        // strictly prefer compact 5-limb (20B/elem) + signed single-REDC!
        let use_radix27 = l32 == 5
            && Q >= 3
            && matches!(mode, MetalWiedemannMode::Block4 | MetalWiedemannMode::Block8)
            && std::env::var("DSARHO_NO_RADIX27").ok().as_deref() != Some("1");
        let use_soa_vec = !use_radix27
            && l32 == 5
            && matches!(mode, MetalWiedemannMode::Block16 | MetalWiedemannMode::Block32)
            && csr_mode == MetalCsrMode::TiledStripe2D
            && (soa_vec_req || soa_r27_req);
        let use_soa_r27 = use_soa_vec && soa_r27_req;
        let r27_define = if use_radix27 {
            "#define LINALG_RADIX27 1"
        } else if use_soa_r27 {
            "#define LINALG_SOA_VEC 1\n#define LINALG_SOA_R27 1"
        } else if use_soa_vec {
            "#define LINALG_SOA_VEC 1"
        } else {
            ""
        };
        let use_horner_align32 = l32 == 5
            && csr_mode == MetalCsrMode::TiledStripe2D
            && std::env::var("DSARHO_HORNER_ALIGN32").ok().as_deref() != Some("0");
        let h_align_define = if use_horner_align32 {
            "#define HORNER_ALIGN32 1"
        } else {
            ""
        };
        let specialized_src = format!(
            "#define LINALG_L {}\n{}\n{}\n{}\n{}\n{}",
            l32, mode_define, col_define, r27_define, h_align_define, LINALG_MSL
        );
        let lib = ctx.compile_lib(&specialized_src)?;
        let (
            pso_spmv_dot,
            pso_reduce,
            pso_polyeval,
            pso_block4_krylov,
            pso_block8_krylov,
            pso_block16_krylov,
            pso_block32_krylov,
        ) = match mode {
            MetalWiedemannMode::Scalar => (
                Some(ctx.new_pso(&lib, &format!("spmv_dot_{}", l32))?),
                Some(ctx.new_pso(&lib, &format!("dot_reduce_{}", l32))?),
                Some(ctx.new_pso(&lib, &format!("polyeval_step_{}", l32))?),
                None,
                None,
                None,
                None,
            ),
            MetalWiedemannMode::Block4 => (
                None,
                None,
                None,
                Some(ctx.new_pso(&lib, "block4_spmv_sample")?),
                None,
                None,
                None,
            ),
            MetalWiedemannMode::Block8 => (
                None,
                None,
                None,
                None,
                Some(ctx.new_pso(&lib, "block8_spmv_sample")?),
                None,
                None,
            ),
            MetalWiedemannMode::Block16 => (
                None,
                None,
                None,
                None,
                None,
                Some(ctx.new_pso(
                    &lib,
                    if csr_mode == MetalCsrMode::TiledStripe2D {
                        "block16_tiled_stripe_step"
                    } else {
                        "block16_spmv_sample"
                    },
                )?),
                None,
            ),
            MetalWiedemannMode::Block32 => (
                None,
                None,
                None,
                None,
                None,
                None,
                Some(ctx.new_pso(
                    &lib,
                    if csr_mode == MetalCsrMode::TiledStripe2D {
                        "block32_tiled_stripe_step"
                    } else {
                        "block32_spmv_sample"
                    },
                )?),
            ),
        };
        let pso_tiled_interior = if csr_mode == MetalCsrMode::TiledStripe2D {
            match mode {
                MetalWiedemannMode::Block16 => Some(ctx.new_pso(&lib, "block16_tiled_interior_step")?),
                MetalWiedemannMode::Block32 => Some(ctx.new_pso(&lib, "block32_tiled_interior_step")?),
                _ => None,
            }
        } else {
            None
        };
        let (pso_horner_zero, pso_horner_vadd, pso_horner_b1_spmv, pso_horner_tiled_spmv, pso_horner_tiled_int) =
            if mode == MetalWiedemannMode::Scalar {
                (None, None, None, None, None)
            } else if csr_mode == MetalCsrMode::TiledStripe2D {
                (
                    Some(ctx.new_pso(&lib, "horner_zero_w")?),
                    Some(ctx.new_pso(&lib, "horner_sparse_v_add")?),
                    None,
                    Some(ctx.new_pso(&lib, "horner_tiled_kstripe_step")?),
                    Some(ctx.new_pso(&lib, "horner_tiled_kstripe_interior")?),
                )
            } else {
                (
                    None,
                    None,
                    Some(ctx.new_pso(&lib, "horner_b1_spmv_step")?),
                    None,
                    None,
                )
            };

        // Flatten separated CSR arrays (`u16`, `hybrid u16/u32`, `3-tier u8/u16/u32`, or `pure u32`!)
        let mut pos1_off = Vec::with_capacity(n + 1);
        pos1_off.push(0u32);
        let mut neg1_off = Vec::with_capacity(n + 1);
        neg1_off.push(0u32);
        let hot8_pm1_nnz;
        let hot_pm1_nnz;
        let total_pm1_nnz;
        let csr_index_bytes;
        let mut dcsr_stripe_rows: Vec<Vec<u32>> = Vec::new();
        let mut dcsr_stripe_bases: Vec<u32> = Vec::new();

        let (
            buf_pos1_col,
            buf_neg1_col,
            buf_pos1_cold_off,
            buf_pos1_cold_col,
            buf_neg1_cold_off,
            buf_neg1_cold_col,
            buf_pos1_hot8_off,
            buf_pos1_hot8_col,
            buf_neg1_hot8_off,
            buf_neg1_hot8_col,
        ) = match csr_mode {
            MetalCsrMode::U16 => {
                let mut pcols = Vec::new();
                for row in pos1 {
                    for &c in row {
                        pcols.push(c as u16);
                    }
                    pos1_off.push(pcols.len() as u32);
                }
                let mut ncols = Vec::new();
                for row in neg1 {
                    for &c in row {
                        ncols.push(c as u16);
                    }
                    neg1_off.push(ncols.len() as u32);
                }
                total_pm1_nnz = pcols.len() + ncols.len();
                hot8_pm1_nnz = 0;
                hot_pm1_nnz = total_pm1_nnz;
                csr_index_bytes = total_pm1_nnz * 2 + (pos1_off.len() + neg1_off.len()) * 4;
                if pcols.is_empty() {
                    pcols.push(0);
                }
                if ncols.is_empty() {
                    ncols.push(0);
                }
                (
                    ColBuf::U16(ctx.alloc_shared_from_slice(&pcols).ok_or("alloc pos1_col u16 failed")?),
                    ColBuf::U16(ctx.alloc_shared_from_slice(&ncols).ok_or("alloc neg1_col u16 failed")?),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }
            MetalCsrMode::HybridU16U32 => {
                let mut p_hot = Vec::new();
                let mut p_cold = Vec::new();
                let mut p_cold_off = Vec::with_capacity(n + 1);
                p_cold_off.push(0u32);
                for row in pos1 {
                    for &c in row {
                        if c < 65_536 {
                            p_hot.push(c as u16);
                        } else {
                            p_cold.push(c as u32);
                        }
                    }
                    pos1_off.push(p_hot.len() as u32);
                    p_cold_off.push(p_cold.len() as u32);
                }
                let mut n_hot = Vec::new();
                let mut n_cold = Vec::new();
                let mut n_cold_off = Vec::with_capacity(n + 1);
                n_cold_off.push(0u32);
                for row in neg1 {
                    for &c in row {
                        if c < 65_536 {
                            n_hot.push(c as u16);
                        } else {
                            n_cold.push(c as u32);
                        }
                    }
                    neg1_off.push(n_hot.len() as u32);
                    n_cold_off.push(n_cold.len() as u32);
                }
                hot8_pm1_nnz = 0;
                hot_pm1_nnz = p_hot.len() + n_hot.len();
                let cold_nnz = p_cold.len() + n_cold.len();
                total_pm1_nnz = hot_pm1_nnz + cold_nnz;
                csr_index_bytes = hot_pm1_nnz * 2
                    + cold_nnz * 4
                    + (pos1_off.len() + neg1_off.len() + p_cold_off.len() + n_cold_off.len()) * 4;
                if p_hot.is_empty() {
                    p_hot.push(0);
                }
                if n_hot.is_empty() {
                    n_hot.push(0);
                }
                if p_cold.is_empty() {
                    p_cold.push(0);
                }
                if n_cold.is_empty() {
                    n_cold.push(0);
                }
                (
                    ColBuf::U16(ctx.alloc_shared_from_slice(&p_hot).ok_or("alloc pos1_hot u16 failed")?),
                    ColBuf::U16(ctx.alloc_shared_from_slice(&n_hot).ok_or("alloc neg1_hot u16 failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_cold_off).ok_or("alloc pos1_cold_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_cold).ok_or("alloc pos1_cold_col failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_cold_off).ok_or("alloc neg1_cold_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_cold).ok_or("alloc neg1_cold_col failed")?),
                    None,
                    None,
                    None,
                    None,
                )
            }
            MetalCsrMode::Tier3U8U16U32 => {
                let mut p_h8 = Vec::new();
                let mut p_h8_off = Vec::with_capacity(n + 1);
                p_h8_off.push(0u32);
                let mut p_hot = Vec::new();
                let mut p_cold = Vec::new();
                let mut p_cold_off = Vec::with_capacity(n + 1);
                p_cold_off.push(0u32);
                for row in pos1 {
                    for &c in row {
                        if c < 256 {
                            p_h8.push(c as u8);
                        } else if c < 65_536 {
                            p_hot.push(c as u16);
                        } else {
                            p_cold.push(c as u32);
                        }
                    }
                    p_h8_off.push(p_h8.len() as u32);
                    pos1_off.push(p_hot.len() as u32);
                    p_cold_off.push(p_cold.len() as u32);
                }
                let mut n_h8 = Vec::new();
                let mut n_h8_off = Vec::with_capacity(n + 1);
                n_h8_off.push(0u32);
                let mut n_hot = Vec::new();
                let mut n_cold = Vec::new();
                let mut n_cold_off = Vec::with_capacity(n + 1);
                n_cold_off.push(0u32);
                for row in neg1 {
                    for &c in row {
                        if c < 256 {
                            n_h8.push(c as u8);
                        } else if c < 65_536 {
                            n_hot.push(c as u16);
                        } else {
                            n_cold.push(c as u32);
                        }
                    }
                    n_h8_off.push(n_h8.len() as u32);
                    neg1_off.push(n_hot.len() as u32);
                    n_cold_off.push(n_cold.len() as u32);
                }
                hot8_pm1_nnz = p_h8.len() + n_h8.len();
                let warm16_nnz = p_hot.len() + n_hot.len();
                let cold_nnz = p_cold.len() + n_cold.len();
                hot_pm1_nnz = hot8_pm1_nnz + warm16_nnz;
                total_pm1_nnz = hot_pm1_nnz + cold_nnz;
                csr_index_bytes = hot8_pm1_nnz
                    + warm16_nnz * 2
                    + cold_nnz * 4
                    + (pos1_off.len()
                        + neg1_off.len()
                        + p_cold_off.len()
                        + n_cold_off.len()
                        + p_h8_off.len()
                        + n_h8_off.len())
                        * 4;
                if p_h8.is_empty() {
                    p_h8.push(0);
                }
                if n_h8.is_empty() {
                    n_h8.push(0);
                }
                if p_hot.is_empty() {
                    p_hot.push(0);
                }
                if n_hot.is_empty() {
                    n_hot.push(0);
                }
                if p_cold.is_empty() {
                    p_cold.push(0);
                }
                if n_cold.is_empty() {
                    n_cold.push(0);
                }
                (
                    ColBuf::U16(ctx.alloc_shared_from_slice(&p_hot).ok_or("alloc pos1_hot u16 failed")?),
                    ColBuf::U16(ctx.alloc_shared_from_slice(&n_hot).ok_or("alloc neg1_hot u16 failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_cold_off).ok_or("alloc pos1_cold_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_cold).ok_or("alloc pos1_cold_col failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_cold_off).ok_or("alloc neg1_cold_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_cold).ok_or("alloc neg1_cold_col failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_h8_off).ok_or("alloc pos1_h8_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_h8).ok_or("alloc pos1_h8_col failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_h8_off).ok_or("alloc neg1_h8_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_h8).ok_or("alloc neg1_h8_col failed")?),
                )
            }
            MetalCsrMode::TiledStripe2D => {
                // Single-pass bucketing into `u8` super-hot (< 256) + `num_stripes` pure-`u16` stripes!
                let mut p_h8 = Vec::new();
                let mut p_h8_off = Vec::with_capacity(n + 1);
                p_h8_off.push(0u32);
                let mut p_s_cols: Vec<Vec<u16>> = (0..num_stripes).map(|_| Vec::new()).collect();
                let mut p_s_offs: Vec<Vec<u32>> = (0..num_stripes)
                    .map(|_| {
                        let mut v = Vec::with_capacity(n + 1);
                        v.push(0u32);
                        v
                    })
                    .collect();
                for row in pos1 {
                    let h8_start = p_h8.len();
                    for &c in row {
                        if c < 256 {
                            p_h8.push(c as u8);
                        } else {
                            let s = c / stripe_w;
                            p_s_cols[s].push((c - s * stripe_w) as u16);
                        }
                    }
                    p_h8[h8_start..].sort_unstable();
                    p_h8_off.push(p_h8.len() as u32);
                    for s in 0..num_stripes {
                        p_s_offs[s].push(p_s_cols[s].len() as u32);
                    }
                }
                let mut n_h8 = Vec::new();
                let mut n_h8_off = Vec::with_capacity(n + 1);
                n_h8_off.push(0u32);
                let mut n_s_cols: Vec<Vec<u16>> = (0..num_stripes).map(|_| Vec::new()).collect();
                let mut n_s_offs: Vec<Vec<u32>> = (0..num_stripes)
                    .map(|_| {
                        let mut v = Vec::with_capacity(n + 1);
                        v.push(0u32);
                        v
                    })
                    .collect();
                for row in neg1 {
                    let h8_start = n_h8.len();
                    for &c in row {
                        if c < 256 {
                            n_h8.push(c as u8);
                        } else {
                            let s = c / stripe_w;
                            n_s_cols[s].push((c - s * stripe_w) as u16);
                        }
                    }
                    n_h8[h8_start..].sort_unstable();
                    n_h8_off.push(n_h8.len() as u32);
                    for s in 0..num_stripes {
                        n_s_offs[s].push(n_s_cols[s].len() as u32);
                    }
                }

                // Flatten all `num_stripes` into ONE contiguous `pos1_off` / `pos1_col` (u16!) buffer pair!
                pos1_off.clear();
                pos1_off.reserve(num_stripes * (n + 1));
                let mut p_flat = Vec::new();
                for s in 0..num_stripes {
                    let base = p_flat.len() as u32;
                    for &off in &p_s_offs[s] {
                        pos1_off.push(base + off);
                    }
                    p_flat.extend_from_slice(&p_s_cols[s]);
                }
                neg1_off.clear();
                neg1_off.reserve(num_stripes * (n + 1));
                let mut n_flat = Vec::new();
                for s in 0..num_stripes {
                    let base = n_flat.len() as u32;
                    for &off in &n_s_offs[s] {
                        neg1_off.push(base + off);
                    }
                    n_flat.extend_from_slice(&n_s_cols[s]);
                }

                hot8_pm1_nnz = p_h8.len() + n_h8.len();
                let stripe_u16_nnz = p_flat.len() + n_flat.len();
                hot_pm1_nnz = hot8_pm1_nnz + p_s_cols[0].len() + n_s_cols[0].len();
                total_pm1_nnz = hot8_pm1_nnz + stripe_u16_nnz;
                csr_index_bytes = hot8_pm1_nnz
                    + stripe_u16_nnz * 2
                    + (pos1_off.len() + neg1_off.len() + p_h8_off.len() + n_h8_off.len()) * 4;
                if p_h8.is_empty() {
                    p_h8.push(0);
                }
                if n_h8.is_empty() {
                    n_h8.push(0);
                }
                if p_flat.is_empty() {
                    p_flat.push(0);
                }
                if n_flat.is_empty() {
                    n_flat.push(0);
                }
                // Build DCSR sorted active-row lists per stripe (skips empty `(row, stripe)` slots!)
                let mut dcsr_flat: Vec<u32> = Vec::new();
                dcsr_stripe_rows = Vec::with_capacity(num_stripes);
                dcsr_stripe_bases = Vec::with_capacity(num_stripes);
                for s in 0..num_stripes {
                    dcsr_stripe_bases.push(dcsr_flat.len() as u32);
                    let mut rows_s = Vec::new();
                    let po = &p_s_offs[s];
                    let no = &n_s_offs[s];
                    for r in 0..n {
                        if po[r] < po[r + 1] || no[r] < no[r + 1] {
                            rows_s.push(r as u32);
                        }
                    }
                    dcsr_flat.extend_from_slice(&rows_s);
                    dcsr_stripe_rows.push(rows_s);
                }
                if dcsr_flat.is_empty() {
                    dcsr_flat.push(0);
                }
                let buf_dcsr = ctx
                    .alloc_shared_from_slice(&dcsr_flat)
                    .ok_or("alloc tiled dcsr_active_rows failed")?;
                (
                    ColBuf::U16(ctx.alloc_shared_from_slice(&p_flat).ok_or("alloc tiled pos1_col u16 failed")?),
                    ColBuf::U16(ctx.alloc_shared_from_slice(&n_flat).ok_or("alloc tiled neg1_col u16 failed")?),
                    Some(buf_dcsr),
                    None,
                    None,
                    None,
                    Some(ctx.alloc_shared_from_slice(&p_h8_off).ok_or("alloc tiled pos1_h8_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&p_h8).ok_or("alloc tiled pos1_h8_col failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_h8_off).ok_or("alloc tiled neg1_h8_off failed")?),
                    Some(ctx.alloc_shared_from_slice(&n_h8).ok_or("alloc tiled neg1_h8_col failed")?),
                )
            }
            MetalCsrMode::PureU32 => {
                let mut pcols = Vec::new();
                for row in pos1 {
                    for &c in row {
                        pcols.push(c as u32);
                    }
                    pos1_off.push(pcols.len() as u32);
                }
                let mut ncols = Vec::new();
                for row in neg1 {
                    for &c in row {
                        ncols.push(c as u32);
                    }
                    neg1_off.push(ncols.len() as u32);
                }
                total_pm1_nnz = pcols.len() + ncols.len();
                hot8_pm1_nnz = 0;
                hot_pm1_nnz = 0;
                csr_index_bytes = total_pm1_nnz * 4 + (pos1_off.len() + neg1_off.len()) * 4;
                if pcols.is_empty() {
                    pcols.push(0);
                }
                if ncols.is_empty() {
                    ncols.push(0);
                }
                (
                    ColBuf::U32(ctx.alloc_shared_from_slice(&pcols).ok_or("alloc pos1_col u32 failed")?),
                    ColBuf::U32(ctx.alloc_shared_from_slice(&ncols).ok_or("alloc neg1_col u32 failed")?),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }
        };

        let mut small_off = Vec::with_capacity(n + 1);
        let mut small_ent = Vec::new();
        small_off.push(0u32);
        for row in small {
            for &(c, sv) in row {
                debug_assert!(c < (1 << 24));
                let packed = ((c as u32) << 8) | ((sv as u8) as u32);
                small_ent.push(packed);
            }
            small_off.push(small_ent.len() as u32);
        }
        if small_ent.is_empty() {
            small_ent.push(0);
        }

        // Pre-scale `other` values by `2^{-32} * R_gpu mod q` to match lazy REDC1 scaling!
        let mut oth_off = Vec::with_capacity(n + 1);
        let mut oth_col = Vec::new();
        let mut oth_val = Vec::new();
        oth_off.push(0u32);
        for row in other {
            for (c, v) in row {
                oth_col.push(*c as u32);
                let vs = mont.mont_mul(v, &scale_oth_gpu);
                for w in 0..l32 {
                    let limb = vs.limbs[w >> 1];
                    oth_val.push(if (w & 1) == 0 {
                        limb as u32
                    } else {
                        (limb >> 32) as u32
                    });
                }
            }
            oth_off.push(oth_col.len() as u32);
        }
        if oth_col.is_empty() {
            oth_col.push(0);
            oth_val.resize(l32, 0);
        }

        // Pre-scale `diag` by `2^{+32} * R_gpu mod q` to cancel REDC1's `2^{-32}` identically!
        let diag_flat = pack_scaled_uint_vec_l(diag, mont, &scale_diag_gpu, true, l32);

        let mut q32 = [0u32; 16];
        for i in 0..Q {
            q32[2 * i] = mont.p.limbs[i] as u32;
            q32[2 * i + 1] = (mont.p.limbs[i] >> 32) as u32;
        }
        let num_tg = (n + (LA_TG_SIZE as usize) - 1) / (LA_TG_SIZE as usize);
        let params = LinalgParams {
            q: q32,
            q_inv32: mont_inv32(q32[0]),
            n: n as u32,
            num_tg: num_tg as u32,
            _pad: 0,
        };

        let buf_params = ctx.alloc_shared_from_slice(&[params]).ok_or("alloc params failed")?;
        let buf_pos1_off = ctx.alloc_shared_from_slice(&pos1_off).ok_or("alloc pos1_off failed")?;
        let buf_neg1_off = ctx.alloc_shared_from_slice(&neg1_off).ok_or("alloc neg1_off failed")?;
        let buf_small_off = ctx.alloc_shared_from_slice(&small_off).ok_or("alloc small_off failed")?;
        let buf_small_ent = ctx.alloc_shared_from_slice(&small_ent).ok_or("alloc small_ent failed")?;
        let buf_oth_off = ctx.alloc_shared_from_slice(&oth_off).ok_or("alloc oth_off failed")?;
        let buf_oth_col = ctx.alloc_shared_from_slice(&oth_col).ok_or("alloc oth_col failed")?;
        let buf_oth_val = ctx.alloc_shared_from_slice(&oth_val).ok_or("alloc oth_val failed")?;
        let buf_diag = ctx.alloc_shared_from_slice(&diag_flat).ok_or("alloc diag failed")?;

        Ok(Self {
            ctx,
            lib,
            mont: mont.clone(),
            l32,
            use_radix27,
            use_soa_vec,
            use_horner_align32,
            csr_mode,
            csr_index_bytes,
            hot8_pm1_nnz,
            hot_pm1_nnz,
            total_pm1_nnz,
            need_r_scale,
            scale_r_gpu,
            pso_spmv_dot,
            pso_reduce,
            pso_polyeval,
            pso_block4_krylov,
            pso_block8_krylov,
            pso_block16_krylov,
            pso_block32_krylov,
            pso_tiled_interior,
            pso_horner_zero,
            pso_horner_vadd,
            pso_horner_b1_spmv,
            pso_horner_tiled_spmv,
            pso_horner_tiled_int,
            buf_params,
            buf_pos1_off,
            buf_pos1_col,
            buf_neg1_off,
            buf_neg1_col,
            buf_pos1_cold_off,
            buf_pos1_cold_col,
            buf_neg1_cold_off,
            buf_neg1_cold_col,
            buf_pos1_hot8_off,
            buf_pos1_hot8_col,
            buf_neg1_hot8_off,
            buf_neg1_hot8_col,
            buf_small_off,
            buf_small_ent,
            buf_oth_off,
            buf_oth_col,
            buf_oth_val,
            buf_diag,
            n,
            num_tg,
            stripe_w,
            num_stripes,
            row_tile_h,
            snake_order,
            dcsr_stripe_rows,
            dcsr_stripe_bases,
        })
    }

    /// Compute `(tile_dcsr_start, tile_dcsr_count)` slices for `(rt, stripe)` from sorted per-stripe active rows.
    fn build_dcsr_tile_slices(&self) -> (Vec<u32>, Vec<u32>) {
        let r_tile = self.row_tile_h.clamp(1, self.n);
        let num_rt = (self.n + r_tile - 1) / r_tile;
        let mut starts = vec![0u32; num_rt * self.num_stripes];
        let mut counts = vec![0u32; num_rt * self.num_stripes];
        for s in 0..self.num_stripes {
            let rows = &self.dcsr_stripe_rows[s];
            let base = self.dcsr_stripe_bases[s];
            for rt in 0..num_rt {
                let r0 = (rt * r_tile) as u32;
                let r1 = ((rt + 1) * r_tile).min(self.n) as u32;
                let lo = rows.partition_point(|&r| r < r0);
                let hi = rows.partition_point(|&r| r < r1);
                starts[rt * self.num_stripes + s] = base + lo as u32;
                counts[rt * self.num_stripes + s] = (hi - lo) as u32;
            }
        }
        (starts, counts)
    }

    /// Configure the 2D row-tile height and snake-order stripe traversal for `TiledStripe2D` mode.
    pub fn set_tiled_schedule(&mut self, row_tile_h: usize, snake_order: bool) {
        self.row_tile_h = row_tile_h.clamp(1, self.n);
        self.snake_order = snake_order;
    }

    pub fn limb_width_u32(&self) -> usize {
        self.l32
    }

    pub fn uses_u16_cols(&self) -> bool {
        self.csr_mode == MetalCsrMode::U16
    }

    pub fn csr_mode(&self) -> MetalCsrMode {
        self.csr_mode
    }

    pub fn csr_mode_label(&self) -> &'static str {
        match self.csr_mode {
            MetalCsrMode::U16 => "u16-CSR",
            MetalCsrMode::HybridU16U32 => "hybrid-u16/u32-CSR",
            MetalCsrMode::Tier3U8U16U32 => "3tier-u8/u16/u32-CSR",
            MetalCsrMode::TiledStripe2D => "2d-stripe-u8/u16-CSR",
            MetalCsrMode::PureU32 => "u32-CSR",
        }
    }

    pub fn csr_index_bytes(&self) -> usize {
        self.csr_index_bytes
    }

    pub fn hot8_pm1_fraction(&self) -> f64 {
        if self.total_pm1_nnz == 0 {
            0.0
        } else {
            self.hot8_pm1_nnz as f64 / self.total_pm1_nnz as f64
        }
    }

    pub fn hot_pm1_fraction(&self) -> f64 {
        if self.total_pm1_nnz == 0 {
            0.0
        } else {
            self.hot_pm1_nnz as f64 / self.total_pm1_nnz as f64
        }
    }

    #[inline]
    fn csr_bufs(&self) -> [*mut c_void; 18] {
        [
            self.buf_pos1_off.raw(),
            self.buf_pos1_col.raw(),
            self.buf_neg1_off.raw(),
            self.buf_neg1_col.raw(),
            self.buf_small_off.raw(),
            self.buf_small_ent.raw(),
            self.buf_oth_off.raw(),
            self.buf_oth_col.raw(),
            self.buf_oth_val.raw(),
            self.buf_diag.raw(),
            self.buf_pos1_cold_off.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_pos1_cold_col.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_neg1_cold_off.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_neg1_cold_col.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_pos1_hot8_off.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_pos1_hot8_col.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_neg1_hot8_off.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            self.buf_neg1_hot8_col.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
        ]
    }

    /// Compute the full Krylov sequence `seq[k] = u . (A^k w0)` for `k = 0..seq_len` on GPU!
    pub fn run_krylov(&self, u: &[Uint<Q>], w0: &[Uint<Q>], seq_len: usize) -> Result<Vec<Uint<Q>>, String> {
        let pso_spmv_dot = self.pso_spmv_dot.as_ref().ok_or("scalar spmv_dot PSO not compiled")?;
        let pso_reduce = self.pso_reduce.as_ref().ok_or("scalar dot_reduce PSO not compiled")?;
        let l32 = self.l32;
        let u_flat = pack_scaled_uint_vec_l(u, &self.mont, &self.scale_r_gpu, self.need_r_scale, l32);
        let w0_flat = pack_uint_vec_l(w0, l32);

        let buf_u = self.ctx.alloc_shared_from_slice(&u_flat).ok_or("alloc u failed")?;
        let buf_x0 = self.ctx.alloc_shared_from_slice(&w0_flat).ok_or("alloc x0 failed")?;
        let buf_x1 = self.ctx.alloc_shared::<u32>(self.n * l32).ok_or("alloc x1 failed")?;
        let buf_partial = self
            .ctx
            .alloc_shared::<u32>(LA_BATCH_SIZE * self.num_tg.max(1) * l32)
            .ok_or("alloc partial failed")?;
        let buf_seq = self
            .ctx
            .alloc_shared::<u32>(seq_len * l32)
            .ok_or("alloc seq failed")?;

        let csr_bufs = self.csr_bufs();
        let batch_size = LA_BATCH_SIZE;
        let mut step = 0usize;
        while step < seq_len {
            let count = (seq_len - step).min(batch_size);
            let ok = unsafe {
                dsarho_mtl_run_krylov_batch(
                    self.ctx.raw,
                    pso_spmv_dot.raw,
                    pso_reduce.raw,
                    self.buf_params.raw(),
                    csr_bufs.as_ptr(),
                    buf_u.raw(),
                    buf_x0.raw(),
                    buf_x1.raw(),
                    buf_partial.raw(),
                    buf_seq.raw(),
                    self.n as u32,
                    step as u32,
                    count as u32,
                    seq_len as u32,
                    LA_TG_SIZE,
                )
            };
            if ok == 0 {
                return Err("Metal Krylov command buffer failed".to_string());
            }
            step += count;
        }

        Ok(unpack_uint_vec_l::<Q>(buf_seq.as_slice(), seq_len, l32))
    }

    /// Evaluate `z = sum_{k=0}^{g_coeffs.len()-1} g_coeffs[k] * (A^k w0)` on GPU!
    pub fn run_poly_eval(&self, w0: &[Uint<Q>], g_coeffs: &[Uint<Q>]) -> Result<Vec<Uint<Q>>, String> {
        let pso_polyeval = self.pso_polyeval.as_ref().ok_or("scalar polyeval PSO not compiled")?;
        let l32 = self.l32;
        let w0_flat = pack_uint_vec_l(w0, l32);
        let g_flat = pack_scaled_uint_vec_l(
            g_coeffs,
            &self.mont,
            &self.scale_r_gpu,
            self.need_r_scale,
            l32,
        );

        let buf_g = self.ctx.alloc_shared_from_slice(&g_flat).ok_or("alloc g failed")?;
        let mut buf_z = self.ctx.alloc_shared::<u32>(self.n * l32).ok_or("alloc z failed")?;
        buf_z.as_mut_slice().fill(0);
        let buf_x0 = self.ctx.alloc_shared_from_slice(&w0_flat).ok_or("alloc x0 failed")?;
        let buf_x1 = self.ctx.alloc_shared::<u32>(self.n * l32).ok_or("alloc x1 failed")?;

        let csr_bufs = self.csr_bufs();
        let total_steps = g_coeffs.len();
        let batch_size = LA_BATCH_SIZE;
        let mut step = 0usize;
        while step < total_steps {
            let count = (total_steps - step).min(batch_size);
            let ok = unsafe {
                dsarho_mtl_run_polyeval_batch(
                    self.ctx.raw,
                    pso_polyeval.raw,
                    self.buf_params.raw(),
                    csr_bufs.as_ptr(),
                    buf_g.raw(),
                    buf_z.raw(),
                    buf_x0.raw(),
                    buf_x1.raw(),
                    self.n as u32,
                    step as u32,
                    count as u32,
                    total_steps as u32,
                    LA_TG_SIZE,
                )
            };
            if ok == 0 {
                return Err("Metal PolyEval command buffer failed".to_string());
            }
            step += count;
        }

        Ok(unpack_uint_vec_l::<Q>(buf_z.as_slice(), self.n, l32))
    }

    /// Run Block Wiedemann (`B = 4`) Krylov sequence `S_k = U^T A^{k+1} V` (`4 x 4`) on GPU!
    pub fn run_block4_krylov(
        &self,
        u_rows: &[u32; 4 * 32],
        u_vals: &[Uint<Q>; 4 * 32],
        v_mat: &[Uint<Q>], // N * 4 elements (row-major: r*4 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 4]; 4]>, String> {
        let pso = self.pso_block4_krylov.as_ref().ok_or("block4 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            4,
            4,
            false,
            u_rows,
            u_vals,
            v_mat,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 4]; 4];
            for a in 0..4 {
                for b in 0..4 {
                    mat[a][b] = flat[k * 16 + a * 4 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Run Sharded Zero-Sync 2-Machine Block-8 Krylov Half (`8 x 4` samples):
    /// computes `S_k^{(shard)} = U_8^T A^{k+1} V_shard` (`8 x 4`) on GPU using `B = 4` SpMV!
    pub fn run_block4_krylov_u8(
        &self,
        u_rows: &[u32; 8 * 32],
        u_vals: &[Uint<Q>; 8 * 32],
        v_mat_4: &[Uint<Q>], // N * 4 elements (row-major: r*4 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 4]; 8]>, String> {
        let pso = self.pso_block4_krylov.as_ref().ok_or("block4 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            4,
            8,
            false,
            u_rows,
            u_vals,
            v_mat_4,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 4]; 8];
            for a in 0..8 {
                for b in 0..4 {
                    mat[a][b] = flat[k * 32 + a * 4 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Run Block Wiedemann (`B = 8`) Krylov sequence `S_k = U^T A^{k+1} V` (`8 x 8`) on GPU!
    pub fn run_block8_krylov(
        &self,
        u_rows: &[u32; 8 * 32],
        u_vals: &[Uint<Q>; 8 * 32],
        v_mat: &[Uint<Q>], // N * 8 elements (row-major: r*8 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 8]; 8]>, String> {
        let pso = self.pso_block8_krylov.as_ref().ok_or("block8 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            8,
            8,
            false,
            u_rows,
            u_vals,
            v_mat,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 8]; 8];
            for a in 0..8 {
                for b in 0..8 {
                    mat[a][b] = flat[k * 64 + a * 8 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Run Sharded Zero-Sync 2-Machine Block-16 Krylov Half (`16 x 8` samples):
    /// computes `S_k^{(shard)} = U_{16}^T A^{k+1} V_shard` (`16 x 8`) on GPU using `B = 8` SpMV
    /// (all 128 entries sampled in 1 threadgroup via `block8_spmv_sample` with `sample_u_rows = 16`!).
    pub fn run_block8_krylov_u16(
        &self,
        u_rows: &[u32; 16 * 32],
        u_vals: &[Uint<Q>; 16 * 32],
        v_mat_8: &[Uint<Q>], // N * 8 elements (row-major: r*8 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 8]; 16]>, String> {
        let pso = self.pso_block8_krylov.as_ref().ok_or("block8 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            8,
            16,
            false,
            u_rows,
            u_vals,
            v_mat_8,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 8]; 16];
            for a in 0..16 {
                for b in 0..8 {
                    mat[a][b] = flat[k * 128 + a * 8 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Run Block Wiedemann (`B = 16`, 16x CSR amortization!) Krylov sequence
    /// `S_k = U^T A^{k+1} V` (`16 x 16`) on Metal GPU!
    pub fn run_block16_krylov(
        &self,
        u_rows: &[u32; 16 * 32],
        u_vals: &[Uint<Q>; 16 * 32],
        v_mat: &[Uint<Q>], // N * 16 elements (row-major: r*16 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 16]; 16]>, String> {
        let pso = self.pso_block16_krylov.as_ref().ok_or("block16 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            16,
            16,
            false,
            u_rows,
            u_vals,
            v_mat,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 16]; 16];
            for a in 0..16 {
                for b in 0..16 {
                    mat[a][b] = flat[k * 256 + a * 16 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Evaluate `w = sum_{d=0}^L A^{L - d} (V * f_seq[d])` via Horner's rule (`B = 16`) on GPU!
    pub fn run_block16_horner(
        &self,
        v_mat: &[Uint<Q>],
        f_seq: &[[Uint<Q>; 16]],
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = self.ctx.new_pso(
            &self.lib,
            if self.csr_mode == MetalCsrMode::TiledStripe2D {
                "block16_tiled_horner_step"
            } else {
                "block16_horner_step"
            },
        )?;
        let l32 = self.l32;
        let mut f_flat = Vec::with_capacity(f_seq.len() * 16 * l32);
        for coeff in f_seq {
            for v in coeff {
                let vs = if self.need_r_scale {
                    self.mont.mont_mul(v, &self.scale_r_gpu)
                } else {
                    *v
                };
                for w in 0..l32 {
                    let limb = vs.limbs[w >> 1];
                    f_flat.push(if (w & 1) == 0 {
                        limb as u32
                    } else {
                        (limb >> 32) as u32
                    });
                }
            }
        }
        self.run_block_horner_raw(&pso, v_mat, &f_flat, f_seq.len())
    }

    /// Run Full-Warp Zero-Divergence Block Wiedemann (`B = 32`, 32x CSR amortization, 128B coalesced!)
    /// Krylov sequence `S_k = U^T A^{k+1} V` (`32 x 32`) on Metal GPU!
    pub fn run_block32_krylov(
        &self,
        u_rows: &[u32; 32 * 32],
        u_vals: &[Uint<Q>; 32 * 32],
        v_mat: &[Uint<Q>], // N * 32 elements (row-major: r*32 + b)
        seq_len: usize,
    ) -> Result<Vec<[[Uint<Q>; 32]; 32]>, String> {
        let pso = self.pso_block32_krylov.as_ref().ok_or("block32 krylov PSO not compiled")?;
        let flat = self.run_block_krylov_raw(
            pso,
            32,
            32,
            false,
            u_rows,
            u_vals,
            v_mat,
            seq_len,
        )?;
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<Q>::ZERO; 32]; 32];
            for a in 0..32 {
                for b in 0..32 {
                    mat[a][b] = flat[k * 1024 + a * 32 + b];
                }
            }
            seq.push(mat);
        }
        Ok(seq)
    }

    /// Run Coppersmith Asymmetric `(M x B)` Block Wiedemann Krylov sequence
    /// `S_k = U_M^T A^{k+1} V_B` (`M >= B`, arbitrary `m_rows` sampled with ZERO extra SpMVs!)
    /// returning flat row-major `Vec<Uint<Q>>` of length `seq_len * m_rows * b_width`
    /// indexed as `(k * m_rows + a) * b_width + b`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_krylov_asym(
        &self,
        b_width: usize,
        m_rows: usize,
        u_rows: &[u32],       // m_rows * 32
        u_vals: &[Uint<Q>],   // m_rows * 32
        v_mat: &[Uint<Q>],    // N * b_width
        seq_len: usize,
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = match b_width {
            4 => self.pso_block4_krylov.as_ref().ok_or("block4 krylov PSO not compiled")?,
            8 => self.pso_block8_krylov.as_ref().ok_or("block8 krylov PSO not compiled")?,
            16 => self.pso_block16_krylov.as_ref().ok_or("block16 krylov PSO not compiled")?,
            32 => self.pso_block32_krylov.as_ref().ok_or("block32 krylov PSO not compiled")?,
            _ => return Err(format!("unsupported asymmetric block width {}", b_width)),
        };
        debug_assert_eq!(u_rows.len(), m_rows * 32);
        debug_assert_eq!(u_vals.len(), m_rows * 32);
        debug_assert_eq!(v_mat.len(), self.n * b_width);
        self.run_block_krylov_raw(pso, b_width, m_rows, false, u_rows, u_vals, v_mat, seq_len)
    }

    /// Round 7 Zero-CIOS Sparse-±1 `U^T` Asymmetric `(M x B)` Block Wiedemann Krylov sequence!
    /// Each row `a in 0..m_rows` of `U^T` computes `+x[r0] + x[r1] - x[r2] - x[r3] mod q`
    /// across `ceil(M * B / 128)` parallel threadgroups with ZERO `fq_mul_cios_reg` and ZERO `u_vals`,
    /// preserving ~100% of symmetric SpMV throughput even at `M = 256` and `M = 512`!
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_krylov_asym_pm1(
        &self,
        b_width: usize,
        m_rows: usize,
        u_rows_pm1: &[u32],   // m_rows * 4: [r0(+), r1(+), r2(-), r3(-)] per row
        v_mat: &[Uint<Q>],    // N * b_width
        seq_len: usize,
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = match b_width {
            4 => self.pso_block4_krylov.as_ref().ok_or("block4 krylov PSO not compiled")?,
            8 => self.pso_block8_krylov.as_ref().ok_or("block8 krylov PSO not compiled")?,
            16 => self.pso_block16_krylov.as_ref().ok_or("block16 krylov PSO not compiled")?,
            32 => self.pso_block32_krylov.as_ref().ok_or("block32 krylov PSO not compiled")?,
            _ => return Err(format!("unsupported asymmetric block width {}", b_width)),
        };
        debug_assert_eq!(u_rows_pm1.len(), m_rows * 4);
        debug_assert_eq!(v_mat.len(), self.n * b_width);
        self.run_block_krylov_raw(pso, b_width, m_rows, true, u_rows_pm1, &[], v_mat, seq_len)
    }

    /// Evaluate `w = sum_{d=0}^L A^{L - d} (V * f_seq[d])` via Horner's rule (`B = 32`) on GPU!
    pub fn run_block32_horner(
        &self,
        v_mat: &[Uint<Q>],
        f_seq: &[[Uint<Q>; 32]],
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = self.ctx.new_pso(
            &self.lib,
            if self.csr_mode == MetalCsrMode::TiledStripe2D {
                "block32_tiled_horner_step"
            } else {
                "block32_horner_step"
            },
        )?;
        let l32 = self.l32;
        let mut f_flat = Vec::with_capacity(f_seq.len() * 32 * l32);
        for coeff in f_seq {
            for v in coeff {
                let vs = if self.need_r_scale {
                    self.mont.mont_mul(v, &self.scale_r_gpu)
                } else {
                    *v
                };
                for w in 0..l32 {
                    let limb = vs.limbs[w >> 1];
                    f_flat.push(if (w & 1) == 0 {
                        limb as u32
                    } else {
                        (limb >> 32) as u32
                    });
                }
            }
        }
        self.run_block_horner_raw(&pso, v_mat, &f_flat, f_seq.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block_krylov_raw(
        &self,
        pso: &MetalPso,
        b_width: usize,
        sample_u_rows: usize,
        pm1_u: bool,
        u_rows: &[u32],
        u_vals: &[Uint<Q>],
        v_mat: &[Uint<Q>],
        seq_len: usize,
    ) -> Result<Vec<Uint<Q>>, String> {
        let l32 = self.l32;
        let x_stride = if self.use_radix27 { 6 } else { l32 };
        let v_flat = if self.use_radix27 {
            pack_uint_vec_r27(v_mat)
        } else if self.use_soa_vec {
            pack_uint_vec_soa(v_mat, self.n, b_width, l32)
        } else {
            pack_uint_vec_l(v_mat, l32)
        };
        let sample_elems = sample_u_rows * b_width;
        let sample_u_flag = if pm1_u {
            (sample_u_rows as u32) | 0x8000_0000u32
        } else {
            sample_u_rows as u32
        };

        let buf_ur = self.ctx.alloc_shared_from_slice(u_rows).ok_or("alloc u_rows")?;
        let buf_uv = if pm1_u {
            self.ctx.alloc_shared_from_slice(&[0u32]).ok_or("alloc dummy u_vals")?
        } else {
            let uv_flat = pack_scaled_uint_vec_l(
                u_vals,
                &self.mont,
                &self.scale_r_gpu,
                self.need_r_scale,
                l32,
            );
            self.ctx.alloc_shared_from_slice(&uv_flat).ok_or("alloc u_vals")?
        };
        let buf_x0 = self.ctx.alloc_shared_from_slice(&v_flat).ok_or("alloc x0")?;
        let buf_x1 = self.ctx.alloc_shared::<u32>(self.n * b_width * x_stride).ok_or("alloc x1")?;
        let buf_seq = self
            .ctx
            .alloc_shared::<u32>(seq_len * sample_elems * l32)
            .ok_or("alloc block seq")?;

        let csr_bufs = self.csr_bufs();

        if self.csr_mode == MetalCsrMode::TiledStripe2D {
            let disable_dcsr = std::env::var("DSARHO_NO_DCSR").ok().as_deref() == Some("1");
            let (dcsr_starts, dcsr_counts) = if !disable_dcsr && !self.dcsr_stripe_rows.is_empty() {
                self.build_dcsr_tile_slices()
            } else {
                (Vec::new(), Vec::new())
            };
            let dcsr_s_ptr = if dcsr_starts.is_empty() { std::ptr::null() } else { dcsr_starts.as_ptr() };
            let dcsr_c_ptr = if dcsr_counts.is_empty() { std::ptr::null() } else { dcsr_counts.as_ptr() };
            let pso_int_ptr = self.pso_tiled_interior.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
            let ok_pre = unsafe {
                dsarho_mtl_run_block_tiled_krylov_batch(
                    self.ctx.raw,
                    pso.raw,
                    pso_int_ptr,
                    self.buf_params.raw(),
                    csr_bufs.as_ptr(),
                    buf_ur.raw(),
                    buf_uv.raw(),
                    buf_x0.raw(),
                    buf_x1.raw(),
                    buf_seq.raw(),
                    self.n as u32,
                    b_width as u32,
                    sample_u_flag,
                    self.stripe_w as u32,
                    self.num_stripes as u32,
                    self.row_tile_h as u32,
                    if self.snake_order { 1 } else { 0 },
                    dcsr_s_ptr,
                    dcsr_c_ptr,
                    0xFFFF_FFFF,
                    1,
                    2,
                    LA_TG_SIZE,
                )
            };
            if ok_pre == 0 {
                return Err(format!("Metal Tiled Block-{} pre-shift failed", b_width));
            }
            let batch_size = 64usize;
            let mut step = 0usize;
            while step < seq_len {
                let count = (seq_len - step).min(batch_size);
                let ok = unsafe {
                    dsarho_mtl_run_block_tiled_krylov_batch(
                        self.ctx.raw,
                        pso.raw,
                        pso_int_ptr,
                        self.buf_params.raw(),
                        csr_bufs.as_ptr(),
                        buf_ur.raw(),
                        buf_uv.raw(),
                        buf_x1.raw(),
                        buf_x0.raw(),
                        buf_seq.raw(),
                        self.n as u32,
                        b_width as u32,
                        sample_u_flag,
                        self.stripe_w as u32,
                        self.num_stripes as u32,
                        self.row_tile_h as u32,
                        if self.snake_order { 1 } else { 0 },
                        dcsr_s_ptr,
                        dcsr_c_ptr,
                        step as u32,
                        count as u32,
                        seq_len as u32,
                        LA_TG_SIZE,
                    )
                };
                if ok == 0 {
                    return Err(format!("Metal Tiled Block-{} Krylov batch failed", b_width));
                }
                step += count;
            }
            return Ok(unpack_uint_vec_l::<Q>(
                buf_seq.as_slice(),
                seq_len * sample_elems,
                l32,
            ));
        }

        // Step -1: Pre-shift X_0 = A * V (reads buf_x0 = V, writes buf_x1 = A * V!)
        let ok_pre = unsafe {
            dsarho_mtl_run_block_krylov_batch(
                self.ctx.raw,
                pso.raw,
                self.buf_params.raw(),
                csr_bufs.as_ptr(),
                buf_ur.raw(),
                buf_uv.raw(),
                buf_x0.raw(),
                buf_x1.raw(),
                buf_seq.raw(),
                self.n as u32,
                b_width as u32,
                sample_u_flag,
                0xFFFF_FFFF,
                1,
                2,
                LA_TG_SIZE,
            )
        };
        if ok_pre == 0 {
            return Err(format!("Metal Block-{} pre-shift failed", b_width));
        }

        // Now buf_x1 holds X_0 = A * V! Swap roles and run k = 0..seq_len!
        let batch_size = LA_BATCH_SIZE;
        let mut step = 0usize;
        while step < seq_len {
            let count = (seq_len - step).min(batch_size);
            let ok = unsafe {
                dsarho_mtl_run_block_krylov_batch(
                    self.ctx.raw,
                    pso.raw,
                    self.buf_params.raw(),
                    csr_bufs.as_ptr(),
                    buf_ur.raw(),
                    buf_uv.raw(),
                    buf_x1.raw(),
                    buf_x0.raw(),
                    buf_seq.raw(),
                    self.n as u32,
                    b_width as u32,
                    sample_u_flag,
                    step as u32,
                    count as u32,
                    seq_len as u32,
                    LA_TG_SIZE,
                )
            };
            if ok == 0 {
                return Err(format!("Metal Block-{} Krylov batch failed", b_width));
            }
            step += count;
        }

        Ok(unpack_uint_vec_l::<Q>(buf_seq.as_slice(), seq_len * sample_elems, l32))
    }

    /// Evaluate `w = sum_{d=0}^L A^{L - d} (V * f_seq[d])` via Horner's rule (`B = 4`) on GPU!
    pub fn run_block4_horner(
        &self,
        v_mat: &[Uint<Q>],
        f_seq: &[[Uint<Q>; 4]],
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = self.ctx.new_pso(&self.lib, "block4_horner_step")?;
        let l32 = self.l32;
        let mut f_flat = Vec::with_capacity(f_seq.len() * 4 * l32);
        for coeff in f_seq {
            for v in coeff {
                let vs = if self.need_r_scale {
                    self.mont.mont_mul(v, &self.scale_r_gpu)
                } else {
                    *v
                };
                for w in 0..l32 {
                    let limb = vs.limbs[w >> 1];
                    f_flat.push(if (w & 1) == 0 {
                        limb as u32
                    } else {
                        (limb >> 32) as u32
                    });
                }
            }
        }
        self.run_block_horner_raw(&pso, v_mat, &f_flat, f_seq.len())
    }

    /// Evaluate `w = sum_{d=0}^L A^{L - d} (V * f_seq[d])` via Horner's rule (`B = 8`) on GPU!
    pub fn run_block8_horner(
        &self,
        v_mat: &[Uint<Q>],
        f_seq: &[[Uint<Q>; 8]],
    ) -> Result<Vec<Uint<Q>>, String> {
        let pso = self.ctx.new_pso(&self.lib, "block8_horner_step")?;
        let l32 = self.l32;
        let mut f_flat = Vec::with_capacity(f_seq.len() * 8 * l32);
        for coeff in f_seq {
            for v in coeff {
                let vs = if self.need_r_scale {
                    self.mont.mont_mul(v, &self.scale_r_gpu)
                } else {
                    *v
                };
                for w in 0..l32 {
                    let limb = vs.limbs[w >> 1];
                    f_flat.push(if (w & 1) == 0 {
                        limb as u32
                    } else {
                        (limb >> 32) as u32
                    });
                }
            }
        }
        self.run_block_horner_raw(&pso, v_mat, &f_flat, f_seq.len())
    }

    fn run_block_horner_raw(
        &self,
        pso: &MetalPso,
        v_mat: &[Uint<Q>],
        f_flat: &[u32],
        total: usize,
    ) -> Result<Vec<Uint<Q>>, String> {
        if total == 0 {
            return Ok(vec![Uint::<Q>::ZERO; self.n]);
        }
        let l32 = self.l32;
        let x_stride = if self.use_radix27 { 6 } else { l32 };
        let v_flat = pack_uint_vec_l(v_mat, l32);

        let buf_v = self.ctx.alloc_shared_from_slice(&v_flat).ok_or("alloc v")?;
        let buf_f = self.ctx.alloc_shared_from_slice(f_flat).ok_or("alloc f")?;
        let buf_w0 = self.ctx.alloc_shared::<u32>(self.n * x_stride).ok_or("alloc w0")?;
        let buf_w1 = self.ctx.alloc_shared::<u32>(self.n * x_stride).ok_or("alloc w1")?;

        let csr_bufs = self.csr_bufs();
        let disable_dcsr = std::env::var("DSARHO_NO_DCSR").ok().as_deref() == Some("1");
        let (dcsr_starts, dcsr_counts) = if self.csr_mode == MetalCsrMode::TiledStripe2D
            && !disable_dcsr
            && !self.dcsr_stripe_rows.is_empty()
        {
            self.build_dcsr_tile_slices()
        } else {
            (Vec::new(), Vec::new())
        };
        let dcsr_s_ptr = if dcsr_starts.is_empty() { std::ptr::null() } else { dcsr_starts.as_ptr() };
        let dcsr_c_ptr = if dcsr_counts.is_empty() { std::ptr::null() } else { dcsr_counts.as_ptr() };
        let batch_size = if self.csr_mode == MetalCsrMode::TiledStripe2D {
            (LA_BATCH_SIZE / self.num_stripes.max(1)).max(4)
        } else {
            LA_BATCH_SIZE
        };
        let mut d = 0usize;
        while d < total {
            let count = (total - d).min(batch_size);
            let ok = if self.csr_mode == MetalCsrMode::TiledStripe2D {
                unsafe {
                    dsarho_mtl_run_block_tiled_horner_batch(
                        self.ctx.raw,
                        pso.raw,
                        self.buf_params.raw(),
                        csr_bufs.as_ptr(),
                        buf_v.raw(),
                        buf_f.raw(),
                        buf_w0.raw(),
                        buf_w1.raw(),
                        self.n as u32,
                        self.stripe_w as u32,
                        self.num_stripes as u32,
                        self.row_tile_h as u32,
                        if self.snake_order { 1 } else { 0 },
                        dcsr_s_ptr,
                        dcsr_c_ptr,
                        d as u32,
                        count as u32,
                        LA_TG_SIZE,
                    )
                }
            } else {
                unsafe {
                    dsarho_mtl_run_block_horner_batch(
                        self.ctx.raw,
                        pso.raw,
                        self.buf_params.raw(),
                        csr_bufs.as_ptr(),
                        buf_v.raw(),
                        buf_f.raw(),
                        buf_w0.raw(),
                        buf_w1.raw(),
                        self.n as u32,
                        d as u32,
                        count as u32,
                        LA_TG_SIZE,
                    )
                }
            };
            if ok == 0 {
                return Err("Metal Block Horner batch failed".to_string());
            }
            d += count;
        }

        let out_buf = if ((total - 1) & 1) == 0 { &buf_w0 } else { &buf_w1 };
        if self.use_radix27 {
            Ok(unpack_uint_vec_r27::<Q>(out_buf.as_slice(), self.n))
        } else {
            Ok(unpack_uint_vec_l::<Q>(out_buf.as_slice(), self.n, l32))
        }
    }

    /// Round 7 Ultra-Sparse-V + Multi-Stripe Fused (up to 8x) Zero-CIOS Lean B=1 Horner Evaluation!
    /// Evaluates `w = sum_{d=0}^{L} A^{L - d} (V * f_seq[d])` where `V` has `k_per_col` distinct
    /// unit entries (`mont.one`) per column in `v_rows[b * k_per_col .. (b+1) * k_per_col]`.
    /// Eliminates 100% of dense `v_mat` DRAM reads (64 GB @ 200M) and `B * N` CIOS multiplies!
    pub fn run_block_horner_sparse_v(
        &self,
        b_width: usize,
        v_rows: &[u32],
        k_per_col: usize,
        f_seq_flat: &[Uint<Q>], // total * b_width elements
    ) -> Result<Vec<Uint<Q>>, String> {
        let total = f_seq_flat.len() / b_width.max(1);
        if total == 0 {
            return Ok(vec![Uint::<Q>::ZERO; self.n]);
        }
        debug_assert_eq!(v_rows.len(), b_width * k_per_col);
        let l32 = self.l32;
        // NOTE: Since V entries are unit `1` (pure addition `w[r] += f_d[b] mod q`, ZERO CIOS!),
        // `f_seq_flat` stays in exact CPU-Montgomery form (NO `scale_r_gpu` adjustment!).
        let f_flat = pack_uint_vec_l(f_seq_flat, l32);
        let buf_f = self.ctx.alloc_shared_from_slice(&f_flat).ok_or("alloc f_flat")?;
        let csr_bufs = self.csr_bufs();

        if self.csr_mode == MetalCsrMode::TiledStripe2D {
            // Compact 5-limb (20B/elem) beats Radix-2^27 (24B/elem) on random-gather B=1 Horner (N33: 12.45 vs 12.22 Gnnz/s!)
            let pso_spmv = self.pso_horner_tiled_spmv.as_ref().ok_or("tiled horner spmv PSO missing")?;
            let pso_int = self.pso_horner_tiled_int.as_ref();
            let pso_zero = self.pso_horner_zero.as_ref().ok_or("horner zero PSO missing")?;
            let pso_vadd = self.pso_horner_vadd.as_ref().ok_or("horner vadd PSO missing")?;
            let buf_vr = self.ctx.alloc_shared_from_slice(v_rows).ok_or("alloc v_rows")?;
            let w_stride = if self.use_horner_align32 { 8usize } else { l32 };
            let buf_w0 = self.ctx.alloc_shared::<u32>(self.n * w_stride).ok_or("alloc w0")?;
            let buf_w1 = self.ctx.alloc_shared::<u32>(self.n * w_stride).ok_or("alloc w1")?;
            let disable_dcsr = std::env::var("DSARHO_NO_DCSR").ok().as_deref() == Some("1");
            let (dcsr_starts, dcsr_counts) = if !disable_dcsr && !self.dcsr_stripe_rows.is_empty() {
                self.build_dcsr_tile_slices()
            } else {
                (Vec::new(), Vec::new())
            };
            let dcsr_s_ptr = if dcsr_starts.is_empty() { std::ptr::null() } else { dcsr_starts.as_ptr() };
            let dcsr_c_ptr = if dcsr_counts.is_empty() { std::ptr::null() } else { dcsr_counts.as_ptr() };
            let pso_int_ptr = pso_int.map_or(std::ptr::null_mut(), |p| p.raw);
            let batch_size = 64usize;
            let mut d = 0usize;
            while d < total {
                let count = (total - d).min(batch_size);
                let ok = unsafe {
                    dsarho_mtl_run_block_tiled_sparse_v_horner_batch(
                        self.ctx.raw,
                        pso_spmv.raw,
                        pso_int_ptr,
                        pso_zero.raw,
                        pso_vadd.raw,
                        self.buf_params.raw(),
                        csr_bufs.as_ptr(),
                        buf_vr.raw(),
                        buf_f.raw(),
                        buf_w0.raw(),
                        buf_w1.raw(),
                        self.n as u32,
                        w_stride as u32,
                        b_width as u32,
                        k_per_col as u32,
                        self.stripe_w as u32,
                        self.num_stripes as u32,
                        self.row_tile_h as u32,
                        if self.snake_order { 1 } else { 0 },
                        dcsr_s_ptr,
                        dcsr_c_ptr,
                        d as u32,
                        count as u32,
                        LA_TG_SIZE,
                    )
                };
                if ok == 0 {
                    return Err("Metal Tiled Sparse-V Horner batch failed".to_string());
                }
                d += count;
            }
            let out_buf = if ((total - 1) & 1) == 0 { &buf_w0 } else { &buf_w1 };
            if w_stride == l32 {
                return Ok(unpack_uint_vec_l::<Q>(out_buf.as_slice(), self.n, l32));
            }
            let raw = out_buf.as_slice();
            let mut out = Vec::with_capacity(self.n);
            for r in 0..self.n {
                let base = r * w_stride;
                let mut limbs = [0u64; Q];
                for j in 0..l32 {
                    let word = j >> 1;
                    if word < Q {
                        let v = raw[base + j] as u64;
                        if (j & 1) == 0 {
                            limbs[word] |= v;
                        } else {
                            limbs[word] |= v << 32;
                        }
                    }
                }
                out.push(Uint { limbs });
            }
            return Ok(out);
        }

        // Untiled single-dispatch fused Sparse-V B=1 Horner (1 PSO, 1 dispatch/step, 1B/row L1 map!)
        let pso_spmv = self.pso_horner_b1_spmv.as_ref().ok_or("untiled horner spmv PSO missing")?;
        let mut v_col_of_row = vec![0xFFu8; self.n];
        for b in 0..b_width {
            let base = b * k_per_col;
            for t in 0..k_per_col {
                v_col_of_row[v_rows[base + t] as usize] = b as u8;
            }
        }
        let buf_vc = self.ctx.alloc_shared_from_slice(&v_col_of_row).ok_or("alloc v_col_of_row")?;
        let w_stride = if self.use_radix27 { 6 } else { l32 };
        let buf_w0 = self.ctx.alloc_shared::<u32>(self.n * w_stride).ok_or("alloc w0")?;
        let buf_w1 = self.ctx.alloc_shared::<u32>(self.n * w_stride).ok_or("alloc w1")?;
        let mut d = 0usize;
        while d < total {
            let count = (total - d).min(LA_BATCH_SIZE);
            let ok = unsafe {
                dsarho_mtl_run_block_sparse_v_horner_batch(
                    self.ctx.raw,
                    pso_spmv.raw,
                    self.buf_params.raw(),
                    csr_bufs.as_ptr(),
                    buf_vc.raw(),
                    buf_f.raw(),
                    buf_w0.raw(),
                    buf_w1.raw(),
                    self.n as u32,
                    b_width as u32,
                    d as u32,
                    count as u32,
                    LA_TG_SIZE,
                )
            };
            if ok == 0 {
                return Err("Metal Untiled Sparse-V Horner batch failed".to_string());
            }
            d += count;
        }
        let out_buf = if ((total - 1) & 1) == 0 { &buf_w0 } else { &buf_w1 };
        if self.use_radix27 {
            Ok(unpack_uint_vec_r27::<Q>(out_buf.as_slice(), self.n))
        } else {
            Ok(unpack_uint_vec_l::<Q>(out_buf.as_slice(), self.n, l32))
        }
    }
}

// =========================================================================
// Track #1: Metal GPU Block-16 Implicit Schur-Complement Wavefront Engine!
// Runs `S * v = A11 * v - A12 * (L22^{-1} * (A21 * v)) mod q` (160-bit `L=5`,
// Radix-2^27 carry-free 6-limb vectors) inside ONE single MTLCommandBuffer!
// =========================================================================

struct SchurSubCsr {
    pos1_off: MetalBuffer<u32>,
    pos1_col: MetalBuffer<u32>,
    neg1_off: MetalBuffer<u32>,
    neg1_col: MetalBuffer<u32>,
    oth_off: MetalBuffer<u32>,
    oth_col: MetalBuffer<u32>,
    oth_val: MetalBuffer<u32>,
}

impl SchurSubCsr {
    fn from_sparse_rows(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        q: &BigUint,
    ) -> Result<Self, String> {
        let m = rows.len();
        let q_minus_1 = q.sub(&BigUint::one());
        // R = 2^160 mod q for Montgomery-encoded general `oth_val` coefficients
        let r_big = BigUint::one().shl(160).div_rem(q).1;

        let mut p_off = Vec::with_capacity(m + 1);
        let mut p_col = Vec::new();
        let mut n_off = Vec::with_capacity(m + 1);
        let mut n_col = Vec::new();
        let mut o_off = Vec::with_capacity(m + 1);
        let mut o_col = Vec::new();
        let mut o_val = Vec::new();

        p_off.push(0u32);
        n_off.push(0u32);
        o_off.push(0u32);
        for row in rows {
            for &(c, ref coeff) in row {
                if coeff.is_zero() {
                    continue;
                }
                if coeff.is_one() {
                    p_col.push(c as u32);
                } else if coeff == &q_minus_1 {
                    n_col.push(c as u32);
                } else {
                    o_col.push(c as u32);
                    let cm = coeff.mod_mul(&r_big, q);
                    for w in 0..5usize {
                        let limb = cm.limbs().get(w >> 1).copied().unwrap_or(0);
                        let v32 = if (w & 1) == 0 {
                            limb as u32
                        } else {
                            (limb >> 32) as u32
                        };
                        o_val.push(v32);
                    }
                }
            }
            p_off.push(p_col.len() as u32);
            n_off.push(n_col.len() as u32);
            o_off.push(o_col.len() as u32);
        }
        if p_col.is_empty() { p_col.push(0); }
        if n_col.is_empty() { n_col.push(0); }
        if o_col.is_empty() { o_col.push(0); }
        if o_val.is_empty() { o_val.extend_from_slice(&[0u32; 5]); }

        Ok(Self {
            pos1_off: ctx.alloc_shared_from_slice(&p_off).ok_or("schur p_off")?,
            pos1_col: ctx.alloc_shared_from_slice(&p_col).ok_or("schur p_col")?,
            neg1_off: ctx.alloc_shared_from_slice(&n_off).ok_or("schur n_off")?,
            neg1_col: ctx.alloc_shared_from_slice(&n_col).ok_or("schur n_col")?,
            oth_off: ctx.alloc_shared_from_slice(&o_off).ok_or("schur o_off")?,
            oth_col: ctx.alloc_shared_from_slice(&o_col).ok_or("schur o_col")?,
            oth_val: ctx.alloc_shared_from_slice(&o_val).ok_or("schur o_val")?,
        })
    }

    fn raw_ptrs(&self) -> [*mut c_void; 7] {
        [
            self.pos1_off.raw(),
            self.pos1_col.raw(),
            self.neg1_off.raw(),
            self.neg1_col.raw(),
            self.oth_off.raw(),
            self.oth_col.raw(),
            self.oth_val.raw(),
        ]
    }
}

/// Round 16 Step 5: Adaptive `u16` (`k <= 65,536`, -50% CSR bytes!) / `u32` (`k > 65,536`)
/// triangular `L22/U22` CSR submatrix for the Unified Row-SoA 20B Schur engines!
struct SchurLuCsr {
    pos1_off: MetalBuffer<u32>,
    pos1_col: ColBuf,
    neg1_off: MetalBuffer<u32>,
    neg1_col: ColBuf,
    oth_off: MetalBuffer<u32>,
    oth_col: MetalBuffer<u32>,
    oth_val: MetalBuffer<u32>,
}

impl SchurLuCsr {
    fn from_sparse_rows(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        use_u16: bool,
        q: &BigUint,
    ) -> Result<Self, String> {
        let m = rows.len();
        let q_minus_1 = q.sub(&BigUint::one());
        let r_big = BigUint::one().shl(160).div_rem(q).1;

        let mut p_off = Vec::with_capacity(m + 1);
        let mut p_col_u32 = Vec::new();
        let mut n_off = Vec::with_capacity(m + 1);
        let mut n_col_u32 = Vec::new();
        let mut o_off = Vec::with_capacity(m + 1);
        let mut o_col = Vec::new();
        let mut o_val = Vec::new();

        p_off.push(0u32);
        n_off.push(0u32);
        o_off.push(0u32);
        for row in rows {
            for &(c, ref coeff) in row {
                if coeff.is_zero() {
                    continue;
                }
                if coeff.is_one() {
                    p_col_u32.push(c as u32);
                } else if coeff == &q_minus_1 {
                    n_col_u32.push(c as u32);
                } else {
                    o_col.push(c as u32);
                    let cm = coeff.mod_mul(&r_big, q);
                    for w in 0..5usize {
                        let limb = cm.limbs().get(w >> 1).copied().unwrap_or(0);
                        o_val.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                    }
                }
            }
            p_off.push(p_col_u32.len() as u32);
            n_off.push(n_col_u32.len() as u32);
            o_off.push(o_col.len() as u32);
        }
        if p_col_u32.is_empty() { p_col_u32.push(0); }
        if n_col_u32.is_empty() { n_col_u32.push(0); }
        if o_col.is_empty() { o_col.push(0); }
        if o_val.is_empty() { o_val.extend_from_slice(&[0u32; 5]); }

        let (pos1_col, neg1_col) = if use_u16 {
            let p16: Vec<u16> = p_col_u32.iter().map(|&c| c as u16).collect();
            let n16: Vec<u16> = n_col_u32.iter().map(|&c| c as u16).collect();
            (
                ColBuf::U16(ctx.alloc_shared_from_slice(&p16).ok_or("schur_lu p_col u16")?),
                ColBuf::U16(ctx.alloc_shared_from_slice(&n16).ok_or("schur_lu n_col u16")?),
            )
        } else {
            (
                ColBuf::U32(ctx.alloc_shared_from_slice(&p_col_u32).ok_or("schur_lu p_col u32")?),
                ColBuf::U32(ctx.alloc_shared_from_slice(&n_col_u32).ok_or("schur_lu n_col u32")?),
            )
        };

        Ok(Self {
            pos1_off: ctx.alloc_shared_from_slice(&p_off).ok_or("schur_lu p_off")?,
            pos1_col,
            neg1_off: ctx.alloc_shared_from_slice(&n_off).ok_or("schur_lu n_off")?,
            neg1_col,
            oth_off: ctx.alloc_shared_from_slice(&o_off).ok_or("schur_lu o_off")?,
            oth_col: ctx.alloc_shared_from_slice(&o_col).ok_or("schur_lu o_col")?,
            oth_val: ctx.alloc_shared_from_slice(&o_val).ok_or("schur_lu o_val")?,
        })
    }

    fn raw_ptrs(&self) -> [*mut c_void; 7] {
        [
            self.pos1_off.raw(),
            self.pos1_col.raw(),
            self.neg1_off.raw(),
            self.neg1_col.raw(),
            self.oth_off.raw(),
            self.oth_col.raw(),
            self.oth_val.raw(),
        ]
    }
}

struct SchurFrSplit {
    tail: SchurSubCsr,
    fr_off: MetalBuffer<u32>,
    fr_ent: MetalBuffer<u16>,
    fr_hits: usize,
    fr_replaced_nnz: usize,
}

impl SchurFrSplit {
    fn from_sparse_rows(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        num_fr_groups: usize,
        q: &BigUint,
    ) -> Result<Self, String> {
        let fr_cols = num_fr_groups * 5;
        let q_minus_1 = q.sub(&BigUint::one());
        let pow3 = [1u32, 3, 9, 27, 81];
        let mut tail_rows: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(rows.len());
        let mut fr_off = Vec::with_capacity(rows.len() + 1);
        let mut fr_ent = Vec::new();
        let mut fr_replaced_nnz = 0usize;
        fr_off.push(0u32);

        let mut grp_vals = vec![0i8; fr_cols];
        for row in rows {
            let mut touched_groups: Vec<usize> = Vec::new();
            let mut trow = Vec::new();
            for &(c, ref coeff) in row {
                if coeff.is_zero() {
                    continue;
                }
                if c < fr_cols {
                    if coeff.is_one() && grp_vals[c] == 0 {
                        grp_vals[c] = 1;
                        touched_groups.push(c / 5);
                        fr_replaced_nnz += 1;
                        continue;
                    } else if coeff == &q_minus_1 && grp_vals[c] == 0 {
                        grp_vals[c] = -1;
                        touched_groups.push(c / 5);
                        fr_replaced_nnz += 1;
                        continue;
                    }
                }
                trow.push((c, coeff.clone()));
            }
            touched_groups.sort_unstable();
            touched_groups.dedup();
            for g in touched_groups {
                let c0 = g * 5;
                let mut idx = 0u32;
                for i in 0..5usize {
                    let v = grp_vals[c0 + i];
                    grp_vals[c0 + i] = 0;
                    let digit = if v < 0 { 0u32 } else if v > 0 { 2u32 } else { 1u32 };
                    idx += digit * pow3[i];
                }
                if idx != 121u32 {
                    let packed_code = if idx > 121u32 {
                        (idx - 122u32) as u16
                    } else {
                        ((120u32 - idx) as u16) | 0x80u16
                    };
                    fr_ent.push(((g as u16) << 8) | packed_code);
                }
            }
            fr_off.push(fr_ent.len() as u32);
            tail_rows.push(trow);
        }
        let fr_hits = fr_ent.len();
        if fr_ent.is_empty() {
            fr_ent.push(0);
        }
        let tail = SchurSubCsr::from_sparse_rows(ctx, &tail_rows, q)?;
        Ok(Self {
            tail,
            fr_off: ctx.alloc_shared_from_slice(&fr_off).ok_or("schur fr_off")?,
            fr_ent: ctx.alloc_shared_from_slice(&fr_ent).ok_or("schur fr_ent")?,
            fr_hits,
            fr_replaced_nnz,
        })
    }
}

pub struct MetalImplicitSchurB16 {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_set: MetalPso,
    pso_fr_build: MetalPso,
    pso_fr_set: MetalPso,
    pso_wave: MetalPso,
    pso_sub: MetalPso,
    q5: [u32; 5],
    r32m5: [u32; 5],
    q_inv32: u32,
    pub n1: usize,
    pub k: usize,
    pub eff_nnz: usize,
    pub num_fr_groups: usize,
    pub fr_hits_total: usize,
    pub fr_replaced_nnz: usize,
    wave_starts: Vec<u32>,
    wave_ends: Vec<u32>,
    a11: SchurSubCsr,
    a11_fr: SchurFrSplit,
    a12: SchurSubCsr,
    a21: SchurSubCsr,
    a21_fr: SchurFrSplit,
    l22: SchurSubCsr,
    buf_diag_kind: MetalBuffer<u8>,
    buf_diag_inv: MetalBuffer<u32>,
}

impl MetalImplicitSchurB16 {
    pub fn new(
        fac: &crate::nfs::filter::ImplicitSchurFactorization,
        q: &BigUint,
    ) -> Result<Self, String> {
        if q.bit_len() > 160 {
            return Err(format!("MetalImplicitSchurB16 supports <=160-bit q, got {}b", q.bit_len()));
        }
        if fac.m1 < fac.n1 || fac.n1 == 0 {
            return Err(format!("invalid Schur core shape {}x{}", fac.m1, fac.n1));
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
        let src = format!(
            "#define LINALG_L 5u\n#define LINALG_RADIX27 1\n#define LINALG_MODE_SCHUR16 1\n{}",
            LINALG_MSL
        );
        let lib = ctx.compile_lib(&src)?;
        let pso_set = ctx.new_pso(&lib, "block16_schur_spmv_set")?;
        let pso_fr_build = ctx.new_pso(&lib, "block16_schur_fr_build")?;
        let pso_fr_set = ctx.new_pso(&lib, "block16_schur_fr_spmv_set")?;
        let pso_wave = ctx.new_pso(&lib, "block16_schur_l22_wave")?;
        let pso_sub = ctx.new_pso(&lib, "block16_schur_sub_a12")?;

        let mut q5 = [0u32; 5];
        for w in 0..5usize {
            let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
            q5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let r32m_big = BigUint::one().shl(192).div_rem(q).1;
        let mut r32m5 = [0u32; 5];
        for w in 0..5usize {
            let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
            r32m5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let q_inv32 = mont_inv32(q5[0]);

        // Use the square top `n1` core rows of `(A11, A12)` for the square operator `S`
        let n1 = fac.n1;
        let num_fr_groups = (n1 / 5).min(25); // up to 125 densest hub columns shared by A11 & A21!
        let a11 = SchurSubCsr::from_sparse_rows(&ctx, &fac.a11[..n1], q)?;
        let a11_fr = SchurFrSplit::from_sparse_rows(&ctx, &fac.a11[..n1], num_fr_groups, q)?;
        let a12 = SchurSubCsr::from_sparse_rows(&ctx, &fac.a12[..n1], q)?;
        let a21 = SchurSubCsr::from_sparse_rows(&ctx, &fac.a21, q)?;
        let a21_fr = SchurFrSplit::from_sparse_rows(&ctx, &fac.a21, num_fr_groups, q)?;
        let l22 = SchurSubCsr::from_sparse_rows(&ctx, &fac.l22_off, q)?;
        let r_big = BigUint::one().shl(160).div_rem(q).1;
        let mut diag_kind: Vec<u8> = Vec::with_capacity(fac.k.max(1));
        let mut diag_inv: Vec<u32> = Vec::with_capacity(fac.k.max(1) * 5);
        for i in 0..fac.k {
            if let Some(ref inv) = fac.l22_diag_inv[i] {
                diag_kind.push(2u8);
                let inv_m = inv.mod_mul(&r_big, q);
                for w in 0..5usize {
                    let limb = inv_m.limbs().get(w >> 1).copied().unwrap_or(0);
                    diag_inv.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                }
            } else {
                diag_kind.push(if fac.l22_diag_neg[i] { 1u8 } else { 0u8 });
                diag_inv.extend_from_slice(&[0u32; 5]);
            }
        }
        if diag_kind.is_empty() {
            diag_kind.push(0);
            diag_inv.extend_from_slice(&[0u32; 5]);
        }
        let buf_diag_kind = ctx.alloc_shared_from_slice(&diag_kind).ok_or("schur diag_kind")?;
        let buf_diag_inv = ctx.alloc_shared_from_slice(&diag_inv).ok_or("schur diag_inv")?;
        let wave_starts: Vec<u32> = fac.wave_ranges.iter().map(|&(s, _)| s as u32).collect();
        let wave_ends: Vec<u32> = fac.wave_ranges.iter().map(|&(_, e)| e as u32).collect();
        let eff_nnz: usize = fac.a11[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a12[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a21.iter().map(|r| r.len()).sum::<usize>()
            + fac.l22_off.iter().map(|r| r.len()).sum::<usize>();

        let fr_hits_total = a11_fr.fr_hits + a21_fr.fr_hits;
        let fr_replaced_nnz = a11_fr.fr_replaced_nnz + a21_fr.fr_replaced_nnz;
        Ok(Self {
            ctx,
            _lib: lib,
            pso_set,
            pso_fr_build,
            pso_fr_set,
            pso_wave,
            pso_sub,
            q5,
            r32m5,
            q_inv32,
            n1,
            k: fac.k,
            eff_nnz,
            num_fr_groups,
            fr_hits_total,
            fr_replaced_nnz,
            wave_starts,
            wave_ends,
            a11,
            a11_fr,
            a12,
            a21,
            a21_fr,
            l22,
            buf_diag_kind,
            buf_diag_inv,
        })
    }

    /// Execute `num_steps` exact Block-16 Implicit Schur Krylov iterations `V <- S^{num_steps} * V`
    /// in ONE single Metal command buffer (`v_init` has `n1 * 16` elements `< q`)!
    pub fn apply_steps_b16(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        if v_init.len() != self.n1 * 16 {
            return Err(format!("expected {} Block-16 elements, got {}", self.n1 * 16, v_init.len()));
        }
        if num_steps == 0 {
            return Ok(v_init.to_vec());
        }
        let packed_v0 = pack_uint_vec_r27(v_init);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc schur v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * 16 * 6).ok_or("alloc schur v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * 16 * 6).ok_or("alloc schur u")?;

        let a11_p = self.a11.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let ok = unsafe {
            dsarho_mtl_run_block16_schur_steps(
                self.ctx.raw,
                self.pso_set.raw,
                self.pso_wave.raw,
                self.pso_sub.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                a12_p.as_ptr(),
                a21_p.as_ptr(),
                l22_p.as_ptr(),
                self.buf_diag_kind.raw(),
                self.buf_diag_inv.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.wave_starts.len() as u32,
                self.wave_starts.as_ptr(),
                self.wave_ends.as_ptr(),
                num_steps as u32,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_schur_steps failed".to_string());
        }
        let out_buf = if (num_steps & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_r27::<3>(out_buf.as_slice(), self.n1 * 16))
    }

    /// Round 11 #5+#3a: Execute `num_steps` exact Block-16 Implicit Schur Krylov iterations
    /// with ONE shared Four Russians (`k=5`) L2 lookup table accelerating BOTH `A21*v` AND `A11*v`!
    pub fn apply_steps_b16_fused_fr(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        if v_init.len() != self.n1 * 16 {
            return Err(format!("expected {} Block-16 elements, got {}", self.n1 * 16, v_init.len()));
        }
        if num_steps == 0 {
            return Ok(v_init.to_vec());
        }
        let packed_v0 = pack_uint_vec_r27(v_init);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc schur_fr v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * 16 * 6).ok_or("alloc schur_fr v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * 16 * 6).ok_or("alloc schur_fr u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * 16 * 6)
            .ok_or("alloc schur_fr tab")?;

        let a11_p = self.a11_fr.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21_fr.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let ok = unsafe {
            dsarho_mtl_run_block16_schur_fr_steps(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr_set.raw,
                self.pso_wave.raw,
                self.pso_sub.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11_fr.fr_off.raw(),
                self.a11_fr.fr_ent.raw(),
                a12_p.as_ptr(),
                a21_p.as_ptr(),
                self.a21_fr.fr_off.raw(),
                self.a21_fr.fr_ent.raw(),
                l22_p.as_ptr(),
                self.buf_diag_kind.raw(),
                self.buf_diag_inv.raw(),
                buf_fr_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.wave_starts.len() as u32,
                self.wave_starts.as_ptr(),
                self.wave_ends.as_ptr(),
                num_steps as u32,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_schur_fr_steps failed".to_string());
        }
        let out_buf = if (num_steps & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_r27::<3>(out_buf.as_slice(), self.n1 * 16))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SchurDcsr3Row {
    row: u32,
    p_off: u32,
    n_off: u32,
    p_cnt_a: u16,
    p_cnt_b: u16,
    n_cnt_a: u16,
    n_cnt_b: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SchurDcsrGroupHost {
    row_start: u32,
    row_end: u32,
    stripe_a: u32,
    stripe_b: u32,
    stripe_c: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SchurDcsrMatHost {
    buf_rows: *mut c_void,
    buf_pcol: *mut c_void,
    buf_ncol: *mut c_void,
    groups: *const SchurDcsrGroupHost,
    num_groups: u32,
    _pad: u32,
}

impl Default for SchurDcsrMatHost {
    fn default() -> Self {
        Self {
            buf_rows: std::ptr::null_mut(),
            buf_pcol: std::ptr::null_mut(),
            buf_ncol: std::ptr::null_mut(),
            groups: std::ptr::null(),
            num_groups: 0,
            _pad: 0,
        }
    }
}

/// Striped `u16` (32k/64k-col tiles) + optional DCSR active-row 3-stripe tail + general `u32` CSR submatrix!
struct SchurStripedSubCsr {
    num_stripes: usize,
    pos1_off: MetalBuffer<u32>,
    pos1_col: MetalBuffer<u16>,
    neg1_off: MetalBuffer<u32>,
    neg1_col: MetalBuffer<u16>,
    oth_off: MetalBuffer<u32>,
    oth_col: MetalBuffer<u32>,
    oth_val: MetalBuffer<u32>,
    dcsr_rows: Option<MetalBuffer<SchurDcsr3Row>>,
    dcsr_pcol: Option<MetalBuffer<u16>>,
    dcsr_ncol: Option<MetalBuffer<u16>>,
    dcsr_groups: Vec<SchurDcsrGroupHost>,
    dcsr_active_rows_total: usize,
}

impl SchurStripedSubCsr {
    fn from_sparse_rows_stride(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        num_cols: usize,
        stripe_cols: usize,
        q: &BigUint,
    ) -> Result<Self, String> {
        Self::from_sparse_rows_dcsr(ctx, rows, num_cols, stripe_cols, 0, q)
    }

    fn from_sparse_rows_dcsr(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        num_cols: usize,
        stripe_cols: usize,
        dcsr_fuse_k: usize,
        q: &BigUint,
    ) -> Result<Self, String> {
        let q_minus_1 = q.sub(&BigUint::one());
        let r_big = BigUint::one().shl(160).div_rem(q).1;
        let n_rows = rows.len();
        let sw = stripe_cols.clamp(1024, 65_536);
        let num_stripes = ((num_cols + sw - 1) / sw).max(1);
        let use_dcsr = dcsr_fuse_k > 0;

        let mut o_off = Vec::with_capacity(n_rows + 1);
        let mut o_col = Vec::new();
        let mut o_val = Vec::new();
        o_off.push(0u32);

        if use_dcsr {
            // Round 18 Item 3: Stripe 0 stored densely for `fr1b_spmv_set`/`sub_a12_u16`;
            // Stripes `1..num_stripes` compacted directly into DCSR active-row groups (`0 B` for empty rows,
            // eliminating the hidden `69.8 GB` dense `[S x n1]` offset RAM bomb at S=365!).
            let fk = dcsr_fuse_k.clamp(1, 3);
            let num_groups = if num_stripes > 1 { (num_stripes - 1 + fk - 1) / fk } else { 0 };
            let mut p0_off = Vec::with_capacity(n_rows + 1);
            let mut p0_col = Vec::new();
            let mut n0_off = Vec::with_capacity(n_rows + 1);
            let mut n0_col = Vec::new();
            p0_off.push(0u32);
            n0_off.push(0u32);

            // Per-group sparse entries accumulated in a single streaming pass over `rows`!
            // Store (row, sub_stripe in 0..3, local_col_u16, is_neg) per group!
            let mut grp_entries: Vec<Vec<(u32, u8, u16, bool)>> = (0..num_groups).map(|_| Vec::new()).collect();
            for (r, row) in rows.iter().enumerate() {
                for &(c, ref coeff) in row {
                    if coeff.is_zero() {
                        continue;
                    }
                    if coeff.is_one() || coeff == &q_minus_1 {
                        let is_neg = !coeff.is_one();
                        let s = c / sw;
                        debug_assert!(s < num_stripes);
                        let lc = (c - s * sw) as u16;
                        if s == 0 {
                            if is_neg { n0_col.push(lc); } else { p0_col.push(lc); }
                        } else {
                            let g = (s - 1) / fk;
                            let sub = ((s - 1) - g * fk) as u8;
                            grp_entries[g].push((r as u32, sub, lc, is_neg));
                        }
                    } else {
                        o_col.push(c as u32);
                        let cm = coeff.mod_mul(&r_big, q);
                        for w in 0..5usize {
                            let limb = cm.limbs().get(w >> 1).copied().unwrap_or(0);
                            o_val.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                        }
                    }
                }
                p0_off.push(p0_col.len() as u32);
                n0_off.push(n0_col.len() as u32);
                o_off.push(o_col.len() as u32);
            }

            let mut dcsr_rows_v: Vec<SchurDcsr3Row> = Vec::new();
            let mut dcsr_pcol_v: Vec<u16> = Vec::new();
            let mut dcsr_ncol_v: Vec<u16> = Vec::new();
            let mut dcsr_groups: Vec<SchurDcsrGroupHost> = Vec::with_capacity(num_groups);
            let mut dcsr_active_rows_total = 0usize;

            let mut tmp_p = [Vec::<u16>::new(), Vec::<u16>::new(), Vec::<u16>::new()];
            let mut tmp_n = [Vec::<u16>::new(), Vec::<u16>::new(), Vec::<u16>::new()];

            for (g, ents) in grp_entries.into_iter().enumerate() {
                if ents.is_empty() {
                    continue;
                }
                let sa = (1 + g * fk) as u32;
                let sb = if fk >= 2 && (sa as usize) + 1 < num_stripes { sa + 1 } else { 0xFFFF_FFFFu32 };
                let sc = if fk >= 3 && (sa as usize) + 2 < num_stripes { sa + 2 } else { 0xFFFF_FFFFu32 };
                let row_start = dcsr_rows_v.len() as u32;
                let mut i = 0usize;
                while i < ents.len() {
                    let cur_r = ents[i].0;
                    for sub in 0..3 {
                        tmp_p[sub].clear();
                        tmp_n[sub].clear();
                    }
                    while i < ents.len() && ents[i].0 == cur_r {
                        let (_, sub, lc, is_neg) = ents[i];
                        if is_neg {
                            tmp_n[sub as usize].push(lc);
                        } else {
                            tmp_p[sub as usize].push(lc);
                        }
                        i += 1;
                    }
                    let p_off = dcsr_pcol_v.len() as u32;
                    let n_off = dcsr_ncol_v.len() as u32;
                    let p_cnt_a = tmp_p[0].len() as u16;
                    let p_cnt_b = tmp_p[1].len() as u16;
                    let n_cnt_a = tmp_n[0].len() as u16;
                    let n_cnt_b = tmp_n[1].len() as u16;
                    for sub in 0..3 {
                        dcsr_pcol_v.extend_from_slice(&tmp_p[sub]);
                        dcsr_ncol_v.extend_from_slice(&tmp_n[sub]);
                    }
                    dcsr_rows_v.push(SchurDcsr3Row {
                        row: cur_r,
                        p_off,
                        n_off,
                        p_cnt_a,
                        p_cnt_b,
                        n_cnt_a,
                        n_cnt_b,
                    });
                }
                let row_end = dcsr_rows_v.len() as u32;
                dcsr_active_rows_total += (row_end - row_start) as usize;
                // Sentinel row closing this group's `d_rows[idx + 1]` offsets cleanly!
                dcsr_rows_v.push(SchurDcsr3Row {
                    row: 0,
                    p_off: dcsr_pcol_v.len() as u32,
                    n_off: dcsr_ncol_v.len() as u32,
                    p_cnt_a: 0,
                    p_cnt_b: 0,
                    n_cnt_a: 0,
                    n_cnt_b: 0,
                });
                dcsr_groups.push(SchurDcsrGroupHost {
                    row_start,
                    row_end,
                    stripe_a: sa,
                    stripe_b: sb,
                    stripe_c: sc,
                    _pad: 0,
                });
            }

            if p0_col.is_empty() { p0_col.push(0); }
            if n0_col.is_empty() { n0_col.push(0); }
            if o_col.is_empty() { o_col.push(0); }
            if o_val.is_empty() { o_val.extend_from_slice(&[0u32; 5]); }
            let (dcsr_rows, dcsr_pcol, dcsr_ncol) = if !dcsr_groups.is_empty() {
                if dcsr_pcol_v.is_empty() { dcsr_pcol_v.push(0); }
                if dcsr_ncol_v.is_empty() { dcsr_ncol_v.push(0); }
                (
                    Some(ctx.alloc_shared_from_slice(&dcsr_rows_v).ok_or("schur dcsr_rows")?),
                    Some(ctx.alloc_shared_from_slice(&dcsr_pcol_v).ok_or("schur dcsr_pcol")?),
                    Some(ctx.alloc_shared_from_slice(&dcsr_ncol_v).ok_or("schur dcsr_ncol")?),
                )
            } else {
                (None, None, None)
            };

            return Ok(Self {
                num_stripes,
                pos1_off: ctx.alloc_shared_from_slice(&p0_off).ok_or("schur_u16 p0_off")?,
                pos1_col: ctx.alloc_shared_from_slice(&p0_col).ok_or("schur_u16 p0_col")?,
                neg1_off: ctx.alloc_shared_from_slice(&n0_off).ok_or("schur_u16 n0_off")?,
                neg1_col: ctx.alloc_shared_from_slice(&n0_col).ok_or("schur_u16 n0_col")?,
                oth_off: ctx.alloc_shared_from_slice(&o_off).ok_or("schur_u16 o_off")?,
                oth_col: ctx.alloc_shared_from_slice(&o_col).ok_or("schur_u16 o_col")?,
                oth_val: ctx.alloc_shared_from_slice(&o_val).ok_or("schur_u16 o_val")?,
                dcsr_rows,
                dcsr_pcol,
                dcsr_ncol,
                dcsr_groups,
                dcsr_active_rows_total,
            });
        }

        let mut stripe_pos: Vec<Vec<Vec<u16>>> = vec![vec![Vec::new(); n_rows]; num_stripes];
        let mut stripe_neg: Vec<Vec<Vec<u16>>> = vec![vec![Vec::new(); n_rows]; num_stripes];

        for (r, row) in rows.iter().enumerate() {
            for &(c, ref coeff) in row {
                if coeff.is_zero() {
                    continue;
                }
                if coeff.is_one() {
                    let s = c / sw;
                    debug_assert!(s < num_stripes);
                    stripe_pos[s][r].push((c - s * sw) as u16);
                } else if coeff == &q_minus_1 {
                    let s = c / sw;
                    debug_assert!(s < num_stripes);
                    stripe_neg[s][r].push((c - s * sw) as u16);
                } else {
                    o_col.push(c as u32);
                    let cm = coeff.mod_mul(&r_big, q);
                    for w in 0..5usize {
                        let limb = cm.limbs().get(w >> 1).copied().unwrap_or(0);
                        o_val.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                    }
                }
            }
            o_off.push(o_col.len() as u32);
        }

        let mut p_off = Vec::with_capacity(num_stripes * (n_rows + 1));
        let mut p_col = Vec::new();
        let mut n_off = Vec::with_capacity(num_stripes * (n_rows + 1));
        let mut n_col = Vec::new();
        for s in 0..num_stripes {
            p_off.push(p_col.len() as u32);
            n_off.push(n_col.len() as u32);
            for r in 0..n_rows {
                p_col.extend_from_slice(&stripe_pos[s][r]);
                n_col.extend_from_slice(&stripe_neg[s][r]);
                p_off.push(p_col.len() as u32);
                n_off.push(n_col.len() as u32);
            }
        }
        if p_col.is_empty() { p_col.push(0); }
        if n_col.is_empty() { n_col.push(0); }
        if o_col.is_empty() { o_col.push(0); }
        if o_val.is_empty() { o_val.extend_from_slice(&[0u32; 5]); }

        Ok(Self {
            num_stripes,
            pos1_off: ctx.alloc_shared_from_slice(&p_off).ok_or("schur_u16 p_off")?,
            pos1_col: ctx.alloc_shared_from_slice(&p_col).ok_or("schur_u16 p_col")?,
            neg1_off: ctx.alloc_shared_from_slice(&n_off).ok_or("schur_u16 n_off")?,
            neg1_col: ctx.alloc_shared_from_slice(&n_col).ok_or("schur_u16 n_col")?,
            oth_off: ctx.alloc_shared_from_slice(&o_off).ok_or("schur_u16 o_off")?,
            oth_col: ctx.alloc_shared_from_slice(&o_col).ok_or("schur_u16 o_col")?,
            oth_val: ctx.alloc_shared_from_slice(&o_val).ok_or("schur_u16 o_val")?,
            dcsr_rows: None,
            dcsr_pcol: None,
            dcsr_ncol: None,
            dcsr_groups: Vec::new(),
            dcsr_active_rows_total: 0,
        })
    }

    fn dcsr_host(&self) -> SchurDcsrMatHost {
        if self.dcsr_groups.is_empty() {
            return SchurDcsrMatHost::default();
        }
        SchurDcsrMatHost {
            buf_rows: self.dcsr_rows.as_ref().unwrap().raw(),
            buf_pcol: self.dcsr_pcol.as_ref().unwrap().raw(),
            buf_ncol: self.dcsr_ncol.as_ref().unwrap().raw(),
            groups: self.dcsr_groups.as_ptr(),
            num_groups: self.dcsr_groups.len() as u32,
            _pad: 0,
        }
    }

    fn raw_ptrs(&self) -> [*mut c_void; 7] {
        [
            self.pos1_off.raw(),
            self.pos1_col.raw(),
            self.neg1_off.raw(),
            self.neg1_col.raw(),
            self.oth_off.raw(),
            self.oth_col.raw(),
            self.oth_val.raw(),
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CsePairPod {
    col_a: u32,
    col_b_sign: u32,
}

struct SchurUnifiedFrSplit {
    tail: SchurStripedSubCsr,
    fr_dense: MetalBuffer<u8>,
    fr3_off: MetalBuffer<u32>,
    fr3_tok: MetalBuffer<u16>,
    fr3_hits: usize,
    fr3_replaced_nnz: usize,
    cse_hits: usize,
}

struct FrSplitRaw {
    tail_rows: Vec<crate::nfs::filter::SparseRow>,
    fr_dense: Vec<u8>,
    fr3_off: Vec<u32>,
    fr3_tok: Vec<u16>,
    fr3_hits: usize,
    fr3_replaced_nnz: usize,
    max_used_g3: Option<usize>,
}

impl SchurUnifiedFrSplit {
    fn extract_fr5_fr3(
        rows: &[crate::nfs::filter::SparseRow],
        num_fr_groups: usize,
        num_fr3_groups: usize,
        q: &BigUint,
    ) -> FrSplitRaw {
        let fr_cols = num_fr_groups * 5;
        let fr3_end = fr_cols + num_fr3_groups * 3;
        let q_minus_1 = q.sub(&BigUint::one());
        let pow3 = [1u32, 3, 9, 27, 81];
        let mut tail_rows: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(rows.len());
        let mut fr_dense = if num_fr_groups > 0 && !rows.is_empty() {
            vec![0xFFu8; rows.len() * num_fr_groups]
        } else {
            vec![0xFFu8; 1]
        };
        let mut fr3_off = Vec::with_capacity(rows.len() + 1);
        let mut fr3_tok = Vec::new();
        fr3_off.push(0u32);
        let mut fr3_replaced_nnz = 0usize;
        let mut max_used_g3: Option<usize> = None;

        let mut grp_vals = vec![0i8; fr_cols];
        let mut grp3_vals = vec![0i8; num_fr3_groups * 3];

        for (r, row) in rows.iter().enumerate() {
            let mut touched_groups: Vec<usize> = Vec::new();
            let mut touched_g3: Vec<usize> = Vec::new();
            let mut trow = Vec::new();
            for &(c, ref coeff) in row {
                if coeff.is_zero() {
                    continue;
                }
                if c < fr_cols {
                    if coeff.is_one() && grp_vals[c] == 0 {
                        grp_vals[c] = 1;
                        touched_groups.push(c / 5);
                        continue;
                    } else if coeff == &q_minus_1 && grp_vals[c] == 0 {
                        grp_vals[c] = -1;
                        touched_groups.push(c / 5);
                        continue;
                    }
                } else if c < fr3_end {
                    let loc = c - fr_cols;
                    if coeff.is_one() && grp3_vals[loc] == 0 {
                        grp3_vals[loc] = 1;
                        touched_g3.push(loc / 3);
                        continue;
                    } else if coeff == &q_minus_1 && grp3_vals[loc] == 0 {
                        grp3_vals[loc] = -1;
                        touched_g3.push(loc / 3);
                        continue;
                    }
                }
                trow.push((c, coeff.clone()));
            }
            touched_groups.sort_unstable();
            touched_groups.dedup();
            for g in touched_groups {
                let c0 = g * 5;
                let mut idx = 0u32;
                for i in 0..5usize {
                    let v = grp_vals[c0 + i];
                    grp_vals[c0 + i] = 0;
                    let digit = if v < 0 { 0u32 } else if v > 0 { 2u32 } else { 1u32 };
                    idx += digit * pow3[i];
                }
                if idx != 121u32 {
                    let byte = if idx > 121u32 {
                        (idx - 122u32) as u8
                    } else {
                        ((120u32 - idx) as u8) | 0x80u8
                    };
                    fr_dense[r * num_fr_groups + g] = byte;
                }
            }
            if !touched_g3.is_empty() {
                touched_g3.sort_unstable();
                touched_g3.dedup();
                for g3 in touched_g3 {
                    let l0 = g3 * 3;
                    let v0 = grp3_vals[l0];
                    let v1 = grp3_vals[l0 + 1];
                    let v2 = grp3_vals[l0 + 2];
                    grp3_vals[l0] = 0;
                    grp3_vals[l0 + 1] = 0;
                    grp3_vals[l0 + 2] = 0;
                    let cnt = (v0 != 0) as usize + (v1 != 0) as usize + (v2 != 0) as usize;
                    // Smart >=2-hit gating: ONLY promote 3-groups with 2 or 3 hits so EVERY FR3
                    // token strictly cuts vector loads 2x-3x while singletons stay in tiny L2 v_in!
                    if cnt >= 2 {
                        let d0 = if v0 < 0 { 0u32 } else if v0 > 0 { 2u32 } else { 1u32 };
                        let d1 = if v1 < 0 { 0u32 } else if v1 > 0 { 2u32 } else { 1u32 };
                        let d2 = if v2 < 0 { 0u32 } else if v2 > 0 { 2u32 } else { 1u32 };
                        let idx = d0 + 3u32 * d1 + 9u32 * d2;
                        let (sign, code) = if idx > 13u32 {
                            (0u16, (idx - 14u32) as u16)
                        } else {
                            (1u16, (12u32 - idx) as u16)
                        };
                        // Direct 15-bit table index + MSB sign: eliminates `* 13` in SpMV AND unifies FR3 + CSE!
                        let entry = (g3 * 13 + code as usize) as u16;
                        fr3_tok.push((sign << 15) | entry);
                        fr3_replaced_nnz += cnt;
                        max_used_g3 = Some(max_used_g3.map_or(g3, |m| m.max(g3)));
                    } else if cnt == 1 {
                        for i in 0..3usize {
                            let vi = [v0, v1, v2][i];
                            if vi != 0 {
                                let c = fr_cols + l0 + i;
                                trow.push((c, if vi > 0 { BigUint::one() } else { q_minus_1.clone() }));
                            }
                        }
                    }
                }
            }
            fr3_off.push(fr3_tok.len() as u32);
            tail_rows.push(trow);
        }
        let fr3_hits = fr3_tok.len();
        FrSplitRaw {
            tail_rows,
            fr_dense,
            fr3_off,
            fr3_tok,
            fr3_hits,
            fr3_replaced_nnz,
            max_used_g3,
        }
    }

    fn finalize_raw(
        ctx: &MetalContext,
        mut raw: FrSplitRaw,
        num_cols: usize,
        stripe_cols: usize,
        dcsr_fuse_k: usize,
        q: &BigUint,
        cse_hits: usize,
    ) -> Result<Self, String> {
        if raw.fr3_tok.is_empty() {
            raw.fr3_tok.push(0);
        }
        let tail = SchurStripedSubCsr::from_sparse_rows_dcsr(
            ctx, &raw.tail_rows, num_cols, stripe_cols, dcsr_fuse_k, q,
        )?;
        Ok(Self {
            tail,
            fr_dense: ctx.alloc_shared_from_slice(&raw.fr_dense).ok_or("schur fr_dense")?,
            fr3_off: ctx.alloc_shared_from_slice(&raw.fr3_off).ok_or("schur fr3_off")?,
            fr3_tok: ctx.alloc_shared_from_slice(&raw.fr3_tok).ok_or("schur fr3_tok")?,
            fr3_hits: raw.fr3_hits,
            fr3_replaced_nnz: raw.fr3_replaced_nnz,
            cse_hits,
        })
    }

    fn from_sparse_rows(
        ctx: &MetalContext,
        rows: &[crate::nfs::filter::SparseRow],
        num_cols: usize,
        num_fr_groups: usize,
        num_fr3_groups: usize,
        stripe_cols: usize,
        q: &BigUint,
    ) -> Result<Self, String> {
        let raw = Self::extract_fr5_fr3(rows, num_fr_groups, num_fr3_groups, q);
        Self::finalize_raw(ctx, raw, num_cols, stripe_cols, 0, q, 0)
    }

    /// Round 17 Step 4: Joint FR5 + FR3 + Fused Column-Pair CSE across `A11` and `A21`!
    /// Mines arbitrary non-adjacent frequent signed `±1` column pairs `(c_a, c_b, is_sub)`
    /// across residual tail rows (catching SGE-correlated column pairs and FR3 singletons),
    /// appending them directly at `fr3_table[eff_ng3 * 13 + p]` with ZERO extra SpMV buffers!
    #[allow(clippy::too_many_arguments)]
    fn from_a11_a21_with_cse(
        ctx: &MetalContext,
        a11_rows: &[crate::nfs::filter::SparseRow],
        a21_rows: &[crate::nfs::filter::SparseRow],
        num_cols: usize,
        num_fr_groups: usize,
        cand_ng3: usize,
        max_cse_pairs: usize,
        stripe_cols: usize,
        dcsr_fuse_k: usize,
        q: &BigUint,
    ) -> Result<(Self, Self, usize, Vec<CsePairPod>), String> {
        let mut raw11 = Self::extract_fr5_fr3(a11_rows, num_fr_groups, cand_ng3, q);
        let mut raw21 = Self::extract_fr5_fr3(a21_rows, num_fr_groups, cand_ng3, q);
        // Auto-trim trailing zero-hit FR3 groups so narrow matrices pay ZERO extra fr3_build or L2 cost!
        let max_g3 = match (raw11.max_used_g3, raw21.max_used_g3) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let eff_ng3 = max_g3.map_or(0, |m| m + 1);
        let base_entry = eff_ng3 * 13;
        let max_slots = 32_768usize.saturating_sub(base_entry);
        let pair_cap = max_cse_pairs.min(max_slots);

        if pair_cap == 0 || (raw11.tail_rows.is_empty() && raw21.tail_rows.is_empty()) {
            let a11 = Self::finalize_raw(ctx, raw11, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            let a21 = Self::finalize_raw(ctx, raw21, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            return Ok((a11, a21, eff_ng3, Vec::new()));
        }

        let q_minus_1 = q.sub(&BigUint::one());
        // 1) Count ±1 frequencies per column across residual tail rows of A11 + A21.
        let mut col_freq = vec![0u32; num_cols];
        for row in raw11.tail_rows.iter().chain(raw21.tail_rows.iter()) {
            for &(c, ref coeff) in row {
                if c < num_cols && (coeff.is_one() || coeff == &q_minus_1) {
                    col_freq[c] = col_freq[c].saturating_add(1);
                }
            }
        }
        let mut hot_cols: Vec<(u32, usize)> = col_freq
            .iter()
            .enumerate()
            .filter_map(|(c, &f)| if f >= 12 { Some((f, c)) } else { None })
            .collect();
        hot_cols.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        const MAX_HOT_COLS: usize = 8192;
        if hot_cols.len() > MAX_HOT_COLS {
            hot_cols.truncate(MAX_HOT_COLS);
        }
        if hot_cols.len() < 2 {
            let a11 = Self::finalize_raw(ctx, raw11, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            let a21 = Self::finalize_raw(ctx, raw21, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            return Ok((a11, a21, eff_ng3, Vec::new()));
        }
        let mut col_rank = vec![u32::MAX; num_cols];
        for (rk, &(_, c)) in hot_cols.iter().enumerate() {
            col_rank[c] = rk as u32;
        }

        #[inline]
        fn pair_key(ca: u32, cb: u32, is_sub: bool) -> u64 {
            (ca as u64) | ((cb as u64) << 24) | ((is_sub as u64) << 48)
        }

        // 2) Sample up to 65,536 rows to mine top candidate signed pairs (c_a < c_b, is_sub).
        let total_rows = raw11.tail_rows.len() + raw21.tail_rows.len();
        let stride = (total_rows / 65_536).max(1);
        let min_sample_hits = ((12 + stride - 1) / stride).max(2) as u32;
        let mut pair_counts: std::collections::HashMap<u64, u32> = std::collections::HashMap::with_capacity(65_536);
        let mut row_hot: Vec<(u32, u32, i8)> = Vec::with_capacity(64); // (rank, col, sign)

        let collect_row_hot = |row: &crate::nfs::filter::SparseRow, out: &mut Vec<(u32, u32, i8)>| {
            out.clear();
            for &(c, ref coeff) in row {
                if c >= num_cols {
                    continue;
                }
                let rk = col_rank[c];
                if rk == u32::MAX {
                    continue;
                }
                let s = if coeff.is_one() {
                    1i8
                } else if coeff == &q_minus_1 {
                    -1i8
                } else {
                    0i8
                };
                if s != 0 {
                    out.push((rk, c as u32, s));
                }
            }
            if out.len() > 24 {
                out.sort_unstable_by_key(|&(rk, _, _)| rk);
                out.truncate(24);
            }
        };

        for (idx, row) in raw11.tail_rows.iter().chain(raw21.tail_rows.iter()).enumerate() {
            if idx % stride != 0 {
                continue;
            }
            collect_row_hot(row, &mut row_hot);
            let m = row_hot.len();
            if m < 2 {
                continue;
            }
            for i in 0..m {
                let (_, ci, si) = row_hot[i];
                for j in (i + 1)..m {
                    let (_, cj, sj) = row_hot[j];
                    if ci == cj {
                        continue;
                    }
                    let (ca, cb) = if ci < cj { (ci, cj) } else { (cj, ci) };
                    let is_sub = si != sj;
                    *pair_counts.entry(pair_key(ca, cb, is_sub)).or_insert(0) += 1;
                }
            }
        }

        let mut cand_pairs: Vec<(u32, u64)> = pair_counts
            .into_iter()
            .filter_map(|(k, cnt)| if cnt >= min_sample_hits { Some((cnt, k)) } else { None })
            .collect();
        cand_pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let cand_limit = (pair_cap * 2).min(16_384);
        if cand_pairs.len() > cand_limit {
            cand_pairs.truncate(cand_limit);
        }
        if cand_pairs.is_empty() {
            let a11 = Self::finalize_raw(ctx, raw11, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            let a21 = Self::finalize_raw(ctx, raw21, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            return Ok((a11, a21, eff_ng3, Vec::new()));
        }

        // 3) Greedy disjoint-match simulation on sampled rows to prune shadowed pairs (ensures EVERY CSE slot is live!).
        let mut cand_map: std::collections::HashMap<u64, u32> = std::collections::HashMap::with_capacity(cand_pairs.len() * 2);
        let mut col_in_cand = vec![false; num_cols];
        for (pid, &(_, key)) in cand_pairs.iter().enumerate() {
            cand_map.insert(key, pid as u32);
            let ca = (key & 0xFF_FFFF) as usize;
            let cb = ((key >> 24) & 0xFF_FFFF) as usize;
            col_in_cand[ca] = true;
            col_in_cand[cb] = true;
        }
        let mut cand_matched = vec![0u32; cand_pairs.len()];
        let mut cand_entries: Vec<(u32, i8)> = Vec::with_capacity(64);
        let mut cand_used: Vec<bool> = Vec::with_capacity(64);
        let mut matches_tmp: Vec<(u32, usize, usize)> = Vec::with_capacity(64);

        for (idx, row) in raw11.tail_rows.iter().chain(raw21.tail_rows.iter()).enumerate() {
            if idx % stride != 0 {
                continue;
            }
            cand_entries.clear();
            for &(c, ref coeff) in row {
                if c < num_cols && col_in_cand[c] {
                    if coeff.is_one() {
                        cand_entries.push((c as u32, 1i8));
                    } else if coeff == &q_minus_1 {
                        cand_entries.push((c as u32, -1i8));
                    }
                }
            }
            let m = cand_entries.len();
            if m < 2 {
                continue;
            }
            matches_tmp.clear();
            for i in 0..m {
                let (ci, si) = cand_entries[i];
                for j in (i + 1)..m {
                    let (cj, sj) = cand_entries[j];
                    if ci == cj {
                        continue;
                    }
                    let (ca, cb) = if ci < cj { (ci, cj) } else { (cj, ci) };
                    let is_sub = si != sj;
                    if let Some(&pid) = cand_map.get(&pair_key(ca, cb, is_sub)) {
                        matches_tmp.push((pid, i, j));
                    }
                }
            }
            if matches_tmp.is_empty() {
                continue;
            }
            matches_tmp.sort_unstable_by_key(|&(pid, _, _)| pid);
            cand_used.clear();
            cand_used.resize(m, false);
            for &(pid, i, j) in &matches_tmp {
                if !cand_used[i] && !cand_used[j] {
                    cand_used[i] = true;
                    cand_used[j] = true;
                    cand_matched[pid as usize] += 1;
                }
            }
        }

        let mut final_list: Vec<(u32, u64)> = cand_pairs
            .iter()
            .enumerate()
            .filter_map(|(pid, &(_, key))| {
                let mc = cand_matched[pid];
                if mc >= min_sample_hits {
                    Some((mc, key))
                } else {
                    None
                }
            })
            .collect();
        final_list.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if final_list.len() > pair_cap {
            final_list.truncate(pair_cap);
        }
        if final_list.is_empty() {
            let a11 = Self::finalize_raw(ctx, raw11, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            let a21 = Self::finalize_raw(ctx, raw21, num_cols, stripe_cols, dcsr_fuse_k, q, 0)?;
            return Ok((a11, a21, eff_ng3, Vec::new()));
        }

        let mut final_map: std::collections::HashMap<u64, u16> = std::collections::HashMap::with_capacity(final_list.len() * 2);
        let mut col_in_final = vec![false; num_cols];
        let mut cse_pairs = Vec::with_capacity(final_list.len());
        for (pidx, &(_, key)) in final_list.iter().enumerate() {
            final_map.insert(key, pidx as u16);
            let ca = (key & 0xFF_FFFF) as u32;
            let cb = ((key >> 24) & 0xFF_FFFF) as u32;
            let is_sub = ((key >> 48) & 1) != 0;
            col_in_final[ca as usize] = true;
            col_in_final[cb as usize] = true;
            cse_pairs.push(CsePairPod {
                col_a: ca,
                col_b_sign: cb | if is_sub { 0x8000_0000u32 } else { 0u32 },
            });
        }

        // 4) Single clean replacement pass over all rows of raw11 and raw21!
        let apply_cse = |raw: &mut FrSplitRaw| -> usize {
            let n_rows = raw.tail_rows.len();
            let mut new_fr3_off = Vec::with_capacity(n_rows + 1);
            let mut new_fr3_tok = Vec::with_capacity(raw.fr3_tok.len() + n_rows);
            new_fr3_off.push(0u32);
            let mut cse_hits = 0usize;
            let mut row_cands: Vec<(usize, u32, i8)> = Vec::with_capacity(64); // (pos_in_row, col, sign)
            let mut row_matches: Vec<(u16, usize, usize, u16)> = Vec::with_capacity(64); // (pidx, ci, cj, row_sign)
            let mut used_cand: Vec<bool> = Vec::with_capacity(64);
            let mut drop_pos: Vec<bool> = Vec::with_capacity(128);

            for r in 0..n_rows {
                let s0 = raw.fr3_off[r] as usize;
                let e0 = raw.fr3_off[r + 1] as usize;
                new_fr3_tok.extend_from_slice(&raw.fr3_tok[s0..e0]);

                let row = &mut raw.tail_rows[r];
                row_cands.clear();
                for (pos, &(c, ref coeff)) in row.iter().enumerate() {
                    if c < num_cols && col_in_final[c] {
                        if coeff.is_one() {
                            row_cands.push((pos, c as u32, 1i8));
                        } else if coeff == &q_minus_1 {
                            row_cands.push((pos, c as u32, -1i8));
                        }
                    }
                }
                let m = row_cands.len();
                if m >= 2 {
                    row_matches.clear();
                    for i in 0..m {
                        let (_, ci, si) = row_cands[i];
                        for j in (i + 1)..m {
                            let (_, cj, sj) = row_cands[j];
                            if ci == cj {
                                continue;
                            }
                            let (ca, cb, sa) = if ci < cj { (ci, cj, si) } else { (cj, ci, sj) };
                            let is_sub = si != sj;
                            if let Some(&pidx) = final_map.get(&pair_key(ca, cb, is_sub)) {
                                let row_sign = if sa < 0 { 1u16 } else { 0u16 };
                                row_matches.push((pidx, i, j, row_sign));
                            }
                        }
                    }
                    if !row_matches.is_empty() {
                        row_matches.sort_unstable_by_key(|&(pidx, _, _, _)| pidx);
                        used_cand.clear();
                        used_cand.resize(m, false);
                        drop_pos.clear();
                        drop_pos.resize(row.len(), false);
                        let mut any_dropped = false;
                        for &(pidx, i, j, row_sign) in &row_matches {
                            if !used_cand[i] && !used_cand[j] {
                                used_cand[i] = true;
                                used_cand[j] = true;
                                drop_pos[row_cands[i].0] = true;
                                drop_pos[row_cands[j].0] = true;
                                any_dropped = true;
                                let entry = (base_entry + pidx as usize) as u16;
                                new_fr3_tok.push((row_sign << 15) | entry);
                                cse_hits += 1;
                            }
                        }
                        if any_dropped {
                            let mut keep_idx = 0usize;
                            row.retain(|_| {
                                let keep = !drop_pos[keep_idx];
                                keep_idx += 1;
                                keep
                            });
                        }
                    }
                }
                new_fr3_off.push(new_fr3_tok.len() as u32);
            }
            raw.fr3_off = new_fr3_off;
            raw.fr3_tok = new_fr3_tok;
            cse_hits
        };

        let cse11 = apply_cse(&mut raw11);
        let cse21 = apply_cse(&mut raw21);
        if cse11 + cse21 == 0 {
            cse_pairs.clear();
        }
        let a11 = Self::finalize_raw(ctx, raw11, num_cols, stripe_cols, dcsr_fuse_k, q, cse11)?;
        let a21 = Self::finalize_raw(ctx, raw21, num_cols, stripe_cols, dcsr_fuse_k, q, cse21)?;
        Ok((a11, a21, eff_ng3, cse_pairs))
    }
}

/// Round 13 Step 5B: Unified Production Block-16 Implicit Schur GPU Engine!
/// Stacks ALL 4 linear-algebra wins in ONE single `MTLCommandBuffer`:
///   1) Row-SoA `20B` vector & FR5 table layout (`-16.7%` RAM/DRAM traffic, 64B cache-line coalesced)
///   2) `1-Byte` fixed-stride Four Russians (`k=5`, `-50%` dense-head traffic, zero `fr_off`)
///   3) `u16` 65,536-column striped sparse tails (`-50%` index bytes, 20 MB/stripe 100% SLC-resident)
///   4) 2D-Snake fused-2-stripe accumulation across stripes `1..S-1` + parallel `L22` DAG wavefronts!
pub struct MetalImplicitSchurUnifiedB16 {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_fr_build: MetalPso,
    pso_fr3_build: MetalPso,
    pso_fr1b_set: MetalPso,
    pso_stripe_add: MetalPso,
    pso_l22_wave: MetalPso,
    pso_sub_a12: MetalPso,
    pso_a11_sub_a12: MetalPso,
    pso_stripe_dual: MetalPso,
    q5: [u32; 5],
    r32m5: [u32; 5],
    q_inv32: u32,
    pub n1: usize,
    pub k: usize,
    pub b_width: usize,
    pub eff_nnz: usize,
    pub num_fr_groups: usize,
    pub num_fr3_groups: usize,
    wave_starts: Vec<u32>,
    wave_ends: Vec<u32>,
    a11: SchurUnifiedFrSplit,
    a12: SchurStripedSubCsr,
    a21: SchurUnifiedFrSplit,
    l22: SchurLuCsr,
    buf_diag_kind: MetalBuffer<u8>,
    buf_diag_inv: MetalBuffer<u32>,
}

impl MetalImplicitSchurUnifiedB16 {
    pub fn new(
        fac: &crate::nfs::filter::ImplicitSchurFactorization,
        q: &BigUint,
    ) -> Result<Self, String> {
        let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
        Self::new_with_opts(fac, q, 16, use_fr3)
    }

    pub fn new_with_opts(
        fac: &crate::nfs::filter::ImplicitSchurFactorization,
        q: &BigUint,
        b_width: usize,
        use_fr3: bool,
    ) -> Result<Self, String> {
        if q.bit_len() > 160 {
            return Err(format!("MetalImplicitSchurUnifiedB16 supports <=160-bit q, got {}b", q.bit_len()));
        }
        if fac.m1 < fac.n1 || fac.n1 == 0 {
            return Err(format!("invalid Schur core shape {}x{}", fac.m1, fac.n1));
        }
        let bw = match b_width {
            8 => 8usize,
            32 => 32usize,
            _ => 16usize,
        };
        let stripe_cols = if bw == 32 { 32_768usize } else { 65_536usize };
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
        let use_fold160 = q.bit_len() > 128
            && std::env::var("DSARHO_SCHUR_NO_FOLD160").ok().as_deref() != Some("1");
        let use_lu_u16 = fac.k <= 65_536
            && std::env::var("DSARHO_SCHUR_NO_LU_U16").ok().as_deref() != Some("1");
        let fold_def = if use_fold160 { "#define LINALG_SCHUR_FOLD160 1\n" } else { "" };
        let lu_u16_def = if use_lu_u16 { "#define SCHUR_LU_U16_COL 1\n" } else { "" };
        let src = format!(
            "#define LINALG_L 5u\n#define LINALG_RADIX27 1\n#define LINALG_MODE_SCHUR16 1\n#define SCHUR_B {}u\n{}{}{}",
            bw, fold_def, lu_u16_def, LINALG_MSL
        );
        let lib = ctx.compile_lib(&src)?;
        let pso_fr_build = ctx.new_pso(&lib, "block16_schur_soa20_fr_build")?;
        let pso_fr3_build = ctx.new_pso(&lib, "block16_schur_soa20_fr3_build")?;
        let pso_fr1b_set = ctx.new_pso(&lib, "block16_schur_soa20_fr1b_spmv_set")?;
        let pso_stripe_add = ctx.new_pso(&lib, "block16_schur_soa20_stripe_add")?;
        let pso_l22_wave = ctx.new_pso(&lib, "block16_schur_soa20_l22_wave")?;
        let pso_sub_a12 = ctx.new_pso(&lib, "block16_schur_soa20_sub_a12_u16")?;
        let pso_a11_sub_a12 = ctx.new_pso(&lib, "block16_schur_soa20_a11_sub_a12")?;
        let pso_stripe_dual = ctx.new_pso(&lib, "block16_schur_soa20_stripe_dual_sub")?;

        let mut q5 = [0u32; 5];
        for w in 0..5usize {
            let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
            q5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let r32m_big = BigUint::one().shl(192).div_rem(q).1;
        let mut r32m5 = [0u32; 5];
        for w in 0..5usize {
            let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
            r32m5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let q_inv32 = mont_inv32(q5[0]);

        let n1 = fac.n1;
        let num_fr_groups = (n1 / 5).min(25);
        let max_ng3 = std::env::var("DSARHO_SCHUR_FR3_GROUPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if bw == 32 { 256 } else { 384 })
            .min(2047);
        let cand_ng3 = if use_fr3 && n1 > num_fr_groups * 5 {
            ((n1 - num_fr_groups * 5) / 3).min(max_ng3)
        } else {
            0
        };
        let a11 = SchurUnifiedFrSplit::from_sparse_rows(&ctx, &fac.a11[..n1], n1, num_fr_groups, cand_ng3, stripe_cols, q)?;
        let a12 = SchurStripedSubCsr::from_sparse_rows_stride(&ctx, &fac.a12[..n1], fac.k.max(1), stripe_cols, q)?;
        let a21 = SchurUnifiedFrSplit::from_sparse_rows(&ctx, &fac.a21, n1, num_fr_groups, cand_ng3, stripe_cols, q)?;
        let l22 = SchurLuCsr::from_sparse_rows(&ctx, &fac.l22_off, use_lu_u16, q)?;
        let num_fr3_groups = if a11.fr3_hits + a21.fr3_hits > 0 { cand_ng3 } else { 0 };

        let r_big = BigUint::one().shl(160).div_rem(q).1;
        let mut diag_kind: Vec<u8> = Vec::with_capacity(fac.k.max(1));
        let mut diag_inv: Vec<u32> = Vec::with_capacity(fac.k.max(1) * 5);
        for i in 0..fac.k {
            if let Some(ref inv) = fac.l22_diag_inv[i] {
                diag_kind.push(2u8);
                let inv_m = inv.mod_mul(&r_big, q);
                for w in 0..5usize {
                    let limb = inv_m.limbs().get(w >> 1).copied().unwrap_or(0);
                    diag_inv.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                }
            } else {
                diag_kind.push(if fac.l22_diag_neg[i] { 1u8 } else { 0u8 });
                diag_inv.extend_from_slice(&[0u32; 5]);
            }
        }
        if diag_kind.is_empty() {
            diag_kind.push(0);
            diag_inv.extend_from_slice(&[0u32; 5]);
        }
        let buf_diag_kind = ctx.alloc_shared_from_slice(&diag_kind).ok_or("schur_u diag_kind")?;
        let buf_diag_inv = ctx.alloc_shared_from_slice(&diag_inv).ok_or("schur_u diag_inv")?;
        let mut wave_starts: Vec<u32> = Vec::with_capacity(fac.wave_ranges.len());
        let mut wave_ends: Vec<u32> = Vec::with_capacity(fac.wave_ranges.len());
        for &(s, e) in &fac.wave_ranges {
            if e <= s {
                continue;
            }
            let any_work = (s..e).any(|r| !fac.l22_off[r].is_empty() || diag_kind[r] != 0);
            if any_work {
                wave_starts.push(s as u32);
                wave_ends.push(e as u32);
            }
        }
        let eff_nnz: usize = fac.a11[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a12[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a21.iter().map(|r| r.len()).sum::<usize>()
            + fac.l22_off.iter().map(|r| r.len()).sum::<usize>();

        Ok(Self {
            ctx,
            _lib: lib,
            pso_fr_build,
            pso_fr3_build,
            pso_fr1b_set,
            pso_stripe_add,
            pso_l22_wave,
            pso_sub_a12,
            pso_a11_sub_a12,
            pso_stripe_dual,
            q5,
            r32m5,
            q_inv32,
            n1,
            k: fac.k,
            b_width: bw,
            eff_nnz,
            num_fr_groups,
            num_fr3_groups,
            wave_starts,
            wave_ends,
            a11,
            a12,
            a21,
            l22,
            buf_diag_kind,
            buf_diag_inv,
        })
    }

    /// Execute `num_steps` exact Unified Row-SoA 20B + 1B-FR5 + FR3 + u16-Striped Schur steps!
    pub fn apply_steps_b16_unified(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        let bw = self.b_width;
        if v_init.len() != self.n1 * bw {
            return Err(format!("expected {} Block-{} elements, got {}", self.n1 * bw, bw, v_init.len()));
        }
        if num_steps == 0 {
            return Ok(v_init.to_vec());
        }
        let packed_v0 = pack_uint_vec_soa(v_init, self.n1, bw, 5);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc schur_u v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc schur_u v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc schur_u u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc schur_u fr_tab")?;
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr3_groups.max(1) * 13 * bw * 5)
            .ok_or("alloc schur_u fr3_tab")?;

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let ws_ptr = if self.wave_starts.is_empty() { std::ptr::null() } else { self.wave_starts.as_ptr() };
        let we_ptr = if self.wave_ends.is_empty() { std::ptr::null() } else { self.wave_ends.as_ptr() };
        let ok = unsafe {
            dsarho_mtl_run_block16_schur_soa20_steps(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_l22_wave.raw,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_diag_kind.raw(),
                self.buf_diag_inv.raw(),
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                self.wave_starts.len() as u32,
                ws_ptr,
                we_ptr,
                num_steps as u32,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_schur_soa20_steps failed".to_string());
        }
        let out_buf = if (num_steps & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_soa::<3>(out_buf.as_slice(), self.n1, bw, 5))
    }
}

/// Round 12 Breakthrough #5: Metal GPU Block-16 Exact Sparse-LU (`M22 = L22 * U22`) Implicit Schur!
/// Executes `S * v = (A11 - A12 * U22^{-1} * L22^{-1} * A21) * v (mod q)` in ONE single
/// `MTLCommandBuffer`, sharing ONE L2-resident Four Russians (`k=5`) table across `A21` and `A11`
/// and solving BOTH `L22` forward DAG waves AND `U22` backward DAG waves IN-PLACE in `u_buf`!
pub struct MetalSparseLuSchurB16 {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_fr_build: MetalPso,
    pso_fr_set: MetalPso,
    pso_lu_wave: MetalPso,
    pso_sub: MetalPso,
    q5: [u32; 5],
    r32m5: [u32; 5],
    q_inv32: u32,
    pub n1: usize,
    pub k: usize,
    pub eff_nnz: usize,
    pub num_fr_groups: usize,
    pub num_l_waves: usize,
    pub num_u_waves: usize,
    l_wave_starts: Vec<u32>,
    l_wave_ends: Vec<u32>,
    u_wave_starts: Vec<u32>,
    u_wave_ends: Vec<u32>,
    a11_fr: SchurFrSplit,
    a12: SchurSubCsr,
    a21_fr: SchurFrSplit,
    l22: SchurSubCsr,
    u22: SchurSubCsr,
    buf_l_diag_kind: MetalBuffer<u8>,
    buf_l_diag_inv: MetalBuffer<u32>,
    buf_l_wave_rows: MetalBuffer<u32>,
    buf_u_diag_kind: MetalBuffer<u8>,
    buf_u_diag_inv: MetalBuffer<u32>,
    buf_u_wave_rows: MetalBuffer<u32>,
}

impl MetalSparseLuSchurB16 {
    pub fn new(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
    ) -> Result<Self, String> {
        if q.bit_len() > 160 {
            return Err(format!("MetalSparseLuSchurB16 supports <=160-bit q, got {}b", q.bit_len()));
        }
        if fac.m1 < fac.n1 || fac.n1 == 0 {
            return Err(format!("invalid Sparse-LU Schur core shape {}x{}", fac.m1, fac.n1));
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
        let src = format!(
            "#define LINALG_L 5u\n#define LINALG_RADIX27 1\n#define LINALG_MODE_SCHUR16 1\n{}",
            LINALG_MSL
        );
        let lib = ctx.compile_lib(&src)?;
        let pso_fr_build = ctx.new_pso(&lib, "block16_schur_fr_build")?;
        let pso_fr_set = ctx.new_pso(&lib, "block16_schur_fr_spmv_set")?;
        let pso_lu_wave = ctx.new_pso(&lib, "block16_schur_lu_wave")?;
        let pso_sub = ctx.new_pso(&lib, "block16_schur_sub_a12")?;

        let mut q5 = [0u32; 5];
        for w in 0..5usize {
            let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
            q5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let r32m_big = BigUint::one().shl(192).div_rem(q).1;
        let mut r32m5 = [0u32; 5];
        for w in 0..5usize {
            let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
            r32m5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let q_inv32 = mont_inv32(q5[0]);

        let n1 = fac.n1;
        let num_fr_groups = (n1 / 5).min(25);
        let a11_fr = SchurFrSplit::from_sparse_rows(&ctx, &fac.a11[..n1], num_fr_groups, q)?;
        let a12 = SchurSubCsr::from_sparse_rows(&ctx, &fac.a12[..n1], q)?;
        let a21_fr = SchurFrSplit::from_sparse_rows(&ctx, &fac.a21, num_fr_groups, q)?;
        let l22 = SchurSubCsr::from_sparse_rows(&ctx, &fac.l22_off, q)?;
        let u22 = SchurSubCsr::from_sparse_rows(&ctx, &fac.u22_off, q)?;

        // L22 has unit diagonal (+1): `diag_kind = 0` everywhere!
        let k_alloc = fac.k.max(1);
        let l_diag_kind = vec![0u8; k_alloc];
        let l_diag_inv = vec![0u32; k_alloc * 5];

        // U22 diagonal: detect +1 (0), -1 (1), or general inv*R mod q (2)
        let q_minus_1 = q.sub(&BigUint::one());
        let r_big = BigUint::one().shl(160).div_rem(q).1;
        let mut u_diag_kind = Vec::with_capacity(k_alloc);
        let mut u_diag_inv = Vec::with_capacity(k_alloc * 5);
        for i in 0..fac.k {
            let inv = &fac.u22_diag_inv[i];
            if inv.is_one() {
                u_diag_kind.push(0u8);
                u_diag_inv.extend_from_slice(&[0u32; 5]);
            } else if inv == &q_minus_1 {
                u_diag_kind.push(1u8);
                u_diag_inv.extend_from_slice(&[0u32; 5]);
            } else {
                u_diag_kind.push(2u8);
                let inv_m = inv.mod_mul(&r_big, q);
                for w in 0..5usize {
                    let limb = inv_m.limbs().get(w >> 1).copied().unwrap_or(0);
                    u_diag_inv.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                }
            }
        }
        if u_diag_kind.is_empty() {
            u_diag_kind.push(0);
            u_diag_inv.extend_from_slice(&[0u32; 5]);
        }

        // Pack L-waves (skipping identity rows where l22_off[r] is empty -> saves wave 0!)
        let mut l_wave_rows = Vec::with_capacity(fac.k);
        let mut l_wave_starts = Vec::new();
        let mut l_wave_ends = Vec::new();
        for wave in &fac.l_waves {
            let ws = l_wave_rows.len() as u32;
            for &r in wave {
                if !fac.l22_off[r].is_empty() {
                    l_wave_rows.push(r as u32);
                }
            }
            let we = l_wave_rows.len() as u32;
            if we > ws {
                l_wave_starts.push(ws);
                l_wave_ends.push(we);
            }
        }
        if l_wave_rows.is_empty() {
            l_wave_rows.push(0);
        }

        // Pack U-waves (skipping pure identity rows where u22_off[r] is empty AND diag == +1!)
        let mut u_wave_rows = Vec::with_capacity(fac.k);
        let mut u_wave_starts = Vec::new();
        let mut u_wave_ends = Vec::new();
        for wave in &fac.u_waves {
            let ws = u_wave_rows.len() as u32;
            for &r in wave {
                if !fac.u22_off[r].is_empty() || u_diag_kind[r] != 0 {
                    u_wave_rows.push(r as u32);
                }
            }
            let we = u_wave_rows.len() as u32;
            if we > ws {
                u_wave_starts.push(ws);
                u_wave_ends.push(we);
            }
        }
        if u_wave_rows.is_empty() {
            u_wave_rows.push(0);
        }

        let eff_nnz: usize = fac.a11[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a12[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a21.iter().map(|r| r.len()).sum::<usize>()
            + fac.l22_off.iter().map(|r| r.len()).sum::<usize>()
            + fac.u22_off.iter().map(|r| r.len()).sum::<usize>();

        let buf_l_diag_kind = ctx.alloc_shared_from_slice(&l_diag_kind).ok_or("lu l_dk")?;
        let buf_l_diag_inv = ctx.alloc_shared_from_slice(&l_diag_inv).ok_or("lu l_di")?;
        let buf_l_wave_rows = ctx.alloc_shared_from_slice(&l_wave_rows).ok_or("lu l_wr")?;
        let buf_u_diag_kind = ctx.alloc_shared_from_slice(&u_diag_kind).ok_or("lu u_dk")?;
        let buf_u_diag_inv = ctx.alloc_shared_from_slice(&u_diag_inv).ok_or("lu u_di")?;
        let buf_u_wave_rows = ctx.alloc_shared_from_slice(&u_wave_rows).ok_or("lu u_wr")?;

        Ok(Self {
            ctx,
            _lib: lib,
            pso_fr_build,
            pso_fr_set,
            pso_lu_wave,
            pso_sub,
            q5,
            r32m5,
            q_inv32,
            n1,
            k: fac.k,
            eff_nnz,
            num_fr_groups,
            num_l_waves: l_wave_starts.len(),
            num_u_waves: u_wave_starts.len(),
            l_wave_starts,
            l_wave_ends,
            u_wave_starts,
            u_wave_ends,
            a11_fr,
            a12,
            a21_fr,
            l22,
            u22,
            buf_l_diag_kind,
            buf_l_diag_inv,
            buf_l_wave_rows,
            buf_u_diag_kind,
            buf_u_diag_inv,
            buf_u_wave_rows,
        })
    }

    /// Execute `num_steps` exact Block-16 Exact Sparse-LU (`L22 * U22`) Implicit Schur steps
    /// with ONE shared Four Russians (`k=5`) lookup table across BOTH `A21` and `A11`!
    pub fn apply_steps_b16_fused_fr(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        if v_init.len() != self.n1 * 16 {
            return Err(format!("expected {} Block-16 elements, got {}", self.n1 * 16, v_init.len()));
        }
        if num_steps == 0 {
            return Ok(v_init.to_vec());
        }
        let packed_v0 = pack_uint_vec_r27(v_init);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc lu_schur v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * 16 * 6).ok_or("alloc lu_schur v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * 16 * 6).ok_or("alloc lu_schur u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * 16 * 6)
            .ok_or("alloc lu_schur fr_tab")?;

        let a11_p = self.a11_fr.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21_fr.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_schur_steps(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr_set.raw,
                self.pso_lu_wave.raw,
                self.pso_sub.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11_fr.fr_off.raw(),
                self.a11_fr.fr_ent.raw(),
                a12_p.as_ptr(),
                a21_p.as_ptr(),
                self.a21_fr.fr_off.raw(),
                self.a21_fr.fr_ent.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                num_steps as u32,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_schur_steps failed".to_string());
        }
        let out_buf = if (num_steps & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_r27::<3>(out_buf.as_slice(), self.n1 * 16))
    }
}

/// Round 14 Step 2: Unified Production Native Row-SoA `20B` + `1B-FR5` + `u16` Pair-Outer Stripes
/// + Fused `A11_s0 - A12_s0` + Cross-Matrix Dual-Stripe + Zero-Work Wave Skip Exact `Sparse-LU (L22 * U22)` GPU Engine!
#[repr(C)]
#[derive(Clone, Copy)]
struct SparseLuBwExtra {
    mode: u32,
    seq_or_steps: u32,
    u_or_kv: u32,
    chunk_steps: u32,
    horner_b_tot: u32,
    _pad0: u32,
    pso_diag_scale: *mut c_void,
    buf_diag_mont: *mut c_void,
    pso_sample_u: *mut c_void,
    buf_u_rows: *mut c_void,
    buf_u_vals: *mut c_void,
    buf_seq_out: *mut c_void,
    pso_horner_add: *mut c_void,
    buf_v_rows: *mut c_void,
    buf_f_all: *mut c_void,
    pso_stripe_dcsr3: *mut c_void,
    dcsr_a11: SchurDcsrMatHost,
    dcsr_a12: SchurDcsrMatHost,
    dcsr_a21: SchurDcsrMatHost,
}

pub struct MetalSparseLuSchurUnifiedB16 {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_fr_build: MetalPso,
    pso_fr3_build: MetalPso,
    pso_cse_build: MetalPso,
    pso_fr1b_set: MetalPso,
    pso_stripe_add: MetalPso,
    pso_stripe_dcsr3: MetalPso,
    pso_lu_wave: MetalPso,
    pso_l22_unit_wave: Option<MetalPso>,
    pso_sub_a12: MetalPso,
    pso_a11_sub_a12: MetalPso,
    pso_stripe_dual: MetalPso,
    pso_diag_scale: MetalPso,
    pso_sample_u: MetalPso,
    pso_sample_u_asym: MetalPso,
    pso_horner_add: MetalPso,
    pso_horner_add_dense: MetalPso,
    q5: [u32; 5],
    r32m5: [u32; 5],
    q_inv32: u32,
    pub n1: usize,
    pub k: usize,
    pub b_width: usize,
    pub stripe_cols: usize,
    pub use_dcsr: bool,
    pub dcsr_active_rows: usize,
    pub eff_nnz: usize,
    pub num_fr_groups: usize,
    pub num_fr3_groups: usize,
    pub fr3_hits_total: usize,
    pub fr3_replaced_nnz: usize,
    pub num_cse_pairs: usize,
    pub cse_hits_total: usize,
    pub num_l_waves: usize,
    pub num_u_waves: usize,
    l_wave_starts: Vec<u32>,
    l_wave_ends: Vec<u32>,
    u_wave_starts: Vec<u32>,
    u_wave_ends: Vec<u32>,
    a11: SchurUnifiedFrSplit,
    a12: SchurStripedSubCsr,
    a21: SchurUnifiedFrSplit,
    l22: SchurLuCsr,
    u22: SchurLuCsr,
    buf_cse_pairs: MetalBuffer<CsePairPod>,
    buf_l_diag_kind: MetalBuffer<u8>,
    buf_l_diag_inv: MetalBuffer<u32>,
    buf_l_wave_rows: MetalBuffer<u32>,
    buf_u_diag_kind: MetalBuffer<u8>,
    buf_u_diag_inv: MetalBuffer<u32>,
    buf_u_wave_rows: MetalBuffer<u32>,
}

impl MetalSparseLuSchurUnifiedB16 {
    pub fn new(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
    ) -> Result<Self, String> {
        let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
        Self::new_with_opts(fac, q, 16, use_fr3)
    }

    pub fn new_b32(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
    ) -> Result<Self, String> {
        let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
        Self::new_with_opts(fac, q, 32, use_fr3)
    }

    pub fn new_with_opts(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
        b_width: usize,
        use_fr3: bool,
    ) -> Result<Self, String> {
        let bw = match b_width {
            8 => 8usize,
            32 => 32usize,
            _ => 16usize,
        };
        let max_ng5 = std::env::var("DSARHO_SCHUR_FR5_GROUPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(25)
            .min(64);
        let max_ng3 = if use_fr3 {
            std::env::var("DSARHO_SCHUR_FR3_GROUPS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(if bw == 32 { 512 } else { 1536 })
                .min(2047)
        } else {
            0
        };
        let max_cse_pairs = if use_fr3
            && std::env::var("DSARHO_SCHUR_NO_CSE").ok().as_deref() != Some("1")
        {
            std::env::var("DSARHO_SCHUR_CSE_PAIRS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4096)
        } else {
            0
        };
        Self::new_with_fr_opts(fac, q, bw, max_ng5, max_ng3, max_cse_pairs)
    }

    pub fn new_with_fr_opts(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
        b_width: usize,
        max_ng5: usize,
        max_ng3: usize,
        max_cse_pairs: usize,
    ) -> Result<Self, String> {
        let stripe_opt = if b_width == 16
            && std::env::var("DSARHO_SCHUR_B16_S32K").ok().as_deref() == Some("1")
        {
            Some(32_768usize)
        } else {
            None
        };
        Self::new_with_full_opts(fac, q, b_width, max_ng5, max_ng3, max_cse_pairs, stripe_opt, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_opts(
        fac: &crate::nfs::filter::SparseLuSchurFactorization,
        q: &BigUint,
        b_width: usize,
        max_ng5: usize,
        max_ng3: usize,
        max_cse_pairs: usize,
        stripe_cols_opt: Option<usize>,
        use_dcsr_opt: Option<bool>,
    ) -> Result<Self, String> {
        if q.bit_len() > 160 {
            return Err(format!("MetalSparseLuSchurUnifiedB16 supports <=160-bit q, got {}b", q.bit_len()));
        }
        if fac.m1 < fac.n1 || fac.n1 == 0 {
            return Err(format!("invalid Unified Sparse-LU Schur core shape {}x{}", fac.m1, fac.n1));
        }
        let bw = match b_width {
            8 => 8usize,
            32 => 32usize,
            _ => 16usize,
        };
        let stripe_cols = stripe_cols_opt
            .unwrap_or(if bw == 32 { 32_768usize } else { 65_536usize })
            .clamp(4096, 65_536);
        let use_dcsr = use_dcsr_opt.unwrap_or_else(|| {
            std::env::var("DSARHO_SCHUR_NO_DCSR").ok().as_deref() != Some("1")
                && std::env::var("DSARHO_SCHUR_FUSE").ok().as_deref() != Some("1")
                && std::env::var("DSARHO_SCHUR_U_HOT").ok().as_deref() != Some("1")
                && std::env::var("DSARHO_SCHUR_COALESCE").ok().as_deref() != Some("1")
        });
        let dcsr_fuse_k: usize = if !use_dcsr {
            0
        } else if bw == 8 {
            std::env::var("DSARHO_SCHUR_B8_FUSE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 3)
        } else if bw == 16 && stripe_cols <= 32_768 {
            // 3 * 10.5 MB = 31.5 MB < 48 MB SLC with full 64B coalescing!
            std::env::var("DSARHO_SCHUR_B16_FUSE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 3)
        } else {
            let sm = std::env::var("DSARHO_SCHUR_STRIPE_MODE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            if sm == 2 { 1 } else { 2 }
        };
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
        let use_fold160 = q.bit_len() > 128
            && std::env::var("DSARHO_SCHUR_NO_FOLD160").ok().as_deref() != Some("1");
        let use_lu_u16 = fac.k <= 65_536
            && std::env::var("DSARHO_SCHUR_NO_LU_U16").ok().as_deref() != Some("1");
        let use_wave_contig = fac.k > 0
            && std::env::var("DSARHO_SCHUR_NO_WAVE_CONTIG").ok().as_deref() != Some("1");
        let use_u22_signnorm = fac.k > 0
            && std::env::var("DSARHO_SCHUR_NO_U22_SIGNNORM").ok().as_deref() != Some("1");
        let fold_def = if use_fold160 { "#define LINALG_SCHUR_FOLD160 1\n" } else { "" };
        let lu_u16_def = if use_lu_u16 { "#define SCHUR_LU_U16_COL 1\n" } else { "" };
        let src = format!(
            "#define LINALG_L 5u\n#define LINALG_RADIX27 1\n#define LINALG_MODE_SCHUR16 1\n#define SCHUR_B {}u\n#define SCHUR_STRIPE_COLS {}ul\n{}{}{}",
            bw, stripe_cols, fold_def, lu_u16_def, LINALG_MSL
        );
        let lib = ctx.compile_lib(&src)?;
        let pso_fr_build = ctx.new_pso(&lib, "block16_schur_soa20_fr_build")?;
        let pso_fr3_build = ctx.new_pso(&lib, "block16_schur_soa20_fr3_build")?;
        let pso_cse_build = ctx.new_pso(&lib, "block16_schur_soa20_cse_build")?;
        let pso_fr1b_set = ctx.new_pso(&lib, "block16_schur_soa20_fr1b_spmv_set")?;
        let pso_stripe_add = ctx.new_pso(&lib, "block16_schur_soa20_stripe_add")?;
        let pso_stripe_dcsr3 = ctx.new_pso(&lib, "block16_schur_soa20_stripe_dcsr3")?;
        let pso_lu_wave = ctx.new_pso(&lib, "block16_schur_soa20_lu_wave")?;
        let pso_l22_unit_wave = if use_wave_contig {
            Some(ctx.new_pso(&lib, "block16_schur_soa20_l22_unit_wave")?)
        } else {
            None
        };
        let pso_sub_a12 = ctx.new_pso(&lib, "block16_schur_soa20_sub_a12_u16")?;
        let pso_a11_sub_a12 = ctx.new_pso(&lib, "block16_schur_soa20_a11_sub_a12")?;
        let pso_stripe_dual = ctx.new_pso(&lib, "block16_schur_soa20_stripe_dual_sub")?;
        let pso_diag_scale = ctx.new_pso(&lib, "block16_schur_soa20_diag_scale")?;
        let pso_sample_u = ctx.new_pso(&lib, "block16_schur_soa20_sample_u")?;
        let pso_sample_u_asym = ctx.new_pso(&lib, "block16_schur_soa20_sample_u_asym_pm1")?;
        let pso_horner_add = ctx.new_pso(&lib, "block16_schur_soa20_horner_add_v")?;
        let pso_horner_add_dense = ctx.new_pso(&lib, "block16_schur_soa20_horner_add_dense_v")?;

        let mut q5 = [0u32; 5];
        for w in 0..5usize {
            let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
            q5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let r32m_big = BigUint::one().shl(192).div_rem(q).1;
        let mut r32m5 = [0u32; 5];
        for w in 0..5usize {
            let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
            r32m5[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
        }
        let q_inv32 = mont_inv32(q5[0]);

        let n1 = fac.n1;
        let num_fr_groups = (n1 / 5).min(max_ng5.min(64));
        let cand_ng3 = if max_ng3 > 0 && n1 > num_fr_groups * 5 {
            ((n1 - num_fr_groups * 5) / 3).min(max_ng3.min(2047))
        } else {
            0
        };

        // Round 16 Step 5: Wave-Contiguous `u_buf` Permutation `(eff_l_wave, u_wave, old_i)`!
        // Makes EVERY `L22` wave a 100% contiguous slice `[ws..we)` with ZERO `wave_rows` indirection,
        // skips Wave 0 (all identity rows!) completely, and sorts `u_wave_rows` monotonically!
        let (a11, a12, a21, num_fr3_groups, cse_pairs, l22, u22, u_diag_kind, u_diag_inv, l_wave_rows, l_wave_starts, l_wave_ends, u_wave_rows, u_wave_starts, u_wave_ends) =
            if use_wave_contig {
                let k = fac.k;
                let mut l_lvl = vec![usize::MAX; k];
                for (w, wave) in fac.l_waves.iter().enumerate() {
                    for &r in wave {
                        if r < k {
                            l_lvl[r] = w;
                        }
                    }
                }
                for r in 0..k {
                    if l_lvl[r] == usize::MAX {
                        l_lvl[r] = 0;
                    }
                }
                let mut eff_l_lvl = l_lvl.clone();
                for r in 0..k {
                    if fac.l22_off[r].is_empty() {
                        eff_l_lvl[r] = 0;
                    }
                }
                let mut valid_eff = true;
                for r in 0..k {
                    for &(j, _) in &fac.l22_off[r] {
                        if eff_l_lvl[j] >= eff_l_lvl[r] {
                            valid_eff = false;
                            break;
                        }
                    }
                    if !valid_eff {
                        break;
                    }
                }
                if !valid_eff {
                    eff_l_lvl = l_lvl;
                }
                let mut u_lvl = vec![usize::MAX; k];
                for (w, wave) in fac.u_waves.iter().enumerate() {
                    for &r in wave {
                        if r < k {
                            u_lvl[r] = w;
                        }
                    }
                }
                let mut new_to_old: Vec<usize> = (0..k).collect();
                new_to_old.sort_unstable_by_key(|&old_i| (eff_l_lvl[old_i], u_lvl[old_i], old_i));
                let mut old_to_new = vec![0usize; k];
                for (ni, &oi) in new_to_old.iter().enumerate() {
                    old_to_new[oi] = ni;
                }

                let mut a12_perm: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(n1);
                for row in &fac.a12[..n1] {
                    let mut nr: crate::nfs::filter::SparseRow = row
                        .iter()
                        .map(|&(c, ref v)| (old_to_new[c], v.clone()))
                        .collect();
                    nr.sort_unstable_by_key(|&(c, _)| c);
                    a12_perm.push(nr);
                }
                let mut a21_perm: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(k);
                let mut l22_perm: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(k);
                let mut u22_perm: Vec<crate::nfs::filter::SparseRow> = Vec::with_capacity(k);
                for &oi in &new_to_old {
                    a21_perm.push(fac.a21[oi].clone());
                    let mut rl: crate::nfs::filter::SparseRow = fac.l22_off[oi]
                        .iter()
                        .map(|&(j, ref v)| (old_to_new[j], v.clone()))
                        .collect();
                    rl.sort_unstable_by_key(|&(j, _)| j);
                    l22_perm.push(rl);
                    let mut ru: crate::nfs::filter::SparseRow = fac.u22_off[oi]
                        .iter()
                        .map(|&(j, ref v)| (old_to_new[j], v.clone()))
                        .collect();
                    ru.sort_unstable_by_key(|&(j, _)| j);
                    u22_perm.push(ru);
                }

                let q_minus_1 = q.sub(&BigUint::one());
                let r_big = BigUint::one().shl(160).div_rem(q).1;
                // Round 18 Item 5b: Exact Right-Sign Normalization `(A12 * D) * (U22 * D)^{-1}` where
                // `D = diag(flip[c] ? -1 : +1)` (`D^2 = I`, L22 untouched!). Turns ALL `diag == -1`
                // U22 rows into unit-diagonal `+1` (100% ±1-preserving!) & deletes empty `-1` waves!
                let mut flip_col = vec![false; k];
                if use_u22_signnorm {
                    for (ni, &oi) in new_to_old.iter().enumerate() {
                        if fac.u22_diag_inv[oi] == q_minus_1 {
                            flip_col[ni] = true;
                        }
                    }
                    if flip_col.iter().any(|&f| f) {
                        for row in &mut a12_perm {
                            for &mut (c, ref mut v) in row.iter_mut() {
                                if flip_col[c] && !v.is_zero() {
                                    *v = q.sub(v);
                                }
                            }
                        }
                        for row in &mut u22_perm {
                            for &mut (c, ref mut v) in row.iter_mut() {
                                if flip_col[c] && !v.is_zero() {
                                    *v = q.sub(v);
                                }
                            }
                        }
                    }
                }
                let mut u_diag_kind = Vec::with_capacity(k.max(1));
                let mut u_diag_inv = Vec::with_capacity(k.max(1) * 5);
                for (ni, &oi) in new_to_old.iter().enumerate() {
                    let inv = &fac.u22_diag_inv[oi];
                    if inv.is_one() || (use_u22_signnorm && flip_col[ni]) {
                        u_diag_kind.push(0u8);
                        u_diag_inv.extend_from_slice(&[0u32; 5]);
                    } else if inv == &q_minus_1 {
                        u_diag_kind.push(1u8);
                        u_diag_inv.extend_from_slice(&[0u32; 5]);
                    } else {
                        u_diag_kind.push(2u8);
                        let inv_m = inv.mod_mul(&r_big, q);
                        for w in 0..5usize {
                            let limb = inv_m.limbs().get(w >> 1).copied().unwrap_or(0);
                            u_diag_inv.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                        }
                    }
                }
                if u_diag_kind.is_empty() {
                    u_diag_kind.push(0);
                    u_diag_inv.extend_from_slice(&[0u32; 5]);
                }

                let mut l_wave_starts = Vec::new();
                let mut l_wave_ends = Vec::new();
                let mut pos = 0usize;
                while pos < k {
                    let lv = eff_l_lvl[new_to_old[pos]];
                    let ws = pos;
                    while pos < k && eff_l_lvl[new_to_old[pos]] == lv {
                        pos += 1;
                    }
                    let we = pos;
                    let any_work = (ws..we).any(|ni| !l22_perm[ni].is_empty());
                    if any_work {
                        l_wave_starts.push(ws as u32);
                        l_wave_ends.push(we as u32);
                    }
                }
                let l_wave_rows = vec![0u32];

                let mut u_wave_rows = Vec::with_capacity(k);
                let mut u_wave_starts = Vec::new();
                let mut u_wave_ends = Vec::new();
                for wave in &fac.u_waves {
                    let ws = u_wave_rows.len();
                    for &old_r in wave {
                        let nr = old_to_new[old_r];
                        if !u22_perm[nr].is_empty() || u_diag_kind[nr] != 0 {
                            u_wave_rows.push(nr as u32);
                        }
                    }
                    let we = u_wave_rows.len();
                    if we > ws {
                        u_wave_rows[ws..we].sort_unstable();
                        u_wave_starts.push(ws as u32);
                        u_wave_ends.push(we as u32);
                    }
                }
                if u_wave_rows.is_empty() {
                    u_wave_rows.push(0);
                }

                let (a11, a21, eff_ng3, cse_pairs) = SchurUnifiedFrSplit::from_a11_a21_with_cse(
                    &ctx, &fac.a11[..n1], &a21_perm, n1, num_fr_groups, cand_ng3, max_cse_pairs, stripe_cols, dcsr_fuse_k, q,
                )?;
                let a12 = SchurStripedSubCsr::from_sparse_rows_dcsr(&ctx, &a12_perm, k.max(1), stripe_cols, dcsr_fuse_k, q)?;
                let l22 = SchurLuCsr::from_sparse_rows(&ctx, &l22_perm, use_lu_u16, q)?;
                let u22 = SchurLuCsr::from_sparse_rows(&ctx, &u22_perm, use_lu_u16, q)?;
                (
                    a11, a12, a21, eff_ng3, cse_pairs, l22, u22, u_diag_kind, u_diag_inv,
                    l_wave_rows, l_wave_starts, l_wave_ends, u_wave_rows, u_wave_starts, u_wave_ends,
                )
            } else {
                let (a11, a21, eff_ng3, cse_pairs) = SchurUnifiedFrSplit::from_a11_a21_with_cse(
                    &ctx, &fac.a11[..n1], &fac.a21, n1, num_fr_groups, cand_ng3, max_cse_pairs, stripe_cols, dcsr_fuse_k, q,
                )?;
                let a12 = SchurStripedSubCsr::from_sparse_rows_dcsr(&ctx, &fac.a12[..n1], fac.k.max(1), stripe_cols, dcsr_fuse_k, q)?;
                let l22 = SchurLuCsr::from_sparse_rows(&ctx, &fac.l22_off, use_lu_u16, q)?;
                let u22 = SchurLuCsr::from_sparse_rows(&ctx, &fac.u22_off, use_lu_u16, q)?;

                let k_alloc = fac.k.max(1);
                let q_minus_1 = q.sub(&BigUint::one());
                let r_big = BigUint::one().shl(160).div_rem(q).1;
                let mut u_diag_kind = Vec::with_capacity(k_alloc);
                let mut u_diag_inv = Vec::with_capacity(k_alloc * 5);
                for i in 0..fac.k {
                    let inv = &fac.u22_diag_inv[i];
                    if inv.is_one() {
                        u_diag_kind.push(0u8);
                        u_diag_inv.extend_from_slice(&[0u32; 5]);
                    } else if inv == &q_minus_1 {
                        u_diag_kind.push(1u8);
                        u_diag_inv.extend_from_slice(&[0u32; 5]);
                    } else {
                        u_diag_kind.push(2u8);
                        let inv_m = inv.mod_mul(&r_big, q);
                        for w in 0..5usize {
                            let limb = inv_m.limbs().get(w >> 1).copied().unwrap_or(0);
                            u_diag_inv.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
                        }
                    }
                }
                if u_diag_kind.is_empty() {
                    u_diag_kind.push(0);
                    u_diag_inv.extend_from_slice(&[0u32; 5]);
                }

                let mut l_wave_rows = Vec::with_capacity(fac.k);
                let mut l_wave_starts = Vec::new();
                let mut l_wave_ends = Vec::new();
                for wave in &fac.l_waves {
                    let ws = l_wave_rows.len() as u32;
                    for &r in wave {
                        if !fac.l22_off[r].is_empty() {
                            l_wave_rows.push(r as u32);
                        }
                    }
                    let we = l_wave_rows.len() as u32;
                    if we > ws {
                        l_wave_starts.push(ws);
                        l_wave_ends.push(we);
                    }
                }
                if l_wave_rows.is_empty() {
                    l_wave_rows.push(0);
                }

                let mut u_wave_rows = Vec::with_capacity(fac.k);
                let mut u_wave_starts = Vec::new();
                let mut u_wave_ends = Vec::new();
                for wave in &fac.u_waves {
                    let ws = u_wave_rows.len() as u32;
                    for &r in wave {
                        if !fac.u22_off[r].is_empty() || u_diag_kind[r] != 0 {
                            u_wave_rows.push(r as u32);
                        }
                    }
                    let we = u_wave_rows.len() as u32;
                    if we > ws {
                        u_wave_starts.push(ws);
                        u_wave_ends.push(we);
                    }
                }
                if u_wave_rows.is_empty() {
                    u_wave_rows.push(0);
                }
                (
                    a11, a12, a21, eff_ng3, cse_pairs, l22, u22, u_diag_kind, u_diag_inv,
                    l_wave_rows, l_wave_starts, l_wave_ends, u_wave_rows, u_wave_starts, u_wave_ends,
                )
            };

        let fr3_hits_total = a11.fr3_hits + a21.fr3_hits;
        let fr3_replaced_nnz = a11.fr3_replaced_nnz + a21.fr3_replaced_nnz;
        let cse_hits_total = a11.cse_hits + a21.cse_hits;
        let num_cse_pairs = cse_pairs.len();
        let cse_pairs_upload = if cse_pairs.is_empty() {
            vec![CsePairPod { col_a: 0, col_b_sign: 0 }]
        } else {
            cse_pairs
        };

        let k_alloc = if use_wave_contig { 1usize } else { fac.k.max(1) };
        let l_diag_kind = vec![0u8; k_alloc];
        let l_diag_inv = vec![0u32; k_alloc * 5];

        let eff_nnz: usize = fac.a11[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a12[..n1].iter().map(|r| r.len()).sum::<usize>()
            + fac.a21.iter().map(|r| r.len()).sum::<usize>()
            + fac.l22_off.iter().map(|r| r.len()).sum::<usize>()
            + fac.u22_off.iter().map(|r| r.len()).sum::<usize>();

        let buf_cse_pairs = ctx.alloc_shared_from_slice(&cse_pairs_upload).ok_or("lu_u cse_pairs")?;
        let buf_l_diag_kind = ctx.alloc_shared_from_slice(&l_diag_kind).ok_or("lu_u l_dk")?;
        let buf_l_diag_inv = ctx.alloc_shared_from_slice(&l_diag_inv).ok_or("lu_u l_di")?;
        let buf_l_wave_rows = ctx.alloc_shared_from_slice(&l_wave_rows).ok_or("lu_u l_wr")?;
        let buf_u_diag_kind = ctx.alloc_shared_from_slice(&u_diag_kind).ok_or("lu_u u_dk")?;
        let buf_u_diag_inv = ctx.alloc_shared_from_slice(&u_diag_inv).ok_or("lu_u u_di")?;
        let buf_u_wave_rows = ctx.alloc_shared_from_slice(&u_wave_rows).ok_or("lu_u u_wr")?;

        let dcsr_active_rows = a11.tail.dcsr_active_rows_total
            + a12.dcsr_active_rows_total
            + a21.tail.dcsr_active_rows_total;
        Ok(Self {
            ctx,
            _lib: lib,
            pso_fr_build,
            pso_fr3_build,
            pso_cse_build,
            pso_fr1b_set,
            pso_stripe_add,
            pso_stripe_dcsr3,
            pso_lu_wave,
            pso_l22_unit_wave,
            pso_sub_a12,
            pso_a11_sub_a12,
            pso_stripe_dual,
            pso_diag_scale,
            pso_sample_u,
            pso_sample_u_asym,
            pso_horner_add,
            pso_horner_add_dense,
            q5,
            r32m5,
            q_inv32,
            n1,
            k: fac.k,
            b_width: bw,
            stripe_cols,
            use_dcsr,
            dcsr_active_rows,
            eff_nnz,
            num_fr_groups,
            num_fr3_groups,
            fr3_hits_total,
            fr3_replaced_nnz,
            num_cse_pairs,
            cse_hits_total,
            num_l_waves: l_wave_starts.len(),
            num_u_waves: u_wave_starts.len(),
            l_wave_starts,
            l_wave_ends,
            u_wave_starts,
            u_wave_ends,
            a11,
            a12,
            a21,
            l22,
            u22,
            buf_cse_pairs,
            buf_l_diag_kind,
            buf_l_diag_inv,
            buf_l_wave_rows,
            buf_u_diag_kind,
            buf_u_diag_inv,
            buf_u_wave_rows,
        })
    }

    pub fn apply_steps_b16_unified(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        self.apply_steps_unified(v_init, num_steps)
    }

    pub fn apply_steps_unified(&self, v_init: &[Uint<3>], num_steps: usize) -> Result<Vec<Uint<3>>, String> {
        let bw = self.b_width;
        if v_init.len() != self.n1 * bw {
            return Err(format!("expected {} Block-{} elements, got {}", self.n1 * bw, bw, v_init.len()));
        }
        if num_steps == 0 {
            return Ok(v_init.to_vec());
        }
        let packed_v0 = pack_uint_vec_soa(v_init, self.n1, bw, 5);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc lu_u v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc lu_u v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc lu_u u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc lu_u fr_tab")?;
        let fr3_cse_entries = (self.num_fr3_groups * 13 + self.num_cse_pairs).max(1);
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(fr3_cse_entries * bw * 5)
            .ok_or("alloc lu_u fr3_tab")?;

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let pso_l22_unit_ptr = self.pso_l22_unit_wave.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
        let extra = SparseLuBwExtra {
            mode: 0,
            seq_or_steps: num_steps as u32,
            u_or_kv: 0,
            chunk_steps: 256,
            horner_b_tot: 0,
            _pad0: 0,
            pso_diag_scale: std::ptr::null_mut(),
            buf_diag_mont: std::ptr::null_mut(),
            pso_sample_u: std::ptr::null_mut(),
            buf_u_rows: std::ptr::null_mut(),
            buf_u_vals: std::ptr::null_mut(),
            buf_seq_out: std::ptr::null_mut(),
            pso_horner_add: std::ptr::null_mut(),
            buf_v_rows: std::ptr::null_mut(),
            buf_f_all: std::ptr::null_mut(),
            pso_stripe_dcsr3: if self.use_dcsr { self.pso_stripe_dcsr3.raw } else { std::ptr::null_mut() },
            dcsr_a11: if self.use_dcsr { self.a11.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a12: if self.use_dcsr { self.a12.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a21: if self.use_dcsr { self.a21.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
        };
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_soa20_bw(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_lu_wave.raw,
                pso_l22_unit_ptr,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                num_steps as u32,
                self.pso_cse_build.raw,
                self.buf_cse_pairs.raw(),
                self.num_cse_pairs as u32,
                (&extra as *const SparseLuBwExtra) as *const c_void,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_soa20_steps failed".to_string());
        }
        let out_buf = if (num_steps & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_soa::<3>(out_buf.as_slice(), self.n1, bw, 5))
    }

    fn encode_plain_mont160(vals: &[BigUint], q: &BigUint) -> Vec<u32> {
        let r_big = BigUint::one().shl(160).div_rem(q).1;
        let mut out = Vec::with_capacity(vals.len() * 5);
        for v in vals {
            let vm = v.mod_mul(&r_big, q);
            for w in 0..5usize {
                let limb = vm.limbs().get(w >> 1).copied().unwrap_or(0);
                out.push(if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 });
            }
        }
        out
    }

    /// Round 17 Step 7: Production Zero-Roundtrip GPU Block-Wiedemann Krylov sequence
    /// `seq[s] = U^T * (D * S)^s * V (mod q)` for `s = 0..seq_len` directly on `MetalSparseLuSchurUnifiedB16`!
    #[allow(clippy::too_many_arguments)]
    pub fn run_krylov_unified<const Q: usize>(
        &self,
        v_init: &[Uint<Q>],
        diag_plain: Option<&[BigUint]>,
        u_rows: &[u32],
        u_vals_plain: &[BigUint],
        u_k: usize,
        seq_len: usize,
        q: &BigUint,
    ) -> Result<Vec<Uint<Q>>, String> {
        let bw = self.b_width;
        if v_init.len() != self.n1 * bw {
            return Err(format!("expected {} v_init elems, got {}", self.n1 * bw, v_init.len()));
        }
        if u_rows.len() != bw * u_k || u_vals_plain.len() != bw * u_k {
            return Err(format!("u_rows/u_vals len mismatch: expected {}", bw * u_k));
        }
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let packed_v0 = pack_uint_vec_soa(v_init, self.n1, bw, 5);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc bw v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc bw v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc bw u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc bw fr_tab")?;
        let fr3_cse_entries = (self.num_fr3_groups * 13 + self.num_cse_pairs).max(1);
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(fr3_cse_entries * bw * 5)
            .ok_or("alloc bw fr3_tab")?;

        let buf_diag = if let Some(d) = diag_plain {
            if d.len() != self.n1 {
                return Err(format!("diag_plain len {} != n1 {}", d.len(), self.n1));
            }
            let enc = Self::encode_plain_mont160(d, q);
            Some(self.ctx.alloc_shared_from_slice(&enc).ok_or("alloc bw diag")?)
        } else {
            None
        };
        let u_vals_enc = Self::encode_plain_mont160(u_vals_plain, q);
        let buf_u_rows = self.ctx.alloc_shared_from_slice(u_rows).ok_or("alloc bw u_rows")?;
        let buf_u_vals = self.ctx.alloc_shared_from_slice(&u_vals_enc).ok_or("alloc bw u_vals")?;
        let buf_seq_out = self
            .ctx
            .alloc_shared::<u32>(seq_len * bw * bw * 5)
            .ok_or("alloc bw seq_out")?;

        let extra = SparseLuBwExtra {
            mode: 1,
            seq_or_steps: seq_len as u32,
            u_or_kv: u_k as u32,
            chunk_steps: 256,
            horner_b_tot: 0,
            _pad0: 0,
            pso_diag_scale: if buf_diag.is_some() { self.pso_diag_scale.raw } else { std::ptr::null_mut() },
            buf_diag_mont: buf_diag.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            pso_sample_u: self.pso_sample_u.raw,
            buf_u_rows: buf_u_rows.raw(),
            buf_u_vals: buf_u_vals.raw(),
            buf_seq_out: buf_seq_out.raw(),
            pso_horner_add: std::ptr::null_mut(),
            buf_v_rows: std::ptr::null_mut(),
            buf_f_all: std::ptr::null_mut(),
            pso_stripe_dcsr3: if self.use_dcsr { self.pso_stripe_dcsr3.raw } else { std::ptr::null_mut() },
            dcsr_a11: if self.use_dcsr { self.a11.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a12: if self.use_dcsr { self.a12.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a21: if self.use_dcsr { self.a21.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
        };

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let pso_l22_unit_ptr = self.pso_l22_unit_wave.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_soa20_bw(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_lu_wave.raw,
                pso_l22_unit_ptr,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                seq_len as u32,
                self.pso_cse_build.raw,
                self.buf_cse_pairs.raw(),
                self.num_cse_pairs as u32,
                (&extra as *const SparseLuBwExtra) as *const c_void,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_soa20_bw (Krylov) failed".to_string());
        }
        let slice = buf_seq_out.as_slice();
        let mut out = Vec::with_capacity(seq_len * bw * bw);
        for idx in 0..(seq_len * bw * bw) {
            let mut limbs = [0u64; Q];
            let base = idx * 5;
            for w in 0..5usize {
                let qi = w >> 1;
                if qi < Q {
                    if (w & 1) == 0 {
                        limbs[qi] |= slice[base + w] as u64;
                    } else {
                        limbs[qi] |= (slice[base + w] as u64) << 32;
                    }
                }
            }
            out.push(Uint { limbs });
        }
        Ok(out)
    }

    /// Round 18 Item 4: Production Coppersmith Asymmetric `M > B` Zero-CIOS `±1` Sparse-`U` Krylov!
    /// Computes `seq[s, a, b] = (U^T * (D * S)^{s+1} * V)[a, b]` for `s = 0..seq_len`, `a = 0..m_rows`,
    /// `b = 0..b_width`, where each row `a` of `U` sums `v[r0] + v[r1] - v[r2] - v[r3] (mod q)`!
    /// Round 18 Item 4 + Round 19 Item 5A: Coppersmith Asymmetric Krylov with optional free checkpoint!
    /// Returns `(seq, final_v = (D*S)^{seq_len} * v_init)` with ZERO extra SpMVs.
    #[allow(clippy::too_many_arguments)]
    fn run_krylov_asym_pm1_unified_inner<const Q: usize>(
        &self,
        v_init: &[Uint<Q>],
        diag_plain: Option<&[BigUint]>,
        m_rows: usize,
        u_rows_pm1: &[u32],
        seq_len: usize,
        q: &BigUint,
    ) -> Result<(Vec<Uint<Q>>, Vec<Uint<Q>>), String> {
        let bw = self.b_width;
        if v_init.len() != self.n1 * bw {
            return Err(format!("expected {} v_init elems, got {}", self.n1 * bw, v_init.len()));
        }
        if u_rows_pm1.len() != m_rows * 4 {
            return Err(format!("u_rows_pm1 len {} != m_rows*4 {}", u_rows_pm1.len(), m_rows * 4));
        }
        if seq_len == 0 || m_rows == 0 {
            return Ok((Vec::new(), v_init.to_vec()));
        }
        let packed_v0 = pack_uint_vec_soa(v_init, self.n1, bw, 5);
        let buf_v0 = self.ctx.alloc_shared_from_slice(&packed_v0).ok_or("alloc asym v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc asym v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc asym u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc asym fr_tab")?;
        let fr3_cse_entries = (self.num_fr3_groups * 13 + self.num_cse_pairs).max(1);
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(fr3_cse_entries * bw * 5)
            .ok_or("alloc asym fr3_tab")?;

        let buf_diag = if let Some(d) = diag_plain {
            if d.len() != self.n1 {
                return Err(format!("diag_plain len {} != n1 {}", d.len(), self.n1));
            }
            let enc = Self::encode_plain_mont160(d, q);
            Some(self.ctx.alloc_shared_from_slice(&enc).ok_or("alloc asym diag")?)
        } else {
            None
        };
        let buf_u_rows = self.ctx.alloc_shared_from_slice(u_rows_pm1).ok_or("alloc asym u_rows")?;
        let buf_seq_out = self
            .ctx
            .alloc_shared::<u32>(seq_len * m_rows * bw * 5)
            .ok_or("alloc asym seq_out")?;

        let extra = SparseLuBwExtra {
            mode: 3,
            seq_or_steps: seq_len as u32,
            u_or_kv: m_rows as u32,
            chunk_steps: 256,
            horner_b_tot: 0,
            _pad0: 0,
            pso_diag_scale: if buf_diag.is_some() { self.pso_diag_scale.raw } else { std::ptr::null_mut() },
            buf_diag_mont: buf_diag.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            pso_sample_u: self.pso_sample_u_asym.raw,
            buf_u_rows: buf_u_rows.raw(),
            buf_u_vals: std::ptr::null_mut(),
            buf_seq_out: buf_seq_out.raw(),
            pso_horner_add: std::ptr::null_mut(),
            buf_v_rows: std::ptr::null_mut(),
            buf_f_all: std::ptr::null_mut(),
            pso_stripe_dcsr3: if self.use_dcsr { self.pso_stripe_dcsr3.raw } else { std::ptr::null_mut() },
            dcsr_a11: if self.use_dcsr { self.a11.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a12: if self.use_dcsr { self.a12.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a21: if self.use_dcsr { self.a21.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
        };

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let pso_l22_unit_ptr = self.pso_l22_unit_wave.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_soa20_bw(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_lu_wave.raw,
                pso_l22_unit_ptr,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                seq_len as u32,
                self.pso_cse_build.raw,
                self.buf_cse_pairs.raw(),
                self.num_cse_pairs as u32,
                (&extra as *const SparseLuBwExtra) as *const c_void,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_soa20_bw (Asym Krylov) failed".to_string());
        }
        let slice = buf_seq_out.as_slice();
        let total = seq_len * m_rows * bw;
        let mut out = Vec::with_capacity(total);
        for idx in 0..total {
            let mut limbs = [0u64; Q];
            let base = idx * 5;
            for w in 0..5usize {
                let qi = w >> 1;
                if qi < Q {
                    if (w & 1) == 0 {
                        limbs[qi] |= slice[base + w] as u64;
                    } else {
                        limbs[qi] |= (slice[base + w] as u64) << 32;
                    }
                }
            }
            out.push(Uint { limbs });
        }
        let final_buf = if (seq_len & 1) == 1 { &buf_v1 } else { &buf_v0 };
        let final_v = unpack_uint_vec_soa::<Q>(final_buf.as_slice(), self.n1, bw, 5);
        Ok((out, final_v))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_krylov_asym_pm1_unified<const Q: usize>(
        &self,
        v_init: &[Uint<Q>],
        diag_plain: Option<&[BigUint]>,
        m_rows: usize,
        u_rows_pm1: &[u32],
        seq_len: usize,
        q: &BigUint,
    ) -> Result<Vec<Uint<Q>>, String> {
        let (seq, _) = self.run_krylov_asym_pm1_unified_inner(v_init, diag_plain, m_rows, u_rows_pm1, seq_len, q)?;
        Ok(seq)
    }

    /// Round 19 Item 5A: Free Mid-Krylov Checkpointed Sequence Generator!
    /// Captures `V_ckpt = (D * S)^{t_ckpt} * V_init` mid-pass with **ZERO extra SpMVs**,
    /// enabling 2-node zero-sync parallel Horner evaluation (`Chunk 0` from sparse `V`, `Chunk 1` from `V_ckpt`)!
    #[allow(clippy::too_many_arguments)]
    pub fn run_krylov_asym_pm1_unified_with_ckpt<const Q: usize>(
        &self,
        v_init: &[Uint<Q>],
        diag_plain: Option<&[BigUint]>,
        m_rows: usize,
        u_rows_pm1: &[u32],
        seq_len: usize,
        t_ckpt: usize,
        q: &BigUint,
    ) -> Result<(Vec<Uint<Q>>, Vec<Uint<Q>>), String> {
        if t_ckpt == 0 || t_ckpt >= seq_len {
            let (seq, _) = self.run_krylov_asym_pm1_unified_inner(v_init, diag_plain, m_rows, u_rows_pm1, seq_len, q)?;
            return Ok((seq, v_init.to_vec()));
        }
        let (mut seq0, v_ckpt) =
            self.run_krylov_asym_pm1_unified_inner(v_init, diag_plain, m_rows, u_rows_pm1, t_ckpt, q)?;
        let (seq1, _) = self.run_krylov_asym_pm1_unified_inner(
            &v_ckpt,
            diag_plain,
            m_rows,
            u_rows_pm1,
            seq_len - t_ckpt,
            q,
        )?;
        seq0.extend(seq1);
        Ok((seq0, v_ckpt))
    }

    /// Round 17 Step 7: Production Multi-Candidate Zero-CIOS Sparse-`V` Horner Evaluator!
    /// Evaluates up to `B` candidate polynomials simultaneously across lanes `0..B-1`:
    /// `w[:, col] = sum_{d=0}^{total_steps-1} (D * S)^{total_steps-1-d} * (V * f_all[d, col, :])`.
    pub fn run_horner_unified<const Q: usize>(
        &self,
        v_rows: &[u32],
        k_v: usize,
        f_all_flat: &[Uint<Q>],
        total_steps: usize,
        diag_plain: Option<&[BigUint]>,
        q: &BigUint,
    ) -> Result<Vec<Uint<Q>>, String> {
        self.run_horner_b_tot_unified(self.b_width, v_rows, k_v, f_all_flat, total_steps, diag_plain, q)
    }

    /// Round 18 Item 4: Generalized Multi-Candidate Sparse-`V` Horner for arbitrary `b_tot`
    /// (`b_tot == b_width` for single-node Asymmetric OR `b_tot == num_shards * b_width` for `DSABW4`!)
    #[allow(clippy::too_many_arguments)]
    pub fn run_horner_b_tot_unified<const Q: usize>(
        &self,
        b_tot: usize,
        v_rows: &[u32],
        k_v: usize,
        f_all_flat: &[Uint<Q>],
        total_steps: usize,
        diag_plain: Option<&[BigUint]>,
        q: &BigUint,
    ) -> Result<Vec<Uint<Q>>, String> {
        let bw = self.b_width;
        if v_rows.len() != b_tot * k_v {
            return Err(format!("v_rows len {} != b_tot*k_v {}", v_rows.len(), b_tot * k_v));
        }
        if f_all_flat.len() != total_steps * bw * b_tot {
            return Err(format!("f_all_flat len {} != {}", f_all_flat.len(), total_steps * bw * b_tot));
        }
        if total_steps == 0 {
            return Ok(vec![Uint::<Q>::ZERO; self.n1 * bw]);
        }
        let zeros_v0 = vec![0u32; self.n1 * bw * 5];
        let buf_v0 = self.ctx.alloc_shared_from_slice(&zeros_v0).ok_or("alloc horner v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc horner v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc horner u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc horner fr_tab")?;
        let fr3_cse_entries = (self.num_fr3_groups * 13 + self.num_cse_pairs).max(1);
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(fr3_cse_entries * bw * 5)
            .ok_or("alloc horner fr3_tab")?;

        let buf_diag = if let Some(d) = diag_plain {
            if d.len() != self.n1 {
                return Err(format!("diag_plain len {} != n1 {}", d.len(), self.n1));
            }
            let enc = Self::encode_plain_mont160(d, q);
            Some(self.ctx.alloc_shared_from_slice(&enc).ok_or("alloc horner diag")?)
        } else {
            None
        };
        let mut f_packed = vec![0u32; total_steps * bw * b_tot * 5];
        for (idx, u) in f_all_flat.iter().enumerate() {
            let base = idx * 5;
            for w in 0..5usize {
                let qi = w >> 1;
                if qi < Q {
                    let l64 = u.limbs[qi];
                    f_packed[base + w] = if (w & 1) == 0 { l64 as u32 } else { (l64 >> 32) as u32 };
                }
            }
        }
        let buf_v_rows = self.ctx.alloc_shared_from_slice(v_rows).ok_or("alloc horner v_rows")?;
        let buf_f_all = self.ctx.alloc_shared_from_slice(&f_packed).ok_or("alloc horner f_all")?;

        let extra = SparseLuBwExtra {
            mode: 2,
            seq_or_steps: total_steps as u32,
            u_or_kv: k_v as u32,
            chunk_steps: 256,
            horner_b_tot: b_tot as u32,
            _pad0: 0,
            pso_diag_scale: if buf_diag.is_some() { self.pso_diag_scale.raw } else { std::ptr::null_mut() },
            buf_diag_mont: buf_diag.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            pso_sample_u: std::ptr::null_mut(),
            buf_u_rows: std::ptr::null_mut(),
            buf_u_vals: std::ptr::null_mut(),
            buf_seq_out: std::ptr::null_mut(),
            pso_horner_add: self.pso_horner_add.raw,
            buf_v_rows: buf_v_rows.raw(),
            buf_f_all: buf_f_all.raw(),
            pso_stripe_dcsr3: if self.use_dcsr { self.pso_stripe_dcsr3.raw } else { std::ptr::null_mut() },
            dcsr_a11: if self.use_dcsr { self.a11.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a12: if self.use_dcsr { self.a12.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a21: if self.use_dcsr { self.a21.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
        };

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let pso_l22_unit_ptr = self.pso_l22_unit_wave.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_soa20_bw(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_lu_wave.raw,
                pso_l22_unit_ptr,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                total_steps as u32,
                self.pso_cse_build.raw,
                self.buf_cse_pairs.raw(),
                self.num_cse_pairs as u32,
                (&extra as *const SparseLuBwExtra) as *const c_void,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_soa20_bw (Horner) failed".to_string());
        }
        let out_buf = if ((total_steps - 1) & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_soa::<Q>(out_buf.as_slice(), self.n1, bw, 5))
    }

    /// Round 19 Item 5A: Dense Checkpointed Parallel Horner Evaluator (`mode = 4`, Kernel U11)!
    /// Given free Krylov checkpoint `v_ckpt` (`n1 * b_tot` in `Mont(R=2^192)`) and plain-integer
    /// coefficient slice `f_chunk_plain` (`chunk_steps * bw * b_tot`), evaluates:
    /// `W_hi[:, col] = sum_{d=0}^{chunk_steps-1} (D * S)^{chunk_steps-1-d} * (V_ckpt * f_chunk[d, col, :])`
    /// in `Mont(R=2^192)` — **100% bit-for-bit additive with Sparse-`V` Chunk 0 (`W = W_lo + W_hi mod q`)**!
    #[allow(clippy::too_many_arguments)]
    pub fn run_horner_b_tot_dense_ckpt_unified<const Q: usize>(
        &self,
        b_tot: usize,
        v_ckpt: &[Uint<Q>],
        f_chunk_plain: &[BigUint],
        chunk_steps: usize,
        diag_plain: Option<&[BigUint]>,
        q: &BigUint,
    ) -> Result<Vec<Uint<Q>>, String> {
        let bw = self.b_width;
        if v_ckpt.len() != self.n1 * b_tot {
            return Err(format!("v_ckpt len {} != n1*b_tot {}", v_ckpt.len(), self.n1 * b_tot));
        }
        if f_chunk_plain.len() != chunk_steps * bw * b_tot {
            return Err(format!("f_chunk_plain len {} != {}", f_chunk_plain.len(), chunk_steps * bw * b_tot));
        }
        if chunk_steps == 0 {
            return Ok(vec![Uint::<Q>::ZERO; self.n1 * bw]);
        }
        let zeros_v0 = vec![0u32; self.n1 * bw * 5];
        let buf_v0 = self.ctx.alloc_shared_from_slice(&zeros_v0).ok_or("alloc dense horner v0")?;
        let buf_v1 = self.ctx.alloc_shared::<u32>(self.n1 * bw * 5).ok_or("alloc dense horner v1")?;
        let buf_u = self.ctx.alloc_shared::<u32>((self.k.max(1)) * bw * 5).ok_or("alloc dense horner u")?;
        let buf_fr_tab = self
            .ctx
            .alloc_shared::<u32>(self.num_fr_groups.max(1) * 121 * bw * 5)
            .ok_or("alloc dense horner fr_tab")?;
        let fr3_cse_entries = (self.num_fr3_groups * 13 + self.num_cse_pairs).max(1);
        let buf_fr3_tab = self
            .ctx
            .alloc_shared::<u32>(fr3_cse_entries * bw * 5)
            .ok_or("alloc dense horner fr3_tab")?;

        let buf_diag = if let Some(d) = diag_plain {
            if d.len() != self.n1 {
                return Err(format!("diag_plain len {} != n1 {}", d.len(), self.n1));
            }
            let enc = Self::encode_plain_mont160(d, q);
            Some(self.ctx.alloc_shared_from_slice(&enc).ok_or("alloc dense horner diag")?)
        } else {
            None
        };
        let mut v_ckpt_packed = vec![0u32; self.n1 * b_tot * 5];
        for (idx, u) in v_ckpt.iter().enumerate() {
            let base = idx * 5;
            for w in 0..5usize {
                let qi = w >> 1;
                if qi < Q {
                    let l64 = u.limbs[qi];
                    v_ckpt_packed[base + w] = if (w & 1) == 0 { l64 as u32 } else { (l64 >> 32) as u32 };
                }
            }
        }
        let f_gpu_packed = Self::encode_plain_mont160(f_chunk_plain, q);
        let buf_v_ckpt = self.ctx.alloc_shared_from_slice(&v_ckpt_packed).ok_or("alloc dense horner v_ckpt")?;
        let buf_f_all = self.ctx.alloc_shared_from_slice(&f_gpu_packed).ok_or("alloc dense horner f_all")?;

        let extra = SparseLuBwExtra {
            mode: 4,
            seq_or_steps: chunk_steps as u32,
            u_or_kv: self.n1 as u32,
            chunk_steps: 256,
            horner_b_tot: b_tot as u32,
            _pad0: 0,
            pso_diag_scale: if buf_diag.is_some() { self.pso_diag_scale.raw } else { std::ptr::null_mut() },
            buf_diag_mont: buf_diag.as_ref().map_or(std::ptr::null_mut(), |b| b.raw()),
            pso_sample_u: std::ptr::null_mut(),
            buf_u_rows: std::ptr::null_mut(),
            buf_u_vals: std::ptr::null_mut(),
            buf_seq_out: std::ptr::null_mut(),
            pso_horner_add: self.pso_horner_add_dense.raw,
            buf_v_rows: buf_v_ckpt.raw(),
            buf_f_all: buf_f_all.raw(),
            pso_stripe_dcsr3: if self.use_dcsr { self.pso_stripe_dcsr3.raw } else { std::ptr::null_mut() },
            dcsr_a11: if self.use_dcsr { self.a11.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a12: if self.use_dcsr { self.a12.dcsr_host() } else { SchurDcsrMatHost::default() },
            dcsr_a21: if self.use_dcsr { self.a21.tail.dcsr_host() } else { SchurDcsrMatHost::default() },
        };

        let a11_p = self.a11.tail.raw_ptrs();
        let a12_p = self.a12.raw_ptrs();
        let a21_p = self.a21.tail.raw_ptrs();
        let l22_p = self.l22.raw_ptrs();
        let u22_p = self.u22.raw_ptrs();
        let l_ws_ptr = if self.l_wave_starts.is_empty() { std::ptr::null() } else { self.l_wave_starts.as_ptr() };
        let l_we_ptr = if self.l_wave_ends.is_empty() { std::ptr::null() } else { self.l_wave_ends.as_ptr() };
        let u_ws_ptr = if self.u_wave_starts.is_empty() { std::ptr::null() } else { self.u_wave_starts.as_ptr() };
        let u_we_ptr = if self.u_wave_ends.is_empty() { std::ptr::null() } else { self.u_wave_ends.as_ptr() };
        let pso_l22_unit_ptr = self.pso_l22_unit_wave.as_ref().map_or(std::ptr::null_mut(), |p| p.raw);
        let ok = unsafe {
            dsarho_mtl_run_block16_sparse_lu_soa20_bw(
                self.ctx.raw,
                self.pso_fr_build.raw,
                self.pso_fr3_build.raw,
                self.pso_fr1b_set.raw,
                self.pso_stripe_add.raw,
                self.pso_lu_wave.raw,
                pso_l22_unit_ptr,
                self.pso_sub_a12.raw,
                self.pso_a11_sub_a12.raw,
                self.pso_stripe_dual.raw,
                self.q5.as_ptr(),
                self.r32m5.as_ptr(),
                self.q_inv32,
                a11_p.as_ptr(),
                self.a11.tail.num_stripes as u32,
                self.a11.fr_dense.raw(),
                self.a11.fr3_off.raw(),
                self.a11.fr3_tok.raw(),
                a12_p.as_ptr(),
                self.a12.num_stripes as u32,
                a21_p.as_ptr(),
                self.a21.tail.num_stripes as u32,
                self.a21.fr_dense.raw(),
                self.a21.fr3_off.raw(),
                self.a21.fr3_tok.raw(),
                l22_p.as_ptr(),
                self.buf_l_diag_kind.raw(),
                self.buf_l_diag_inv.raw(),
                self.buf_l_wave_rows.raw(),
                self.num_l_waves as u32,
                l_ws_ptr,
                l_we_ptr,
                u22_p.as_ptr(),
                self.buf_u_diag_kind.raw(),
                self.buf_u_diag_inv.raw(),
                self.buf_u_wave_rows.raw(),
                self.num_u_waves as u32,
                u_ws_ptr,
                u_we_ptr,
                buf_fr_tab.raw(),
                buf_fr3_tab.raw(),
                buf_v0.raw(),
                buf_v1.raw(),
                buf_u.raw(),
                self.n1 as u32,
                self.k as u32,
                self.num_fr_groups as u32,
                self.num_fr3_groups as u32,
                bw as u32,
                chunk_steps as u32,
                self.pso_cse_build.raw,
                self.buf_cse_pairs.raw(),
                self.num_cse_pairs as u32,
                (&extra as *const SparseLuBwExtra) as *const c_void,
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_block16_sparse_lu_soa20_bw (Dense Ckpt Horner) failed".to_string());
        }
        let out_buf = if ((chunk_steps - 1) & 1) == 1 { &buf_v1 } else { &buf_v0 };
        Ok(unpack_uint_vec_soa::<Q>(out_buf.as_slice(), self.n1, bw, 5))
    }
}

// =========================================================================
// Track #3: Metal GPU Dense-Head Accelerators (`Block-16`, L=5 Radix-2^27)
//   - 3a) Method of Four Russians (`k=5` balanced-ternary, 121-entry L2 table)
//   - 3b) Apple7 `simdgroup_matrix<float, 8, 8>` exact 11-bit limb-split GEMM
// =========================================================================

const DENSE_HEAD_MSL: &str = include_str!("dense_head.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseHeadParams {
    q: [u32; 8],
    r_32_mont: [u32; 8],
    q_inv32: u32,
    n_rows: u32,
    num_groups: u32,
    k_dense: u32,
}

pub struct DenseHeadBenchResult {
    pub csr_secs: f64,
    pub csr_gnnz_s: f64,
    pub fr_secs: f64,
    pub fr_gnnz_s: f64,
    pub fr_exact: bool,
    pub fr1b_secs: f64,
    pub fr1b_gnnz_s: f64,
    pub fr1b_exact: bool,
    pub simd_secs: f64,
    pub simd_gnnz_s: f64,
    pub simd_exact: bool,
    pub nnz_head: usize,
    pub fr_group_hits: usize,
}

/// Encode a dense `n_rows x k_dense` `{-1, 0, +1}` hub submatrix (`k_dense <= 128`, multiple of 8,
/// `k_fr = (k_dense / 5) * 5`) and run a live head-to-head exactness + throughput benchmark on M1 Max:
///   1) Direct Radix-2^27 u8-CSR reference (`block16_dense_head_csr_ref`)
///   2) Track #3a: Method of Four Russians `k=5` Balanced-Ternary (`121`-entry L2 table, 0 B TG-SRAM!)
///   2b) Round 13 Step 5A: 1-Byte Fixed-Stride Four Russians `k=5` (`-50%` dense-head CSR bandwidth!)
///   3) Track #3b: Apple7 `simdgroup_matrix<float, 8, 8>` exact 11-bit limb-split hardware GEMM!
pub fn bench_dense_head_b16_ab(
    a_dense: &[i8],
    n_rows: usize,
    k_dense: usize,
    q: &BigUint,
    x_in: &[Uint<3>],
    iters: usize,
) -> Result<DenseHeadBenchResult, String> {
    if k_dense == 0 || k_dense > 128 || (k_dense & 7) != 0 {
        return Err(format!("k_dense must be a multiple of 8 in 8..=128, got {}", k_dense));
    }
    if a_dense.len() != n_rows * k_dense || x_in.len() < k_dense * 16 {
        return Err("dense head buffer dimension mismatch".to_string());
    }
    let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
    let lib = ctx.compile_lib(DENSE_HEAD_MSL)?;
    let pso_csr = ctx.new_pso(&lib, "block16_dense_head_csr_ref")?;
    let pso_fr_build = ctx.new_pso(&lib, "four_russians_build_ternary5_b16")?;
    let pso_fr_spmv = ctx.new_pso(&lib, "block16_four_russians_spmv")?;
    let pso_fr1b_spmv = ctx.new_pso(&lib, "block16_four_russians_dense1b_spmv")?;
    let pso_simd_split = ctx.new_pso(&lib, "simd_split_x_11bit_b16")?;
    let pso_simd_gemm = ctx.new_pso(&lib, "block16_simdgroup_dense_head")?;

    let mut q8 = [0u32; 8];
    for w in 0..5usize {
        let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
        q8[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
    }
    let r32m_big = BigUint::one().shl(192).div_rem(q).1;
    let mut r32m8 = [0u32; 8];
    for w in 0..5usize {
        let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
        r32m8[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
    }
    let q_inv32 = mont_inv32(q8[0]);

    // Build u8-CSR (`pos1`/`neg1`), sparse 2B Four Russians (`fr_off`/`fr_ent`), AND 1B fixed-stride `fr_dense`!
    let num_groups = (k_dense + 4) / 5;
    let mut pos1_off = Vec::with_capacity(n_rows + 1);
    let mut pos1_col = Vec::new();
    let mut neg1_off = Vec::with_capacity(n_rows + 1);
    let mut neg1_col = Vec::new();
    let mut fr_off = Vec::with_capacity(n_rows + 1);
    let mut fr_ent = Vec::new();
    let mut fr_dense = vec![0xFFu8; n_rows * num_groups];
    pos1_off.push(0u32);
    neg1_off.push(0u32);
    fr_off.push(0u32);

    let pow3 = [1u32, 3, 9, 27, 81];
    for r in 0..n_rows {
        let row = &a_dense[r * k_dense..(r + 1) * k_dense];
        for (c, &v) in row.iter().enumerate() {
            if v > 0 {
                pos1_col.push(c as u8);
            } else if v < 0 {
                neg1_col.push(c as u8);
            }
        }
        pos1_off.push(pos1_col.len() as u32);
        neg1_off.push(neg1_col.len() as u32);

        for g in 0..num_groups {
            let mut idx = 0u32;
            let c0 = g * 5;
            for i in 0..5usize {
                let v = if c0 + i < k_dense { row[c0 + i] } else { 0 };
                let digit = if v < 0 { 0u32 } else if v > 0 { 2u32 } else { 1u32 };
                idx += digit * pow3[i];
            }
            if idx != 121u32 {
                let byte_code = if idx > 121u32 {
                    (idx - 122u32) as u8
                } else {
                    ((120u32 - idx) as u8) | 0x80u8
                };
                fr_ent.push(((g as u16) << 8) | (byte_code as u16));
                fr_dense[r * num_groups + g] = byte_code;
            }
        }
        fr_off.push(fr_ent.len() as u32);
    }
    let nnz_head = pos1_col.len() + neg1_col.len();
    let fr_group_hits = fr_ent.len();
    if pos1_col.is_empty() { pos1_col.push(0); }
    if neg1_col.is_empty() { neg1_col.push(0); }
    if fr_ent.is_empty() { fr_ent.push(0); }

    // Pad x_in up to `num_groups * 5` rows so trailing group reads stay strictly in bounds
    let x_rows_pad = (num_groups * 5).max(k_dense);
    let mut x_pad = vec![Uint::<3> { limbs: [0; 3] }; x_rows_pad * 16];
    x_pad[..k_dense * 16].copy_from_slice(&x_in[..k_dense * 16]);
    let packed_x = pack_uint_vec_r27(&x_pad);

    let prm = DenseHeadParams {
        q: q8,
        r_32_mont: r32m8,
        q_inv32,
        n_rows: n_rows as u32,
        num_groups: num_groups as u32,
        k_dense: k_dense as u32,
    };
    let buf_prm = ctx.alloc_shared_from_slice(&[prm]).ok_or("dh prm")?;
    let buf_x = ctx.alloc_shared_from_slice(&packed_x).ok_or("dh x")?;
    let buf_p_off = ctx.alloc_shared_from_slice(&pos1_off).ok_or("dh p_off")?;
    let buf_p_col = ctx.alloc_shared_from_slice(&pos1_col).ok_or("dh p_col")?;
    let buf_n_off = ctx.alloc_shared_from_slice(&neg1_off).ok_or("dh n_off")?;
    let buf_n_col = ctx.alloc_shared_from_slice(&neg1_col).ok_or("dh n_col")?;
    let buf_fr_off = ctx.alloc_shared_from_slice(&fr_off).ok_or("dh fr_off")?;
    let buf_fr_ent = ctx.alloc_shared_from_slice(&fr_ent).ok_or("dh fr_ent")?;
    let buf_fr_dense = ctx.alloc_shared_from_slice(&fr_dense).ok_or("dh fr_dense")?;
    let buf_fr_tab = ctx.alloc_shared::<u32>(num_groups * 121 * 16 * 6).ok_or("dh fr_tab")?;
    let buf_a = ctx.alloc_shared_from_slice(a_dense).ok_or("dh a_dense")?;
    let buf_b_limbs = ctx.alloc_shared::<f32>(15 * k_dense * 16).ok_or("dh b_limbs")?;
    let buf_y_csr = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("dh y_csr")?;
    let buf_y_fr = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("dh y_fr")?;
    let buf_y_fr1b = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("dh y_fr1b")?;
    let buf_y_simd = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("dh y_simd")?;

    let threads_y = (n_rows * 16) as u64;
    let threads_fr_build = (num_groups * 121 * 16) as u64;
    let threads_simd_split = (k_dense * 16) as u64;
    let tgs_simd = ((n_rows as u64) + 7) / 8;

    let bufs_csr = [
        buf_prm.raw(), buf_p_off.raw(), buf_p_col.raw(),
        buf_n_off.raw(), buf_n_col.raw(), buf_x.raw(), buf_y_csr.raw(),
    ];
    let bufs_fr_b = [buf_prm.raw(), buf_x.raw(), buf_fr_tab.raw()];
    let bufs_fr_s = [buf_prm.raw(), buf_fr_off.raw(), buf_fr_ent.raw(), buf_fr_tab.raw(), buf_y_fr.raw()];
    let bufs_fr1b_s = [buf_prm.raw(), buf_fr_dense.raw(), buf_fr_tab.raw(), buf_y_fr1b.raw()];
    let bufs_s_sp = [buf_prm.raw(), buf_x.raw(), buf_b_limbs.raw()];
    let bufs_s_gm = [buf_prm.raw(), buf_a.raw(), buf_b_limbs.raw(), buf_y_simd.raw()];

    // Warmup + exactness run (1 pass of each)
    if !ctx.dispatch_threads_async(&pso_csr, &bufs_csr, None, (threads_y, 1), (256, 1)).wait() {
        return Err("csr ref failed".to_string());
    }
    if !ctx.dispatch_threads_async(&pso_fr_build, &bufs_fr_b, None, (threads_fr_build, 1), (256, 1)).wait() {
        return Err("fr build failed".to_string());
    }
    if !ctx.dispatch_threads_async(&pso_fr_spmv, &bufs_fr_s, None, (threads_y, 1), (256, 1)).wait() {
        return Err("fr spmv failed".to_string());
    }
    if !ctx.dispatch_threads_async(&pso_fr1b_spmv, &bufs_fr1b_s, None, (threads_y, 1), (256, 1)).wait() {
        return Err("fr1b spmv failed".to_string());
    }
    if !ctx.dispatch_threads_async(&pso_simd_split, &bufs_s_sp, None, (threads_simd_split, 1), (128, 1)).wait() {
        return Err("simd split failed".to_string());
    }
    if !ctx.dispatch_threadgroups_async(&pso_simd_gemm, &bufs_s_gm, None, (tgs_simd, 1), (32, 1)).wait() {
        return Err("simd gemm failed".to_string());
    }

    let y_csr_sl = buf_y_csr.as_slice();
    let fr_exact = buf_y_fr.as_slice() == y_csr_sl;
    let fr1b_exact = buf_y_fr1b.as_slice() == y_csr_sl;
    let simd_exact = buf_y_simd.as_slice() == y_csr_sl;

    // Timed head-to-head loops (`iters` steps each)
    let n_it = iters.max(1);
    let t0 = std::time::Instant::now();
    for _ in 0..n_it {
        let _ = ctx.dispatch_threads_async(&pso_csr, &bufs_csr, None, (threads_y, 1), (256, 1)).wait();
    }
    let csr_secs = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    for _ in 0..n_it {
        let _ = ctx.dispatch_threads_async(&pso_fr_build, &bufs_fr_b, None, (threads_fr_build, 1), (256, 1)).wait();
        let _ = ctx.dispatch_threads_async(&pso_fr_spmv, &bufs_fr_s, None, (threads_y, 1), (256, 1)).wait();
    }
    let fr_secs = t1.elapsed().as_secs_f64();

    let t1b = std::time::Instant::now();
    for _ in 0..n_it {
        let _ = ctx.dispatch_threads_async(&pso_fr_build, &bufs_fr_b, None, (threads_fr_build, 1), (256, 1)).wait();
        let _ = ctx.dispatch_threads_async(&pso_fr1b_spmv, &bufs_fr1b_s, None, (threads_y, 1), (256, 1)).wait();
    }
    let fr1b_secs = t1b.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    for _ in 0..n_it {
        let _ = ctx.dispatch_threads_async(&pso_simd_split, &bufs_s_sp, None, (threads_simd_split, 1), (128, 1)).wait();
        let _ = ctx.dispatch_threadgroups_async(&pso_simd_gemm, &bufs_s_gm, None, (tgs_simd, 1), (32, 1)).wait();
    }
    let simd_secs = t2.elapsed().as_secs_f64();

    let total_eff_nnz = (nnz_head as f64) * 16.0 * (n_it as f64);
    Ok(DenseHeadBenchResult {
        csr_secs,
        csr_gnnz_s: total_eff_nnz / csr_secs / 1e9,
        fr_secs,
        fr_gnnz_s: total_eff_nnz / fr_secs / 1e9,
        fr_exact,
        fr1b_secs,
        fr1b_gnnz_s: total_eff_nnz / fr1b_secs / 1e9,
        fr1b_exact,
        simd_secs,
        simd_gnnz_s: total_eff_nnz / simd_secs / 1e9,
        simd_exact,
        nnz_head,
        fr_group_hits,
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TieredFrParamsHost {
    q: [u32; 8],
    r_32_mont: [u32; 8],
    q_inv32: u32,
    n_rows: u32,
    num_g5: u32,
    num_g3: u32,
    g3_col_base: u32,
    num_cse_pairs: u32,
}

pub struct TieredFrBenchResult {
    pub total_nnz: usize,
    pub csr_gnnz_s: f64,
    pub fr5_only_gnnz_s: f64,
    pub fr5_only_exact: bool,
    pub tiered_5_3_gnnz_s: f64,
    pub tiered_5_3_exact: bool,
    pub tiered_cse_gnnz_s: f64,
    pub tiered_cse_exact: bool,
    pub fr5_hits: usize,
    pub fr3_hits: usize,
    pub cse_hits: usize,
    pub tail_nnz_after_cse: usize,
}

/// Round 12 #6a/#6b: Live head-to-head exactness + throughput A/B on a wide Zipfian submatrix (`n_rows x k_wide`):
///   1) Direct `u16`-CSR baseline (`block16_wide_head_csr_ref`)
///   2) `k=5` L2 Four Russians (`cols 0..5*num_g5`) + `u16`-CSR tail
///   3) Tiered `k=5` L2 + `k=3` SLC Four Russians (`cols 5*num_g5..5*num_g5+3*num_g3`) + `u16`-CSR tail
///   4) Tiered `k=5` + `k=3` + Co-Occurrence Column-Pair CSE (`cse_pairs`) + Residual `u16`-CSR!
pub fn bench_tiered_fr_and_cse_b16_ab(
    pos_rows: &[Vec<u16>],
    neg_rows: &[Vec<u16>],
    k_wide: usize,
    num_g5: usize,
    num_g3: usize,
    cse_pairs: &[(u32, u32)],
    q: &BigUint,
    x_in: &[Uint<3>],
    iters: usize,
) -> Result<TieredFrBenchResult, String> {
    let n_rows = pos_rows.len();
    if neg_rows.len() != n_rows || n_rows == 0 || x_in.len() < k_wide * 16 {
        return Err("tiered FR input dimension mismatch".to_string());
    }
    let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU available".to_string())?;
    let lib = ctx.compile_lib(DENSE_HEAD_MSL)?;
    let pso_csr = ctx.new_pso(&lib, "block16_wide_head_csr_ref")?;
    let pso_fr5_b = ctx.new_pso(&lib, "four_russians_build_ternary5_b16")?;
    let pso_fr3_b = ctx.new_pso(&lib, "four_russians_build_ternary3_b16")?;
    let pso_cse_b = ctx.new_pso(&lib, "four_russians_build_cse_pairs_b16")?;
    let pso_tiered = ctx.new_pso(&lib, "block16_four_russians_tiered_spmv")?;

    let mut q8 = [0u32; 8];
    for w in 0..5usize {
        let limb = q.limbs().get(w >> 1).copied().unwrap_or(0);
        q8[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
    }
    let r32m_big = BigUint::one().shl(192).div_rem(q).1;
    let mut r32m8 = [0u32; 8];
    for w in 0..5usize {
        let limb = r32m_big.limbs().get(w >> 1).copied().unwrap_or(0);
        r32m8[w] = if (w & 1) == 0 { limb as u32 } else { (limb >> 32) as u32 };
    }
    let q_inv32 = mont_inv32(q8[0]);

    // 1. Flat u16 CSR reference
    let mut ref_p_off = Vec::with_capacity(n_rows + 1);
    let mut ref_p_col = Vec::new();
    let mut ref_n_off = Vec::with_capacity(n_rows + 1);
    let mut ref_n_col = Vec::new();
    ref_p_off.push(0u32);
    ref_n_off.push(0u32);
    for r in 0..n_rows {
        ref_p_col.extend_from_slice(&pos_rows[r]);
        ref_n_col.extend_from_slice(&neg_rows[r]);
        ref_p_off.push(ref_p_col.len() as u32);
        ref_n_off.push(ref_n_col.len() as u32);
    }
    let total_nnz = ref_p_col.len() + ref_n_col.len();
    if ref_p_col.is_empty() { ref_p_col.push(0); }
    if ref_n_col.is_empty() { ref_n_col.push(0); }

    let g5_end = (num_g5 * 5).min(k_wide);
    let g3_end = (g5_end + num_g3 * 3).min(k_wide);
    let actual_g5 = g5_end / 5;
    let actual_g3 = (g3_end - actual_g5 * 5) / 3;
    let g5_cols = actual_g5 * 5;
    let g3_cols = actual_g3 * 3;
    let g3_hi = g5_cols + g3_cols;

    // Pair lookup table for CSE columns >= g3_hi
    let mut col_to_pair: Vec<Option<(usize, bool)>> = vec![None; k_wide];
    let mut valid_pairs: Vec<[u32; 2]> = Vec::new();
    for &(ca, cb) in cse_pairs {
        let a = ca as usize;
        let b = cb as usize;
        if a >= g3_hi && b >= g3_hi && a < k_wide && b < k_wide && a != b
            && col_to_pair[a].is_none() && col_to_pair[b].is_none()
        {
            let pi = valid_pairs.len();
            col_to_pair[a] = Some((pi, false));
            col_to_pair[b] = Some((pi, true));
            valid_pairs.push([ca, cb]);
        }
    }

    // Helper to encode any subset `(use_g5, use_g3, use_cse)` into tiered GPU buffers
    let build_encoded = |use_g5: bool, use_g3: bool, use_cse: bool| -> (
        Vec<u32>, Vec<u16>, Vec<u32>, Vec<u16>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u16>, Vec<u32>, Vec<u16>, usize, usize, usize, usize
    ) {
        let mut fr5_off = Vec::with_capacity(n_rows + 1);
        let mut fr5_ent = Vec::new();
        let mut fr3_off = Vec::with_capacity(n_rows + 1);
        let mut fr3_ent = Vec::new();
        let mut cse_off = Vec::with_capacity(n_rows + 1);
        let mut cse_ent = Vec::new();
        let mut p_off = Vec::with_capacity(n_rows + 1);
        let mut p_col = Vec::new();
        let mut n_off = Vec::with_capacity(n_rows + 1);
        let mut n_col = Vec::new();
        fr5_off.push(0); fr3_off.push(0); cse_off.push(0); p_off.push(0); n_off.push(0);

        let pow3_5 = [1u32, 3, 9, 27, 81];
        let pow3_3 = [1u32, 3, 9];
        let mut g5_v = vec![0i8; g5_cols];
        let mut g3_v = vec![0i8; g3_cols];
        let mut pair_sa = vec![0i8; valid_pairs.len()];
        let mut pair_sb = vec![0i8; valid_pairs.len()];

        for r in 0..n_rows {
            let mut t5 = Vec::new();
            let mut t3 = Vec::new();
            let mut tp = Vec::new();

            let mut push_entry = |c: usize, sgn: i8| {
                if use_g5 && c < g5_cols && g5_v[c] == 0 {
                    g5_v[c] = sgn;
                    t5.push(c / 5);
                } else if use_g3 && c >= g5_cols && c < g3_hi && g3_v[c - g5_cols] == 0 {
                    g3_v[c - g5_cols] = sgn;
                    t3.push((c - g5_cols) / 3);
                } else if use_cse && c >= g3_hi {
                    if let Some((pi, is_b)) = col_to_pair[c] {
                        let slot = if is_b { &mut pair_sb[pi] } else { &mut pair_sa[pi] };
                        if *slot == 0 {
                            *slot = sgn;
                            tp.push(pi);
                            return;
                        }
                    }
                    if sgn > 0 { p_col.push(c as u16); } else { n_col.push(c as u16); }
                } else if sgn > 0 {
                    p_col.push(c as u16);
                } else {
                    n_col.push(c as u16);
                }
            };
            for &c in &pos_rows[r] { push_entry(c as usize, 1); }
            for &c in &neg_rows[r] { push_entry(c as usize, -1); }

            t5.sort_unstable(); t5.dedup();
            for g in t5 {
                let mut idx = 0u32;
                for i in 0..5 {
                    let v = g5_v[g * 5 + i]; g5_v[g * 5 + i] = 0;
                    let d = if v < 0 { 0 } else if v > 0 { 2 } else { 1 };
                    idx += d * pow3_5[i];
                }
                if idx != 121 {
                    let code = if idx > 121 { (idx - 122) as u16 } else { ((120 - idx) as u16) | 0x80 };
                    fr5_ent.push(((g as u16) << 8) | code);
                }
            }
            t3.sort_unstable(); t3.dedup();
            for g in t3 {
                let mut idx = 0u32;
                for i in 0..3 {
                    let v = g3_v[g * 3 + i]; g3_v[g * 3 + i] = 0;
                    let d = if v < 0 { 0 } else if v > 0 { 2 } else { 1 };
                    idx += d * pow3_3[i];
                }
                if idx != 13 {
                    let code = if idx > 13 { (idx - 14) as u16 } else { ((12 - idx) as u16) | 0x10 };
                    fr3_ent.push(((g as u16) << 5) | code);
                }
            }
            tp.sort_unstable(); tp.dedup();
            for pi in tp {
                let sa = pair_sa[pi]; pair_sa[pi] = 0;
                let sb = pair_sb[pi]; pair_sb[pi] = 0;
                if sa != 0 && sb != 0 {
                    // Both columns present -> collapse 2 gathers into 1 CSE entry!
                    let (sgn_bit, is_diff) = match (sa > 0, sb > 0) {
                        (true, true) => (0u32, 0u32),   // +(x_a + x_b)
                        (false, false) => (1u32, 0u32), // -(x_a + x_b)
                        (true, false) => (0u32, 1u32),  // +(x_a - x_b)
                        (false, true) => (1u32, 1u32),  // -(x_a - x_b)
                    };
                    cse_ent.push(((pi as u32) << 2) | (sgn_bit << 1) | is_diff);
                } else if sa != 0 {
                    let ca = valid_pairs[pi][0] as u16;
                    if sa > 0 { p_col.push(ca); } else { n_col.push(ca); }
                } else if sb != 0 {
                    let cb = valid_pairs[pi][1] as u16;
                    if sb > 0 { p_col.push(cb); } else { n_col.push(cb); }
                }
            }
            fr5_off.push(fr5_ent.len() as u32);
            fr3_off.push(fr3_ent.len() as u32);
            cse_off.push(cse_ent.len() as u32);
            p_off.push(p_col.len() as u32);
            n_off.push(n_col.len() as u32);
        }
        let h5 = fr5_ent.len();
        let h3 = fr3_ent.len();
        let hc = cse_ent.len();
        let t_nnz = p_col.len() + n_col.len();
        if fr5_ent.is_empty() { fr5_ent.push(0); }
        if fr3_ent.is_empty() { fr3_ent.push(0); }
        if cse_ent.is_empty() { cse_ent.push(0); }
        if p_col.is_empty() { p_col.push(0); }
        if n_col.is_empty() { n_col.push(0); }
        (fr5_off, fr5_ent, fr3_off, fr3_ent, cse_off, cse_ent, p_off, p_col, n_off, n_col, h5, h3, hc, t_nnz)
    };

    let packed_x = pack_uint_vec_r27(&x_in[..k_wide * 16]);
    let buf_x = ctx.alloc_shared_from_slice(&packed_x).ok_or("tfr x")?;
    let buf_y_ref = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("tfr y_ref")?;
    let buf_y_out = ctx.alloc_shared::<u32>(n_rows * 16 * 6).ok_or("tfr y_out")?;
    let buf_fr5_tab = ctx.alloc_shared::<u32>(actual_g5.max(1) * 121 * 16 * 6).ok_or("tfr tab5")?;
    let buf_fr3_tab = ctx.alloc_shared::<u32>(actual_g3.max(1) * 13 * 16 * 6).ok_or("tfr tab3")?;
    let pairs_alloc: Vec<[u32; 2]> = if valid_pairs.is_empty() { vec![[0, 0]] } else { valid_pairs.clone() };
    let buf_pairs = ctx.alloc_shared_from_slice(&pairs_alloc).ok_or("tfr pairs")?;
    let buf_cse_tab = ctx.alloc_shared::<u32>(pairs_alloc.len() * 2 * 16 * 6).ok_or("tfr tab_cse")?;

    let dh_prm = DenseHeadParams {
        q: q8,
        r_32_mont: r32m8,
        q_inv32,
        n_rows: n_rows as u32,
        num_groups: actual_g5 as u32,
        k_dense: g5_cols as u32,
    };
    let t_prm = TieredFrParamsHost {
        q: q8,
        r_32_mont: r32m8,
        q_inv32,
        n_rows: n_rows as u32,
        num_g5: actual_g5 as u32,
        num_g3: actual_g3 as u32,
        g3_col_base: g5_cols as u32,
        num_cse_pairs: valid_pairs.len() as u32,
    };
    let buf_dh_prm = ctx.alloc_shared_from_slice(&[dh_prm]).ok_or("tfr dh_prm")?;
    let buf_t_prm = ctx.alloc_shared_from_slice(&[t_prm]).ok_or("tfr t_prm")?;

    let buf_rp_off = ctx.alloc_shared_from_slice(&ref_p_off).ok_or("tfr rp_off")?;
    let buf_rp_col = ctx.alloc_shared_from_slice(&ref_p_col).ok_or("tfr rp_col")?;
    let buf_rn_off = ctx.alloc_shared_from_slice(&ref_n_off).ok_or("tfr rn_off")?;
    let buf_rn_col = ctx.alloc_shared_from_slice(&ref_n_col).ok_or("tfr rn_col")?;

    let threads_y = (n_rows * 16) as u64;
    let threads_b5 = (actual_g5 * 121 * 16) as u64;
    let threads_b3 = (actual_g3 * 13 * 16) as u64;
    let threads_bc = (valid_pairs.len() * 2 * 16) as u64;
    let n_it = iters.max(1);
    let total_eff_nnz = (total_nnz as f64) * 16.0 * (n_it as f64);

    // 1. Direct u16 CSR reference
    let bufs_ref = [
        buf_t_prm.raw(), buf_rp_off.raw(), buf_rp_col.raw(),
        buf_rn_off.raw(), buf_rn_col.raw(), buf_x.raw(), buf_y_ref.raw(),
    ];
    let _ = ctx.dispatch_threads_async(&pso_csr, &bufs_ref, None, (threads_y, 1), (256, 1)).wait();
    let t0 = std::time::Instant::now();
    for _ in 0..n_it {
        let _ = ctx.dispatch_threads_async(&pso_csr, &bufs_ref, None, (threads_y, 1), (256, 1)).wait();
    }
    let csr_gnnz_s = total_eff_nnz / t0.elapsed().as_secs_f64() / 1e9;

    // Helper to time & verify each tiered configuration
    let run_cfg = |use_g5: bool, use_g3: bool, use_cse: bool| -> Result<(f64, bool, usize, usize, usize, usize), String> {
        let (f5o, f5e, f3o, f3e, cso, cse, po, pc, no, nc, h5, h3, hc, t_nnz) =
            build_encoded(use_g5, use_g3, use_cse);
        let b_f5o = ctx.alloc_shared_from_slice(&f5o).ok_or("b_f5o")?;
        let b_f5e = ctx.alloc_shared_from_slice(&f5e).ok_or("b_f5e")?;
        let b_f3o = ctx.alloc_shared_from_slice(&f3o).ok_or("b_f3o")?;
        let b_f3e = ctx.alloc_shared_from_slice(&f3e).ok_or("b_f3e")?;
        let b_cso = ctx.alloc_shared_from_slice(&cso).ok_or("b_cso")?;
        let b_cse = ctx.alloc_shared_from_slice(&cse).ok_or("b_cse")?;
        let b_po = ctx.alloc_shared_from_slice(&po).ok_or("b_po")?;
        let b_pc = ctx.alloc_shared_from_slice(&pc).ok_or("b_pc")?;
        let b_no = ctx.alloc_shared_from_slice(&no).ok_or("b_no")?;
        let b_nc = ctx.alloc_shared_from_slice(&nc).ok_or("b_nc")?;
        let bufs_b5 = [buf_dh_prm.raw(), buf_x.raw(), buf_fr5_tab.raw()];
        let bufs_b3 = [buf_t_prm.raw(), buf_x.raw(), buf_fr3_tab.raw()];
        let bufs_bc = [buf_t_prm.raw(), buf_x.raw(), buf_pairs.raw(), buf_cse_tab.raw()];
        let bufs_sp = [
            buf_t_prm.raw(), b_f5o.raw(), b_f5e.raw(), buf_fr5_tab.raw(),
            b_f3o.raw(), b_f3e.raw(), buf_fr3_tab.raw(),
            b_cso.raw(), b_cse.raw(), buf_cse_tab.raw(),
            b_po.raw(), b_pc.raw(), b_no.raw(), b_nc.raw(),
            buf_x.raw(), buf_y_out.raw(),
        ];
        // Warmup + exactness check
        if use_g5 && threads_b5 > 0 {
            let _ = ctx.dispatch_threads_async(&pso_fr5_b, &bufs_b5, None, (threads_b5, 1), (256, 1)).wait();
        }
        if use_g3 && threads_b3 > 0 {
            let _ = ctx.dispatch_threads_async(&pso_fr3_b, &bufs_b3, None, (threads_b3, 1), (256, 1)).wait();
        }
        if use_cse && threads_bc > 0 {
            let _ = ctx.dispatch_threads_async(&pso_cse_b, &bufs_bc, None, (threads_bc, 1), (256, 1)).wait();
        }
        let _ = ctx.dispatch_threads_async(&pso_tiered, &bufs_sp, None, (threads_y, 1), (256, 1)).wait();
        let exact = buf_y_out.as_slice() == buf_y_ref.as_slice();

        let ts = std::time::Instant::now();
        for _ in 0..n_it {
            if use_g5 && threads_b5 > 0 {
                let _ = ctx.dispatch_threads_async(&pso_fr5_b, &bufs_b5, None, (threads_b5, 1), (256, 1)).wait();
            }
            if use_g3 && threads_b3 > 0 {
                let _ = ctx.dispatch_threads_async(&pso_fr3_b, &bufs_b3, None, (threads_b3, 1), (256, 1)).wait();
            }
            if use_cse && threads_bc > 0 {
                let _ = ctx.dispatch_threads_async(&pso_cse_b, &bufs_bc, None, (threads_bc, 1), (256, 1)).wait();
            }
            let _ = ctx.dispatch_threads_async(&pso_tiered, &bufs_sp, None, (threads_y, 1), (256, 1)).wait();
        }
        let gnnz = total_eff_nnz / ts.elapsed().as_secs_f64() / 1e9;
        Ok((gnnz, exact, h5, h3, hc, t_nnz))
    };

    let (fr5_only_gnnz_s, fr5_only_exact, _, _, _, _) = run_cfg(true, false, false)?;
    let (tiered_5_3_gnnz_s, tiered_5_3_exact, _, _, _, _) = run_cfg(true, true, false)?;
    let (tiered_cse_gnnz_s, tiered_cse_exact, fr5_hits, fr3_hits, cse_hits, tail_nnz_after_cse) =
        run_cfg(true, true, !valid_pairs.is_empty())?;

    Ok(TieredFrBenchResult {
        total_nnz,
        csr_gnnz_s,
        fr5_only_gnnz_s,
        fr5_only_exact,
        tiered_5_3_gnnz_s,
        tiered_5_3_exact,
        tiered_cse_gnnz_s,
        tiered_cse_exact,
        fr5_hits,
        fr3_hits,
        cse_hits,
        tail_nnz_after_cse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix27_pack_unpack_roundtrip() {
        // Test full 160-bit boundary values (all-0, all-1, alternating bit patterns, random 160b limbs)
        let samples = vec![
            Uint::<3> { limbs: [0, 0, 0] },
            Uint::<3> { limbs: [u64::MAX, u64::MAX, 0xFFFF_FFFF] },
            Uint::<3> { limbs: [0x07FF_FFFF_07FF_FFFF, 0xAAAA_5555_1234_5678, 0x8000_0001] },
            Uint::<3> { limbs: [1, 1 << 63, 0x7FFF_FFFF] },
            Uint::<3> { limbs: [0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF, 0xDEAD_BEEF] },
        ];
        let packed = pack_uint_vec_r27(&samples);
        assert_eq!(packed.len(), samples.len() * 6);
        for (i, &limb) in packed.iter().enumerate() {
            if i % 6 < 5 {
                assert!(limb < (1u32 << 27), "r27 limb {} out of 27-bit range: {:#x}", i, limb);
            } else {
                assert!(limb < (1u32 << 25), "r27 top limb {} out of 25-bit range: {:#x}", i, limb);
            }
        }
        let unpacked = unpack_uint_vec_r27::<3>(&packed, samples.len());
        assert_eq!(unpacked, samples, "Radix-27 pack/unpack 160-bit roundtrip mismatch!");
    }

    #[test]
    fn test_gpu_block16_implicit_schur_wavefront_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Build a 160-bit prime q and realistic sparse matrix M0 with +1, -1, and general entries!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x5C40_160B);
        let q_minus_1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0x5C40_9999_0016);
        let n = 256usize;
        let m = 280usize;
        let mut rows = Vec::with_capacity(m);
        for _ in 0..m {
            let mut cols = Vec::with_capacity(12);
            for _ in 0..4 { cols.push((rng.next_u64() as usize) % 32); }
            for _ in 0..7 { cols.push(32 + ((rng.next_u64() as usize) % (n - 34))); }
            cols.push(n - 1);
            cols.sort_unstable();
            cols.dedup();
            let mut row = Vec::with_capacity(cols.len());
            for &c in &cols {
                let coeff = if c == n - 1 {
                    BigUint::from_u64((rng.next_u64() % 999_983) + 2)
                } else {
                    let u = rng.next_u64() % 5;
                    if u == 0 {
                        BigUint::from_u64(2) // forces general diag_inv[r] pivot testing!
                    } else if u == 1 {
                        BigUint::from_u64(3)
                    } else if (u & 1) == 0 {
                        BigUint::one()
                    } else {
                        q_minus_1.clone()
                    }
                };
                row.push((c, coeff));
            }
            rows.push(row);
        }
        let (fac, _) = crate::nfs::filter::extract_implicit_schur_best(&rows, n, 2, 32, &q);
        assert!(fac.k >= 64, "expected >= 64 factored L22 rows, got {}", fac.k);
        let eng = MetalImplicitSchurB16::new(&fac, &q).expect("MetalImplicitSchurB16::new failed");

        // Random Block-16 initial matrix V0 (n1 x 16) in [0, q)
        let mut v0 = Vec::with_capacity(fac.n1 * 16);
        for _ in 0..(fac.n1 * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            v0.push(Uint { limbs });
        }
        // Run 3 full GPU Implicit Schur steps (`V3 = S^3 * V0`) in BOTH standard AND Fused Four-Russians modes!
        let gpu_v3 = eng.apply_steps_b16(&v0, 3).expect("GPU Schur apply_steps_b16 failed");
        let gpu_v3_fr = eng.apply_steps_b16_fused_fr(&v0, 3).expect("GPU Fused-FR Schur failed");
        assert_eq!(gpu_v3_fr, gpu_v3, "Fused Four-Russians Implicit Schur != Standard Implicit Schur!");

        // Verify ALL 16 columns bit-exact against CPU `fac.apply_schur_vec` iterated 3 times!
        for col in 0..16usize {
            let mut cpu_v: Vec<BigUint> = (0..fac.n1)
                .map(|r| BigUint::from_limbs_slice(&v0[r * 16 + col].limbs))
                .collect();
            for _ in 0..3 {
                let next = fac.apply_schur_vec(&cpu_v, &q);
                cpu_v = next[..fac.n1].to_vec();
            }
            for r in 0..fac.n1 {
                let gpu_big = BigUint::from_limbs_slice(&gpu_v3[r * 16 + col].limbs);
                assert_eq!(
                    gpu_big, cpu_v[r],
                    "GPU Block-16 Implicit Schur mismatch at row={} col={}!",
                    r, col
                );
            }
        }
    }

    #[test]
    fn test_gpu_four_russians_and_simdgroup_dense_head_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x4F20_51BD);
        let mut rng = crate::Rng::from_seed(0x4F20_9876_0128);
        let n_rows = 512usize;
        let k_dense = 128usize;
        // Realistic Zipfian dense head (35-65% density in {-1, 0, +1})!
        let mut a_dense = vec![0i8; n_rows * k_dense];
        for r in 0..n_rows {
            for c in 0..k_dense {
                let thresh = if c < 32 { 65 } else if c < 64 { 50 } else { 35 };
                let u = rng.next_u64() % 100;
                if u < thresh {
                    a_dense[r * k_dense + c] = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                }
            }
        }
        let mut x_in = Vec::with_capacity(k_dense * 16);
        for _ in 0..(k_dense * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            x_in.push(Uint { limbs });
        }
        let res = bench_dense_head_b16_ab(&a_dense, n_rows, k_dense, &q, &x_in, 2)
            .expect("bench_dense_head_b16_ab failed");
        assert!(res.fr_exact, "Method of Four Russians (k=5 ternary) output != exact CSR ref!");
        assert!(res.fr1b_exact, "1-Byte Fixed-Stride Four Russians (k=5) output != exact CSR ref!");
        assert!(res.simd_exact, "Apple7 simdgroup_matrix<float,8,8> (11-bit limb) output != exact CSR ref!");
    }

    #[test]
    fn test_gpu_schur_unified_soa20_1bfr5_snake_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Part A: Small realistic matrix with +1, -1, general oth coeffs & general diag_inv (1 stripe)
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x50A2_01B5);
        let q_m1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0x50A2_01B5_1305);
        let n = 256usize;
        let m = 280usize;
        let mut rows = Vec::with_capacity(m);
        for _ in 0..m {
            let mut cols = Vec::with_capacity(12);
            for _ in 0..4 { cols.push((rng.next_u64() as usize) % 32); }
            for _ in 0..7 { cols.push(32 + ((rng.next_u64() as usize) % (n - 34))); }
            cols.push(n - 1);
            cols.sort_unstable();
            cols.dedup();
            let mut row = Vec::with_capacity(cols.len());
            for &c in &cols {
                let coeff = if c == n - 1 {
                    BigUint::from_u64((rng.next_u64() % 999_983) + 2)
                } else {
                    match rng.next_u64() % 5 {
                        0 => BigUint::from_u64(2),
                        1 => BigUint::from_u64(3),
                        2 | 4 => BigUint::one(),
                        _ => q_m1.clone(),
                    }
                };
                row.push((c, coeff));
            }
            rows.push(row);
        }
        let (fac, _) = crate::nfs::filter::extract_implicit_schur_best(&rows, n, 2, 32, &q);
        let eng_ref = MetalImplicitSchurB16::new(&fac, &q).expect("ref schur");
        let eng_uni = MetalImplicitSchurUnifiedB16::new(&fac, &q).expect("uni schur");
        let mut v0 = Vec::with_capacity(fac.n1 * 16);
        for _ in 0..(fac.n1 * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            v0.push(Uint { limbs });
        }
        let ref_v3 = eng_ref.apply_steps_b16(&v0, 3).expect("ref 3 steps");
        let uni_v3 = eng_uni.apply_steps_b16_unified(&v0, 3).expect("uni 3 steps");
        assert_eq!(uni_v3, ref_v3, "Unified Row-SoA20 1B-FR5 Schur != Reference on 1-stripe matrix!");

        // Part B: Multi-stripe (> 65,536 cols on BOTH A11/A21 AND A12!) exercising 2D-Snake stripe_add!
        let n1_big = 70_000usize;
        let k_big = 70_000usize;
        let mut a11 = Vec::with_capacity(n1_big);
        let mut a12 = Vec::with_capacity(n1_big);
        let c5 = BigUint::from_u64(5);
        for r in 0..n1_big {
            let mut r11 = Vec::with_capacity(14);
            for h in 0..20usize {
                if (rng.next_u64() % 3) == 0 {
                    r11.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            // Stripe 0 + Stripe 1 (> 65536) + general oth
            r11.push((125 + ((rng.next_u64() as usize) % 65_000), BigUint::one()));
            r11.push((65_536 + ((rng.next_u64() as usize) % (n1_big - 65_536)), q_m1.clone()));
            r11.push((65_536 + ((rng.next_u64() as usize) % (n1_big - 65_536)), BigUint::one()));
            if (r & 15) == 0 {
                r11.push((65_536 + (r % (n1_big - 65_536)), c5.clone()));
            }
            let mut r12 = Vec::with_capacity(4);
            r12.push(((rng.next_u64() as usize) % 65_536, BigUint::one()));
            r12.push((65_536 + ((rng.next_u64() as usize) % (k_big - 65_536)), q_m1.clone()));
            r12.push((65_536 + ((rng.next_u64() as usize) % (k_big - 65_536)), BigUint::one()));
            if (r & 31) == 0 {
                r12.push((65_536 + (r % (k_big - 65_536)), c5.clone()));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let n_waves = 4usize;
        let w_sz = k_big / n_waves;
        let mut wave_ranges = Vec::with_capacity(n_waves);
        let mut a21 = Vec::with_capacity(k_big);
        let mut l22_off = Vec::with_capacity(k_big);
        let mut l22_diag_neg = Vec::with_capacity(k_big);
        let mut l22_diag_inv = Vec::with_capacity(k_big);
        let inv3 = BigUint::from_u64(3).ext_gcd_mod(&q).1;
        for w in 0..n_waves {
            let ws = w * w_sz;
            let we = if w + 1 == n_waves { k_big } else { (w + 1) * w_sz };
            wave_ranges.push((ws, we));
            for i in ws..we {
                let mut r21 = Vec::with_capacity(10);
                for h in 0..15usize {
                    if (rng.next_u64() % 3) == 0 {
                        r21.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
                r21.push((125 + ((rng.next_u64() as usize) % 65_000), q_m1.clone()));
                r21.push((65_536 + ((rng.next_u64() as usize) % (n1_big - 65_536)), BigUint::one()));
                let mut r22 = Vec::new();
                if ws > 0 {
                    r22.push(((rng.next_u64() as usize) % ws, BigUint::one()));
                    r22.push(((rng.next_u64() as usize) % ws, q_m1.clone()));
                    if (i & 31) == 0 {
                        r22.push(((rng.next_u64() as usize) % ws, c5.clone()));
                    }
                }
                a21.push(r21);
                l22_off.push(r22);
                l22_diag_neg.push((i & 1) == 1);
                l22_diag_inv.push(if (i & 15) == 0 { Some(inv3.clone()) } else { None });
            }
        }
        let fac_big = crate::nfs::filter::ImplicitSchurFactorization {
            num_orig_rows: n1_big + k_big,
            num_orig_cols: n1_big + k_big,
            m1: n1_big,
            n1: n1_big,
            k: k_big,
            c1_to_orig: (0..n1_big).collect(),
            c2_to_orig: (n1_big..(n1_big + k_big)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            l22_diag_neg,
            l22_diag_inv,
            wave_ranges,
        };
        let eng_big_ref = MetalImplicitSchurB16::new(&fac_big, &q).expect("big ref");
        let eng_big_uni = MetalImplicitSchurUnifiedB16::new(&fac_big, &q).expect("big uni");
        let mut v0_big = Vec::with_capacity(n1_big * 16);
        let mont_q = MontCtx::<3>::new(&q);
        for i in 0..(n1_big * 16) {
            v0_big.push(if (i % 3) == 0 { mont_q.one } else { mont_q.r2 });
        }
        let big_ref = eng_big_ref.apply_steps_b16(&v0_big, 3).expect("big ref steps");
        let big_uni = eng_big_uni.apply_steps_b16_unified(&v0_big, 3).expect("big uni steps");
        assert_eq!(big_uni, big_ref, "Unified 2-stripe 2D-Snake Row-SoA20 1B-FR5 Schur != Reference!");
        eprintln!(
            "[GPU Unified Schur Exact] 1-stripe (n1={}) & 2-stripe 2D-Snake (n1={}, k={}): 3 steps x 16 lanes = 100% BIT-EXACT!",
            fac.n1, n1_big, k_big
        );
    }

    #[test]
    fn test_gpu_block16_sparse_lu_schur_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x5C40_1205);
        let q_minus_1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0x5C40_1205_0016);
        let n = 256usize;
        let m = 280usize;
        let mut rows = Vec::with_capacity(m);
        for _ in 0..m {
            let mut cols = Vec::with_capacity(12);
            for _ in 0..4 { cols.push((rng.next_u64() as usize) % 32); }
            for _ in 0..6 { cols.push(32 + ((rng.next_u64() as usize) % (n - 34))); }
            cols.push(n - 1);
            cols.sort_unstable();
            cols.dedup();
            let mut row = Vec::with_capacity(cols.len());
            for &c in &cols {
                let coeff = if c == n - 1 {
                    BigUint::from_u64((rng.next_u64() % 999_983) + 2)
                } else {
                    let u = rng.next_u64() % 6;
                    if u == 0 {
                        BigUint::from_u64(2)
                    } else if u == 1 {
                        BigUint::from_u64(5)
                    } else if (u & 1) == 0 {
                        BigUint::one()
                    } else {
                        q_minus_1.clone()
                    }
                };
                row.push((c, coeff));
            }
            rows.push(row);
        }
        // Force genuine Markowitz fill (L22 AND U22 non-trivial waves + general diag_inv!)
        let fac = crate::nfs::filter::extract_sparse_lu_schur_factorization(&rows, n, 2, 0.12, 24, 16, 32, &q);
        assert!(fac.k >= 64, "expected >= 64 factored M22 rows, got {}", fac.k);
        let eng = MetalSparseLuSchurB16::new(&fac, &q).expect("MetalSparseLuSchurB16::new failed");
        let mut v0 = Vec::with_capacity(fac.n1 * 16);
        for _ in 0..(fac.n1 * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            v0.push(Uint { limbs });
        }
        let gpu_v3 = eng.apply_steps_b16_fused_fr(&v0, 3).expect("GPU Sparse-LU Schur failed");
        for col in 0..16usize {
            let mut cpu_v: Vec<BigUint> = (0..fac.n1)
                .map(|r| BigUint::from_limbs_slice(&v0[r * 16 + col].limbs))
                .collect();
            for _ in 0..3 {
                let next = fac.apply_schur_vec(&cpu_v, &q);
                cpu_v = next[..fac.n1].to_vec();
            }
            for r in 0..fac.n1 {
                let gpu_big = BigUint::from_limbs_slice(&gpu_v3[r * 16 + col].limbs);
                assert_eq!(
                    gpu_big, cpu_v[r],
                    "GPU Block-16 Sparse-LU Schur mismatch at row={} col={}!",
                    r, col
                );
            }
        }
        eprintln!(
            "[GPU Sparse-LU Schur Exact] n={} -> n1={} k={} (l_w={}, u_w={}) 3 steps x 16 lanes = 100% BIT-EXACT!",
            n, fac.n1, fac.k, eng.num_l_waves, eng.num_u_waves
        );
    }

    #[test]
    fn test_gpu_sparse_lu_unified_soa20_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Part A: Real Markowitz Sparse-LU (L22*U22 + general diag_inv) 1-stripe bit-exactness vs reference!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x50A2_1402);
        let q_m1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0x50A2_1402_0016);
        let n = 256usize;
        let m = 280usize;
        let mut rows = Vec::with_capacity(m);
        for _ in 0..m {
            let mut cols = Vec::with_capacity(12);
            for _ in 0..4 { cols.push((rng.next_u64() as usize) % 32); }
            for _ in 0..6 { cols.push(32 + ((rng.next_u64() as usize) % (n - 34))); }
            cols.push(n - 1);
            cols.sort_unstable();
            cols.dedup();
            let mut row = Vec::with_capacity(cols.len());
            for &c in &cols {
                let coeff = if c == n - 1 {
                    BigUint::from_u64((rng.next_u64() % 999_983) + 2)
                } else {
                    match rng.next_u64() % 6 {
                        0 => BigUint::from_u64(2),
                        1 => BigUint::from_u64(5),
                        2 | 4 => BigUint::one(),
                        _ => q_m1.clone(),
                    }
                };
                row.push((c, coeff));
            }
            rows.push(row);
        }
        let fac = crate::nfs::filter::extract_sparse_lu_schur_factorization(&rows, n, 2, 0.12, 24, 16, 32, &q);
        let eng_ref = MetalSparseLuSchurB16::new(&fac, &q).expect("ref lu");
        let eng_uni = MetalSparseLuSchurUnifiedB16::new(&fac, &q).expect("uni lu");
        let mut v0 = Vec::with_capacity(fac.n1 * 16);
        for _ in 0..(fac.n1 * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            v0.push(Uint { limbs });
        }
        let ref_v3 = eng_ref.apply_steps_b16_fused_fr(&v0, 3).expect("ref lu 3 steps");
        let uni_v3 = eng_uni.apply_steps_b16_unified(&v0, 3).expect("uni lu 3 steps");
        assert_eq!(uni_v3, ref_v3, "Unified Row-SoA20 Fused A11-A12 Sparse-LU != Reference (1-stripe)!");

        // Part B: 2-stripe (> 65,536 cols on BOTH A11 AND A12!) exercising Fused A11-A12 + Dual-Stripe + L22*U22!
        let n1_big = 70_000usize;
        let k_big = 70_000usize;
        let c5 = BigUint::from_u64(5);
        let inv3 = BigUint::from_u64(3).ext_gcd_mod(&q).1;
        let mut a11 = Vec::with_capacity(n1_big);
        let mut a12 = Vec::with_capacity(n1_big);
        for r in 0..n1_big {
            let mut r11 = Vec::with_capacity(10);
            for h in 0..15usize {
                if (rng.next_u64() % 3) == 0 {
                    r11.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            r11.push((125 + ((rng.next_u64() as usize) % 65_000), BigUint::one()));
            r11.push((65_536 + ((rng.next_u64() as usize) % (n1_big - 65_536)), q_m1.clone()));
            if (r & 15) == 0 {
                r11.push((65_536 + (r % (n1_big - 65_536)), c5.clone()));
            }
            let mut r12 = Vec::with_capacity(4);
            r12.push(((rng.next_u64() as usize) % 65_536, BigUint::one()));
            r12.push((65_536 + ((rng.next_u64() as usize) % (k_big - 65_536)), q_m1.clone()));
            if (r & 31) == 0 {
                r12.push((65_536 + (r % (k_big - 65_536)), c5.clone()));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let n_lw = 4usize;
        let lw_sz = k_big / n_lw;
        let mut l_waves = Vec::with_capacity(n_lw);
        let mut a21 = Vec::with_capacity(k_big);
        let mut l22_off = Vec::with_capacity(k_big);
        let mut u22_off = vec![Vec::new(); k_big];
        let mut u22_diag_inv = Vec::with_capacity(k_big);
        for w in 0..n_lw {
            let ws = w * lw_sz;
            let we = if w + 1 == n_lw { k_big } else { (w + 1) * lw_sz };
            l_waves.push((ws..we).collect::<Vec<usize>>());
            for i in ws..we {
                let mut r21 = Vec::with_capacity(8);
                for h in 0..10usize {
                    if (rng.next_u64() % 3) == 0 {
                        r21.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
                r21.push((125 + ((rng.next_u64() as usize) % 65_000), q_m1.clone()));
                r21.push((65_536 + ((rng.next_u64() as usize) % (n1_big - 65_536)), BigUint::one()));
                let mut rl = Vec::new();
                if ws > 0 {
                    rl.push(((rng.next_u64() as usize) % ws, BigUint::one()));
                    if (i & 15) == 0 { rl.push(((rng.next_u64() as usize) % ws, c5.clone())); }
                }
                a21.push(r21);
                l22_off.push(rl);
                u22_diag_inv.push(if (i & 15) == 0 { inv3.clone() } else if (i & 1) == 1 { q_m1.clone() } else { BigUint::one() });
            }
        }
        // Build 2 backward U22 waves: wave 0 = upper half (empty off-diag), wave 1 = lower half referencing upper half!
        let half_k = k_big / 2;
        for i in 0..half_k {
            if (i & 3) == 0 {
                let target = half_k + ((rng.next_u64() as usize) % (k_big - half_k));
                u22_off[i].push((target, if (i & 4) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
        }
        let u_waves = vec![(half_k..k_big).collect::<Vec<usize>>(), (0..half_k).collect::<Vec<usize>>()];
        let fac_big = crate::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1_big + k_big,
            num_orig_cols: n1_big + k_big,
            m1: n1_big,
            n1: n1_big,
            k: k_big,
            c1_to_orig: (0..n1_big).collect(),
            c2_to_orig: (n1_big..(n1_big + k_big)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            u22_off,
            u22_diag_inv,
            l_waves,
            u_waves,
        };
        let eng_big_ref = MetalSparseLuSchurB16::new(&fac_big, &q).expect("big lu ref");
        let eng_big_uni = MetalSparseLuSchurUnifiedB16::new(&fac_big, &q).expect("big lu uni");
        let mont_q = MontCtx::<3>::new(&q);
        let v0_big: Vec<Uint<3>> = (0..(n1_big * 16))
            .map(|i| if (i % 3) == 0 { mont_q.one } else { mont_q.r2 })
            .collect();
        let big_ref = eng_big_ref.apply_steps_b16_fused_fr(&v0_big, 3).expect("big lu ref 3 steps");
        let big_uni = eng_big_uni.apply_steps_b16_unified(&v0_big, 3).expect("big lu uni 3 steps");
        assert_eq!(big_uni, big_ref, "Unified 2-stripe Fused A11-A12 + Dual-Stripe Sparse-LU != Reference!");
        eprintln!(
            "[GPU Unified Sparse-LU Exact] 1-stripe (n1={}) & 2-stripe Fused+Dual (n1={}, k={}): 3 steps x 16 lanes = 100% BIT-EXACT!",
            fac.n1, n1_big, k_big
        );
    }

    #[test]
    fn test_gpu_tiered_four_russians_and_cse_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x4F20_6A6B);
        let mut rng = crate::Rng::from_seed(0x4F20_6A6B_2048);
        let n_rows = 512usize;
        let k_wide = 2048usize;
        let mut pos_rows = vec![Vec::new(); n_rows];
        let mut neg_rows = vec![Vec::new(); n_rows];
        let cse_pairs: Vec<(u32, u32)> = (0..128u32)
            .map(|p| (1250 + 2 * p, 1250 + 2 * p + 1))
            .collect();
        for r in 0..n_rows {
            // Zipfian k=5 dense head (0..250) + k=3 warm band (250..1250) + co-occurring CSE tail (1250..2048)
            for c in 0..250usize {
                let p_pct = if c < 50 { 55 } else if c < 150 { 38 } else { 25 };
                if (rng.next_u64() % 100) < p_pct {
                    if (rng.next_u64() & 1) == 0 { pos_rows[r].push(c as u16); } else { neg_rows[r].push(c as u16); }
                }
            }
            for c in 250..1250usize {
                let p_pct = if c < 550 { 16 } else { 9 };
                if (rng.next_u64() % 100) < p_pct {
                    if (rng.next_u64() & 1) == 0 { pos_rows[r].push(c as u16); } else { neg_rows[r].push(c as u16); }
                }
            }
            for &(ca, cb) in &cse_pairs {
                if (rng.next_u64() % 100) < 12 {
                    if (rng.next_u64() & 1) == 0 { pos_rows[r].push(ca as u16); } else { neg_rows[r].push(ca as u16); }
                    if (rng.next_u64() & 1) == 0 { pos_rows[r].push(cb as u16); } else { neg_rows[r].push(cb as u16); }
                }
            }
            for _ in 0..8 {
                let c = 1506 + ((rng.next_u64() as usize) % (k_wide - 1506));
                if !pos_rows[r].contains(&(c as u16)) && !neg_rows[r].contains(&(c as u16)) {
                    if (rng.next_u64() & 1) == 0 { pos_rows[r].push(c as u16); } else { neg_rows[r].push(c as u16); }
                }
            }
        }
        let mut x_in = Vec::with_capacity(k_wide * 16);
        for _ in 0..(k_wide * 16) {
            let mut big = BigUint::from_limbs_slice(&[rng.next_u64(), rng.next_u64(), rng.next_u64() & 0x7FFF_FFFF]);
            if big >= q { big = big.div_rem(&q).1; }
            let mut limbs = [0u64; 3];
            for (i, &w) in big.limbs().iter().take(3).enumerate() { limbs[i] = w; }
            x_in.push(Uint { limbs });
        }
        let res = bench_tiered_fr_and_cse_b16_ab(&pos_rows, &neg_rows, k_wide, 50, 333, &cse_pairs, &q, &x_in, 2)
            .expect("bench_tiered_fr_and_cse_b16_ab failed");
        assert!(res.fr5_only_exact, "Tiered FR (k=5 only) != u16 CSR ref!");
        assert!(res.tiered_5_3_exact, "Tiered FR (k=5 + k=3) != u16 CSR ref!");
        assert!(res.tiered_cse_exact, "Tiered FR (k=5 + k=3 + CSE pairs) != u16 CSR ref!");
        eprintln!(
            "[GPU Tiered FR+CSE Exact] nnz={} | fr5={} fr3={} cse={} tail={} -> ALL 3 MODES 100% BIT-EXACT!",
            res.total_nnz, res.fr5_hits, res.fr3_hits, res.cse_hits, res.tail_nnz_after_cse
        );
    }

    #[test]
    fn test_gpu_block16_pack20_soa_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Build a 160-bit prime q and N = 70,000 (> 65,536 -> exercises TiledStripe2D 2-stripe!) sparse matrix
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x20B5_0A16);
        let mont_q = MontCtx::<3>::new(&q);
        let mut rng = crate::Rng::from_seed(0x20B5_0A16_7000);
        let n = 70_000usize;
        let mut pos1 = vec![Vec::new(); n];
        let mut neg1 = vec![Vec::new(); n];
        let mut small = vec![Vec::new(); n];
        let mut other = vec![Vec::new(); n];
        let mut diag = Vec::with_capacity(n);
        for r in 0..n {
            for _ in 0..4 { pos1[r].push((rng.next_u64() as usize) % 256); }
            for _ in 0..6 { pos1[r].push(256 + ((rng.next_u64() as usize) % (n - 256))); }
            for _ in 0..6 { neg1[r].push((rng.next_u64() as usize) % n); }
            if (r & 7) == 0 {
                small[r].push(((rng.next_u64() as usize) % n, if (r & 8) == 0 { 3i8 } else { -5i8 }));
            }
            if (r & 15) == 0 {
                other[r].push(((rng.next_u64() as usize) % n, mont_q.r2));
            }
            diag.push(if (r & 1) == 0 { mont_q.one } else { mont_q.r2 });
        }
        let mut u_rows = [0u32; 16 * 32];
        let mut u_vals = [Uint::<3>::ZERO; 16 * 32];
        for i in 0..(16 * 32) {
            u_rows[i] = (rng.next_u64() as usize % n) as u32;
            u_vals[i] = if (i & 1) == 0 { mont_q.one } else { mont_q.r2 };
        }
        let v_mat: Vec<Uint<3>> = (0..(n * 16))
            .map(|i| if (i % 3) == 0 { mont_q.one } else { mont_q.r2 })
            .collect();

        let ctx_aos = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
            MetalWiedemannMode::Block16, MetalCsrMode::TiledStripe2D, false, false,
            &mont_q, &q, n, &pos1, &neg1, &small, &other, &diag,
        ).expect("AoS ctx");
        let ctx_soa = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
            MetalWiedemannMode::Block16, MetalCsrMode::TiledStripe2D, true, false,
            &mont_q, &q, n, &pos1, &neg1, &small, &other, &diag,
        ).expect("SoA ctx");
        let ctx_soa_r27 = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
            MetalWiedemannMode::Block16, MetalCsrMode::TiledStripe2D, true, true,
            &mont_q, &q, n, &pos1, &neg1, &small, &other, &diag,
        ).expect("SoA-R27 ctx");

        let seq_aos = ctx_aos.run_block16_krylov(&u_rows, &u_vals, &v_mat, 4).expect("AoS run");
        let seq_soa = ctx_soa.run_block16_krylov(&u_rows, &u_vals, &v_mat, 4).expect("SoA run");
        let seq_r27 = ctx_soa_r27.run_block16_krylov(&u_rows, &u_vals, &v_mat, 4).expect("SoA-R27 run");
        assert_eq!(seq_soa, seq_aos, "Row-SoA 20B Native != AoS 20B reference!");
        assert_eq!(seq_r27, seq_aos, "Row-SoA 20B Reg-R27 != AoS 20B reference!");
        eprintln!("[GPU Row-SoA 20B Exact] n={} (2-stripe 2D-Snake, 4 steps x B=16): Native & Reg-R27 = 100% BIT-EXACT!", n);

        // Round 15 Step 3: Verify Block-32 Row-SoA 20B (128B full-SIMDgroup coalesced, S=32k 3-stripe)!
        let mut u32_rows = [0u32; 32 * 32];
        let mut u32_vals = [Uint::<3>::ZERO; 32 * 32];
        for i in 0..(32 * 32) {
            u32_rows[i] = (rng.next_u64() as usize % n) as u32;
            u32_vals[i] = if (i & 1) == 0 { mont_q.one } else { mont_q.r2 };
        }
        let v32_mat: Vec<Uint<3>> = (0..(n * 32))
            .map(|i| if (i % 5) == 0 { mont_q.one } else { mont_q.r2 })
            .collect();
        let ctx32_aos = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
            MetalWiedemannMode::Block32, MetalCsrMode::TiledStripe2D, false, false,
            &mont_q, &q, n, &pos1, &neg1, &small, &other, &diag,
        ).expect("B32 AoS ctx");
        let ctx32_soa = MetalWiedemannCtx::<3>::new_with_csr_mode_soa(
            MetalWiedemannMode::Block32, MetalCsrMode::TiledStripe2D, true, false,
            &mont_q, &q, n, &pos1, &neg1, &small, &other, &diag,
        ).expect("B32 SoA ctx");
        let seq32_aos = ctx32_aos.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, 4).expect("B32 AoS run");
        let seq32_soa = ctx32_soa.run_block32_krylov(&u32_rows, &u32_vals, &v32_mat, 4).expect("B32 SoA run");
        assert_eq!(seq32_soa, seq32_aos, "Block-32 Row-SoA 20B != Block-32 AoS reference!");
        eprintln!("[GPU Block-32 Row-SoA 20B Exact] n={} (3-stripe S=32k, 4 steps x B=32): 100% BIT-EXACT!", n);
    }

    #[test]
    fn test_gpu_sparse_lu_unified_b32_and_fr3_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Round 15 Steps 3 & 5: Verify Block-32 (SCHUR_B=32, S=32k) AND Tiered FR5+FR3
        // on a Zipfian 3-stripe Sparse-LU Schur matrix (n1=70,000, k=40,000) vs B=16 Untiled Reference!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0xB32F_2315);
        let q_m1 = q.sub(&BigUint::one());
        let mont_q = MontCtx::<3>::new(&q);
        let mut rng = crate::Rng::from_seed(0xB32F_2315_7040);
        let n1 = 70_000usize;
        let k = 40_000usize;
        let mut a11 = Vec::with_capacity(n1);
        let mut a12 = Vec::with_capacity(n1);
        for r in 0..n1 {
            let mut r11 = Vec::new();
            // Dense FR5 head (0..125)
            for h in 0..125usize {
                if (rng.next_u64() % 100) < 35 {
                    r11.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            // Warm Zipfian FR3 band (125..1025) with clustered 2- and 3-hits + singletons!
            for _ in 0..30usize {
                let c0 = 125 + ((rng.next_u64() as usize) % 256) * 3;
                let mask = (rng.next_u64() % 7) + 1;
                for i in 0..3usize {
                    if ((mask >> i) & 1) != 0 && !r11.iter().any(|&(c, _)| c == c0 + i) {
                        r11.push((c0 + i, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
            }
            // Multi-stripe tail spanning >32k and >65k!
            for _ in 0..8 {
                let c = 1025 + ((rng.next_u64() as usize) % (n1 - 1025));
                r11.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            if (r & 15) == 0 {
                r11.push((1025 + (r % (n1 - 1025)), BigUint::from_u64(17)));
            }
            let mut r12 = Vec::new();
            for _ in 0..4 {
                let c = (rng.next_u64() as usize) % k;
                r12.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let mut a21 = Vec::with_capacity(k);
        let mut l22_off = Vec::with_capacity(k);
        let mut u22_off = Vec::with_capacity(k);
        let mut u22_diag_inv = Vec::with_capacity(k);
        let l_waves = vec![(0..k / 2).collect::<Vec<_>>(), (k / 2..k).collect::<Vec<_>>()];
        let u_waves = vec![(k / 2..k).collect::<Vec<_>>(), (0..k / 2).collect::<Vec<_>>()];
        for i in 0..k {
            let mut r21 = Vec::new();
            for h in 0..125usize {
                if (rng.next_u64() % 100) < 30 {
                    r21.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            for _ in 0..12 {
                let c0 = 125 + ((rng.next_u64() as usize) % 256) * 3;
                for i3 in 0..2usize {
                    if !r21.iter().any(|&(c, _)| c == c0 + i3) {
                        r21.push((c0 + i3, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
            }
            for _ in 0..6 {
                let c = 1025 + ((rng.next_u64() as usize) % (n1 - 1025));
                r21.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a21.push(r21);
            let mut rl = Vec::new();
            if i >= k / 2 {
                rl.push(((rng.next_u64() as usize) % (k / 2), BigUint::one()));
                rl.push(((rng.next_u64() as usize) % (k / 2), q_m1.clone()));
            }
            l22_off.push(rl);
            let mut ru = Vec::new();
            if i < k / 2 {
                ru.push((k / 2 + ((rng.next_u64() as usize) % (k / 2)), BigUint::one()));
            }
            u22_off.push(ru);
            u22_diag_inv.push(if (i & 1) == 0 { BigUint::one() } else { q_m1.clone() });
        }
        let fac = crate::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1 + k,
            num_orig_cols: n1 + k,
            m1: n1,
            n1,
            k,
            c1_to_orig: (0..n1).collect(),
            c2_to_orig: (n1..(n1 + k)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            u22_off,
            u22_diag_inv,
            l_waves,
            u_waves,
        };

        // Pack 32 distinct lanes into `v0_b32`, and split into two 16-lane slices for exact B16 ref!
        let mut v0_lo = Vec::with_capacity(n1 * 16);
        let mut v0_hi = Vec::with_capacity(n1 * 16);
        let mut v0_b32 = Vec::with_capacity(n1 * 32);
        for r in 0..n1 {
            for c in 0..32usize {
                let x = match (r + c * 7) % 3 {
                    0 => mont_q.one,
                    1 => mont_q.r2,
                    _ => mont_q.mont_mul(&mont_q.r2, &mont_q.r2),
                };
                v0_b32.push(x);
                if c < 16 {
                    v0_lo.push(x);
                } else {
                    v0_hi.push(x);
                }
            }
        }
        let eng_ref = MetalSparseLuSchurB16::new(&fac, &q).expect("B16 untiled ref");
        let eng_b16_fr3 = MetalSparseLuSchurUnifiedB16::new_with_opts(&fac, &q, 16, true).expect("B16 FR5+FR3");
        let eng_b32_nofr3 = MetalSparseLuSchurUnifiedB16::new_with_opts(&fac, &q, 32, false).expect("B32 FR5");
        let eng_b32_fr3 = MetalSparseLuSchurUnifiedB16::new_with_opts(&fac, &q, 32, true).expect("B32 FR5+FR3");

        assert!(eng_b16_fr3.fr3_hits_total > 10_000, "expected substantial FR3 hits");
        assert!(eng_b32_fr3.fr3_hits_total > 10_000, "expected substantial B32 FR3 hits");

        let ref_lo = eng_ref.apply_steps_b16_fused_fr(&v0_lo, 3).expect("ref lo");
        let ref_hi = eng_ref.apply_steps_b16_fused_fr(&v0_hi, 3).expect("ref hi");
        let b16_fr3_lo = eng_b16_fr3.apply_steps_unified(&v0_lo, 3).expect("b16 fr3 lo");
        assert_eq!(b16_fr3_lo, ref_lo, "B16 Unified FR5+FR3 != Untiled Reference!");

        let b32_nofr3 = eng_b32_nofr3.apply_steps_unified(&v0_b32, 3).expect("b32 fr5");
        let b32_fr3 = eng_b32_fr3.apply_steps_unified(&v0_b32, 3).expect("b32 fr5+fr3");
        let mut expected_b32 = Vec::with_capacity(n1 * 32);
        for r in 0..n1 {
            expected_b32.extend_from_slice(&ref_lo[r * 16..(r + 1) * 16]);
            expected_b32.extend_from_slice(&ref_hi[r * 16..(r + 1) * 16]);
        }
        assert_eq!(b32_nofr3, expected_b32, "B32 Unified (S=32k) FR5 != B16 Reference!");
        assert_eq!(b32_fr3, expected_b32, "B32 Unified (S=32k) FR5+FR3 != B16 Reference!");
        eprintln!(
            "[GPU Unified B32 + FR5+FR3 Exact] n1={} k={} (3-stripe S=32k, 3 steps x 32 lanes, fr3_hits={}, replaced_nnz={}): ALL 3 ENGINES 100% BIT-EXACT!",
            n1, k, eng_b32_fr3.fr3_hits_total, eng_b32_fr3.fr3_replaced_nnz
        );
    }

    #[test]
    fn test_gpu_sparse_lu_wider_fr5_fr3_cse_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Round 17 Step 4: Verify Wider FR5 (48) + Wider FR3 (1024) + Fused Column-Pair CSE
        // (both + and - non-adjacent pairs spanning >32k columns, plus pure FR5+CSE with FR3=0)
        // bit-exact against untiled MetalSparseLuSchurB16!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0xC5E1_7040);
        let q_m1 = q.sub(&BigUint::one());
        let mont_q = MontCtx::<3>::new(&q);
        let mut rng = crate::Rng::from_seed(0xC5E1_7040_9911);
        let n1 = 70_000usize;
        let k = 20_000usize;
        // Build 64 planted correlated non-adjacent pairs across [3500..69000) (half +, half -)
        let mut planted: Vec<(usize, usize, bool)> = Vec::new();
        for p in 0..64usize {
            let ca = 3500 + p * 43;
            let cb = 40_000 + p * 311;
            planted.push((ca, cb, (p & 1) == 1));
        }
        let mut a11 = Vec::with_capacity(n1);
        let mut a12 = Vec::with_capacity(n1);
        for r in 0..n1 {
            let mut r11 = Vec::new();
            // Wider FR5 head [0..240)
            for h in 0..240usize {
                if (rng.next_u64() % 100) < 25 {
                    r11.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            // Wider FR3 warm band [240..3312)
            for _ in 0..10usize {
                let c0 = 240 + ((rng.next_u64() as usize) % 1024) * 3;
                let mask = (rng.next_u64() % 7) + 1;
                for i in 0..3usize {
                    if ((mask >> i) & 1) != 0 && !r11.iter().any(|&(c, _)| c == c0 + i) {
                        r11.push((c0 + i, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
            }
            // Planted correlated SGE pairs (both signs + negated pairs!)
            for _ in 0..3usize {
                let (ca, cb, is_sub) = planted[(rng.next_u64() as usize) % planted.len()];
                let flip = (rng.next_u64() & 1) == 1;
                let sa = if !flip { BigUint::one() } else { q_m1.clone() };
                let sb = if is_sub ^ flip { q_m1.clone() } else { BigUint::one() };
                r11.push((ca, sa));
                r11.push((cb, sb));
            }
            // Random tail + general coeff
            for _ in 0..4usize {
                let c = 3500 + ((rng.next_u64() as usize) % (n1 - 3500));
                r11.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            if (r & 31) == 0 {
                r11.push((3500 + (r % (n1 - 3500)), BigUint::from_u64(23)));
            }
            let mut r12 = Vec::new();
            for _ in 0..3usize {
                let c = (rng.next_u64() as usize) % k;
                r12.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let mut a21 = Vec::with_capacity(k);
        let mut l22_off = Vec::with_capacity(k);
        let mut u22_off = Vec::with_capacity(k);
        let mut u22_diag_inv = Vec::with_capacity(k);
        let l_waves = vec![(0..k / 2).collect::<Vec<_>>(), (k / 2..k).collect::<Vec<_>>()];
        let u_waves = vec![(k / 2..k).collect::<Vec<_>>(), (0..k / 2).collect::<Vec<_>>()];
        for i in 0..k {
            let mut r21 = Vec::new();
            for h in 0..240usize {
                if (rng.next_u64() % 100) < 20 {
                    r21.push((h, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            let (ca, cb, is_sub) = planted[(rng.next_u64() as usize) % planted.len()];
            let flip = (rng.next_u64() & 1) == 1;
            r21.push((ca, if !flip { BigUint::one() } else { q_m1.clone() }));
            r21.push((cb, if is_sub ^ flip { q_m1.clone() } else { BigUint::one() }));
            for _ in 0..4usize {
                let c = 3500 + ((rng.next_u64() as usize) % (n1 - 3500));
                r21.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a21.push(r21);
            let mut rl = Vec::new();
            if i >= k / 2 {
                rl.push(((rng.next_u64() as usize) % (k / 2), BigUint::one()));
            }
            l22_off.push(rl);
            let mut ru = Vec::new();
            if i < k / 2 {
                ru.push((k / 2 + ((rng.next_u64() as usize) % (k / 2)), q_m1.clone()));
            }
            u22_off.push(ru);
            u22_diag_inv.push(if (i & 1) == 0 { BigUint::one() } else { q_m1.clone() });
        }
        let fac = crate::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1 + k,
            num_orig_cols: n1 + k,
            m1: n1,
            n1,
            k,
            c1_to_orig: (0..n1).collect(),
            c2_to_orig: (n1..(n1 + k)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            u22_off,
            u22_diag_inv,
            l_waves,
            u_waves,
        };
        let mut v0 = Vec::with_capacity(n1 * 16);
        for r in 0..n1 {
            for c in 0..16usize {
                let x = match (r + c * 11) % 3 {
                    0 => mont_q.one,
                    1 => mont_q.r2,
                    _ => mont_q.mont_mul(&mont_q.r2, &mont_q.r2),
                };
                v0.push(x);
            }
        }
        let eng_ref = MetalSparseLuSchurB16::new(&fac, &q).expect("ref");
        let eng_wide = MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&fac, &q, 16, 48, 1024, 2048)
            .expect("FR5=48+FR3=1024+CSE=2048");
        let eng_cse_only = MetalSparseLuSchurUnifiedB16::new_with_fr_opts(&fac, &q, 16, 25, 0, 2048)
            .expect("FR5=25+FR3=0+CSE=2048");
        assert!(eng_wide.fr3_hits_total > 10_000, "expected wide FR3 hits");
        assert!(eng_wide.num_cse_pairs >= 64, "expected planted CSE pairs mined, got {}", eng_wide.num_cse_pairs);
        assert!(eng_wide.cse_hits_total > 100_000, "expected heavy CSE hits, got {}", eng_wide.cse_hits_total);
        assert_eq!(eng_cse_only.num_fr3_groups, 0);
        assert!(eng_cse_only.cse_hits_total > 100_000, "expected pure CSE hits");

        let y_ref = eng_ref.apply_steps_b16_fused_fr(&v0, 3).expect("y_ref");
        let y_wide = eng_wide.apply_steps_unified(&v0, 3).expect("y_wide");
        let y_cse_only = eng_cse_only.apply_steps_unified(&v0, 3).expect("y_cse_only");
        assert_eq!(y_wide, y_ref, "Wider FR5+FR3+CSE != Untiled Reference!");
        assert_eq!(y_cse_only, y_ref, "Pure FR5+CSE (FR3=0) != Untiled Reference!");
        eprintln!(
            "[GPU Wider FR5+FR3+CSE Exact] n1={} k={} (FR5=48, FR3=1024 [{} hits], CSE={} pairs [{} hits]): 100% BIT-EXACT!",
            n1, k, eng_wide.fr3_hits_total, eng_wide.num_cse_pairs, eng_wide.cse_hits_total
        );
    }

    #[test]
    fn test_gpu_sparse_lu_b8_4stripe_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Round 17 Step 6: Verify 4-Stripe Fused `B=8` (SCHUR_B=8, S=64k) across 6 stripes (n1=330,000 ->
        // stripe 0 + fused 4-stripe [1,2,3,4] + remainder stripe [5]!) 100% BIT-EXACT vs B=16!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0xB845_7219);
        let q_m1 = q.sub(&BigUint::one());
        let mont_q = MontCtx::<3>::new(&q);
        let mut rng = crate::Rng::from_seed(0xB845_7219_3300);
        let n1 = 330_000usize;
        let k = 80_000usize;
        let mut a11 = Vec::with_capacity(n1);
        let mut a12 = Vec::with_capacity(n1);
        for _r in 0..n1 {
            let mut r11 = Vec::with_capacity(14);
            // FR5 + FR3 hits
            for _ in 0..3 {
                let c = (rng.next_u64() as usize) % 600;
                r11.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            // Hit EVERY stripe 0..6 (so fused 4-stripe [1,2,3,4] AND remainder [5] are ALL active!)
            for s in 0..6usize {
                let lo = s * 65_536;
                let hi = (lo + 65_536).min(n1);
                let c = lo + ((rng.next_u64() as usize) % (hi - lo));
                r11.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            let mut r12 = Vec::with_capacity(3);
            for _ in 0..3 {
                let c = (rng.next_u64() as usize) % k;
                r12.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a11.push(r11);
            a12.push(r12);
        }
        let mut a21 = Vec::with_capacity(k);
        let mut l22_off = Vec::with_capacity(k);
        let mut u22_off = Vec::with_capacity(k);
        let mut u22_diag_inv = Vec::with_capacity(k);
        let l_waves = vec![(0..k / 2).collect::<Vec<_>>(), (k / 2..k).collect::<Vec<_>>()];
        let u_waves = vec![(k / 2..k).collect::<Vec<_>>(), (0..k / 2).collect::<Vec<_>>()];
        for i in 0..k {
            let mut r21 = Vec::with_capacity(6);
            for s in 0..6usize {
                let lo = s * 65_536;
                let hi = (lo + 65_536).min(n1);
                let c = lo + ((rng.next_u64() as usize) % (hi - lo));
                r21.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
            }
            a21.push(r21);
            let mut rl = Vec::new();
            if i >= k / 2 {
                rl.push(((rng.next_u64() as usize) % (k / 2), BigUint::one()));
            }
            l22_off.push(rl);
            let mut ru = Vec::new();
            if i < k / 2 {
                ru.push((k / 2 + ((rng.next_u64() as usize) % (k / 2)), q_m1.clone()));
            }
            u22_off.push(ru);
            u22_diag_inv.push(if (i & 1) == 0 { BigUint::one() } else { q_m1.clone() });
        }
        let fac = crate::nfs::filter::SparseLuSchurFactorization {
            num_orig_rows: n1 + k,
            num_orig_cols: n1 + k,
            m1: n1,
            n1,
            k,
            c1_to_orig: (0..n1).collect(),
            c2_to_orig: (n1..(n1 + k)).collect(),
            a11,
            a12,
            a21,
            l22_off,
            u22_off,
            u22_diag_inv,
            l_waves,
            u_waves,
        };
        let mut v16 = Vec::with_capacity(n1 * 16);
        let mut v8_lo = Vec::with_capacity(n1 * 8);
        let mut v8_hi = Vec::with_capacity(n1 * 8);
        for r in 0..n1 {
            for c in 0..16usize {
                let x = match (r + c * 5) % 3 {
                    0 => mont_q.one,
                    1 => mont_q.r2,
                    _ => mont_q.mont_mul(&mont_q.r2, &mont_q.r2),
                };
                v16.push(x);
                if c < 8 {
                    v8_lo.push(x);
                } else {
                    v8_hi.push(x);
                }
            }
        }
        let eng16_dense = MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac, &q, 16, 25, 256, 0, Some(65_536), Some(false)).expect("B16 dense");
        let eng16 = MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac, &q, 16, 25, 256, 0, Some(65_536), Some(true)).expect("B16 dcsr");
        let eng16_32k = MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac, &q, 16, 25, 256, 0, Some(32_768), Some(true)).expect("B16 S=32k 3-st dcsr");
        let eng8 = MetalSparseLuSchurUnifiedB16::new_with_full_opts(&fac, &q, 8, 25, 256, 0, Some(65_536), Some(true)).expect("B8 3-stripe dcsr");
        assert!(eng16_32k.use_dcsr && eng16_32k.stripe_cols == 32_768 && eng16_32k.dcsr_active_rows > 0);
        assert!(eng8.use_dcsr && eng8.dcsr_active_rows > 0);
        let o16_ref = eng16_dense.apply_steps_unified(&v16, 3).expect("o16_ref");
        let o16 = eng16.apply_steps_unified(&v16, 3).expect("o16");
        let o16_32k = eng16_32k.apply_steps_unified(&v16, 3).expect("o16_32k");
        let o8_lo = eng8.apply_steps_unified(&v8_lo, 3).expect("o8_lo");
        let o8_hi = eng8.apply_steps_unified(&v8_hi, 3).expect("o8_hi");
        assert_eq!(o16, o16_ref, "B16 DCSR must match dense 100% bit-exact!");
        assert_eq!(o16_32k, o16_ref, "B16 S=32k 3-st DCSR must match dense 100% bit-exact!");
        for r in 0..n1 {
            assert_eq!(&o8_lo[r * 8..(r + 1) * 8], &o16_ref[r * 16..r * 16 + 8], "B8 lo mismatch row {}", r);
            assert_eq!(&o8_hi[r * 8..(r + 1) * 8], &o16_ref[r * 16 + 8..(r + 1) * 16], "B8 hi mismatch row {}", r);
        }
        eprintln!(
            "[GPU B8/B16 DCSR + S=32k 3-St + U22 SignNorm Exact] n1={} k={} (6x64k / 12x32k stripes, 3 steps x 16 lanes): 100% BIT-EXACT!",
            n1, k
        );
    }
}
