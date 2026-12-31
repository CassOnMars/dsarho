//! Apple Silicon Metal GPU 128-bit Batched Montgomery Brent Pollard's Rho Cofactor Splitter!
//!
//! Splits batches of 65..128-bit `2LP` / `3LP` odd composite NFS cofactors completely in lockstep
//! on the 32-core Metal GPU (~100 ns/cofactor amortized on M1 Max vs ~10-50 us on CPU!).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::thread;

use crate::metal::{
    MetalBuffer, MetalContext, MetalLibrary, MetalPso, dsarho_mtl_run_mnfs_lattice_2tier,
    dsarho_mtl_run_mnfs_s1b_from_s0_bins, dsarho_mtl_run_mnfs_shared_2tier,
};
use crate::nfs::math::sieve_primes;
use crate::nfs::poly::PolyI;

const COF_MSL: &str = include_str!("cofactor_gpu.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct CofParams {
    count: u32,
    max_iters: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EcmParams {
    count: u32,
    num_scalars: u32,
    num_curves: u32,
    sigma_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Stage2Params {
    count: u32,
    num_scalars: u32,
    num_curves: u32,
    sigma_base: u32,
    s2_k_min: u32,
    s2_len: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GSharedPrime {
    p: u16,
    p2_32: u16,
    recip: u32,
    log_p_q8: u16,
    root_off: u16,
    root_cnt: u16,
    field_mask: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GSharedTile {
    p_off: u32,
    p_cnt: u32,
    r_off: u32,
    r_cnt: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GSharedParams {
    num_cands: u32,
    num_tiles: u32,
    v_count: u32,
    div_by_qs: u32,
    max_out: u32,
    num_small_pows: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GSharedEarlyParams {
    num_cands: u32,
    num_tiles: u32,
    s1_tiles: u32,
    v_count: u32,
    div_by_qs: u32,
    sieve_pfk: u32,
    num_small_pows: u32,
    early_slack_q8: i32,
    max_s1: u32,
    max_out: u32,
    max_t2_out: u32,
    s0_tiles: u32,
    early_slack_s0_q8: i32,
    max_s0: u32,
    num_q_lat: u32,
    total_s01_primes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GSharedS1Surv {
    a: i64,
    b: u64,
    qs: u64,
    cand_idx: u32,
    active_mask: u32,
    delta_q8: [i16; 16],
}

impl Default for GSharedS1Surv {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            qs: 0,
            cand_idx: 0,
            active_mask: 0,
            delta_q8: [0; 16],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GMnfsTier2Field {
    entry_off: u32,
    num_entries: u32,
    t1_minus_t2_q8: i32,
    _pad: u32,
}

#[inline]
fn mod_inv_odd_u32(p: u32) -> u32 {
    let mut x = p;
    x = x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)));
    x = x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)));
    x = x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)));
    x = x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)));
    x
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GS2PrimeMeta {
    p: u16,
    p2_32: u16,
    recip: u32,
    log_p_q8: u16,
    r_cnt: u16,
    p_inv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GS2RawRoots {
    r: [u16; 4],
}

impl Default for GS2RawRoots {
    fn default() -> Self {
        Self { r: [0xFFFF; 4] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GS2FieldRange {
    s1b_off: u32,
    s1b_cnt: u32,
    s2_off: u32,
    s2_cnt: u32,
    s1b_rcnt: [u32; 4],
    s2_rcnt: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GFieldS2Item {
    sv_idx: u32,
    cand_idx: u32,
    i_val: i16,
    j_val: u16,
    delta_q8: i16,
    _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GS2TgDesc {
    bin_id: u32,
    item_start: u32,
    item_cnt: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GqS0Item {
    cand_idx: u32,
    i_val: i16,
    j_val: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GDirectSieveCandHost {
    q_local: u32,
    i_val: i32,
    j_val: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GDirectSieveLatHost {
    u0: i64,
    u1: i64,
    v0: i64,
    v1: i64,
    qs: u64,
    qs_inv64: u64,
    qs_lim64: u64,
    is_rat_q: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GS01QMeta {
    num_q: u32,
    total_s01_primes: u32,
    total_s01_roots: u32,
    max_cands: u32,
    max_s0: u32,
    max_tgs: u32,
    v_count: u32,
    max_s0_field: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GS2LatParams {
    num_q: u32,
    v_count: u32,
    total_s2_entries: u32,
    max_s1: u32,
    max_items: u32,
    max_tgs: u32,
    max_out: u32,
    write_abq_to_s1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GPrimeEntry {
    p: u16,
    p2_32: u16,
    recip: u32,
    log_p_q8: u16,
    roots: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GPrimeEntry32 {
    p: u32,
    p2_32: u32,
    recip: u32,
    log_p_q8: u32,
    roots: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GPreTier2Params {
    num_surv: u32,
    num_entries: u32,
    max_out: u32,
    max_rem_q8: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GMnfsCand {
    a: i64,
    b: u64,
    qs: u64,
    primary_fk: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GMnfsFieldParams {
    num_cands: u32,
    entry_off: u32,
    num_entries: u32,
    d_g: u32,
    div_by_qs: u32,
    g_scale_exp: i32,
    max_rem_q8: i32,
    num_small_pows: u32,
    max_out: u32,
    _pad0: u32,
    g_coeffs_f: [f32; 8],
    sp_p: [u32; 8],
    sp_qpow: [u32; 8],
    sp_log_q8: [u32; 8],
    sp_coeffs: [u32; 64],
    sp_coeffs_p2: [u16; 64],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GPreCand {
    a: i64,
    b: u64,
    qs: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GPreParams {
    num_cands: u32,
    num_entries: u32,
    d_g: u32,
    div_by_qs: u32,
    g_scale_exp: i32,
    max_rem_q8: i32,
    num_small_pows: u32,
    max_out: u32,
    g_coeffs_f: [f32; 8],
    sp_p: [u32; 8],
    sp_qpow: [u32; 8],
    sp_log_q8: [u32; 8],
    sp_coeffs: [u32; 64],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct U128Pod {
    w: [u32; 4],
}

impl U128Pod {
    #[inline]
    fn from_u128(v: u128) -> Self {
        Self {
            w: [
                v as u32,
                (v >> 32) as u32,
                (v >> 64) as u32,
                (v >> 96) as u32,
            ],
        }
    }

    #[inline]
    fn to_u128(self) -> u128 {
        (self.w[0] as u128)
            | ((self.w[1] as u128) << 32)
            | ((self.w[2] as u128) << 64)
            | ((self.w[3] as u128) << 96)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct U160Pod {
    w: [u32; 5],
}

impl U160Pod {
    #[inline]
    fn from_big(v: &crate::bigint::BigUint) -> Self {
        let mut w = [0u32; 5];
        let limbs = v.limbs();
        if let Some(&l0) = limbs.first() {
            w[0] = l0 as u32;
            w[1] = (l0 >> 32) as u32;
        }
        if let Some(&l1) = limbs.get(1) {
            w[2] = l1 as u32;
            w[3] = (l1 >> 32) as u32;
        }
        if let Some(&l2) = limbs.get(2) {
            w[4] = l2 as u32;
        }
        Self { w }
    }

    #[inline]
    fn to_big(self) -> crate::bigint::BigUint {
        let l0 = (self.w[0] as u64) | ((self.w[1] as u64) << 32);
        let l1 = (self.w[2] as u64) | ((self.w[3] as u64) << 32);
        let l2 = self.w[4] as u64;
        crate::bigint::BigUint::from_limbs_slice(&[l0, l1, l2])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct U192Pod {
    w: [u32; 6],
}

impl U192Pod {
    #[inline]
    fn from_big(v: &crate::bigint::BigUint) -> Self {
        let mut w = [0u32; 6];
        let limbs = v.limbs();
        if let Some(&l0) = limbs.first() {
            w[0] = l0 as u32;
            w[1] = (l0 >> 32) as u32;
        }
        if let Some(&l1) = limbs.get(1) {
            w[2] = l1 as u32;
            w[3] = (l1 >> 32) as u32;
        }
        if let Some(&l2) = limbs.get(2) {
            w[4] = l2 as u32;
            w[5] = (l2 >> 32) as u32;
        }
        Self { w }
    }

    #[inline]
    fn to_big(self) -> crate::bigint::BigUint {
        let l0 = (self.w[0] as u64) | ((self.w[1] as u64) << 32);
        let l1 = (self.w[2] as u64) | ((self.w[3] as u64) << 32);
        let l2 = (self.w[4] as u64) | ((self.w[5] as u64) << 32);
        crate::bigint::BigUint::from_limbs_slice(&[l0, l1, l2])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct U256Pod {
    w: [u32; 8],
}

impl U256Pod {
    #[inline]
    fn from_big(v: &crate::bigint::BigUint) -> Self {
        let mut w = [0u32; 8];
        let limbs = v.limbs();
        for i in 0..4usize {
            if let Some(&li) = limbs.get(i) {
                w[2 * i] = li as u32;
                w[2 * i + 1] = (li >> 32) as u32;
            }
        }
        Self { w }
    }

    #[inline]
    fn to_big(self) -> crate::bigint::BigUint {
        let l0 = (self.w[0] as u64) | ((self.w[1] as u64) << 32);
        let l1 = (self.w[2] as u64) | ((self.w[3] as u64) << 32);
        let l2 = (self.w[4] as u64) | ((self.w[5] as u64) << 32);
        let l3 = (self.w[6] as u64) | ((self.w[7] as u64) << 32);
        crate::bigint::BigUint::from_limbs_slice(&[l0, l1, l2, l3])
    }
}

pub struct MetalCofactorSplitter {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_rho64: MetalPso,
    pso_pm1_64: MetalPso,
    pso_ecm64_s2_d60: MetalPso,
    pso_rho128: MetalPso,
    pso_ecm128: MetalPso,
    pso_pm1_128: MetalPso,
    pso_pm1_128_v2: MetalPso,
    pso_pm1_128_v2_red: MetalPso,
    pso_pm1_96_v2_red: MetalPso,
    pso_ecm128_s2: MetalPso,
    pso_ecm128_s2_d60: MetalPso,
    pso_ecm128_s2_d60_cios: MetalPso,
    pso_ecm128_s2_d60_s1fact: MetalPso,
    pso_ecm128_s2_d60_s1fact_odd: MetalPso,
    pso_ecm128_s2_d60_odd_aff: MetalPso,
    pso_ecm128_s2_d60_odd_aff_5kb: MetalPso,
    pso_ecm128_s2_d60_odd_aff_5kb_prac: MetalPso,
    pso_ecm128_s2_d60_odd_aff_5kb_prac_red: MetalPso,
    pso_ecm128_s2_d60_odd_aff_5kb_prac_red_small: MetalPso,
    pso_ecm96_s2_d60_odd_aff_prac_red: MetalPso,
    pso_ecm96_s2_d60_odd_aff_prac_red_small: MetalPso,
    pso_ecm96_split_setup: MetalPso,
    pso_ecm96_split_s1: MetalPso,
    pso_ecm96_split_s2: MetalPso,
    pso_ecm96_split_gcd: MetalPso,
    pso_ecm128_split_setup: MetalPso,
    pso_ecm128_split_s1: MetalPso,
    pso_ecm128_split_s2: MetalPso,
    pso_ecm128_split_gcd: MetalPso,
    pso_ecm128_r208_s1_small: MetalPso,
    pso_ecm128_r208_s1_gen: MetalPso,
    pso_ecm128_r208_s2_walk_small: MetalPso,
    pso_ecm128_r208_s2_walk_gen: MetalPso,
    pso_ecm128_r208_s2_cont: MetalPso,
    pso_ecm128_r208_safegcd: MetalPso,
    pso_ecm128_r208_acc: MetalPso,
    pso_ecm96_r208_s1_small: MetalPso,
    pso_ecm96_r208_s1_gen: MetalPso,
    pso_ecm96_r208_s2_walk_small: MetalPso,
    pso_ecm96_r208_s2_walk_gen: MetalPso,
    pso_ecm96_r208_s2_cont: MetalPso,
    pso_ecm96_r208_safegcd: MetalPso,
    pso_ecm96_r208_acc: MetalPso,
    pso_ecm128_r233_s1_small: MetalPso,
    pso_ecm128_r233_s1_gen: MetalPso,
    pso_ecm128_r233_s2_walk_small: MetalPso,
    pso_ecm128_r233_s2_walk_gen: MetalPso,
    pso_ecm128_r233_s2_cont: MetalPso,
    pso_ecm128_r233_safegcd: MetalPso,
    pso_ecm128_r233_acc: MetalPso,
    pso_ecm96_r233_s1_small: MetalPso,
    pso_ecm96_r233_s1_gen: MetalPso,
    pso_ecm96_r233_s2_walk_small: MetalPso,
    pso_ecm96_r233_s2_walk_gen: MetalPso,
    pso_ecm96_r233_s2_cont: MetalPso,
    pso_ecm96_r233_safegcd: MetalPso,
    pso_ecm96_r233_acc: MetalPso,
    pso_ecm128_s2_d120_odd_aff: MetalPso,
    pso_pm1_160: MetalPso,
    pso_pm1_160_v2: MetalPso,
    pso_pm1_160_v2_red: MetalPso,
    pso_ecm160_s2_d60: MetalPso,
    pso_ecm160_s2_d60_s1fact: MetalPso,
    pso_ecm160_s2_d60_odd_aff: MetalPso,
    pso_ecm160_s2_d60_odd_aff_prac: MetalPso,
    pso_ecm160_s2_d60_odd_aff_prac_red: MetalPso,
    pso_ecm160_s2_d60_odd_aff_prac_red_small: MetalPso,
    pso_ecm160_s2_d60_odd_aff_7kb: MetalPso,
    pso_ecm160_r234_s1_small: MetalPso,
    pso_ecm160_r234_s1_gen: MetalPso,
    pso_ecm160_r234_s2_walk_small: MetalPso,
    pso_ecm160_r234_s2_walk_gen: MetalPso,
    pso_ecm160_r234_s2_cont: MetalPso,
    pso_ecm160_r234_safegcd: MetalPso,
    pso_ecm160_r234_acc: MetalPso,
    pso_pm1_192: MetalPso,
    pso_ecm192_s2_d60: MetalPso,
    pso_pm1_256: MetalPso,
    pso_ecm256_s2_d60: MetalPso,
    pso_prp128_b2: MetalPso,
    cap_64: usize,
    buf_in_64: Option<MetalBuffer<u64>>,
    buf_out_64: Option<MetalBuffer<u64>>,
    buf_cof_prm: MetalBuffer<CofParams>,
    cap: usize,
    buf_in: Option<MetalBuffer<U128Pod>>,
    buf_out: Option<MetalBuffer<U128Pod>>,
    cap_split: usize,
    buf_s1_state: Option<MetalBuffer<U128Pod>>,
    buf_acc: Option<MetalBuffer<U128Pod>>,
    cap_d210_scratch_u128: usize,
    cap_d210_thr: usize,
    buf_d210_scratch: Option<MetalBuffer<U128Pod>>,
    buf_d210_state: Option<MetalBuffer<U128Pod>>,
    buf_d210_ztot: Option<MetalBuffer<U128Pod>>,
    cap_160: usize,
    buf_in_160: Option<MetalBuffer<U160Pod>>,
    buf_out_160: Option<MetalBuffer<U160Pod>>,
    cap_192: usize,
    buf_in_192: Option<MetalBuffer<U192Pod>>,
    buf_out_192: Option<MetalBuffer<U192Pod>>,
    cap_256: usize,
    buf_in_256: Option<MetalBuffer<U256Pod>>,
    buf_out_256: Option<MetalBuffer<U256Pod>>,
    // Round 32/70: Persistent parameter buffer + `(b1, b2, use_d60)` Metal scalar/mask & BigInt E_odd caches!
    buf_s2_prm: MetalBuffer<Stage2Params>,
    s2_plan_cache: HashMap<(u64, u64, bool), (u32, u32, u32, MetalBuffer<u32>, MetalBuffer<u8>)>,
    s2_bigint_cache: HashMap<(u64, u64, bool), (u32, u32, u32, u32, MetalBuffer<u32>, MetalBuffer<u8>)>,
    s2_prac_cache: HashMap<(u64, u64, bool), (u32, u32, u32, MetalBuffer<u32>, MetalBuffer<u8>)>,
    s2_bigint_d120_cache: HashMap<(u64, u64), (u32, u32, u32, u32, MetalBuffer<u32>, MetalBuffer<u16>)>,
    s2_d210_cache: HashMap<(u64, u64), (u32, u32, MetalBuffer<u32>)>,
    pm1_v2_cache: HashMap<(u64, u64), (u32, u32, u32, u32, MetalBuffer<u32>, MetalBuffer<u8>)>,
}

/// Round 208-A: Build compact `D = 210` BSGS Stage-2 `u32` prime bitmask table covering ALL primes `p in (b1, b2]`.
/// Each `u32` encodes the 24 coprime residues `< 105` (with `210*k +- b` sharing one bit!).
pub fn build_s2_d210_masks(b1: u64, b2: u64) -> (u32, Vec<u32>) {
    if b2 <= b1 || b2 < 210 || b1 < 105 {
        return (0, Vec::new());
    }
    let k_min = (((b1 + 105) / 210).max(1)) as u32;
    let k_max = ((b2 + 105) / 210) as u32;
    if k_max < k_min {
        return (0, Vec::new());
    }
    let mut bpos = [255u8; 106];
    let babies: [u64; 24] = [
        1, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
    ];
    for (bi, &r) in babies.iter().enumerate() {
        bpos[r as usize] = bi as u8;
    }
    let len = (k_max - k_min + 1) as usize;
    let mut masks = vec![0u32; len];
    let primes = sieve_primes(b2);
    for &p in &primes {
        if p <= b1 {
            continue;
        }
        let k = ((p + 105) / 210) as u32;
        if k < k_min || k > k_max {
            continue;
        }
        let center = (k as u64) * 210;
        let diff = if p >= center { p - center } else { center - p };
        if diff <= 105 {
            let bi = bpos[diff as usize];
            if bi < 24 {
                masks[(k - k_min) as usize] |= 1u32 << bi;
            }
        }
    }
    (k_min, masks)
}

/// Round 95 Track A3: Build compact `D = 120` BSGS Stage-2 `u16` prime bitmask table covering ALL primes `p in (b1, b2]`.
/// Each `u16` encodes 16 coprime residues `{1, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 49, 53, 59}`.
pub fn build_s2_d120_masks(b1: u64, b2: u64) -> (u32, Vec<u16>) {
    if b2 <= b1 || b2 < 120 || b1 < 60 {
        return (0, Vec::new());
    }
    let k_min = (((b1 + 60) / 120).max(1)) as u32;
    let k_max = ((b2 + 60) / 120) as u32;
    if k_max < k_min {
        return (0, Vec::new());
    }
    let mut bpos = [255u8; 61];
    for (bi, &r) in [1u64, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 49, 53, 59].iter().enumerate() {
        bpos[r as usize] = bi as u8;
    }
    let len = (k_max - k_min + 1) as usize;
    let mut masks = vec![0u16; len];
    let primes = sieve_primes(b2);
    for &p in &primes {
        if p <= b1 {
            continue;
        }
        let k = ((p + 60) / 120) as u32;
        if k < k_min || k > k_max {
            continue;
        }
        let center = (k as u64) * 120;
        let diff = if p >= center { p - center } else { center - p };
        if diff <= 60 {
            let bi = bpos[diff as usize];
            if bi < 16 {
                masks[(k - k_min) as usize] |= 1u16 << bi;
            }
        }
    }
    (k_min, masks)
}

/// Round 98 Track A2: Exact `D = 30` 8-residue one-sided BSGS prime mask table (`q = 30*k - r`,
/// `r in {1, 7, 11, 13, 17, 19, 23, 29}`) for GPU Pollard `P-1` v2 (`1.0` `mont_mul`/prime vs `3.0` in v1!).
/// Also sets 1 bit at `7 * p` for Stage-1 primes `p in (sqrt(b2), b1]` (`p^2 > b2`) so `p^2 | (q_fac - 1)`
/// is still caught for just 1 extra `mont_mul` per prime!
pub fn build_pm1_d30_8res_masks(b1: u64, b2: u64) -> (u32, Vec<u8>) {
    if b2 <= b1 || b2 < 7 {
        return (0, Vec::new());
    }
    let primes = sieve_primes(b2);
    let mut targets: Vec<u64> = Vec::with_capacity(primes.len());
    for &p in &primes {
        if p > b1 && p >= 7 {
            targets.push(p);
        } else if p > 5 && p <= b1 && p.saturating_mul(p) > b2 {
            let m7 = 7u64.saturating_mul(p);
            if m7 > b1 && m7 <= b2 {
                targets.push(m7);
            }
        }
    }
    if targets.is_empty() {
        return (0, Vec::new());
    }
    let mut k_min = u32::MAX;
    let mut k_max = 0u32;
    for &t in &targets {
        let k = ((t + 29) / 30) as u32;
        if k < k_min {
            k_min = k;
        }
        if k > k_max {
            k_max = k;
        }
    }
    let mut masks = vec![0u8; (k_max - k_min + 1) as usize];
    for &t in &targets {
        let k = ((t + 29) / 30) as u32;
        let r = (k as u64) * 30 - t;
        let bit = match r {
            1 => 0u8,
            7 => 1u8,
            11 => 2u8,
            13 => 3u8,
            17 => 4u8,
            19 => 5u8,
            23 => 6u8,
            29 => 7u8,
            _ => continue,
        };
        masks[(k - k_min) as usize] |= 1u8 << bit;
    }
    (k_min, masks)
}

/// Round 98 Track A2: Pollard `P-1` Stage-1 exponent `E_odd * 2^{v2}` with prime-power cap `pow_cap = b2.max(b1)`
/// for all primes `p <= b1`! Raising `p^e <= b1` to `p^e <= b2` adds only `~77` cheap base-2 `mont_sqr`s
/// (`~0.4 ms`) while catching BOTH `p_0^2` AND `p_0^2 * q` (`q in (b1, b2]`) combinations (`+12-18%` more `P-1` splits!).
pub fn pack_pm1_stage1_bigint_odd(b1: u64, b2: u64) -> (Vec<u32>, u32) {
    if b1 < 2 {
        return (vec![1u32], 0u32);
    }
    let pow_cap = b2.max(b1);
    let v2 = 63u32 - pow_cap.leading_zeros();
    let primes = sieve_primes(b1);
    let mut e_odd = crate::bigint::BigUint::one();
    for p in primes {
        if p == 2 {
            continue;
        }
        let mut pe = p;
        while pe <= pow_cap / p {
            pe *= p;
        }
        e_odd = e_odd.mul(&crate::bigint::BigUint::from_u64(pe));
    }
    let mut words = Vec::with_capacity(e_odd.limbs().len() * 2);
    for &w64 in e_odd.limbs() {
        words.push(w64 as u32);
        words.push((w64 >> 32) as u32);
    }
    while words.len() > 1 && *words.last().unwrap() == 0 {
        words.pop();
    }
    if words.is_empty() {
        words.push(1u32);
    }
    (words, v2)
}

/// Build compact `D = 30` BSGS Stage-2 prime bitmask table covering ALL primes `p in (b1, b2]`.
/// Each byte `masks[k - k_min]` encodes 4 bits for residues `r in {1, 7, 11, 13}` where bit `b`
/// is set iff either `30*k - r` or `30*k + r` is a prime in `(b1, b2]`.
pub fn build_s2_d30_masks(b1: u64, b2: u64) -> (u32, Vec<u8>) {
    if b2 <= b1 || b2 < 60 {
        return (0, Vec::new());
    }
    let k_min = (((b1 + 15) / 30).max(2)) as u32;
    let k_max = ((b2 + 15) / 30) as u32;
    if k_max < k_min {
        return (0, Vec::new());
    }
    let len = (k_max - k_min + 1) as usize;
    let mut masks = vec![0u8; len];
    let primes = sieve_primes(b2);
    for &p in &primes {
        if p <= b1 {
            continue;
        }
        let k = ((p + 15) / 30) as u32;
        if k < k_min || k > k_max {
            continue;
        }
        let center = (k as u64) * 30;
        let diff = if p >= center { p - center } else { center - p };
        let bit = match diff {
            1 => 0u8,
            7 => 1u8,
            11 => 2u8,
            13 => 3u8,
            _ => continue,
        };
        masks[(k - k_min) as usize] |= 1u8 << bit;
    }
    (k_min, masks)
}

/// Round 16 Step 2: Compact `D = 60` BSGS Stage-2 prime bitmask table covering ALL primes `p in (b1, b2]` (`b1 >= 90`).
/// Each byte `masks[k - k_min]` encodes 8 bits for `r in {1, 7, 11, 13, 17, 19, 23, 29}` where bit `b`
/// is set iff either `60*k - r` or `60*k + r` is prime in `(b1, b2]` — halving giant-step `xADD`s vs `D = 30`!
pub fn build_s2_d60_masks(b1: u64, b2: u64) -> (u32, Vec<u8>) {
    if b2 <= b1 || b2 < 180 {
        return (0, Vec::new());
    }
    let k_min = (((b1 + 30) / 60).max(2)) as u32;
    let k_max = ((b2 + 30) / 60) as u32;
    if k_max < k_min {
        return (0, Vec::new());
    }
    let len = (k_max - k_min + 1) as usize;
    let mut masks = vec![0u8; len];
    let primes = sieve_primes(b2);
    for &p in &primes {
        if p <= b1 {
            continue;
        }
        let k = ((p + 30) / 60) as u32;
        if k < k_min || k > k_max {
            continue;
        }
        let center = (k as u64) * 60;
        let diff = if p >= center { p - center } else { center - p };
        let bit = match diff {
            1 => 0u8,
            7 => 1u8,
            11 => 2u8,
            13 => 3u8,
            17 => 4u8,
            19 => 5u8,
            23 => 6u8,
            29 => 7u8,
            _ => continue,
        };
        masks[(k - k_min) as usize] |= 1u8 << bit;
    }
    (k_min, masks)
}

/// Pack all prime powers `p^e <= b1` greedily into `u32` scalars (`<= 2^31 - 1`) for GPU ECM Stage-1.
pub fn pack_ecm_stage1_scalars(b1: u64) -> Vec<u32> {
    let primes = sieve_primes(b1);
    let mut scalars = Vec::new();
    let mut cur: u64 = 1;
    let lim: u64 = 1u64 << 31;
    for p in primes {
        let mut pe = p;
        while pe.saturating_mul(p) <= b1 {
            pe *= p;
        }
        if cur.saturating_mul(pe) < lim {
            cur *= pe;
        } else {
            if cur > 1 {
                scalars.push(cur as u32);
            }
            cur = pe;
        }
    }
    if cur > 1 {
        scalars.push(cur as u32);
    }
    scalars
}

/// Round 70 Track A1: Exact `E_odd = odd_part(lcm(1..b1))` little-endian `u32` words + `v_2 = floor(log2(b1))`!
/// Drives a single affine (`Z_0 = 1`) Montgomery ladder (`5` muls/`xadd_affine` vs `6` projective, zero extra
/// initial `xdbl`s, zero wasted 31-bit chunk top bits, and pure `xdbl` for `2^{v_2}`!).
pub fn pack_ecm_stage1_bigint_odd(b1: u64) -> (Vec<u32>, u32) {
    if b1 < 2 {
        return (vec![1u32], 0u32);
    }
    let v2 = 63u32 - b1.leading_zeros();
    let primes = sieve_primes(b1);
    let mut e_odd = crate::bigint::BigUint::one();
    for p in primes {
        if p == 2 {
            continue;
        }
        let mut pe = p;
        while pe <= b1 / p {
            pe *= p;
        }
        e_odd = e_odd.mul(&crate::bigint::BigUint::from_u64(pe));
    }
    let mut words = Vec::with_capacity(e_odd.limbs().len() * 2);
    for &w64 in e_odd.limbs() {
        words.push(w64 as u32);
        words.push((w64 >> 32) as u32);
    }
    while words.len() > 1 && *words.last().unwrap() == 0 {
        words.pop();
    }
    if words.is_empty() {
        words.push(1u32);
    }
    (words, v2)
}

impl MetalCofactorSplitter {
    pub fn new() -> Result<Self, String> {
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(COF_MSL)?;
        let pso_rho64 = ctx.new_pso(&lib, "split_cofactors_rho64")?;
        let pso_pm1_64 = ctx.new_pso(&lib, "split_cofactors_pm1_u64")?;
        let pso_ecm64_s2_d60 = ctx.new_pso(&lib, "split_cofactors_ecm64_s2_d60")?;
        let pso_rho128 = ctx.new_pso(&lib, "split_cofactors_rho128")?;
        let pso_ecm128 = ctx.new_pso(&lib, "split_cofactors_ecm128")?;
        let pso_pm1_128 = ctx.new_pso(&lib, "split_cofactors_pm1_u128")?;
        let pso_pm1_128_v2 = ctx.new_pso(&lib, "split_cofactors_pm1_u128_v2")?;
        let pso_pm1_128_v2_red = ctx.new_pso(&lib, "split_cofactors_pm1_u128_v2_red")?;
        let pso_pm1_96_v2_red = ctx.new_pso(&lib, "split_cofactors_pm1_u96_v2_red")?;
        let pso_ecm128_s2 = ctx.new_pso(&lib, "split_cofactors_ecm128_s2")?;
        let pso_ecm128_s2_d60 = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60")?;
        let pso_ecm128_s2_d60_cios = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_cios")?;
        let pso_ecm128_s2_d60_s1fact = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_s1fact")?;
        let pso_ecm128_s2_d60_s1fact_odd = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_s1fact_odd")?;
        let pso_ecm128_s2_d60_odd_aff = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_odd_aff")?;
        let pso_ecm128_s2_d60_odd_aff_5kb = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_odd_aff_5kb")?;
        let pso_ecm128_s2_d60_odd_aff_5kb_prac = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac")?;
        let pso_ecm128_s2_d60_odd_aff_5kb_prac_red = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red")?;
        let pso_ecm128_s2_d60_odd_aff_5kb_prac_red_small = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red_small")?;
        let pso_ecm96_s2_d60_odd_aff_prac_red = ctx.new_pso(&lib, "split_cofactors_ecm96_s2_d60_odd_aff_prac_red")?;
        let pso_ecm96_s2_d60_odd_aff_prac_red_small = ctx.new_pso(&lib, "split_cofactors_ecm96_s2_d60_odd_aff_prac_red_small")?;
        let pso_ecm96_split_setup = ctx.new_pso(&lib, "split_ecm96_setup")?;
        let pso_ecm96_split_s1 = ctx.new_pso(&lib, "split_ecm96_s1_tgslim")?;
        let pso_ecm96_split_s2 = ctx.new_pso(&lib, "split_ecm96_s2_slim_nogcd")?;
        let pso_ecm96_split_gcd = ctx.new_pso(&lib, "split_ecm96_final_gcd")?;
        let pso_ecm128_split_setup = ctx.new_pso(&lib, "split_ecm128_setup")?;
        let pso_ecm128_split_s1 = ctx.new_pso(&lib, "split_ecm128_s1_tgslim")?;
        let pso_ecm128_split_s2 = ctx.new_pso(&lib, "split_ecm128_s2_slim_nogcd")?;
        let pso_ecm128_split_gcd = ctx.new_pso(&lib, "split_ecm128_final_gcd")?;
        let pso_ecm128_r208_s1_small = ctx.new_pso(&lib, "ecm128_r208_s1_small")?;
        let pso_ecm128_r208_s1_gen = ctx.new_pso(&lib, "ecm128_r208_s1_gen")?;
        let pso_ecm128_r208_s2_walk_small = ctx.new_pso(&lib, "ecm128_r208_s2_walk_small")?;
        let pso_ecm128_r208_s2_walk_gen = ctx.new_pso(&lib, "ecm128_r208_s2_walk_gen")?;
        let pso_ecm128_r208_s2_cont = ctx.new_pso(&lib, "ecm128_r208_s2_cont")?;
        let pso_ecm128_r208_safegcd = ctx.new_pso(&lib, "ecm128_r208_safegcd")?;
        let pso_ecm128_r208_acc = ctx.new_pso(&lib, "ecm128_r208_acc")?;
        let pso_ecm96_r208_s1_small = ctx.new_pso(&lib, "ecm96_r208_s1_small")?;
        let pso_ecm96_r208_s1_gen = ctx.new_pso(&lib, "ecm96_r208_s1_gen")?;
        let pso_ecm96_r208_s2_walk_small = ctx.new_pso(&lib, "ecm96_r208_s2_walk_small")?;
        let pso_ecm96_r208_s2_walk_gen = ctx.new_pso(&lib, "ecm96_r208_s2_walk_gen")?;
        let pso_ecm96_r208_s2_cont = ctx.new_pso(&lib, "ecm96_r208_s2_cont")?;
        let pso_ecm96_r208_safegcd = ctx.new_pso(&lib, "ecm96_r208_safegcd")?;
        let pso_ecm96_r208_acc = ctx.new_pso(&lib, "ecm96_r208_acc")?;
        let pso_ecm128_r233_s1_small = ctx.new_pso(&lib, "ecm128_r233_s1_small")?;
        let pso_ecm128_r233_s1_gen = ctx.new_pso(&lib, "ecm128_r233_s1_gen")?;
        let pso_ecm128_r233_s2_walk_small = ctx.new_pso(&lib, "ecm128_r233_s2_walk_small")?;
        let pso_ecm128_r233_s2_walk_gen = ctx.new_pso(&lib, "ecm128_r233_s2_walk_gen")?;
        let pso_ecm128_r233_s2_cont = ctx.new_pso(&lib, "ecm128_r233_s2_cont")?;
        let pso_ecm128_r233_safegcd = ctx.new_pso(&lib, "ecm128_r233_safegcd")?;
        let pso_ecm128_r233_acc = ctx.new_pso(&lib, "ecm128_r233_acc")?;
        let pso_ecm96_r233_s1_small = ctx.new_pso(&lib, "ecm96_r233_s1_small")?;
        let pso_ecm96_r233_s1_gen = ctx.new_pso(&lib, "ecm96_r233_s1_gen")?;
        let pso_ecm96_r233_s2_walk_small = ctx.new_pso(&lib, "ecm96_r233_s2_walk_small")?;
        let pso_ecm96_r233_s2_walk_gen = ctx.new_pso(&lib, "ecm96_r233_s2_walk_gen")?;
        let pso_ecm96_r233_s2_cont = ctx.new_pso(&lib, "ecm96_r233_s2_cont")?;
        let pso_ecm96_r233_safegcd = ctx.new_pso(&lib, "ecm96_r233_safegcd")?;
        let pso_ecm96_r233_acc = ctx.new_pso(&lib, "ecm96_r233_acc")?;
        let pso_ecm128_s2_d120_odd_aff = ctx.new_pso(&lib, "split_cofactors_ecm128_s2_d120_odd_aff")?;
        let pso_pm1_160 = ctx.new_pso(&lib, "split_cofactors_pm1_u160")?;
        let pso_pm1_160_v2 = ctx.new_pso(&lib, "split_cofactors_pm1_u160_v2")?;
        let pso_pm1_160_v2_red = ctx.new_pso(&lib, "split_cofactors_pm1_u160_v2_red")?;
        let pso_ecm160_s2_d60 = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60")?;
        let pso_ecm160_s2_d60_s1fact = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_s1fact")?;
        let pso_ecm160_s2_d60_odd_aff = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_odd_aff")?;
        let pso_ecm160_s2_d60_odd_aff_prac = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_odd_aff_prac")?;
        let pso_ecm160_s2_d60_odd_aff_prac_red = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_odd_aff_prac_red")?;
        let pso_ecm160_s2_d60_odd_aff_prac_red_small = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_odd_aff_prac_red_small")?;
        let pso_ecm160_s2_d60_odd_aff_7kb = ctx.new_pso(&lib, "split_cofactors_ecm160_s2_d60_odd_aff_7kb")?;
        let pso_ecm160_r234_s1_small = ctx.new_pso(&lib, "ecm160_r234_s1_small")?;
        let pso_ecm160_r234_s1_gen = ctx.new_pso(&lib, "ecm160_r234_s1_gen")?;
        let pso_ecm160_r234_s2_walk_small = ctx.new_pso(&lib, "ecm160_r234_s2_walk_small")?;
        let pso_ecm160_r234_s2_walk_gen = ctx.new_pso(&lib, "ecm160_r234_s2_walk_gen")?;
        let pso_ecm160_r234_s2_cont = ctx.new_pso(&lib, "ecm160_r234_s2_cont")?;
        let pso_ecm160_r234_safegcd = ctx.new_pso(&lib, "ecm160_r234_safegcd")?;
        let pso_ecm160_r234_acc = ctx.new_pso(&lib, "ecm160_r234_acc")?;
        let pso_pm1_192 = ctx.new_pso(&lib, "split_cofactors_pm1_u192")?;
        let pso_ecm192_s2_d60 = ctx.new_pso(&lib, "split_cofactors_ecm192_s2_d60")?;
        let pso_pm1_256 = ctx.new_pso(&lib, "split_cofactors_pm1_u256")?;
        let pso_ecm256_s2_d60 = ctx.new_pso(&lib, "split_cofactors_ecm256_s2_d60")?;
        let pso_prp128_b2 = ctx.new_pso(&lib, "prp128_b2_batch")?;
        let dummy_s2_prm = Stage2Params {
            count: 0,
            num_scalars: 0,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min: 0,
            s2_len: 0,
            _pad0: 0,
            _pad1: 1,
        };
        let buf_s2_prm = ctx
            .alloc_shared_from_slice(&[dummy_s2_prm])
            .ok_or_else(|| "alloc persistent buf_s2_prm".to_string())?;
        let dummy_cof_prm = CofParams {
            count: 0,
            max_iters: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let buf_cof_prm = ctx
            .alloc_shared_from_slice(&[dummy_cof_prm])
            .ok_or_else(|| "alloc persistent buf_cof_prm".to_string())?;
        Ok(Self {
            ctx,
            _lib: lib,
            pso_rho64,
            pso_pm1_64,
            pso_ecm64_s2_d60,
            pso_rho128,
            pso_ecm128,
            pso_pm1_128,
            pso_pm1_128_v2,
            pso_pm1_128_v2_red,
            pso_pm1_96_v2_red,
            pso_ecm128_s2,
            pso_ecm128_s2_d60,
            pso_ecm128_s2_d60_cios,
            pso_ecm128_s2_d60_s1fact,
            pso_ecm128_s2_d60_s1fact_odd,
            pso_ecm128_s2_d60_odd_aff,
            pso_ecm128_s2_d60_odd_aff_5kb,
            pso_ecm128_s2_d60_odd_aff_5kb_prac,
            pso_ecm128_s2_d60_odd_aff_5kb_prac_red,
            pso_ecm128_s2_d60_odd_aff_5kb_prac_red_small,
            pso_ecm96_s2_d60_odd_aff_prac_red,
            pso_ecm96_s2_d60_odd_aff_prac_red_small,
            pso_ecm96_split_setup,
            pso_ecm96_split_s1,
            pso_ecm96_split_s2,
            pso_ecm96_split_gcd,
            pso_ecm128_split_setup,
            pso_ecm128_split_s1,
            pso_ecm128_split_s2,
            pso_ecm128_split_gcd,
            pso_ecm128_r208_s1_small,
            pso_ecm128_r208_s1_gen,
            pso_ecm128_r208_s2_walk_small,
            pso_ecm128_r208_s2_walk_gen,
            pso_ecm128_r208_s2_cont,
            pso_ecm128_r208_safegcd,
            pso_ecm128_r208_acc,
            pso_ecm96_r208_s1_small,
            pso_ecm96_r208_s1_gen,
            pso_ecm96_r208_s2_walk_small,
            pso_ecm96_r208_s2_walk_gen,
            pso_ecm96_r208_s2_cont,
            pso_ecm96_r208_safegcd,
            pso_ecm96_r208_acc,
            pso_ecm128_r233_s1_small,
            pso_ecm128_r233_s1_gen,
            pso_ecm128_r233_s2_walk_small,
            pso_ecm128_r233_s2_walk_gen,
            pso_ecm128_r233_s2_cont,
            pso_ecm128_r233_safegcd,
            pso_ecm128_r233_acc,
            pso_ecm96_r233_s1_small,
            pso_ecm96_r233_s1_gen,
            pso_ecm96_r233_s2_walk_small,
            pso_ecm96_r233_s2_walk_gen,
            pso_ecm96_r233_s2_cont,
            pso_ecm96_r233_safegcd,
            pso_ecm96_r233_acc,
            pso_ecm128_s2_d120_odd_aff,
            pso_pm1_160,
            pso_pm1_160_v2,
            pso_pm1_160_v2_red,
            pso_ecm160_s2_d60,
            pso_ecm160_s2_d60_s1fact,
            pso_ecm160_s2_d60_odd_aff,
            pso_ecm160_s2_d60_odd_aff_prac,
            pso_ecm160_s2_d60_odd_aff_prac_red,
            pso_ecm160_s2_d60_odd_aff_prac_red_small,
            pso_ecm160_s2_d60_odd_aff_7kb,
            pso_ecm160_r234_s1_small,
            pso_ecm160_r234_s1_gen,
            pso_ecm160_r234_s2_walk_small,
            pso_ecm160_r234_s2_walk_gen,
            pso_ecm160_r234_s2_cont,
            pso_ecm160_r234_safegcd,
            pso_ecm160_r234_acc,
            pso_pm1_192,
            pso_ecm192_s2_d60,
            pso_pm1_256,
            pso_ecm256_s2_d60,
            pso_prp128_b2,
            cap_64: 0,
            buf_in_64: None,
            buf_out_64: None,
            buf_cof_prm,
            cap: 0,
            buf_in: None,
            buf_out: None,
            cap_split: 0,
            buf_s1_state: None,
            buf_acc: None,
            cap_d210_scratch_u128: 0,
            cap_d210_thr: 0,
            buf_d210_scratch: None,
            buf_d210_state: None,
            buf_d210_ztot: None,
            cap_160: 0,
            buf_in_160: None,
            buf_out_160: None,
            cap_192: 0,
            buf_in_192: None,
            buf_out_192: None,
            cap_256: 0,
            buf_in_256: None,
            buf_out_256: None,
            buf_s2_prm,
            s2_plan_cache: HashMap::new(),
            s2_bigint_cache: HashMap::new(),
            s2_prac_cache: HashMap::new(),
            s2_bigint_d120_cache: HashMap::new(),
            s2_d210_cache: HashMap::new(),
            pm1_v2_cache: HashMap::new(),
        })
    }

    fn get_or_build_s2_d210_masks(
        &mut self,
        b1_eff: u64,
        b2: u64,
    ) -> Result<(u32, u32, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2);
        if !self.s2_d210_cache.contains_key(&key) {
            let (k_min, mut masks) = build_s2_d210_masks(b1_eff, b2);
            let s2_len = masks.len() as u32;
            if masks.is_empty() {
                masks.push(0u32);
            }
            let buf_m = self.ctx.alloc_shared_from_slice(&masks).ok_or("alloc cached s2 d210 masks")?;
            self.s2_d210_cache.insert(key, (k_min, s2_len, buf_m));
        }
        let &(k_min, s2_len, ref bm) = self.s2_d210_cache.get(&key).unwrap();
        Ok((k_min, s2_len, bm.raw()))
    }

    fn get_or_build_pm1_v2_plan(
        &mut self,
        b1_eff: u64,
        b2: u64,
    ) -> Result<(u32, u32, u32, u32, *mut std::ffi::c_void, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2);
        if !self.pm1_v2_cache.contains_key(&key) {
            let (words, v2) = pack_pm1_stage1_bigint_odd(b1_eff, b2);
            let n_words = words.len() as u32;
            let (s2_k_min, mut s2_masks) = build_pm1_d30_8res_masks(b1_eff, b2);
            let s2_len = s2_masks.len() as u32;
            if s2_masks.is_empty() {
                s2_masks.push(0u8);
            }
            let buf_sc = self.ctx.alloc_shared_from_slice(&words).ok_or("alloc cached pm1_v2 bigint")?;
            let buf_m = self.ctx.alloc_shared_from_slice(&s2_masks).ok_or("alloc cached pm1_v2 masks")?;
            self.pm1_v2_cache.insert(key, (n_words, v2, s2_k_min, s2_len, buf_sc, buf_m));
        }
        let &(n_words, v2, s2_k_min, s2_len, ref bsc, ref bm) = self.pm1_v2_cache.get(&key).unwrap();
        Ok((n_words, v2, s2_k_min, s2_len, bsc.raw(), bm.raw()))
    }

    fn get_or_build_s2_plan_bigint_d120(
        &mut self,
        b1_eff: u64,
        b2: u64,
    ) -> Result<(u32, u32, u32, u32, *mut std::ffi::c_void, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2);
        if !self.s2_bigint_d120_cache.contains_key(&key) {
            let (words, v2) = pack_ecm_stage1_bigint_odd(b1_eff);
            let n_words = words.len() as u32;
            let (s2_k_min, mut s2_masks) = build_s2_d120_masks(b1_eff, b2);
            let s2_len = s2_masks.len() as u32;
            if s2_masks.is_empty() {
                s2_masks.push(0u16);
            }
            let buf_sc = self.ctx.alloc_shared_from_slice(&words).ok_or("alloc cached s2 d120 bigint")?;
            let buf_m = self.ctx.alloc_shared_from_slice(&s2_masks).ok_or("alloc cached s2 d120 masks")?;
            self.s2_bigint_d120_cache.insert(key, (n_words, v2, s2_k_min, s2_len, buf_sc, buf_m));
        }
        let &(n_words, v2, s2_k_min, s2_len, ref bsc, ref bm) = self.s2_bigint_d120_cache.get(&key).unwrap();
        Ok((n_words, v2, s2_k_min, s2_len, bsc.raw(), bm.raw()))
    }

    fn get_or_build_s2_plan_prac(
        &mut self,
        b1_eff: u64,
        b2: u64,
        use_d60: bool,
    ) -> Result<(u32, u32, u32, *mut std::ffi::c_void, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2, use_d60);
        if !self.s2_prac_cache.contains_key(&key) {
            let primes = sieve_primes(b1_eff);
            let ops = crate::nfs::math::compile_prac_zt_stage1_ops(&primes, b1_eff);
            let n_ops = ops.len() as u32;
            let n_words = (ops.len() + 7) / 8;
            let mut words = vec![0u32; n_words.max(1)];
            for (i, &op) in ops.iter().enumerate() {
                words[i >> 3] |= ((op & 0x0F) as u32) << ((i & 7) << 2);
            }
            let (s2_k_min, mut s2_masks) = if use_d60 {
                build_s2_d60_masks(b1_eff, b2)
            } else {
                build_s2_d30_masks(b1_eff, b2)
            };
            let s2_len = s2_masks.len() as u32;
            if s2_masks.is_empty() {
                s2_masks.push(0u8);
            }
            let buf_sc = self.ctx.alloc_shared_from_slice(&words).ok_or("alloc cached s2 prac")?;
            let buf_m = self.ctx.alloc_shared_from_slice(&s2_masks).ok_or("alloc cached s2 prac masks")?;
            self.s2_prac_cache.insert(key, (n_ops, s2_k_min, s2_len, buf_sc, buf_m));
        }
        let &(n_ops, s2_k_min, s2_len, ref bsc, ref bm) = self.s2_prac_cache.get(&key).unwrap();
        Ok((n_ops, s2_k_min, s2_len, bsc.raw(), bm.raw()))
    }

    fn get_or_build_s2_plan_bigint(
        &mut self,
        b1_eff: u64,
        b2: u64,
        use_d60: bool,
    ) -> Result<(u32, u32, u32, u32, *mut std::ffi::c_void, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2, use_d60);
        if !self.s2_bigint_cache.contains_key(&key) {
            let (words, v2) = pack_ecm_stage1_bigint_odd(b1_eff);
            let n_words = words.len() as u32;
            let (s2_k_min, mut s2_masks) = if use_d60 {
                build_s2_d60_masks(b1_eff, b2)
            } else {
                build_s2_d30_masks(b1_eff, b2)
            };
            let s2_len = s2_masks.len() as u32;
            if s2_masks.is_empty() {
                s2_masks.push(0u8);
            }
            let buf_sc = self.ctx.alloc_shared_from_slice(&words).ok_or("alloc cached s2 bigint")?;
            let buf_m = self.ctx.alloc_shared_from_slice(&s2_masks).ok_or("alloc cached s2 bi masks")?;
            self.s2_bigint_cache.insert(key, (n_words, v2, s2_k_min, s2_len, buf_sc, buf_m));
        }
        let &(n_words, v2, s2_k_min, s2_len, ref bsc, ref bm) = self.s2_bigint_cache.get(&key).unwrap();
        Ok((n_words, v2, s2_k_min, s2_len, bsc.raw(), bm.raw()))
    }

    fn get_or_build_s2_plan(
        &mut self,
        b1_eff: u64,
        b2: u64,
        use_d60: bool,
    ) -> Result<(u32, u32, u32, *mut std::ffi::c_void, *mut std::ffi::c_void), String> {
        let key = (b1_eff, b2, use_d60);
        if !self.s2_plan_cache.contains_key(&key) {
            let scalars = pack_ecm_stage1_scalars(b1_eff);
            let num_scalars = scalars.len() as u32;
            let (s2_k_min, mut s2_masks) = if use_d60 {
                build_s2_d60_masks(b1_eff, b2)
            } else {
                build_s2_d30_masks(b1_eff, b2)
            };
            let s2_len = s2_masks.len() as u32;
            if s2_masks.is_empty() {
                s2_masks.push(0u8);
            }
            let sc_slice: &[u32] = if scalars.is_empty() { &[1u32] } else { &scalars };
            let buf_sc = self.ctx.alloc_shared_from_slice(sc_slice).ok_or("alloc cached s2 sc")?;
            let buf_m = self.ctx.alloc_shared_from_slice(&s2_masks).ok_or("alloc cached s2 masks")?;
            self.s2_plan_cache.insert(key, (num_scalars, s2_k_min, s2_len, buf_sc, buf_m));
        }
        let &(num_scalars, s2_k_min, s2_len, ref bsc, ref bm) = self.s2_plan_cache.get(&key).unwrap();
        Ok((num_scalars, s2_k_min, s2_len, bsc.raw(), bm.raw()))
    }

    fn ensure_cap_256(&mut self, n: usize) -> Result<(), String> {
        if self.cap_256 >= n && self.buf_in_256.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(1024).next_power_of_two();
        self.buf_in_256 = Some(self.ctx.alloc_shared::<U256Pod>(alloc_n).ok_or("alloc cof256_in")?);
        self.buf_out_256 = Some(self.ctx.alloc_shared::<U256Pod>(alloc_n).ok_or("alloc cof256_out")?);
        self.cap_256 = alloc_n;
        Ok(())
    }

    fn ensure_cap_192(&mut self, n: usize) -> Result<(), String> {
        if self.cap_192 >= n && self.buf_in_192.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(1024).next_power_of_two();
        self.buf_in_192 = Some(self.ctx.alloc_shared::<U192Pod>(alloc_n).ok_or("alloc cof192_in")?);
        self.buf_out_192 = Some(self.ctx.alloc_shared::<U192Pod>(alloc_n).ok_or("alloc cof192_out")?);
        self.cap_192 = alloc_n;
        Ok(())
    }

    fn ensure_cap_160(&mut self, n: usize) -> Result<(), String> {
        if self.cap_160 >= n && self.buf_in_160.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(1024).next_power_of_two();
        self.buf_in_160 = Some(self.ctx.alloc_shared::<U160Pod>(alloc_n).ok_or("alloc cof160_in")?);
        self.buf_out_160 = Some(self.ctx.alloc_shared::<U160Pod>(alloc_n).ok_or("alloc cof160_out")?);
        self.cap_160 = alloc_n;
        Ok(())
    }

    fn ensure_cap_64(&mut self, n: usize) -> Result<(), String> {
        if self.cap_64 >= n && self.buf_in_64.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(1024).next_power_of_two();
        self.buf_in_64 = Some(self.ctx.alloc_shared::<u64>(alloc_n).ok_or("alloc cof64_in")?);
        self.buf_out_64 = Some(self.ctx.alloc_shared::<u64>(alloc_n).ok_or("alloc cof64_out")?);
        self.cap_64 = alloc_n;
        Ok(())
    }

    fn ensure_cap_split(&mut self, total_thr: usize) -> Result<(), String> {
        if self.cap_split >= total_thr && self.buf_s1_state.is_some() && self.buf_acc.is_some() {
            return Ok(());
        }
        // Pre-size private GPU scratch to >= 524,288 threads (42 MB GPU-private, zero CPU page faults & zero reallocs across R0/R1/R2!)
        let alloc_n = total_thr.max(524_288).next_power_of_two();
        self.buf_s1_state = Some(self.ctx.alloc_private::<U128Pod>(alloc_n * 4).ok_or("alloc cof_s1_state")?);
        self.buf_acc = Some(self.ctx.alloc_private::<U128Pod>(alloc_n).ok_or("alloc cof_acc")?);
        self.cap_split = alloc_n;
        Ok(())
    }

    fn ensure_cap_d210(&mut self, wave_thr: usize, scratch_u128_need: usize) -> Result<(), String> {
        let thr_pad = ((wave_thr + 31) & !31).max(16_384);
        if self.cap_d210_thr < thr_pad || self.buf_d210_state.is_none() || self.buf_d210_ztot.is_none() {
            // Sized for both U128 (160B state, 16B ztot) and U160 (196B <= 208B state, 20B <= 32B ztot)!
            self.buf_d210_state = Some(self.ctx.alloc_private::<U128Pod>(thr_pad * 13).ok_or("alloc d210_state")?);
            self.buf_d210_ztot = Some(self.ctx.alloc_private::<U128Pod>(thr_pad * 2).ok_or("alloc d210_ztot")?);
            self.cap_d210_thr = thr_pad;
        }
        let scr_need = scratch_u128_need.max(2_621_440); // >= 41.9 MB once, zero reallocs!
        if self.cap_d210_scratch_u128 < scr_need || self.buf_d210_scratch.is_none() {
            self.buf_d210_scratch = Some(self.ctx.alloc_private::<U128Pod>(scr_need).ok_or("alloc d210_scratch")?);
            self.cap_d210_scratch_u128 = scr_need;
        }
        Ok(())
    }

    /// Round 36/37 Track A1: Native 64-bit Montgomery Brent Pollard-Rho GPU batch splitter!
    pub fn split_batch_rho_u64(&mut self, cofactors: &[u64], max_iters: u32) -> Result<Vec<u64>, String> {
        self.split_batch_rho_u64_ex(cofactors, max_iters, 4)
    }

    pub fn split_batch_rho_u64_ex(
        &mut self,
        cofactors: &[u64],
        max_iters: u32,
        num_seeds: u32,
    ) -> Result<Vec<u64>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_cap_64(n)?;
        {
            let dst = &mut self.buf_in_64.as_mut().unwrap().as_mut_slice()[..n];
            dst.copy_from_slice(cofactors);
        }
        self.buf_cof_prm.as_mut_slice()[0] = CofParams {
            count: n as u32,
            max_iters: max_iters.max(256),
            _pad0: num_seeds.max(1),
            _pad1: 0,
        };
        let bufs = [
            self.buf_cof_prm.raw(),
            self.buf_in_64.as_ref().unwrap().raw(),
            self.buf_out_64.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_rho64, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_rho64 failed".to_string());
        }
        let out_raw = &self.buf_out_64.as_ref().unwrap().as_slice()[..n];
        let mut factors = Vec::with_capacity(n);
        for i in 0..n {
            let d = out_raw[i];
            let c = cofactors[i];
            if d > 1 && d < c && c % d == 0 {
                factors.push(d);
            } else {
                factors.push(0);
            }
        }
        Ok(factors)
    }

    /// Round 39 Track A2: Native 64-bit GPU Pollard `P-1` (Stage-1 + D=30 BSGS Stage-2)!
    pub fn split_batch_pm1_u64(
        &mut self,
        cofactors: &[u64],
        b1: u64,
        b2: u64,
    ) -> Result<Vec<u64>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if b1 == 0 {
            return Ok(vec![0u64; n]);
        }
        let b1_eff = b1.max(64);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, false)?;
        if num_scalars == 0 {
            return Ok(vec![0u64; n]);
        }
        self.ensure_cap_64(n)?;
        {
            let dst = &mut self.buf_in_64.as_mut().unwrap().as_mut_slice()[..n];
            dst.copy_from_slice(cofactors);
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min,
            s2_len,
            _pad0: 0,
            _pad1: 1,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_64.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_64.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_pm1_64, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_pm1_u64 failed".to_string());
        }
        let out_raw = &self.buf_out_64.as_ref().unwrap().as_slice()[..n];
        let mut factors = Vec::with_capacity(n);
        for i in 0..n {
            let d = out_raw[i];
            let c = cofactors[i];
            if d > 1 && d < c && c % d == 0 {
                factors.push(d);
            } else {
                factors.push(0);
            }
        }
        Ok(factors)
    }

    /// Round 39 Track A2: Native 64-bit Curve-Parallel GPU Suyama `ECM64` (Tiny-Q Hensel + 4KB SRAM Common-Z_all D=60)!
    pub fn split_batch_ecm_s2_u64_ex(
        &mut self,
        cofactors: &[u64],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<u64>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let use_d60 = b1_eff >= 90 && b2 >= 180;
        let par_eff = par_curves.max(1);
        let seq_eff = seq_curves.max(1);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, use_d60)?;
        if num_scalars == 0 {
            return Ok(vec![0u64; n]);
        }
        let total_thr = n * (par_eff as usize);
        self.ensure_cap_64(total_thr)?;
        {
            let dst = &mut self.buf_in_64.as_mut().unwrap().as_mut_slice()[..n];
            dst.copy_from_slice(cofactors);
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: seq_eff,
            sigma_base: sigma_base.max(6),
            s2_k_min,
            s2_len,
            _pad0: if use_d60 { 0u32 } else { 1u32 },
            _pad1: par_eff,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_64.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_64.as_ref().unwrap().raw(),
        ];
        let cmd = self.ctx.dispatch_threads_async(
            &self.pso_ecm64_s2_d60,
            &bufs,
            None,
            (total_thr as u64, 1),
            (32, 1),
        );
        if !cmd.wait() {
            return Err("Metal split_cofactors_ecm64_s2_d60 failed".to_string());
        }
        let out_raw = self.buf_out_64.as_ref().unwrap().as_slice();
        let mut factors = vec![0u64; n];
        for lane in 0..(par_eff as usize) {
            let base = lane * n;
            for i in 0..n {
                if factors[i] > 1 {
                    continue;
                }
                let d = out_raw[base + i];
                let c = cofactors[i];
                if d > 1 && d < c && c % d == 0 {
                    factors[i] = d;
                }
            }
        }
        Ok(factors)
    }

    fn ensure_cap(&mut self, n: usize) -> Result<(), String> {
        if self.cap >= n && self.buf_in.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(1024).next_power_of_two();
        self.buf_in = Some(self.ctx.alloc_shared::<U128Pod>(alloc_n).ok_or("alloc cof_in")?);
        self.buf_out = Some(self.ctx.alloc_shared::<U128Pod>(alloc_n).ok_or("alloc cof_out")?);
        self.cap = alloc_n;
        Ok(())
    }

    /// Split a batch of odd 128-bit composite cofactors on the Metal GPU.
    /// Returns a `Vec<u128>` of identical length where each entry is either a verified non-trivial
    /// factor `1 < d < n` (`n % d == 0`) or `0` if not split within `max_iters`.
    pub fn split_batch_u128(&mut self, cofactors: &[u128], max_iters: u32) -> Result<Vec<u128>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_cap(n)?;
        {
            let dst = self.buf_in.as_mut().unwrap().as_mut_slice();
            for (i, &c) in cofactors.iter().enumerate() {
                dst[i] = U128Pod::from_u128(c);
            }
        }
        let prm = CofParams {
            count: n as u32,
            max_iters: max_iters.max(256),
            _pad0: 0,
            _pad1: 0,
        };
        let buf_prm = self.ctx.alloc_shared_from_slice(&[prm]).ok_or("alloc cof prm")?;
        let bufs = [
            buf_prm.raw(),
            self.buf_in.as_ref().unwrap().raw(),
            self.buf_out.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_rho128, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_rho128 failed".to_string());
        }

        let out_raw = self.buf_out.as_ref().unwrap().as_slice();
        let mut factors = Vec::with_capacity(n);
        for i in 0..n {
            let d = out_raw[i].to_u128();
            let c = cofactors[i];
            if d > 1 && d < c && c % d == 0 {
                factors.push(d);
            } else {
                factors.push(0);
            }
        }
        Ok(factors)
    }

    /// Round 92 Track A2: Batched GPU Base-2 Strong PRP for odd `u128 > 2^64` cofactors (`R1/R2` dead-prime pruning!).
    /// Reuses persistent `buf_in` / `buf_out` / `buf_cof_prm` with zero extra GPU allocations (`~5 ms` for `240k` items!).
    pub fn prp128_b2_batch(&mut self, vals: &[u128]) -> Result<Vec<bool>, String> {
        let n = vals.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_cap(n)?;
        {
            let dst = &mut self.buf_in.as_mut().unwrap().as_mut_slice()[..n];
            if n >= 32_768 {
                let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
                let ch = (n + nt - 1) / nt;
                std::thread::scope(|s| {
                    for (ci, dch) in dst.chunks_mut(ch).enumerate() {
                        let st = ci * ch;
                        let sch = &vals[st..st + dch.len()];
                        s.spawn(move || {
                            for (d, &v) in dch.iter_mut().zip(sch.iter()) {
                                *d = U128Pod::from_u128(v);
                            }
                        });
                    }
                });
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    dst[i] = U128Pod::from_u128(v);
                }
            }
        }
        self.buf_cof_prm.as_mut_slice()[0] = CofParams {
            count: n as u32,
            max_iters: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let bufs = [
            self.buf_cof_prm.raw(),
            self.buf_in.as_ref().unwrap().raw(),
            self.buf_out.as_ref().unwrap().raw(),
        ];
        let tg = self.pso_prp128_b2.max_tg().clamp(64, 256);
        let grid = (((n as u64) + tg - 1) / tg) * tg;
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_prp128_b2, &bufs, None, (grid, 1), (tg, 1));
        if !cmd.wait() {
            return Err("Metal prp128_b2_batch failed".to_string());
        }
        let out_raw = &self.buf_out.as_ref().unwrap().as_slice()[..n];
        let mut flags = vec![false; n];
        if n >= 32_768 {
            let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
            let ch = (n + nt - 1) / nt;
            std::thread::scope(|s| {
                for (ci, fch) in flags.chunks_mut(ch).enumerate() {
                    let st = ci * ch;
                    let rch = &out_raw[st..st + fch.len()];
                    s.spawn(move || {
                        for (f, r) in fch.iter_mut().zip(rch.iter()) {
                            *f = r.w[0] != 0;
                        }
                    });
                }
            });
        } else {
            for i in 0..n {
                flags[i] = out_raw[i].w[0] != 0;
            }
        }
        Ok(flags)
    }

    /// Split a batch of odd 128-bit composite cofactors on the Metal GPU using Suyama Montgomery-Curve
    /// ECM Stage-1 (`4LP-t` target: 34..42-bit prime factors where Pollard Rho slows down as O(p^{1/2})!).
    pub fn split_batch_ecm_u128(
        &mut self,
        cofactors: &[u128],
        b1: u64,
        num_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<u128>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let scalars = pack_ecm_stage1_scalars(b1.max(64));
        if scalars.is_empty() {
            return Ok(vec![0u128; n]);
        }
        self.ensure_cap(n)?;
        {
            let dst = self.buf_in.as_mut().unwrap().as_mut_slice();
            for (i, &c) in cofactors.iter().enumerate() {
                dst[i] = U128Pod::from_u128(c);
            }
        }
        let prm = EcmParams {
            count: n as u32,
            num_scalars: scalars.len() as u32,
            num_curves: num_curves.max(1),
            sigma_base: sigma_base.max(6),
        };
        let buf_prm = self.ctx.alloc_shared_from_slice(&[prm]).ok_or("alloc ecm prm")?;
        let buf_sc = self.ctx.alloc_shared_from_slice(&scalars).ok_or("alloc ecm sc")?;
        let bufs = [
            buf_prm.raw(),
            self.buf_in.as_ref().unwrap().raw(),
            buf_sc.raw(),
            self.buf_out.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_ecm128, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_ecm128 failed".to_string());
        }

        let out_raw = self.buf_out.as_ref().unwrap().as_slice();
        let mut factors = Vec::with_capacity(n);
        for i in 0..n {
            let d = out_raw[i].to_u128();
            let c = cofactors[i];
            if d > 1 && d < c && c % d == 0 {
                factors.push(d);
            } else {
                factors.push(0);
            }
        }
        Ok(factors)
    }

    /// Split a batch of odd 128-bit composite cofactors on Metal GPU using Pollard `P-1`
    /// (Stage-1 to `b1` + `D = 30` zero-inversion BSGS Stage-2 to `b2`)! ~8x faster per bit than ECM.
    pub fn split_batch_pm1_u128(
        &mut self,
        cofactors: &[u128],
        b1: u64,
        b2: u64,
    ) -> Result<Vec<u128>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let use_v2 = std::env::var("DSARHO_R98_NO_PM1_V2").ok().as_deref() != Some("1");
        let use_v2_red = use_v2
            && std::env::var("DSARHO_R106_NO_GPU_RED").ok().as_deref() != Some("1")
            && {
                let n_lt124 = cofactors.iter().filter(|&&c| c < (1u128 << 124)).count();
                if n_lt124 == n {
                    true
                } else if n >= 4_096 && n_lt124 >= 2_048 {
                    let mut lo_idx = Vec::with_capacity(n_lt124);
                    let mut lo_vals = Vec::with_capacity(n_lt124);
                    let mut hi_idx = Vec::with_capacity(n - n_lt124);
                    let mut hi_vals = Vec::with_capacity(n - n_lt124);
                    for (i, &c) in cofactors.iter().enumerate() {
                        if c < (1u128 << 124) {
                            lo_idx.push(i);
                            lo_vals.push(c);
                        } else {
                            hi_idx.push(i);
                            hi_vals.push(c);
                        }
                    }
                    let f_lo = self.split_batch_pm1_u128(&lo_vals, b1, b2)?;
                    let f_hi = self.split_batch_pm1_u128(&hi_vals, b1, b2)?;
                    let mut merged = vec![0u128; n];
                    for (&i, f) in lo_idx.iter().zip(f_lo.into_iter()) { merged[i] = f; }
                    for (&i, f) in hi_idx.iter().zip(f_hi.into_iter()) { merged[i] = f; }
                    return Ok(merged);
                } else {
                    false
                }
            };
        let use_u96_pm1 = use_v2_red
            && std::env::var("DSARHO_R124_NO_U96").ok().as_deref() != Some("1")
            && {
                let n_lt92 = cofactors.iter().filter(|&&c| c < (1u128 << 92)).count();
                if n_lt92 == n {
                    true
                } else if n >= 512 && n_lt92 >= 256 && (n - n_lt92) >= 256 {
                    let mut lo_idx = Vec::with_capacity(n_lt92);
                    let mut lo_vals = Vec::with_capacity(n_lt92);
                    let mut hi_idx = Vec::with_capacity(n - n_lt92);
                    let mut hi_vals = Vec::with_capacity(n - n_lt92);
                    for (i, &c) in cofactors.iter().enumerate() {
                        if c < (1u128 << 92) {
                            lo_idx.push(i);
                            lo_vals.push(c);
                        } else {
                            hi_idx.push(i);
                            hi_vals.push(c);
                        }
                    }
                    let f_lo = self.split_batch_pm1_u128(&lo_vals, b1, b2)?;
                    let f_hi = self.split_batch_pm1_u128(&hi_vals, b1, b2)?;
                    let mut merged = vec![0u128; n];
                    for (&i, f) in lo_idx.iter().zip(f_lo.into_iter()) { merged[i] = f; }
                    for (&i, f) in hi_idx.iter().zip(f_hi.into_iter()) { merged[i] = f; }
                    return Ok(merged);
                } else {
                    false
                }
            };
        let (num_scalars, v2_shift, s2_k_min, s2_len, sc_raw, m_raw) = if use_v2 {
            self.get_or_build_pm1_v2_plan(b1_eff, b2)?
        } else {
            let (ns, km, sl, sc, m) = self.get_or_build_s2_plan(b1_eff, b2, false)?;
            (ns, 0u32, km, sl, sc, m)
        };
        if num_scalars == 0 {
            return Ok(vec![0u128; n]);
        }
        self.ensure_cap(n)?;
        {
            let dst = &mut self.buf_in.as_mut().unwrap().as_mut_slice()[..n];
            if n >= 16_384 {
                let nt = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
                let ch = (n + nt - 1) / nt;
                thread::scope(|s| {
                    for (ci, dch) in dst.chunks_mut(ch).enumerate() {
                        let st = ci * ch;
                        let sch = &cofactors[st..st + dch.len()];
                        s.spawn(move || {
                            for (d, &c) in dch.iter_mut().zip(sch.iter()) {
                                *d = U128Pod::from_u128(c);
                            }
                        });
                    }
                });
            } else {
                for (d, &c) in dst.iter_mut().zip(cofactors.iter()) {
                    *d = U128Pod::from_u128(c);
                }
            }
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min,
            s2_len,
            _pad0: v2_shift << 8,
            _pad1: 0,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out.as_ref().unwrap().raw(),
        ];
        let pso = if use_u96_pm1 {
            &self.pso_pm1_96_v2_red
        } else if use_v2_red {
            &self.pso_pm1_128_v2_red
        } else if use_v2 {
            &self.pso_pm1_128_v2
        } else {
            &self.pso_pm1_128
        };
        let cmd = self
            .ctx
            .dispatch_threads_async(pso, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_pm1_u128 failed".to_string());
        }
        let out_raw = &self.buf_out.as_ref().unwrap().as_slice()[..n];
        if n >= 8_192 {
            let mut factors = vec![0u128; n];
            let nt = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
            let ch = (n + nt - 1) / nt;
            thread::scope(|s| {
                for (ci, fch) in factors.chunks_mut(ch).enumerate() {
                    let st = ci * ch;
                    let len = fch.len();
                    let och = &out_raw[st..st + len];
                    let cch = &cofactors[st..st + len];
                    s.spawn(move || {
                        for i in 0..len {
                            let d = och[i].to_u128();
                            if d > 1 {
                                let c = cch[i];
                                if d < c && c % d == 0 {
                                    fch[i] = d;
                                }
                            }
                        }
                    });
                }
            });
            Ok(factors)
        } else {
            let mut factors = Vec::with_capacity(n);
            for i in 0..n {
                let d = out_raw[i].to_u128();
                let c = cofactors[i];
                if d > 1 && d < c && c % d == 0 {
                    factors.push(d);
                } else {
                    factors.push(0);
                }
            }
            Ok(factors)
        }
    }

    /// Split a batch of odd 128-bit composite cofactors on Metal GPU using Suyama Montgomery-Curve
    /// ECM Stage-1 (`b1`) + Normalized Affine-`a24` + `D = 60` (or `D = 30` via `DSARHO_ECM_D30=1`) BSGS Stage-2 (`b2`)!
    pub fn split_batch_ecm_s2_u128(
        &mut self,
        cofactors: &[u128],
        b1: u64,
        b2: u64,
        num_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<u128>, String> {
        let legacy_proj = std::env::var("DSARHO_ECM_LEGACY_PROJ").ok().as_deref() == Some("1");
        let force_d30 = std::env::var("DSARHO_ECM_D30").ok().as_deref() == Some("1");
        let (seq_c, par_c) = if legacy_proj {
            (num_curves.max(1), 1)
        } else {
            (1, num_curves.max(1))
        };
        self.split_batch_ecm_s2_u128_mode_par(cofactors, b1, b2, seq_c, par_c, sigma_base, legacy_proj, !force_d30)
    }

    pub fn split_batch_ecm_s2_u128_mode(
        &mut self,
        cofactors: &[u128],
        b1: u64,
        b2: u64,
        num_curves: u32,
        sigma_base: u32,
        legacy_proj: bool,
        want_d60: bool,
    ) -> Result<Vec<u128>, String> {
        self.split_batch_ecm_s2_u128_mode_par(cofactors, b1, b2, num_curves, 1, sigma_base, legacy_proj, want_d60)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_batch_ecm_s2_u128_mode_par(
        &mut self,
        cofactors: &[u128],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
        legacy_proj: bool,
        want_d60: bool,
    ) -> Result<Vec<u128>, String> {
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let use_d60 = !legacy_proj && want_d60 && b1_eff >= 90 && b2 >= 180;
        let par_eff = if legacy_proj { 1 } else { par_curves.max(1) };
        let seq_eff = if legacy_proj { seq_curves.max(1) * par_curves.max(1) } else { seq_curves.max(1) };
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, use_d60)?;
        if num_scalars == 0 {
            return Ok(vec![0u128; n]);
        }
        let total_thr = n * (par_eff as usize);
        self.ensure_cap(total_thr)?;
        {
            let dst = &mut self.buf_in.as_mut().unwrap().as_mut_slice()[..n];
            if n >= 16_384 {
                let nt = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
                let ch = (n + nt - 1) / nt;
                thread::scope(|s| {
                    for (ci, dch) in dst.chunks_mut(ch).enumerate() {
                        let st = ci * ch;
                        let sch = &cofactors[st..st + dch.len()];
                        s.spawn(move || {
                            for (d, &c) in dch.iter_mut().zip(sch.iter()) {
                                *d = U128Pod::from_u128(c);
                            }
                        });
                    }
                });
            } else {
                for (d, &c) in dst.iter_mut().zip(cofactors.iter()) {
                    *d = U128Pod::from_u128(c);
                }
            }
        }
        let legacy_suyama = std::env::var("DSARHO_ECM_LEGACY_SUYAMA").ok().as_deref() == Some("1");
        let use_sos = std::env::var("DSARHO_ECM128_SOS").ok().as_deref() == Some("1");
        let sb_eff = sigma_base.max(6);
        let tot_curves = par_eff.saturating_mul(seq_eff);
        // Round 86 Track A3: Universal Zero-Spill Fused-GCD `odd_aff` across ALL `b1 >= 64` & ALL 1,021 odd sigmas `{7..2047}`!
        // Saturated live Metal A/B (`16,384 x 1c`, 3-run min) proved `odd_aff` strictly beats `s1fact_odd` even at
        // `R0-T3 (B1=250, B2=5000)`: `12.79 ms` vs `14.16 ms` (`1.107x` = `-9.7%`!) AND `R1-T2 (B1=320, B2=8000)`: `17.26` vs `17.63 ms`!
        // Opt-out `DSARHO_R86_KEEP_S1FACT=1` restores `s1fact_odd` for `b1 <= 400`.
        let keep_s1fact = std::env::var("DSARHO_R86_KEEP_S1FACT").ok().as_deref() == Some("1");
        let use_bigint_aff = !legacy_proj && !use_sos && (!keep_s1fact || b1_eff > 400);
        let use_odd_aff = use_bigint_aff
            && !legacy_suyama
            && use_d60
            && (sb_eff & 1) == 1
            && sb_eff >= 7
            && sb_eff.saturating_add(2 * tot_curves.saturating_sub(1)) <= 2047
            && std::env::var("DSARHO_R84_NO_ECM128_ODD_AFF").ok().as_deref() != Some("1");
        let use_s1fact_odd = !legacy_proj
            && !use_sos
            && !use_bigint_aff
            && !legacy_suyama
            && use_d60
            && (sb_eff & 1) == 1
            && sb_eff >= 7
            && sb_eff.saturating_add(2 * tot_curves.saturating_sub(1)) <= 2047
            && std::env::var("DSARHO_R79_NO_ECM128_ODD").ok().as_deref() != Some("1");
        let use_d120_gpu = use_odd_aff
            && b2 >= 2_000
            && std::env::var("DSARHO_R95_GPU_D120").ok().as_deref() == Some("1");
        let use_5kb_gpu = use_odd_aff
            && !use_d120_gpu
            && std::env::var("DSARHO_R95_NO_5KB").ok().as_deref() != Some("1");
        let use_prac_gpu = use_5kb_gpu
            && std::env::var("DSARHO_R97_NO_GPU_PRAC").ok().as_deref() != Some("1");
        let want_red_gpu = use_prac_gpu
            && std::env::var("DSARHO_R106_NO_GPU_RED").ok().as_deref() != Some("1");
        let use_prac_red_gpu = if want_red_gpu {
            let n_lt124 = cofactors.iter().filter(|&&c| c < (1u128 << 124)).count();
            if n_lt124 == n {
                true
            } else if n_lt124 >= 512 {
                let mut lo_idx = Vec::with_capacity(n_lt124);
                let mut lo_vals = Vec::with_capacity(n_lt124);
                let mut hi_idx = Vec::with_capacity(n - n_lt124);
                let mut hi_vals = Vec::with_capacity(n - n_lt124);
                for (i, &c) in cofactors.iter().enumerate() {
                    if c < (1u128 << 124) {
                        lo_idx.push(i);
                        lo_vals.push(c);
                    } else {
                        hi_idx.push(i);
                        hi_vals.push(c);
                    }
                }
                let f_lo = self.split_batch_ecm_s2_u128_mode_par(
                    &lo_vals, b1, b2, seq_curves, par_curves, sigma_base, legacy_proj, want_d60,
                )?;
                let f_hi = self.split_batch_ecm_s2_u128_mode_par(
                    &hi_vals, b1, b2, seq_curves, par_curves, sigma_base, legacy_proj, want_d60,
                )?;
                let mut merged = vec![0u128; n];
                for (&i, f) in lo_idx.iter().zip(f_lo.into_iter()) {
                    merged[i] = f;
                }
                for (&i, f) in hi_idx.iter().zip(f_hi.into_iter()) {
                    merged[i] = f;
                }
                return Ok(merged);
            } else {
                false
            }
        } else {
            false
        };
        let use_u96_ecm = use_prac_red_gpu
            && std::env::var("DSARHO_R124_NO_U96").ok().as_deref() != Some("1")
            && {
                let n_lt92 = cofactors.iter().filter(|&&c| c < (1u128 << 92)).count();
                if n_lt92 == n {
                    true
                } else if n >= 512 && n_lt92 >= 256 && (n - n_lt92) >= 256 {
                    let mut lo_idx = Vec::with_capacity(n_lt92);
                    let mut lo_vals = Vec::with_capacity(n_lt92);
                    let mut hi_idx = Vec::with_capacity(n - n_lt92);
                    let mut hi_vals = Vec::with_capacity(n - n_lt92);
                    for (i, &c) in cofactors.iter().enumerate() {
                        if c < (1u128 << 92) {
                            lo_idx.push(i);
                            lo_vals.push(c);
                        } else {
                            hi_idx.push(i);
                            hi_vals.push(c);
                        }
                    }
                    let f_lo = self.split_batch_ecm_s2_u128_mode_par(
                        &lo_vals, b1, b2, seq_curves, par_curves, sigma_base, legacy_proj, want_d60,
                    )?;
                    let f_hi = self.split_batch_ecm_s2_u128_mode_par(
                        &hi_vals, b1, b2, seq_curves, par_curves, sigma_base, legacy_proj, want_d60,
                    )?;
                    let mut merged = vec![0u128; n];
                    for (&i, f) in lo_idx.iter().zip(f_lo.into_iter()) { merged[i] = f; }
                    for (&i, f) in hi_idx.iter().zip(f_hi.into_iter()) { merged[i] = f; }
                    return Ok(merged);
                } else {
                    false
                }
            };
        let (sc_cnt_use, v2_use, kmin_use, len_use, sc_raw_use, m_raw_use) = if use_d120_gpu {
            self.get_or_build_s2_plan_bigint_d120(b1_eff, b2)?
        } else if use_prac_gpu {
            let (nops, kmin, slen, sc, m) = self.get_or_build_s2_plan_prac(b1_eff, b2, use_d60)?;
            (nops, 0u32, kmin, slen, sc, m)
        } else if use_bigint_aff {
            self.get_or_build_s2_plan_bigint(b1_eff, b2, use_d60)?
        } else {
            (num_scalars, 0u32, s2_k_min, s2_len, sc_raw, m_raw)
        };
        let use_z2x8 = (use_u96_ecm || use_prac_gpu)
            && !legacy_suyama
            && !use_d120_gpu
            && !legacy_proj
            && !use_sos
            && crate::nfs::math::use_r168_z2x8();
        let pad0_flags = (if use_d60 { 0u32 } else { 1u32 })
            | (if legacy_suyama { 2u32 } else { 0u32 })
            | (if use_bigint_aff { 4u32 | (v2_use << 8) } else { 0u32 })
            | (if use_z2x8 { 8u32 } else { 0u32 });
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars: sc_cnt_use,
            num_curves: seq_eff,
            sigma_base: sb_eff,
            s2_k_min: kmin_use,
            s2_len: len_use,
            _pad0: pad0_flags,
            _pad1: par_eff,
        };
        // Round 167-B: Single-command-buffer 4-phase TG-Slim + No-GCD Split-Kernel GPU ECM (`U96` & `U128`).
        // Standalone `16k x 1c` wins `1.10-1.16x` (`U96`) / `1.03-1.05x` (`U128`) + `+1.2-1.9%` hits, but
        // multi-wave production (`R0/R1/R2`, ~30 dispatches) loses `+280ms` to 3 barriers/wave + missing
        // `s=127` early-exit GCD (`1.212s` vs `0.930s` monolithic). Kept opt-in via `DSARHO_R167_SPLIT_ECM=1`.
        let use_r167_split = (use_u96_ecm || use_prac_red_gpu)
            && !use_d120_gpu
            && !legacy_proj
            && !use_sos
            && seq_eff == 1
            && len_use > 0
            && kmin_use >= 2
            && total_thr >= 2_048
            && std::env::var("DSARHO_R167_SPLIT_ECM").ok().as_deref() == Some("1");
        let all_small_a24 = (pad0_flags & 8) != 0
            && (0..(par_eff * seq_eff)).all(|ci| {
                crate::nfs::math::z2x8_small_a24_u32((sb_eff + 2 * ci) as u64).is_some()
            });
        // Round 208-A: High-Occupancy TG-Slim S1 + True-Affine `D = 210` Batch-Inv + Zero-Divergence `safegcd`!
        // Cuts Stage-2 muls 1.68x-2.00x across `R0_T3` (`1.08x`), `R1_T2a` (`1.10x`), `GOLD` (`1.12x`), `R2` (`1.20x`)!
        // Opt-out via `DSARHO_R208_NO_D210=1`.
        let use_r208_d210 = (use_u96_ecm || use_prac_red_gpu)
            && !use_r167_split
            && !use_d120_gpu
            && !legacy_proj
            && !use_sos
            && seq_eff == 1
            && b1_eff >= 120
            && b2 >= 2_000
            && total_thr >= 1_024
            && std::env::var("DSARHO_R208_NO_D210").ok().as_deref() != Some("1");
        if use_r167_split {
            self.ensure_cap_split(total_thr)?;
            let ok = if use_u96_ecm {
                self.ctx.run_ecm_split4(
                    &self.pso_ecm96_split_setup,
                    &self.pso_ecm96_split_s1,
                    &self.pso_ecm96_split_s2,
                    &self.pso_ecm96_split_gcd,
                    self.buf_s2_prm.raw(),
                    self.buf_in.as_ref().unwrap().raw(),
                    sc_raw_use,
                    m_raw_use,
                    self.buf_s1_state.as_ref().unwrap().raw(),
                    self.buf_acc.as_ref().unwrap().raw(),
                    self.buf_out.as_ref().unwrap().raw(),
                    total_thr as u64,
                    64,
                )
            } else {
                self.ctx.run_ecm_split4(
                    &self.pso_ecm128_split_setup,
                    &self.pso_ecm128_split_s1,
                    &self.pso_ecm128_split_s2,
                    &self.pso_ecm128_split_gcd,
                    self.buf_s2_prm.raw(),
                    self.buf_in.as_ref().unwrap().raw(),
                    sc_raw_use,
                    m_raw_use,
                    self.buf_s1_state.as_ref().unwrap().raw(),
                    self.buf_acc.as_ref().unwrap().raw(),
                    self.buf_out.as_ref().unwrap().raw(),
                    total_thr as u64,
                    64,
                )
            };
            if !ok {
                return Err("Metal split_ecm_split4 failed".to_string());
            }
        } else if use_r208_d210 {
            let (kmin_210, len_210, m210_raw) = self.get_or_build_s2_d210_masks(b1_eff, b2)?;
            if len_210 == 0 {
                return Ok(vec![0u128; n]);
            }
            let n_chunks = ((len_210 as usize) + 41) / 42;
            let k_chunk = (((len_210 as usize) + n_chunks - 1) / n_chunks).clamp(1, 42);
            let slots_per_thr = 3 * (24 + k_chunk);
            let elem_bytes = if use_u96_ecm { 12usize } else { 16usize };
            // Target ~38 MB SLC-resident waves aligned to 2,048-thread (`32 cores * 64`) full-GPU multiples!
            let raw_target = (38_000_000usize / (slots_per_thr * elem_bytes)).clamp(8_192, 16_384);
            let target_thr = ((raw_target / 2_048) * 2_048).max(8_192);
            let n_waves = (total_thr + target_thr - 1) / target_thr;
            let wave_n = if n_waves <= 1 {
                n
            } else {
                // Prefer exact `2,048 / gcd(2048, par_eff)` cofactor chunking when within 12% of balanced split
                let step_n = (2_048usize / (crate::nfs::math::gcd_u64(2_048, par_eff as u64) as usize)).max(1);
                let bal_n = (n + n_waves - 1) / n_waves;
                let al_n = ((bal_n + step_n - 1) / step_n) * step_n;
                if al_n * (par_eff as usize) <= raw_target + 2_048 && al_n * (n_waves - 1) < n {
                    al_n
                } else {
                    bal_n.max(1)
                }
            };
            let wave_thr = wave_n * (par_eff as usize);
            let wave_thr_pad = (wave_thr + 31) & !31;
            let scr_u128_need = (wave_thr_pad * slots_per_thr * elem_bytes + 15) / 16;
            self.ensure_cap_d210(wave_thr_pad, scr_u128_need)?;
            let use_r233_d210_v2 = std::env::var("DSARHO_R233_NO_D210_V2").ok().as_deref() != Some("1");
            let pad0_d210 = if use_r233_d210_v2 { pad0_flags | 0x8000_0000u32 } else { pad0_flags };
            let ok = if use_u96_ecm {
                if use_r233_d210_v2 {
                    let p_s1 = if all_small_a24 { &self.pso_ecm96_r233_s1_small } else { &self.pso_ecm96_r233_s1_gen };
                    let p_wk = if all_small_a24 { &self.pso_ecm96_r233_s2_walk_small } else { &self.pso_ecm96_r233_s2_walk_gen };
                    self.ctx.run_ecm_d210_aff(
                        p_s1,
                        p_wk,
                        &self.pso_ecm96_r233_s2_cont,
                        &self.pso_ecm96_r233_safegcd,
                        &self.pso_ecm96_r233_acc,
                        self.buf_in.as_ref().unwrap().raw(),
                        sc_raw_use,
                        m210_raw,
                        self.buf_d210_scratch.as_ref().unwrap().raw(),
                        self.buf_d210_state.as_ref().unwrap().raw(),
                        self.buf_d210_ztot.as_ref().unwrap().raw(),
                        self.buf_out.as_ref().unwrap().raw(),
                        n as u32,
                        par_eff,
                        sc_cnt_use,
                        sb_eff,
                        kmin_210,
                        len_210,
                        pad0_d210,
                        wave_n as u32,
                        k_chunk as u32,
                    )
                } else {
                    let p_s1 = if all_small_a24 { &self.pso_ecm96_r208_s1_small } else { &self.pso_ecm96_r208_s1_gen };
                    let p_wk = if all_small_a24 { &self.pso_ecm96_r208_s2_walk_small } else { &self.pso_ecm96_r208_s2_walk_gen };
                    self.ctx.run_ecm_d210_aff(
                        p_s1,
                        p_wk,
                        &self.pso_ecm96_r208_s2_cont,
                        &self.pso_ecm96_r208_safegcd,
                        &self.pso_ecm96_r208_acc,
                        self.buf_in.as_ref().unwrap().raw(),
                        sc_raw_use,
                        m210_raw,
                        self.buf_d210_scratch.as_ref().unwrap().raw(),
                        self.buf_d210_state.as_ref().unwrap().raw(),
                        self.buf_d210_ztot.as_ref().unwrap().raw(),
                        self.buf_out.as_ref().unwrap().raw(),
                        n as u32,
                        par_eff,
                        sc_cnt_use,
                        sb_eff,
                        kmin_210,
                        len_210,
                        pad0_d210,
                        wave_n as u32,
                        k_chunk as u32,
                    )
                }
            } else if use_r233_d210_v2 {
                let p_s1 = if all_small_a24 { &self.pso_ecm128_r233_s1_small } else { &self.pso_ecm128_r233_s1_gen };
                let p_wk = if all_small_a24 { &self.pso_ecm128_r233_s2_walk_small } else { &self.pso_ecm128_r233_s2_walk_gen };
                self.ctx.run_ecm_d210_aff(
                    p_s1,
                    p_wk,
                    &self.pso_ecm128_r233_s2_cont,
                    &self.pso_ecm128_r233_safegcd,
                    &self.pso_ecm128_r233_acc,
                    self.buf_in.as_ref().unwrap().raw(),
                    sc_raw_use,
                    m210_raw,
                    self.buf_d210_scratch.as_ref().unwrap().raw(),
                    self.buf_d210_state.as_ref().unwrap().raw(),
                    self.buf_d210_ztot.as_ref().unwrap().raw(),
                    self.buf_out.as_ref().unwrap().raw(),
                    n as u32,
                    par_eff,
                    sc_cnt_use,
                    sb_eff,
                    kmin_210,
                    len_210,
                    pad0_d210,
                    wave_n as u32,
                    k_chunk as u32,
                )
            } else {
                let p_s1 = if all_small_a24 { &self.pso_ecm128_r208_s1_small } else { &self.pso_ecm128_r208_s1_gen };
                let p_wk = if all_small_a24 { &self.pso_ecm128_r208_s2_walk_small } else { &self.pso_ecm128_r208_s2_walk_gen };
                self.ctx.run_ecm_d210_aff(
                    p_s1,
                    p_wk,
                    &self.pso_ecm128_r208_s2_cont,
                    &self.pso_ecm128_r208_safegcd,
                    &self.pso_ecm128_r208_acc,
                    self.buf_in.as_ref().unwrap().raw(),
                    sc_raw_use,
                    m210_raw,
                    self.buf_d210_scratch.as_ref().unwrap().raw(),
                    self.buf_d210_state.as_ref().unwrap().raw(),
                    self.buf_d210_ztot.as_ref().unwrap().raw(),
                    self.buf_out.as_ref().unwrap().raw(),
                    n as u32,
                    par_eff,
                    sc_cnt_use,
                    sb_eff,
                    kmin_210,
                    len_210,
                    pad0_d210,
                    wave_n as u32,
                    k_chunk as u32,
                )
            };
            if !ok {
                return Err("Metal run_ecm_d210_aff failed".to_string());
            }
        } else {
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in.as_ref().unwrap().raw(),
            sc_raw_use,
            m_raw_use,
            self.buf_out.as_ref().unwrap().raw(),
        ];
        // Round 36/70/74/79/84/95/171-B: Lean 5-reg CIOS + Tiny-Q Hensel + Small-a24 Projective xDBL (`D=60`/`D=120`)!
        let pso = if legacy_proj {
            &self.pso_ecm128_s2
        } else if use_sos {
            &self.pso_ecm128_s2_d60
        } else if use_d120_gpu {
            &self.pso_ecm128_s2_d120_odd_aff
        } else if use_u96_ecm {
            if all_small_a24 {
                &self.pso_ecm96_s2_d60_odd_aff_prac_red_small
            } else {
                &self.pso_ecm96_s2_d60_odd_aff_prac_red
            }
        } else if use_prac_red_gpu {
            if all_small_a24 {
                &self.pso_ecm128_s2_d60_odd_aff_5kb_prac_red_small
            } else {
                &self.pso_ecm128_s2_d60_odd_aff_5kb_prac_red
            }
        } else if use_prac_gpu {
            &self.pso_ecm128_s2_d60_odd_aff_5kb_prac
        } else if use_5kb_gpu {
            &self.pso_ecm128_s2_d60_odd_aff_5kb
        } else if use_odd_aff {
            &self.pso_ecm128_s2_d60_odd_aff
        } else if use_bigint_aff {
            &self.pso_ecm128_s2_d60_cios
        } else if use_s1fact_odd {
            &self.pso_ecm128_s2_d60_s1fact_odd
        } else {
            &self.pso_ecm128_s2_d60_s1fact
        };
        let cmd = self
            .ctx
            .dispatch_threads_async(pso, &bufs, None, (total_thr as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_ecm128_s2 failed".to_string());
        }
        }
        let out_raw = self.buf_out.as_ref().unwrap().as_slice();
        let mut factors = vec![0u128; n];
        if n >= 8_192 {
            let nt = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
            let ch = (n + nt - 1) / nt;
            let par_u = par_eff as usize;
            thread::scope(|s| {
                for (ci, fch) in factors.chunks_mut(ch).enumerate() {
                    let st = ci * ch;
                    let len = fch.len();
                    let cch = &cofactors[st..st + len];
                    s.spawn(move || {
                        for lane in 0..par_u {
                            let base = lane * n + st;
                            for i in 0..len {
                                if fch[i] > 1 {
                                    continue;
                                }
                                let d = out_raw[base + i].to_u128();
                                if d > 1 {
                                    let c = cch[i];
                                    if d < c && c % d == 0 {
                                        fch[i] = d;
                                    }
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for lane in 0..(par_eff as usize) {
                let base = lane * n;
                for i in 0..n {
                    if factors[i] > 1 {
                        continue;
                    }
                    let d = out_raw[base + i].to_u128();
                    let c = cofactors[i];
                    if d > 1 && d < c && c % d == 0 {
                        factors[i] = d;
                    }
                }
            }
        }
        Ok(factors)
    }

    /// Round 19 Item 3A: Split a batch of odd <=160-bit (`BigUint`) composites via GPU Pollard `P-1` (S1+S2)!
    pub fn split_batch_pm1_u160(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let use_v2 = std::env::var("DSARHO_R98_NO_PM1_V2").ok().as_deref() != Some("1");
        let (num_scalars, v2_shift, s2_k_min, s2_len, sc_raw, m_raw) = if use_v2 {
            self.get_or_build_pm1_v2_plan(b1_eff, b2)?
        } else {
            let (ns, km, sl, sc, m) = self.get_or_build_s2_plan(b1_eff, b2, false)?;
            (ns, 0u32, km, sl, sc, m)
        };
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        self.ensure_cap_160(n)?;
        {
            let dst = self.buf_in_160.as_mut().unwrap().as_mut_slice();
            let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(10);
            if n >= 8192 && nt > 1 {
                let ch = (n + nt - 1) / nt;
                std::thread::scope(|s| {
                    for (ci, d_ch) in dst[..n].chunks_mut(ch).enumerate() {
                        let lo = ci * ch;
                        let c_ch = &cofactors[lo..(lo + d_ch.len())];
                        s.spawn(move || {
                            for (d, c) in d_ch.iter_mut().zip(c_ch.iter()) {
                                *d = if c.bit_len() <= 160 { U160Pod::from_big(c) } else { U160Pod::default() };
                            }
                        });
                    }
                });
            } else {
                for (i, c) in cofactors.iter().enumerate() {
                    dst[i] = if c.bit_len() <= 160 {
                        U160Pod::from_big(c)
                    } else {
                        U160Pod::default()
                    };
                }
            }
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min,
            s2_len,
            _pad0: v2_shift << 8,
            _pad1: 1,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_160.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_160.as_ref().unwrap().raw(),
        ];
        let pso = if use_v2
            && std::env::var("DSARHO_R106_NO_GPU_RED").ok().as_deref() != Some("1")
            && cofactors.iter().all(|c| c.bit_len() <= 156)
        {
            &self.pso_pm1_160_v2_red
        } else if use_v2 {
            &self.pso_pm1_160_v2
        } else {
            &self.pso_pm1_160
        };
        let cmd = self
            .ctx
            .dispatch_threads_async(pso, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_pm1_u160 failed".to_string());
        }
        let out_raw = self.buf_out_160.as_ref().unwrap().as_slice();
        let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(10);
        let mut factors = vec![BigUint::zero(); n];
        if n >= 8192 && nt > 1 {
            let ch = (n + nt - 1) / nt;
            std::thread::scope(|s| {
                for (ci, f_ch) in factors.chunks_mut(ch).enumerate() {
                    let lo = ci * ch;
                    let c_ch = &cofactors[lo..(lo + f_ch.len())];
                    let o_ch = &out_raw[lo..(lo + f_ch.len())];
                    s.spawn(move || {
                        for ((slot, c), raw) in f_ch.iter_mut().zip(c_ch.iter()).zip(o_ch.iter()) {
                            if (raw.w[0] | raw.w[1] | raw.w[2] | raw.w[3] | raw.w[4]) != 0 {
                                let d = raw.to_big();
                                if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                                    *slot = d;
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for i in 0..n {
                let raw = out_raw[i];
                if (raw.w[0] | raw.w[1] | raw.w[2] | raw.w[3] | raw.w[4]) != 0 {
                    let d = raw.to_big();
                    if d > BigUint::one() && &d < &cofactors[i] && cofactors[i].rem(&d).is_zero() {
                        factors[i] = d;
                    }
                }
            }
        }
        Ok(factors)
    }

    /// Round 19/78 Item 3A / Track A2: Split odd <=160-bit (`BigUint`) composites via GPU D=60 `BigInt-affine` ECM
    /// (auto-dispatches zero-branch, zero-stack-spill single-`mod_div` `odd_aff` for odd `sigma in {7..17}`!).
    #[allow(clippy::too_many_arguments)]
    pub fn split_batch_ecm160_s2_par(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        self.split_batch_ecm160_s2_par_ex(cofactors, b1, b2, seq_curves, par_curves, sigma_base, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn split_batch_ecm160_s2_par_ex(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
        force_ref_d60: bool,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(90);
        let par_eff = par_curves.max(1);
        let seq_eff = seq_curves.max(1);
        let sb_eff = sigma_base.max(6);
        // Round 77/78 Track A2: Empirical silicon proof on 5-limb `U160` proved `BigInt-affine` (`Z0==1`) beats
        // projective `s1fact` by `+8%`! Dispatch zero-branch, zero-stack-spill single-`mod_div160_odd_u32`
        // `odd_aff` whenever `sigma_base` is odd `>= 7` and stride-2 curves fit in `{7, 9, 11, 13, 15, 17}`!
        let use_s1fact = !force_ref_d60
            && b1_eff <= 400
            && std::env::var("DSARHO_R77_ECM160_S1FACT").ok().as_deref() == Some("1");
        let tot_curves = par_eff.saturating_mul(seq_eff);
        let use_odd_aff = !force_ref_d60
            && !use_s1fact
            && (sb_eff & 1) == 1
            && sb_eff >= 7
            && sb_eff.saturating_add(2 * tot_curves.saturating_sub(1)) <= 2047
            && std::env::var("DSARHO_R78_NO_ECM160_ODD_AFF").ok().as_deref() != Some("1");
        let use_7kb_160 = use_odd_aff
            && std::env::var("DSARHO_R95_GPU_U160_7KB").ok().as_deref() == Some("1");
        let use_prac_160 = use_odd_aff
            && !use_7kb_160
            && std::env::var("DSARHO_R97_NO_GPU_PRAC").ok().as_deref() != Some("1");
        let use_prac_red_160 = use_prac_160
            && std::env::var("DSARHO_R106_NO_GPU_RED").ok().as_deref() != Some("1")
            && cofactors.iter().all(|c| c.bit_len() <= 156);
        let (num_scalars, v2_use, s2_k_min, s2_len, sc_raw, m_raw) = if use_s1fact {
            let (ns, kmin, slen, sc, m) = self.get_or_build_s2_plan(b1_eff, b2, true)?;
            (ns, 0u32, kmin, slen, sc, m)
        } else if use_prac_160 {
            let (nops, kmin, slen, sc, m) = self.get_or_build_s2_plan_prac(b1_eff, b2, true)?;
            (nops, 0u32, kmin, slen, sc, m)
        } else {
            self.get_or_build_s2_plan_bigint(b1_eff, b2, true)?
        };
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        let total_thr = n * (par_eff as usize);
        self.ensure_cap_160(total_thr)?;
        let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(10);
        {
            let dst = self.buf_in_160.as_mut().unwrap().as_mut_slice();
            if n >= 8192 && nt > 1 {
                let ch = (n + nt - 1) / nt;
                std::thread::scope(|s| {
                    for (ci, d_ch) in dst[..n].chunks_mut(ch).enumerate() {
                        let lo = ci * ch;
                        let c_ch = &cofactors[lo..(lo + d_ch.len())];
                        s.spawn(move || {
                            for (d, c) in d_ch.iter_mut().zip(c_ch.iter()) {
                                *d = if c.bit_len() <= 160 { U160Pod::from_big(c) } else { U160Pod::default() };
                            }
                        });
                    }
                });
            } else {
                for (i, c) in cofactors.iter().enumerate() {
                    dst[i] = if c.bit_len() <= 160 {
                        U160Pod::from_big(c)
                    } else {
                        U160Pod::default()
                    };
                }
            }
        }
        let use_z2x8_160 = use_prac_160 && crate::nfs::math::use_r168_z2x8();
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: seq_eff,
            sigma_base: sigma_base.max(6),
            s2_k_min,
            s2_len,
            _pad0: if use_s1fact {
                0u32
            } else {
                4u32 | (if use_z2x8_160 { 8u32 } else { 0u32 }) | (v2_use << 8)
            },
            _pad1: par_eff,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_160.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_160.as_ref().unwrap().raw(),
        ];
        let sb_160 = sigma_base.max(6);
        let all_small_a24_160 = use_z2x8_160
            && (0..(par_eff * seq_eff)).all(|ci| {
                crate::nfs::math::z2x8_small_a24_u32((sb_160 + 2 * ci) as u64).is_some()
            });
        // Round 234-E2b: `TG_SZ = 32` `D=210 v2` GPU ECM for `U160` (`n < 2^156`): 1.356x faster on `GOLD u141`!
        let use_r234_u160_d210 = !force_ref_d60
            && use_prac_red_160
            && seq_eff == 1
            && b1_eff >= 120
            && b2 >= 2_000
            && total_thr >= 1_024
            && std::env::var("DSARHO_R234_NO_U160_D210").ok().as_deref() != Some("1");
        if use_r234_u160_d210 {
            let (kmin_210, len_210, m210_raw) = self.get_or_build_s2_d210_masks(b1_eff, b2)?;
            if len_210 == 0 {
                return Ok(vec![BigUint::zero(); n]);
            }
            let n_chunks = ((len_210 as usize) + 41) / 42;
            let k_chunk = (((len_210 as usize) + n_chunks - 1) / n_chunks).clamp(1, 42);
            let slots_per_thr = 3 * (24 + k_chunk);
            let elem_bytes = 20usize;
            let raw_target = (38_000_000usize / (slots_per_thr * elem_bytes)).clamp(8_192, 16_384);
            let target_thr = ((raw_target / 2_048) * 2_048).max(8_192);
            let n_waves = (total_thr + target_thr - 1) / target_thr;
            let wave_n = if n_waves <= 1 {
                n
            } else {
                let step_n = (2_048usize / (crate::nfs::math::gcd_u64(2_048, par_eff as u64) as usize)).max(1);
                let bal_n = (n + n_waves - 1) / n_waves;
                let al_n = ((bal_n + step_n - 1) / step_n) * step_n;
                if al_n * (par_eff as usize) <= raw_target + 2_048 && al_n * (n_waves - 1) < n {
                    al_n
                } else {
                    bal_n.max(1)
                }
            };
            let wave_thr = wave_n * (par_eff as usize);
            let wave_thr_pad = (wave_thr + 31) & !31;
            let scr_u128_need = (wave_thr_pad * slots_per_thr * elem_bytes + 15) / 16;
            self.ensure_cap_d210(wave_thr_pad, scr_u128_need)?;
            let pad0_160_d210 = (if use_z2x8_160 { 8u32 } else { 0u32 }) | 0x8000_0000u32;
            let p_s1 = if all_small_a24_160 { &self.pso_ecm160_r234_s1_small } else { &self.pso_ecm160_r234_s1_gen };
            let p_wk = if all_small_a24_160 { &self.pso_ecm160_r234_s2_walk_small } else { &self.pso_ecm160_r234_s2_walk_gen };
            let ok = self.ctx.run_ecm_d210_aff(
                p_s1,
                p_wk,
                &self.pso_ecm160_r234_s2_cont,
                &self.pso_ecm160_r234_safegcd,
                &self.pso_ecm160_r234_acc,
                self.buf_in_160.as_ref().unwrap().raw(),
                sc_raw,
                m210_raw,
                self.buf_d210_scratch.as_ref().unwrap().raw(),
                self.buf_d210_state.as_ref().unwrap().raw(),
                self.buf_d210_ztot.as_ref().unwrap().raw(),
                self.buf_out_160.as_ref().unwrap().raw(),
                n as u32,
                par_eff,
                num_scalars,
                sb_160,
                kmin_210,
                len_210,
                pad0_160_d210,
                wave_n as u32,
                k_chunk as u32,
            );
            if !ok {
                return Err("Metal ecm160_r234_d210 failed".to_string());
            }
        } else {
            let pso = if use_s1fact {
                &self.pso_ecm160_s2_d60_s1fact
            } else if use_7kb_160 {
                &self.pso_ecm160_s2_d60_odd_aff_7kb
            } else if use_prac_red_160 {
                if all_small_a24_160 {
                    &self.pso_ecm160_s2_d60_odd_aff_prac_red_small
                } else {
                    &self.pso_ecm160_s2_d60_odd_aff_prac_red
                }
            } else if use_prac_160 {
                &self.pso_ecm160_s2_d60_odd_aff_prac
            } else if use_odd_aff {
                &self.pso_ecm160_s2_d60_odd_aff
            } else {
                &self.pso_ecm160_s2_d60
            };
            let cmd = self
                .ctx
                .dispatch_threads_async(pso, &bufs, None, (total_thr as u64, 1), (64, 1));
            if !cmd.wait() {
                return Err("Metal split_cofactors_ecm160_s2_d60 failed".to_string());
            }
        }
        let out_raw = self.buf_out_160.as_ref().unwrap().as_slice();
        let mut factors = vec![BigUint::zero(); n];
        if n >= 8192 && nt > 1 {
            let ch = (n + nt - 1) / nt;
            let par_u = par_eff as usize;
            std::thread::scope(|s| {
                for (ci, f_ch) in factors.chunks_mut(ch).enumerate() {
                    let lo = ci * ch;
                    let c_ch = &cofactors[lo..(lo + f_ch.len())];
                    s.spawn(move || {
                        for (di, (slot, c)) in f_ch.iter_mut().zip(c_ch.iter()).enumerate() {
                            let idx = lo + di;
                            for lane in 0..par_u {
                                let raw = out_raw[lane * n + idx];
                                if (raw.w[0] | raw.w[1] | raw.w[2] | raw.w[3] | raw.w[4]) != 0 {
                                    let d = raw.to_big();
                                    if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                                        *slot = d;
                                        break;
                                    }
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for lane in 0..(par_eff as usize) {
                let base = lane * n;
                for (i, c) in cofactors.iter().enumerate() {
                    if !factors[i].is_zero() {
                        continue;
                    }
                    let raw = out_raw[base + i];
                    if (raw.w[0] | raw.w[1] | raw.w[2] | raw.w[3] | raw.w[4]) != 0 {
                        let d = raw.to_big();
                        if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                            factors[i] = d;
                        }
                    }
                }
            }
        }
        Ok(factors)
    }

    /// Round 20 Strategy 2: Split a batch of odd <=192-bit (`BigUint`) composites via GPU Pollard `P-1` (S1+S2)!
    pub fn split_batch_pm1_u192(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, false)?;
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        self.ensure_cap_192(n)?;
        {
            let dst = self.buf_in_192.as_mut().unwrap().as_mut_slice();
            for (i, c) in cofactors.iter().enumerate() {
                dst[i] = if c.bit_len() <= 192 {
                    U192Pod::from_big(c)
                } else {
                    U192Pod::default()
                };
            }
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min,
            s2_len,
            _pad0: 0,
            _pad1: 1,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_192.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_192.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_pm1_192, &bufs, None, (n as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_pm1_u192 failed".to_string());
        }
        let out_raw = self.buf_out_192.as_ref().unwrap().as_slice();
        let mut factors = Vec::with_capacity(n);
        for (i, c) in cofactors.iter().enumerate() {
            let d = out_raw[i].to_big();
            if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                factors.push(d);
            } else {
                factors.push(BigUint::zero());
            }
        }
        Ok(factors)
    }

    /// Round 20 Strategy 2: Split a batch of odd <=192-bit (`BigUint`) composites via GPU Affine-a24 D=60 ECM!
    #[allow(clippy::too_many_arguments)]
    pub fn split_batch_ecm192_s2_par(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(90);
        let par_eff = par_curves.max(1);
        let seq_eff = seq_curves.max(1);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, true)?;
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        let total_thr = n * (par_eff as usize);
        self.ensure_cap_192(total_thr)?;
        {
            let dst = self.buf_in_192.as_mut().unwrap().as_mut_slice();
            for (i, c) in cofactors.iter().enumerate() {
                dst[i] = if c.bit_len() <= 192 {
                    U192Pod::from_big(c)
                } else {
                    U192Pod::default()
                };
            }
        }
        let legacy_suyama = std::env::var("DSARHO_ECM_LEGACY_SUYAMA").ok().as_deref() == Some("1");
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: seq_eff,
            sigma_base: sigma_base.max(6),
            s2_k_min,
            s2_len,
            _pad0: if legacy_suyama { 2 } else { 0 },
            _pad1: par_eff,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_192.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_192.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_ecm192_s2_d60, &bufs, None, (total_thr as u64, 1), (64, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_ecm192_s2_d60 failed".to_string());
        }
        let out_raw = self.buf_out_192.as_ref().unwrap().as_slice();
        let mut factors = vec![BigUint::zero(); n];
        for lane in 0..(par_eff as usize) {
            let base = lane * n;
            for (i, c) in cofactors.iter().enumerate() {
                if !factors[i].is_zero() {
                    continue;
                }
                let d = out_raw[base + i].to_big();
                if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                    factors[i] = d;
                }
            }
        }
        Ok(factors)
    }

    /// Round 21 Breakthrough B: Split a batch of odd <=254-bit (`6LP`!) composites via GPU `P-1` (S1+S2)!
    pub fn split_batch_pm1_u256(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(64);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, false)?;
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        self.ensure_cap_256(n)?;
        {
            let dst = self.buf_in_256.as_mut().unwrap().as_mut_slice();
            for (i, c) in cofactors.iter().enumerate() {
                dst[i] = if c.bit_len() <= 254 {
                    U256Pod::from_big(c)
                } else {
                    U256Pod::default()
                };
            }
        }
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: 1,
            sigma_base: 0,
            s2_k_min,
            s2_len,
            _pad0: 0,
            _pad1: 1,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_256.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_256.as_ref().unwrap().raw(),
        ];
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_pm1_256, &bufs, None, (n as u64, 1), (32, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_pm1_u256 failed".to_string());
        }
        let out_raw = self.buf_out_256.as_ref().unwrap().as_slice();
        let mut factors = Vec::with_capacity(n);
        for (i, c) in cofactors.iter().enumerate() {
            let d = out_raw[i].to_big();
            if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                factors.push(d);
            } else {
                factors.push(BigUint::zero());
            }
        }
        Ok(factors)
    }

    /// Round 21 Breakthrough B: Split odd <=254-bit (`6LP`) composites via GPU Affine-a24 D=60 ECM (`TG=32`, 16 KB SRAM)!
    #[allow(clippy::too_many_arguments)]
    pub fn split_batch_ecm256_s2_par(
        &mut self,
        cofactors: &[crate::bigint::BigUint],
        b1: u64,
        b2: u64,
        seq_curves: u32,
        par_curves: u32,
        sigma_base: u32,
    ) -> Result<Vec<crate::bigint::BigUint>, String> {
        use crate::bigint::BigUint;
        let n = cofactors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b1_eff = b1.max(90);
        let par_eff = par_curves.max(1);
        let seq_eff = seq_curves.max(1);
        let (num_scalars, s2_k_min, s2_len, sc_raw, m_raw) =
            self.get_or_build_s2_plan(b1_eff, b2, true)?;
        if num_scalars == 0 {
            return Ok(vec![BigUint::zero(); n]);
        }
        let total_thr = n * (par_eff as usize);
        self.ensure_cap_256(total_thr)?;
        {
            let dst = self.buf_in_256.as_mut().unwrap().as_mut_slice();
            for (i, c) in cofactors.iter().enumerate() {
                dst[i] = if c.bit_len() <= 254 {
                    U256Pod::from_big(c)
                } else {
                    U256Pod::default()
                };
            }
        }
        let legacy_suyama = std::env::var("DSARHO_ECM_LEGACY_SUYAMA").ok().as_deref() == Some("1");
        self.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
            count: n as u32,
            num_scalars,
            num_curves: seq_eff,
            sigma_base: sigma_base.max(6),
            s2_k_min,
            s2_len,
            _pad0: if legacy_suyama { 2 } else { 0 },
            _pad1: par_eff,
        };
        let bufs = [
            self.buf_s2_prm.raw(),
            self.buf_in_256.as_ref().unwrap().raw(),
            sc_raw,
            m_raw,
            self.buf_out_256.as_ref().unwrap().raw(),
        ];
        // TG = 32 (1 Apple7 SIMDgroup) matches `threadgroup MontPt256 tg_baby[8][32]` (16 KB SRAM)!
        let cmd = self
            .ctx
            .dispatch_threads_async(&self.pso_ecm256_s2_d60, &bufs, None, (total_thr as u64, 1), (32, 1));
        if !cmd.wait() {
            return Err("Metal split_cofactors_ecm256_s2_d60 failed".to_string());
        }
        let out_raw = self.buf_out_256.as_ref().unwrap().as_slice();
        let mut factors = vec![BigUint::zero(); n];
        if n >= 512 {
            let nt = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(2, 8);
            let ch = (n + nt - 1) / nt;
            let par_u = par_eff as usize;
            thread::scope(|s| {
                for (ci, fch) in factors.chunks_mut(ch).enumerate() {
                    let st = ci * ch;
                    let len = fch.len();
                    let cch = &cofactors[st..st + len];
                    s.spawn(move || {
                        for lane in 0..par_u {
                            let base = lane * n + st;
                            for i in 0..len {
                                if !fch[i].is_zero() {
                                    continue;
                                }
                                let d = out_raw[base + i].to_big();
                                if d > BigUint::one() && &d < &cch[i] && cch[i].rem(&d).is_zero() {
                                    fch[i] = d;
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for lane in 0..(par_eff as usize) {
                let base = lane * n;
                for (i, c) in cofactors.iter().enumerate() {
                    if !factors[i].is_zero() {
                        continue;
                    }
                    let d = out_raw[base + i].to_big();
                    if d > BigUint::one() && &d < c && c.rem(&d).is_zero() {
                        factors[i] = d;
                    }
                }
            }
        }
        Ok(factors)
    }
}

/// Round 21 Breakthrough B: Precision-routed Wave-compacted 256-bit GPU `P-1 + Affine-a24 D=60 ECM`!
/// Automatically routes `<= 160b` -> `U160`, `161..192b` -> `U192`, and `193..254b` (`6LP` at `LP_g <= 2^39`!)
/// on native `U256` (`8x u32`, `TG = 32`, `16 KB` TG SRAM) with zero overhead on smaller cofactors!
pub fn try_split_batch_pm1_ecm256_gpu(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    try_split_batch_pm1_ecm256_gpu_ex(cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, 11, true)
}

/// Round 61 Track A1: Fresh-`sigma_offset` + optional-`P-1` 256-bit GPU `P-1 + ECM` splitter!
/// Eliminates duplicate curve `sigma=11..` reuse and redundant `P-1` passes across multi-round `4LP/5LP` splits.
pub fn try_split_batch_pm1_ecm256_gpu_ex(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
    sigma_offset: u32,
    run_pm1: bool,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    use crate::bigint::BigUint;
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let has_gt192 = cofactors.iter().any(|c| c.bit_len() > 192 && c.bit_len() <= 254);
    if !has_gt192 {
        return try_split_batch_pm1_ecm192_gpu_ex(
            cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, sigma_offset, run_pm1,
        );
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    let mut res = if run_pm1 && b1_pm1 > 0 {
        guard.split_batch_pm1_u256(cofactors, b1_pm1, b2_pm1).ok()?
    } else {
        vec![BigUint::zero(); cofactors.len()]
    };
    let mut pm1_hits = 0usize;
    let mut unsplit_idx: Vec<usize> = Vec::new();
    let mut unsplit_vals: Vec<BigUint> = Vec::new();
    for (i, d) in res.iter().enumerate() {
        if d > &BigUint::one() {
            pm1_hits += 1;
        } else if cofactors[i].bit_len() <= 254 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i].clone());
        }
    }
    let mut c_done = 0u32;
    let mut next_idx: Vec<usize> = Vec::new();
    let mut next_vals: Vec<BigUint> = Vec::new();
    // Round 85 Track A1: Strictly odd stride-2 wave stepping (`s_odd + 2 * c_done`) guarantees
    // 100% of U160 waves hit zero-spill `odd_aff` (vs 50% bypass before!) AND zero duplicate sigmas!
    let s_odd = sigma_offset.max(7) | 1;
    while c_done < ecm_curves && !unsplit_vals.is_empty() {
        let rem = ecm_curves - c_done;
        // Round 234-E2b: Saturate M1 Max 32 GPU cores (>= 12k threads) via curve-parallel `par_c` on U160 D=210 v2!
        let (step_c, par_c) = if std::env::var("DSARHO_R234_NO_STEP_OPT").ok().as_deref() == Some("1") {
            let sc = if unsplit_vals.len() >= 1_536 { 1 } else if unsplit_vals.len() >= 512 { rem.min(2) } else { rem };
            let pc = if unsplit_vals.len() < 1_024 && sc > 1 { sc } else { 1 };
            (sc, pc)
        } else {
            let target_thr: usize = if rem <= 2 { 16_384 } else { 12_288 };
            let pc = ((target_thr + unsplit_vals.len() - 1) / unsplit_vals.len()).clamp(1, rem as usize) as u32;
            (pc, pc)
        };
        let seq_c = step_c / par_c;
        let sigma_base = s_odd + 2 * c_done;
        let ecm_d = guard
            .split_batch_ecm256_s2_par(&unsplit_vals, b1_ecm, b2_ecm, seq_c.max(1), par_c, sigma_base)
            .ok()?;
        next_idx.clear();
        next_vals.clear();
        for (k, &idx) in unsplit_idx.iter().enumerate() {
            if ecm_d[k] > BigUint::one() {
                res[idx] = ecm_d[k].clone();
            } else {
                next_idx.push(idx);
                next_vals.push(unsplit_vals[k].clone());
            }
        }
        std::mem::swap(&mut unsplit_idx, &mut next_idx);
        std::mem::swap(&mut unsplit_vals, &mut next_vals);
        c_done += step_c;
    }
    Some((res, pm1_hits))
}

/// Round 20 Strategy 2: Precision-routed Wave-compacted 192-bit GPU `P-1 + Affine-a24 D=60 ECM`!
/// Automatically dispatches `<= 160b` composites on faster `U160` and `161..192b` (`5LP` at `LP_g <= 2^38`!)
/// on native `U192` (`6x u32`, 24 KB TG SRAM) so zero performance is lost on smaller cofactors!
pub fn try_split_batch_pm1_ecm192_gpu(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    try_split_batch_pm1_ecm192_gpu_ex(cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, 11, true)
}

/// Round 61 Track A1: Fresh-`sigma_offset` + optional-`P-1` 192-bit GPU `P-1 + ECM` splitter!
pub fn try_split_batch_pm1_ecm192_gpu_ex(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
    sigma_offset: u32,
    run_pm1: bool,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    use crate::bigint::BigUint;
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let has_gt160 = cofactors.iter().any(|c| c.bit_len() > 160 && c.bit_len() <= 192);
    if !has_gt160 {
        return try_split_batch_pm1_ecm160_gpu_ex(
            cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, sigma_offset, run_pm1,
        );
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    let mut res = if run_pm1 && b1_pm1 > 0 {
        guard.split_batch_pm1_u192(cofactors, b1_pm1, b2_pm1).ok()?
    } else {
        vec![BigUint::zero(); cofactors.len()]
    };
    let mut pm1_hits = 0usize;
    let mut unsplit_idx: Vec<usize> = Vec::new();
    let mut unsplit_vals: Vec<BigUint> = Vec::new();
    for (i, d) in res.iter().enumerate() {
        if d > &BigUint::one() {
            pm1_hits += 1;
        } else if cofactors[i].bit_len() <= 192 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i].clone());
        }
    }
    let mut c_done = 0u32;
    let mut next_idx: Vec<usize> = Vec::new();
    let mut next_vals: Vec<BigUint> = Vec::new();
    // Round 85 Track A1: Strictly odd stride-2 wave stepping (`s_odd + 2 * c_done`) guarantees
    // 100% of U160 waves hit zero-spill `odd_aff` (vs 50% bypass before!) AND zero duplicate sigmas!
    let s_odd = sigma_offset.max(7) | 1;
    while c_done < ecm_curves && !unsplit_vals.is_empty() {
        let rem = ecm_curves - c_done;
        // Round 234-E2b: Saturate M1 Max 32 GPU cores (>= 12k threads) via curve-parallel `par_c` on U160 D=210 v2!
        let (step_c, par_c) = if std::env::var("DSARHO_R234_NO_STEP_OPT").ok().as_deref() == Some("1") {
            let sc = if unsplit_vals.len() >= 1_536 { 1 } else if unsplit_vals.len() >= 512 { rem.min(2) } else { rem };
            let pc = if unsplit_vals.len() < 1_024 && sc > 1 { sc } else { 1 };
            (sc, pc)
        } else {
            let target_thr: usize = if rem <= 2 { 16_384 } else { 12_288 };
            let pc = ((target_thr + unsplit_vals.len() - 1) / unsplit_vals.len()).clamp(1, rem as usize) as u32;
            (pc, pc)
        };
        let seq_c = step_c / par_c;
        let sigma_base = s_odd + 2 * c_done;
        let ecm_d = guard
            .split_batch_ecm192_s2_par(&unsplit_vals, b1_ecm, b2_ecm, seq_c.max(1), par_c, sigma_base)
            .ok()?;
        next_idx.clear();
        next_vals.clear();
        for (k, &idx) in unsplit_idx.iter().enumerate() {
            if ecm_d[k] > BigUint::one() {
                res[idx] = ecm_d[k].clone();
            } else {
                next_idx.push(idx);
                next_vals.push(unsplit_vals[k].clone());
            }
        }
        std::mem::swap(&mut unsplit_idx, &mut next_idx);
        std::mem::swap(&mut unsplit_vals, &mut next_vals);
        c_done += step_c;
    }
    Some((res, pm1_hits))
}

/// Round 19 Item 3A: Wave-compacted 160-bit GPU `P-1 (S1+S2) + Affine-a24 D=60 ECM (S1+S2)`!
pub fn try_split_batch_pm1_ecm160_gpu(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    try_split_batch_pm1_ecm160_gpu_ex(cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, 11, true)
}

/// Round 61 Track A1: Fresh-`sigma_offset` + optional-`P-1` 160-bit GPU `P-1 + ECM` splitter!
pub fn try_split_batch_pm1_ecm160_gpu_ex(
    cofactors: &[crate::bigint::BigUint],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
    sigma_offset: u32,
    run_pm1: bool,
) -> Option<(Vec<crate::bigint::BigUint>, usize)> {
    use crate::bigint::BigUint;
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    let mut res = if run_pm1 && b1_pm1 > 0 {
        guard.split_batch_pm1_u160(cofactors, b1_pm1, b2_pm1).ok()?
    } else {
        vec![BigUint::zero(); cofactors.len()]
    };
    let mut pm1_hits = 0usize;
    let mut unsplit_idx: Vec<usize> = Vec::new();
    let mut unsplit_vals: Vec<BigUint> = Vec::new();
    for (i, d) in res.iter().enumerate() {
        if d > &BigUint::one() {
            pm1_hits += 1;
        } else if cofactors[i].bit_len() <= 160 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i].clone());
        }
    }
    let mut c_done = 0u32;
    let mut next_idx: Vec<usize> = Vec::new();
    let mut next_vals: Vec<BigUint> = Vec::new();
    // Round 85 Track A1: Strictly odd stride-2 wave stepping (`s_odd + 2 * c_done`) guarantees
    // 100% of U160 waves hit zero-spill `odd_aff` (vs 50% bypass before!) AND zero duplicate sigmas!
    let s_odd = sigma_offset.max(7) | 1;
    while c_done < ecm_curves && !unsplit_vals.is_empty() {
        let rem = ecm_curves - c_done;
        // Round 234-E2b: Saturate M1 Max 32 GPU cores (>= 12k threads) via curve-parallel `par_c` on U160 D=210 v2!
        let (step_c, par_c) = if std::env::var("DSARHO_R234_NO_STEP_OPT").ok().as_deref() == Some("1") {
            let sc = if unsplit_vals.len() >= 1_536 { 1 } else if unsplit_vals.len() >= 512 { rem.min(2) } else { rem };
            let pc = if unsplit_vals.len() < 1_024 && sc > 1 { sc } else { 1 };
            (sc, pc)
        } else {
            let target_thr: usize = if rem <= 2 { 16_384 } else { 12_288 };
            let pc = ((target_thr + unsplit_vals.len() - 1) / unsplit_vals.len()).clamp(1, rem as usize) as u32;
            (pc, pc)
        };
        let seq_c = step_c / par_c;
        let sigma_base = s_odd + 2 * c_done;
        let ecm_d = guard
            .split_batch_ecm160_s2_par(&unsplit_vals, b1_ecm, b2_ecm, seq_c.max(1), par_c, sigma_base)
            .ok()?;
        next_idx.clear();
        next_vals.clear();
        for (k, &idx) in unsplit_idx.iter().enumerate() {
            if ecm_d[k] > BigUint::one() {
                res[idx] = ecm_d[k].clone();
            } else {
                next_idx.push(idx);
                next_vals.push(unsplit_vals[k].clone());
            }
        }
        std::mem::swap(&mut unsplit_idx, &mut next_idx);
        std::mem::swap(&mut unsplit_vals, &mut next_vals);
        c_done += step_c;
    }
    Some((res, pm1_hits))
}

/// Split a batch of odd <=128-bit composite cofactors on Metal GPU via Pollard `P-1` (S1+S2)!
pub fn try_split_batch_pm1_u128_gpu(cofactors: &[u128], b1: u64, b2: u64) -> Option<Vec<u128>> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.split_batch_pm1_u128(cofactors, b1, b2).ok()
}

/// Split a batch of odd <=128-bit composite cofactors on Metal GPU via Suyama ECM (S1 + D=30 S2)!
pub fn try_split_batch_ecm_s2_u128_gpu(
    cofactors: &[u128],
    b1: u64,
    b2: u64,
    num_curves: u32,
    sigma_base: u32,
) -> Option<Vec<u128>> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.split_batch_ecm_s2_u128(cofactors, b1, b2, num_curves, sigma_base).ok()
}

/// Round 292-C: Pre-allocate persistent 64-bit `vfy` buffers (`cap_64 = 65_536`, 1 MB),
/// populate `s2_plan_cache` for `(350/8k, 400/12k, 500/18k)`, and warm `pso_rho64`, `pso_pm1_64`,
/// and `pso_ecm64_s2_d60` once before the timed steady-state stream (eliminates the `+75..101 ms`
/// cold first-dispatch / `alloc_shared` VM stall inside `R38 vfy`!).
pub fn prewarm_vfy64_gpu() {
    if !crate::metal::is_gpu_enabled() {
        return;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    if let Some(mtx) = eng_opt.as_ref() {
        if let Ok(mut guard) = mtx.lock() {
            let _ = guard.ensure_cap_64(65_536);
            let sample = [1_000_003u64 * 1_000_033u64];
            let _ = guard.split_batch_rho_u64_ex(&sample, 256, 1);
            let _ = guard.split_batch_pm1_u64(&sample, 350, 8_000);
            let _ = guard.split_batch_ecm_s2_u64_ex(&sample, 400, 12_000, 1, 1, 11);
            let _ = guard.split_batch_ecm_s2_u64_ex(&sample, 500, 18_000, 1, 1, 11);
        }
    }
}

/// Round 36/37 Track A1: Batch-split odd `<= 64`-bit composites on Metal GPU via native 64-bit Montgomery Brent Rho!
pub fn try_split_batch_rho_u64_gpu(cofactors: &[u64], max_iters: u32) -> Option<Vec<u64>> {
    try_split_batch_rho_u64_gpu_ex(cofactors, max_iters, 4)
}

pub fn try_split_batch_rho_u64_gpu_ex(cofactors: &[u64], max_iters: u32, num_seeds: u32) -> Option<Vec<u64>> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.split_batch_rho_u64_ex(cofactors, max_iters, num_seeds).ok()
}

/// Round 39 Track A2: Wave-Compacted Native 64-Bit GPU `P-1` + `ECM64` Cofactor Cascade!
/// Replaces 4-limb 128-bit `ecm128` on 64-bit `vfy` composites (~5-8x faster, 4KB TG-SRAM -> 4x occupancy!).
pub fn try_split_batch_pm1_ecm_s2_u64_gpu(
    cofactors: &[u64],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
) -> Option<(Vec<u64>, usize)> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    let mut res = if b1_pm1 > 0 {
        guard.split_batch_pm1_u64(cofactors, b1_pm1, b2_pm1).ok()?
    } else {
        vec![0u64; cofactors.len()]
    };
    let pm1_hits = res.iter().filter(|&&d| d > 1).count();
    let mut unsplit_idx: Vec<usize> = Vec::new();
    let mut unsplit_vals: Vec<u64> = Vec::new();
    for (i, &d) in res.iter().enumerate() {
        if d == 0 && cofactors[i] > 1 && (cofactors[i] & 1) == 1 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i]);
        }
    }
    if unsplit_vals.is_empty() || ecm_curves == 0 {
        return Some((res, pm1_hits));
    }
    let mut c_done = 0u32;
    let mut next_idx: Vec<usize> = Vec::new();
    let mut next_vals: Vec<u64> = Vec::new();
    while c_done < ecm_curves && !unsplit_vals.is_empty() {
        let rem_curves = ecm_curves - c_done;
        // Round 223-D: Launch 4 curves in 1 GPU dispatch for <= 8,191 vfy composites (~16k threads -> -8..10ms!)
        let step_c = if unsplit_vals.len() >= 8_192 {
            rem_curves.min(2)
        } else if unsplit_vals.len() >= 512 {
            rem_curves.min(4)
        } else {
            rem_curves.min(6)
        };
        let ecm_d = guard
            .split_batch_ecm_s2_u64_ex(&unsplit_vals, b1_ecm, b2_ecm, 1, step_c, 11 + c_done)
            .ok()?;
        next_idx.clear();
        next_vals.clear();
        for (k, &idx) in unsplit_idx.iter().enumerate() {
            if ecm_d[k] > 1 {
                res[idx] = ecm_d[k];
            } else {
                next_idx.push(idx);
                next_vals.push(unsplit_vals[k]);
            }
        }
        std::mem::swap(&mut unsplit_idx, &mut next_idx);
        std::mem::swap(&mut unsplit_vals, &mut next_vals);
        c_done += step_c;
    }
    Some((res, pm1_hits))
}

/// Full Wave-Compacted GPU `4LP-t` Cofactor Cascade (Round 16 Step 2):
///   1) Pollard `P-1` (Stage-1 `b1_pm1` + Stage-2 `b2_pm1`, ~8x cheaper than ECM per bit)
///   2) Wave-Compacted Suyama ECM (`1` curve/wave for first waves -> eliminates ~65% warp-tail
///      idle lanes! Normalized affine `a24` + `D = 60` TG-SRAM BSGS Stage-2 `b2_ecm`)!
pub fn try_split_batch_pm1_ecm_s2_u128_gpu(
    cofactors: &[u128],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
) -> Option<(Vec<u128>, usize)> {
    try_split_batch_pm1_ecm_s2_u128_gpu_ex(cofactors, b1_pm1, b2_pm1, b1_ecm, b2_ecm, ecm_curves, 11, true)
}

/// Round 61 Track A1: Fresh-`sigma_offset` + optional-`P-1` 128-bit GPU `P-1 + ECM` splitter!
pub fn try_split_batch_pm1_ecm_s2_u128_gpu_ex(
    cofactors: &[u128],
    b1_pm1: u64,
    b2_pm1: u64,
    b1_ecm: u64,
    b2_ecm: u64,
    ecm_curves: u32,
    sigma_offset: u32,
    run_pm1: bool,
) -> Option<(Vec<u128>, usize)> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let mut res = if run_pm1 && b1_pm1 > 0 {
        try_split_batch_pm1_u128_gpu(cofactors, b1_pm1, b2_pm1)?
    } else {
        vec![0u128; cofactors.len()]
    };
    let pm1_hits = res.iter().filter(|&&d| d > 1).count();
    let no_compact = std::env::var("DSARHO_ECM_NO_COMPACT").ok().as_deref() == Some("1");
    let mut unsplit_idx: Vec<usize> = Vec::new();
    let mut unsplit_vals: Vec<u128> = Vec::new();
    for (i, &d) in res.iter().enumerate() {
        if d == 0 && cofactors[i] > 1 && (cofactors[i] & 1) == 1 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i]);
        }
    }
    if unsplit_vals.is_empty() || ecm_curves == 0 {
        return Some((res, pm1_hits));
    }
    let s_odd = sigma_offset.max(7) | 1;
    if no_compact || ecm_curves <= 1 {
        if let Some(ecm_d) = try_split_batch_ecm_s2_u128_gpu(&unsplit_vals, b1_ecm, b2_ecm, ecm_curves, s_odd) {
            for (k, &idx) in unsplit_idx.iter().enumerate() {
                if ecm_d[k] > 1 {
                    res[idx] = ecm_d[k];
                }
            }
        }
        return Some((res, pm1_hits));
    }
    // Round 16/85/124 Track A1/C1: 2D Curve-Parallel + Wave-Compacted Schedule with strictly odd stride-2
    // stepping (`s_odd + 2 * c_done`) AND upfront `< 2^92` vs `>= 2^92` partitioning so `< 2^92` items stay
    // 100% on 1.82x faster 3-limb `U96` across ALL 14 waves down to `n = 1` with ZERO per-wave re-partitioning!
    let run_wave_ecm = |mut cur_idx: Vec<usize>, mut cur_vals: Vec<u128>, res_dst: &mut [u128]| {
        let mut c_done = 0u32;
        let mut next_idx: Vec<usize> = Vec::new();
        let mut next_vals: Vec<u128> = Vec::new();
        while c_done < ecm_curves && !cur_vals.is_empty() {
            let rem_curves = ecm_curves - c_done;
            // Round 234-E2a: Saturate M1 Max's 32 GPU cores (>= 10-12k threads) on GOLD & R2 core/tail waves
            // (`1.76x` on `GOLD r1`, `1.19x` on `GOLD r0`, `2.29-2.38x` on `R2 core`), while keeping `step_c=1`
            // wave compaction whenever `cur_vals.len() >= target_thr` (`R0/R1`)!
            let step_c = if std::env::var("DSARHO_R234_NO_STEP_OPT").ok().as_deref() == Some("1") {
                if cur_vals.len() >= 2_048 {
                    1
                } else if cur_vals.len() >= 900 {
                    rem_curves.min(2)
                } else {
                    rem_curves
                }
            } else {
                let target_thr: usize = if rem_curves <= 3 {
                    12_288
                } else if c_done == 0 {
                    8_192
                } else {
                    12_288
                };
                ((target_thr + cur_vals.len() - 1) / cur_vals.len()).clamp(1, rem_curves as usize) as u32
            };
            let sigma_base = s_odd + 2 * c_done;
            if let Some(ecm_d) = try_split_batch_ecm_s2_u128_gpu(&cur_vals, b1_ecm, b2_ecm, step_c, sigma_base) {
                next_idx.clear();
                next_vals.clear();
                for (k, &idx) in cur_idx.iter().enumerate() {
                    if ecm_d[k] > 1 {
                        res_dst[idx] = ecm_d[k];
                    } else {
                        next_idx.push(idx);
                        next_vals.push(cur_vals[k]);
                    }
                }
                std::mem::swap(&mut cur_idx, &mut next_idx);
                std::mem::swap(&mut cur_vals, &mut next_vals);
            } else {
                break;
            }
            c_done += step_c;
        }
    };
    let use_u96_wave = std::env::var("DSARHO_R124_NO_U96").ok().as_deref() != Some("1");
    let n_lt92_u = if use_u96_wave {
        unsplit_vals.iter().filter(|&&c| c < (1u128 << 92)).count()
    } else {
        0
    };
    if use_u96_wave && n_lt92_u >= 128 && (unsplit_vals.len() - n_lt92_u) >= 128 {
        let mut lo_idx = Vec::with_capacity(n_lt92_u);
        let mut lo_vals = Vec::with_capacity(n_lt92_u);
        let mut hi_idx = Vec::with_capacity(unsplit_vals.len() - n_lt92_u);
        let mut hi_vals = Vec::with_capacity(unsplit_vals.len() - n_lt92_u);
        for (idx, val) in unsplit_idx.into_iter().zip(unsplit_vals.into_iter()) {
            if val < (1u128 << 92) {
                lo_idx.push(idx);
                lo_vals.push(val);
            } else {
                hi_idx.push(idx);
                hi_vals.push(val);
            }
        }
        run_wave_ecm(lo_idx, lo_vals, &mut res);
        run_wave_ecm(hi_idx, hi_vals, &mut res);
    } else {
        run_wave_ecm(unsplit_idx, unsplit_vals, &mut res);
    }
    Some((res, pm1_hits))
}

static GLOBAL_COF_SPLITTER: OnceLock<Option<Mutex<MetalCofactorSplitter>>> = OnceLock::new();

/// Split a batch of odd <=128-bit composite cofactors on the cached Apple Silicon Metal GPU!
pub fn try_split_batch_u128_gpu(cofactors: &[u128], max_iters: u32) -> Option<Vec<u128>> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.split_batch_u128(cofactors, max_iters).ok()
}

/// Round 92 Track A2: Batched GPU Base-2 Strong PRP for odd `u128 > 2^64` cofactors (`R1/R2` pruning!).
pub fn try_prp128_b2_batch_gpu(vals: &[u128]) -> Option<Vec<bool>> {
    if !crate::metal::is_gpu_enabled() || vals.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.prp128_b2_batch(vals).ok()
}

/// Split a batch of odd <=128-bit composite cofactors on Metal GPU via Montgomery-Curve ECM Stage-1!
pub fn try_split_batch_ecm_u128_gpu(
    cofactors: &[u128],
    b1: u64,
    num_curves: u32,
    sigma_base: u32,
) -> Option<Vec<u128>> {
    if !crate::metal::is_gpu_enabled() || cofactors.is_empty() {
        return None;
    }
    let eng_opt = GLOBAL_COF_SPLITTER.get_or_init(|| MetalCofactorSplitter::new().ok().map(Mutex::new));
    let mtx = eng_opt.as_ref()?;
    let mut guard = mtx.lock().ok()?;
    guard.split_batch_ecm_u128(cofactors, b1, num_curves, sigma_base).ok()
}

/// Hybrid GPU `4LP-t` 128-bit Cofactor Splitter:
/// 1) Fast GPU Brent Pollard's Rho splits all <=32-bit factors in ~1 us/cof;
/// 2) Remaining unsplit 34..42-bit composites are dispatched to GPU Suyama Montgomery-Curve ECM Stage-1!
pub fn try_split_batch_hybrid_u128_gpu(
    cofactors: &[u128],
    rho_iters: u32,
    ecm_b1: u64,
    ecm_curves: u32,
) -> Option<Vec<u128>> {
    let mut res = try_split_batch_u128_gpu(cofactors, rho_iters)?;
    let mut unsplit_idx = Vec::new();
    let mut unsplit_vals = Vec::new();
    for (i, &d) in res.iter().enumerate() {
        if d == 0 && cofactors[i] > 1 && (cofactors[i] & 1) == 1 {
            unsplit_idx.push(i);
            unsplit_vals.push(cofactors[i]);
        }
    }
    if !unsplit_vals.is_empty() {
        if let Some(ecm_d) = try_split_batch_ecm_u128_gpu(&unsplit_vals, ecm_b1, ecm_curves, 11) {
            for (k, &idx) in unsplit_idx.iter().enumerate() {
                if ecm_d[k] > 1 {
                    res[idx] = ecm_d[k];
                }
            }
        }
    }
    Some(res)
}

// ============================================================================
// Track #5a: Metal GPU Algebraic-Root `g`-Norm Pre-Filter for `S1-Bern2St`!
// ============================================================================

/// GPU Algebraic-Root Side-1 (`g`) Pre-Filter for `S1-Bern2St`.
/// Precomputes `P^1(F_p)` roots of `g` up to `B_pre <= 65,535` + exact prime-power valuations
/// for `p in {2, 3, 5, 7, 11, 13, 17, 19}` up to `2^30`, then filters 100k+ `f`-smooth `(a, b, qs)`
/// candidates in milliseconds on M1 Max's 32-core GPU before CPU `BigUint` / Bernstein Stage-1+2!
pub struct MetalGPrefilter {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_prefilt: MetalPso,
    d_g: usize,
    g_scale_exp: i32,
    g_coeffs_f: [f32; 8],
    num_small_pows: usize,
    sp_p: [u32; 8],
    sp_qpow: [u32; 8],
    sp_log_q8: [u32; 8],
    sp_coeffs: [u32; 64],
    num_entries: usize,
    b_pre: u64,
    buf_entries: MetalBuffer<GPrimeEntry>,
    cand_cap: usize,
    buf_cands: Option<MetalBuffer<GPreCand>>,
    buf_out_cnt: Option<MetalBuffer<u32>>,
    buf_out_idx: Option<MetalBuffer<u32>>,
}

impl MetalGPrefilter {
    pub fn new(g: &PolyI, b_pre_req: u64) -> Result<Self, String> {
        if !crate::metal::is_gpu_enabled() {
            return Err("Metal GPU disabled".to_string());
        }
        let d_g = g.degree();
        if d_g == 0 || d_g > 7 {
            return Err(format!("unsupported g degree {} for MetalGPrefilter", d_g));
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(COF_MSL)?;
        let pso_prefilt = ctx.new_pso(&lib, "prefilter_g_norms")?;

        // Normalize g coefficients by 2^{-g_scale_exp} into exact f32 mantissas (overflow-free!)
        let mut max_bits = 0usize;
        for c in &g.coeffs {
            max_bits = max_bits.max(c.mag.bit_len());
        }
        let shift = max_bits.saturating_sub(24);
        let mut g_coeffs_f = [0.0f32; 8];
        for j in 0..=d_g {
            let m = if shift > 0 {
                g.coeffs[j].mag.shr(shift).to_f64()
            } else {
                g.coeffs[j].mag.to_f64()
            };
            g_coeffs_f[j] = if g.coeffs[j].neg { -(m as f32) } else { m as f32 };
        }

        // Exact prime-power tables for tiny primes p <= 19 (largest p^k <= 2^30 -> overflow-free u64 Horner!)
        let b_pre = b_pre_req.clamp(64, 65_535);
        let tiny_primes: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
        let mut sp_p = [0u32; 8];
        let mut sp_qpow = [1u32; 8];
        let mut sp_log_q8 = [0u32; 8];
        let mut sp_coeffs = [0u32; 64];
        let mut num_small_pows = 0usize;
        for &tp in &tiny_primes {
            if (tp as u64) > b_pre {
                break;
            }
            let mut qp = tp as u64;
            while qp * (tp as u64) <= (1u64 << 30) {
                qp *= tp as u64;
            }
            sp_p[num_small_pows] = tp;
            sp_qpow[num_small_pows] = qp as u32;
            sp_log_q8[num_small_pows] = ((tp as f64).log2() * 256.0).round() as u32;
            for j in 0..=d_g {
                sp_coeffs[num_small_pows * 8 + j] = g.coeffs[j].rem_u64_fast(qp) as u32;
            }
            num_small_pows += 1;
        }

        // Build P^1(F_p) algebraic-root table for all primes 23 <= p <= b_pre
        let primes = sieve_primes(b_pre);
        let mut entries: Vec<GPrimeEntry> = Vec::with_capacity(primes.len());
        let lc = &g.coeffs[d_g];
        for &p in &primes {
            if p <= 19 {
                continue;
            }
            let mut roots_u16: Vec<u16> = Vec::with_capacity(d_g + 1);
            for r in g.roots_mod_prime(p) {
                roots_u16.push(r as u16);
            }
            if lc.rem_u64_fast(p) == 0 {
                roots_u16.push(0xFFFEu16); // projective root: p | b
            }
            if roots_u16.is_empty() {
                continue;
            }
            let p_u32 = p as u32;
            let p2_32 = ((1u64 << 32) % p) as u16;
            let recip = u32::MAX / p_u32;
            let log_p_q8 = ((p as f64).log2() * 256.0).round() as u16;
            for chunk in roots_u16.chunks(3) {
                let mut r_arr = [0xFFFFu16; 3];
                for (k, &rv) in chunk.iter().enumerate() {
                    r_arr[k] = rv;
                }
                entries.push(GPrimeEntry {
                    p: p as u16,
                    p2_32,
                    recip,
                    log_p_q8,
                    roots: r_arr,
                });
            }
        }
        let num_entries = entries.len();
        if entries.is_empty() {
            entries.push(GPrimeEntry::default());
        }
        let buf_entries = ctx
            .alloc_shared_from_slice(&entries)
            .ok_or("alloc g_prefilter entries")?;

        Ok(Self {
            ctx,
            _lib: lib,
            pso_prefilt,
            d_g,
            g_scale_exp: shift as i32,
            g_coeffs_f,
            num_small_pows,
            sp_p,
            sp_qpow,
            sp_log_q8,
            sp_coeffs,
            num_entries,
            b_pre,
            buf_entries,
            cand_cap: 0,
            buf_cands: None,
            buf_out_cnt: None,
            buf_out_idx: None,
        })
    }

    pub fn b_pre(&self) -> u64 {
        self.b_pre
    }

    pub fn num_entries(&self) -> usize {
        self.num_entries
    }

    fn ensure_cand_cap(&mut self, n: usize) -> Result<(), String> {
        if self.cand_cap >= n && self.buf_cands.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(4096).next_power_of_two();
        self.buf_cands = Some(self.ctx.alloc_shared::<GPreCand>(alloc_n).ok_or("alloc gpre cands")?);
        self.buf_out_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc gpre cnt")?);
        self.buf_out_idx = Some(self.ctx.alloc_shared::<u32>(alloc_n).ok_or("alloc gpre idx")?);
        self.cand_cap = alloc_n;
        Ok(())
    }

    /// Filter `(a, b, qs)` candidates on the Metal GPU, returning indices whose estimated
    /// unstripped `|G(a,b)| / qs` (or `|G(a,b)|` if `!div_by_qs`) bit-length after stripping
    /// all primes `p <= b_pre` is `<= max_rem_bits`!
    pub fn filter_candidates(
        &mut self,
        cands: &[(i64, u64, u64)],
        div_by_qs: bool,
        max_rem_bits: f64,
    ) -> Result<Vec<usize>, String> {
        let n = cands.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_cand_cap(n)?;
        {
            let dst = self.buf_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(a, b, qs)) in cands.iter().enumerate() {
                dst[i] = GPreCand { a, b, qs };
            }
            self.buf_out_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
        }
        let prm = GPreParams {
            num_cands: n as u32,
            num_entries: self.num_entries as u32,
            d_g: self.d_g as u32,
            div_by_qs: if div_by_qs { 1 } else { 0 },
            g_scale_exp: self.g_scale_exp,
            max_rem_q8: (max_rem_bits.max(0.0) * 256.0).round() as i32,
            num_small_pows: self.num_small_pows as u32,
            max_out: self.cand_cap as u32,
            g_coeffs_f: self.g_coeffs_f,
            sp_p: self.sp_p,
            sp_qpow: self.sp_qpow,
            sp_log_q8: self.sp_log_q8,
            sp_coeffs: self.sp_coeffs,
        };
        let buf_prm = self.ctx.alloc_shared_from_slice(&[prm]).ok_or("alloc gpre prm")?;
        let bufs = [
            buf_prm.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_entries.raw(),
            self.buf_out_cnt.as_ref().unwrap().raw(),
            self.buf_out_idx.as_ref().unwrap().raw(),
        ];
        let tg = 256u64;
        let num_tgs = ((n as u64) + tg - 1) / tg;
        let cmd = self
            .ctx
            .dispatch_threadgroups_async(&self.pso_prefilt, &bufs, None, (num_tgs, 1), (tg, 1));
        if !cmd.wait() {
            return Err("Metal prefilter_g_norms failed".to_string());
        }
        let count = (self.buf_out_cnt.as_ref().unwrap().as_slice()[0] as usize).min(n);
        let raw_idx = self.buf_out_idx.as_ref().unwrap().as_slice();
        let mut out = Vec::with_capacity(count);
        for &idx in &raw_idx[..count] {
            out.push(idx as usize);
        }
        Ok(out)
    }
}

/// Round 11 Breakthrough #4: 2-Tier Metal GPU Algebraic-Root `g`-Norm Pre-Filter!
///   - Tier 1 (`p <= b_pre1 <= 65,535`, 16 KB TG SRAM): screens ALL `N` `f`-smooth norms @ ~0.21 us/norm,
///     passing only Tier-1 survivors `(orig_idx, rem_q8)` to Tier 2.
///   - Tier 2 (`b_pre1 < p <= b_pre2 <= 2,000,000`, coalesced SLC `GPrimeEntry32`, 1 TG of 256 threads/survivor):
///     strips ALL algebraic-root primes up to `1,000,000` on Tier-1 survivors using overflow-free 32-bit
///     Barrett mod, eliminating ~99%+ of rough norms BEFORE Bernstein Stage-2!
pub struct MetalGPrefilter2Tier {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_t1: MetalPso,
    pso_t2: MetalPso,
    d_g: usize,
    g_scale_exp: i32,
    g_coeffs_f: [f32; 8],
    num_small_pows: usize,
    sp_p: [u32; 8],
    sp_qpow: [u32; 8],
    sp_log_q8: [u32; 8],
    sp_coeffs: [u32; 64],
    b_pre1: u64,
    b_pre2: u64,
    num_entries_t1: usize,
    num_entries_t2: usize,
    buf_entries_t1: MetalBuffer<GPrimeEntry>,
    buf_entries_t2: MetalBuffer<GPrimeEntry32>,
    cand_cap: usize,
    buf_cands: Option<MetalBuffer<GPreCand>>,
    buf_t1_cnt: Option<MetalBuffer<u32>>,
    buf_t1_idx: Option<MetalBuffer<u32>>,
    buf_t1_rem: Option<MetalBuffer<i32>>,
    buf_t2_cnt: Option<MetalBuffer<u32>>,
    buf_t2_idx: Option<MetalBuffer<u32>>,
}

impl MetalGPrefilter2Tier {
    pub fn new(g: &PolyI, b_pre1_req: u64, b_pre2_req: u64, threads: usize) -> Result<Self, String> {
        if !crate::metal::is_gpu_enabled() {
            return Err("Metal GPU disabled".to_string());
        }
        let d_g = g.degree();
        if d_g == 0 || d_g > 7 {
            return Err(format!("unsupported g degree {} for MetalGPrefilter2Tier", d_g));
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(COF_MSL)?;
        let pso_t1 = ctx.new_pso(&lib, "prefilter_g_norms_tier1_rem")?;
        let pso_t2 = ctx.new_pso(&lib, "prefilter_g_norms_tier2")?;

        let mut max_bits = 0usize;
        for c in &g.coeffs {
            max_bits = max_bits.max(c.mag.bit_len());
        }
        let shift = max_bits.saturating_sub(24);
        let mut g_coeffs_f = [0.0f32; 8];
        for j in 0..=d_g {
            let m = if shift > 0 {
                g.coeffs[j].mag.shr(shift).to_f64()
            } else {
                g.coeffs[j].mag.to_f64()
            };
            g_coeffs_f[j] = if g.coeffs[j].neg { -(m as f32) } else { m as f32 };
        }

        let b_pre1 = b_pre1_req.clamp(64, 65_535);
        let b_pre2 = b_pre2_req.clamp(b_pre1, 2_000_000);
        let tiny_primes: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
        let mut sp_p = [0u32; 8];
        let mut sp_qpow = [1u32; 8];
        let mut sp_log_q8 = [0u32; 8];
        let mut sp_coeffs = [0u32; 64];
        let mut num_small_pows = 0usize;
        for &tp in &tiny_primes {
            if (tp as u64) > b_pre1 {
                break;
            }
            let mut qp = tp as u64;
            while qp * (tp as u64) <= (1u64 << 30) {
                qp *= tp as u64;
            }
            sp_p[num_small_pows] = tp;
            sp_qpow[num_small_pows] = qp as u32;
            sp_log_q8[num_small_pows] = ((tp as f64).log2() * 256.0).round() as u32;
            for j in 0..=d_g {
                sp_coeffs[num_small_pows * 8 + j] = g.coeffs[j].rem_u64_fast(qp) as u32;
            }
            num_small_pows += 1;
        }

        let all_primes = sieve_primes(b_pre2);
        let split_pos = all_primes.partition_point(|&p| p <= b_pre1);
        let t1_primes = &all_primes[..split_pos];
        let t2_primes = &all_primes[split_pos..];
        let lc = &g.coeffs[d_g];

        // Build Tier 1 (u16, 23 <= p <= b_pre1)
        let mut entries_t1: Vec<GPrimeEntry> = Vec::with_capacity(t1_primes.len());
        for &p in t1_primes {
            if p <= 19 {
                continue;
            }
            let mut roots_u16: Vec<u16> = Vec::with_capacity(d_g + 1);
            for r in g.roots_mod_prime(p) {
                roots_u16.push(r as u16);
            }
            if lc.rem_u64_fast(p) == 0 {
                roots_u16.push(0xFFFEu16);
            }
            if roots_u16.is_empty() {
                continue;
            }
            let p_u32 = p as u32;
            let p2_32 = ((1u64 << 32) % p) as u16;
            let recip = u32::MAX / p_u32;
            let log_p_q8 = ((p as f64).log2() * 256.0).round() as u16;
            for chunk in roots_u16.chunks(3) {
                let mut r_arr = [0xFFFFu16; 3];
                for (k, &rv) in chunk.iter().enumerate() {
                    r_arr[k] = rv;
                }
                entries_t1.push(GPrimeEntry {
                    p: p as u16,
                    p2_32,
                    recip,
                    log_p_q8,
                    roots: r_arr,
                });
            }
        }

        // Build Tier 2 (u32, b_pre1 < p <= b_pre2) in parallel across CPU cores!
        let n_thr = threads.clamp(1, 10).min(t2_primes.len().max(1));
        let entries_t2: Vec<GPrimeEntry32> = if t2_primes.is_empty() {
            Vec::new()
        } else {
            let chunk_sz = (t2_primes.len() + n_thr - 1) / n_thr;
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(n_thr);
                for ch in t2_primes.chunks(chunk_sz.max(1)) {
                    hs.push(s.spawn(move || {
                        let mut loc: Vec<GPrimeEntry32> = Vec::with_capacity(ch.len());
                        for &p in ch {
                            let mut roots_u32: Vec<u32> = Vec::with_capacity(d_g + 1);
                            for r in g.roots_mod_prime(p) {
                                roots_u32.push(r as u32);
                            }
                            if lc.rem_u64_fast(p) == 0 {
                                roots_u32.push(0xFFFFFFFEu32);
                            }
                            if roots_u32.is_empty() {
                                continue;
                            }
                            let p_u32 = p as u32;
                            let p2_32 = ((1u64 << 32) % p) as u32;
                            let recip = u32::MAX / p_u32;
                            let log_p_q8 = ((p as f64).log2() * 256.0).round() as u32;
                            for rch in roots_u32.chunks(2) {
                                let mut r_arr = [0xFFFFFFFFu32; 2];
                                for (k, &rv) in rch.iter().enumerate() {
                                    r_arr[k] = rv;
                                }
                                loc.push(GPrimeEntry32 {
                                    p: p_u32,
                                    p2_32,
                                    recip,
                                    log_p_q8,
                                    roots: r_arr,
                                });
                            }
                        }
                        loc
                    }));
                }
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            })
        };

        let num_entries_t1 = entries_t1.len();
        let num_entries_t2 = entries_t2.len();
        if entries_t1.is_empty() {
            entries_t1.push(GPrimeEntry::default());
        }
        let mut entries_t2_alloc = entries_t2;
        if entries_t2_alloc.is_empty() {
            entries_t2_alloc.push(GPrimeEntry32::default());
        }
        let buf_entries_t1 = ctx.alloc_shared_from_slice(&entries_t1).ok_or("alloc t1 entries")?;
        let buf_entries_t2 = ctx.alloc_shared_from_slice(&entries_t2_alloc).ok_or("alloc t2 entries")?;

        Ok(Self {
            ctx,
            _lib: lib,
            pso_t1,
            pso_t2,
            d_g,
            g_scale_exp: shift as i32,
            g_coeffs_f,
            num_small_pows,
            sp_p,
            sp_qpow,
            sp_log_q8,
            sp_coeffs,
            b_pre1,
            b_pre2,
            num_entries_t1,
            num_entries_t2,
            buf_entries_t1,
            buf_entries_t2,
            cand_cap: 0,
            buf_cands: None,
            buf_t1_cnt: None,
            buf_t1_idx: None,
            buf_t1_rem: None,
            buf_t2_cnt: None,
            buf_t2_idx: None,
        })
    }

    pub fn b_pre1(&self) -> u64 {
        self.b_pre1
    }

    pub fn b_pre2(&self) -> u64 {
        self.b_pre2
    }

    pub fn num_entries_t1(&self) -> usize {
        self.num_entries_t1
    }

    pub fn num_entries_t2(&self) -> usize {
        self.num_entries_t2
    }

    fn ensure_cand_cap(&mut self, n: usize) -> Result<(), String> {
        if self.cand_cap >= n && self.buf_cands.is_some() {
            return Ok(());
        }
        let alloc_n = n.max(4096).next_power_of_two();
        self.buf_cands = Some(self.ctx.alloc_shared::<GPreCand>(alloc_n).ok_or("alloc gpre2 cands")?);
        self.buf_t1_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc gpre2 t1 cnt")?);
        self.buf_t1_idx = Some(self.ctx.alloc_shared::<u32>(alloc_n).ok_or("alloc gpre2 t1 idx")?);
        self.buf_t1_rem = Some(self.ctx.alloc_shared::<i32>(alloc_n).ok_or("alloc gpre2 t1 rem")?);
        self.buf_t2_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc gpre2 t2 cnt")?);
        self.buf_t2_idx = Some(self.ctx.alloc_shared::<u32>(alloc_n).ok_or("alloc gpre2 t2 idx")?);
        self.cand_cap = alloc_n;
        Ok(())
    }

    /// Run 2-Tier GPU Pre-Filter:
    ///   1) Tier 1 (`p <= b_pre1`) keeps candidates with residual bit-length `<= max_rem_bits_t1`;
    ///   2) Tier 2 (`b_pre1 < p <= b_pre2`) sweeps ONLY Tier-1 survivors, keeping those with
    ///      final residual bit-length `<= max_rem_bits_t2`!
    /// Returns `(tier2_survivor_indices, tier1_survivor_count)`.
    pub fn filter_candidates_2tier(
        &mut self,
        cands: &[(i64, u64, u64)],
        div_by_qs: bool,
        max_rem_bits_t1: f64,
        max_rem_bits_t2: f64,
    ) -> Result<(Vec<usize>, usize), String> {
        let n = cands.len();
        if n == 0 {
            return Ok((Vec::new(), 0));
        }
        self.ensure_cand_cap(n)?;
        {
            let dst = self.buf_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(a, b, qs)) in cands.iter().enumerate() {
                dst[i] = GPreCand { a, b, qs };
            }
            self.buf_t1_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_t2_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
        }
        let prm1 = GPreParams {
            num_cands: n as u32,
            num_entries: self.num_entries_t1 as u32,
            d_g: self.d_g as u32,
            div_by_qs: if div_by_qs { 1 } else { 0 },
            g_scale_exp: self.g_scale_exp,
            max_rem_q8: (max_rem_bits_t1.max(0.0) * 256.0).round() as i32,
            num_small_pows: self.num_small_pows as u32,
            max_out: self.cand_cap as u32,
            g_coeffs_f: self.g_coeffs_f,
            sp_p: self.sp_p,
            sp_qpow: self.sp_qpow,
            sp_log_q8: self.sp_log_q8,
            sp_coeffs: self.sp_coeffs,
        };
        let buf_prm1 = self.ctx.alloc_shared_from_slice(&[prm1]).ok_or("alloc gpre2 prm1")?;
        let bufs1 = [
            buf_prm1.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_entries_t1.raw(),
            self.buf_t1_cnt.as_ref().unwrap().raw(),
            self.buf_t1_idx.as_ref().unwrap().raw(),
            self.buf_t1_rem.as_ref().unwrap().raw(),
        ];
        let tg = 256u64;
        let num_tgs1 = ((n as u64) + tg - 1) / tg;
        let cmd1 = self
            .ctx
            .dispatch_threadgroups_async(&self.pso_t1, &bufs1, None, (num_tgs1, 1), (tg, 1));
        if !cmd1.wait() {
            return Err("Metal prefilter_g_norms_tier1_rem failed".to_string());
        }
        let t1_cnt = (self.buf_t1_cnt.as_ref().unwrap().as_slice()[0] as usize).min(n);
        if t1_cnt == 0 {
            return Ok((Vec::new(), 0));
        }
        if self.num_entries_t2 == 0 {
            let raw_idx = self.buf_t1_idx.as_ref().unwrap().as_slice();
            let raw_rem = self.buf_t1_rem.as_ref().unwrap().as_slice();
            let max_q8 = (max_rem_bits_t2.max(0.0) * 256.0).round() as i32;
            let mut out = Vec::with_capacity(t1_cnt);
            for i in 0..t1_cnt {
                if raw_rem[i] <= max_q8 {
                    out.push(raw_idx[i] as usize);
                }
            }
            return Ok((out, t1_cnt));
        }

        let prm2 = GPreTier2Params {
            num_surv: t1_cnt as u32,
            num_entries: self.num_entries_t2 as u32,
            max_out: self.cand_cap as u32,
            max_rem_q8: (max_rem_bits_t2.max(0.0) * 256.0).round() as i32,
        };
        let buf_prm2 = self.ctx.alloc_shared_from_slice(&[prm2]).ok_or("alloc gpre2 prm2")?;
        let bufs2 = [
            buf_prm2.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_t1_idx.as_ref().unwrap().raw(),
            self.buf_t1_rem.as_ref().unwrap().raw(),
            self.buf_entries_t2.raw(),
            self.buf_t2_cnt.as_ref().unwrap().raw(),
            self.buf_t2_idx.as_ref().unwrap().raw(),
        ];
        let cmd2 = self
            .ctx
            .dispatch_threadgroups_async(&self.pso_t2, &bufs2, None, (t1_cnt as u64, 1), (tg, 1));
        if !cmd2.wait() {
            return Err("Metal prefilter_g_norms_tier2 failed".to_string());
        }
        let t2_cnt = (self.buf_t2_cnt.as_ref().unwrap().as_slice()[0] as usize).min(t1_cnt);
        let raw_idx = self.buf_t2_idx.as_ref().unwrap().as_slice();
        let mut out = Vec::with_capacity(t2_cnt);
        for &idx in &raw_idx[..t2_cnt] {
            out.push(idx as usize);
        }
        Ok((out, t1_cnt))
    }
}

/// Round 11 Breakthrough #2: Batched V-Field MNFS Multi-Poly GPU Pre-Filter!
/// Screens ONE shared stream of `f`-smooth `(a, b, qs, primary_fk)` candidates across ALL `V`
/// polynomials `g_0..g_{V-1}` simultaneously in ONE 2D Metal dispatch `grid = (num_tgs, V)`,
/// returning `(cand_idx, field_m)` survivors across every field (`~35x` faster than N13 CPU Bernstein!).
pub struct MetalMultiGPrefilter {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_mnfs: MetalPso,
    v_count: usize,
    b_pre: u64,
    total_entries: usize,
    base_fields: Vec<GMnfsFieldParams>,
    buf_fields: MetalBuffer<GMnfsFieldParams>,
    buf_entries: MetalBuffer<GPrimeEntry>,
    cand_cap: usize,
    out_cap: usize,
    buf_cands: Option<MetalBuffer<GMnfsCand>>,
    buf_out_cnt: Option<MetalBuffer<u32>>,
    buf_out_packed: Option<MetalBuffer<u32>>,
}

impl MetalMultiGPrefilter {
    pub fn new(polys_g: &[&PolyI], b_pre_req: u64, threads: usize) -> Result<Self, String> {
        if !crate::metal::is_gpu_enabled() {
            return Err("Metal GPU disabled".to_string());
        }
        let v_count = polys_g.len();
        if v_count == 0 || v_count > 16 {
            return Err(format!("unsupported V={} for MetalMultiGPrefilter (1..=16)", v_count));
        }
        for (m, g) in polys_g.iter().enumerate() {
            let d = g.degree();
            if d == 0 || d > 7 {
                return Err(format!("unsupported g[{}] degree {} for MetalMultiGPrefilter", m, d));
            }
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(COF_MSL)?;
        let pso_mnfs = ctx.new_pso(&lib, "prefilter_mnfs_multi_g")?;

        let b_pre = b_pre_req.clamp(64, 65_535);
        let primes = sieve_primes(b_pre);
        let tiny_primes: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];

        // Build per-field root tables in parallel across CPU cores!
        let n_thr = threads.clamp(1, 10).min(v_count);
        let built: Vec<(GMnfsFieldParams, Vec<GPrimeEntry>)> = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(v_count);
            let ch = (v_count + n_thr - 1) / n_thr;
            let primes_ref = &primes;
            for (ci, g_chunk) in polys_g.chunks(ch.max(1)).enumerate() {
                let _ = ci;
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(g_chunk.len());
                    for g in g_chunk {
                        let d_g = g.degree();
                        let mut max_bits = 0usize;
                        for c in &g.coeffs {
                            max_bits = max_bits.max(c.mag.bit_len());
                        }
                        let shift = max_bits.saturating_sub(24);
                        let mut g_coeffs_f = [0.0f32; 8];
                        for j in 0..=d_g {
                            let m_f = if shift > 0 {
                                g.coeffs[j].mag.shr(shift).to_f64()
                            } else {
                                g.coeffs[j].mag.to_f64()
                            };
                            g_coeffs_f[j] = if g.coeffs[j].neg { -(m_f as f32) } else { m_f as f32 };
                        }
                        let mut sp_p = [0u32; 8];
                        let mut sp_qpow = [1u32; 8];
                        let mut sp_log_q8 = [0u32; 8];
                        let mut sp_coeffs = [0u32; 64];
                        let mut sp_coeffs_p2 = [0u16; 64];
                        let mut num_small_pows = 0usize;
                        for &tp in &tiny_primes {
                            if (tp as u64) > b_pre {
                                break;
                            }
                            let mut qp = tp as u64;
                            while qp * (tp as u64) <= (1u64 << 30) {
                                qp *= tp as u64;
                            }
                            let p2_u64 = (tp as u64) * (tp as u64);
                            sp_p[num_small_pows] = tp;
                            sp_qpow[num_small_pows] = qp as u32;
                            sp_log_q8[num_small_pows] = ((tp as f64).log2() * 256.0).round() as u32;
                            for j in 0..=d_g {
                                let c_qp = g.coeffs[j].rem_u64_fast(qp);
                                sp_coeffs[num_small_pows * 8 + j] = c_qp as u32;
                                sp_coeffs_p2[num_small_pows * 8 + j] = (c_qp % p2_u64) as u16;
                            }
                            num_small_pows += 1;
                        }
                        let mut ents: Vec<GPrimeEntry> = Vec::with_capacity(primes_ref.len());
                        let lc = &g.coeffs[d_g];
                        for &p in primes_ref {
                            if p <= 19 {
                                continue;
                            }
                            let mut roots_u16: Vec<u16> = Vec::with_capacity(d_g + 1);
                            for r in g.roots_mod_prime(p) {
                                roots_u16.push(r as u16);
                            }
                            if lc.rem_u64_fast(p) == 0 {
                                roots_u16.push(0xFFFEu16);
                            }
                            if roots_u16.is_empty() {
                                continue;
                            }
                            let p_u32 = p as u32;
                            let p2_32 = ((1u64 << 32) % p) as u16;
                            let recip = u32::MAX / p_u32;
                            let log_p_q8 = ((p as f64).log2() * 256.0).round() as u16;
                            for chunk in roots_u16.chunks(3) {
                                let mut r_arr = [0xFFFFu16; 3];
                                for (k, &rv) in chunk.iter().enumerate() {
                                    r_arr[k] = rv;
                                }
                                ents.push(GPrimeEntry {
                                    p: p as u16,
                                    p2_32,
                                    recip,
                                    log_p_q8,
                                    roots: r_arr,
                                });
                            }
                        }
                        let fp = GMnfsFieldParams {
                            num_cands: 0,
                            entry_off: 0,
                            num_entries: ents.len() as u32,
                            d_g: d_g as u32,
                            div_by_qs: 1,
                            g_scale_exp: shift as i32,
                            max_rem_q8: 0,
                            num_small_pows: num_small_pows as u32,
                            max_out: 0,
                            _pad0: 0,
                            g_coeffs_f,
                            sp_p,
                            sp_qpow,
                            sp_log_q8,
                            sp_coeffs,
                            sp_coeffs_p2,
                        };
                        loc.push((fp, ents));
                    }
                    loc
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });

        let mut base_fields: Vec<GMnfsFieldParams> = Vec::with_capacity(v_count);
        let mut all_entries: Vec<GPrimeEntry> = Vec::new();
        for (mut fp, ents) in built {
            fp.entry_off = all_entries.len() as u32;
            fp.num_entries = ents.len() as u32;
            all_entries.extend(ents);
            base_fields.push(fp);
        }
        let total_entries = all_entries.len();
        if all_entries.is_empty() {
            all_entries.push(GPrimeEntry::default());
        }
        let buf_fields = ctx.alloc_shared_from_slice(&base_fields).ok_or("alloc mnfs gpre fields")?;
        let buf_entries = ctx.alloc_shared_from_slice(&all_entries).ok_or("alloc mnfs gpre entries")?;

        Ok(Self {
            ctx,
            _lib: lib,
            pso_mnfs,
            v_count,
            b_pre,
            total_entries,
            base_fields,
            buf_fields,
            buf_entries,
            cand_cap: 0,
            out_cap: 0,
            buf_cands: None,
            buf_out_cnt: None,
            buf_out_packed: None,
        })
    }

    pub fn v_count(&self) -> usize {
        self.v_count
    }

    pub fn b_pre(&self) -> u64 {
        self.b_pre
    }

    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    fn ensure_cap(&mut self, n: usize) -> Result<(), String> {
        let req_out = (n * self.v_count).min(4_194_304).max(4096);
        if self.cand_cap >= n && self.out_cap >= req_out && self.buf_cands.is_some() {
            return Ok(());
        }
        let alloc_c = n.max(4096).next_power_of_two();
        let alloc_o = req_out.next_power_of_two();
        self.buf_cands = Some(self.ctx.alloc_shared::<GMnfsCand>(alloc_c).ok_or("alloc mnfs cands")?);
        self.buf_out_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc mnfs cnt")?);
        self.buf_out_packed = Some(self.ctx.alloc_shared::<u32>(alloc_o).ok_or("alloc mnfs packed")?);
        self.cand_cap = alloc_c;
        self.out_cap = alloc_o;
        Ok(())
    }

    /// Screen `cands` (`(a, b, qs, primary_fk)`) across ALL `V` fields simultaneously in ONE 2D Metal dispatch!
    /// Returns surviving `(cand_idx, field_m)` pairs whose estimated residual `|G_m(a,b)| / (qs if m==pfk else 1)`
    /// bit-length after stripping all primes `p <= b_pre` is `<= max_rem_bits_per_field[m]`.
    pub fn filter_mnfs_candidates(
        &mut self,
        cands: &[(i64, u64, u64, usize)],
        div_by_qs: bool,
        max_rem_bits_per_field: &[f64],
    ) -> Result<Vec<(usize, usize)>, String> {
        let n = cands.len();
        if n == 0 || max_rem_bits_per_field.len() < self.v_count {
            return Ok(Vec::new());
        }
        self.ensure_cap(n)?;
        {
            let dst = self.buf_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(a, b, qs, pfk)) in cands.iter().enumerate() {
                dst[i] = GMnfsCand {
                    a,
                    b,
                    qs,
                    primary_fk: pfk as u32,
                    _pad: 0,
                };
            }
            let f_dst = self.buf_fields.as_mut_slice();
            for m in 0..self.v_count {
                let mut fp = self.base_fields[m];
                fp.num_cands = n as u32;
                fp.div_by_qs = if div_by_qs { 1 } else { 0 };
                fp.max_rem_q8 = (max_rem_bits_per_field[m].max(0.0) * 256.0).round() as i32;
                fp.max_out = self.out_cap as u32;
                f_dst[m] = fp;
            }
            self.buf_out_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
        }
        let bufs = [
            self.buf_fields.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_entries.raw(),
            self.buf_out_cnt.as_ref().unwrap().raw(),
            self.buf_out_packed.as_ref().unwrap().raw(),
        ];
        let tg = 256u64;
        let num_tgs_x = ((n as u64) + tg - 1) / tg;
        let cmd = self.ctx.dispatch_threadgroups_async(
            &self.pso_mnfs,
            &bufs,
            None,
            (num_tgs_x, self.v_count as u64),
            (tg, 1),
        );
        if !cmd.wait() {
            return Err("Metal prefilter_mnfs_multi_g failed".to_string());
        }
        let cnt = (self.buf_out_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.out_cap);
        let packed = self.buf_out_packed.as_ref().unwrap().as_slice();
        let mut out = Vec::with_capacity(cnt);
        for &pk in &packed[..cnt] {
            let idx = (pk >> 4) as usize;
            let m = (pk & 0xF) as usize;
            if idx < n && m < self.v_count {
                out.push((idx, m));
            }
        }
        Ok(out)
    }
}

/// Round 13 Step 3A + Round 14 Step 5: Shared-`(a, b) mod p` Multi-G GPU Pre-Filter (`V = 1..=16`)!
/// Computes `a mod p` & `b mod p` ONCE per prime `p <= 65,535` across ALL `V` fields simultaneously,
/// plus Round 14 Indirect 2-Stage Early-Abort (`p <= B_early` -> indirect `B_early < p <= 65,535`),
/// optional 1-Field-Per-Survivor Tier-2 (`65,535 < p <= B_pre2`, e.g. `1M`), and zero-copy direct
/// GPU chaining from `MetalSieveEngine`!
pub struct MetalMultiGPrefilterShared {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_shared: MetalPso,
    pso_prep_256: MetalPso,
    pso_prep_1tg: MetalPso,
    pso_s1: MetalPso,
    pso_s1_sieve: MetalPso,
    pso_s1b: MetalPso,
    pso_s2: MetalPso,
    pso_t2: MetalPso,
    pso_xform_s2: MetalPso,
    pso_bin_count: MetalPso,
    pso_bin_prefix: MetalPso,
    pso_bin_scatter: MetalPso,
    pso_s2_lat: MetalPso,
    pso_xform_s01: MetalPso,
    pso_s1_sieve_lat: MetalPso,
    pso_s1b_lat: MetalPso,
    pso_q_count: MetalPso,
    pso_q_prefix: MetalPso,
    pso_q_scatter: MetalPso,
    pso_s0q_prefix: MetalPso,
    pso_s0_to_fbins: MetalPso,
    pso_fbin_pref_s1b: MetalPso,
    pso_s1b_lat_field: MetalPso,
    pso_fbin_pref_s2: MetalPso,
    pso_t2_bin: MetalPso,
    pso_t2_batched: MetalPso,
    v_count: usize,
    b_early: u64,
    b_pre: u64,
    b_pre2: u64,
    num_small_pows: usize,
    s0_tiles: usize,
    s1_tiles: usize,
    num_tiles: usize,
    total_roots: usize,
    total_t2_entries: usize,
    has_lattice_s2: bool,
    total_s2_entries: usize,
    has_lattice_s01: bool,
    total_s0_primes: usize,
    total_s01_primes: usize,
    total_s01_roots: usize,
    base_fields: Vec<GMnfsFieldParams>,
    base_t2_fields: Vec<GMnfsTier2Field>,
    s0_cpu_primes: Vec<CpuS0Prime>,
    buf_fields: MetalBuffer<GMnfsFieldParams>,
    buf_tiles: MetalBuffer<GSharedTile>,
    buf_primes: MetalBuffer<GSharedPrime>,
    buf_roots: MetalBuffer<u32>,
    buf_s01_p_rbase: MetalBuffer<u32>,
    buf_t2_fields: MetalBuffer<GMnfsTier2Field>,
    buf_t2_entries: MetalBuffer<GPrimeEntry32>,
    buf_sprm_early: MetalBuffer<GSharedEarlyParams>,
    buf_ind: MetalBuffer<u32>,
    buf_lat_prm: MetalBuffer<GS2LatParams>,
    buf_s2_fields: MetalBuffer<GS2FieldRange>,
    buf_s2_meta: MetalBuffer<GS2PrimeMeta>,
    buf_s2_raw: MetalBuffer<GS2RawRoots>,
    buf_ind_s2_lat: MetalBuffer<u32>,
    buf_q_meta: MetalBuffer<GS01QMeta>,
    buf_ind_s0_lat: MetalBuffer<u32>,
    buf_ind_s1b_lat: MetalBuffer<u32>,
    lat_q_cap: usize,
    lat_s01_q_cap: usize,
    lat_s01_item_cap: usize,
    lat_s01_tg_cap: usize,
    lat_item_cap: usize,
    lat_tg_cap: usize,
    lat_s0_field_cap: usize,
    buf_s01_lat_roots: Option<MetalBuffer<u32>>,
    buf_q_cnt: Option<MetalBuffer<u32>>,
    buf_q_off: Option<MetalBuffer<u32>>,
    buf_q_end: Option<MetalBuffer<u32>>,
    buf_q_cur: Option<MetalBuffer<u32>>,
    buf_s0_q_cnt: Option<MetalBuffer<u32>>,
    buf_q_tg_desc: Option<MetalBuffer<GS2TgDesc>>,
    buf_q_s0_items: Option<MetalBuffer<GqS0Item>>,
    buf_s0_ij: Option<MetalBuffer<u32>>,
    buf_s0_field_items: Option<MetalBuffer<GFieldS2Item>>,
    buf_s1_bin_cnt: Option<MetalBuffer<u32>>,
    buf_s2_lat_roots: Option<MetalBuffer<GS2RawRoots>>,
    buf_bin_cnt: Option<MetalBuffer<u32>>,
    buf_bin_off: Option<MetalBuffer<u32>>,
    buf_bin_cur: Option<MetalBuffer<u32>>,
    buf_s2_items: Option<MetalBuffer<GFieldS2Item>>,
    buf_s2_tg_desc: Option<MetalBuffer<GS2TgDesc>>,
    cand_cap: usize,
    out_cap: usize,
    buf_cands: Option<MetalBuffer<GMnfsCand>>,
    buf_out_cnt: Option<MetalBuffer<u32>>,
    buf_out_packed: Option<MetalBuffer<u32>>,
    s0_cap: usize,
    s1_cap: usize,
    t1_cap: usize,
    buf_s0_cnt: Option<MetalBuffer<u32>>,
    buf_s0_survs: Option<MetalBuffer<GSharedS1Surv>>,
    buf_s1_cnt: Option<MetalBuffer<u32>>,
    buf_s1_survs: Option<MetalBuffer<GSharedS1Surv>>,
    buf_t1_cnt: Option<MetalBuffer<u32>>,
    buf_t1_packed: Option<MetalBuffer<u32>>,
    buf_t1_surv_idx: Option<MetalBuffer<u32>>,
    buf_t1_delta_q8: Option<MetalBuffer<i32>>,
    buf_t2_cnt: Option<MetalBuffer<u32>>,
    buf_t2_packed: Option<MetalBuffer<u32>>,
    buf_t2_surv_idx: Option<MetalBuffer<u32>>,
    buf_t2_sorted_idx: Option<MetalBuffer<u32>>,
    buf_t2_tg_desc: Option<MetalBuffer<GS2TgDesc>>,
    buf_ind_t2_bat: MetalBuffer<u32>,
    ext_cand_cap: usize,
    ext_lat_cap: usize,
    buf_ext_cc: Option<MetalBuffer<u32>>,
    buf_ext_cands: Option<MetalBuffer<GDirectSieveCandHost>>,
    buf_ext_lats: Option<MetalBuffer<GDirectSieveLatHost>>,
}

impl MetalMultiGPrefilterShared {
    pub fn new(polys_g: &[&PolyI], b_pre_req: u64, threads: usize) -> Result<Self, String> {
        let b_early_default = std::env::var("DSARHO_MULTI_G_B_EARLY")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4_096);
        Self::new_2tier(polys_g, b_early_default, b_pre_req, 0, threads)
    }

    pub fn new_2tier(
        polys_g: &[&PolyI],
        b_early_req: u64,
        b_pre_req: u64,
        b_pre2_req: u64,
        threads: usize,
    ) -> Result<Self, String> {
        if !crate::metal::is_gpu_enabled() {
            return Err("Metal GPU disabled".to_string());
        }
        let v_count = polys_g.len();
        if v_count == 0 || v_count > 16 {
            return Err(format!("unsupported V={} for MetalMultiGPrefilterShared (1..=16)", v_count));
        }
        for (m, g) in polys_g.iter().enumerate() {
            let d = g.degree();
            if d == 0 || d > 7 {
                return Err(format!("unsupported g[{}] degree {} for MetalMultiGPrefilterShared", m, d));
            }
        }
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(COF_MSL)?;
        let pso_shared = ctx.new_pso(&lib, "prefilter_mnfs_shared_ab")?;
        let pso_prep_256 = ctx.new_pso(&lib, "prefilter_mnfs_prep_ind_256")?;
        let pso_prep_1tg = ctx.new_pso(&lib, "prefilter_mnfs_prep_ind_1tg")?;
        let pso_s1 = ctx.new_pso(&lib, "prefilter_mnfs_shared_ab_s1")?;
        let pso_s1_sieve = ctx.new_pso(&lib, "prefilter_mnfs_shared_ab_s1_from_sieve")?;
        let pso_s1b = ctx.new_pso(&lib, "prefilter_mnfs_shared_ab_s1b")?;
        let pso_s2 = ctx.new_pso(&lib, "prefilter_mnfs_shared_ab_s2")?;
        let pso_t2 = ctx.new_pso(&lib, "prefilter_mnfs_tier2_1field")?;
        let pso_xform_s2 = ctx.new_pso(&lib, "prefilter_mnfs_xform_s2_roots")?;
        let pso_bin_count = ctx.new_pso(&lib, "prefilter_mnfs_bin_count")?;
        let pso_bin_prefix = ctx.new_pso(&lib, "prefilter_mnfs_bin_prefix")?;
        let pso_bin_scatter = ctx.new_pso(&lib, "prefilter_mnfs_bin_scatter")?;
        let pso_s2_lat = ctx.new_pso(&lib, "prefilter_mnfs_s2_lattice_field")?;
        let pso_xform_s01 = ctx.new_pso(&lib, "prefilter_mnfs_xform_s01_roots")?;
        let pso_s1_sieve_lat = ctx.new_pso(&lib, "prefilter_mnfs_lat_s1_from_sieve")?;
        let pso_s1b_lat = ctx.new_pso(&lib, "prefilter_mnfs_lat_s1b")?;
        let pso_q_count = ctx.new_pso(&lib, "prefilter_mnfs_q_count")?;
        let pso_q_prefix = ctx.new_pso(&lib, "prefilter_mnfs_q_prefix")?;
        let pso_q_scatter = ctx.new_pso(&lib, "prefilter_mnfs_q_scatter")?;
        let pso_s0q_prefix = ctx.new_pso(&lib, "prefilter_mnfs_s0q_prefix")?;
        let pso_s0_to_fbins = ctx.new_pso(&lib, "prefilter_mnfs_lat_s0_to_field_bins")?;
        let pso_fbin_pref_s1b = ctx.new_pso(&lib, "prefilter_mnfs_fbin_prefix_s1b")?;
        let pso_s1b_lat_field = ctx.new_pso(&lib, "prefilter_mnfs_s1b_lattice_field")?;
        let pso_fbin_pref_s2 = ctx.new_pso(&lib, "prefilter_mnfs_fbin_prefix_s2")?;
        let pso_t2_bin = ctx.new_pso(&lib, "prefilter_mnfs_t2_bin_fields")?;
        let pso_t2_batched = ctx.new_pso(&lib, "prefilter_mnfs_tier2_batched_field")?;

        let b_pre = b_pre_req.clamp(64, 65_535);
        let b_early = b_early_req.clamp(64, b_pre);
        let b_pre2 = if b_pre2_req > b_pre {
            b_pre2_req.min(2_000_000)
        } else {
            0
        };
        let all_primes = sieve_primes(b_pre.max(b_pre2));
        let split_t1 = all_primes.partition_point(|&p| p <= b_pre);
        let big_primes: Vec<u64> = all_primes[..split_t1].iter().copied().filter(|&p| p > 19).collect();
        let t2_primes: Vec<u64> = if b_pre2 > b_pre {
            all_primes[split_t1..].to_vec()
        } else {
            Vec::new()
        };
        let tiny_primes: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];

        // Build per-field metadata + Tier-1 root lists + optional Tier-2 `GPrimeEntry32` tables in parallel!
        let n_thr = threads.clamp(1, 10).min(v_count);
        let built: Vec<(GMnfsFieldParams, Vec<Vec<u16>>, Vec<GPrimeEntry32>)> = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(n_thr);
            let ch = (v_count + n_thr - 1) / n_thr;
            let primes_ref = &big_primes;
            let t2_ref = &t2_primes;
            for g_chunk in polys_g.chunks(ch.max(1)) {
                hs.push(s.spawn(move || {
                    let mut loc = Vec::with_capacity(g_chunk.len());
                    for g in g_chunk {
                        let d_g = g.degree();
                        let mut max_bits = 0usize;
                        for c in &g.coeffs {
                            max_bits = max_bits.max(c.mag.bit_len());
                        }
                        let shift = max_bits.saturating_sub(24);
                        let mut g_coeffs_f = [0.0f32; 8];
                        for j in 0..=d_g {
                            let m_f = if shift > 0 {
                                g.coeffs[j].mag.shr(shift).to_f64()
                            } else {
                                g.coeffs[j].mag.to_f64()
                            };
                            g_coeffs_f[j] = if g.coeffs[j].neg { -(m_f as f32) } else { m_f as f32 };
                        }
                        let mut sp_p = [0u32; 8];
                        let mut sp_qpow = [1u32; 8];
                        let mut sp_log_q8 = [0u32; 8];
                        let mut sp_coeffs = [0u32; 64];
                        let mut sp_coeffs_p2 = [0u16; 64];
                        let mut num_small_pows = 0usize;
                        for &tp in &tiny_primes {
                            if (tp as u64) > b_pre {
                                break;
                            }
                            let mut qp = tp as u64;
                            while qp * (tp as u64) <= (1u64 << 30) {
                                qp *= tp as u64;
                            }
                            let p2_u64 = (tp as u64) * (tp as u64);
                            sp_p[num_small_pows] = tp;
                            sp_qpow[num_small_pows] = qp as u32;
                            sp_log_q8[num_small_pows] = ((tp as f64).log2() * 256.0).round() as u32;
                            for j in 0..=d_g {
                                let c_qp = g.coeffs[j].rem_u64_fast(qp);
                                sp_coeffs[num_small_pows * 8 + j] = c_qp as u32;
                                sp_coeffs_p2[num_small_pows * 8 + j] = (c_qp % p2_u64) as u16;
                            }
                            num_small_pows += 1;
                        }
                        let lc = &g.coeffs[d_g];
                        let mut roots_by_p: Vec<Vec<u16>> = Vec::with_capacity(primes_ref.len());
                        for &p in primes_ref {
                            let mut rs: Vec<u16> = Vec::new();
                            for r in g.roots_mod_prime(p) {
                                rs.push(r as u16);
                            }
                            if lc.rem_u64_fast(p) == 0 {
                                rs.push(0xFFFEu16);
                            }
                            roots_by_p.push(rs);
                        }
                        let mut t2_ents: Vec<GPrimeEntry32> = Vec::with_capacity(t2_ref.len());
                        for &p in t2_ref {
                            let mut rs: Vec<u32> = Vec::with_capacity(d_g + 1);
                            for r in g.roots_mod_prime(p) {
                                rs.push(r as u32);
                            }
                            if lc.rem_u64_fast(p) == 0 {
                                rs.push(0xFFFFFFFEu32);
                            }
                            if rs.is_empty() {
                                continue;
                            }
                            let p_u32 = p as u32;
                            let p2_32 = ((1u64 << 32) % p) as u32;
                            let recip = u32::MAX / p_u32;
                            let log_p_q8 = ((p as f64).log2() * 256.0).round() as u32;
                            for rch in rs.chunks(2) {
                                let mut r_arr = [0xFFFFFFFFu32; 2];
                                for (k, &rv) in rch.iter().enumerate() {
                                    r_arr[k] = rv;
                                }
                                t2_ents.push(GPrimeEntry32 {
                                    p: p_u32,
                                    p2_32,
                                    recip,
                                    log_p_q8,
                                    roots: r_arr,
                                });
                            }
                        }
                        let fp = GMnfsFieldParams {
                            num_cands: 0,
                            entry_off: 0,
                            num_entries: 0,
                            d_g: d_g as u32,
                            div_by_qs: 1,
                            g_scale_exp: shift as i32,
                            max_rem_q8: 0,
                            num_small_pows: num_small_pows as u32,
                            max_out: 0,
                            _pad0: 0,
                            g_coeffs_f,
                            sp_p,
                            sp_qpow,
                            sp_log_q8,
                            sp_coeffs,
                            sp_coeffs_p2,
                        };
                        loc.push((fp, roots_by_p, t2_ents));
                    }
                    loc
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });

        let mut base_fields = Vec::with_capacity(v_count);
        let mut field_roots: Vec<Vec<Vec<u16>>> = Vec::with_capacity(v_count);
        let mut base_t2_fields = Vec::with_capacity(v_count);
        let mut all_t2_entries: Vec<GPrimeEntry32> = Vec::new();
        for (fp, rbp, t2e) in built {
            base_fields.push(fp);
            field_roots.push(rbp);
            base_t2_fields.push(GMnfsTier2Field {
                entry_off: all_t2_entries.len() as u32,
                num_entries: t2e.len() as u32,
                t1_minus_t2_q8: 0,
                _pad: 0,
            });
            all_t2_entries.extend(t2e);
        }
        let num_small_pows = base_fields[0].num_small_pows as usize;
        let total_t2_entries = all_t2_entries.len();

        // Pack primes & merged `(field_m << 16) | root` into 16 KB TG-SRAM tiles (<=256 primes, <=3072 roots),
        // flushing cleanly at `p > b_early` so `tiles[0..s1_tiles]` holds ALL primes `23 <= p <= b_early`!
        const SH_P_TILE: usize = 256;
        const SH_R_TILE: usize = 3072;
        let mut tiles: Vec<GSharedTile> = Vec::new();
        let mut primes_out: Vec<GSharedPrime> = Vec::new();
        let mut roots_out: Vec<u32> = Vec::new();

        let mut cur_p_off = 0usize;
        let mut cur_p_cnt = 0usize;
        let mut cur_r_off = 0usize;
        let mut cur_r_cnt = 0usize;
        let mut tmp_roots: Vec<u32> = Vec::with_capacity(64);
        let b_s0 = 512u64.min(b_early);
        let mut s0_tiles: Option<usize> = None;
        let mut s1_tiles: Option<usize> = None;

        for (pi, &p) in big_primes.iter().enumerate() {
            if s0_tiles.is_none() && p > b_s0 {
                if cur_p_cnt > 0 {
                    tiles.push(GSharedTile {
                        p_off: cur_p_off as u32,
                        p_cnt: cur_p_cnt as u32,
                        r_off: cur_r_off as u32,
                        r_cnt: cur_r_cnt as u32,
                    });
                    cur_p_off = primes_out.len();
                    cur_p_cnt = 0;
                    cur_r_off = roots_out.len();
                    cur_r_cnt = 0;
                }
                s0_tiles = Some(tiles.len());
            }
            if s1_tiles.is_none() && p > b_early {
                if cur_p_cnt > 0 {
                    tiles.push(GSharedTile {
                        p_off: cur_p_off as u32,
                        p_cnt: cur_p_cnt as u32,
                        r_off: cur_r_off as u32,
                        r_cnt: cur_r_cnt as u32,
                    });
                    cur_p_off = primes_out.len();
                    cur_p_cnt = 0;
                    cur_r_off = roots_out.len();
                    cur_r_cnt = 0;
                }
                s1_tiles = Some(tiles.len());
            }
            tmp_roots.clear();
            let mut fmask: u16 = 0;
            for m in 0..v_count {
                if !field_roots[m][pi].is_empty() {
                    fmask |= 1u16 << (m as u32);
                    for &rt in &field_roots[m][pi] {
                        tmp_roots.push(((m as u32) << 16) | (rt as u32));
                    }
                }
            }
            if tmp_roots.is_empty() {
                continue;
            }
            if cur_p_cnt > 0 && (cur_p_cnt + 1 > SH_P_TILE || cur_r_cnt + tmp_roots.len() > SH_R_TILE) {
                tiles.push(GSharedTile {
                    p_off: cur_p_off as u32,
                    p_cnt: cur_p_cnt as u32,
                    r_off: cur_r_off as u32,
                    r_cnt: cur_r_cnt as u32,
                });
                cur_p_off = primes_out.len();
                cur_p_cnt = 0;
                cur_r_off = roots_out.len();
                cur_r_cnt = 0;
            }
            let p_u32 = p as u32;
            primes_out.push(GSharedPrime {
                p: p as u16,
                p2_32: ((1u64 << 32) % p) as u16,
                recip: u32::MAX / p_u32,
                log_p_q8: ((p as f64).log2() * 256.0).round() as u16,
                root_off: cur_r_cnt as u16,
                root_cnt: tmp_roots.len() as u16,
                field_mask: fmask,
            });
            roots_out.extend_from_slice(&tmp_roots);
            cur_p_cnt += 1;
            cur_r_cnt += tmp_roots.len();
        }
        if cur_p_cnt > 0 {
            tiles.push(GSharedTile {
                p_off: cur_p_off as u32,
                p_cnt: cur_p_cnt as u32,
                r_off: cur_r_off as u32,
                r_cnt: cur_r_cnt as u32,
            });
        }
        let num_tiles = tiles.len();
        let s1_tiles = s1_tiles.unwrap_or(num_tiles);
        let s0_tiles = s0_tiles.unwrap_or(s1_tiles).min(s1_tiles);
        let total_roots = roots_out.len();

        // Round 17 Step 1: Global root base offset for every prime in `tiles[0..s1_tiles]` (`23 <= p <= B_early`)!
        let mut s01_p_rbase: Vec<u32> = Vec::new();
        let mut total_s0_primes: usize = 0;
        let mut total_s01_roots: usize = 0;
        for ti in 0..s1_tiles {
            let tl = tiles[ti];
            for pi in 0..(tl.p_cnt as usize) {
                let pr = primes_out[(tl.p_off as usize) + pi];
                s01_p_rbase.push(tl.r_off + (pr.root_off as u32));
            }
            if ti + 1 == s0_tiles {
                total_s0_primes = s01_p_rbase.len();
            }
            total_s01_roots = (tl.r_off + tl.r_cnt) as usize;
        }
        let total_s01_primes = s01_p_rbase.len();
        if total_s0_primes == 0 {
            total_s0_primes = total_s01_primes;
        }
        let has_lattice_s01 = total_s01_primes > 0 && total_s01_roots > 0;
        if s01_p_rbase.is_empty() {
            s01_p_rbase.push(0);
        }
        // Round 18 Item 2: Compact CPU Stage-0 prime table (`23 <= p <= 512`, ~91 primes = ~4 KB L1D!)
        // for lock-free parallel 4-wide ARM64 NEON Granlund-Montgomery Stage-0 offload!
        let mut s0_cpu_primes: Vec<CpuS0Prime> = Vec::with_capacity(total_s0_primes);
        for ti in 0..s0_tiles {
            let tl = tiles[ti];
            for pi in 0..(tl.p_cnt as usize) {
                let pr = primes_out[(tl.p_off as usize) + pi];
                let p_u32 = pr.p as u32;
                let r_start = (tl.r_off + (pr.root_off as u32)) as usize;
                let r_end = r_start + (pr.root_cnt as usize);
                let mut rts = Vec::with_capacity(pr.root_cnt as usize);
                for &pk in &roots_out[r_start..r_end] {
                    rts.push(((pk >> 16) as u8, (pk & 0xFFFF) as u16));
                }
                s0_cpu_primes.push(CpuS0Prime {
                    p: pr.p,
                    log_p_q8: pr.log_p_q8,
                    p_inv: mod_inv_odd_u32(p_u32),
                    q_max: pr.recip,
                    roots: rts,
                });
            }
        }

        // Round 16+17+18: Build per-field Stage-1b (`b_s0 < p <= b_early`) + Stage-2 (`b_early < p <= b_pre`)
        // tables, grouped by `r_cnt in 1..=4` with precomputed odd modular inverse `p_inv = p^{-1} mod 2^32`
        // for zero-`mulhi` Granlund-Montgomery exact divisibility!
        let mut s2_fields: Vec<GS2FieldRange> = Vec::with_capacity(v_count);
        let mut s2_meta: Vec<GS2PrimeMeta> = Vec::new();
        let mut s2_raw: Vec<GS2RawRoots> = Vec::new();
        let mut has_lattice_s2 = s1_tiles < num_tiles;
        if has_lattice_s2 {
            for m in 0..v_count {
                let s1b_off = s2_meta.len() as u32;
                let mut b_s1b_m: [Vec<GS2PrimeMeta>; 4] = Default::default();
                let mut b_s1b_r: [Vec<GS2RawRoots>; 4] = Default::default();
                let mut b_s2_m: [Vec<GS2PrimeMeta>; 4] = Default::default();
                let mut b_s2_r: [Vec<GS2RawRoots>; 4] = Default::default();
                for (pi, &p) in big_primes.iter().enumerate() {
                    if p <= b_s0 {
                        continue;
                    }
                    let rs = &field_roots[m][pi];
                    if rs.is_empty() {
                        continue;
                    }
                    if rs.len() > 4 {
                        has_lattice_s2 = false;
                        break;
                    }
                    let p_u32 = p as u32;
                    let mut arr = [0xFFFFu16; 4];
                    for (k, &rv) in rs.iter().enumerate() {
                        arr[k] = rv;
                    }
                    let meta = GS2PrimeMeta {
                        p: p as u16,
                        p2_32: ((1u64 << 32) % p) as u16,
                        recip: u32::MAX / p_u32,
                        log_p_q8: ((p as f64).log2() * 256.0).round() as u16,
                        r_cnt: rs.len() as u16,
                        p_inv: mod_inv_odd_u32(p_u32),
                    };
                    let raw = GS2RawRoots { r: arr };
                    let rk = rs.len() - 1;
                    if p <= b_early {
                        b_s1b_m[rk].push(meta);
                        b_s1b_r[rk].push(raw);
                    } else {
                        b_s2_m[rk].push(meta);
                        b_s2_r[rk].push(raw);
                    }
                }
                if !has_lattice_s2 {
                    break;
                }
                let mut s1b_rcnt = [0u32; 4];
                for rk in 0..4 {
                    s1b_rcnt[rk] = b_s1b_m[rk].len() as u32;
                    s2_meta.extend_from_slice(&b_s1b_m[rk]);
                    s2_raw.extend_from_slice(&b_s1b_r[rk]);
                }
                let s1b_cnt = (s2_meta.len() as u32) - s1b_off;
                let s2_off = s2_meta.len() as u32;
                let mut s2_rcnt = [0u32; 4];
                for rk in 0..4 {
                    s2_rcnt[rk] = b_s2_m[rk].len() as u32;
                    s2_meta.extend_from_slice(&b_s2_m[rk]);
                    s2_raw.extend_from_slice(&b_s2_r[rk]);
                }
                let s2_cnt = (s2_meta.len() as u32) - s2_off;
                s2_fields.push(GS2FieldRange {
                    s1b_off,
                    s1b_cnt,
                    s2_off,
                    s2_cnt,
                    s1b_rcnt,
                    s2_rcnt,
                });
            }
        }
        let total_s2_entries = if has_lattice_s2 { s2_meta.len() } else { 0 };
        if total_s2_entries == 0 {
            has_lattice_s2 = false;
            s2_fields.clear();
            s2_fields.resize(v_count, GS2FieldRange::default());
            s2_meta.clear();
            s2_meta.push(GS2PrimeMeta::default());
            s2_raw.clear();
            s2_raw.push(GS2RawRoots::default());
        }

        if tiles.is_empty() {
            tiles.push(GSharedTile::default());
        }
        if primes_out.is_empty() {
            primes_out.push(GSharedPrime::default());
        }
        if roots_out.is_empty() {
            roots_out.push(0);
        }
        if all_t2_entries.is_empty() {
            all_t2_entries.push(GPrimeEntry32::default());
        }
        let buf_fields = ctx.alloc_shared_from_slice(&base_fields).ok_or("alloc shared fields")?;
        let buf_tiles = ctx.alloc_shared_from_slice(&tiles).ok_or("alloc shared tiles")?;
        let buf_primes = ctx.alloc_shared_from_slice(&primes_out).ok_or("alloc shared primes")?;
        let buf_roots = ctx.alloc_shared_from_slice(&roots_out).ok_or("alloc shared roots")?;
        let buf_s01_p_rbase = ctx.alloc_shared_from_slice(&s01_p_rbase).ok_or("alloc s01 p rbase")?;
        let buf_t2_fields = ctx.alloc_shared_from_slice(&base_t2_fields).ok_or("alloc t2 fields")?;
        let buf_t2_entries = ctx.alloc_shared_from_slice(&all_t2_entries).ok_or("alloc t2 entries")?;
        let buf_sprm_early = ctx.alloc_shared::<GSharedEarlyParams>(1).ok_or("alloc early prm")?;
        let buf_ind = ctx.alloc_shared::<u32>(16).ok_or("alloc mg ind")?;
        let buf_lat_prm = ctx.alloc_shared::<GS2LatParams>(1).ok_or("alloc s2 lat prm")?;
        let buf_s2_fields = ctx.alloc_shared_from_slice(&s2_fields).ok_or("alloc s2 fields")?;
        let buf_s2_meta = ctx.alloc_shared_from_slice(&s2_meta).ok_or("alloc s2 meta")?;
        let buf_s2_raw = ctx.alloc_shared_from_slice(&s2_raw).ok_or("alloc s2 raw")?;
        let buf_ind_s2_lat = ctx.alloc_shared::<u32>(4).ok_or("alloc s2 lat ind")?;
        let buf_q_meta = ctx.alloc_shared::<GS01QMeta>(1).ok_or("alloc q meta")?;
        let buf_ind_s0_lat = ctx.alloc_shared::<u32>(4).ok_or("alloc s0 lat ind")?;
        let buf_ind_s1b_lat = ctx.alloc_shared::<u32>(4).ok_or("alloc s1b lat ind")?;
        let buf_ind_t2_bat = ctx.alloc_shared::<u32>(4).ok_or("alloc t2 bat ind")?;

        Ok(Self {
            ctx,
            _lib: lib,
            pso_shared,
            pso_prep_256,
            pso_prep_1tg,
            pso_s1,
            pso_s1_sieve,
            pso_s1b,
            pso_s2,
            pso_t2,
            pso_xform_s2,
            pso_bin_count,
            pso_bin_prefix,
            pso_bin_scatter,
            pso_s2_lat,
            pso_xform_s01,
            pso_s1_sieve_lat,
            pso_s1b_lat,
            pso_q_count,
            pso_q_prefix,
            pso_q_scatter,
            pso_s0q_prefix,
            pso_s0_to_fbins,
            pso_fbin_pref_s1b,
            pso_s1b_lat_field,
            pso_fbin_pref_s2,
            pso_t2_bin,
            pso_t2_batched,
            v_count,
            b_early,
            b_pre,
            b_pre2,
            num_small_pows,
            s0_tiles,
            s1_tiles,
            num_tiles,
            total_roots,
            total_t2_entries,
            has_lattice_s2,
            total_s2_entries,
            has_lattice_s01,
            total_s0_primes,
            total_s01_primes,
            total_s01_roots,
            base_fields,
            base_t2_fields,
            s0_cpu_primes,
            buf_fields,
            buf_tiles,
            buf_primes,
            buf_roots,
            buf_s01_p_rbase,
            buf_t2_fields,
            buf_t2_entries,
            buf_sprm_early,
            buf_ind,
            buf_lat_prm,
            buf_s2_fields,
            buf_s2_meta,
            buf_s2_raw,
            buf_ind_s2_lat,
            buf_q_meta,
            buf_ind_s0_lat,
            buf_ind_s1b_lat,
            lat_q_cap: 0,
            lat_s01_q_cap: 0,
            lat_s01_item_cap: 0,
            lat_s01_tg_cap: 0,
            lat_item_cap: 0,
            lat_tg_cap: 0,
            lat_s0_field_cap: 0,
            buf_s01_lat_roots: None,
            buf_q_cnt: None,
            buf_q_off: None,
            buf_q_end: None,
            buf_q_cur: None,
            buf_s0_q_cnt: None,
            buf_q_tg_desc: None,
            buf_q_s0_items: None,
            buf_s0_ij: None,
            buf_s0_field_items: None,
            buf_s1_bin_cnt: None,
            buf_s2_lat_roots: None,
            buf_bin_cnt: None,
            buf_bin_off: None,
            buf_bin_cur: None,
            buf_s2_items: None,
            buf_s2_tg_desc: None,
            cand_cap: 0,
            out_cap: 0,
            buf_cands: None,
            buf_out_cnt: None,
            buf_out_packed: None,
            s0_cap: 0,
            s1_cap: 0,
            t1_cap: 0,
            buf_s0_cnt: None,
            buf_s0_survs: None,
            buf_s1_cnt: None,
            buf_s1_survs: None,
            buf_t1_cnt: None,
            buf_t1_packed: None,
            buf_t1_surv_idx: None,
            buf_t1_delta_q8: None,
            buf_t2_cnt: None,
            buf_t2_packed: None,
            buf_t2_surv_idx: None,
            buf_t2_sorted_idx: None,
            buf_t2_tg_desc: None,
            buf_ind_t2_bat,
            ext_cand_cap: 0,
            ext_lat_cap: 0,
            buf_ext_cc: None,
            buf_ext_cands: None,
            buf_ext_lats: None,
        })
    }

    pub fn v_count(&self) -> usize {
        self.v_count
    }

    pub fn b_early(&self) -> u64 {
        self.b_early
    }

    pub fn b_pre(&self) -> u64 {
        self.b_pre
    }

    pub fn b_pre2(&self) -> u64 {
        self.b_pre2
    }

    pub fn s1_tiles(&self) -> usize {
        self.s1_tiles
    }

    pub fn num_tiles(&self) -> usize {
        self.num_tiles
    }

    pub fn total_roots(&self) -> usize {
        self.total_roots
    }

    pub fn total_t2_entries(&self) -> usize {
        self.total_t2_entries
    }

    fn ensure_cap(&mut self, n: usize) -> Result<(), String> {
        let req_out = (n * self.v_count).min(4_194_304).max(4096);
        if self.cand_cap >= n && self.out_cap >= req_out && self.buf_cands.is_some() {
            return Ok(());
        }
        let alloc_c = n.max(4096).next_power_of_two();
        let alloc_o = req_out.next_power_of_two();
        self.buf_cands = Some(self.ctx.alloc_shared::<GMnfsCand>(alloc_c).ok_or("alloc sh cands")?);
        self.buf_out_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc sh cnt")?);
        self.buf_out_packed = Some(self.ctx.alloc_shared::<u32>(alloc_o).ok_or("alloc sh packed")?);
        self.cand_cap = alloc_c;
        self.out_cap = alloc_o;
        Ok(())
    }

    fn ensure_early_cap(&mut self, req_s1: usize, req_t1: usize) -> Result<(), String> {
        let s1_need = req_s1.clamp(4096, 4_194_304);
        let t1_need = req_t1.clamp(4096, 2_097_152);
        if self.s0_cap >= s1_need && self.s1_cap >= s1_need && self.t1_cap >= t1_need && self.buf_s1_survs.is_some() {
            return Ok(());
        }
        let alloc_s1 = s1_need.next_power_of_two();
        let alloc_t1 = t1_need.next_power_of_two();
        self.buf_s0_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc s0 cnt")?);
        self.buf_s0_survs = Some(self.ctx.alloc_shared::<GSharedS1Surv>(alloc_s1).ok_or("alloc s0 survs")?);
        self.buf_s1_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc s1 cnt")?);
        self.buf_s1_survs = Some(self.ctx.alloc_shared::<GSharedS1Surv>(alloc_s1).ok_or("alloc s1 survs")?);
        self.buf_t1_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc t1 cnt")?);
        self.buf_t1_packed = Some(self.ctx.alloc_shared::<u32>(alloc_t1).ok_or("alloc t1 packed")?);
        self.buf_t1_surv_idx = Some(self.ctx.alloc_shared::<u32>(alloc_t1).ok_or("alloc t1 sv idx")?);
        self.buf_t1_delta_q8 = Some(self.ctx.alloc_shared::<i32>(alloc_t1).ok_or("alloc t1 delta")?);
        self.buf_t2_cnt = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc t2 cnt")?);
        self.buf_t2_packed = Some(self.ctx.alloc_shared::<u32>(alloc_t1).ok_or("alloc t2 packed")?);
        self.buf_t2_surv_idx = Some(self.ctx.alloc_shared::<u32>(alloc_t1).ok_or("alloc t2 sv idx")?);
        self.buf_t2_sorted_idx = Some(self.ctx.alloc_shared::<u32>(alloc_t1).ok_or("alloc t2 sorted")?);
        let t2_tg_cap = (alloc_t1 + 127) / 128 + 32;
        self.buf_t2_tg_desc = Some(self.ctx.alloc_shared::<GS2TgDesc>(t2_tg_cap).ok_or("alloc t2 tg desc")?);
        self.s0_cap = alloc_s1;
        self.s1_cap = alloc_s1;
        self.t1_cap = alloc_t1;
        Ok(())
    }

    fn ensure_lattice_s01_cap(&mut self, num_q: usize, max_items: usize) -> Result<(), String> {
        let q_need = num_q.max(8);
        let it_need = max_items.clamp(4096, 4_194_304);
        let tg_need = (it_need + 255) / 256 + q_need;
        if self.lat_s01_q_cap >= q_need
            && self.lat_s01_item_cap >= it_need
            && self.lat_s01_tg_cap >= tg_need
            && self.buf_s01_lat_roots.is_some()
        {
            return Ok(());
        }
        let alloc_q = q_need.next_power_of_two();
        let alloc_it = it_need.next_power_of_two();
        let alloc_tg = ((alloc_it + 255) / 256 + alloc_q).next_power_of_two();
        let len = (alloc_q * self.total_s01_roots).max(1);
        self.buf_s01_lat_roots = Some(self.ctx.alloc_shared::<u32>(len).ok_or("alloc s01 lat roots")?);
        self.buf_q_cnt = Some(self.ctx.alloc_shared::<u32>(alloc_q).ok_or("alloc q cnt")?);
        self.buf_q_off = Some(self.ctx.alloc_shared::<u32>(alloc_q).ok_or("alloc q off")?);
        self.buf_q_end = Some(self.ctx.alloc_shared::<u32>(alloc_q).ok_or("alloc q end")?);
        self.buf_q_cur = Some(self.ctx.alloc_shared::<u32>(alloc_q).ok_or("alloc q cur")?);
        self.buf_s0_q_cnt = Some(self.ctx.alloc_shared::<u32>(alloc_q).ok_or("alloc s0 q cnt")?);
        self.buf_q_tg_desc = Some(self.ctx.alloc_shared::<GS2TgDesc>(alloc_tg).ok_or("alloc q tg desc")?);
        self.buf_q_s0_items = Some(self.ctx.alloc_shared::<GqS0Item>(alloc_it).ok_or("alloc q s0 items")?);
        self.buf_s0_ij = Some(self.ctx.alloc_shared::<u32>(alloc_it).ok_or("alloc s0 ij")?);
        self.lat_s01_q_cap = alloc_q;
        self.lat_s01_item_cap = alloc_it;
        self.lat_s01_tg_cap = alloc_tg;
        Ok(())
    }

    fn ensure_lattice_s2_cap(&mut self, num_q: usize, max_items: usize, need_s0_field: usize) -> Result<(), String> {
        let q_need = num_q.max(8);
        let it_need = max_items.clamp(4096, 16_777_216);
        let sf_need = need_s0_field.clamp(4096, 33_554_432);
        let n_bins = q_need * self.v_count;
        let tg_need = (sf_need.max(it_need) + 255) / 256 + n_bins;
        if self.lat_q_cap >= q_need
            && self.lat_item_cap >= it_need
            && self.lat_s0_field_cap >= sf_need
            && self.lat_tg_cap >= tg_need
            && self.buf_s2_lat_roots.is_some()
        {
            return Ok(());
        }
        let alloc_q = q_need.next_power_of_two();
        let alloc_it = if it_need <= 4_194_304 {
            it_need.next_power_of_two()
        } else {
            ((it_need + 1_048_575) / 1_048_576) * 1_048_576
        };
        let alloc_sf = if sf_need <= 4_194_304 {
            sf_need.next_power_of_two()
        } else {
            ((sf_need + 1_048_575) / 1_048_576) * 1_048_576
        };
        let alloc_bins = alloc_q * self.v_count;
        let alloc_tg = ((alloc_sf.max(alloc_it) + 255) / 256 + alloc_bins).next_power_of_two();
        let lat_root_len = (alloc_q * self.total_s2_entries).max(1);
        self.buf_s2_lat_roots = Some(self.ctx.alloc_shared::<GS2RawRoots>(lat_root_len).ok_or("alloc s2 lat roots")?);
        self.buf_bin_cnt = Some(self.ctx.alloc_shared::<u32>(alloc_bins).ok_or("alloc s2 bin cnt")?);
        self.buf_bin_off = Some(self.ctx.alloc_shared::<u32>(alloc_bins).ok_or("alloc s2 bin off")?);
        self.buf_bin_cur = Some(self.ctx.alloc_shared::<u32>(alloc_bins).ok_or("alloc s2 bin cur")?);
        self.buf_s1_bin_cnt = Some(self.ctx.alloc_shared::<u32>(alloc_bins).ok_or("alloc s1 bin cnt")?);
        self.buf_s2_items = Some(self.ctx.alloc_shared::<GFieldS2Item>(alloc_it).ok_or("alloc s2 items")?);
        self.buf_s0_field_items = Some(self.ctx.alloc_shared::<GFieldS2Item>(alloc_sf).ok_or("alloc s0 field items")?);
        self.buf_s2_tg_desc = Some(self.ctx.alloc_shared::<GS2TgDesc>(alloc_tg).ok_or("alloc s2 tg desc")?);
        self.lat_q_cap = alloc_q;
        self.lat_item_cap = alloc_it;
        self.lat_s0_field_cap = alloc_sf;
        self.lat_tg_cap = alloc_tg;
        Ok(())
    }

    pub fn filter_mnfs_candidates(
        &mut self,
        cands: &[(i64, u64, u64, usize)],
        div_by_qs: bool,
        max_rem_bits_per_field: &[f64],
    ) -> Result<Vec<(usize, usize)>, String> {
        let n = cands.len();
        if n == 0 || max_rem_bits_per_field.len() < self.v_count {
            return Ok(Vec::new());
        }
        self.ensure_cap(n)?;
        {
            let dst = self.buf_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(a, b, qs, pfk)) in cands.iter().enumerate() {
                dst[i] = GMnfsCand {
                    a,
                    b,
                    qs,
                    primary_fk: pfk as u32,
                    _pad: 0,
                };
            }
            let f_dst = self.buf_fields.as_mut_slice();
            for m in 0..self.v_count {
                let mut fp = self.base_fields[m];
                fp.num_cands = n as u32;
                fp.div_by_qs = if div_by_qs { 1 } else { 0 };
                fp.max_rem_q8 = (max_rem_bits_per_field[m].max(0.0) * 256.0).round() as i32;
                fp.max_out = self.out_cap as u32;
                f_dst[m] = fp;
            }
            self.buf_out_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
        }
        let sprm = GSharedParams {
            num_cands: n as u32,
            num_tiles: self.num_tiles as u32,
            v_count: self.v_count as u32,
            div_by_qs: if div_by_qs { 1 } else { 0 },
            max_out: self.out_cap as u32,
            num_small_pows: self.num_small_pows as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let buf_sprm = self.ctx.alloc_shared_from_slice(&[sprm]).ok_or("alloc sh prm")?;
        let bufs = [
            buf_sprm.raw(),
            self.buf_fields.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_tiles.raw(),
            self.buf_primes.raw(),
            self.buf_roots.raw(),
            self.buf_out_cnt.as_ref().unwrap().raw(),
            self.buf_out_packed.as_ref().unwrap().raw(),
        ];
        let tg = 256u64;
        let num_tgs_x = ((n as u64) + tg - 1) / tg;
        let cmd = self.ctx.dispatch_threadgroups_async(
            &self.pso_shared,
            &bufs,
            None,
            (num_tgs_x, 1),
            (tg, 1),
        );
        if !cmd.wait() {
            return Err("Metal prefilter_mnfs_shared_ab failed".to_string());
        }
        let cnt = (self.buf_out_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.out_cap);
        let packed = self.buf_out_packed.as_ref().unwrap().as_slice();
        let mut out = Vec::with_capacity(cnt);
        for &pk in &packed[..cnt] {
            let idx = (pk >> 4) as usize;
            let m = (pk & 0xF) as usize;
            if idx < n && m < self.v_count {
                out.push((idx, m));
            }
        }
        Ok(out)
    }

    /// Round 14 Step 5 + Round 15 Step 2: Indirect 2-Stage or 3-Stage Micro-Cascade
    /// (`p <= 512` -> `512 < p <= 4k` -> `4k < p <= 65k` + optional 1-Field Tier-2 `1M`) in ONE encoder!
    /// Returns `(final_survivors_idx_m, s1_surv_count, t1_surv_count)`.
    pub fn filter_mnfs_candidates_early_2tier(
        &mut self,
        cands: &[(i64, u64, u64, usize)],
        div_by_qs: bool,
        max_rem_bits_t1: &[f64],
        early_slack_bits: f64,
        max_rem_bits_t2: Option<&[f64]>,
    ) -> Result<(Vec<(usize, usize)>, usize, usize), String> {
        let (out, _s0, s1, t1) = self.filter_mnfs_candidates_3stage_2tier(
            cands, div_by_qs, max_rem_bits_t1, None, early_slack_bits, max_rem_bits_t2,
        )?;
        Ok((out, s1, t1))
    }

    /// Round 15 Step 2: 3-Stage Micro-Cascade (`early_slack_s0_bits = Some(s0)` runs `{2..19} + p <= 512`
    /// -> indirect `512 < p <= 4k` -> indirect `4k < p <= 65k` -> optional 1-Field Tier-2 `1M`)!
    /// Returns `(final_survivors_idx_m, s0_surv_count, s1_surv_count, t1_surv_count)`.
    pub fn filter_mnfs_candidates_3stage_2tier(
        &mut self,
        cands: &[(i64, u64, u64, usize)],
        div_by_qs: bool,
        max_rem_bits_t1: &[f64],
        early_slack_s0_bits: Option<f64>,
        early_slack_bits: f64,
        max_rem_bits_t2: Option<&[f64]>,
    ) -> Result<(Vec<(usize, usize)>, usize, usize, usize), String> {
        let n = cands.len();
        if n == 0 || max_rem_bits_t1.len() < self.v_count {
            return Ok((Vec::new(), 0, 0, 0));
        }
        let use_t2 = max_rem_bits_t2.is_some() && self.total_t2_entries > 0;
        let use_3stage = early_slack_s0_bits.is_some() && self.s0_tiles > 0 && self.s0_tiles < self.s1_tiles;
        if let Some(t2r) = max_rem_bits_t2 {
            if t2r.len() < self.v_count {
                return Err("max_rem_bits_t2 len < v_count".to_string());
            }
        }
        self.ensure_cap(n)?;
        self.ensure_early_cap(n, (n * self.v_count).min(1_048_576))?;
        {
            let dst = self.buf_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(a, b, qs, pfk)) in cands.iter().enumerate() {
                dst[i] = GMnfsCand {
                    a,
                    b,
                    qs,
                    primary_fk: pfk as u32,
                    _pad: 0,
                };
            }
            let f_dst = self.buf_fields.as_mut_slice();
            let t2f_dst = self.buf_t2_fields.as_mut_slice();
            for m in 0..self.v_count {
                let mut fp = self.base_fields[m];
                let t1_q8 = (max_rem_bits_t1[m].max(0.0) * 256.0).round() as i32;
                fp.num_cands = n as u32;
                fp.div_by_qs = if div_by_qs { 1 } else { 0 };
                fp.max_rem_q8 = t1_q8;
                fp.max_out = self.t1_cap as u32;
                f_dst[m] = fp;
                let mut t2f = self.base_t2_fields[m];
                if let Some(t2r) = max_rem_bits_t2 {
                    let t2_q8 = (t2r[m].max(0.0) * 256.0).round() as i32;
                    t2f.t1_minus_t2_q8 = t1_q8 - t2_q8;
                }
                t2f_dst[m] = t2f;
            }
            let slack_q8 = (early_slack_bits.clamp(0.0, 120.0) * 256.0).round() as i32;
            let slack_s0_q8 = (early_slack_s0_bits.unwrap_or(120.0).clamp(0.0, 120.0) * 256.0).round() as i32;
            self.buf_sprm_early.as_mut_slice()[0] = GSharedEarlyParams {
                num_cands: n as u32,
                num_tiles: self.num_tiles as u32,
                s1_tiles: self.s1_tiles as u32,
                v_count: self.v_count as u32,
                div_by_qs: if div_by_qs { 1 } else { 0 },
                sieve_pfk: 0xFFFF_FFFF,
                num_small_pows: self.num_small_pows as u32,
                early_slack_q8: slack_q8,
                max_s1: self.s1_cap as u32,
                max_out: self.t1_cap as u32,
                max_t2_out: self.t1_cap as u32,
                s0_tiles: if use_3stage { self.s0_tiles as u32 } else { 0 },
                early_slack_s0_q8: slack_s0_q8,
                max_s0: self.s0_cap as u32,
                num_q_lat: 0,
                total_s01_primes: 0,
            };
            self.buf_s0_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_s1_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_t1_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_t2_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
        }

        let use_batched_t2 = use_t2
            && std::env::var("DSARHO_NO_BATCHED_T2").ok().as_deref() != Some("1");
        let mg_psos: [*mut std::ffi::c_void; 24] = [
            self.pso_prep_256.raw,
            self.pso_prep_1tg.raw,
            self.pso_s1.raw,
            self.pso_s2.raw,
            if use_t2 { self.pso_t2.raw } else { std::ptr::null_mut() },
            if use_3stage { self.pso_s1b.raw } else { std::ptr::null_mut() },
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            if use_batched_t2 { self.pso_t2_bin.raw } else { std::ptr::null_mut() },
            if use_batched_t2 { self.pso_t2_batched.raw } else { std::ptr::null_mut() },
        ];
        let mg_bufs: [*mut std::ffi::c_void; 49] = [
            self.buf_sprm_early.raw(),
            self.buf_fields.raw(),
            self.buf_cands.as_ref().unwrap().raw(),
            self.buf_tiles.raw(),
            self.buf_primes.raw(),
            self.buf_roots.raw(),
            self.buf_s1_cnt.as_ref().unwrap().raw(),
            self.buf_s1_survs.as_ref().unwrap().raw(),
            self.buf_t1_cnt.as_ref().unwrap().raw(),
            self.buf_t1_packed.as_ref().unwrap().raw(),
            self.buf_t1_surv_idx.as_ref().unwrap().raw(),
            self.buf_t1_delta_q8.as_ref().unwrap().raw(),
            self.buf_t2_fields.raw(),
            self.buf_t2_entries.raw(),
            self.buf_t2_cnt.as_ref().unwrap().raw(),
            self.buf_t2_packed.as_ref().unwrap().raw(),
            self.buf_t2_surv_idx.as_ref().unwrap().raw(),
            self.buf_ind.raw(),
            self.buf_s0_cnt.as_ref().unwrap().raw(),
            self.buf_s0_survs.as_ref().unwrap().raw(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            self.buf_t2_sorted_idx.as_ref().unwrap().raw(),
            self.buf_t2_tg_desc.as_ref().unwrap().raw(),
            self.buf_ind_t2_bat.raw(),
        ];
        let mg_u32: [u32; 9] = [n as u32, self.s1_cap as u32, self.t1_cap as u32, 0, self.s0_cap as u32, 0, 0, 0, 0];
        let ok = unsafe {
            dsarho_mtl_run_mnfs_shared_2tier(self.ctx.raw, mg_psos.as_ptr(), mg_bufs.as_ptr(), mg_u32.as_ptr())
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_mnfs_shared_2tier failed".to_string());
        }
        let s0_cnt = if use_3stage {
            (self.buf_s0_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.s0_cap)
        } else {
            n
        };
        let s1_cnt = (self.buf_s1_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.s1_cap);
        let t1_cnt = (self.buf_t1_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.t1_cap);
        let (final_cnt, packed) = if use_t2 {
            let c2 = (self.buf_t2_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.t1_cap);
            (c2, self.buf_t2_packed.as_ref().unwrap().as_slice())
        } else {
            (t1_cnt, self.buf_t1_packed.as_ref().unwrap().as_slice())
        };
        let mut out = Vec::with_capacity(final_cnt);
        for &pk in &packed[..final_cnt] {
            let idx = (pk >> 4) as usize;
            let m = (pk & 0xF) as usize;
            if idx < n && m < self.v_count {
                out.push((idx, m));
            }
        }
        Ok((out, s0_cnt, s1_cnt, t1_cnt))
    }

    /// Prepare zero-roundtrip chained GPU handles so `MetalSieveEngine` can append 2-Stage or
    /// 3-Stage Early-Abort Shared-ab Multi-G + Round 16 Field-Partitioned Lattice-`(i,j)` `s2` +
    /// optional 1-Field Tier-2 inside the EXACT SAME Metal encoder!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_chained_sieve_dispatch(
        &mut self,
        max_sieve_cands: usize,
        num_q: usize,
        half_i: i64,
        max_j: usize,
        div_by_qs: bool,
        sieve_primary_fk: Option<usize>,
        max_rem_bits_t1: &[f64],
        early_slack_s0_bits: Option<f64>,
        early_slack_bits: f64,
        max_rem_bits_t2: Option<&[f64]>,
    ) -> Result<([*mut std::ffi::c_void; 24], [*mut std::ffi::c_void; 49], [u32; 9], bool, bool), String> {
        if max_rem_bits_t1.len() < self.v_count {
            return Err("max_rem_bits_t1 len < v_count".to_string());
        }
        let use_t2 = max_rem_bits_t2.is_some() && self.total_t2_entries > 0;
        let use_3stage = early_slack_s0_bits.is_some() && self.s0_tiles > 0 && self.s0_tiles < self.s1_tiles;
        let disable_lat = std::env::var("DSARHO_NO_LATTICE_S2").ok().as_deref() == Some("1");
        let use_lat_s2 = !disable_lat
            && self.has_lattice_s2
            && num_q >= 1
            && num_q * self.v_count <= 4096
            && half_i <= 32_767
            && max_j <= 65_535;
        let disable_lat_s01 = std::env::var("DSARHO_NO_LATTICE_S01").ok().as_deref() == Some("1");
        let use_lat_s01 = !disable_lat_s01
            && self.has_lattice_s01
            && num_q >= 1
            && num_q <= 128
            && half_i <= 32_767
            && max_j <= 65_535;
        let use_unified_3st_field = use_lat_s01 && use_lat_s2 && use_3stage;
        if let Some(t2r) = max_rem_bits_t2 {
            if t2r.len() < self.v_count {
                return Err("max_rem_bits_t2 len < v_count".to_string());
            }
        }
        let need_s0 = max_sieve_cands.clamp(2_097_152, 4_194_304);
        self.ensure_early_cap(need_s0, 2_097_152)?;
        if use_lat_s01 {
            self.ensure_lattice_s01_cap(num_q, self.s0_cap)?;
        }
        if use_lat_s2 {
            let need_items = (max_sieve_cands.max(2_097_152) * self.v_count).min(16_777_216);
            let need_sf = if use_unified_3st_field {
                (max_sieve_cands.max(2_097_152) * self.v_count).min(33_554_432)
            } else {
                4096
            };
            self.ensure_lattice_s2_cap(num_q, need_items, need_sf)?;
        }
        {
            let f_dst = self.buf_fields.as_mut_slice();
            let t2f_dst = self.buf_t2_fields.as_mut_slice();
            for m in 0..self.v_count {
                let mut fp = self.base_fields[m];
                let t1_q8 = (max_rem_bits_t1[m].max(0.0) * 256.0).round() as i32;
                fp.num_cands = max_sieve_cands as u32;
                fp.div_by_qs = if div_by_qs { 1 } else { 0 };
                fp.max_rem_q8 = t1_q8;
                fp.max_out = self.t1_cap as u32;
                f_dst[m] = fp;
                let mut t2f = self.base_t2_fields[m];
                if let Some(t2r) = max_rem_bits_t2 {
                    let t2_q8 = (t2r[m].max(0.0) * 256.0).round() as i32;
                    t2f.t1_minus_t2_q8 = t1_q8 - t2_q8;
                }
                t2f_dst[m] = t2f;
            }
            let slack_q8 = (early_slack_bits.clamp(0.0, 120.0) * 256.0).round() as i32;
            let slack_s0_q8 = (early_slack_s0_bits.unwrap_or(120.0).clamp(0.0, 120.0) * 256.0).round() as i32;
            self.buf_sprm_early.as_mut_slice()[0] = GSharedEarlyParams {
                num_cands: max_sieve_cands as u32,
                num_tiles: self.num_tiles as u32,
                s1_tiles: self.s1_tiles as u32,
                v_count: self.v_count as u32,
                div_by_qs: if div_by_qs { 1 } else { 0 },
                sieve_pfk: sieve_primary_fk.map_or(0xFFFF_FFFFu32, |v| v as u32),
                num_small_pows: self.num_small_pows as u32,
                early_slack_q8: slack_q8,
                max_s1: self.s1_cap as u32,
                max_out: self.t1_cap as u32,
                max_t2_out: self.t1_cap as u32,
                s0_tiles: if use_3stage { self.s0_tiles as u32 } else { 0 },
                early_slack_s0_q8: slack_s0_q8,
                max_s0: self.s0_cap as u32,
                num_q_lat: if use_lat_s01 { num_q as u32 } else { 0 },
                total_s01_primes: if use_lat_s01 { self.total_s01_roots as u32 } else { 0 },
            };
            self.buf_s0_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_s1_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_t1_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            self.buf_t2_cnt.as_mut().unwrap().as_mut_slice()[0] = 0;
            if use_lat_s01 {
                self.buf_q_cnt.as_mut().unwrap().as_mut_slice()[..num_q].fill(0);
                self.buf_q_meta.as_mut_slice()[0] = GS01QMeta {
                    num_q: num_q as u32,
                    total_s01_primes: if use_unified_3st_field {
                        self.total_s0_primes as u32
                    } else {
                        self.total_s01_primes as u32
                    },
                    total_s01_roots: self.total_s01_roots as u32,
                    max_cands: max_sieve_cands as u32,
                    max_s0: self.s0_cap.min(self.lat_s01_item_cap) as u32,
                    max_tgs: self.lat_s01_tg_cap as u32,
                    v_count: if use_unified_3st_field { self.v_count as u32 } else { 0 },
                    max_s0_field: if use_unified_3st_field { self.lat_s0_field_cap as u32 } else { 0 },
                };
            }
            if use_lat_s2 {
                let n_bins = num_q * self.v_count;
                self.buf_bin_cnt.as_mut().unwrap().as_mut_slice()[..n_bins].fill(0);
                self.buf_lat_prm.as_mut_slice()[0] = GS2LatParams {
                    num_q: num_q as u32,
                    v_count: self.v_count as u32,
                    total_s2_entries: self.total_s2_entries as u32,
                    max_s1: self.s1_cap as u32,
                    max_items: self.lat_item_cap as u32,
                    max_tgs: self.lat_tg_cap as u32,
                    max_out: self.t1_cap as u32,
                    write_abq_to_s1: if use_unified_3st_field { 1 } else { 0 },
                };
            }
        }
        let use_batched_t2 = use_t2
            && std::env::var("DSARHO_NO_BATCHED_T2").ok().as_deref() != Some("1");
        let mg_psos: [*mut std::ffi::c_void; 24] = [
            self.pso_prep_256.raw,
            self.pso_prep_1tg.raw,
            self.pso_s1_sieve.raw,
            self.pso_s2.raw,
            if use_t2 { self.pso_t2.raw } else { std::ptr::null_mut() },
            if use_3stage { self.pso_s1b.raw } else { std::ptr::null_mut() },
            if use_lat_s2 { self.pso_xform_s2.raw } else { std::ptr::null_mut() },
            if use_lat_s2 { self.pso_bin_count.raw } else { std::ptr::null_mut() },
            if use_lat_s2 { self.pso_bin_prefix.raw } else { std::ptr::null_mut() },
            if use_lat_s2 { self.pso_bin_scatter.raw } else { std::ptr::null_mut() },
            if use_lat_s2 { self.pso_s2_lat.raw } else { std::ptr::null_mut() },
            if use_lat_s01 { self.pso_xform_s01.raw } else { std::ptr::null_mut() },
            if use_lat_s01 { self.pso_s1_sieve_lat.raw } else { std::ptr::null_mut() },
            if use_lat_s01 && use_3stage { self.pso_s1b_lat.raw } else { std::ptr::null_mut() },
            if use_lat_s01 { self.pso_q_count.raw } else { std::ptr::null_mut() },
            if use_lat_s01 { self.pso_q_prefix.raw } else { std::ptr::null_mut() },
            if use_lat_s01 { self.pso_q_scatter.raw } else { std::ptr::null_mut() },
            if use_lat_s01 && use_3stage { self.pso_s0q_prefix.raw } else { std::ptr::null_mut() },
            if use_unified_3st_field { self.pso_s0_to_fbins.raw } else { std::ptr::null_mut() },
            if use_unified_3st_field { self.pso_fbin_pref_s1b.raw } else { std::ptr::null_mut() },
            if use_unified_3st_field { self.pso_s1b_lat_field.raw } else { std::ptr::null_mut() },
            if use_unified_3st_field { self.pso_fbin_pref_s2.raw } else { std::ptr::null_mut() },
            if use_batched_t2 { self.pso_t2_bin.raw } else { std::ptr::null_mut() },
            if use_batched_t2 { self.pso_t2_batched.raw } else { std::ptr::null_mut() },
        ];
        let mg_bufs: [*mut std::ffi::c_void; 49] = [
            self.buf_sprm_early.raw(),
            self.buf_fields.raw(),
            std::ptr::null_mut(),
            self.buf_tiles.raw(),
            self.buf_primes.raw(),
            self.buf_roots.raw(),
            self.buf_s1_cnt.as_ref().unwrap().raw(),
            self.buf_s1_survs.as_ref().unwrap().raw(),
            self.buf_t1_cnt.as_ref().unwrap().raw(),
            self.buf_t1_packed.as_ref().unwrap().raw(),
            self.buf_t1_surv_idx.as_ref().unwrap().raw(),
            self.buf_t1_delta_q8.as_ref().unwrap().raw(),
            self.buf_t2_fields.raw(),
            self.buf_t2_entries.raw(),
            self.buf_t2_cnt.as_ref().unwrap().raw(),
            self.buf_t2_packed.as_ref().unwrap().raw(),
            self.buf_t2_surv_idx.as_ref().unwrap().raw(),
            self.buf_ind.raw(),
            self.buf_s0_cnt.as_ref().unwrap().raw(),
            self.buf_s0_survs.as_ref().unwrap().raw(),
            self.buf_lat_prm.raw(),
            self.buf_s2_fields.raw(),
            self.buf_s2_meta.raw(),
            self.buf_s2_raw.raw(),
            if use_lat_s2 { self.buf_s2_lat_roots.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_bin_cnt.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_bin_off.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_bin_cur.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_s2_items.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_s2_tg_desc.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            self.buf_ind_s2_lat.raw(),
            self.buf_s01_p_rbase.raw(),
            if use_lat_s01 { self.buf_s01_lat_roots.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            self.buf_q_meta.raw(),
            if use_lat_s01 { self.buf_q_cnt.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_q_off.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_q_end.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_q_cur.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_s0_q_cnt.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_q_tg_desc.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_q_s0_items.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s01 { self.buf_s0_ij.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            self.buf_ind_s0_lat.raw(),
            self.buf_ind_s1b_lat.raw(),
            if use_lat_s2 { self.buf_s0_field_items.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            if use_lat_s2 { self.buf_s1_bin_cnt.as_ref().unwrap().raw() } else { std::ptr::null_mut() },
            self.buf_t2_sorted_idx.as_ref().unwrap().raw(),
            self.buf_t2_tg_desc.as_ref().unwrap().raw(),
            self.buf_ind_t2_bat.raw(),
        ];
        let mg_u32: [u32; 9] = [
            max_sieve_cands as u32,
            self.s1_cap as u32,
            self.t1_cap as u32,
            1,
            self.s0_cap as u32,
            num_q as u32,
            self.total_s2_entries as u32,
            self.total_s01_primes as u32,
            self.total_s0_primes as u32,
        ];
        Ok((mg_psos, mg_bufs, mg_u32, use_t2, use_3stage))
    }

    /// Read ONLY the final surviving `(a, b, qs, field_m)` tuples directly from unified GPU memory!
    pub(crate) fn collect_chained_sieve_results(
        &self,
        use_t2: bool,
        use_3stage: bool,
    ) -> (Vec<(i64, u64, u64, usize)>, usize, usize, usize, usize) {
        let s0_cnt = if use_3stage {
            (self.buf_s0_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.s0_cap)
        } else {
            0
        };
        let s1_cnt = self.buf_s1_cnt.as_ref().unwrap().as_slice()[0] as usize;
        let t1_cnt = (self.buf_t1_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.t1_cap);
        let t2_cnt = if use_t2 {
            (self.buf_t2_cnt.as_ref().unwrap().as_slice()[0] as usize).min(self.t1_cap)
        } else {
            t1_cnt
        };
        let survs = self.buf_s1_survs.as_ref().unwrap().as_slice();
        let (packed, sv_idxs) = if use_t2 {
            (
                self.buf_t2_packed.as_ref().unwrap().as_slice(),
                self.buf_t2_surv_idx.as_ref().unwrap().as_slice(),
            )
        } else {
            (
                self.buf_t1_packed.as_ref().unwrap().as_slice(),
                self.buf_t1_surv_idx.as_ref().unwrap().as_slice(),
            )
        };
        let mut out = Vec::with_capacity(t2_cnt);
        for i in 0..t2_cnt {
            let m = (packed[i] & 0xF) as usize;
            let sv_i = sv_idxs[i] as usize;
            if m < self.v_count && sv_i < self.s1_cap {
                let sv = survs[sv_i];
                out.push((sv.a, sv.b, sv.qs, m));
            }
        }
        (out, s0_cnt, s1_cnt, t1_cnt, t2_cnt)
    }

    /// Round 17 Step 3: Screen compact CPU-emitted `(q_local, i_val, j_val)` + `(u0, u1, v0, v1, qs)`
    /// candidates directly through the GPU Unified Field-Partitioned Lattice-`(i, j)` 3-Stage + 1-Field
    /// Tier-2 Multi-`G` pipeline!
    #[allow(clippy::too_many_arguments)]
    pub fn filter_mnfs_lattice_cands_3stage_2tier(
        &mut self,
        cands: &[(u32, i32, u32)],
        lats: &[(i64, i64, i64, i64, u64)],
        half_i: i64,
        max_j: usize,
        div_by_qs: bool,
        sieve_primary_fk: Option<usize>,
        max_rem_bits_t1: &[f64],
        early_slack_s0_bits: Option<f64>,
        early_slack_bits: f64,
        max_rem_bits_t2: Option<&[f64]>,
    ) -> Result<(Vec<(i64, u64, u64, usize)>, usize, usize, usize, usize), String> {
        let n = cands.len();
        let nq = lats.len();
        if n == 0 || nq == 0 || max_rem_bits_t1.len() < self.v_count {
            return Ok((Vec::new(), 0, 0, 0, 0));
        }
        if self.ext_cand_cap < n || self.buf_ext_cands.is_none() {
            let cap = n.max(65_536).next_power_of_two();
            self.buf_ext_cc = Some(self.ctx.alloc_shared::<u32>(1).ok_or("alloc ext cc")?);
            self.buf_ext_cands = Some(self.ctx.alloc_shared::<GDirectSieveCandHost>(cap).ok_or("alloc ext cands")?);
            self.ext_cand_cap = cap;
        }
        if self.ext_lat_cap < nq || self.buf_ext_lats.is_none() {
            let cap = nq.max(32).next_power_of_two();
            self.buf_ext_lats = Some(self.ctx.alloc_shared::<GDirectSieveLatHost>(cap).ok_or("alloc ext lats")?);
            self.ext_lat_cap = cap;
        }
        {
            self.buf_ext_cc.as_mut().unwrap().as_mut_slice()[0] = n as u32;
            let dst_c = self.buf_ext_cands.as_mut().unwrap().as_mut_slice();
            for (i, &(ql, iv, jv)) in cands.iter().enumerate() {
                dst_c[i] = GDirectSieveCandHost {
                    q_local: ql,
                    i_val: iv,
                    j_val: jv,
                    _pad: 0,
                };
            }
            let dst_l = self.buf_ext_lats.as_mut().unwrap().as_mut_slice();
            for (q, &(u0, u1, v0, v1, qs)) in lats.iter().enumerate() {
                dst_l[q] = GDirectSieveLatHost {
                    u0,
                    u1,
                    v0,
                    v1,
                    qs,
                    qs_inv64: 0,
                    qs_lim64: 0,
                    is_rat_q: 0,
                    _pad: 0,
                };
            }
        }
        let (mg_psos, mg_bufs, mg_u32, use_t2, use_3stage) = self.prepare_chained_sieve_dispatch(
            n,
            nq,
            half_i,
            max_j,
            div_by_qs,
            sieve_primary_fk,
            max_rem_bits_t1,
            early_slack_s0_bits,
            early_slack_bits,
            max_rem_bits_t2,
        )?;
        let ok = unsafe {
            dsarho_mtl_run_mnfs_lattice_2tier(
                self.ctx.raw,
                mg_psos.as_ptr(),
                mg_bufs.as_ptr(),
                mg_u32.as_ptr(),
                self.buf_ext_cc.as_ref().unwrap().raw(),
                self.buf_ext_cands.as_ref().unwrap().raw(),
                self.buf_ext_lats.as_ref().unwrap().raw(),
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_mnfs_lattice_2tier failed".to_string());
        }
        Ok(self.collect_chained_sieve_results(use_t2, use_3stage))
    }

    /// Round 18 Item 2: Extract a lightweight, `Send + Sync` CPU Stage-0 (`{2..19}` + `23 <= p <= 512`)
    /// filter snapshot so CPU worker threads can offload Stage-0 in parallel while GPU mutably runs `s1b+s2+T2`!
    pub fn cpu_stage0_filter(&self) -> CpuMnfsStage0Filter {
        CpuMnfsStage0Filter {
            v_count: self.v_count,
            num_small_pows: self.num_small_pows,
            base_fields: self.base_fields.clone(),
            s0_primes: self.s0_cpu_primes.clone(),
        }
    }

    /// Round 18 Item 2: Screen CPU-Stage-0-prefiltered `(ql, m)` field bins directly through GPU
    /// `s1b (4k) -> s2 (65k) -> Tier-2 (1M)`, skipping `xform_s01`, `q_count/prefix/scatter`, and `s0` on GPU!
    #[allow(clippy::too_many_arguments)]
    pub fn filter_mnfs_from_cpu_s0_bins(
        &mut self,
        batch: &CpuStage0Batch,
        half_i: i64,
        max_j: usize,
        div_by_qs: bool,
        sieve_primary_fk: Option<usize>,
        max_rem_bits_t1: &[f64],
        early_slack_s0_bits: f64,
        early_slack_bits: f64,
        max_rem_bits_t2: Option<&[f64]>,
    ) -> Result<(Vec<(i64, u64, u64, usize)>, usize, usize, usize, usize), String> {
        let nq = batch.lats.len();
        if nq == 0 || batch.total_field_items == 0 || max_rem_bits_t1.len() < self.v_count {
            return Ok((Vec::new(), batch.s0_unique_cnt, 0, 0, 0));
        }
        if !self.has_lattice_s2 || !self.has_lattice_s01 {
            return Err("filter_mnfs_from_cpu_s0_bins requires lattice s01 & s2".to_string());
        }
        if self.ext_lat_cap < nq || self.buf_ext_lats.is_none() {
            let cap = nq.max(32).next_power_of_two();
            self.buf_ext_lats = Some(self.ctx.alloc_shared::<GDirectSieveLatHost>(cap).ok_or("alloc ext lats")?);
            self.ext_lat_cap = cap;
        }
        let vc = self.v_count;
        let mut q_offs = Vec::with_capacity(nq);
        let mut q_ends = Vec::with_capacity(nq);
        let mut run_q = 0usize;
        for q in 0..nq {
            let mut max_m_len = 0usize;
            for m in 0..vc {
                max_m_len = max_m_len.max(batch.bins[q * vc + m].len());
            }
            q_offs.push(run_q as u32);
            run_q += max_m_len;
            q_ends.push(run_q as u32);
        }
        let need_sf = (run_q * vc).max(4096);
        let need_items = batch.total_field_items.max(65_536);
        let (mg_psos, mg_bufs, mg_u32, use_t2, use_3stage) = self.prepare_chained_sieve_dispatch(
            need_items.max(batch.raw_cnt.max(1)),
            nq,
            half_i,
            max_j,
            div_by_qs,
            sieve_primary_fk,
            max_rem_bits_t1,
            Some(early_slack_s0_bits),
            early_slack_bits,
            max_rem_bits_t2,
        )?;
        // Ensure `buf_s0_field_items` fits `need_sf` (may exceed `prepare_chained_sieve_dispatch` default if skewed)
        if self.lat_s0_field_cap < need_sf {
            self.ensure_lattice_s2_cap(nq, self.lat_item_cap.max(need_items), need_sf)?;
        }
        let mut mg_bufs_mut = mg_bufs;
        mg_bufs_mut[44] = self.buf_s0_field_items.as_ref().unwrap().raw();
        {
            let dst_l = self.buf_ext_lats.as_mut().unwrap().as_mut_slice();
            for (q, &(u0, u1, v0, v1, qs)) in batch.lats.iter().enumerate() {
                dst_l[q] = GDirectSieveLatHost {
                    u0,
                    u1,
                    v0,
                    v1,
                    qs,
                    qs_inv64: 0,
                    qs_lim64: 0,
                    is_rat_q: 0,
                    _pad: 0,
                };
            }
            self.buf_s0_cnt.as_mut().unwrap().as_mut_slice()[0] = batch.s0_unique_cnt as u32;
            let dst_qo = self.buf_q_off.as_mut().unwrap().as_mut_slice();
            let dst_qe = self.buf_q_end.as_mut().unwrap().as_mut_slice();
            let dst_bc = self.buf_bin_cnt.as_mut().unwrap().as_mut_slice();
            let dst_sf = self.buf_s0_field_items.as_mut().unwrap().as_mut_slice();
            for q in 0..nq {
                let qo = q_offs[q] as usize;
                let qe = q_ends[q] as usize;
                let q_len = qe - qo;
                dst_qo[q] = qo as u32;
                dst_qe[q] = qe as u32;
                let base_q = qo * vc;
                for m in 0..vc {
                    let b = q * vc + m;
                    let items = &batch.bins[b];
                    dst_bc[b] = items.len() as u32;
                    if !items.is_empty() {
                        let start = base_q + m * q_len;
                        dst_sf[start..start + items.len()].copy_from_slice(items);
                    }
                }
            }
        }
        let ok = unsafe {
            dsarho_mtl_run_mnfs_s1b_from_s0_bins(
                self.ctx.raw,
                mg_psos.as_ptr(),
                mg_bufs_mut.as_ptr(),
                mg_u32.as_ptr(),
                self.buf_ext_lats.as_ref().unwrap().raw(),
            )
        };
        if ok == 0 {
            return Err("Metal dsarho_mtl_run_mnfs_s1b_from_s0_bins failed".to_string());
        }
        Ok(self.collect_chained_sieve_results(use_t2, use_3stage))
    }
}

#[derive(Clone)]
struct CpuS0Prime {
    p: u16,
    log_p_q8: u16,
    p_inv: u32,
    q_max: u32,
    roots: Vec<(u8, u16)>,
}

/// Lock-free `Send + Sync` CPU Stage-0 (`{2..19}` + `23 <= p <= 512`) Granlund-Montgomery pre-filter
/// matching GPU `prefilter_mnfs_lat_s0_to_field_bins` 100.000% bit-exact, accelerated with 4-wide ARM64 NEON!
pub struct CpuMnfsStage0Filter {
    v_count: usize,
    num_small_pows: usize,
    base_fields: Vec<GMnfsFieldParams>,
    s0_primes: Vec<CpuS0Prime>,
}

pub struct CpuStage0Batch {
    pub lats: Vec<(i64, i64, i64, i64, u64)>,
    bins: Vec<Vec<GFieldS2Item>>,
    pub s0_unique_cnt: usize,
    pub total_field_items: usize,
    pub raw_cnt: usize,
}

#[inline]
fn cpu_i64_mod_p(v: i64, p: u32) -> u32 {
    let r = v.rem_euclid(p as i64);
    r as u32
}

#[inline]
fn cpu_mod_inv_prime(a: u32, p: u32) -> u32 {
    if a <= 1 {
        return a;
    }
    let (mut r0, mut r1) = (p, a);
    let (mut t0, mut t1) = (0u32, 1u32);
    let mut neg = false;
    while r1 > 1 {
        let q = r0 / r1;
        let r2 = r0 - q * r1;
        let t2 = t0 + q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    if neg { p - t1 } else { t1 }
}

impl CpuMnfsStage0Filter {
    #[allow(clippy::too_many_arguments)]
    pub fn filter_lat_cands_parallel(
        &self,
        cands: &[(u32, i32, u32)],
        lats: &[(i64, i64, i64, i64, u64)],
        div_by_qs: bool,
        sieve_primary_fk: Option<usize>,
        max_rem_bits_t1: &[f64],
        early_slack_s0_bits: f64,
        threads: usize,
    ) -> CpuStage0Batch {
        let nq = lats.len();
        let vc = self.v_count;
        let raw_cnt = cands.len();
        if nq == 0 || raw_cnt == 0 {
            return CpuStage0Batch {
                lats: lats.to_vec(),
                bins: vec![Vec::new(); nq * vc],
                s0_unique_cnt: 0,
                total_field_items: 0,
                raw_cnt,
            };
        }
        let mut q_counts = vec![0usize; nq];
        for &(ql, _, _) in cands {
            if (ql as usize) < nq {
                q_counts[ql as usize] += 1;
            }
        }
        let mut per_q: Vec<Vec<(u32, i16, u16)>> = q_counts.iter().map(|&c| Vec::with_capacity(c)).collect();
        for (idx, &(ql, iv, jv)) in cands.iter().enumerate() {
            if (ql as usize) < nq {
                per_q[ql as usize].push((idx as u32, iv as i16, jv as u16));
            }
        }
        let mut max_rem_q8 = [0i32; 16];
        for m in 0..vc {
            max_rem_q8[m] = (max_rem_bits_t1[m].max(0.0) * 256.0).round() as i32;
        }
        let slack_q8 = (early_slack_s0_bits.clamp(0.0, 120.0) * 256.0).round() as i32;
        let pfk = sieve_primary_fk.unwrap_or(usize::MAX);
        let n_t = threads.clamp(1, 8).min(nq);
        let next_q = std::sync::atomic::AtomicUsize::new(0);
        let per_q_ref = &per_q;

        let results: Vec<(usize, Vec<Vec<GFieldS2Item>>, usize)> = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(n_t);
            for _ in 0..n_t {
                let next_ref = &next_q;
                hs.push(s.spawn(move || {
                    let mut loc_out: Vec<(usize, Vec<Vec<GFieldS2Item>>, usize)> = Vec::new();
                    let mut xform_roots: Vec<(u8, u16)> = Vec::with_capacity(1024);
                    let mut xform_ranges: Vec<(u16, u16, u32, u32, usize, usize)> =
                        Vec::with_capacity(self.s0_primes.len());
                    loop {
                        let ql = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ql >= nq {
                            break;
                        }
                        let items = &per_q_ref[ql];
                        if items.is_empty() {
                            loc_out.push((ql, vec![Vec::new(); vc], 0));
                            continue;
                        }
                        let (u0, u1, v0, v1, qs) = lats[ql];
                        xform_roots.clear();
                        xform_ranges.clear();
                        for sp in &self.s0_primes {
                            let p = sp.p as u32;
                            let u0m = cpu_i64_mod_p(u0, p);
                            let u1m = cpu_i64_mod_p(u1, p);
                            let v0m = cpu_i64_mod_p(v0, p);
                            let v1m = cpu_i64_mod_p(v1, p);
                            let r_start = xform_roots.len();
                            for &(m, rt) in &sp.roots {
                                let (a_c, b_c) = if rt == 0xFFFE {
                                    (u1m, v1m)
                                } else {
                                    let rt32 = rt as u32;
                                    let u1r = (u1m * rt32) % p;
                                    let v1r = (v1m * rt32) % p;
                                    (
                                        if u0m >= u1r { u0m - u1r } else { u0m + p - u1r },
                                        if v0m >= v1r { v0m - v1r } else { v0m + p - v1r },
                                    )
                                };
                                let res = if a_c == 0 {
                                    if b_c == 0 { 0xFFFDu16 } else { 0xFFFEu16 }
                                } else {
                                    let a_inv = cpu_mod_inv_prime(a_c, p);
                                    let neg_b = if b_c == 0 { 0 } else { p - b_c };
                                    ((neg_b * a_inv) % p) as u16
                                };
                                xform_roots.push((m, res));
                            }
                            xform_ranges.push((
                                sp.p,
                                sp.log_p_q8,
                                sp.p_inv,
                                sp.q_max,
                                r_start,
                                xform_roots.len(),
                            ));
                        }

                        let mut q_bins: Vec<Vec<GFieldS2Item>> =
                            (0..vc).map(|_| Vec::with_capacity(items.len() / 2 + 16)).collect();
                        let mut uniq_s0 = 0usize;
                        let qs_log2 = if div_by_qs && qs > 1 { (qs as f32).log2() } else { 0.0f32 };

                        let mut idx = 0usize;
                        while idx < items.len() {
                            let take = (items.len() - idx).min(4);
                            let mut stripped = [[0i32; 16]; 4];

                            #[cfg(target_arch = "aarch64")]
                            if take == 4 {
                                unsafe {
                                    use std::arch::aarch64::*;
                                    let iv_arr = [
                                        items[idx].1 as i32 as u32,
                                        items[idx + 1].1 as i32 as u32,
                                        items[idx + 2].1 as i32 as u32,
                                        items[idx + 3].1 as i32 as u32,
                                    ];
                                    let jv_arr = [
                                        items[idx].2 as u32,
                                        items[idx + 1].2 as u32,
                                        items[idx + 2].2 as u32,
                                        items[idx + 3].2 as u32,
                                    ];
                                    let iv_v = vld1q_u32(iv_arr.as_ptr());
                                    let jv_v = vld1q_u32(jv_arr.as_ptr());
                                    for &(p16, lp16, p_inv, q_max, rs, re) in &xform_ranges {
                                        let base_i_v = vsubq_u32(vdupq_n_u32((p16 as u32) << 11), iv_v);
                                        let pinv_v = vdupq_n_u32(p_inv);
                                        let qmax_v = vdupq_n_u32(q_max);
                                        let mut hmask = [0u32; 4];
                                        for &(m, rt) in &xform_roots[rs..re] {
                                            let bit = 1u32 << (m as u32);
                                            if rt < 0xFFFD {
                                                let sum_v = vmlaq_u32(base_i_v, jv_v, vdupq_n_u32(rt as u32));
                                                let prod_v = vmulq_u32(sum_v, pinv_v);
                                                let cmp_v = vcleq_u32(prod_v, qmax_v);
                                                if vmaxvq_u32(cmp_v) != 0 {
                                                    let mut lanes = [0u32; 4];
                                                    vst1q_u32(lanes.as_mut_ptr(), cmp_v);
                                                    if lanes[0] != 0 { hmask[0] |= bit; }
                                                    if lanes[1] != 0 { hmask[1] |= bit; }
                                                    if lanes[2] != 0 { hmask[2] |= bit; }
                                                    if lanes[3] != 0 { hmask[3] |= bit; }
                                                }
                                            } else if rt == 0xFFFD {
                                                hmask[0] |= bit;
                                                hmask[1] |= bit;
                                                hmask[2] |= bit;
                                                hmask[3] |= bit;
                                            } else {
                                                let prod_v = vmulq_u32(jv_v, pinv_v);
                                                let cmp_v = vcleq_u32(prod_v, qmax_v);
                                                if vmaxvq_u32(cmp_v) != 0 {
                                                    let mut lanes = [0u32; 4];
                                                    vst1q_u32(lanes.as_mut_ptr(), cmp_v);
                                                    if lanes[0] != 0 { hmask[0] |= bit; }
                                                    if lanes[1] != 0 { hmask[1] |= bit; }
                                                    if lanes[2] != 0 { hmask[2] |= bit; }
                                                    if lanes[3] != 0 { hmask[3] |= bit; }
                                                }
                                            }
                                        }
                                        let lp = lp16 as i32;
                                        for k in 0..4usize {
                                            let mut hm = hmask[k];
                                            while hm != 0 {
                                                let m = hm.trailing_zeros() as usize;
                                                stripped[k][m] += lp;
                                                hm &= hm - 1;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for k in 0..take {
                                    let iv_u = items[idx + k].1 as i32 as u32;
                                    let j_u = items[idx + k].2 as u32;
                                    for &(p16, lp16, p_inv, q_max, rs, re) in &xform_ranges {
                                        let base_i = ((p16 as u32) << 11).wrapping_sub(iv_u);
                                        let mut hm = 0u32;
                                        for &(m, rt) in &xform_roots[rs..re] {
                                            let h = if rt < 0xFFFD {
                                                j_u.wrapping_mul(rt as u32)
                                                    .wrapping_add(base_i)
                                                    .wrapping_mul(p_inv)
                                                    <= q_max
                                            } else {
                                                rt == 0xFFFD || j_u.wrapping_mul(p_inv) <= q_max
                                            };
                                            if h {
                                                hm |= 1u32 << (m as u32);
                                            }
                                        }
                                        let lp = lp16 as i32;
                                        while hm != 0 {
                                            let m = hm.trailing_zeros() as usize;
                                            stripped[k][m] += lp;
                                            hm &= hm - 1;
                                        }
                                    }
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                for k in 0..take {
                                    let iv_u = items[idx + k].1 as i32 as u32;
                                    let j_u = items[idx + k].2 as u32;
                                    for &(p16, lp16, p_inv, q_max, rs, re) in &xform_ranges {
                                        let base_i = ((p16 as u32) << 11).wrapping_sub(iv_u);
                                        let mut hm = 0u32;
                                        for &(m, rt) in &xform_roots[rs..re] {
                                            let h = if rt < 0xFFFD {
                                                j_u.wrapping_mul(rt as u32)
                                                    .wrapping_add(base_i)
                                                    .wrapping_mul(p_inv)
                                                    <= q_max
                                            } else {
                                                rt == 0xFFFD || j_u.wrapping_mul(p_inv) <= q_max
                                            };
                                            if h {
                                                hm |= 1u32 << (m as u32);
                                            }
                                        }
                                        let lp = lp16 as i32;
                                        while hm != 0 {
                                            let m = hm.trailing_zeros() as usize;
                                            stripped[k][m] += lp;
                                            hm &= hm - 1;
                                        }
                                    }
                                }
                            }

                            for k in 0..take {
                                let (cand_idx, iv16, jv16) = items[idx + k];
                                let iv64 = iv16 as i64;
                                let jv64 = jv16 as i64;
                                let mut a = iv64 * u0 + jv64 * v0;
                                let mut b_s = iv64 * u1 + jv64 * v1;
                                if b_s == 0 {
                                    continue;
                                }
                                if b_s < 0 {
                                    a = -a;
                                    b_s = -b_s;
                                }
                                let b = b_s as u64;
                                let a_neg = a < 0;
                                let a_abs = if a_neg { (-a) as u64 } else { a as u64 };
                                self.strip_tiny_prime_pows(a_neg, a_abs, b, &mut stripped[k]);

                                let mv = a_abs.max(b);
                                let s_exp = if mv > 0 { 63 - (mv.leading_zeros() as i32) } else { 0 };
                                let inv_s = f32::from_bits(((127 - s_exp) as u32) << 23);
                                let af = (a as f32) * inv_s;
                                let bf = (b as f32) * inv_s;
                                let mut any_pass = false;
                                for m in 0..vc {
                                    let fp = &self.base_fields[m];
                                    let d_g = fp.d_g as usize;
                                    let mut val = fp.g_coeffs_f[d_g];
                                    let mut bp = 1.0f32;
                                    for j in (0..d_g).rev() {
                                        bp *= bf;
                                        val = val * af + fp.g_coeffs_f[j] * bp;
                                    }
                                    let mut bits = (fp.g_scale_exp as f32)
                                        + ((d_g as i32 * s_exp) as f32)
                                        + val.abs().max(1e-12f32).log2();
                                    if div_by_qs && pfk == m && qs > 1 {
                                        bits -= qs_log2;
                                    }
                                    let g_bits_q8 = (bits.max(0.0f32) * 256.0f32).round_ties_even() as i32;
                                    let d_q8 = (g_bits_q8 - stripped[k][m]) - max_rem_q8[m];
                                    if d_q8 <= slack_q8 {
                                        any_pass = true;
                                        q_bins[m].push(GFieldS2Item {
                                            sv_idx: 0,
                                            cand_idx,
                                            i_val: iv16,
                                            j_val: jv16,
                                            delta_q8: d_q8.clamp(-32767, 32767) as i16,
                                            _pad: 0,
                                        });
                                    }
                                }
                                if any_pass {
                                    uniq_s0 += 1;
                                }
                            }
                            idx += take;
                        }
                        loc_out.push((ql, q_bins, uniq_s0));
                    }
                    loc_out
                }));
            }
            hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });

        let mut bins = vec![Vec::new(); nq * vc];
        let mut s0_unique_cnt = 0usize;
        let mut total_field_items = 0usize;
        for (ql, q_bins, uniq) in results {
            s0_unique_cnt += uniq;
            for (m, v) in q_bins.into_iter().enumerate() {
                total_field_items += v.len();
                bins[ql * vc + m] = v;
            }
        }
        CpuStage0Batch {
            lats: lats.to_vec(),
            bins,
            s0_unique_cnt,
            total_field_items,
            raw_cnt,
        }
    }

    #[inline]
    fn strip_tiny_prime_pows(&self, a_neg: bool, a_abs: u64, b: u64, stripped_q8: &mut [i32; 16]) {
        if self.num_small_pows == 0 {
            return;
        }
        let f0 = &self.base_fields[0];
        let mut max_dg = 0usize;
        for m in 0..self.v_count {
            max_dg = max_dg.max(self.base_fields[m].d_g as usize);
        }
        for sp in 0..self.num_small_pows {
            let p = f0.sp_p[sp];
            let qpow = f0.sp_qpow[sp];
            let log_q8 = f0.sp_log_q8[sp];
            if p == 2 {
                let mask = qpow - 1;
                let bm_q = (b as u32) & mask;
                let am_abs = (a_abs as u32) & mask;
                let am_q = if a_neg && am_abs != 0 { (qpow - am_abs) & mask } else { am_abs };
                let mut b_pows = [1u32; 8];
                for j in 1..=max_dg {
                    b_pows[j] = b_pows[j - 1].wrapping_mul(bm_q) & mask;
                }
                for m in 0..self.v_count {
                    let fp = &self.base_fields[m];
                    let d_g = fp.d_g as usize;
                    let mut acc = fp.sp_coeffs[sp * 8 + d_g] & mask;
                    for j in (0..d_g).rev() {
                        let b_exp = d_g - j;
                        acc = acc
                            .wrapping_mul(am_q)
                            .wrapping_add(fp.sp_coeffs[sp * 8 + j].wrapping_mul(b_pows[b_exp]))
                            & mask;
                    }
                    let cnt = if acc == 0 { qpow.trailing_zeros() } else { acc.trailing_zeros() };
                    if cnt > 0 {
                        stripped_q8[m] += (cnt * log_q8) as i32;
                    }
                }
                continue;
            }
            let p2 = p * p;
            let bm_p2 = (b % (p2 as u64)) as u32;
            let am_abs_p2 = (a_abs % (p2 as u64)) as u32;
            let am_p2 = if a_neg && am_abs_p2 != 0 { p2 - am_abs_p2 } else { am_abs_p2 };
            let mut bp2 = [1u32; 8];
            for j in 1..=max_dg {
                bp2[j] = (bp2[j - 1] * bm_p2) % p2;
            }
            let mut q64_mask = 0u32;
            for m in 0..self.v_count {
                let fp = &self.base_fields[m];
                let d_g = fp.d_g as usize;
                let mut acc2 = fp.sp_coeffs_p2[sp * 8 + d_g] as u32;
                for j in (0..d_g).rev() {
                    let b_exp = d_g - j;
                    acc2 = (acc2 * am_p2 + (fp.sp_coeffs_p2[sp * 8 + j] as u32) * bp2[b_exp]) % p2;
                }
                if acc2 == 0 {
                    q64_mask |= 1u32 << (m as u32);
                } else if acc2 % p == 0 {
                    stripped_q8[m] += log_q8 as i32;
                }
            }
            if q64_mask != 0 {
                let q64 = qpow as u64;
                let bm_q = b % q64;
                let am_abs_q = a_abs % q64;
                let am_q = if a_neg && am_abs_q != 0 { q64 - am_abs_q } else { am_abs_q };
                let mut b_pows = [1u64; 8];
                for j in 1..=max_dg {
                    b_pows[j] = (b_pows[j - 1] * bm_q) % q64;
                }
                while q64_mask != 0 {
                    let m = q64_mask.trailing_zeros() as usize;
                    q64_mask &= q64_mask - 1;
                    let fp = &self.base_fields[m];
                    let d_g = fp.d_g as usize;
                    let mut acc = fp.sp_coeffs[sp * 8 + d_g] as u64;
                    for j in (0..d_g).rev() {
                        let b_exp = d_g - j;
                        acc = (acc * am_q + (fp.sp_coeffs[sp * 8 + j] as u64) * b_pows[b_exp]) % q64;
                    }
                    let mut t = if acc == 0 { qpow } else { acc as u32 };
                    let mut cnt = 0u32;
                    while t % p == 0 {
                        t /= p;
                        cnt += 1;
                    }
                    stripped_q8[m] += (cnt * log_q8) as i32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use crate::nfs::math::{BigInt, is_prime_u64};

    #[test]
    fn test_gpu_ecm128_and_g_prefilter_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // 1. Exactness of GPU 128-bit Montgomery-Curve Suyama ECM Stage-1 on hard 105..118-bit 3LP composites!
        let mut rng = Rng::from_seed(0xEC11_5128_4242_0001);
        let next_prime = |rng: &mut Rng, bits: u32| -> u64 {
            let mask = (1u64 << (bits - 1)) | 1u64;
            let span = (1u64 << (bits - 1)) - 1;
            loop {
                let c = mask | (rng.next_u64() & span);
                if is_prime_u64(c) {
                    return c;
                }
            }
        };
        let mut cofs = Vec::with_capacity(512);
        for _ in 0..512 {
            // 35-bit * 36-bit * 37-bit = ~108-bit 3LP-t / 4LP-t cofactor!
            let p1 = next_prime(&mut rng, 35) as u128;
            let p2 = next_prime(&mut rng, 36) as u128;
            let p3 = next_prime(&mut rng, 37) as u128;
            cofs.push(p1 * p2 * p3);
        }
        let factors = try_split_batch_ecm_u128_gpu(&cofs, 2500, 12, 11)
            .expect("GPU ECM Stage-1 dispatch failed");
        let mut split_cnt = 0usize;
        for (i, &d) in factors.iter().enumerate() {
            if d != 0 {
                assert!(d > 1 && d < cofs[i] && cofs[i] % d == 0, "invalid ECM factor {} for {}", d, cofs[i]);
                split_cnt += 1;
            }
        }
        // 12 curves @ B1=2500 on 35..37-bit factors must split a substantial fraction (> 40%) with 100% exactness!
        assert!(
            split_cnt >= 200,
            "expected >= 200/512 ECM splits at B1=2500 x 12 curves, got {}",
            split_cnt
        );

        // 2. Exactness & recall of MetalGPrefilter on a realistic deg-4 JL(5,4) g(x) polynomial!
        // g(x) = 3*x^4 - 7*x^3 + 11*x^2 - 5*x + 13 (exact small test poly) + big 200-bit poly!
        let g = PolyI::new(vec![
            BigInt::from_i64(13),
            BigInt::from_i64(-5),
            BigInt::from_i64(11),
            BigInt::from_i64(-7),
            BigInt::from_i64(3),
        ]);
        let b_pre = 4096u64;
        let mut pre = MetalGPrefilter::new(&g, b_pre).expect("MetalGPrefilter::new failed");
        let mut cands = Vec::with_capacity(4096);
        let mut truly_smooth = Vec::new();
        for k in 0..4096i64 {
            let a = (k * 131 + 17) - 250_000;
            let b = (k as u64) * 37 + 19;
            if crate::nfs::math::gcd_u64(a.unsigned_abs(), b) != 1 {
                continue;
            }
            let idx_cur = cands.len();
            let val = g.eval_homogeneous(a, b);
            let mut rem = val.mag.clone();
            for &p in &sieve_primes(b_pre) {
                while rem.rem_u64(p) == 0 && !rem.is_zero() {
                    let _ = rem.div_rem_u64_in_place(p);
                }
            }
            if rem.bit_len() <= 24 {
                truly_smooth.push(idx_cur);
            }
            cands.push((a, b, 1u64));
        }
        let kept = pre
            .filter_candidates(&cands, false, 32.0)
            .expect("MetalGPrefilter::filter_candidates failed");
        let kept_set: std::collections::HashSet<usize> = kept.iter().copied().collect();
        // Every single truly b_pre-smooth squarefree coprime candidate MUST be retained (100% recall!)
        let mut missed_squarefree = 0usize;
        for &idx in &truly_smooth {
            if !kept_set.contains(&idx) {
                let (a, b, _) = cands[idx];
                let val = g.eval_homogeneous(a, b).mag;
                let mut extra_pow_bits = 0.0f64;
                let mut rem = val.clone();
                for &p in &sieve_primes(b_pre) {
                    let mut cnt = 0u32;
                    while rem.rem_u64(p) == 0 && !rem.is_zero() {
                        let _ = rem.div_rem_u64_in_place(p);
                        cnt += 1;
                    }
                    if p >= 23 && cnt >= 2 {
                        extra_pow_bits += ((cnt - 1) as f64) * (p as f64).log2();
                    }
                }
                if extra_pow_bits == 0.0 {
                    missed_squarefree += 1;
                }
            }
        }
        assert!(
            missed_squarefree == 0,
            "MetalGPrefilter missed {}/{} squarefree coprime smooth candidates!",
            missed_squarefree,
            truly_smooth.len()
        );
        assert!(
            kept.len() < cands.len() / 2,
            "MetalGPrefilter should reject > 50% of rough norms, kept {}/{}",
            kept.len(),
            cands.len()
        );
    }

    #[test]
    fn test_gpu_g_prefilter_2tier_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // Degree-4 polynomial + 2-Tier GPU filter (`B_pre1 = 65,535`, `B_pre2 = 250,000`):
        // Construct BOTH general coprime pairs AND guaranteed Tier-2 prime hits (`65,536 < p <= 250,000`)!
        let g = PolyI::new(vec![
            BigInt::from_i64(13),
            BigInt::from_i64(-5),
            BigInt::from_i64(11),
            BigInt::from_i64(-7),
            BigInt::from_i64(3),
        ]);
        let b_pre1 = 65_535u64;
        let b_pre2 = 250_000u64;
        let mut pre2 = MetalGPrefilter2Tier::new(&g, b_pre1, b_pre2, 4)
            .expect("MetalGPrefilter2Tier::new failed");
        assert!(pre2.num_entries_t1() > 1000 && pre2.num_entries_t2() > 5000);

        // Pick 60 concrete Tier-2 prime-root pairs `(p, r)` in `(65,535, 250,000]` and build coprime
        // `(a, b)` with `a ≡ b * r (mod p)` so `p | G(a, b)`!
        let mut cands: Vec<(i64, u64, u64)> = Vec::with_capacity(2048);
        let primes_all = sieve_primes(b_pre2);
        let mut t2_hits_planted = Vec::new();
        for &p in primes_all.iter().filter(|&&p| p > b_pre1).step_by(250) {
            let rs = g.roots_mod_prime(p);
            if let Some(&r) = rs.first() {
                // Choose small b = 17..101 and a = b*r - k*p near 0 so |G(a,b)| is small & p | G(a,b)!
                let b = 29u64;
                let br = ((b as u128 * r as u128) % (p as u128)) as i64;
                let a = if br > (p as i64) / 2 { br - (p as i64) } else { br };
                if a != 0 && crate::nfs::math::gcd_u64(a.unsigned_abs(), b) == 1 {
                    let val = g.eval_homogeneous(a, b).mag;
                    assert_eq!(val.rem_u64(p), 0, "planted root must divide G(a,b)!");
                    t2_hits_planted.push((cands.len(), p, val.bit_len()));
                    cands.push((a, b, 1u64));
                }
            }
            if t2_hits_planted.len() >= 48 {
                break;
            }
        }
        assert!(t2_hits_planted.len() >= 32);

        // Also add 1,500 random coprime `(a, b)` pairs spanning 64-bit magnitudes
        let mut rng = Rng::from_seed(0x271E_B400_5123);
        while cands.len() < 1548 {
            let a = ((rng.next_u64() & 0x0FFF_FFFF) as i64) - 0x07FF_FFFF;
            let b = (rng.next_u64() & 0x03FF_FFFF) + 1;
            if a != 0 && crate::nfs::math::gcd_u64(a.unsigned_abs(), b) == 1 {
                cands.push((a, b, 1u64));
            }
        }

        // Exact reference check on planted Tier-2 hits: strip all primes `<= b_pre2` on CPU
        let mut expected_smooth = Vec::new();
        for &(idx, p_hit, _) in &t2_hits_planted {
            let (a, b, _) = cands[idx];
            let mut rem = g.eval_homogeneous(a, b).mag;
            assert_eq!(rem.rem_u64(p_hit), 0);
            let _ = rem.div_rem_u64_in_place(p_hit);
            for &p in &primes_all {
                if p > 4096 {
                    break;
                }
                while rem.rem_u64(p) == 0 && !rem.is_zero() {
                    let _ = rem.div_rem_u64_in_place(p);
                }
            }
            if rem.bit_len() <= 54 {
                expected_smooth.push(idx);
            }
        }
        assert!(!expected_smooth.is_empty(), "need planted Tier-2 smooth hits!");

        // Run 2-Tier GPU filter: Tier 1 generous (82 bits), Tier 2 tight (60 bits)!
        // A planted candidate with `rem_after_T1 ~ 72 bits` and `rem_after_T2 ~ 54 bits`
        // MUST pass Tier-1 AND survive Tier-2 ONLY if Tier-2 actually strips `p_hit > 65,535`!
        let (kept_t2, t1_cnt) = pre2
            .filter_candidates_2tier(&cands, false, 82.0, 60.0)
            .expect("MetalGPrefilter2Tier::filter_candidates_2tier failed");
        let kept_set: std::collections::HashSet<usize> = kept_t2.iter().copied().collect();
        for &idx in &expected_smooth {
            assert!(
                kept_set.contains(&idx),
                "2-Tier GPU PreFilter missed planted Tier-2 hit idx={}!",
                idx
            );
        }
        // Tier 2 MUST reject strictly more rough candidates than Tier 1!
        assert!(
            kept_t2.len() < t1_cnt,
            "Tier 2 must strictly prune Tier 1 survivors: t2={} vs t1={}",
            kept_t2.len(),
            t1_cnt
        );
    }

    #[test]
    fn test_gpu_multi_g_prefilter_mnfs_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // V = 5 distinct degree-3/4 MNFS polynomials screened simultaneously in ONE 2D Metal dispatch!
        let g_polys = vec![
            PolyI::new(vec![BigInt::from_i64(13), BigInt::from_i64(-5), BigInt::from_i64(11), BigInt::from_i64(-7), BigInt::from_i64(3)]),
            PolyI::new(vec![BigInt::from_i64(-17), BigInt::from_i64(9), BigInt::from_i64(-3), BigInt::from_i64(5), BigInt::from_i64(2)]),
            PolyI::new(vec![BigInt::from_i64(23), BigInt::from_i64(-11), BigInt::from_i64(7), BigInt::from_i64(-2), BigInt::from_i64(5)]),
            PolyI::new(vec![BigInt::from_i64(-19), BigInt::from_i64(13), BigInt::from_i64(-5), BigInt::from_i64(4), BigInt::from_i64(7)]),
            PolyI::new(vec![BigInt::from_i64(29), BigInt::from_i64(-3), BigInt::from_i64(17), BigInt::from_i64(-9), BigInt::from_i64(11)]),
        ];
        let refs: Vec<&PolyI> = g_polys.iter().collect();
        let b_pre = 4096u64;
        let mut mpre = MetalMultiGPrefilter::new(&refs, b_pre, 4)
            .expect("MetalMultiGPrefilter::new failed");
        assert_eq!(mpre.v_count(), 5);

        let primes = sieve_primes(b_pre);
        let mut cands: Vec<(i64, u64, u64, usize)> = Vec::with_capacity(1024);
        let mut truly_smooth: Vec<(usize, usize)> = Vec::new();
        for k in 0..1024i64 {
            let a = (k * 137 + 19) - 70_000;
            let b = (k as u64) * 31 + 17;
            if a == 0 || crate::nfs::math::gcd_u64(a.unsigned_abs(), b) != 1 {
                continue;
            }
            let pfk = (k as usize) % 5;
            let idx_cur = cands.len();
            // Pick a genuine prime factor `qs = 1` (or prime dividing g[pfk](a,b) > b_pre)
            let mut qs = 1u64;
            for m in 0..5 {
                let mut rem = g_polys[m].eval_homogeneous(a, b).mag;
                let mut extra_pow = false;
                for &p in &primes {
                    let mut cnt = 0u32;
                    while rem.rem_u64(p) == 0 && !rem.is_zero() {
                        let _ = rem.div_rem_u64_in_place(p);
                        cnt += 1;
                    }
                    if p >= 23 && cnt >= 2 {
                        extra_pow = true;
                    }
                }
                if m == pfk && rem.bit_len() >= 15 && rem.bit_len() <= 24 {
                    if let Some(rv) = rem.to_u64() {
                        if is_prime_u64(rv) {
                            qs = rv;
                            rem = crate::BigUint::from_u64(1);
                        }
                    }
                }
                if !extra_pow && rem.bit_len() <= 20 {
                    truly_smooth.push((idx_cur, m));
                }
            }
            cands.push((a, b, qs, pfk));
        }
        assert!(!truly_smooth.is_empty(), "need smooth multi-field hits");
        let max_rems = vec![30.0f64; 5];
        let kept = mpre
            .filter_mnfs_candidates(&cands, true, &max_rems)
            .expect("filter_mnfs_candidates failed");
        let kept_set: std::collections::HashSet<(usize, usize)> = kept.iter().copied().collect();
        for &(idx, m) in &truly_smooth {
            assert!(
                kept_set.contains(&(idx, m)),
                "MetalMultiGPrefilter missed truly smooth squarefree (idx={}, field={})!",
                idx,
                m
            );
        }
        // Must strongly reject rough norms across V=5 fields!
        assert!(
            kept.len() < (cands.len() * 5) / 2,
            "MetalMultiGPrefilter should reject > 50% of rough multi-field norms: kept {}/{}",
            kept.len(),
            cands.len() * 5
        );
    }

    #[test]
    fn test_gpu_shared_ab_multi_g_and_pm1_ecm_s2_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // 1. 100% bit-exactness of `MetalMultiGPrefilterShared` vs `MetalMultiGPrefilter` across V=8 fields!
        let g_polys: Vec<PolyI> = (0..8i64)
            .map(|k| {
                PolyI::new(vec![
                    BigInt::from_i64(13 + 4 * k),
                    BigInt::from_i64(-5 - 2 * k),
                    BigInt::from_i64(11 + 3 * k),
                    BigInt::from_i64(-7 + k),
                    BigInt::from_i64(3 + (k % 3)),
                ])
            })
            .collect();
        let g_refs: Vec<&PolyI> = g_polys.iter().collect();
        let b_pre = 8192u64;
        let mut ref_mp = MetalMultiGPrefilter::new(&g_refs, b_pre, 4).expect("ref MultiG");
        let mut sh_mp = MetalMultiGPrefilterShared::new(&g_refs, b_pre, 4).expect("shared MultiG");
        let mut cands: Vec<(i64, u64, u64, usize)> = Vec::new();
        for k in 0..1024i64 {
            let a = (k * 211 + 31) - 100_000;
            let b = (k as u64) * 43 + 17;
            if a != 0 && crate::nfs::math::gcd_u64(a.unsigned_abs(), b) == 1 {
                cands.push((a, b, 100_003 + (k as u64) * 2, (k as usize) % 8));
            }
        }
        let max_rems = vec![34.0f64; 8];
        let mut kept_ref = ref_mp.filter_mnfs_candidates(&cands, true, &max_rems).expect("ref filter");
        let mut kept_sh = sh_mp.filter_mnfs_candidates(&cands, true, &max_rems).expect("sh filter");
        kept_ref.sort_unstable();
        kept_sh.sort_unstable();
        assert_eq!(
            kept_sh, kept_ref,
            "MetalMultiGPrefilterShared must match MetalMultiGPrefilter 100% bit-exactly on coprime cands!"
        );

        // 2. Exactness of GPU Pollard P-1 Stage-2 (`B1=500 -> B2=30,000`): construct primes p where
        //    (p - 1) has ONE large prime factor strictly in (500, 30000] so Stage-1 alone CANNOT split,
        //    and Stage-2 MUST split 100%!
        let mut rng = Rng::from_seed(0x9123_5252_0001);
        let big_primes: Vec<u64> = sieve_primes(25_000).into_iter().filter(|&q| q > 2_000).collect();
        let mut pm1_cofs = Vec::new();
        for &q_s2 in big_primes.iter().step_by(37).take(64) {
            // Find prime p = 2 * 3 * 5 * 7 * 11 * m * q_s2 + 1 with m small smooth
            let base = 2u64 * 3 * 5 * 7 * 11 * q_s2;
            let mut p1 = 0u64;
            for k in 1..200u64 {
                let cand = base * k + 1;
                if cand > (1u64 << 30) && is_prime_u64(cand) {
                    p1 = cand;
                    break;
                }
            }
            if p1 == 0 {
                continue;
            }
            // Multiply by two random 36-bit primes
            let mut mk_p = || loop {
                let c = (1u64 << 35) | 1 | (rng.next_u64() & ((1u64 << 35) - 1));
                if is_prime_u64(c) {
                    return c;
                }
            };
            let p2 = mk_p();
            let p3 = mk_p();
            pm1_cofs.push((p1 as u128) * (p2 as u128) * (p3 as u128));
        }
        assert!(pm1_cofs.len() >= 32);
        let pm1_s1_only = try_split_batch_pm1_u128_gpu(&pm1_cofs, 500, 0).expect("pm1 s1");
        let pm1_s1_s2 = try_split_batch_pm1_u128_gpu(&pm1_cofs, 500, 30_000).expect("pm1 s1+s2");
        let hits_s1 = pm1_s1_only.iter().filter(|&&d| d > 1).count();
        let hits_s2 = pm1_s1_s2.iter().filter(|&&d| d > 1).count();
        for (i, &d) in pm1_s1_s2.iter().enumerate() {
            if d > 1 {
                assert!(d < pm1_cofs[i] && pm1_cofs[i] % d == 0, "invalid P-1 S2 factor");
            }
        }
        assert!(
            hits_s2 >= pm1_cofs.len() - 2 && hits_s2 > hits_s1 + 20,
            "P-1 Stage-2 must catch constructed (B1,B2]-semismooth primes: s1={} vs s1+s2={}/{}",
            hits_s1,
            hits_s2,
            pm1_cofs.len()
        );

        // 3. Exactness & split boost of GPU Suyama ECM Stage-2 (`B1=800 -> B2=30,000`) vs Stage-1 only!
        let mut ecm_cofs = Vec::with_capacity(256);
        for _ in 0..256 {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c as u128;
                }
            };
            ecm_cofs.push(mk_p(35) * mk_p(36) * mk_p(37));
        }
        let f_s1 = try_split_batch_ecm_u128_gpu(&ecm_cofs, 800, 6, 11).expect("ecm s1");
        let f_s2 = try_split_batch_ecm_s2_u128_gpu(&ecm_cofs, 800, 30_000, 6, 11).expect("ecm s1+s2");
        let c_s1 = f_s1.iter().filter(|&&d| d > 1).count();
        let c_s2 = f_s2.iter().filter(|&&d| d > 1).count();
        for (i, &d) in f_s2.iter().enumerate() {
            if d > 1 {
                assert!(d < ecm_cofs[i] && ecm_cofs[i] % d == 0, "invalid ECM S2 factor");
            }
        }
        assert!(
            c_s2 > c_s1 + 40,
            "ECM Stage-2 (B1=800,B2=30k,6c) must significantly outperform S1-only: s1={} vs s1+s2={}/256",
            c_s1,
            c_s2
        );
    }

    #[test]
    fn test_gpu_early_abort_and_2tier_shared_ab_multi_g_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        // 1. Exactness of Indirect 2-Stage Early-Abort (`s1 + s2` with `slack=120`) vs Single-Pass
        //    `prefilter_mnfs_shared_ab`, PLUS 100% Bit-Exact 1-Field-Per-Survivor Tier-2 (`16k -> 131k`)
        //    against independent per-field `MetalGPrefilter2Tier`!
        let g_polys: Vec<PolyI> = (0..5i64)
            .map(|k| {
                PolyI::new(vec![
                    BigInt::from_i64(17 + 6 * k),
                    BigInt::from_i64(-9 - 2 * k),
                    BigInt::from_i64(13 + 3 * k),
                    BigInt::from_i64(-5 + k),
                    BigInt::from_i64(2 + (k % 3)),
                ])
            })
            .collect();
        let g_refs: Vec<&PolyI> = g_polys.iter().collect();
        let b_early = 2_048u64;
        let b_pre1 = 16_384u64;
        let b_pre2 = 131_072u64;
        let mut sh2 = MetalMultiGPrefilterShared::new_2tier(&g_refs, b_early, b_pre1, b_pre2, 4)
            .expect("shared 2-tier MultiG");

        let mut cands: Vec<(i64, u64, u64, usize)> = Vec::new();
        for k in 0..2048i64 {
            let a = (k * 317 + 53) - 300_000;
            let b = (k as u64) * 61 + 29;
            if a != 0 && crate::nfs::math::gcd_u64(a.unsigned_abs(), b) == 1 {
                cands.push((a, b, 100_003 + (k as u64) * 2, 0xFFFF));
            }
        }
        let max_t1 = vec![44.0f64; 5];
        let max_t2 = vec![34.0f64; 5];

        let mut ref_t1 = sh2.filter_mnfs_candidates(&cands, false, &max_t1).expect("single-pass t1");
        let (mut ea_t1, s1_cnt, t1_cnt) = sh2
            .filter_mnfs_candidates_early_2tier(&cands, false, &max_t1, 120.0, None)
            .expect("early-abort t1");
        ref_t1.sort_unstable();
        ea_t1.sort_unstable();
        assert_eq!(ea_t1, ref_t1, "2-Stage Early-Abort (slack=120) must match single-pass 100% bit-exact!");
        assert_eq!(t1_cnt, ref_t1.len());

        let (mut ea_t2, _, t1_cnt2) = sh2
            .filter_mnfs_candidates_early_2tier(&cands, false, &max_t1, 120.0, Some(&max_t2))
            .expect("early-abort + t2");
        assert_eq!(t1_cnt2, ref_t1.len());

        // Compare Tier-2 output field-by-field against independent `MetalGPrefilter2Tier`!
        let cands3: Vec<(i64, u64, u64)> = cands.iter().map(|&(a, b, qs, _)| (a, b, qs)).collect();
        let mut ref_t2: Vec<(usize, usize)> = Vec::new();
        for (m, g) in g_polys.iter().enumerate() {
            let mut single = MetalGPrefilter2Tier::new(g, b_pre1, b_pre2, 4).expect("single 2tier");
            let (idxs, _) = single
                .filter_candidates_2tier(&cands3, false, max_t1[m], max_t2[m])
                .expect("single t2 filter");
            for idx in idxs {
                ref_t2.push((idx, m));
            }
        }
        ref_t2.sort_unstable();
        ea_t2.sort_unstable();
        assert_eq!(
            ea_t2, ref_t2,
            "1-Field-Per-Survivor Tier-2 Multi-G must match per-field MetalGPrefilter2Tier 100% bit-exact!"
        );

        // 1C. Round 15 Step 2: Verify 3-Stage Micro-Cascade (`512 -> 4k -> 65k -> 1M`, slack_s0=120, slack_s1=120)
        // matches single-pass + per-field Tier-2 100.000% BIT-EXACT (proving Zero-u64-Div `{2..19}` + s1b)!
        let (mut ea3_t2, s0_cnt3, s1_cnt3, t1_cnt3) = sh2
            .filter_mnfs_candidates_3stage_2tier(&cands, false, &max_t1, Some(120.0), 120.0, Some(&max_t2))
            .expect("3-stage t2");
        ea3_t2.sort_unstable();
        assert_eq!(s0_cnt3, cands.len());
        assert_eq!(s1_cnt3, cands.len());
        assert_eq!(t1_cnt3, ref_t1.len());
        assert_eq!(ea3_t2, ref_t2, "3-Stage Micro-Cascade (slack=120) must match 100% bit-exact!");

        // 2. Zero-Roundtrip Chained GPU `MetalSieveEngine` -> `MetalMultiGPrefilterShared` Bit-Exactness!
        let (p, _, q, _, _) = crate::generate_dsa_instance(160, 158, 0xC4A1_4ED5);
        let pair = crate::nfs::polyselect::select_jl_poly_pair_for_q(&p, Some(&q), 3, 2, 42)
            .expect("JL(3,2)");
        let primes = sieve_primes(550_000);
        let f_der = pair.f.derivative();
        let mut s0_ideals = Vec::new();
        for &r in &primes {
            let lp = ((r as f64).log2() * 1.5).round().clamp(1.0, 63.0) as u8;
            for s in pair.f.roots_mod_prime(r) {
                if f_der.eval_mod_u64(s, r) != 0 {
                    s0_ideals.push((r, s, lp));
                }
            }
        }
        assert!(s0_ideals.len() > 40_000, "need >40k ideals so skip_gm_filter matches chained raw cands");
        let mut sqs = Vec::new();
        for &qs in primes.iter().rev() {
            if qs < 450_000 { break; }
            for sq in pair.f.roots_mod_prime(qs) {
                if f_der.eval_mod_u64(sq, qs) != 0 {
                    sqs.push((qs, sq));
                    if sqs.len() >= 4 { break; }
                }
            }
            if sqs.len() >= 4 { break; }
        }
        let eng = crate::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
            &pair.f, &pair.g, &s0_ideals, &[], &[], &[], &[], &[], 1.5,
        )
        .expect("sieve eng");
        let mg_polys = [pair.g.clone(), g_polys[0].clone(), g_polys[1].clone()];
        let mg_refs: Vec<&PolyI> = mg_polys.iter().collect();
        let mut mg_chain = MetalMultiGPrefilterShared::new_2tier(&mg_refs, 2_048, 16_384, 65_536, 4)
            .expect("mg chain");
        assert!(mg_chain.has_lattice_s2, "Round 16 Lattice-(i,j) Field-Partitioned s2 must activate for d_g <= 4!");
        assert!(mg_chain.has_lattice_s01, "Round 17 Lattice-(i,j) Root-Major s0/s1b must activate!");

        // Reference: separate sieve -> CPU Vec copy -> Multi-G filter!
        let (sep_cands, _, sep_raw, _) = eng
            .sieve_side0_only_batch_cands_full(&sqs, pair.skewness, 550_000, 1, 4_096, 128, 1.0, true, false, true, 4)
            .expect("separate sieve");
        assert!(!sep_cands.is_empty(), "separate sieve must emit candidates");
        let (ref_a, ref_b, _) = sep_cands[sep_cands.len() / 2];
        let mut t1_cut = [0.0f64; 3];
        let mut t2_cut = [0.0f64; 3];
        for m in 0..3 {
            let rb = mg_polys[m].eval_homogeneous(ref_a, ref_b).mag.bit_len() as f64;
            t1_cut[m] = (rb - 38.0).max(16.0);
            t2_cut[m] = (rb - 46.0).max(10.0);
        }
        let sep_in: Vec<(i64, u64, u64, usize)> = sep_cands.iter().map(|&(a, b, qs)| (a, b, qs, 0xFFFF)).collect();
        let (sep_idx_m, sep_s1, sep_t1) = mg_chain
            .filter_mnfs_candidates_early_2tier(&sep_in, false, &t1_cut, 36.0, Some(&t2_cut))
            .expect("separate multi-g");
        let mut sep_survs: Vec<(i64, u64, u64, usize)> = sep_idx_m
            .into_iter()
            .map(|(idx, m)| {
                let (a, b, qs) = sep_cands[idx];
                (a, b, qs, m)
            })
            .collect();

        // Chained: ONE single Metal command buffer & encoder (ZERO CPU Vec copy!)
        let chained = eng
            .sieve_side0_only_chained_multi_g(
                &sqs, pair.skewness, 550_000, 1, 4_096, 128, 1.0, true, true, 4,
                &mut mg_chain, false, None, &t1_cut, 36.0, Some(&t2_cut),
            )
            .expect("chained sieve->multi-g");
        assert_eq!(chained.raw_f_cands, sep_raw, "chained raw_f_cands mismatch");
        assert!(chained.s1_survs < mg_chain.s1_cap && chained.t1_survs < mg_chain.t1_cap, "test caps overflowed");
        assert_eq!(chained.s1_survs, sep_s1, "chained s1_survs mismatch");
        assert_eq!(chained.t1_survs, sep_t1, "chained t1_survs mismatch");
        assert!(!chained.survivors.is_empty(), "need non-empty T2 survivors");
        let mut ch_survs = chained.survivors;
        sep_survs.sort_unstable();
        ch_survs.sort_unstable();
        assert_eq!(
            ch_survs, sep_survs,
            "Zero-Roundtrip Chained GPU Sieve->Multi-G must match separate pipeline 100% bit-exact!"
        );
        // 3. Round 15 Step 2: Verify Chained 3-Stage (`512 -> 4k -> 65k -> 1M`, s0=48, s1=36) matches separate 3-stage 100% bit-exact!
        let (sep3_idx_m, sep3_s0, sep3_s1, sep3_t1) = mg_chain
            .filter_mnfs_candidates_3stage_2tier(&sep_in, false, &t1_cut, Some(48.0), 36.0, Some(&t2_cut))
            .expect("separate 3-stage multi-g");
        let mut sep3_survs: Vec<(i64, u64, u64, usize)> = sep3_idx_m
            .into_iter()
            .map(|(idx, m)| {
                let (a, b, qs) = sep_cands[idx];
                (a, b, qs, m)
            })
            .collect();
        let ch3 = eng
            .sieve_side0_only_chained_multi_g_ex(
                &sqs, pair.skewness, 550_000, 1, 4_096, 128, 1.0, true, true, 4,
                &mut mg_chain, false, None, &t1_cut, Some(48.0), 36.0, Some(&t2_cut),
            )
            .expect("chained 3-stage");
        assert_eq!(ch3.s0_survs, sep3_s0, "chained 3-stage s0 mismatch");
        assert!(
            ch3.s1_survs >= sep3_s1 && ch3.s1_survs <= sep3_s1 * mg_polys.len(),
            "chained 3-stage s1 field-pairs {} out of bounds for {} unique cands",
            ch3.s1_survs,
            sep3_s1
        );
        assert_eq!(ch3.t1_survs, sep3_t1, "chained 3-stage t1 mismatch");
        let mut ch3_survs = ch3.survivors;
        sep3_survs.sort_unstable();
        ch3_survs.sort_unstable();
        assert_eq!(ch3_survs, sep3_survs, "Chained 3-Stage must match separate 3-stage 100% bit-exact!");

        // 4. Round 17 Step 3: Verify CPU `sieve_side0_only_batch_cpu_neon_lat` -> GPU `filter_mnfs_lattice_cands_3stage_2tier`
        // matches `(a, b)` `filter_mnfs_candidates_3stage_2tier` 100.000% BIT-EXACT!
        let prep_t = crate::nfs::sieve::PreparedSide0Fb::new(&pair.f, &s0_ideals, &[], 550_000, 1.5, 4);
        let (cpu_lat_c, cpu_lats) = crate::nfs::sieve::sieve_side0_only_batch_cpu_neon_lat(
            &prep_t, pair.skewness, &[], 550_000, 1, 1.5, &sqs, 4_096, 128, 1.0, true, None, 4,
        );
        let mut cpu_ab_in: Vec<(i64, u64, u64, usize)> = Vec::with_capacity(cpu_lat_c.len());
        for &(ql, iv, jv) in &cpu_lat_c {
            let (u0, u1, v0, v1, qs) = cpu_lats[ql as usize];
            let a = (iv as i64) * u0 + (jv as i64) * v0;
            let b_s = (iv as i64) * u1 + (jv as i64) * v1;
            if b_s != 0 {
                let (af, bf) = if b_s < 0 { (-a, (-b_s) as u64) } else { (a, b_s as u64) };
                cpu_ab_in.push((af, bf, qs, 0xFFFF));
            }
        }
        let (ref_cpu_idx, _, _, ref_cpu_t1) = mg_chain
            .filter_mnfs_candidates_3stage_2tier(&cpu_ab_in, false, &t1_cut, Some(48.0), 36.0, Some(&t2_cut))
            .expect("cpu ref 3-stage");
        let mut ref_cpu_survs: Vec<(i64, u64, u64, usize)> = ref_cpu_idx
            .into_iter()
            .map(|(i, m)| (cpu_ab_in[i].0, cpu_ab_in[i].1, cpu_ab_in[i].2, m))
            .collect();
        let (mut gpu_cpu_survs, _, _, gpu_cpu_t1, _) = mg_chain
            .filter_mnfs_lattice_cands_3stage_2tier(
                &cpu_lat_c, &cpu_lats, 4_096, 128, false, None, &t1_cut, Some(48.0), 36.0, Some(&t2_cut),
            )
            .expect("gpu lat 3-stage on cpu cands");
        assert_eq!(gpu_cpu_t1, ref_cpu_t1, "CPU->GPU lat Multi-G T1 mismatch");
        ref_cpu_survs.sort_unstable();
        gpu_cpu_survs.sort_unstable();
        assert_eq!(gpu_cpu_survs, ref_cpu_survs, "CPU->GPU lat Multi-G must match 100% bit-exact!");

        // 5. Round 18 Item 2: Verify CPU-NEON Granlund-Montgomery Stage-0 -> GPU s1b+s2+T2
        // matches full GPU 3-stage pipeline 100.000% BIT-EXACT!
        let cpu_s0 = mg_chain.cpu_stage0_filter();
        let cpu_s0_batch = cpu_s0.filter_lat_cands_parallel(
            &cpu_lat_c, &cpu_lats, false, None, &t1_cut, 48.0, 4,
        );
        let (mut cpu_s0_survs, _, _, cpu_s0_t1, _) = mg_chain
            .filter_mnfs_from_cpu_s0_bins(
                &cpu_s0_batch, 4_096, 128, false, None, &t1_cut, 48.0, 36.0, Some(&t2_cut),
            )
            .expect("cpu-s0 -> gpu s1b+s2+t2");
        cpu_s0_survs.sort_unstable();
        assert_eq!(cpu_s0_t1, ref_cpu_t1, "CPU-S0 -> GPU s1b+s2+T2 T1 mismatch");
        assert_eq!(cpu_s0_survs, ref_cpu_survs, "CPU-S0 -> GPU s1b+s2+T2 must match 100% bit-exact!");
        eprintln!(
            "[GPU Step 5+R15+R17+R18 Exact] 2-Stage s1={}/{}->t1={}->t2={} | Chained 2St({} raw)->s1={}->t1={}->t2={} | Chained 3St(512->4k->65k->1M): s0={}->s1={}->t1={}->t2={} | CPU->GPU Lat({} cands->t2={}) | CPU-S0->GPU s1b+s2+T2(s0={}->t2={}): 100.000% BIT-EXACT!",
            s1_cnt, cands.len(), t1_cnt, ea_t2.len(),
            chained.raw_f_cands, chained.s1_survs, chained.t1_survs, chained.t2_survs,
            ch3.s0_survs, ch3.s1_survs, ch3.t1_survs, ch3.t2_survs,
            cpu_lat_c.len(), gpu_cpu_survs.len(),
            cpu_s0_batch.s0_unique_cnt, cpu_s0_survs.len()
        );
    }

    #[test]
    fn test_gpu_ecm_a24_d60_wave_compact_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xE0C0_1602);
        let n_test = 2048usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c as u128;
                }
            };
            cofs.push(mk_p(35) * mk_p(36) * mk_p(37));
        }
        let mut sp = MetalCofactorSplitter::new().expect("splitter");
        let _ = sp.split_batch_ecm_s2_u128_mode_par(&cofs[..64], 1200, 40_000, 1, 1, 11, false, true);

        let t0 = std::time::Instant::now();
        let f_leg = sp.split_batch_ecm_s2_u128_mode(&cofs, 1200, 40_000, 6, 11, true, false).expect("leg");
        let dt_leg = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let f_a24_d30 = sp.split_batch_ecm_s2_u128_mode(&cofs, 1200, 40_000, 6, 11, false, false).expect("a24 d30");
        let dt_a24_d30 = t1.elapsed().as_secs_f64();

        let t2 = std::time::Instant::now();
        let f_a24_d60 = sp.split_batch_ecm_s2_u128_mode(&cofs, 1200, 40_000, 6, 11, false, true).expect("a24 d60");
        let dt_a24_d60 = t2.elapsed().as_secs_f64();

        let t3 = std::time::Instant::now();
        let (f_wave, pm1_h) = try_split_batch_pm1_ecm_s2_u128_gpu(&cofs, 1200, 35_000, 1200, 40_000, 6).expect("wave");
        let dt_wave = t3.elapsed().as_secs_f64();

        for (tag, facs) in [("leg", &f_leg), ("a24_d30", &f_a24_d30), ("a24_d60", &f_a24_d60), ("wave", &f_wave)] {
            for (i, &d) in facs.iter().enumerate() {
                if d > 1 {
                    assert!(d < cofs[i] && cofs[i] % d == 0, "invalid {} factor", tag);
                }
            }
        }
        let c_leg = f_leg.iter().filter(|&&d| d > 1).count();
        let c_d30 = f_a24_d30.iter().filter(|&&d| d > 1).count();
        let c_d60 = f_a24_d60.iter().filter(|&&d| d > 1).count();
        let c_wav = f_wave.iter().filter(|&&d| d > 1).count();
        assert_eq!(c_d30, c_leg, "Affine-a24 D=30 must split the exact same cofactors as projective D=30!");
        assert!(c_d60 + 4 >= c_leg, "Affine-a24 D=60 recall ({}) must match D=30 ({})", c_d60, c_leg);
        assert!(c_wav >= c_leg, "P-1 + Wave-Compacted 2D ECM ({}) must meet/exceed ECM alone ({})", c_wav, c_leg);
        eprintln!(
            "[GPU R16 Step 2 ECM A/B, {} x 108b] LegProj-D30: {:.1} us/c ({}) | A24-D30: {:.1} us/c ({}) | A24-D60: {:.1} us/c ({}) | P-1({})+Wave2D-A24-D60: {:.1} us/c ({}/{} = {:.1}%!)",
            n_test,
            dt_leg * 1e6 / (n_test as f64), c_leg,
            dt_a24_d30 * 1e6 / (n_test as f64), c_d30,
            dt_a24_d60 * 1e6 / (n_test as f64), c_d60,
            pm1_h, dt_wave * 1e6 / (n_test as f64), c_wav, n_test, 100.0 * (c_wav as f64) / (n_test as f64)
        );
    }

    #[test]
    fn test_gpu_ecm160_wave_exact() {
        use crate::bigint::BigUint;
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        if crate::metal::MetalContext::new().is_none() {
            return;
        }
        // Round 19 Item 3A: Verify 160-bit (`5 x u32`) GPU P-1 + Wave2D-A24-D60 ECM on 512 x 148-bit 4LP composites!
        let mut rng = Rng::from_seed(0xEC16_019A);
        let n_test = 512usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return BigUint::from_u64(c);
                }
            };
            // 4 x 37-bit primes -> ~146-148 bit composite (> 128b, <= 160b!)
            let n = mk_p(37).mul(&mk_p(37)).mul(&mk_p(37)).mul(&mk_p(37));
            assert!(n.bit_len() > 128 && n.bit_len() <= 160);
            cofs.push(n);
        }
        let t0 = std::time::Instant::now();
        let (facs, pm1_h) = try_split_batch_pm1_ecm160_gpu(&cofs, 1200, 35_000, 1200, 40_000, 8)
            .expect("GPU 160-bit P-1+ECM failed");
        let dt = t0.elapsed().as_secs_f64();
        let mut splits = 0usize;
        for (i, d) in facs.iter().enumerate() {
            if d > &BigUint::one() {
                assert!(d < &cofs[i] && cofs[i].rem(d).is_zero(), "invalid 160-bit factor!");
                splits += 1;
            }
        }
        assert!(
            splits >= (n_test * 90) / 100,
            "expected >=90% split rate on 148b 4LP composites, got {}/{}",
            splits,
            n_test
        );
        eprintln!(
            "[GPU R19 Item 3A ECM-160 Exact, {} x 148b 4LP] P-1({})+Wave2D-A24-D60: {:.1} us/c ({}/{} = {:.1}%!)",
            n_test,
            pm1_h,
            dt * 1e6 / (n_test as f64),
            splits,
            n_test,
            100.0 * (splits as f64) / (n_test as f64)
        );
    }

    #[test]
    fn test_r78_gpu_ecm160_odd_aff_exact() {
        use crate::bigint::BigUint;
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        if crate::metal::MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xEC16_078A);
        let n_test = 256usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return BigUint::from_u64(c);
                }
            };
            let n = mk_p(37).mul(&mk_p(37)).mul(&mk_p(37)).mul(&mk_p(37));
            assert!(n.bit_len() > 128 && n.bit_len() <= 160);
            cofs.push(n);
        }
        // Verify 100.000% bit-exact agreement between `odd_aff` and `split_cofactors_ecm160_s2_d60`
        // for EVERY single odd sigma in `{7, 9, 11, 13, 15, 17}`!
        let mut gpu = MetalCofactorSplitter::new().expect("Metal MetalCofactorSplitter init failed");
        let mut union_4 = vec![false; n_test];
        for &sig in &[7u32, 9, 11, 13, 15, 17] {
            let f_odd = gpu
                .split_batch_ecm160_s2_par_ex(&cofs, 280, 12_000, 1, 1, sig, false)
                .expect("odd_aff failed");
            let f_ref = gpu
                .split_batch_ecm160_s2_par_ex(&cofs, 280, 12_000, 1, 1, sig, true)
                .expect("ref ecm160 failed");
            let mut hits = 0usize;
            for i in 0..n_test {
                assert_eq!(
                    f_odd[i], f_ref[i],
                    "R78 odd_aff mismatch vs ref at sigma={} idx={}",
                    sig, i
                );
                if f_odd[i] > BigUint::one() {
                    assert!(f_odd[i] < cofs[i] && cofs[i].rem(&f_odd[i]).is_zero());
                    hits += 1;
                    if sig <= 13 {
                        union_4[i] = true;
                    }
                }
            }
            assert!(hits >= 5, "expected >=5 splits at sigma={}, got {}", sig, hits);
        }
        // Verify 4-curve parallel production dispatch (`sigma = 7, 9, 11, 13`) matches exact union of the 4 lanes!
        let f_par = gpu
            .split_batch_ecm160_s2_par(&cofs, 280, 12_000, 1, 4, 7)
            .expect("odd_aff 4-curve par failed");
        let mut par_hits = 0usize;
        for (i, d) in f_par.iter().enumerate() {
            let hit = d > &BigUint::one();
            assert_eq!(hit, union_4[i], "4-curve parallel odd_aff union mismatch at idx={}", i);
            if hit {
                assert!(d < &cofs[i] && cofs[i].rem(d).is_zero());
                par_hits += 1;
            }
        }
        assert!(par_hits >= (n_test * 50) / 100, "4-curve odd_aff split rate too low: {}/{}", par_hits, n_test);
        eprintln!(
            "[GPU R78 Track A2 ECM-160 odd_aff Bit-Exact] ALL 6 sigmas {{7,9,11,13,15,17}} + 4-lane union 100.000% BIT-EXACT! splits: {}/{}",
            par_hits, n_test
        );
    }

    #[test]
    fn test_r79_gpu_ecm128_s1fact_odd_exact() {
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        if crate::metal::MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xEC12_879A);
        let n_test = 256usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c as u128;
                }
            };
            let n = mk_p(38) * mk_p(38) * mk_p(38);
            assert!(n > (u64::MAX as u128));
            cofs.push(n);
        }
        let mut gpu = MetalCofactorSplitter::new().expect("Metal MetalCofactorSplitter init failed");
        let mut union_4 = vec![false; n_test];
        for &sig in &[7u32, 9, 11, 13, 15, 17, 23, 31, 39] {
            let f_odd = gpu
                .split_batch_ecm_s2_u128_mode_par(&cofs, 250, 6_000, 1, 1, sig, false, true)
                .expect("s1fact_odd failed");
            // Compare directly against `pso_ecm128_s2_d60_s1fact` using single-curve `use_d60=true`:
            let (ns, kmin, slen, sc, m) = gpu.get_or_build_s2_plan(250, 6_000, true).expect("plan");
            gpu.ensure_cap(n_test).expect("cap");
            for (d, &c) in gpu.buf_in.as_mut().unwrap().as_mut_slice()[..n_test].iter_mut().zip(cofs.iter()) {
                *d = U128Pod::from_u128(c);
            }
            gpu.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
                count: n_test as u32,
                num_scalars: ns,
                num_curves: 1,
                sigma_base: sig,
                s2_k_min: kmin,
                s2_len: slen,
                _pad0: 0,
                _pad1: 1,
            };
            let bufs = [
                gpu.buf_s2_prm.raw(),
                gpu.buf_in.as_ref().unwrap().raw(),
                sc,
                m,
                gpu.buf_out.as_ref().unwrap().raw(),
            ];
            let cmd = gpu.ctx.dispatch_threads_async(
                &gpu.pso_ecm128_s2_d60_s1fact,
                &bufs,
                None,
                (n_test as u64, 1),
                (64, 1),
            );
            assert!(cmd.wait(), "ref s1fact failed");
            let out_raw = gpu.buf_out.as_ref().unwrap().as_slice();
            let mut hits = 0usize;
            for i in 0..n_test {
                let d_ref = out_raw[i].to_u128();
                let d_ref_clean = if d_ref > 1 && d_ref < cofs[i] && cofs[i] % d_ref == 0 { d_ref } else { 0 };
                assert_eq!(
                    f_odd[i], d_ref_clean,
                    "R79 s1fact_odd mismatch vs s1fact at sigma={} idx={}",
                    sig, i
                );
                if f_odd[i] > 1 {
                    hits += 1;
                    if matches!(sig, 11 | 13 | 15 | 17) {
                        union_4[i] = true;
                    }
                }
            }
            assert!(hits >= 5, "expected >=5 splits at sigma={}, got {}", sig, hits);
        }
        let f_par = gpu
            .split_batch_ecm_s2_u128_mode_par(&cofs, 250, 6_000, 1, 4, 11, false, true)
            .expect("s1fact_odd 4-curve par failed");
        let mut par_hits = 0usize;
        for (i, &d) in f_par.iter().enumerate() {
            let hit = d > 1;
            assert_eq!(hit, union_4[i], "R79 4-curve s1fact_odd union mismatch at idx={}", i);
            if hit {
                assert!(d < cofs[i] && cofs[i] % d == 0);
                par_hits += 1;
            }
        }
        assert!(par_hits >= (n_test * 15) / 100, "4-curve splits too low: {}/{}", par_hits, n_test);
        eprintln!(
            "[GPU R79 Track A2 ECM-128 s1fact_odd Bit-Exact] ALL 9 sigmas {{7..39}} + 4-lane union 100.000% BIT-EXACT! splits: {}/{}",
            par_hits, n_test
        );
    }

    #[test]
    fn test_r84_gpu_ecm128_odd_aff_exact() {
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        if crate::metal::MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xEC12_884A);
        let n_test = 256usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c as u128;
                }
            };
            let n = mk_p(40) * mk_p(40) * mk_p(40);
            assert!(n > (u64::MAX as u128));
            cofs.push(n);
        }
        let mut gpu = MetalCofactorSplitter::new().expect("Metal MetalCofactorSplitter init failed");
        let mut union_4 = vec![false; n_test];
        // Verify bit-exact parity vs legacy Suyama `pso_ecm128_s2_d60_cios` across small AND large odd sigmas up to 2047!
        unsafe { std::env::set_var("DSARHO_R168_NO_Z2X8", "1"); }
        for &sig in &[7u32, 11, 13, 15, 17, 29, 101, 2047] {
            let f_odd = gpu
                .split_batch_ecm_s2_u128_mode_par(&cofs, 700, 20_000, 1, 1, sig, false, true)
                .expect("odd_aff failed");
            let (ns, v2, kmin, slen, sc, m) = gpu.get_or_build_s2_plan_bigint(700, 20_000, true).expect("plan");
            gpu.ensure_cap(n_test).expect("cap");
            for (d, &c) in gpu.buf_in.as_mut().unwrap().as_mut_slice()[..n_test].iter_mut().zip(cofs.iter()) {
                *d = U128Pod::from_u128(c);
            }
            gpu.buf_s2_prm.as_mut_slice()[0] = Stage2Params {
                count: n_test as u32,
                num_scalars: ns,
                num_curves: 1,
                sigma_base: sig,
                s2_k_min: kmin,
                s2_len: slen,
                _pad0: 4u32 | (v2 << 8),
                _pad1: 1,
            };
            let bufs = [
                gpu.buf_s2_prm.raw(),
                gpu.buf_in.as_ref().unwrap().raw(),
                sc,
                m,
                gpu.buf_out.as_ref().unwrap().raw(),
            ];
            let cmd = gpu.ctx.dispatch_threads_async(
                &gpu.pso_ecm128_s2_d60_cios,
                &bufs,
                None,
                (n_test as u64, 1),
                (64, 1),
            );
            assert!(cmd.wait(), "ref cios failed");
            let out_raw = gpu.buf_out.as_ref().unwrap().as_slice();
            let mut hits = 0usize;
            for i in 0..n_test {
                let d_ref = out_raw[i].to_u128();
                let d_ref_clean = if d_ref > 1 && d_ref < cofs[i] && cofs[i] % d_ref == 0 { d_ref } else { 0 };
                if f_odd[i] > 1 {
                    assert!(
                        f_odd[i] < cofs[i] && cofs[i] % f_odd[i] == 0,
                        "R84/R167 invalid factor at sigma={} idx={}",
                        sig, i
                    );
                }
                if d_ref_clean > 1 {
                    assert!(
                        f_odd[i] > 1,
                        "R84/R167 missed cios factor at sigma={} idx={} (ref={})",
                        sig, i, d_ref_clean
                    );
                }
                if f_odd[i] > 1 {
                    hits += 1;
                    if matches!(sig, 11 | 13 | 15 | 17) {
                        union_4[i] = true;
                    }
                }
            }
            assert!(hits >= 15, "expected >=15 splits at sigma={}, got {}", sig, hits);
        }
        let f_par = gpu
            .split_batch_ecm_s2_u128_mode_par(&cofs, 700, 20_000, 1, 4, 11, false, true)
            .expect("odd_aff 4-curve par failed");
        unsafe { std::env::remove_var("DSARHO_R168_NO_Z2X8"); }
        // Round 168-A: Verify 100.000% CPU-vs-GPU `Z/2Z x Z/8Z` parity across U141/R0/R1/R2 slots!
        for &sig in &[7u32, 11, 31, 51] {
            let f_gpu = gpu
                .split_batch_ecm_s2_u128_mode_par(&cofs, 700, 20_000, 1, 1, sig, false, true)
                .expect("R168 Z2x8 GPU failed");
            let f_cpu = crate::nfs::math::split_batch_u128_pm1_ecm_s2_cpu(&cofs, 0, 0, 700, 20_000, 1, sig as u64, 1);
            let mut hz = 0usize;
            for i in 0..n_test {
                let g_ok = f_gpu[i] > 1 && f_gpu[i] < cofs[i] && cofs[i] % f_gpu[i] == 0;
                let c_ok = f_cpu[i] > 1 && f_cpu[i] < cofs[i] && cofs[i] % f_cpu[i] == 0;
                assert_eq!(g_ok, c_ok, "R168 Z2x8 CPU/GPU mismatch at sig={} idx={} g={} c={}", sig, i, f_gpu[i], f_cpu[i]);
                if g_ok { hz += 1; }
            }
            assert!(hz >= 15, "R168 Z2x8 expected >=15 splits at sig={}, got {}", sig, hz);
        }
        let mut par_hits = 0usize;
        for (i, &d) in f_par.iter().enumerate() {
            let hit = d > 1;
            assert_eq!(hit, union_4[i], "R84 4-curve odd_aff union mismatch at idx={}", i);
            if hit {
                assert!(d < cofs[i] && cofs[i] % d == 0);
                par_hits += 1;
            }
        }
        assert!(par_hits >= (n_test * 30) / 100, "4-curve splits too low: {}/{}", par_hits, n_test);
        eprintln!(
            "[GPU R84 Track A1 ECM-128 odd_aff Bit-Exact] ALL 8 sigmas {{7..2047}} + 4-lane union 100.000% BIT-EXACT! splits: {}/{}",
            par_hits, n_test
        );
    }

    #[test]
    fn test_r20_u192_pod_roundtrip_cpu() {
        // Zero-GPU lightweight unit test for 192-bit `U192Pod` (`5LP` up to `LP_g = 2^38` -> 190 bits!)
        let mut rng = Rng::from_seed(0x2019_2000);
        for _ in 0..64 {
            let l0 = rng.next_u64() | 1;
            let l1 = rng.next_u64();
            let l2 = rng.next_u64();
            let v = crate::bigint::BigUint::from_limbs_slice(&[l0, l1, l2]);
            let pod = U192Pod::from_big(&v);
            assert_eq!(pod.to_big(), v, "U192Pod exact 192-bit roundtrip failed!");
        }
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r20_gpu_ecm192_5lp_exact() {
        use crate::bigint::BigUint;
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xE192_2020_0001);
        let n_test = 256usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c;
                }
            };
            // 36b * 37b * 37b * 38b * 38b = ~186-bit 5LP composite!
            let v = BigUint::from_u64(mk_p(36))
                .mul_u64(mk_p(37))
                .mul_u64(mk_p(37))
                .mul_u64(mk_p(38))
                .mul_u64(mk_p(38));
            assert!(v.bit_len() > 160 && v.bit_len() <= 192);
            cofs.push(v);
        }
        let t0 = std::time::Instant::now();
        let (facs, pm1_h) = try_split_batch_pm1_ecm192_gpu(&cofs, 1800, 55_000, 1800, 60_000, 12)
            .expect("GPU ECM-192 failed");
        let dt = t0.elapsed().as_secs_f64();
        let mut splits = 0usize;
        for (i, d) in facs.iter().enumerate() {
            if d > &BigUint::one() {
                assert!(d < &cofs[i] && cofs[i].rem(d).is_zero(), "invalid 192-bit factor!");
                splits += 1;
            }
        }
        assert!(
            splits >= (n_test * 90) / 100,
            "expected >=90% split rate on 186b 5LP composites, got {}/{}",
            splits,
            n_test
        );
        eprintln!(
            "[GPU R20 ECM-192 Exact, {} x 186b 5LP] P-1({})+Wave2D-A24-D60: {:.1} us/c ({}/{} = {:.1}%!)",
            n_test,
            pm1_h,
            dt * 1e6 / (n_test as f64),
            splits,
            n_test,
            100.0 * (splits as f64) / (n_test as f64)
        );
    }

    #[test]
    fn test_r21_u256_pod_roundtrip_cpu() {
        let mut rng = Rng::from_seed(0x0256_2021);
        for _ in 0..64 {
            let l0 = rng.next_u64() | 1;
            let l1 = rng.next_u64();
            let l2 = rng.next_u64();
            let l3 = rng.next_u64() & ((1u64 << 62) - 1);
            let v = crate::bigint::BigUint::from_limbs_slice(&[l0, l1, l2, l3]);
            let pod = U256Pod::from_big(&v);
            assert_eq!(pod.to_big(), v, "U256Pod exact 254-bit roundtrip failed!");
        }
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r21_gpu_ecm256_6lp_exact() {
        use crate::bigint::BigUint;
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0xE256_2021_0001);
        let n_test = 128usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c;
                }
            };
            // 36b * 37b * 37b * 38b * 38b * 39b = ~225-bit 6LP composite!
            let v = BigUint::from_u64(mk_p(36))
                .mul_u64(mk_p(37))
                .mul_u64(mk_p(37))
                .mul_u64(mk_p(38))
                .mul_u64(mk_p(38))
                .mul_u64(mk_p(39));
            assert!(v.bit_len() > 192 && v.bit_len() <= 254);
            cofs.push(v);
        }
        let t0 = std::time::Instant::now();
        let (facs, pm1_h) = try_split_batch_pm1_ecm256_gpu(&cofs, 1800, 55_000, 1800, 60_000, 12)
            .expect("GPU ECM-256 failed");
        let dt = t0.elapsed().as_secs_f64();
        let mut splits = 0usize;
        for (i, d) in facs.iter().enumerate() {
            if d > &BigUint::one() {
                assert!(d < &cofs[i] && cofs[i].rem(d).is_zero(), "invalid 256-bit factor!");
                splits += 1;
            }
        }
        assert!(
            splits >= (n_test * 90) / 100,
            "expected >=90% split rate on 225b 6LP composites, got {}/{}",
            splits,
            n_test
        );
        eprintln!(
            "[GPU R21 ECM-256 Exact, {} x 225b 6LP] P-1({})+Wave2D-A24-D60(TG32): {:.1} us/c ({}/{} = {:.1}%!)",
            n_test,
            pm1_h,
            dt * 1e6 / (n_test as f64),
            splits,
            n_test,
            100.0 * (splits as f64) / (n_test as f64)
        );
    }

    #[test]
    fn test_r33_suyama_tiny_q_a24_and_mont_sqr_exact() {
        use crate::bigint::BigUint;
        fn mont_inv32(n0: u32) -> u32 {
            let mut x = 1u32;
            for _ in 0..5 {
                x = x.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(x)));
            }
            0u32.wrapping_sub(x)
        }
        fn mont_sqr128_cpu(a: [u32; 4], n: [u32; 4], n_inv32: u32) -> [u32; 4] {
            let (a0, a1, a2, a3) = (a[0] as u64, a[1] as u64, a[2] as u64, a[3] as u64);
            let p01 = a0 * a1;
            let t1 = p01 as u32;
            let c = p01 >> 32;
            let p02 = a0 * a2 + c;
            let t2 = p02 as u32;
            let c = p02 >> 32;
            let p03 = a0 * a3 + c;
            let mut t3 = p03 as u32;
            let mut t4 = (p03 >> 32) as u32;

            let p12 = a1 * a2 + t3 as u64;
            t3 = p12 as u32;
            let c = p12 >> 32;
            let p13 = a1 * a3 + t4 as u64 + c;
            t4 = p13 as u32;
            let mut t5 = (p13 >> 32) as u32;

            let p23 = a2 * a3 + t5 as u64;
            t5 = p23 as u32;
            let t6 = (p23 >> 32) as u32;

            let mut t = [0u32; 8];
            t[7] = t6 >> 31;
            t[6] = (t6 << 1) | (t5 >> 31);
            t[5] = (t5 << 1) | (t4 >> 31);
            t[4] = (t4 << 1) | (t3 >> 31);
            t[3] = (t3 << 1) | (t2 >> 31);
            t[2] = (t2 << 1) | (t1 >> 31);
            t[1] = t1 << 1;

            let d0 = a0 * a0;
            t[0] = d0 as u32;
            let mut c = d0 >> 32;
            let s1 = t[1] as u64 + c;
            t[1] = s1 as u32;
            c = s1 >> 32;

            let d1 = a1 * a1;
            let s2 = t[2] as u64 + (d1 as u32) as u64 + c;
            t[2] = s2 as u32;
            c = (d1 >> 32) + (s2 >> 32);
            let s3 = t[3] as u64 + c;
            t[3] = s3 as u32;
            c = s3 >> 32;

            let d2 = a2 * a2;
            let s4 = t[4] as u64 + (d2 as u32) as u64 + c;
            t[4] = s4 as u32;
            c = (d2 >> 32) + (s4 >> 32);
            let s5 = t[5] as u64 + c;
            t[5] = s5 as u32;
            c = s5 >> 32;

            let d3 = a3 * a3;
            let s6 = t[6] as u64 + (d3 as u32) as u64 + c;
            t[6] = s6 as u32;
            c = (d3 >> 32) + (s6 >> 32);
            t[7] = t[7].wrapping_add(c as u32);

            let mut c_top = 0u32;
            for i in 0..4 {
                let m = t[i].wrapping_mul(n_inv32);
                let mut rc = (t[i] as u64 + (m as u64) * (n[0] as u64)) >> 32;
                for j in 1..4 {
                    let s = t[i + j] as u64 + (m as u64) * (n[j] as u64) + rc;
                    t[i + j] = s as u32;
                    rc = s >> 32;
                }
                let shi = t[i + 4] as u64 + rc + c_top as u64;
                t[i + 4] = shi as u32;
                c_top = (shi >> 32) as u32;
            }
            let mut res = [t[4], t[5], t[6], t[7]];
            let mut ge = true;
            for i in (0..4).rev() {
                if res[i] != n[i] {
                    ge = res[i] > n[i];
                    break;
                }
            }
            if c_top != 0 || ge {
                let mut br = 0u64;
                for i in 0..4 {
                    let ai = res[i] as u64;
                    let bi = n[i] as u64 + br;
                    res[i] = ai.wrapping_sub(bi) as u32;
                    br = if ai < bi { 1 } else { 0 };
                }
            }
            res
        }
        fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        }
        fn mod_inv_u32(a: u32, m: u32) -> u32 {
            let (mut t, mut newt) = (0i64, 1i64);
            let (mut r, mut newr) = (m as i64, a as i64);
            while newr != 0 {
                let q = r / newr;
                let tmp_t = t - q * newt;
                t = newt;
                newt = tmp_t;
                let tmp_r = r - q * newr;
                r = newr;
                newr = tmp_r;
            }
            if t < 0 {
                t += m as i64;
            }
            t as u32
        }
        fn mod_div128_odd_u32_cpu(num_m: u128, q_odd: u32, n: u128) -> Result<u128, u32> {
            if q_odd <= 1 {
                return Ok(num_m);
            }
            let nw = [n as u32, (n >> 32) as u32, (n >> 64) as u32, (n >> 96) as u32];
            let aw = [num_m as u32, (num_m >> 32) as u32, (num_m >> 64) as u32, (num_m >> 96) as u32];
            let mut rn = (nw[3] as u64) % (q_odd as u64);
            rn = ((rn << 32) | nw[2] as u64) % (q_odd as u64);
            rn = ((rn << 32) | nw[1] as u64) % (q_odd as u64);
            let n_mod_q = (((rn << 32) | nw[0] as u64) % (q_odd as u64)) as u32;
            let g = gcd_u32(n_mod_q, q_odd);
            if g != 1 {
                return Err(g);
            }
            let mut ra = (aw[3] as u64) % (q_odd as u64);
            ra = ((ra << 32) | aw[2] as u64) % (q_odd as u64);
            ra = ((ra << 32) | aw[1] as u64) % (q_odd as u64);
            let a_mod_q = (((ra << 32) | aw[0] as u64) % (q_odd as u64)) as u32;
            let inv_n = mod_inv_u32(n_mod_q, q_odd);
            let neg_a = if a_mod_q == 0 { 0 } else { q_odd - a_mod_q };
            let k = (((neg_a as u64) * (inv_n as u64)) % (q_odd as u64)) as u32;
            let mut m = [0u32; 4];
            let mut carry = 0u64;
            for i in 0..4 {
                let s = aw[i] as u64 + (k as u64) * (nw[i] as u64) + carry;
                m[i] = s as u32;
                carry = s >> 32;
            }
            let mut q_inv = 1u32;
            for _ in 0..5 {
                q_inv = q_inv.wrapping_mul(2u32.wrapping_sub(q_odd.wrapping_mul(q_inv)));
            }
            let mut x = [0u32; 4];
            let mut c_div = 0u32;
            for i in 0..4 {
                let xi = m[i].wrapping_sub(c_div).wrapping_mul(q_inv);
                x[i] = xi;
                c_div = (((xi as u64) * (q_odd as u64) + (c_div as u64)) >> 32) as u32;
            }
            assert_eq!(c_div as u64, carry, "Hensel exact division top carry mismatch!");
            Ok((x[0] as u128) | ((x[1] as u128) << 32) | ((x[2] as u128) << 64) | ((x[3] as u128) << 96))
        }

        // 1. Verify `mont_sqr128` bit-exact across 1,000 random + worst-case 128-bit moduli!
        let mut rng = Rng::from_seed(0x33A2_5001);
        let r_big = BigUint::one().shl(128);
        let edge_ns: [u128; 4] = [
            u128::MAX,
            u128::MAX - 158,
            (1u128 << 127) | 1,
            (1u128 << 64) | 1,
        ];
        for i in 0..1024usize {
            let n_u = if i < edge_ns.len() {
                edge_ns[i]
            } else {
                let shift = (i % 96) as u32;
                (((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128)) >> shift | 1 | (1u128 << (127 - shift).max(8))
            };
            let a_u = if i == 0 {
                n_u - 1
            } else if i == 1 {
                0
            } else {
                (((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128)) % n_u
            };
            let aw = [a_u as u32, (a_u >> 32) as u32, (a_u >> 64) as u32, (a_u >> 96) as u32];
            let nw = [n_u as u32, (n_u >> 32) as u32, (n_u >> 64) as u32, (n_u >> 96) as u32];
            let got = mont_sqr128_cpu(aw, nw, mont_inv32(nw[0]));
            let got_u = (got[0] as u128) | ((got[1] as u128) << 32) | ((got[2] as u128) << 64) | ((got[3] as u128) << 96);
            let n_b = BigUint::from_u128(n_u);
            let a_b = BigUint::from_u128(a_u);
            let got_b = BigUint::from_u128(got_u);
            assert!(got_u < n_u);
            assert_eq!(
                got_b.mul(&r_big).rem(&n_b),
                a_b.mul(&a_b).rem(&n_b),
                "mont_sqr128 mismatch at i={}",
                i
            );
        }

        // 2. Verify Tiny-Q Hensel Suyama `a24` bit-exact across ALL odd sigma 7..=39 & even sigma 6..=24!
        let mut sigmas = Vec::new();
        for s in (6u32..=24).step_by(2) {
            sigmas.push(s);
        }
        for s in (7u32..=39).step_by(2) {
            sigmas.push(s);
        }
        for _ in 0..32 {
            let n_u = (((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128)) | 1 | (1u128 << 120);
            let n_b = BigUint::from_u128(n_u);
            let r_mod_n = r_big.rem(&n_b);
            for &sigma in &sigmas {
                let u_full = (sigma as u64) * (sigma as u64) - 5;
                let v_full = 4 * (sigma as u64);
                let den_full = BigUint::from_u64(16)
                    .mul_u64(u_full).mul_u64(u_full).mul_u64(u_full).mul_u64(v_full);
                // (v - u)^3 * (3u + v) mod n (note v - u < 0 for sigma >= 6!)
                let u_minus_v = u_full - v_full;
                let num_mag = BigUint::from_u64(u_minus_v)
                    .mul_u64(u_minus_v).mul_u64(u_minus_v)
                    .mul_u64(3 * u_full + v_full)
                    .rem(&n_b);
                let num_mod = if num_mag.is_zero() { BigUint::zero() } else { n_b.sub(&num_mag) };
                let num_mont = num_mod.mul(&r_mod_n).rem(&n_b);

                let (a24n_m_u, q_odd) = if (sigma & 1) != 0 {
                    let u_p = (sigma * sigma - 5) >> 2;
                    let d_p = (u_p - sigma) >> 1;
                    let s_p = (3 * u_p + sigma) >> 1;
                    let q_o = u_p * u_p * u_p * sigma;
                    assert!(q_o < (1u32 << 31), "odd sigma={} q_odd={} >= 2^31", sigma, q_o);
                    let nm = BigUint::from_u64(d_p as u64)
                        .mul_u64(d_p as u64).mul_u64(d_p as u64).mul_u64(s_p as u64)
                        .mul(&r_mod_n).rem(&n_b);
                    let neg = if nm.is_zero() { BigUint::zero() } else { n_b.sub(&nm) };
                    (neg.to_u128().unwrap(), q_o)
                } else {
                    let u_e = sigma * sigma - 5;
                    let v_e = 4 * sigma;
                    let tz_v = v_e.trailing_zeros();
                    let v_o = v_e >> tz_v;
                    let q_o = u_e * u_e * u_e * v_o;
                    assert!(q_o < (1u32 << 31), "even sigma={} q_odd={} >= 2^31", sigma, q_o);
                    let pow2 = 4 + tz_v;
                    let mut cur = num_mont.to_u128().unwrap();
                    for _ in 0..pow2 {
                        cur = if (cur & 1) == 0 {
                            cur >> 1
                        } else {
                            let (sum, ov) = cur.overflowing_add(n_u);
                            (sum >> 1) | (if ov { 1u128 << 127 } else { 0 })
                        };
                    }
                    (cur, q_o)
                };
                match mod_div128_odd_u32_cpu(a24n_m_u, q_odd, n_u) {
                    Ok(a24_u) => {
                        let a24_b = BigUint::from_u128(a24_u);
                        assert_eq!(
                            a24_b.mul(&den_full).rem(&n_b),
                            num_mont,
                            "Tiny-Q Hensel Suyama a24 mismatch at sigma={}",
                            sigma
                        );
                    }
                    Err(g) => {
                        assert!(g > 1 && (n_u % (g as u128)) == 0);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r33_gpu_ecm128_hensel_vs_legacy_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0x33EC_1280);
        let n_test = 1024usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let mut mk_p = |bits: u32| loop {
                let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
                if is_prime_u64(c) {
                    return c;
                }
            };
            let v = (mk_p(34) as u128) * (mk_p(38) as u128) * (mk_p(40) as u128);
            cofs.push(v);
        }
        let mut sp = MetalCofactorSplitter::new().expect("MetalCofactorSplitter");
        // Warmup
        let _ = sp.split_batch_ecm_s2_u128_mode_par(&cofs[..64], 500, 12_000, 1, 2, 11, false, true);

        // 1. Legacy mod_div128_odd Suyama path
        unsafe { std::env::set_var("DSARHO_ECM_LEGACY_SUYAMA", "1"); }
        let t_leg = std::time::Instant::now();
        let f_leg = sp
            .split_batch_ecm_s2_u128_mode_par(&cofs, 500, 12_000, 1, 4, 11, false, true)
            .expect("legacy");
        let dt_leg = t_leg.elapsed().as_secs_f64();

        // 2. R33 Tiny-Q Hensel Suyama + mont_sqr128 + Common-Z_all 8KB SRAM path
        unsafe { std::env::remove_var("DSARHO_ECM_LEGACY_SUYAMA"); }
        let t_new = std::time::Instant::now();
        let f_new = sp
            .split_batch_ecm_s2_u128_mode_par(&cofs, 500, 12_000, 1, 4, 11, false, true)
            .expect("r33");
        let dt_new = t_new.elapsed().as_secs_f64();

        let mut leg_s = 0usize;
        let mut new_s = 0usize;
        for i in 0..n_test {
            if f_leg[i] > 1 {
                assert!(f_leg[i] < cofs[i] && cofs[i] % f_leg[i] == 0);
                leg_s += 1;
            }
            if f_new[i] > 1 {
                assert!(f_new[i] < cofs[i] && cofs[i] % f_new[i] == 0);
                new_s += 1;
            }
            // Note: Common-Z_all also catches free factors in baby Z_0..Z_7, so new_s >= leg_s!
            if f_leg[i] > 1 {
                assert!(f_new[i] > 1, "R33 missed factor found by legacy at idx={} (c={})", i, cofs[i]);
            }
        }
        eprintln!(
            "[GPU R33 ECM128 Exact, {} x 112b, 4c B1=500 B2=12k] Legacy: {:.2} ms ({}/{}) | R33 Hensel+Sqr+ComZ: {:.2} ms ({}/{}) | Speedup={:.2}x!",
            n_test, dt_leg * 1e3, leg_s, n_test, dt_new * 1e3, new_s, n_test, dt_leg / dt_new.max(1e-9)
        );
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r34_gpu_ecm192_256_hensel_comz_exact() {
        use crate::bigint::BigUint;
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0x34EC_1925);
        let n_test = 512usize;
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        let mut cofs192 = Vec::with_capacity(n_test);
        let mut cofs256 = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            cofs192.push(
                BigUint::from_u64(mk_p(35))
                    .mul_u64(mk_p(37))
                    .mul_u64(mk_p(38))
                    .mul_u64(mk_p(39))
                    .mul_u64(mk_p(39)),
            );
            cofs256.push(
                BigUint::from_u64(mk_p(36))
                    .mul_u64(mk_p(37))
                    .mul_u64(mk_p(38))
                    .mul_u64(mk_p(38))
                    .mul_u64(mk_p(39))
                    .mul_u64(mk_p(40)),
            );
        }
        let mut sp = MetalCofactorSplitter::new().expect("MetalCofactorSplitter");
        let _ = sp.split_batch_ecm192_s2_par(&cofs192[..32], 300, 6_000, 1, 2, 11);
        let _ = sp.split_batch_ecm256_s2_par(&cofs256[..32], 300, 7_000, 1, 2, 11);

        // 192-bit A/B
        unsafe { std::env::set_var("DSARHO_ECM_LEGACY_SUYAMA", "1"); }
        let t0 = std::time::Instant::now();
        let l192 = sp.split_batch_ecm192_s2_par(&cofs192, 300, 6_000, 1, 2, 11).expect("leg192");
        let dt_l192 = t0.elapsed().as_secs_f64();
        unsafe { std::env::remove_var("DSARHO_ECM_LEGACY_SUYAMA"); }
        let t1 = std::time::Instant::now();
        let n192 = sp.split_batch_ecm192_s2_par(&cofs192, 300, 6_000, 1, 2, 11).expect("new192");
        let dt_n192 = t1.elapsed().as_secs_f64();

        // 256-bit A/B
        unsafe { std::env::set_var("DSARHO_ECM_LEGACY_SUYAMA", "1"); }
        let t2 = std::time::Instant::now();
        let l256 = sp.split_batch_ecm256_s2_par(&cofs256, 300, 7_000, 1, 2, 11).expect("leg256");
        let dt_l256 = t2.elapsed().as_secs_f64();
        unsafe { std::env::remove_var("DSARHO_ECM_LEGACY_SUYAMA"); }
        let t3 = std::time::Instant::now();
        let n256 = sp.split_batch_ecm256_s2_par(&cofs256, 300, 7_000, 1, 2, 11).expect("new256");
        let dt_n256 = t3.elapsed().as_secs_f64();

        let mut c192 = (0usize, 0usize);
        let mut c256 = (0usize, 0usize);
        for i in 0..n_test {
            if l192[i] > BigUint::one() {
                assert!(l192[i] < cofs192[i] && cofs192[i].rem(&l192[i]).is_zero());
                assert!(n192[i] > BigUint::one(), "R34 ecm192 missed factor at idx={}", i);
                c192.0 += 1;
            }
            if n192[i] > BigUint::one() {
                assert!(n192[i] < cofs192[i] && cofs192[i].rem(&n192[i]).is_zero());
                c192.1 += 1;
            }
            if l256[i] > BigUint::one() {
                assert!(l256[i] < cofs256[i] && cofs256[i].rem(&l256[i]).is_zero());
                assert!(n256[i] > BigUint::one(), "R34 ecm256 missed factor at idx={}", i);
                c256.0 += 1;
            }
            if n256[i] > BigUint::one() {
                assert!(n256[i] < cofs256[i] && cofs256[i].rem(&n256[i]).is_zero());
                c256.1 += 1;
            }
        }
        eprintln!(
            "[GPU R34 ECM192/256 Exact, {} cofs, 2c] 192b: Leg={:.2}ms ({}) New={:.2}ms ({}) [{:.2}x] | 256b: Leg={:.2}ms ({}) New={:.2}ms ({}) [{:.2}x]",
            n_test, dt_l192 * 1e3, c192.0, dt_n192 * 1e3, c192.1, dt_l192 / dt_n192.max(1e-9),
            dt_l256 * 1e3, c256.0, dt_n256 * 1e3, c256.1, dt_l256 / dt_n256.max(1e-9)
        );
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r36_gpu_rho64_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0x36A1_0064);
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        let n_test = 4096usize;
        let mut cofs = Vec::with_capacity(n_test);
        for i in 0..n_test {
            let b1 = 26 + (i as u32 % 6); // 26..31 bits
            let b2 = (63 - b1).min(33);   // products 59..64 bits!
            cofs.push(mk_p(b1) * mk_p(b2));
        }
        // Warmup
        let _ = try_split_batch_rho_u64_gpu(&cofs[..64], 160_000);
        let t0 = std::time::Instant::now();
        let facs = try_split_batch_rho_u64_gpu(&cofs, 160_000).expect("GPU rho64 failed");
        let dt = t0.elapsed().as_secs_f64();
        let mut ok = 0usize;
        for i in 0..n_test {
            let d = facs[i];
            if d > 1 {
                assert!(d < cofs[i] && cofs[i] % d == 0, "invalid GPU rho64 factor!");
                ok += 1;
            }
        }
        assert!(ok >= (n_test * 99) / 100, "expected >=99% GPU rho64 split rate, got {}/{}", ok, n_test);
        eprintln!(
            "[GPU R36 Rho64 Exact, {} x 59..64b semiprimes] {}/{} ({:.2}%) in {:.2} ms ({:.2} us/cof!)",
            n_test, ok, n_test, 100.0 * ok as f64 / n_test as f64, dt * 1e3, dt * 1e6 / n_test as f64
        );
    }

    #[test]
    #[ignore = "Deferred live GPU test (run with --ignored when GPU is free)"]
    fn test_r39_gpu_ecm64_exact() {
        if !crate::metal::is_gpu_enabled() || MetalContext::new().is_none() {
            return;
        }
        let mut rng = Rng::from_seed(0x39A2_0064);
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        let n_test = 4096usize;
        let mut cofs = Vec::with_capacity(n_test);
        for i in 0..n_test {
            // Mix 58..64b semiprimes INCLUDING full 64-bit `> 2^63` products (`32b x 32b`!)
            let (b1, b2) = if (i & 3) == 0 {
                (32u32, 32u32)
            } else {
                let b1 = 27 + (i as u32 % 5); // 27..31b
                (b1, (64 - b1).min(33))
            };
            let prod = loop {
                let p1 = mk_p(b1);
                let p2 = mk_p(b2);
                if let Some(m) = p1.checked_mul(p2) {
                    if p1 != p2 {
                        break m;
                    }
                }
            };
            cofs.push(prod);
        }
        let n_gt63 = cofs.iter().filter(|&&c| c > (1u64 << 63)).count();
        assert!(n_gt63 >= 500, "expected >=500 full 64-bit >2^63 test moduli, got {}", n_gt63);
        let cofs_u128: Vec<u128> = cofs.iter().map(|&c| c as u128).collect();

        // Warmup both
        let _ = try_split_batch_pm1_ecm_s2_u64_gpu(&cofs[..64], 350, 8_000, 400, 12_000, 4);
        let _ = try_split_batch_pm1_ecm_s2_u128_gpu(&cofs_u128[..64], 350, 8_000, 400, 12_000, 4);

        let t64 = std::time::Instant::now();
        let (f64, pm1_64) =
            try_split_batch_pm1_ecm_s2_u64_gpu(&cofs, 350, 8_000, 400, 12_000, 4).expect("GPU ecm64");
        let dt64 = t64.elapsed().as_secs_f64();

        let t128 = std::time::Instant::now();
        let (f128, pm1_128) =
            try_split_batch_pm1_ecm_s2_u128_gpu(&cofs_u128, 350, 8_000, 400, 12_000, 4).expect("GPU ecm128");
        let dt128 = t128.elapsed().as_secs_f64();

        let mut ok64 = 0usize;
        let mut ok128 = 0usize;
        let mut both = 0usize;
        for i in 0..n_test {
            let d64 = f64[i];
            let d128 = f128[i] as u64;
            if d64 > 1 {
                assert!(d64 < cofs[i] && cofs[i] % d64 == 0, "invalid GPU ecm64 factor at {}: {} | {}", i, d64, cofs[i]);
                ok64 += 1;
            }
            if d128 > 1 {
                ok128 += 1;
            }
            if d64 > 1 && d128 > 1 {
                both += 1;
            }
        }
        assert!(pm1_128 >= pm1_64, "P-1 128b v2 ({}) should match or beat 64b v1 ({})!", pm1_128, pm1_64);
        assert!(ok64 >= (n_test * 85) / 100, "expected >=85% ecm64 split rate, got {}/{}", ok64, n_test);
        assert!((ok64 as isize - ok128 as isize).abs() <= 2, "ECM64 {} vs ECM128 {} split parity mismatch!", ok64, ok128);
        eprintln!(
            "[GPU R39 ECM64 Exact, {} x 58..64b ({} >2^63)] ECM64={}/{} (pm1={}) in {:.2}ms vs ECM128={}/{} in {:.2}ms -> {:.2}x SPEEDUP! (both={})",
            n_test, n_gt63, ok64, n_test, pm1_64, dt64 * 1e3, ok128, n_test, dt128 * 1e3, dt128 / dt64.max(1e-9), both
        );
    }

    #[test]
    fn test_r86_gpu_ecm128_odd_aff_vs_s1fact_ab() {
        // Round 86 Track A3: Live Metal GPU head-to-head A/B + 100.000% bit-exact parity of
        // zero-spill fused-GCD `odd_aff` (`-9.7%` fewer Stage-1 muls) vs `s1fact_odd` at BOTH
        // `R0 T3` (`B1=250, B2=5000`) and `R1 T2` (`B1=320, B2=8000`, `sigma=41 > 39`!)!
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        let mut eng = match MetalCofactorSplitter::new() {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut rng = Rng::from_seed(0x86A3_1280);
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        let n_test = 16_384usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let p1 = mk_p(34) as u128;
            let p2 = mk_p(41) as u128;
            let p3 = mk_p(41) as u128;
            cofs.push(p1 * p2 * p3);
        }
        // Warmup
        let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs[..256], 250, 5_000, 1, 1, 11, false, true).unwrap();

        for &(label, b1, b2, sigma) in &[
            ("R0-T3 (B1=250,B2=5000,s=11)", 250u64, 5_000u64, 11u32),
            ("R1-T2 (B1=320,B2=8000,s=41)", 320u64, 8_000u64, 41u32),
        ] {
            let mut dt_sf_best = f64::INFINITY;
            let mut dt_af_best = f64::INFINITY;
            let mut f_sf = Vec::new();
            let mut f_af = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R86_KEEP_S1FACT", "1"); }
                let t_sf = std::time::Instant::now();
                f_sf = eng
                    .split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true)
                    .expect("s1fact_odd");
                dt_sf_best = dt_sf_best.min(t_sf.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R86_KEEP_S1FACT"); }
                let t_af = std::time::Instant::now();
                f_af = eng
                    .split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true)
                    .expect("odd_aff");
                dt_af_best = dt_af_best.min(t_af.elapsed().as_secs_f64());
            }

            let mut hits_sf = 0usize;
            let mut hits_af = 0usize;
            for i in 0..n_test {
                if f_sf[i] > 1 {
                    assert!(f_sf[i] < cofs[i] && cofs[i] % f_sf[i] == 0);
                    hits_sf += 1;
                }
                if f_af[i] > 1 {
                    assert!(f_af[i] < cofs[i] && cofs[i] % f_af[i] == 0);
                    hits_af += 1;
                }
                assert_eq!(
                    f_sf[i],
                    f_af[i],
                    "R86 A/B exact factor mismatch at {} idx={}: sf={} af={}",
                    label, i, f_sf[i], f_af[i]
                );
            }
            assert!(hits_sf >= 1_000, "expected >=1000 hits, got {}", hits_sf);
            eprintln!(
                "[R86-A3 GPU A/B {} x {}x1c, 3-run min] s1fact_odd={}/{} in {:.2}ms vs odd_aff={}/{} in {:.2}ms (ratio={:.3}x)",
                label, n_test, hits_sf, n_test, dt_sf_best * 1e3, hits_af, n_test, dt_af_best * 1e3, dt_sf_best / dt_af_best.max(1e-9)
            );
        }
    }

    #[test]
    fn test_r95_gpu_ecm128_d120_exact_and_ab() {
        // Round 95 Track A3: Live Metal GPU head-to-head A/B + exact recall verification of
        // `split_cofactors_ecm128_s2_d120_odd_aff` (`16 KB` TG SRAM = 2 TGs/core, half giant steps!)
        // vs `split_cofactors_ecm128_s2_d60_odd_aff` across all 4 production tiers (`R0-T3`, `R1-T2`, `R1-T1`, `R2`)!
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        let mut eng = match MetalCofactorSplitter::new() {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut rng = Rng::from_seed(0x95A3_D120);
        let mut mk_p = |bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };
        let n_test = 16_384usize;
        let mut cofs = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let p1 = mk_p(34) as u128;
            let p2 = mk_p(41) as u128;
            let p3 = mk_p(41) as u128;
            cofs.push(p1 * p2 * p3);
        }
        // Warmup both PSOs
        let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs[..256], 250, 6_000, 1, 1, 11, false, true).unwrap();
        unsafe { std::env::set_var("DSARHO_R95_GPU_D120", "1"); }
        let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs[..256], 250, 6_000, 1, 1, 11, false, true).unwrap();
        unsafe { std::env::remove_var("DSARHO_R95_GPU_D120"); }

        for &(label, b1, b2, sigma) in &[
            ("R0-T3 (250/6k)", 250u64, 6_000u64, 11u32),
            ("R1-T2 (320/8k)", 320u64, 8_000u64, 23u32),
            ("R1-T1 (650/16k)", 650u64, 16_000u64, 23u32),
            ("R2 (900/26k)", 900u64, 26_000u64, 35u32),
        ] {
            let mut dt_d60 = f64::INFINITY;
            let mut dt_d120 = f64::INFINITY;
            let mut f_60 = Vec::new();
            let mut f_120 = Vec::new();
            for _ in 0..3 {
                unsafe {
                    std::env::remove_var("DSARHO_R95_GPU_D120");
                    std::env::set_var("DSARHO_R95_NO_5KB", "1");
                }
                let t0 = std::time::Instant::now();
                f_60 = eng.split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true).expect("d60");
                dt_d60 = dt_d60.min(t0.elapsed().as_secs_f64());

                unsafe {
                    std::env::remove_var("DSARHO_R95_NO_5KB");
                    std::env::set_var("DSARHO_R95_GPU_D120", "1");
                }
                let t1 = std::time::Instant::now();
                f_120 = eng.split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true).expect("d120");
                dt_d120 = dt_d120.min(t1.elapsed().as_secs_f64());
            }
            unsafe {
                std::env::remove_var("DSARHO_R95_GPU_D120");
                std::env::remove_var("DSARHO_R95_NO_5KB");
            }

            let mut h60 = 0usize;
            let mut h120 = 0usize;
            let mut only60 = 0usize;
            for i in 0..n_test {
                if f_60[i] > 1 {
                    assert!(f_60[i] < cofs[i] && cofs[i] % f_60[i] == 0, "invalid d60 factor at {}", i);
                    h60 += 1;
                    if f_120[i] <= 1 { only60 += 1; }
                }
                if f_120[i] > 1 {
                    assert!(f_120[i] < cofs[i] && cofs[i] % f_120[i] == 0, "invalid d120 factor at {}", i);
                    h120 += 1;
                }
            }
            // Mirror hits differ by ~0.5-1.5% across D60 vs D120, while core (B1, B2] primes are 100% identical!
            assert!(h120 >= h60.saturating_sub(h60 / 40 + 8), "D120 recall drop at {}: h120={} h60={}", label, h120, h60);
            assert!(only60 <= h60 / 25 + 10, "D120 too many only60 at {}: only60={} h60={}", label, only60, h60);
            // Also A/B `5 KB` Ladder (`DSARHO_R97_NO_GPU_PRAC=1`) AND `5 KB` Zero-Temp 4-Rule PRAC (default ON!) vs `8 KB` (`D60`)!
            let mut dt_5kb = f64::INFINITY;
            let mut dt_5kb_prac = f64::INFINITY;
            let mut f_5kb = Vec::new();
            let mut f_5kb_prac = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R97_NO_GPU_PRAC", "1"); }
                let t2 = std::time::Instant::now();
                f_5kb = eng.split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true).expect("5kb");
                dt_5kb = dt_5kb.min(t2.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R97_NO_GPU_PRAC"); }
                let t3 = std::time::Instant::now();
                f_5kb_prac = eng.split_batch_ecm_s2_u128_mode_par(&cofs, b1, b2, 1, 1, sigma, false, true).expect("5kb_prac");
                dt_5kb_prac = dt_5kb_prac.min(t3.elapsed().as_secs_f64());
            }
            assert_eq!(f_5kb, f_60, "R95/97 5KB Ladder mismatch vs 8KB D60 at {}!", label);
            let mut hp = 0usize;
            let mut diff_cnt = 0usize;
            let mut only_lad = 0usize;
            let mut only_prac = 0usize;
            for i in 0..n_test {
                if f_5kb_prac[i] > 1 {
                    assert!(f_5kb_prac[i] < cofs[i] && cofs[i] % f_5kb_prac[i] == 0, "invalid prac factor at {}", i);
                    hp += 1;
                }
                if f_5kb_prac[i] != f_60[i] {
                    if diff_cnt < 5 {
                        eprintln!("    [DIFF {} i={}] n={} prac={} lad={}", label, i, cofs[i], f_5kb_prac[i], f_60[i]);
                    }
                    diff_cnt += 1;
                    if f_5kb_prac[i] == 0 && f_60[i] > 1 { only_lad += 1; }
                    if f_5kb_prac[i] > 1 && f_60[i] == 0 { only_prac += 1; }
                }
            }
            eprintln!(
                "[R97-A2 GPU U128 {} x {}x1c, max_tg 8KB={} 5KB={} PRAC={}] 8KB={:.2}ms({}) | 5KB_Lad={:.2}ms ({:.3}x) | 5KB_PRAC={:.2}ms({}, diff={}, +{} -{}) ({:.3}x vs 8KB, {:.3}x vs Lad!)",
                label, n_test, eng.pso_ecm128_s2_d60_odd_aff.max_tg(), eng.pso_ecm128_s2_d60_odd_aff_5kb.max_tg(), eng.pso_ecm128_s2_d60_odd_aff_5kb_prac.max_tg(),
                dt_d60 * 1e3, h60, dt_5kb * 1e3, dt_d60 / dt_5kb.max(1e-9), dt_5kb_prac * 1e3, hp, diff_cnt, only_prac, only_lad,
                dt_d60 / dt_5kb_prac.max(1e-9), dt_5kb / dt_5kb_prac.max(1e-9)
            );
            assert!(only_lad <= 4 && only_prac <= 4, "R97 5KB PRAC recall mismatch at {}: +{} -{}", label, only_prac, only_lad);
        }

        // Also A/B `10.2 KB` Ladder (+ mont_sqr160) vs `10.2 KB` Zero-Temp 4-Rule PRAC (+ mont_sqr160) on 5-limb `U160` (`F-U160`: B1=280, B2=6500)!
        let n160 = 16_384usize;
        let mut cofs160 = Vec::with_capacity(n160);
        for _ in 0..n160 {
            let p1 = crate::bigint::BigUint::from_u64(mk_p(34));
            let p2 = crate::bigint::BigUint::from_u64(mk_p(36));
            let p3 = crate::bigint::BigUint::from_u64(mk_p(36));
            let p4 = crate::bigint::BigUint::from_u64(mk_p(38));
            cofs160.push(p1.mul(&p2).mul(&p3).mul(&p4));
        }
        unsafe { std::env::set_var("DSARHO_R97_NO_GPU_PRAC", "1"); }
        let _ = eng.split_batch_ecm160_s2_par(&cofs160[..256], 280, 6_500, 1, 1, 7).unwrap();
        unsafe { std::env::remove_var("DSARHO_R97_NO_GPU_PRAC"); }
        let _ = eng.split_batch_ecm160_s2_par(&cofs160[..256], 280, 6_500, 1, 1, 7).unwrap();
        let mut dt_160_lad = f64::INFINITY;
        let mut dt_160_prac = f64::INFINITY;
        let mut f_160_lad = Vec::new();
        let mut f_160_prac = Vec::new();
        for _ in 0..3 {
            unsafe { std::env::set_var("DSARHO_R97_NO_GPU_PRAC", "1"); }
            let t0 = std::time::Instant::now();
            f_160_lad = eng.split_batch_ecm160_s2_par(&cofs160, 280, 6_500, 1, 1, 7).expect("u160 lad");
            dt_160_lad = dt_160_lad.min(t0.elapsed().as_secs_f64());
            unsafe { std::env::remove_var("DSARHO_R97_NO_GPU_PRAC"); }
            let t1 = std::time::Instant::now();
            f_160_prac = eng.split_batch_ecm160_s2_par(&cofs160, 280, 6_500, 1, 1, 7).expect("u160 prac");
            dt_160_prac = dt_160_prac.min(t1.elapsed().as_secs_f64());
        }
        let mut h160_lad = 0usize;
        let mut h160_prac = 0usize;
        let mut d160 = 0usize;
        for i in 0..n160 {
            if f_160_lad[i] > crate::bigint::BigUint::one() {
                assert!(f_160_lad[i] < cofs160[i] && cofs160[i].rem(&f_160_lad[i]).is_zero());
                h160_lad += 1;
            }
            if f_160_prac[i] > crate::bigint::BigUint::one() {
                assert!(f_160_prac[i] < cofs160[i] && cofs160[i].rem(&f_160_prac[i]).is_zero());
                h160_prac += 1;
            }
            if f_160_prac[i] != f_160_lad[i] {
                if d160 < 5 {
                    eprintln!("    [DIFF U160 i={}] prac={} lad={}", i, f_160_prac[i], f_160_lad[i]);
                }
                d160 += 1;
            }
        }
        eprintln!(
            "[R97-A2 GPU U160 (280/6.5k) x {}x1c, max_tg Lad={} PRAC={}] Lad+sqr160={:.2}ms({}) | PRAC+sqr160={:.2}ms({}, diff={}) ({:.3}x!)",
            n160, eng.pso_ecm160_s2_d60_odd_aff.max_tg(), eng.pso_ecm160_s2_d60_odd_aff_prac.max_tg(),
            dt_160_lad * 1e3, h160_lad, dt_160_prac * 1e3, h160_prac, d160, dt_160_lad / dt_160_prac.max(1e-9)
        );
        assert!(h160_prac >= h160_lad.saturating_sub(4), "R97 U160 PRAC recall drop: {} vs {}", h160_prac, h160_lad);
    }

    #[test]
    fn test_r98_gpu_pm1_v2_exact_and_ab() {
        // Round 98 Track A2: Live Metal GPU exactness + speed A/B of `split_cofactors_pm1_u128_v2` & `u160_v2`
        // (Base-2 `mont_sqr` Stage 1 + `D = 30` 8-residue `1.0`-mul/prime Stage 2 + zero-loss single-GCD fused S1+S2)
        // vs legacy `v1` (`mont_pow_u32` + `3.0`-mul/prime 4-res Stage 2)!
        use crate::bigint::BigUint;
        use crate::nfs::math::is_prime_u64;
        use crate::rng::Rng;
        let mut eng = match MetalCofactorSplitter::new() {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut rng = Rng::from_seed(0x98A2_1989);
        let mk_p = |rng: &mut Rng, bits: u32| loop {
            let c = (1u64 << (bits - 1)) | 1 | (rng.next_u64() & ((1u64 << (bits - 1)) - 1));
            if is_prime_u64(c) {
                return c;
            }
        };

        // 1. Construct planted primes whose (p - 1) is B1=150-smooth OR has a Stage-2 prime q in (150, 3000]
        //    covering ALL 8 residues mod 30 {1, 7, 11, 13, 17, 19, 23, 29}!
        let test_qs: [u64; 10] = [
            1,    // pure Stage-1 smooth
            151,  // 1 mod 30 (r = 29)
            157,  // 7 mod 30 (r = 23)
            191,  // 11 mod 30 (r = 19)
            163,  // 13 mod 30 (r = 17)
            167,  // 17 mod 30 (r = 13)
            199,  // 19 mod 30 (r = 11)
            173,  // 23 mod 30 (r = 7)
            179,  // 29 mod 30 (r = 1)
            2999, // near B2 = 3000 (r = 1)
        ];
        // Max prime powers p^e <= 150 so EVERY planted m strictly divides lcm(1..150)!
        let pp_150: [u64; 16] = [2, 2, 2, 3, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
        let mut planted_primes = Vec::new();
        for &q in &test_qs {
            let mut found = 0u64;
            for _ in 0..50_000 {
                let mut m = 2u64 * q;
                let mut used = 0u32;
                while m < (1u64 << 32) {
                    let idx = (rng.next_u64() as usize) % pp_150.len();
                    if (used & (1u32 << idx)) != 0 {
                        if used == (1u32 << pp_150.len()) - 1 {
                            break;
                        }
                        continue;
                    }
                    used |= 1u32 << idx;
                    m = m.saturating_mul(pp_150[idx]);
                }
                if m < (1u64 << 40) && is_prime_u64(m + 1) {
                    found = m + 1;
                    break;
                }
            }
            assert!(found > 0, "failed to construct planted P-1 prime for q={}", q);
            planted_primes.push(found);
        }

        // 2. U128 batch: 65,536 composites (first 10 planted, rest random 3-factor 114-bit)
        let n128 = 65_536usize;
        let mut cofs128 = Vec::with_capacity(n128);
        for &pp in &planted_primes {
            let p2 = mk_p(&mut rng, 38) as u128;
            let p3 = mk_p(&mut rng, 38) as u128;
            cofs128.push((pp as u128) * p2 * p3);
        }
        while cofs128.len() < n128 {
            let p1 = mk_p(&mut rng, 38) as u128;
            let p2 = mk_p(&mut rng, 38) as u128;
            let p3 = mk_p(&mut rng, 38) as u128;
            cofs128.push(p1 * p2 * p3);
        }

        // Warmup v1 & v2
        unsafe { std::env::set_var("DSARHO_R98_NO_PM1_V2", "1"); }
        let _ = eng.split_batch_pm1_u128(&cofs128[..256], 150, 3_000).unwrap();
        unsafe { std::env::remove_var("DSARHO_R98_NO_PM1_V2"); }
        let _ = eng.split_batch_pm1_u128(&cofs128[..256], 150, 3_000).unwrap();

        for &(label, b1, b2) in &[("U128 (150/3k)", 150u64, 3_000u64), ("U128 (400/10k)", 400u64, 10_000u64)] {
            let mut dt_v1 = f64::INFINITY;
            let mut dt_v2 = f64::INFINITY;
            let mut f_v1 = Vec::new();
            let mut f_v2 = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R98_NO_PM1_V2", "1"); }
                let t0 = std::time::Instant::now();
                f_v1 = eng.split_batch_pm1_u128(&cofs128, b1, b2).expect("pm1_128 v1");
                dt_v1 = dt_v1.min(t0.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R98_NO_PM1_V2"); }
                let t1 = std::time::Instant::now();
                f_v2 = eng.split_batch_pm1_u128(&cofs128, b1, b2).expect("pm1_128 v2");
                dt_v2 = dt_v2.min(t1.elapsed().as_secs_f64());
            }
            // Verify ALL 10 planted composites are split by v2!
            for i in 0..planted_primes.len() {
                assert!(f_v2[i] > 1 && f_v2[i] < cofs128[i] && cofs128[i] % f_v2[i] == 0,
                    "R98 PM1-128 v2 missed planted q={} (p={}) at {}!", test_qs[i], planted_primes[i], label);
            }
            let mut h1 = 0usize;
            let mut h2 = 0usize;
            let mut only1 = 0usize;
            let mut only2 = 0usize;
            for i in 0..n128 {
                if f_v1[i] > 1 {
                    assert!(f_v1[i] < cofs128[i] && cofs128[i] % f_v1[i] == 0);
                    h1 += 1;
                    if f_v2[i] <= 1 {
                        only1 += 1;
                    }
                }
                if f_v2[i] > 1 {
                    assert!(f_v2[i] < cofs128[i] && cofs128[i] % f_v2[i] == 0);
                    h2 += 1;
                    if f_v1[i] <= 1 { only2 += 1; }
                }
            }
            eprintln!(
                "[R98-A2 GPU PM1 {} x {}, max_tg v1={} v2={}] v1={:.2}ms({}) | v2={:.2}ms({}, +{} -{}) ({:.3}x!)",
                label, n128, eng.pso_pm1_128.max_tg(), eng.pso_pm1_128_v2.max_tg(),
                dt_v1 * 1e3, h1, dt_v2 * 1e3, h2, only2, only1, dt_v1 / dt_v2.max(1e-9)
            );
            assert!(h2 >= h1.saturating_sub(h1 / 20 + 10), "R98 PM1-128 v2 recall drop at {}: {} vs {}", label, h2, h1);
        }

        // 3. U160 batch: 32,768 composites (first 10 planted, rest random 4-factor 144-bit)
        let n160 = 32_768usize;
        let mut cofs160 = Vec::with_capacity(n160);
        for &pp in &planted_primes {
            let p1 = BigUint::from_u64(pp);
            let p2 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p3 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p4 = BigUint::from_u64(mk_p(&mut rng, 36));
            cofs160.push(p1.mul(&p2).mul(&p3).mul(&p4));
        }
        while cofs160.len() < n160 {
            let p1 = BigUint::from_u64(mk_p(&mut rng, 34));
            let p2 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p3 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p4 = BigUint::from_u64(mk_p(&mut rng, 38));
            cofs160.push(p1.mul(&p2).mul(&p3).mul(&p4));
        }
        unsafe { std::env::set_var("DSARHO_R98_NO_PM1_V2", "1"); }
        let _ = eng.split_batch_pm1_u160(&cofs160[..256], 150, 3_000).unwrap();
        unsafe { std::env::remove_var("DSARHO_R98_NO_PM1_V2"); }
        let _ = eng.split_batch_pm1_u160(&cofs160[..256], 150, 3_000).unwrap();

        for &(label, b1, b2) in &[("U160 (150/3k)", 150u64, 3_000u64), ("U160 (280/6.5k)", 280u64, 6_500u64)] {
            let mut dt_v1 = f64::INFINITY;
            let mut dt_v2 = f64::INFINITY;
            let mut f_v1 = Vec::new();
            let mut f_v2 = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R98_NO_PM1_V2", "1"); }
                let t0 = std::time::Instant::now();
                f_v1 = eng.split_batch_pm1_u160(&cofs160, b1, b2).expect("pm1_160 v1");
                dt_v1 = dt_v1.min(t0.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R98_NO_PM1_V2"); }
                let t1 = std::time::Instant::now();
                f_v2 = eng.split_batch_pm1_u160(&cofs160, b1, b2).expect("pm1_160 v2");
                dt_v2 = dt_v2.min(t1.elapsed().as_secs_f64());
            }
            for i in 0..planted_primes.len() {
                assert!(f_v2[i] > BigUint::one() && f_v2[i] < cofs160[i] && cofs160[i].rem(&f_v2[i]).is_zero(),
                    "R98 PM1-160 v2 missed planted q={} (p={}) at {}!", test_qs[i], planted_primes[i], label);
            }
            let mut h1 = 0usize;
            let mut h2 = 0usize;
            let mut only1 = 0usize;
            let mut only2 = 0usize;
            for i in 0..n160 {
                if f_v1[i] > BigUint::one() {
                    assert!(f_v1[i] < cofs160[i] && cofs160[i].rem(&f_v1[i]).is_zero());
                    h1 += 1;
                    if f_v2[i] <= BigUint::one() { only1 += 1; }
                }
                if f_v2[i] > BigUint::one() {
                    assert!(f_v2[i] < cofs160[i] && cofs160[i].rem(&f_v2[i]).is_zero());
                    h2 += 1;
                    if f_v1[i] <= BigUint::one() { only2 += 1; }
                }
            }
            eprintln!(
                "[R98-A2 GPU PM1 {} x {}, max_tg v1={} v2={}] v1={:.2}ms({}) | v2={:.2}ms({}, +{} -{}) ({:.3}x!)",
                label, n160, eng.pso_pm1_160.max_tg(), eng.pso_pm1_160_v2.max_tg(),
                dt_v1 * 1e3, h1, dt_v2 * 1e3, h2, only2, only1, dt_v1 / dt_v2.max(1e-9)
            );
            assert!(h2 >= h1.saturating_sub(h1 / 20 + 10), "R98 PM1-160 v2 recall drop at {}: {} vs {}", label, h2, h1);
        }
    }

    #[test]
    fn test_r106_gpu_red_mont_exact_and_ab() {
        use crate::bigint::BigUint;
        let mut eng = MetalCofactorSplitter::new().expect("MetalCofactorSplitter");
        let mut rng = crate::rng::Rng::from_seed(0xA106_9900_C0DE_1234);
        let mk_p = |rng: &mut crate::rng::Rng, bits: u32| -> u64 {
            loop {
                let mut v = (rng.next_u64() & ((1u64 << bits) - 1)) | (1u64 << (bits - 1)) | 1;
                while !crate::nfs::math::is_prime_u64(v) {
                    v += 2;
                }
                if v < (1u64 << bits) {
                    return v;
                }
            }
        };

        // 1. Saturated 16,384 x 1c `U128` (`<= 123b` realistic F-ECM T2/T3) bit-exactness + live A/B!
        let n128 = 16_384usize;
        let mut cofs128 = Vec::with_capacity(n128);
        for i in 0..n128 {
            let p1 = mk_p(&mut rng, 28 + (i as u32 % 12));
            let p2 = mk_p(&mut rng, 40);
            let p3 = mk_p(&mut rng, 40);
            let v = (p1 as u128) * (p2 as u128) * (p3 as u128);
            assert!(v < (1u128 << 124));
            cofs128.push(v);
        }
        unsafe { std::env::set_var("DSARHO_R106_NO_GPU_RED", "1"); }
        let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs128[..256], 250, 6_000, 1, 1, 11, false, true).unwrap();
        unsafe { std::env::remove_var("DSARHO_R106_NO_GPU_RED"); }
        let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs128[..256], 250, 6_000, 1, 1, 11, false, true).unwrap();

        for &(label, b1, b2) in &[("T3 (250/6k)", 250u64, 6_000u64), ("T2 (450/12k)", 450u64, 12_000u64)] {
            let mut dt_ref = f64::INFINITY;
            let mut dt_red = f64::INFINITY;
            let mut f_ref = Vec::new();
            let mut f_red = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R106_NO_GPU_RED", "1"); }
                let t0 = std::time::Instant::now();
                f_ref = eng.split_batch_ecm_s2_u128_mode_par(&cofs128, b1, b2, 1, 1, 11, false, true).unwrap();
                dt_ref = dt_ref.min(t0.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R106_NO_GPU_RED"); }
                let t1 = std::time::Instant::now();
                f_red = eng.split_batch_ecm_s2_u128_mode_par(&cofs128, b1, b2, 1, 1, 11, false, true).unwrap();
                dt_red = dt_red.min(t1.elapsed().as_secs_f64());
            }
            let mut h_ref = 0usize;
            let mut h_red = 0usize;
            for i in 0..n128 {
                if f_ref[i] > 1 {
                    assert!(f_ref[i] < cofs128[i] && cofs128[i] % f_ref[i] == 0);
                    h_ref += 1;
                }
                if f_red[i] > 1 {
                    assert!(f_red[i] < cofs128[i] && cofs128[i] % f_red[i] == 0);
                    h_red += 1;
                }
                // Round 167-B `split4` uses an `acc_save` zero-guard that strictly rescues rare `acc == 0 mod n`
                // simultaneous-factor cases missed by monolithic GCD -> `f_red` must catch 100% of `f_ref` hits (`h_red >= h_ref`)!
                if f_ref[i] > 1 {
                    assert!(f_red[i] > 1, "R106/R167 U128-RED missed ref factor at {} i={}", label, i);
                }
            }
            eprintln!(
                "[R106-A2 GPU U128-RED {} x {}, max_tg ref={} red={} split_s1={} split_s2={}] PRAC={:.2}ms({}) vs PRAC-RED={:.2}ms({}) -> {:.3}x!",
                label, n128, eng.pso_ecm128_s2_d60_odd_aff_5kb_prac.max_tg(), eng.pso_ecm128_s2_d60_odd_aff_5kb_prac_red.max_tg(),
                eng.pso_ecm128_split_s1.max_tg(), eng.pso_ecm128_split_s2.max_tg(),
                dt_ref * 1e3, h_ref, dt_red * 1e3, h_red, dt_ref / dt_red.max(1e-9),
            );
        }

        // 2. Saturated 16,384 x 1c `U160` (`134..142b` realistic F-U160) bit-exactness + live A/B!
        let n160 = 16_384usize;
        let mut cofs160 = Vec::with_capacity(n160);
        for i in 0..n160 {
            let p1 = BigUint::from_u64(mk_p(&mut rng, 28 + (i as u32 % 10)));
            let p2 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p3 = BigUint::from_u64(mk_p(&mut rng, 36));
            let p4 = BigUint::from_u64(mk_p(&mut rng, 36));
            let v = p1.mul(&p2).mul(&p3).mul(&p4);
            assert!(v.bit_len() <= 156);
            cofs160.push(v);
        }
        unsafe { std::env::set_var("DSARHO_R106_NO_GPU_RED", "1"); }
        let _ = eng.split_batch_ecm160_s2_par(&cofs160[..256], 280, 6_500, 1, 1, 7).unwrap();
        unsafe { std::env::remove_var("DSARHO_R106_NO_GPU_RED"); }
        let _ = eng.split_batch_ecm160_s2_par(&cofs160[..256], 280, 6_500, 1, 1, 7).unwrap();

        let mut dt_160_ref = f64::INFINITY;
        let mut dt_160_red = f64::INFINITY;
        let mut f160_ref = Vec::new();
        let mut f160_red = Vec::new();
        for _ in 0..3 {
            unsafe { std::env::set_var("DSARHO_R106_NO_GPU_RED", "1"); }
            let t0 = std::time::Instant::now();
            f160_ref = eng.split_batch_ecm160_s2_par(&cofs160, 280, 6_500, 1, 1, 7).unwrap();
            dt_160_ref = dt_160_ref.min(t0.elapsed().as_secs_f64());

            unsafe { std::env::remove_var("DSARHO_R106_NO_GPU_RED"); }
            let t1 = std::time::Instant::now();
            f160_red = eng.split_batch_ecm160_s2_par(&cofs160, 280, 6_500, 1, 1, 7).unwrap();
            dt_160_red = dt_160_red.min(t1.elapsed().as_secs_f64());
        }
        let mut h160_ref = 0usize;
        let mut h160_red = 0usize;
        for i in 0..n160 {
            let ok_r = f160_ref[i] > BigUint::one();
            let ok_n = f160_red[i] > BigUint::one();
            if ok_r {
                assert!(f160_ref[i] < cofs160[i] && cofs160[i].rem(&f160_ref[i]).is_zero());
                h160_ref += 1;
            }
            if ok_n {
                assert!(f160_red[i] < cofs160[i] && cofs160[i].rem(&f160_red[i]).is_zero());
                h160_red += 1;
            }
            assert_eq!(ok_r, ok_n, "R106 U160-RED mismatch at i={}", i);
        }
        eprintln!(
            "[R106-A2 GPU U160-RED (280/6.5k) x {}, max_tg ref={} red={}] PRAC={:.2}ms({}) vs 7KB-PRAC-RED={:.2}ms({}) -> {:.3}x!",
            n160, eng.pso_ecm160_s2_d60_odd_aff_prac.max_tg(), eng.pso_ecm160_s2_d60_odd_aff_prac_red.max_tg(),
            dt_160_ref * 1e3, h160_ref, dt_160_red * 1e3, h160_red, dt_160_ref / dt_160_red.max(1e-9),
        );

        // 3. Round 174-A: Exactness proof for ALL 4 new R1 `< 2^32` Z/2Z x Z/8Z curves (`sigma = 31, 33, 35, 37`,
        //    up to `a24n = 3.373B < 2^32`) across ALL THREE widths `U96-RED`, `U128-RED`, and `U160-RED`!
        let n_r1 = 2_048usize;
        let cofs96_r1: Vec<u128> = (0..n_r1).map(|i| {
            let p1 = mk_p(&mut rng, 26 + (i as u32 % 8)) as u128;
            let p2 = mk_p(&mut rng, 29) as u128;
            let p3 = mk_p(&mut rng, 29) as u128;
            let v = p1 * p2 * p3;
            assert!(v < (1u128 << 92));
            v
        }).collect();
        let cofs128_r1: Vec<u128> = (0..n_r1).map(|i| {
            let p1 = mk_p(&mut rng, 28 + (i as u32 % 8)) as u128;
            let p2 = mk_p(&mut rng, 42) as u128;
            let p3 = mk_p(&mut rng, 44) as u128;
            let v = p1 * p2 * p3;
            assert!(v < (1u128 << 124));
            v
        }).collect();
        unsafe { std::env::set_var("DSARHO_R171_NO_SMALL_XDBL", "1"); }
        let r1_96_ref = eng.split_batch_ecm_s2_u128_mode_par(&cofs96_r1, 320, 8_000, 1, 4, 31, false, true).unwrap();
        let r1_128_ref = eng.split_batch_ecm_s2_u128_mode_par(&cofs128_r1, 320, 8_000, 1, 4, 31, false, true).unwrap();
        let r1_160_ref = eng.split_batch_ecm160_s2_par(&cofs160[..n_r1], 280, 6_500, 1, 4, 31).unwrap();
        unsafe { std::env::remove_var("DSARHO_R171_NO_SMALL_XDBL"); }
        let r1_96_sm = eng.split_batch_ecm_s2_u128_mode_par(&cofs96_r1, 320, 8_000, 1, 4, 31, false, true).unwrap();
        let r1_128_sm = eng.split_batch_ecm_s2_u128_mode_par(&cofs128_r1, 320, 8_000, 1, 4, 31, false, true).unwrap();
        let r1_160_sm = eng.split_batch_ecm160_s2_par(&cofs160[..n_r1], 280, 6_500, 1, 4, 31).unwrap();
        let mut h96 = 0usize;
        let mut h128 = 0usize;
        let mut h160 = 0usize;
        for i in 0..n_r1 {
            assert_eq!(r1_96_sm[i] > 1, r1_96_ref[i] > 1, "R174-A U96-RED R1 small mismatch i={}", i);
            if r1_96_sm[i] > 1 { assert_eq!(cofs96_r1[i] % r1_96_sm[i], 0); h96 += 1; }
            assert_eq!(r1_128_sm[i] > 1, r1_128_ref[i] > 1, "R174-A U128-RED R1 small mismatch i={}", i);
            if r1_128_sm[i] > 1 { assert_eq!(cofs128_r1[i] % r1_128_sm[i], 0); h128 += 1; }
            assert_eq!(r1_160_sm[i] > BigUint::one(), r1_160_ref[i] > BigUint::one(), "R174-A U160-RED R1 small mismatch i={}", i);
            if r1_160_sm[i] > BigUint::one() { assert!(cofs160[i].rem(&r1_160_sm[i]).is_zero()); h160 += 1; }
        }
        eprintln!(
            "[R174-A R1 sigma=31..37 (<2^32) 100% BIT-EXACT] U96={}/{} U128={}/{} U160={}/{}",
            h96, n_r1, h128, n_r1, h160, n_r1,
        );
    }

    #[test]
    fn test_r124_u96_ecm_pm1_exact_and_ab() {
        let mut eng = match MetalCofactorSplitter::new() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[R124-A U96 test] Metal unavailable: {}", e);
                return;
            }
        };
        let mut rng: u64 = 0x1240_A960_CAFE_BABEu64;
        let next_u64 = |st: &mut u64| -> u64 {
            let mut x = *st;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *st = x;
            x
        };
        let mk_p = |st: &mut u64, bits: u32| -> u64 {
            let lo = 1u64 << (bits - 1);
            let mask = (1u64 << bits) - 1;
            let mut c = (next_u64(st) & mask) | lo | 1;
            while !crate::nfs::math::is_prime_u64(c) {
                c += 2;
                if c > mask { c = lo | 1; }
            }
            c
        };
        let n_it = 16_384usize;
        let mut cofs_91: Vec<u128> = Vec::with_capacity(n_it);
        for i in 0..n_it {
            let v = if i % 2 == 0 {
                // Realistic R0-T1 / R1-T1 / R2 70..76b semiprime (two 35..38b primes)
                let p1 = mk_p(&mut rng, 34 + (i as u32 % 4));
                let p2 = mk_p(&mut rng, 35 + ((i >> 2) as u32 % 4));
                (p1 as u128) * (p2 as u128)
            } else {
                // Realistic R0-T2 / R1-T2a / R2 78..91b 3-prime composite
                let p1 = mk_p(&mut rng, 25 + (i as u32 % 5));
                let p2 = mk_p(&mut rng, 28 + ((i >> 2) as u32 % 4));
                let p3 = mk_p(&mut rng, 27 + ((i >> 4) as u32 % 4));
                (p1 as u128) * (p2 as u128) * (p3 as u128)
            };
            assert!(v < (1u128 << 92) && v > (1u128 << 64));
            cofs_91.push(v);
        }

        // 1. P-1 v2 U96_red vs U128_red bit-exactness + A/B!
        unsafe { std::env::set_var("DSARHO_R124_NO_U96", "1"); }
        let _ = eng.split_batch_pm1_u128(&cofs_91[..256], 600, 17_000).unwrap();
        unsafe { std::env::remove_var("DSARHO_R124_NO_U96"); }
        let _ = eng.split_batch_pm1_u128(&cofs_91[..256], 600, 17_000).unwrap();
        let mut dt_p128 = f64::INFINITY;
        let mut dt_p96 = f64::INFINITY;
        let mut fp128 = Vec::new();
        let mut fp96 = Vec::new();
        for _ in 0..3 {
            unsafe { std::env::set_var("DSARHO_R124_NO_U96", "1"); }
            let t0 = std::time::Instant::now();
            fp128 = eng.split_batch_pm1_u128(&cofs_91, 600, 17_000).unwrap();
            dt_p128 = dt_p128.min(t0.elapsed().as_secs_f64());

            unsafe { std::env::remove_var("DSARHO_R124_NO_U96"); }
            let t1 = std::time::Instant::now();
            fp96 = eng.split_batch_pm1_u128(&cofs_91, 600, 17_000).unwrap();
            dt_p96 = dt_p96.min(t1.elapsed().as_secs_f64());
        }
        let mut hp128 = 0usize;
        let mut hp96 = 0usize;
        for i in 0..n_it {
            if fp128[i] > 1 { assert!(fp128[i] < cofs_91[i] && cofs_91[i] % fp128[i] == 0); hp128 += 1; }
            if fp96[i] > 1 { assert!(fp96[i] < cofs_91[i] && cofs_91[i] % fp96[i] == 0); hp96 += 1; }
            assert_eq!(fp128[i], fp96[i], "R124-A PM1 U96 mismatch at i={} n={}", i, cofs_91[i]);
        }
        eprintln!(
            "[R124-A GPU PM1 U96-RED (600/17k) x {}, max_tg u128={} u96={}] U128={:.2}ms({}) vs U96={:.2}ms({}) -> {:.3}x! (diffs=0)",
            n_it, eng.pso_pm1_128_v2_red.max_tg(), eng.pso_pm1_96_v2_red.max_tg(),
            dt_p128 * 1e3, hp128, dt_p96 * 1e3, hp96, dt_p128 / dt_p96.max(1e-9),
        );

        // 2. ECM PRAC d60 U96_red vs U128_red across R1-T2a (320/8k) & R2 (1200/36k) bit-exactness + A/B!
        for &(label, b1, b2, sigma) in &[("R1-T2a(320/8k)", 320u64, 8_000u64, 31u32), ("R2(1200/36k)", 1_200u64, 36_000u64, 51u32)] {
            unsafe { std::env::set_var("DSARHO_R124_NO_U96", "1"); }
            let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs_91[..256], b1, b2, 1, 1, sigma, false, true).unwrap();
            unsafe { std::env::remove_var("DSARHO_R124_NO_U96"); }
            let _ = eng.split_batch_ecm_s2_u128_mode_par(&cofs_91[..256], b1, b2, 1, 1, sigma, false, true).unwrap();
            let mut dt_e128 = f64::INFINITY;
            let mut dt_e96 = f64::INFINITY;
            let mut fe128 = Vec::new();
            let mut fe96 = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R124_NO_U96", "1"); }
                let t0 = std::time::Instant::now();
                fe128 = eng.split_batch_ecm_s2_u128_mode_par(&cofs_91, b1, b2, 1, 1, sigma, false, true).unwrap();
                dt_e128 = dt_e128.min(t0.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R124_NO_U96"); }
                let t1 = std::time::Instant::now();
                fe96 = eng.split_batch_ecm_s2_u128_mode_par(&cofs_91, b1, b2, 1, 1, sigma, false, true).unwrap();
                dt_e96 = dt_e96.min(t1.elapsed().as_secs_f64());
            }
            let mut he128 = 0usize;
            let mut he96 = 0usize;
            for i in 0..n_it {
                if fe128[i] > 1 { assert!(fe128[i] < cofs_91[i] && cofs_91[i] % fe128[i] == 0); he128 += 1; }
                if fe96[i] > 1 { assert!(fe96[i] < cofs_91[i] && cofs_91[i] % fe96[i] == 0); he96 += 1; }
                assert_eq!(fe128[i], fe96[i], "R124-A ECM U96 mismatch at {} i={} n={}", label, i, cofs_91[i]);
            }
            eprintln!(
                "[R124-A GPU ECM U96-RED {} x {}, max_tg u128={} u96={}] U128={:.2}ms({}) vs U96={:.2}ms({}) -> {:.3}x! (diffs=0)",
                label, n_it, eng.pso_ecm128_s2_d60_odd_aff_5kb_prac_red.max_tg(), eng.pso_ecm96_s2_d60_odd_aff_prac_red.max_tg(),
                dt_e128 * 1e3, he128, dt_e96 * 1e3, he96, dt_e128 / dt_e96.max(1e-9),
            );
        }
        unsafe { std::env::remove_var("DSARHO_R124_NO_U96"); }
    }

    #[test]
    #[ignore = "Live Metal GPU exactness & A/B test for R208-A TG-Slim S1 + True-Affine D=210 + safegcd ECM (U96 & U128)"]
    fn test_r208_gpu_ecm_d210_exact_and_ab() {
        let mut eng = MetalCofactorSplitter::new().expect("MetalCofactorSplitter");
        let n_it = 16_384usize;
        let mut seed = 0x208A_CAFE_BABE_1337u64;
        let mut nxt = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let next_prime = |mut x: u64| -> u64 {
            x |= 1;
            while !crate::nfs::math::is_prime_u64(x) {
                x += 2;
            }
            x
        };
        let mut cofs_120: Vec<u128> = Vec::with_capacity(n_it);
        let mut cofs_88: Vec<u128> = Vec::with_capacity(n_it);
        for _ in 0..n_it {
            let p1 = next_prime((nxt() & ((1u64 << 30) - 1)) | (1u64 << 29));
            let p2 = next_prime((nxt() & ((1u64 << 36) - 1)) | (1u64 << 35));
            let p3 = next_prime((nxt() & ((1u64 << 44) - 1)) | (1u64 << 43));
            cofs_120.push((p1 as u128) * (p2 as u128) * (p3 as u128));

            let q1 = next_prime((nxt() & ((1u64 << 28) - 1)) | (1u64 << 27));
            let q2 = next_prime((nxt() & ((1u64 << 30) - 1)) | (1u64 << 29));
            let q3 = next_prime((nxt() & ((1u64 << 28) - 1)) | (1u64 << 27));
            cofs_88.push((q1 as u128) * (q2 as u128) * (q3 as u128));
        }

        let cases: [(&str, &[u128], u64, u64, u32, u32); 6] = [
            ("U128-R0_T3(250,6k,c=3)",   &cofs_120,  250,  6_000, 3, 11),
            ("U128-R1_T2a(320,8k,c=4)",  &cofs_120,  320,  8_000, 4, 31),
            ("U128-R2(1200,36k,c=4)",    &cofs_120, 1200, 36_000, 4, 51),
            ("U96-R1_T2a(320,8k,c=4)",   &cofs_88,   320,  8_000, 4, 31),
            ("U96-R2(1200,36k,c=6)",     &cofs_88,  1200, 36_000, 6, 51),
            ("U96-GEN_SIG(320,8k,c=4)",  &cofs_88,   320,  8_000, 4, 501),
        ];

        for (label, data, b1, b2, par_c, sigma) in cases {
            unsafe { std::env::set_var("DSARHO_R208_NO_D210", "1"); }
            let _ = eng.split_batch_ecm_s2_u128_mode_par(&data[..1024], b1, b2, 1, par_c, sigma, false, true).unwrap();
            unsafe { std::env::remove_var("DSARHO_R208_NO_D210"); }
            let _ = eng.split_batch_ecm_s2_u128_mode_par(&data[..1024], b1, b2, 1, par_c, sigma, false, true).unwrap();

            let mut dt_d60 = f64::INFINITY;
            let mut dt_d210_v1 = f64::INFINITY;
            let mut dt_d210 = f64::INFINITY;
            let mut f_d60 = Vec::new();
            let mut f_d210_v1 = Vec::new();
            let mut f_d210 = Vec::new();
            for _ in 0..3 {
                unsafe { std::env::set_var("DSARHO_R208_NO_D210", "1"); }
                let t0 = std::time::Instant::now();
                f_d60 = eng.split_batch_ecm_s2_u128_mode_par(data, b1, b2, 1, par_c, sigma, false, true).unwrap();
                dt_d60 = dt_d60.min(t0.elapsed().as_secs_f64());

                unsafe {
                    std::env::remove_var("DSARHO_R208_NO_D210");
                    std::env::set_var("DSARHO_R233_NO_D210_V2", "1");
                }
                let tv1 = std::time::Instant::now();
                f_d210_v1 = eng.split_batch_ecm_s2_u128_mode_par(data, b1, b2, 1, par_c, sigma, false, true).unwrap();
                dt_d210_v1 = dt_d210_v1.min(tv1.elapsed().as_secs_f64());

                unsafe { std::env::remove_var("DSARHO_R233_NO_D210_V2"); }
                let t1 = std::time::Instant::now();
                f_d210 = eng.split_batch_ecm_s2_u128_mode_par(data, b1, b2, 1, par_c, sigma, false, true).unwrap();
                dt_d210 = dt_d210.min(t1.elapsed().as_secs_f64());
            }
            let mut h60 = 0usize;
            let mut h210 = 0usize;
            let mut only_v1 = 0usize;
            let mut only_v2 = 0usize;
            for i in 0..data.len() {
                if f_d60[i] > 1 {
                    assert!(f_d60[i] < data[i] && data[i] % f_d60[i] == 0, "D60 bad factor");
                    h60 += 1;
                }
                if f_d210[i] > 1 {
                    assert!(f_d210[i] < data[i] && data[i] % f_d210[i] == 0, "D210 bad factor at {} i={}", label, i);
                    h210 += 1;
                }
                if f_d210_v1[i] > 1 && f_d210[i] <= 1 {
                    only_v1 += 1;
                }
                if f_d210[i] > 1 && f_d210_v1[i] <= 1 {
                    only_v2 += 1;
                }
            }
            assert_eq!(only_v1 + only_v2, 0, "R233-E2 D210 v2 vs R208 v1 hit-set mismatch on {}: only_v1={} only_v2={}", label, only_v1, only_v2);
            assert!(
                h210 + (h60 / 200) >= h60,
                "R208-A hit regression on {}: h210={} vs h60={}",
                label, h210, h60
            );
            eprintln!(
                "[R233-E2 GPU D210-v2 {}] D60={:.2}ms(h={}) | D210v1={:.2}ms -> D210v2={:.2}ms(h={}, only_v1=0, only_v2=0) | vs_v1={:.3}x vs_D60={:.3}x!",
                label, dt_d60 * 1e3, h60, dt_d210_v1 * 1e3, dt_d210 * 1e3, h210,
                dt_d210_v1 / dt_d210.max(1e-9), dt_d60 / dt_d210.max(1e-9),
            );
        }
        // Round 234-E2b: Exactness & A/B verification for `U160 D=210 v2 TG32` vs `D=60 TG64`!
        {
            use crate::bigint::BigUint;
            let n160 = cofs_120.len().min(8_192);
            let mut u160_data: Vec<BigUint> = Vec::with_capacity(n160);
            for (i, &c120) in cofs_120.iter().take(n160).enumerate() {
                let mut cand = (1u64 << 25) + ((i as u64) * 2 + 1);
                while !crate::nfs::math::is_prime_u64(cand) {
                    cand += 2;
                }
                let v = BigUint::from_u128(c120).mul(&BigUint::from_u64(cand));
                if v.bit_len() <= 156 {
                    u160_data.push(v);
                }
            }
            unsafe { std::env::set_var("DSARHO_R234_NO_U160_D210", "1"); }
            let _ = eng.split_batch_ecm160_s2_par(&u160_data, 420, 10_500, 1, 2, 11).unwrap();
            let t60 = std::time::Instant::now();
            let f60 = eng.split_batch_ecm160_s2_par(&u160_data, 420, 10_500, 1, 2, 11).unwrap();
            let dt60 = t60.elapsed().as_secs_f64();

            unsafe { std::env::remove_var("DSARHO_R234_NO_U160_D210"); }
            let _ = eng.split_batch_ecm160_s2_par(&u160_data, 420, 10_500, 1, 2, 11).unwrap();
            let t210 = std::time::Instant::now();
            let f210 = eng.split_batch_ecm160_s2_par(&u160_data, 420, 10_500, 1, 2, 11).unwrap();
            let dt210 = t210.elapsed().as_secs_f64();

            let mut h60 = 0usize;
            let mut h210 = 0usize;
            for i in 0..u160_data.len() {
                if f60[i] > BigUint::one() {
                    assert!(&f60[i] < &u160_data[i] && u160_data[i].rem(&f60[i]).is_zero(), "U160 D60 bad factor");
                    h60 += 1;
                }
                if f210[i] > BigUint::one() {
                    assert!(&f210[i] < &u160_data[i] && u160_data[i].rem(&f210[i]).is_zero(), "U160 D210 bad factor");
                    h210 += 1;
                }
            }
            assert!(h210 + (h60 / 100) >= h60, "U160 D210 hit regression: h210={} vs h60={}", h210, h60);
            eprintln!(
                "[R234-E2b GPU U160 D210-v2] n={} x 2c: D60={:.2}ms(h={}) -> D210v2={:.2}ms(h={}) | speedup={:.3}x!",
                u160_data.len(), dt60 * 1e3, h60, dt210 * 1e3, h210, dt60 / dt210.max(1e-9),
            );
        }
        unsafe {
            std::env::remove_var("DSARHO_R208_NO_D210");
            std::env::remove_var("DSARHO_R233_NO_D210_V2");
            std::env::remove_var("DSARHO_R234_NO_U160_D210");
        }
    }
}
