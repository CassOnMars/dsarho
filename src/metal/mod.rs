//! Zero-dependency Apple Silicon Metal GPU runtime and compute engines.
//!
//! Provides unified-memory (`MTLResourceStorageModeShared`) GPU acceleration for:
//! 1. 256/512/1024-bit Parallel Distinguished-Point Pollard's Rho (`rho_gpu`)
//! 2. NFS-DL Pipelined Multi-Step Wiedemann Linear Algebra over F_q (`linalg_gpu`)
//! 3. NFS-DL 32 KB On-Chip Threadgroup-SRAM Special-q Lattice Sieving (`sieve_gpu`)
//!
//! Gracefully returns `None` on non-macOS systems or environments without GPU access.

#[cfg(target_os = "macos")]
pub mod cofactor_gpu;
#[cfg(target_os = "macos")]
pub mod linalg_gpu;
#[cfg(target_os = "macos")]
pub mod ntt_gpu;
#[cfg(target_os = "macos")]
pub mod polyselect_gpu;
#[cfg(target_os = "macos")]
pub mod rho_gpu;
#[cfg(target_os = "macos")]
pub mod schirokauer_gpu;
#[cfg(target_os = "macos")]
pub mod sieve_gpu;

use std::sync::atomic::{AtomicBool, Ordering};

/// Global toggle allowing `--no-gpu` CLI override for CPU-only A/B benchmarking.
static GPU_ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_gpu_enabled(enabled: bool) {
    GPU_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn is_gpu_enabled() -> bool {
    GPU_ENABLED.load(Ordering::Relaxed)
}

#[derive(Clone, Debug)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub max_tg_mem: u64,
    pub max_threads_per_tg: u64,
    pub working_set_mb: u64,
    pub unified_mem: bool,
}

#[cfg(target_os = "macos")]
mod ffi {
    use std::ffi::{CStr, CString, c_char, c_void};

    unsafe extern "C" {
        pub fn dsarho_mtl_create_ctx() -> *mut c_void;
        pub fn dsarho_mtl_destroy_ctx(ctx: *mut c_void);
        pub fn dsarho_mtl_device_info(
            ctx: *mut c_void,
            name_buf: *mut c_char,
            name_cap: usize,
            max_tg_mem: *mut u64,
            max_threads_per_tg: *mut u64,
            working_set_mb: *mut u64,
            unified_mem: *mut u32,
        ) -> i32;
        pub fn dsarho_mtl_compile_lib(
            ctx: *mut c_void,
            msl_src: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        pub fn dsarho_mtl_destroy_lib(lib: *mut c_void);
        pub fn dsarho_mtl_new_pso(
            ctx: *mut c_void,
            lib: *mut c_void,
            fn_name: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        pub fn dsarho_mtl_pso_max_tg(pso: *mut c_void) -> u64;
        pub fn dsarho_mtl_destroy_pso(pso: *mut c_void);
        pub fn dsarho_mtl_alloc_shared(ctx: *mut c_void, bytes: usize) -> *mut c_void;
        pub fn dsarho_mtl_alloc_private(ctx: *mut c_void, bytes: usize) -> *mut c_void;
        pub fn dsarho_mtl_buf_ptr(buf: *mut c_void) -> *mut c_void;
        pub fn dsarho_mtl_destroy_buf(buf: *mut c_void);
        pub fn dsarho_mtl_dispatch_threads_async(
            ctx: *mut c_void,
            pso: *mut c_void,
            bufs: *const *mut c_void,
            n_bufs: u32,
            bytes_data: *const c_void,
            bytes_len: u32,
            bytes_idx: u32,
            grid_x: u64,
            grid_y: u64,
            tg_x: u64,
            tg_y: u64,
        ) -> *mut c_void;
        pub fn dsarho_mtl_dispatch_threadgroups_async(
            ctx: *mut c_void,
            pso: *mut c_void,
            bufs: *const *mut c_void,
            n_bufs: u32,
            bytes_data: *const c_void,
            bytes_len: u32,
            bytes_idx: u32,
            num_tg_x: u64,
            num_tg_y: u64,
            tg_x: u64,
            tg_y: u64,
        ) -> *mut c_void;
        pub fn dsarho_mtl_wait_cmd(cmd: *mut c_void) -> i32;
        pub fn dsarho_mtl_run_krylov_batch(
            ctx: *mut c_void,
            pso_spmv_dot: *mut c_void,
            pso_reduce: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_u: *mut c_void,
            buf_x0: *mut c_void,
            buf_x1: *mut c_void,
            buf_partial: *mut c_void,
            buf_seq: *mut c_void,
            n: u32,
            start_step: u32,
            num_steps: u32,
            total_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_polyeval_batch(
            ctx: *mut c_void,
            pso_step: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_g_coeffs: *mut c_void,
            buf_z: *mut c_void,
            buf_x0: *mut c_void,
            buf_x1: *mut c_void,
            n: u32,
            start_step: u32,
            num_steps: u32,
            total_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_krylov_batch(
            ctx: *mut c_void,
            pso_step: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_u_rows: *mut c_void,
            buf_u_vals: *mut c_void,
            buf_x0: *mut c_void,
            buf_x1: *mut c_void,
            buf_seq: *mut c_void,
            n: u32,
            block_width: u32,
            sample_u_rows: u32,
            start_step: u32,
            num_steps: u32,
            total_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_tiled_krylov_batch(
            ctx: *mut c_void,
            pso_tiled: *mut c_void,
            pso_interior: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_u_rows: *mut c_void,
            buf_u_vals: *mut c_void,
            buf_x0: *mut c_void,
            buf_x1: *mut c_void,
            buf_seq: *mut c_void,
            n: u32,
            block_width: u32,
            sample_u_rows: u32,
            stripe_w: u32,
            num_stripes: u32,
            row_tile_h: u32,
            snake_order: u32,
            tile_dcsr_start: *const u32,
            tile_dcsr_count: *const u32,
            start_step: u32,
            num_steps: u32,
            total_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_horner_batch(
            ctx: *mut c_void,
            pso_horner: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_v: *mut c_void,
            buf_f: *mut c_void,
            buf_w0: *mut c_void,
            buf_w1: *mut c_void,
            n: u32,
            start_d: u32,
            num_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_tiled_horner_batch(
            ctx: *mut c_void,
            pso_tiled_horner: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_v: *mut c_void,
            buf_f: *mut c_void,
            buf_w0: *mut c_void,
            buf_w1: *mut c_void,
            n: u32,
            stripe_w: u32,
            num_stripes: u32,
            row_tile_h: u32,
            snake_order: u32,
            tile_dcsr_start: *const u32,
            tile_dcsr_count: *const u32,
            start_d: u32,
            num_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_sparse_v_horner_batch(
            ctx: *mut c_void,
            pso_spmv: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_v_col: *mut c_void,
            buf_f: *mut c_void,
            buf_w0: *mut c_void,
            buf_w1: *mut c_void,
            n: u32,
            b_width: u32,
            start_d: u32,
            num_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block_tiled_sparse_v_horner_batch(
            ctx: *mut c_void,
            pso_spmv: *mut c_void,
            pso_interior: *mut c_void,
            pso_zero: *mut c_void,
            pso_vadd: *mut c_void,
            buf_params: *mut c_void,
            csr_bufs: *const *mut c_void,
            buf_v_rows: *mut c_void,
            buf_f: *mut c_void,
            buf_w0: *mut c_void,
            buf_w1: *mut c_void,
            n: u32,
            w_stride: u32,
            b_width: u32,
            k_per_col: u32,
            stripe_w: u32,
            num_stripes: u32,
            row_tile_h: u32,
            snake_order: u32,
            tile_dcsr_start: *const u32,
            tile_dcsr_count: *const u32,
            start_d: u32,
            num_steps: u32,
            tg_size: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_schur_steps(
            ctx: *mut c_void,
            pso_set: *mut c_void,
            pso_wave: *mut c_void,
            pso_sub: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a12_bufs: *const *mut c_void,
            a21_bufs: *const *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_diag_kind: *mut c_void,
            buf_diag_inv: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_waves: u32,
            wave_starts: *const u32,
            wave_ends: *const u32,
            num_steps: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_schur_fr_steps(
            ctx: *mut c_void,
            pso_fr_build: *mut c_void,
            pso_fr_set: *mut c_void,
            pso_wave: *mut c_void,
            pso_sub: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a11_fr_off: *mut c_void,
            a11_fr_ent: *mut c_void,
            a12_bufs: *const *mut c_void,
            a21_bufs: *const *mut c_void,
            a21_fr_off: *mut c_void,
            a21_fr_ent: *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_diag_kind: *mut c_void,
            buf_diag_inv: *mut c_void,
            buf_fr_tab: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_fr_groups: u32,
            num_waves: u32,
            wave_starts: *const u32,
            wave_ends: *const u32,
            num_steps: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_sparse_lu_schur_steps(
            ctx: *mut c_void,
            pso_fr_build: *mut c_void,
            pso_fr_set: *mut c_void,
            pso_lu_wave: *mut c_void,
            pso_sub: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a11_fr_off: *mut c_void,
            a11_fr_ent: *mut c_void,
            a12_bufs: *const *mut c_void,
            a21_bufs: *const *mut c_void,
            a21_fr_off: *mut c_void,
            a21_fr_ent: *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_l_diag_kind: *mut c_void,
            buf_l_diag_inv: *mut c_void,
            buf_l_wave_rows: *mut c_void,
            num_l_waves: u32,
            l_wave_starts: *const u32,
            l_wave_ends: *const u32,
            u22_bufs: *const *mut c_void,
            buf_u_diag_kind: *mut c_void,
            buf_u_diag_inv: *mut c_void,
            buf_u_wave_rows: *mut c_void,
            num_u_waves: u32,
            u_wave_starts: *const u32,
            u_wave_ends: *const u32,
            buf_fr_tab: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_fr_groups: u32,
            num_steps: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_schur_soa20_steps(
            ctx: *mut c_void,
            pso_fr_build: *mut c_void,
            pso_fr3_build: *mut c_void,
            pso_fr1b_set: *mut c_void,
            pso_stripe_add: *mut c_void,
            pso_l22_wave: *mut c_void,
            pso_sub_a12: *mut c_void,
            pso_a11_sub_a12: *mut c_void,
            pso_stripe_dual: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a11_stripes: u32,
            a11_fr_dense: *mut c_void,
            a11_fr3_off: *mut c_void,
            a11_fr3_tok: *mut c_void,
            a12_bufs: *const *mut c_void,
            a12_stripes: u32,
            a21_bufs: *const *mut c_void,
            a21_stripes: u32,
            a21_fr_dense: *mut c_void,
            a21_fr3_off: *mut c_void,
            a21_fr3_tok: *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_diag_kind: *mut c_void,
            buf_diag_inv: *mut c_void,
            buf_fr_tab: *mut c_void,
            buf_fr3_tab: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_fr_groups: u32,
            num_fr3_groups: u32,
            b_width: u32,
            num_waves: u32,
            wave_starts: *const u32,
            wave_ends: *const u32,
            num_steps: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_sparse_lu_soa20_steps(
            ctx: *mut c_void,
            pso_fr_build: *mut c_void,
            pso_fr3_build: *mut c_void,
            pso_fr1b_set: *mut c_void,
            pso_stripe_add: *mut c_void,
            pso_lu_wave: *mut c_void,
            pso_l22_unit_wave: *mut c_void,
            pso_sub_a12: *mut c_void,
            pso_a11_sub_a12: *mut c_void,
            pso_stripe_dual: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a11_stripes: u32,
            a11_fr_dense: *mut c_void,
            a11_fr3_off: *mut c_void,
            a11_fr3_tok: *mut c_void,
            a12_bufs: *const *mut c_void,
            a12_stripes: u32,
            a21_bufs: *const *mut c_void,
            a21_stripes: u32,
            a21_fr_dense: *mut c_void,
            a21_fr3_off: *mut c_void,
            a21_fr3_tok: *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_l_diag_kind: *mut c_void,
            buf_l_diag_inv: *mut c_void,
            buf_l_wave_rows: *mut c_void,
            num_l_waves: u32,
            l_wave_starts: *const u32,
            l_wave_ends: *const u32,
            u22_bufs: *const *mut c_void,
            buf_u_diag_kind: *mut c_void,
            buf_u_diag_inv: *mut c_void,
            buf_u_wave_rows: *mut c_void,
            num_u_waves: u32,
            u_wave_starts: *const u32,
            u_wave_ends: *const u32,
            buf_fr_tab: *mut c_void,
            buf_fr3_tab: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_fr_groups: u32,
            num_fr3_groups: u32,
            b_width: u32,
            num_steps: u32,
            pso_cse_build: *mut c_void,
            buf_cse_pairs: *mut c_void,
            num_cse_pairs: u32,
        ) -> i32;
        pub fn dsarho_mtl_run_block16_sparse_lu_soa20_bw(
            ctx: *mut c_void,
            pso_fr_build: *mut c_void,
            pso_fr3_build: *mut c_void,
            pso_fr1b_set: *mut c_void,
            pso_stripe_add: *mut c_void,
            pso_lu_wave: *mut c_void,
            pso_l22_unit_wave: *mut c_void,
            pso_sub_a12: *mut c_void,
            pso_a11_sub_a12: *mut c_void,
            pso_stripe_dual: *mut c_void,
            q5: *const u32,
            r32m5: *const u32,
            q_inv32: u32,
            a11_bufs: *const *mut c_void,
            a11_stripes: u32,
            a11_fr_dense: *mut c_void,
            a11_fr3_off: *mut c_void,
            a11_fr3_tok: *mut c_void,
            a12_bufs: *const *mut c_void,
            a12_stripes: u32,
            a21_bufs: *const *mut c_void,
            a21_stripes: u32,
            a21_fr_dense: *mut c_void,
            a21_fr3_off: *mut c_void,
            a21_fr3_tok: *mut c_void,
            l22_bufs: *const *mut c_void,
            buf_l_diag_kind: *mut c_void,
            buf_l_diag_inv: *mut c_void,
            buf_l_wave_rows: *mut c_void,
            num_l_waves: u32,
            l_wave_starts: *const u32,
            l_wave_ends: *const u32,
            u22_bufs: *const *mut c_void,
            buf_u_diag_kind: *mut c_void,
            buf_u_diag_inv: *mut c_void,
            buf_u_wave_rows: *mut c_void,
            num_u_waves: u32,
            u_wave_starts: *const u32,
            u_wave_ends: *const u32,
            buf_fr_tab: *mut c_void,
            buf_fr3_tab: *mut c_void,
            buf_v0: *mut c_void,
            buf_v1: *mut c_void,
            buf_u: *mut c_void,
            n1: u32,
            k_dim: u32,
            num_fr_groups: u32,
            num_fr3_groups: u32,
            b_width: u32,
            num_steps: u32,
            pso_cse_build: *mut c_void,
            buf_cse_pairs: *mut c_void,
            num_cse_pairs: u32,
            extra: *const c_void,
        ) -> i32;
        pub fn dsarho_mtl_dispatch_sieve_pipeline_async(
            ctx: *mut c_void,
            pso_xform: *mut c_void,
            pso_zero: *mut c_void,
            pso_bucket: *mut c_void,
            pso_sieve: *mut c_void,
            pso_sieve_even: *mut c_void,
            pso_prep_ind: *mut c_void,
            pso_filt_rat: *mut c_void,
            pso_filt_alg: *mut c_void,
            pso_filt_cof: *mut c_void,
            buf_params: *mut c_void,
            buf_lats: *mut c_void,
            buf_rat_fb: *mut c_void,
            buf_alg_fb: *mut c_void,
            buf_rat_static: *mut c_void,
            buf_alg_static: *mut c_void,
            buf_rat_mapped: *mut c_void,
            buf_alg_mapped: *mut c_void,
            buf_bucket_counts: *mut c_void,
            buf_bucket_data: *mut c_void,
            buf_thresh: *mut c_void,
            buf_cand_count: *mut c_void,
            buf_cands: *mut c_void,
            buf_rat_count: *mut c_void,
            buf_rat_cands: *mut c_void,
            buf_alg_count: *mut c_void,
            buf_alg_cands: *mut c_void,
            buf_filt_count: *mut c_void,
            buf_filt_cands: *mut c_void,
            buf_filt_params: *mut c_void,
            buf_gm_rat: *mut c_void,
            buf_gm_alg: *mut c_void,
            buf_ind_rat: *mut c_void,
            buf_ind_alg: *mut c_void,
            buf_ind_cof: *mut c_void,
            num_q: u32,
            num_j_blks: u32,
            even_j_blks: u32,
            max_cands: u32,
            n_bucket_primes: u32,
            bucket_q_slab: u32,
            buckets_per_q: u32,
            n_total_fb: u32,
            sieve_tg_size: u32,
        ) -> *mut c_void;
        pub fn dsarho_mtl_dispatch_sieve_pipeline_bob_async(
            ctx: *mut c_void,
            pso_xform: *mut c_void,
            pso_zero: *mut c_void,
            pso_bob_l1: *mut c_void,
            pso_bob_l2: *mut c_void,
            pso_sieve: *mut c_void,
            pso_sieve_even: *mut c_void,
            pso_prep_ind: *mut c_void,
            pso_filt_rat: *mut c_void,
            pso_filt_alg: *mut c_void,
            pso_filt_cof: *mut c_void,
            buf_params: *mut c_void,
            buf_lats: *mut c_void,
            buf_rat_fb: *mut c_void,
            buf_alg_fb: *mut c_void,
            buf_rat_static: *mut c_void,
            buf_alg_static: *mut c_void,
            buf_rat_mapped: *mut c_void,
            buf_alg_mapped: *mut c_void,
            buf_sb_counts: *mut c_void,
            buf_sb_data: *mut c_void,
            buf_bucket_counts: *mut c_void,
            buf_bucket_data: *mut c_void,
            buf_thresh: *mut c_void,
            buf_cand_count: *mut c_void,
            buf_cands: *mut c_void,
            buf_rat_count: *mut c_void,
            buf_rat_cands: *mut c_void,
            buf_alg_count: *mut c_void,
            buf_alg_cands: *mut c_void,
            buf_filt_count: *mut c_void,
            buf_filt_cands: *mut c_void,
            buf_filt_params: *mut c_void,
            buf_gm_rat: *mut c_void,
            buf_gm_alg: *mut c_void,
            buf_ind_rat: *mut c_void,
            buf_ind_alg: *mut c_void,
            buf_ind_cof: *mut c_void,
            num_q: u32,
            num_j_blks: u32,
            even_j_blks: u32,
            max_cands: u32,
            n_bucket_primes: u32,
            bucket_q_slab: u32,
            stripe_shift: u32,
            num_stripes: u32,
            sb_cap: u32,
            bucket_num_sides: u32,
            n_total_fb: u32,
            sieve_tg_size: u32,
        ) -> *mut c_void;
        pub fn dsarho_mtl_dispatch_gfirst_bob_u30_async(
            ctx: *mut c_void,
            pso_xform: *mut c_void,
            pso_zero: *mut c_void,
            pso_bob_u30_l1: *mut c_void,
            pso_bob_u33_l1: *mut c_void,
            pso_bob_l2: *mut c_void,
            pso_sieve: *mut c_void,
            pso_sieve_even: *mut c_void,
            buf_params: *mut c_void,
            buf_lats: *mut c_void,
            buf_sram_fb: *mut c_void,
            buf_dummy_alg_fb: *mut c_void,
            buf_sram_static: *mut c_void,
            buf_dummy_alg_static: *mut c_void,
            buf_sram_mapped: *mut c_void,
            buf_dummy_alg_mapped: *mut c_void,
            buf_u30_fb: *mut c_void,
            buf_u33_fb: *mut c_void,
            buf_sb_counts: *mut c_void,
            buf_sb_data: *mut c_void,
            buf_bucket_counts: *mut c_void,
            buf_bucket_data: *mut c_void,
            buf_thresh: *mut c_void,
            buf_cand_count: *mut c_void,
            buf_cands: *mut c_void,
            num_q: u32,
            num_j_blks: u32,
            even_j_blks: u32,
            n_sram_fb: u32,
            n_u30_fb: u32,
            n_u33_fb: u32,
            bucket_q_slab: u32,
            stripe_shift: u32,
            num_stripes: u32,
            sb_cap: u32,
            sieve_tg_size: u32,
            batch_max_j: u32,
            j_chunk_rows: u32,
            rows_per_tg: u32,
            even_rows_per_tg: u32,
            pso_u30_xform: *mut c_void,
            pso_u30_walk: *mut c_void,
            buf_u30_roots: *mut c_void,
            u30_walk_step: u32,
            pso_u30_med: *mut c_void,
            n_u30_med: u32,
            pso_bob_u30_l1_hi: *mut c_void,
            n_u30_u31_split: u32,
            pso_u30_tgwin_w4: *mut c_void,
            n_u30_tgwin_w4_end: u32,
            pso_u30_tgwin_w16: *mut c_void,
            n_u30_tgwin_w16_end: u32,
            pso_u30_tgwin_w64: *mut c_void,
            n_u30_tgwin_w64_end: u32,
            pso_u30_med_simd: *mut c_void,
            n_u30_med_simd: u32,
            pso_u30_tgwin_w128: *mut c_void,
            n_u30_tgwin_w128_end: u32,
        ) -> *mut c_void;
        pub fn dsarho_mtl_run_ntt_mul_3prime(
            ctx: *mut c_void,
            pso_small1024: *mut c_void,
            pso_radix4: *mut c_void,
            pso_global: *mut c_void,
            pso_pointwise: *mut c_void,
            pso_garner: *mut c_void,
            buf_a_in: *mut c_void,
            buf_b_in: *mut c_void,
            buf_a_ntt: *mut c_void,
            buf_b_ntt: *mut c_void,
            buf_c_out: *mut c_void,
            buf_garner_out: *mut c_void,
            buf_tw_fwd: *mut c_void,
            buf_tw_inv: *mut c_void,
            n: u32,
            log_n: u32,
            out_len: u32,
            tw_stride: u32,
            is_square: i32,
            primes: *const u32,
            inv_ns: *const u32,
            inv_n_shoups: *const u32,
            mu_barretts: *const u64,
            garner_consts: *const u64,
            barrett_m_p2: u64,
        ) -> i32;
        pub fn dsarho_mtl_run_pm_ntt_matmul(
            ctx: *mut c_void,
            pso_unpack_dif1024: *mut c_void,
            pso_unpack_dif_r2: *mut c_void,
            pso_unpack_dif_r4: *mut c_void,
            pso_dif_radix4: *mut c_void,
            pso_dif1024: *mut c_void,
            pso_dit1024: *mut c_void,
            pso_radix4: *mut c_void,
            pso_global: *mut c_void,
            pso_gemm: *mut c_void,
            pso_gemm4x4: *mut c_void,
            pso_crt_batch: *mut c_void,
            buf_a_in: *mut c_void,
            buf_b_in: *mut c_void,
            buf_a_ntt: *mut c_void,
            buf_b_ntt: *mut c_void,
            buf_c_ntt: *mut c_void,
            buf_c_inv_ring: *mut c_void,
            buf_c_acc: *mut c_void,
            buf_frac_acc: *mut c_void,
            buf_out_q3: *mut c_void,
            buf_tw_fwd: *mut c_void,
            buf_tw_inv: *mut c_void,
            n: u32,
            log_n: u32,
            r_rows: u32,
            k_inner: u32,
            c_cols: u32,
            a_len: u32,
            b_len: u32,
            out_lo: u32,
            actual_out: u32,
            num_primes: u32,
            crt_batch_p: u32,
            prime_descs: *const DsarhoPmPrimeDesc,
            q_limbs: *const u64,
            q16_limbs: *const u64,
            p_mod_q: *const u64,
            q_inv64: u64,
        ) -> i32;
        pub fn dsarho_mtl_run_mnfs_shared_2tier(
            ctx: *mut c_void,
            mg_psos: *const *mut c_void,
            mg_bufs: *const *mut c_void,
            mg_u32: *const u32,
        ) -> i32;
        pub fn dsarho_mtl_run_mnfs_lattice_2tier(
            ctx: *mut c_void,
            mg_psos: *const *mut c_void,
            mg_bufs: *const *mut c_void,
            mg_u32: *const u32,
            buf_cc: *mut c_void,
            buf_cands: *mut c_void,
            buf_lats: *mut c_void,
        ) -> i32;
        pub fn dsarho_mtl_run_mnfs_s1b_from_s0_bins(
            ctx: *mut c_void,
            mg_psos: *const *mut c_void,
            mg_bufs: *const *mut c_void,
            mg_u32: *const u32,
            buf_lats: *mut c_void,
        ) -> i32;
        pub fn dsarho_mtl_dispatch_sieve_chained_multi_g_async(
            ctx: *mut c_void,
            pso_xform: *mut c_void,
            pso_zero: *mut c_void,
            pso_bucket: *mut c_void,
            pso_sieve: *mut c_void,
            pso_sieve_even: *mut c_void,
            buf_params: *mut c_void,
            buf_lats: *mut c_void,
            buf_rat_fb: *mut c_void,
            buf_alg_fb: *mut c_void,
            buf_rat_static: *mut c_void,
            buf_alg_static: *mut c_void,
            buf_rat_mapped: *mut c_void,
            buf_alg_mapped: *mut c_void,
            buf_bucket_counts: *mut c_void,
            buf_bucket_data: *mut c_void,
            buf_thresh: *mut c_void,
            buf_cand_count: *mut c_void,
            buf_cands: *mut c_void,
            num_q: u32,
            num_j_blks: u32,
            even_j_blks: u32,
            n_bucket_primes: u32,
            bucket_q_slab: u32,
            buckets_per_q: u32,
            n_total_fb: u32,
            sieve_tg_size: u32,
            mg_psos: *const *mut c_void,
            mg_bufs: *const *mut c_void,
            mg_u32: *const u32,
        ) -> *mut c_void;
        pub fn dsarho_mtl_run_ecm_split4(
            ctx: *mut c_void,
            pso_setup: *mut c_void,
            pso_s1: *mut c_void,
            pso_s2: *mut c_void,
            pso_gcd: *mut c_void,
            buf_prm: *mut c_void,
            buf_in: *mut c_void,
            buf_sc: *mut c_void,
            buf_masks: *mut c_void,
            buf_s1: *mut c_void,
            buf_acc: *mut c_void,
            buf_out: *mut c_void,
            total_thr: u64,
            tg_s2: u64,
        ) -> i32;
        pub fn dsarho_mtl_run_ecm_d210_aff(
            ctx: *mut c_void,
            pso_s1: *mut c_void,
            pso_walk: *mut c_void,
            pso_cont: *mut c_void,
            pso_sgcd: *mut c_void,
            pso_acc: *mut c_void,
            buf_in: *mut c_void,
            buf_sc: *mut c_void,
            buf_masks: *mut c_void,
            buf_scratch: *mut c_void,
            buf_state: *mut c_void,
            buf_ztot: *mut c_void,
            buf_out: *mut c_void,
            total_n: u32,
            par_c: u32,
            num_scalars: u32,
            sigma_base: u32,
            s2_k_min: u32,
            s2_len: u32,
            pad0: u32,
            wave_n: u32,
            k_chunk: u32,
        ) -> i32;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DsarhoPmPrimeDesc {
        pub p: u32,
        pub pow64_mod_p: u32,
        pub pow128_mod_p: u32,
        pub scale_final: u32,
        pub scale_shoup: u32,
        pub tw_offset: u32,
        pub mu_barrett: u64,
        pub inv_p_87: u64,
        pub crt_w: [u64; 4],
    }

    pub struct MetalContext {
        pub(crate) raw: *mut c_void,
    }
    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        pub fn new() -> Option<Self> {
            if !super::is_gpu_enabled() {
                return None;
            }
            let raw = unsafe { dsarho_mtl_create_ctx() };
            if raw.is_null() {
                None
            } else {
                Some(Self { raw })
            }
        }

        pub fn info(&self) -> super::MetalDeviceInfo {
            let mut name_buf = [0u8; 256];
            let mut max_tg_mem = 0u64;
            let mut max_threads_per_tg = 0u64;
            let mut working_set_mb = 0u64;
            let mut unified = 0u32;
            unsafe {
                dsarho_mtl_device_info(
                    self.raw,
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len(),
                    &mut max_tg_mem,
                    &mut max_threads_per_tg,
                    &mut working_set_mb,
                    &mut unified,
                );
            }
            let name = unsafe {
                CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            super::MetalDeviceInfo {
                name,
                max_tg_mem,
                max_threads_per_tg,
                working_set_mb,
                unified_mem: unified != 0,
            }
        }

        pub fn compile_lib(&self, source: &str) -> Result<MetalLibrary, String> {
            let csrc = CString::new(source).map_err(|_| "MSL source contains NUL byte".to_string())?;
            let mut err_buf = [0u8; 2048];
            let raw = unsafe {
                dsarho_mtl_compile_lib(
                    self.raw,
                    csrc.as_ptr(),
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                let msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                Err(msg)
            } else {
                Ok(MetalLibrary { raw })
            }
        }

        pub fn new_pso(&self, lib: &MetalLibrary, fn_name: &str) -> Result<MetalPso, String> {
            let cname = CString::new(fn_name).map_err(|_| "fn_name contains NUL".to_string())?;
            let mut err_buf = [0u8; 512];
            let raw = unsafe {
                dsarho_mtl_new_pso(
                    self.raw,
                    lib.raw,
                    cname.as_ptr(),
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                let msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                Err(msg)
            } else {
                Ok(MetalPso { raw })
            }
        }

        pub fn alloc_shared<T: Copy>(&self, count: usize) -> Option<MetalBuffer<T>> {
            let bytes = count.saturating_mul(std::mem::size_of::<T>()).max(16);
            let raw = unsafe { dsarho_mtl_alloc_shared(self.raw, bytes) };
            if raw.is_null() {
                return None;
            }
            let ptr = unsafe { dsarho_mtl_buf_ptr(raw) } as *mut T;
            Some(MetalBuffer { raw, ptr, len: count })
        }

        pub fn alloc_private<T: Copy>(&self, count: usize) -> Option<MetalBuffer<T>> {
            let bytes = count.saturating_mul(std::mem::size_of::<T>()).max(16);
            let raw = unsafe { dsarho_mtl_alloc_private(self.raw, bytes) };
            if raw.is_null() {
                return None;
            }
            Some(MetalBuffer { raw, ptr: std::ptr::null_mut(), len: count })
        }

        pub fn alloc_shared_from_slice<T: Copy>(&self, data: &[T]) -> Option<MetalBuffer<T>> {
            let mut buf = self.alloc_shared::<T>(data.len())?;
            if !data.is_empty() {
                buf.as_mut_slice().copy_from_slice(data);
            }
            Some(buf)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_threads_async(
            &self,
            pso: &MetalPso,
            bufs: &[*mut c_void],
            bytes_opt: Option<(&[u8], u32)>,
            grid: (u64, u64),
            tg: (u64, u64),
        ) -> MetalCmd {
            let (bptr, blen, bidx) = match bytes_opt {
                Some((s, idx)) => (s.as_ptr() as *const c_void, s.len() as u32, idx),
                None => (std::ptr::null(), 0, 0),
            };
            let raw = unsafe {
                dsarho_mtl_dispatch_threads_async(
                    self.raw,
                    pso.raw,
                    bufs.as_ptr(),
                    bufs.len() as u32,
                    bptr,
                    blen,
                    bidx,
                    grid.0,
                    grid.1,
                    tg.0,
                    tg.1,
                )
            };
            MetalCmd { raw }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_threadgroups_async(
            &self,
            pso: &MetalPso,
            bufs: &[*mut c_void],
            bytes_opt: Option<(&[u8], u32)>,
            num_tg: (u64, u64),
            tg: (u64, u64),
        ) -> MetalCmd {
            let (bptr, blen, bidx) = match bytes_opt {
                Some((s, idx)) => (s.as_ptr() as *const c_void, s.len() as u32, idx),
                None => (std::ptr::null(), 0, 0),
            };
            let raw = unsafe {
                dsarho_mtl_dispatch_threadgroups_async(
                    self.raw,
                    pso.raw,
                    bufs.as_ptr(),
                    bufs.len() as u32,
                    bptr,
                    blen,
                    bidx,
                    num_tg.0,
                    num_tg.1,
                    tg.0,
                    tg.1,
                )
            };
            MetalCmd { raw }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn run_ecm_split4(
            &self,
            pso_setup: &MetalPso,
            pso_s1: &MetalPso,
            pso_s2: &MetalPso,
            pso_gcd: &MetalPso,
            buf_prm: *mut c_void,
            buf_in: *mut c_void,
            buf_sc: *mut c_void,
            buf_masks: *mut c_void,
            buf_s1: *mut c_void,
            buf_acc: *mut c_void,
            buf_out: *mut c_void,
            total_thr: u64,
            tg_s2: u64,
        ) -> bool {
            unsafe {
                dsarho_mtl_run_ecm_split4(
                    self.raw,
                    pso_setup.raw,
                    pso_s1.raw,
                    pso_s2.raw,
                    pso_gcd.raw,
                    buf_prm,
                    buf_in,
                    buf_sc,
                    buf_masks,
                    buf_s1,
                    buf_acc,
                    buf_out,
                    total_thr,
                    tg_s2,
                ) != 0
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn run_ecm_d210_aff(
            &self,
            pso_s1: &MetalPso,
            pso_walk: &MetalPso,
            pso_cont: &MetalPso,
            pso_sgcd: &MetalPso,
            pso_acc: &MetalPso,
            buf_in: *mut c_void,
            buf_sc: *mut c_void,
            buf_masks: *mut c_void,
            buf_scratch: *mut c_void,
            buf_state: *mut c_void,
            buf_ztot: *mut c_void,
            buf_out: *mut c_void,
            total_n: u32,
            par_c: u32,
            num_scalars: u32,
            sigma_base: u32,
            s2_k_min: u32,
            s2_len: u32,
            pad0: u32,
            wave_n: u32,
            k_chunk: u32,
        ) -> bool {
            unsafe {
                dsarho_mtl_run_ecm_d210_aff(
                    self.raw,
                    pso_s1.raw,
                    pso_walk.raw,
                    pso_cont.raw,
                    pso_sgcd.raw,
                    pso_acc.raw,
                    buf_in,
                    buf_sc,
                    buf_masks,
                    buf_scratch,
                    buf_state,
                    buf_ztot,
                    buf_out,
                    total_n,
                    par_c,
                    num_scalars,
                    sigma_base,
                    s2_k_min,
                    s2_len,
                    pad0,
                    wave_n,
                    k_chunk,
                ) != 0
            }
        }
    }

    impl Drop for MetalContext {
        fn drop(&mut self) {
            unsafe { dsarho_mtl_destroy_ctx(self.raw) };
        }
    }

    pub struct MetalLibrary {
        pub(crate) raw: *mut c_void,
    }
    unsafe impl Send for MetalLibrary {}
    unsafe impl Sync for MetalLibrary {}
    impl Drop for MetalLibrary {
        fn drop(&mut self) {
            unsafe { dsarho_mtl_destroy_lib(self.raw) };
        }
    }

    pub struct MetalPso {
        pub(crate) raw: *mut c_void,
    }
    unsafe impl Send for MetalPso {}
    unsafe impl Sync for MetalPso {}
    impl MetalPso {
        pub fn max_tg(&self) -> u64 {
            unsafe { dsarho_mtl_pso_max_tg(self.raw) }
        }
    }
    impl Drop for MetalPso {
        fn drop(&mut self) {
            unsafe { dsarho_mtl_destroy_pso(self.raw) };
        }
    }

    pub struct MetalBuffer<T: Copy> {
        pub(crate) raw: *mut c_void,
        ptr: *mut T,
        len: usize,
    }
    unsafe impl<T: Copy + Send> Send for MetalBuffer<T> {}
    unsafe impl<T: Copy + Sync> Sync for MetalBuffer<T> {}

    impl<T: Copy> MetalBuffer<T> {
        #[inline]
        pub fn raw(&self) -> *mut c_void {
            self.raw
        }
        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
        #[inline]
        pub fn as_slice(&self) -> &[T] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            if self.len == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
            }
        }
    }

    impl<T: Copy> Drop for MetalBuffer<T> {
        fn drop(&mut self) {
            unsafe { dsarho_mtl_destroy_buf(self.raw) };
        }
    }

    pub struct MetalCmd {
        raw: *mut c_void,
    }
    unsafe impl Send for MetalCmd {}

    impl MetalCmd {
        pub(crate) unsafe fn from_raw(raw: *mut c_void) -> Self {
            Self { raw }
        }
        pub fn wait(mut self) -> bool {
            let p = self.raw;
            self.raw = std::ptr::null_mut();
            unsafe { dsarho_mtl_wait_cmd(p) != 0 }
        }
    }
    impl Drop for MetalCmd {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { dsarho_mtl_wait_cmd(self.raw) };
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use ffi::*;

/// Query active Apple Silicon Metal GPU if enabled and available.
pub fn probe_device() -> Option<MetalDeviceInfo> {
    #[cfg(target_os = "macos")]
    {
        let ctx = MetalContext::new()?;
        Some(ctx.info())
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}
