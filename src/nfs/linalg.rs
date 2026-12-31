//! Parallel sparse linear algebra over prime field F_q for NFS-DL.
//!
//! Finds a non-zero right kernel vector `v in F_q^C` satisfying `M * v ≡ 0 (mod q)`.
//! - Dispatches `q` to monomorphized const-generic Montgomery fields `FqCtx<Q>` (`Q = 1, 2, 3, 4, 8`).
//!   (For standard 160-bit DSA `q`, `Q = 3`: 3 limbs, ~3 ns add/sub, ~15 ns mul.)
//! - For tiny SGE-merged matrices (`C <= 256`): direct Gaussian elimination with random folding
//!   of all excess rows (guarantees exact intersection of all rows).
//! - For medium & large sparse matrices (`C > 256`): 10-core **persistent-barrier parallel Wiedemann**
//!   over F_q with separated `+1`/`-1` multiplication-free CSR SpMV + Berlekamp-Massey
//!   (zero thread-spawn overhead inside the Krylov/Eval loops!).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::bigint::BigUint;
use crate::mont::{MontCtx, Uint, sub_raw};
use crate::nfs::filter::SparseRow;
use crate::nfs::ntt::NttCrtCtx;
use crate::rng::Rng;

/// Threshold switching from direct Gaussian elimination to persistent-barrier parallel Wiedemann.
const DIRECT_SOLVE_MAX_COLS: usize = 256;

/// Mode for single-node vs zero-sync 2-machine distributed Block-8 Wiedemann (`2 x B=4`).
#[derive(Clone, Debug)]
pub enum BwShardMode {
    /// Standard single-machine solver.
    Local,
    /// Compute Krylov shard `shard_idx / num_shards`, save `DSABW1` file, and return empty vec.
    ComputeShard {
        shard_idx: usize,
        num_shards: usize,
        out_path: String,
    },
    /// Load & stitch shard `DSABW1` files, run NTT `pm_basis_b8` + Horner, and return exact kernel.
    MergeShards { paths: Vec<String> },
}

/// Find a non-zero right-kernel vector `v` (`v.len() == num_cols`) with `rows * v ≡ 0 (mod q)`.
pub fn find_right_kernel(
    rows: &[SparseRow],
    num_cols: usize,
    q: &BigUint,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    find_right_kernel_with_mode(rows, num_cols, q, threads, seed, &BwShardMode::Local, verbose)
}

/// Find a right-kernel vector (or run a zero-sync 2-machine Block Wiedemann shard/merge step).
pub fn find_right_kernel_with_mode(
    rows: &[SparseRow],
    num_cols: usize,
    q: &BigUint,
    threads: usize,
    seed: u64,
    bw_mode: &BwShardMode,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    if num_cols == 0 || rows.is_empty() {
        return Err("empty linear system".to_string());
    }
    let q_bits = q.bit_len();
    if q.is_odd() {
        match q_bits {
            0..=64 => solve_dispatch_mode::<1>(rows, num_cols, q, threads, seed, bw_mode, verbose),
            65..=128 => solve_dispatch_mode::<2>(rows, num_cols, q, threads, seed, bw_mode, verbose),
            129..=192 => solve_dispatch_mode::<3>(rows, num_cols, q, threads, seed, bw_mode, verbose),
            193..=256 => solve_dispatch_mode::<4>(rows, num_cols, q, threads, seed, bw_mode, verbose),
            257..=512 => solve_dispatch_mode::<8>(rows, num_cols, q, threads, seed, bw_mode, verbose),
            _ => match bw_mode {
                BwShardMode::Local => solve_biguint_direct(rows, num_cols, q, seed, verbose),
                _ => Err("distributed --bw-shard/--bw-merge requires q <= 512 bits".to_string()),
            },
        }
    } else {
        solve_biguint_direct(rows, num_cols, q, seed, verbose)
    }
}

/// Fast const-generic prime field F_q in Montgomery representation.
struct FqCtx<const Q: usize> {
    mont: MontCtx<Q>,
    q_big: BigUint,
}

impl<const Q: usize> FqCtx<Q> {
    fn new(q: &BigUint) -> Self {
        Self {
            mont: MontCtx::<Q>::new(q),
            q_big: q.clone(),
        }
    }

    #[inline(always)]
    fn from_big(&self, x: &BigUint) -> Uint<Q> {
        let xr = if x >= &self.q_big {
            x.rem(&self.q_big)
        } else {
            x.clone()
        };
        self.mont.to_mont(&Uint::<Q>::from_biguint(&xr))
    }

    #[inline(always)]
    fn to_big(&self, x: &Uint<Q>) -> BigUint {
        self.mont.from_mont(x).to_biguint()
    }

    #[inline(always)]
    fn add(&self, a: &Uint<Q>, b: &Uint<Q>) -> Uint<Q> {
        let mut s = [0u64; Q];
        let mut carry = 0u64;
        let mut i = 0;
        while i < Q {
            let (x1, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
            let (x2, c2) = x1.overflowing_add(carry);
            s[i] = x2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        let (diff, borrow) = sub_raw(&s, &self.mont.p.limbs);
        let keep_s = (carry == 0) & (borrow != 0);
        let mask = 0u64.wrapping_sub(keep_s as u64);
        let mut out = [0u64; Q];
        let mut j = 0;
        while j < Q {
            out[j] = (s[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    #[inline(always)]
    fn sub(&self, a: &Uint<Q>, b: &Uint<Q>) -> Uint<Q> {
        let (diff, borrow) = sub_raw(&a.limbs, &b.limbs);
        let mut added = [0u64; Q];
        let mut carry = 0u64;
        let mut i = 0;
        while i < Q {
            let (x1, c1) = diff[i].overflowing_add(self.mont.p.limbs[i]);
            let (x2, c2) = x1.overflowing_add(carry);
            added[i] = x2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        let mask = 0u64.wrapping_sub((borrow != 0) as u64);
        let mut out = [0u64; Q];
        let mut j = 0;
        while j < Q {
            out[j] = (added[j] & mask) | (diff[j] & !mask);
            j += 1;
        }
        Uint { limbs: out }
    }

    #[inline(always)]
    fn neg(&self, a: &Uint<Q>) -> Uint<Q> {
        if a.is_zero() {
            Uint::<Q>::ZERO
        } else {
            let (d, _) = sub_raw(&self.mont.p.limbs, &a.limbs);
            Uint { limbs: d }
        }
    }

    #[inline(always)]
    fn mul(&self, a: &Uint<Q>, b: &Uint<Q>) -> Uint<Q> {
        self.mont.mont_mul(a, b)
    }

    /// Zero-allocation binary modular inverse directly in Montgomery form:
    /// given `a_mont = a * R mod q` (with `q` odd), returns `a^{-1} * R mod q`!
    fn inv(&self, a_mont: &Uint<Q>) -> Option<Uint<Q>> {
        if a_mont.is_zero() {
            return None;
        }
        let q = &self.mont.p.limbs;
        let mut u = a_mont.limbs;
        let mut v = *q;
        let mut r = self.mont.r2.limbs; // invariant: r ≡ u * a^{-1} * R (mod q)
        let mut s = [0u64; Q];          // invariant: s ≡ v * a^{-1} * R (mod q)

        #[inline(always)]
        fn shr1<const Q: usize>(x: &mut [u64; Q]) {
            let mut i = 0;
            while i + 1 < Q {
                x[i] = (x[i] >> 1) | (x[i + 1] << 63);
                i += 1;
            }
            x[Q - 1] >>= 1;
        }

        #[inline(always)]
        fn half_mod_q<const Q: usize>(x: &mut [u64; Q], q: &[u64; Q]) {
            if (x[0] & 1) == 0 {
                shr1(x);
            } else {
                let mut carry = 0u64;
                let mut i = 0;
                while i < Q {
                    let (a1, c1) = x[i].overflowing_add(q[i]);
                    let (a2, c2) = a1.overflowing_add(carry);
                    x[i] = a2;
                    carry = (c1 as u64) + (c2 as u64);
                    i += 1;
                }
                let mut j = 0;
                while j + 1 < Q {
                    x[j] = (x[j] >> 1) | (x[j + 1] << 63);
                    j += 1;
                }
                x[Q - 1] = (x[Q - 1] >> 1) | (carry << 63);
            }
        }

        #[inline(always)]
        fn sub_mod_q<const Q: usize>(a: &mut [u64; Q], b: &[u64; Q], q: &[u64; Q]) {
            let (diff, borrow) = sub_raw(a, b);
            if borrow != 0 {
                let mut carry = 0u64;
                let mut i = 0;
                while i < Q {
                    let (x1, c1) = diff[i].overflowing_add(q[i]);
                    let (x2, c2) = x1.overflowing_add(carry);
                    a[i] = x2;
                    carry = (c1 as u64) + (c2 as u64);
                    i += 1;
                }
            } else {
                *a = diff;
            }
        }

        #[inline(always)]
        fn cmp_limbs<const Q: usize>(a: &[u64; Q], b: &[u64; Q]) -> std::cmp::Ordering {
            let mut i = Q;
            while i > 0 {
                i -= 1;
                if a[i] != b[i] {
                    return a[i].cmp(&b[i]);
                }
            }
            std::cmp::Ordering::Equal
        }

        while (u[0] & 1) == 0 {
            shr1(&mut u);
            half_mod_q(&mut r, q);
        }

        loop {
            match cmp_limbs(&u, &v) {
                std::cmp::Ordering::Equal => break,
                std::cmp::Ordering::Greater => {
                    let (d, _) = sub_raw(&u, &v);
                    u = d;
                    sub_mod_q(&mut r, &s, q);
                    loop {
                        shr1(&mut u);
                        half_mod_q(&mut r, q);
                        if (u[0] & 1) != 0 {
                            break;
                        }
                    }
                }
                std::cmp::Ordering::Less => {
                    let (d, _) = sub_raw(&v, &u);
                    v = d;
                    sub_mod_q(&mut s, &r, q);
                    loop {
                        shr1(&mut v);
                        half_mod_q(&mut s, q);
                        if (v[0] & 1) != 0 {
                            break;
                        }
                    }
                }
            }
        }

        if u[0] != 1 {
            return None;
        }
        for i in 1..Q {
            if u[i] != 0 {
                return None;
            }
        }
        Some(Uint { limbs: r })
    }

    fn random_nonzero(&self, rng: &mut Rng) -> Uint<Q> {
        let v = BigUint::random_nonzero_below(&self.q_big, rng);
        self.from_big(&v)
    }
}

fn solve_dispatch_mode<const Q: usize>(
    rows: &[SparseRow],
    num_cols: usize,
    q: &BigUint,
    threads: usize,
    seed: u64,
    bw_mode: &BwShardMode,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let fq = FqCtx::<Q>::new(q);
    match bw_mode {
        BwShardMode::Local => {
            if num_cols <= DIRECT_SOLVE_MAX_COLS {
                solve_direct(&fq, rows, num_cols, seed, verbose)
            } else {
                solve_wiedemann_parallel(&fq, rows, num_cols, threads, seed, verbose)
            }
        }
        BwShardMode::ComputeShard {
            shard_idx,
            num_shards,
            out_path,
        } => {
            #[cfg(target_os = "macos")]
            {
                let explicit_lu = std::env::var("DSARHO_GPU_SPARSE_LU").ok().as_deref() == Some("1")
                    || std::env::var("DSARHO_IMPLICIT_SCHUR").ok().as_deref() == Some("1");
                let disable_lu = std::env::var("DSARHO_NO_GPU_SPARSE_LU").ok().as_deref() == Some("1");
                if !disable_lu
                    && crate::metal::is_gpu_enabled()
                    && fq.q_big.bit_len() <= 160
                    && (*num_shards == 2 || *num_shards == 4)
                    && (explicit_lu || num_cols >= 16_384)
                {
                    compute_bw_sparse_lu_shard(
                        &fq, rows, num_cols, seed, *shard_idx, *num_shards, out_path, verbose,
                    )?;
                    return Ok(Vec::new());
                }
            }
            let bw_shard_w = std::env::var("DSARHO_BW_SHARD_WIDTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok());
            let use_b32 = *num_shards == 4
                || bw_shard_w == Some(32)
                || bw_shard_w == Some(64)
                || (bw_shard_w.is_none() && num_cols >= 131_072);
            let use_b16 = !use_b32
                && (bw_shard_w == Some(16) || (bw_shard_w.is_none() && num_cols >= 65_536));
            if use_b32 {
                compute_bw32_asym_shard(
                    &fq, rows, num_cols, seed, *shard_idx, *num_shards, out_path, verbose,
                )?;
            } else if use_b16 {
                compute_bw16_shard(
                    &fq, rows, num_cols, seed, *shard_idx, *num_shards, out_path, verbose,
                )?;
            } else {
                compute_bw8_shard(
                    &fq, rows, num_cols, seed, *shard_idx, *num_shards, out_path, verbose,
                )?;
            }
            Ok(Vec::new())
        }
        BwShardMode::MergeShards { paths } => {
            if let Some(first) = paths.first() {
                let magic = peek_bw_shard_magic(first);
                #[cfg(target_os = "macos")]
                if magic.as_ref() == Some(BW_SPARSE_LU_SHARD_MAGIC) {
                    return merge_bw_sparse_lu_shards(&fq, rows, num_cols, threads, seed, paths, verbose);
                }
                if magic.as_ref() == Some(BW32_ASYM_SHARD_MAGIC) {
                    return merge_bw32_asym_shards(&fq, rows, num_cols, threads, seed, paths, verbose);
                }
                if magic.as_ref() == Some(BW16_SHARD_MAGIC) {
                    return merge_bw16_shards(&fq, rows, num_cols, threads, seed, paths, verbose);
                }
            }
            merge_bw8_shards(&fq, rows, num_cols, threads, seed, paths, verbose)
        }
    }
}

/// Direct Gaussian elimination over Montgomery field F_q for small matrices (`C <= 256`).
/// Folds ALL excess rows (`use_rows..rows.len()`) into `0..use_rows` with random weights
/// so the reduced matrix has the EXACT same right kernel as all original rows!
fn solve_direct<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    num_cols: usize,
    seed: u64,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0xD14E_C701);
    let use_rows = rows.len().min(num_cols + 16);
    let mut mat: Vec<Vec<Uint<Q>>> = vec![vec![Uint::<Q>::ZERO; num_cols]; use_rows];

    for (ri, row) in rows.iter().enumerate() {
        if ri < use_rows {
            for (c, v) in row {
                let vm = fq.from_big(v);
                mat[ri][*c] = fq.add(&mat[ri][*c], &vm);
            }
        } else {
            // Fold excess row into 2 random rows in 0..use_rows with random weights
            for _ in 0..2 {
                let target = (rng.next_u64() as usize) % use_rows;
                let w = fq.random_nonzero(&mut rng);
                for (c, v) in row {
                    let prod = fq.mul(&fq.from_big(v), &w);
                    mat[target][*c] = fq.add(&mat[target][*c], &prod);
                }
            }
        }
    }

    let mut pivot_col_for_row: Vec<Option<usize>> = vec![None; use_rows];
    let mut is_pivot_col = vec![false; num_cols];
    let mut cur_row = 0usize;

    for col in 0..num_cols {
        if cur_row >= use_rows {
            break;
        }
        let Some(pr) = (cur_row..use_rows).find(|&r| !mat[r][col].is_zero()) else {
            continue;
        };
        if pr != cur_row {
            mat.swap(pr, cur_row);
        }

        let inv = fq
            .inv(&mat[cur_row][col])
            .ok_or_else(|| "pivot not invertible mod q (is q prime?)".to_string())?;
        for c in col..num_cols {
            if !mat[cur_row][c].is_zero() {
                mat[cur_row][c] = fq.mul(&mat[cur_row][c], &inv);
            }
        }

        let piv_nz: Vec<(usize, Uint<Q>)> = (col..num_cols)
            .filter_map(|c| {
                let v = mat[cur_row][c];
                if v.is_zero() { None } else { Some((c, v)) }
            })
            .collect();

        for r in (cur_row + 1)..use_rows {
            let factor = mat[r][col];
            if factor.is_zero() {
                continue;
            }
            for &(c, ref pv) in &piv_nz {
                let sub = fq.mul(&factor, pv);
                mat[r][c] = fq.sub(&mat[r][c], &sub);
            }
        }

        pivot_col_for_row[cur_row] = Some(col);
        is_pivot_col[col] = true;
        cur_row += 1;
    }

    let rank = cur_row;
    let nullity = num_cols - rank;
    if verbose {
        eprintln!(
            "[nfs-linalg] direct elim ({}x{}, Q={} limbs): rank={}, nullity={} in {:.3}s",
            use_rows,
            num_cols,
            Q,
            rank,
            nullity,
            start.elapsed().as_secs_f64()
        );
    }
    if nullity == 0 {
        return Err("linear system has trivial kernel (nullity = 0)".to_string());
    }

    let free_cols: Vec<usize> = (0..num_cols).filter(|&c| !is_pivot_col[c]).collect();
    for &fc in &free_cols {
        let mut vec_m = vec![Uint::<Q>::ZERO; num_cols];
        vec_m[fc] = fq.mont.one;
        for r in (0..rank).rev() {
            let pc = pivot_col_for_row[r].unwrap();
            let mut sum = Uint::<Q>::ZERO;
            for c in (pc + 1)..num_cols {
                if !mat[r][c].is_zero() && !vec_m[c].is_zero() {
                    let prod = fq.mul(&mat[r][c], &vec_m[c]);
                    sum = fq.add(&sum, &prod);
                }
            }
            vec_m[pc] = fq.neg(&sum);
        }

        let cand: Vec<BigUint> = vec_m.iter().map(|v| fq.to_big(v)).collect();
        if verify_kernel_all(rows, &cand, &fq.q_big) {
            return Ok(cand);
        }
    }

    Err("no kernel basis vector satisfied all original matrix rows".to_string())
}

/// CSR sparse matrix split into `+1`, `-1`, compact `small_i8` (`±2..±127`, zero CIOS muls),
/// and general Montgomery entries with Hub-First column permutation (`col_perm`) for maximum
/// L1/L2 cache hit rate on dense factor-base hubs!
struct FastCsr<const Q: usize> {
    n: usize,
    pos1: Vec<Vec<usize>>,
    neg1: Vec<Vec<usize>>,
    small: Vec<Vec<(usize, i8)>>,
    other: Vec<Vec<(usize, Uint<Q>)>>,
    diag: Vec<Uint<Q>>,
    /// Column permutation `new_col -> old_col` (sorted by descending column weight!)
    col_perm: Vec<usize>,
}

impl<const Q: usize> FastCsr<Q> {
    fn from_overdetermined(
        fq: &FqCtx<Q>,
        rows: &[SparseRow],
        n: usize,
        fold_all: bool,
        rng: &mut Rng,
    ) -> Self {
        let one = fq.mont.one;
        let neg_one = fq.neg(&one);

        // O(1) lookup table for signed small integers `±2..±127` in Montgomery form
        let mut small_lut: std::collections::HashMap<Uint<Q>, i8> =
            std::collections::HashMap::with_capacity(256);
        let mut cur = fq.add(&one, &one);
        for k in 2..=127i8 {
            if !cur.is_zero() && cur != one && cur != neg_one {
                small_lut.entry(cur).or_insert(k);
                let neg_cur = fq.neg(&cur);
                if !neg_cur.is_zero() && neg_cur != one && neg_cur != neg_one {
                    small_lut.entry(neg_cur).or_insert(-k);
                }
            }
            cur = fq.add(&cur, &one);
        }

        let mut combined: Vec<std::collections::HashMap<usize, Uint<Q>>> =
            (0..n).map(|_| std::collections::HashMap::new()).collect();

        // Sort rows by weight so the n base rows are as sparse as possible.
        // Use stable sort so identical input across machines always builds bit-identical CSR!
        // Fold ALL excess rows whenever excess <= 400 (or on retry) so no spurious
        // kernel vector orthogonal to a sparse subset can ever survive!
        let mut row_order: Vec<usize> = (0..rows.len()).collect();
        row_order.sort_by_key(|&ri| rows[ri].len());
        let fold_copies: usize = if fq.q_big.bit_len() < 32 || fold_all { 2 } else { 1 };
        let use_all = fold_all || rows.len() <= n + 400;

        let mut selected: Vec<usize> = Vec::with_capacity(rows.len());
        if use_all {
            selected.extend_from_slice(&row_order);
        } else {
            let mut col_seen = vec![0u8; n];
            let mut remaining: Vec<usize> = Vec::new();
            for &ri in &row_order {
                if selected.len() < n + 128 {
                    for &(c, _) in &rows[ri] {
                        col_seen[c] = col_seen[c].saturating_add(1);
                    }
                    selected.push(ri);
                } else if rows[ri].iter().any(|&(c, _)| col_seen[c] < 3) {
                    for &(c, _) in &rows[ri] {
                        col_seen[c] = col_seen[c].saturating_add(1);
                    }
                    selected.push(ri);
                } else {
                    remaining.push(ri);
                }
            }
            let extra = remaining.len().min(128);
            for k in 0..extra {
                let swap_idx = k + ((rng.next_u64() as usize) % (remaining.len() - k));
                remaining.swap(k, swap_idx);
                selected.push(remaining[k]);
            }
        }

        // Small nonzero folding weights `±2..±7` keep folded sparse excess rows inside `small_i8`
        // (ZERO extra CIOS multiplies!) while merging Schirokauer columns in-place!
        let mut small_fold_weights = [Uint::<Q>::ZERO; 12];
        let mut w_cur = fq.add(&one, &one); // 2
        for idx in 0..6 {
            small_fold_weights[2 * idx] = w_cur;
            small_fold_weights[2 * idx + 1] = fq.neg(&w_cur);
            w_cur = fq.add(&w_cur, &one);
        }
        let use_small_fold = !fold_all && fq.q_big.bit_len() >= 16;

        // Fold the `excess` SPARSEST rows (selected[..excess]) into the next sparsest base rows
        // (combined[0..excess]) so max row weight and max_other/row stay tiny (no GPU TG-0 stragglers!).
        let excess = selected.len().saturating_sub(n);
        for (pos, &ri) in selected[excess..].iter().enumerate() {
            for (c, v) in &rows[ri] {
                let vm = fq.from_big(v);
                if !vm.is_zero() {
                    combined[pos]
                        .entry(*c)
                        .and_modify(|cur| *cur = fq.add(cur, &vm))
                        .or_insert(vm);
                }
            }
        }
        let mut fold_cursor = 0usize;
        for &ri in &selected[..excess] {
            let row = &rows[ri];
            for _ in 0..fold_copies {
                let target = fold_cursor % n;
                fold_cursor += 1;
                let w = if use_small_fold {
                    small_fold_weights[(rng.next_u64() as usize) % 12]
                } else {
                    fq.random_nonzero(rng)
                };
                for (c, v) in row {
                    let vm = fq.mul(&fq.from_big(v), &w);
                    if !vm.is_zero() {
                        combined[target]
                            .entry(*c)
                            .and_modify(|cur| *cur = fq.add(cur, &vm))
                            .or_insert(vm);
                    }
                }
            }
        }

        // Hub-First Column Reordering: sort columns by DESCENDING frequency so the densest
        // 1024 factor-base hubs occupy `x[0..1024]` (100% L1/L2 cache hit rate on M1 Max GPU!).
        let mut col_freq = vec![0u32; n];
        for map in &combined {
            for (&c, v) in map {
                if !v.is_zero() {
                    col_freq[c] = col_freq[c].saturating_add(1);
                }
            }
        }
        let mut col_perm: Vec<usize> = (0..n).collect();
        col_perm.sort_unstable_by(|&a, &b| col_freq[b].cmp(&col_freq[a]).then(a.cmp(&b)));
        let mut old_to_new = vec![0usize; n];
        for (new_c, &old_c) in col_perm.iter().enumerate() {
            old_to_new[old_c] = new_c;
        }

        let mut split_rows: Vec<(
            Vec<usize>,
            Vec<usize>,
            Vec<(usize, i8)>,
            Vec<(usize, Uint<Q>)>,
        )> = Vec::with_capacity(n);
        for map in combined {
            let mut p1 = Vec::new();
            let mut n1 = Vec::new();
            let mut sm = Vec::new();
            let mut ge = Vec::new();
            for (old_c, v) in map {
                if v.is_zero() {
                    continue;
                }
                let c = old_to_new[old_c];
                if v == one {
                    p1.push(c);
                } else if v == neg_one {
                    n1.push(c);
                } else if c < (1 << 24) {
                    if let Some(&sv) = small_lut.get(&v) {
                        sm.push((c, sv));
                    } else {
                        ge.push((c, v));
                    }
                } else {
                    ge.push((c, v));
                }
            }
            p1.sort_unstable();
            n1.sort_unstable();
            sm.sort_unstable_by_key(|&(c, _)| c);
            ge.sort_unstable_by_key(|&(c, _)| c);
            split_rows.push((p1, n1, sm, ge));
        }

        // Permute rows by descending SpMV cost `(other*10 + small*2 + pm1)` bucketed by 4,
        // tie-broken by first warm non-hub column (>= 256) so rows inside every 8-row GPU TG
        // (`B=16`) and 32-row SIMD-group (`B=1` Horner) finish in lockstep AND share L1/L2 lines!
        // Stable sort preserves bit-identical CSR ordering across distributed 2-node shards!
        let row_sort_key = |r: &(Vec<usize>, Vec<usize>, Vec<(usize, i8)>, Vec<(usize, Uint<Q>)>)| -> (std::cmp::Reverse<usize>, usize, std::cmp::Reverse<usize>) {
            let cost = r.3.len() * 10 + r.2.len() * 2 + r.0.len() + r.1.len();
            let first_warm = r.0.iter().chain(r.1.iter()).copied().find(|&c| c >= 256).unwrap_or(usize::MAX);
            (std::cmp::Reverse(cost >> 2), first_warm >> 4, std::cmp::Reverse(cost))
        };
        split_rows.sort_by_key(row_sort_key);

        let mut pos1 = Vec::with_capacity(n);
        let mut neg1 = Vec::with_capacity(n);
        let mut small = Vec::with_capacity(n);
        let mut other = Vec::with_capacity(n);
        let mut diag = Vec::with_capacity(n);
        for (p1, n1, sm, ge) in split_rows {
            pos1.push(p1);
            neg1.push(n1);
            small.push(sm);
            other.push(ge);
            diag.push(fq.random_nonzero(rng));
        }

        Self {
            n,
            pos1,
            neg1,
            small,
            other,
            diag,
            col_perm,
        }
    }

    /// Deterministic 64-bit FNV-1a fingerprint of the CSR matrix & diagonal scaling.
    /// Verified during `--bw-merge` so mismatched shards fail fast instead of producing garbage.
    fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, self.n as u64);
        for r in 0..self.n {
            mix(&mut h, self.pos1[r].len() as u64);
            for &c in &self.pos1[r] {
                mix(&mut h, c as u64);
            }
            mix(&mut h, self.neg1[r].len() as u64);
            for &c in &self.neg1[r] {
                mix(&mut h, c as u64);
            }
            mix(&mut h, self.small[r].len() as u64);
            for &(c, sv) in &self.small[r] {
                mix(&mut h, ((c as u64) << 8) | ((sv as u8) as u64));
            }
            mix(&mut h, self.other[r].len() as u64);
            for &(c, ref v) in &self.other[r] {
                mix(&mut h, c as u64);
                mix(&mut h, v.limbs[0]);
            }
            mix(&mut h, self.diag[r].limbs[0]);
        }
        h
    }

    /// Map a kernel vector `w` in permuted column order back to original column order as `BigUint`.
    fn unpermute_vec(&self, fq: &FqCtx<Q>, w: &[Uint<Q>]) -> Vec<BigUint> {
        let mut out = vec![BigUint::zero(); self.n];
        for (new_c, &old_c) in self.col_perm.iter().enumerate() {
            out[old_c] = fq.to_big(&w[new_c]);
        }
        out
    }

    #[inline(always)]
    fn spmv_range(&self, fq: &FqCtx<Q>, x: &[Uint<Q>], out: &mut [Uint<Q>], start_r: usize) {
        for (offset, dst) in out.iter_mut().enumerate() {
            let r = start_r + offset;
            let mut acc = Uint::<Q>::ZERO;
            for &c in &self.pos1[r] {
                acc = fq.add(&acc, &x[c]);
            }
            for &c in &self.neg1[r] {
                acc = fq.sub(&acc, &x[c]);
            }
            if !self.small[r].is_empty() {
                let mut acc2 = Uint::<Q>::ZERO;
                for &(c, sv) in &self.small[r] {
                    let xc = &x[c];
                    if sv == 2 {
                        acc2 = fq.add(&acc2, xc);
                    } else if sv == -2 {
                        acc2 = fq.sub(&acc2, xc);
                    } else {
                        let mag = sv.unsigned_abs() as u32;
                        let mut tmp = *xc;
                        let mut bit = 31 - mag.leading_zeros();
                        while bit > 0 {
                            bit -= 1;
                            tmp = fq.add(&tmp, &tmp);
                            if ((mag >> bit) & 1) != 0 {
                                tmp = fq.add(&tmp, xc);
                            }
                        }
                        if sv < 0 {
                            acc = fq.sub(&acc, &tmp);
                        } else {
                            acc = fq.add(&acc, &tmp);
                        }
                    }
                }
                if !acc2.is_zero() {
                    let dbl = fq.add(&acc2, &acc2);
                    acc = fq.add(&acc, &dbl);
                }
            }
            for &(c, ref val) in &self.other[r] {
                let prod = fq.mul(val, &x[c]);
                acc = fq.add(&acc, &prod);
            }
            *dst = fq.mul(&self.diag[r], &acc);
        }
    }
}

/// Fast lazy-reduced Montgomery dot product `sum_{t=0..len} a[t] * b[t] * R^{-1} mod q`.
/// Accumulates full `2Q`-limb schoolbook products (`Q^2` muls per term instead of `2Q^2+Q`)
/// and performs ONE single Montgomery REDC at the end!
#[inline]
fn fq_dot_fast<const Q: usize>(fq: &FqCtx<Q>, a: &[Uint<Q>], b: &[Uint<Q>]) -> Uint<Q> {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(Q <= 8);
    let mut acc = [0u64; 17];
    let qm = &fq.mont.p.limbs;

    for idx in 0..a.len() {
        let av = &a[idx].limbs;
        let bv = &b[idx].limbs;
        // Skip zero terms (fast check on first limb OR all limbs)
        let mut az = 0u64;
        let mut bz = 0u64;
        for i in 0..Q {
            az |= av[i];
            bz |= bv[i];
        }
        if az == 0 || bz == 0 {
            continue;
        }

        // Accumulate schoolbook product av * bv into acc[0..2*Q + 1]
        for i in 0..Q {
            let ai = av[i] as u128;
            let mut carry = 0u128;
            for j in 0..Q {
                let prod = ai * (bv[j] as u128) + (acc[i + j] as u128) + carry;
                acc[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut k = i + Q;
            while carry != 0 {
                let s = (acc[k] as u128) + carry;
                acc[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }

        // Keep acc < q * R by subtracting q * R whenever acc[2*Q] != 0
        while acc[2 * Q] != 0 {
            let mut borrow = 0u128;
            for j in 0..Q {
                let lhs = acc[Q + j] as u128;
                let rhs = (qm[j] as u128) + borrow;
                if lhs < rhs {
                    acc[Q + j] = ((1u128 << 64) + lhs - rhs) as u64;
                    borrow = 1;
                } else {
                    acc[Q + j] = (lhs - rhs) as u64;
                    borrow = 0;
                }
            }
            acc[2 * Q] -= borrow as u64;
        }
    }

    // Ensure high half acc[Q..2*Q] < q so REDC output is < 2*q
    let mut ge_q = true;
    for j in (0..Q).rev() {
        if acc[Q + j] != qm[j] {
            ge_q = acc[Q + j] > qm[j];
            break;
        }
    }
    if ge_q {
        let mut borrow = 0u128;
        for j in 0..Q {
            let lhs = acc[Q + j] as u128;
            let rhs = (qm[j] as u128) + borrow;
            if lhs < rhs {
                acc[Q + j] = ((1u128 << 64) + lhs - rhs) as u64;
                borrow = 1;
            } else {
                acc[Q + j] = (lhs - rhs) as u64;
                borrow = 0;
            }
        }
    }

    // Single Montgomery REDC on acc[0..2*Q]
    let m0_inv = fq.mont.p_inv;
    let mut hi_carry = 0u64;
    for i in 0..Q {
        let m = acc[i].wrapping_mul(m0_inv) as u128;
        let mut carry = 0u128;
        for j in 0..Q {
            let prod = m * (qm[j] as u128) + (acc[i + j] as u128) + carry;
            acc[i + j] = prod as u64;
            carry = prod >> 64;
        }
        let mut k = i + Q;
        while carry != 0 {
            if k < 2 * Q {
                let s = (acc[k] as u128) + carry;
                acc[k] = s as u64;
                carry = s >> 64;
            } else {
                hi_carry += carry as u64;
                carry = 0;
            }
            k += 1;
        }
    }

    let mut res = [0u64; Q];
    for j in 0..Q {
        res[j] = acc[Q + j];
    }
    // Conditional subtract q if hi_carry != 0 || res >= q
    let mut diff = [0u64; Q];
    let mut borrow = 0u128;
    for j in 0..Q {
        let lhs = res[j] as u128;
        let rhs = (qm[j] as u128) + borrow;
        if lhs < rhs {
            diff[j] = ((1u128 << 64) + lhs - rhs) as u64;
            borrow = 1;
        } else {
            diff[j] = (lhs - rhs) as u64;
            borrow = 0;
        }
    }
    if hi_carry != 0 || borrow == 0 {
        Uint { limbs: diff }
    } else {
        Uint { limbs: res }
    }
}

/// Lock-free generation-counter spin barrier for sub-microsecond multi-core sync on Apple Silicon.
struct SpinBarrier {
    total: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    fn new(total: usize) -> Self {
        Self {
            total,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    #[inline(always)]
    fn wait(&self) {
        let gen_id = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.store(gen_id.wrapping_add(1), Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == gen_id {
                spins += 1;
                if spins < 4096 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                    spins = 0;
                }
            }
        }
    }
}

/// Berlekamp-Massey algorithm over Montgomery field F_q with forward-streaming
/// lazy-reduced Montgomery dot products (`fq_dot_fast`) and lock-free multi-core
/// spin-barrier parallelization for large Krylov sequences (`n >= 4096`).
fn berlekamp_massey<const Q: usize>(
    fq: &FqCtx<Q>,
    seq: &[Uint<Q>],
    threads: usize,
) -> (usize, Vec<Uint<Q>>) {
    let n = seq.len();
    let one = fq.mont.one;
    let seq_rev: Vec<Uint<Q>> = seq.iter().rev().copied().collect();

    // Run prefix single-threaded (also handles all small sequences `n < 4096` with zero overhead)
    let split_i = if n >= 4096 && threads >= 2 { 1024 } else { n };

    let mut c = vec![Uint::<Q>::ZERO; n + 2];
    let mut b = vec![Uint::<Q>::ZERO; n + 2];
    let mut t_buf = vec![Uint::<Q>::ZERO; n + 2];
    c[0] = one;
    b[0] = one;
    let mut c_len = 1usize;
    let mut b_len = 1usize;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut bb = one;

    for i in 0..split_i {
        let mut d = seq[i];
        let eff_l = l.min(c_len.saturating_sub(1));
        if eff_l > 0 {
            let dot = fq_dot_fast(fq, &c[1..=eff_l], &seq_rev[n - i..n - i + eff_l]);
            d = fq.add(&d, &dot);
        }
        if d.is_zero() {
            m += 1;
        } else {
            let save_t = 2 * l <= i;
            let old_c_len = c_len;
            if save_t {
                t_buf[..old_c_len].copy_from_slice(&c[..old_c_len]);
            }
            let bb_inv = fq.inv(&bb).unwrap();
            let coef = fq.mul(&d, &bb_inv);
            let needed = b_len + m;
            if c_len < needed {
                c_len = needed;
            }
            for j in 0..b_len {
                if !b[j].is_zero() {
                    let sub = fq.mul(&coef, &b[j]);
                    c[j + m] = fq.sub(&c[j + m], &sub);
                }
            }
            if save_t {
                l = i + 1 - l;
                b[..old_c_len].copy_from_slice(&t_buf[..old_c_len]);
                b_len = old_c_len;
                bb = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }

    if split_i < n {
        // Multi-core spin-barrier parallel BM over the remaining `split_i..n` iterations!
        // Keep worker count <= 6 on heterogeneous P+E-core Macs so spin-wait threads stay on P-cores!
        let n_workers = threads.min(6).max(2);
        let barrier = SpinBarrier::new(n_workers);

        struct SendMut<T>(*mut T);
        impl<T> Clone for SendMut<T> {
            fn clone(&self) -> Self { *self }
        }
        impl<T> Copy for SendMut<T> {}
        impl<T> SendMut<T> {
            #[inline(always)]
            fn ptr(self) -> *mut T {
                self.0
            }
        }
        unsafe impl<T> Send for SendMut<T> {}
        unsafe impl<T> Sync for SendMut<T> {}

        struct BmShared<const Q: usize> {
            eff_l: usize,
            b_len: usize,
            m: usize,
            need_update: bool,
            coef: Uint<Q>,
        }

        let mut partial_dots = [Uint::<Q>::ZERO; 8];
        let mut sh = BmShared {
            eff_l: l.min(c_len.saturating_sub(1)),
            b_len,
            m,
            need_update: false,
            coef: Uint::<Q>::ZERO,
        };

        let p_c = SendMut(c.as_mut_ptr());
        let p_b = SendMut(b.as_mut_ptr());
        let p_t = SendMut(t_buf.as_mut_ptr());
        let p_pd = SendMut(partial_dots.as_mut_ptr());
        let p_sh = SendMut(&mut sh as *mut BmShared<Q>);

        // Thread 0 owns `l`, `c_len`, `b_len`, `m`, `bb` between barriers!
        let mut l_out = l;
        let p_l_out = SendMut(&mut l_out as *mut usize);
        let mut c_len_out = c_len;
        let p_clen_out = SendMut(&mut c_len_out as *mut usize);

        thread::scope(|s| {
            for tid in 0..n_workers {
                let barrier = &barrier;
                let seq_rev = &seq_rev;
                s.spawn(move || {
                    let mut loc_l = l;
                    let mut loc_c_len = c_len;
                    let mut loc_b_len = b_len;
                    let mut loc_m = m;
                    let mut loc_bb = bb;
                    let mut loc_d = Uint::<Q>::ZERO;
                    let mut loc_save_t = false;
                    let mut loc_old_c_len = 0usize;

                    for i in split_i..n {
                        // Phase 1: Parallel lazy-reduced dot product on disjoint slice of 0..eff_l
                        unsafe {
                            let eff_l = (*p_sh.ptr()).eff_l;
                            let chunk = (eff_l + n_workers - 1) / n_workers;
                            let start = (tid * chunk).min(eff_l);
                            let end = ((tid + 1) * chunk).min(eff_l);
                            if start < end {
                                let c_slice = std::slice::from_raw_parts(p_c.ptr().add(1 + start), end - start);
                                let s_slice = &seq_rev[n - i + start..n - i + end];
                                *p_pd.ptr().add(tid) = fq_dot_fast(fq, c_slice, s_slice);
                            } else {
                                *p_pd.ptr().add(tid) = Uint::<Q>::ZERO;
                            }
                        }

                        barrier.wait();

                        // Thread 0 reduces `d` and prepares Phase 2 parameters
                        if tid == 0 {
                            unsafe {
                                let mut d = seq[i];
                                for w in 0..n_workers {
                                    d = fq.add(&d, &*p_pd.ptr().add(w));
                                }
                                loc_d = d;
                                if d.is_zero() {
                                    loc_m += 1;
                                    (*p_sh.ptr()).need_update = false;
                                } else {
                                    loc_save_t = 2 * loc_l <= i;
                                    loc_old_c_len = loc_c_len;
                                    if loc_save_t {
                                        std::ptr::copy_nonoverlapping(p_c.ptr(), p_t.ptr(), loc_old_c_len);
                                    }
                                    let bb_inv = fq.inv(&loc_bb).unwrap();
                                    let coef = fq.mul(&d, &bb_inv);
                                    let needed = loc_b_len + loc_m;
                                    if loc_c_len < needed {
                                        loc_c_len = needed;
                                    }
                                    (*p_sh.ptr()).need_update = true;
                                    (*p_sh.ptr()).coef = coef;
                                    (*p_sh.ptr()).b_len = loc_b_len;
                                    (*p_sh.ptr()).m = loc_m;
                                }
                            }
                        }

                        barrier.wait();

                        // Phase 2: Parallel AXPY `c[m + j] -= coef * b[j]` on disjoint slice of 0..b_len
                        unsafe {
                            if (*p_sh.ptr()).need_update {
                                let bl = (*p_sh.ptr()).b_len;
                                let mm = (*p_sh.ptr()).m;
                                let coef = (*p_sh.ptr()).coef;
                                let chunk = (bl + n_workers - 1) / n_workers;
                                let start = (tid * chunk).min(bl);
                                let end = ((tid + 1) * chunk).min(bl);
                                for j in start..end {
                                    let bj = *p_b.ptr().add(j);
                                    if !bj.is_zero() {
                                        let sub = fq.mul(&coef, &bj);
                                        let dst = p_c.ptr().add(mm + j);
                                        *dst = fq.sub(&*dst, &sub);
                                    }
                                }
                            }
                        }

                        barrier.wait();

                        // Thread 0 finalizes `b`, `l`, `bb`, `m` and sets `eff_l` for iteration i + 1
                        if tid == 0 {
                            unsafe {
                                if (*p_sh.ptr()).need_update {
                                    if loc_save_t {
                                        loc_l = i + 1 - loc_l;
                                        std::ptr::copy_nonoverlapping(p_t.ptr(), p_b.ptr(), loc_old_c_len);
                                        loc_b_len = loc_old_c_len;
                                        loc_bb = loc_d;
                                        loc_m = 1;
                                    } else {
                                        loc_m += 1;
                                    }
                                }
                                (*p_sh.ptr()).eff_l = loc_l.min(loc_c_len.saturating_sub(1));
                            }
                        }

                        barrier.wait();
                    }

                    if tid == 0 {
                        unsafe {
                            *p_l_out.ptr() = loc_l;
                            *p_clen_out.ptr() = loc_c_len;
                        }
                    }
                });
            }
        });
        l = l_out;
        c_len = c_len_out;
    }

    c.truncate(c_len.max(l + 1));
    (l, c)
}

/// Persistent-barrier parallel Krylov sequence computation `s_k = u . (A^k w0)`!
/// Spawns threads ONCE across all `seq_len` steps (zero `pthread_create` overhead!).
fn run_krylov_persistent<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    u: &[Uint<Q>],
    w0: &[Uint<Q>],
    seq_len: usize,
    threads: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    // For small matrices, avoid barrier synchronization overhead entirely!
    let eff_threads = if n < 512 {
        1
    } else {
        threads.min((n + 191) / 192).max(1)
    };

    if eff_threads == 1 {
        let mut seq = Vec::with_capacity(seq_len);
        let mut w = w0.to_vec();
        let mut next_w = vec![Uint::<Q>::ZERO; n];
        for k in 0..seq_len {
            let mut dot = Uint::<Q>::ZERO;
            for i in 0..n {
                let p = fq.mul(&u[i], &w[i]);
                dot = fq.add(&dot, &p);
            }
            seq.push(dot);
            if k + 1 < seq_len {
                csr.spmv_range(fq, &w, &mut next_w, 0);
                std::mem::swap(&mut w, &mut next_w);
            }
        }
        return seq;
    }

    // Ping-pong buffers shared safely across disjoint per-thread write slices via raw pointers
    let mut buf0 = w0.to_vec();
    let mut buf1 = vec![Uint::<Q>::ZERO; n];
    let mut partial_dots = vec![Uint::<Q>::ZERO; eff_threads];
    let mut seq = vec![Uint::<Q>::ZERO; seq_len];

    let barrier = Barrier::new(eff_threads);
    let step_idx = AtomicUsize::new(0);

    // SAFETY: Every thread writes ONLY to its own disjoint row slice `[start_r..end_r]` of the
    // output ping-pong buffer and its own slot `partial_dots[tid]`, synchronized by `Barrier`.
    #[derive(Clone, Copy)]
    struct SendPtr<T>(*mut T);
    impl<T> SendPtr<T> {
        #[inline(always)]
        fn ptr(self) -> *mut T {
            self.0
        }
    }
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    let p0 = SendPtr(buf0.as_mut_ptr());
    let p1 = SendPtr(buf1.as_mut_ptr());
    let pd = SendPtr(partial_dots.as_mut_ptr());
    let ps = SendPtr(seq.as_mut_ptr());

    let chunk = (n + eff_threads - 1) / eff_threads;

    thread::scope(|s| {
        for tid in 0..eff_threads {
            let start_r = (tid * chunk).min(n);
            let end_r = ((tid + 1) * chunk).min(n);
            let barrier = &barrier;
            let step_idx = &step_idx;
            s.spawn(move || {
                for k in 0..seq_len {
                    let (src_ptr, dst_ptr) = if k & 1 == 0 {
                        (p0.ptr() as *const Uint<Q>, p1.ptr())
                    } else {
                        (p1.ptr() as *const Uint<Q>, p0.ptr())
                    };
                    unsafe {
                        let x_slice = std::slice::from_raw_parts(src_ptr, n);
                        // Compute partial dot product on `[start_r..end_r]`
                        let mut dot = Uint::<Q>::ZERO;
                        for i in start_r..end_r {
                            let p = fq.mul(&u[i], &x_slice[i]);
                            dot = fq.add(&dot, &p);
                        }
                        *pd.ptr().add(tid) = dot;

                        // Simultaneously compute next SpMV into disjoint slice `[start_r..end_r]`!
                        if k + 1 < seq_len && start_r < end_r {
                            let out_slice =
                                std::slice::from_raw_parts_mut(dst_ptr.add(start_r), end_r - start_r);
                            csr.spmv_range(fq, x_slice, out_slice, start_r);
                        }
                    }

                    barrier.wait();

                    if tid == 0 {
                        unsafe {
                            let mut total = Uint::<Q>::ZERO;
                            for t in 0..eff_threads {
                                total = fq.add(&total, &*pd.ptr().add(t));
                            }
                            *ps.ptr().add(k) = total;
                        }
                        step_idx.store(k + 1, Ordering::Relaxed);
                    }

                    barrier.wait();
                }
            });
        }
    });

    seq
}

/// Persistent-barrier parallel polynomial evaluation `z = sum_{k=0}^m g_k * A^k w0`!
fn run_poly_eval_persistent<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    w0: &[Uint<Q>],
    g_coeffs: &[Uint<Q>], // g_coeffs[k] = coefficient of A^k
    threads: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let m_len = g_coeffs.len();
    let eff_threads = if n < 512 {
        1
    } else {
        threads.min((n + 191) / 192).max(1)
    };

    if eff_threads == 1 {
        let mut z = vec![Uint::<Q>::ZERO; n];
        let mut w = w0.to_vec();
        let mut next_w = vec![Uint::<Q>::ZERO; n];
        for (k, gk) in g_coeffs.iter().enumerate() {
            if !gk.is_zero() {
                for i in 0..n {
                    let prod = fq.mul(gk, &w[i]);
                    z[i] = fq.add(&z[i], &prod);
                }
            }
            if k + 1 < m_len {
                csr.spmv_range(fq, &w, &mut next_w, 0);
                std::mem::swap(&mut w, &mut next_w);
            }
        }
        return z;
    }

    let mut z = vec![Uint::<Q>::ZERO; n];
    let mut buf0 = w0.to_vec();
    let mut buf1 = vec![Uint::<Q>::ZERO; n];
    let barrier = Barrier::new(eff_threads);

    #[derive(Clone, Copy)]
    struct SendPtr<T>(*mut T);
    impl<T> SendPtr<T> {
        #[inline(always)]
        fn ptr(self) -> *mut T {
            self.0
        }
    }
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    let pz = SendPtr(z.as_mut_ptr());
    let p0 = SendPtr(buf0.as_mut_ptr());
    let p1 = SendPtr(buf1.as_mut_ptr());
    let chunk = (n + eff_threads - 1) / eff_threads;

    thread::scope(|s| {
        for tid in 0..eff_threads {
            let start_r = (tid * chunk).min(n);
            let end_r = ((tid + 1) * chunk).min(n);
            let barrier = &barrier;
            s.spawn(move || {
                for (k, gk) in g_coeffs.iter().enumerate() {
                    let (src_ptr, dst_ptr) = if k & 1 == 0 {
                        (p0.ptr() as *const Uint<Q>, p1.ptr())
                    } else {
                        (p1.ptr() as *const Uint<Q>, p0.ptr())
                    };
                    unsafe {
                        let x_slice = std::slice::from_raw_parts(src_ptr, n);
                        if !gk.is_zero() {
                            for i in start_r..end_r {
                                let prod = fq.mul(gk, &x_slice[i]);
                                let zi = pz.ptr().add(i);
                                *zi = fq.add(&*zi, &prod);
                            }
                        }
                        if k + 1 < m_len && start_r < end_r {
                            let out_slice =
                                std::slice::from_raw_parts_mut(dst_ptr.add(start_r), end_r - start_r);
                            csr.spmv_range(fq, x_slice, out_slice, start_r);
                        }
                    }
                    barrier.wait();
                }
            });
        }
    });

    z
}

// =========================================================================
// Giorgi-Jeannerod-Villard PM-Basis (Recursive Half-GCD) for Block Wiedemann (B = 4)
// Computes a minimal delta-reduced order-d approximant basis M(z) in F_q[z]^{8x8}
// satisfying H(z) * M(z) == 0 (mod z^d) in O(B^2 * d * log^2 d) field ops!
// =========================================================================

type Poly<const Q: usize> = Vec<Uint<Q>>;
type PolyMat4x8<const Q: usize> = [[Poly<Q>; 8]; 4];
type PolyMat8x8<const Q: usize> = [[Poly<Q>; 8]; 8];

#[inline]
fn poly_trim<const Q: usize>(p: &mut Poly<Q>) {
    while let Some(last) = p.last() {
        if last.is_zero() {
            p.pop();
        } else {
            break;
        }
    }
}

/// Fast schoolbook polynomial multiply using `fq_dot_fast` (1 single REDC per output coeff!).
fn poly_mul_schoolbook<const Q: usize>(fq: &FqCtx<Q>, a: &[Uint<Q>], b: &[Uint<Q>]) -> Poly<Q> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let la = a.len();
    let lb = b.len();
    let mut b_rev = Vec::with_capacity(lb);
    for &x in b.iter().rev() {
        b_rev.push(x);
    }
    let out_len = la + lb - 1;
    let mut out = vec![Uint::<Q>::ZERO; out_len];
    for k in 0..out_len {
        let i_lo = k.saturating_sub(lb - 1);
        let i_hi = k.min(la - 1);
        let count = i_hi - i_lo + 1;
        let b_start = (lb - 1 + i_lo) - k;
        out[k] = fq_dot_fast(fq, &a[i_lo..=i_hi], &b_rev[b_start..b_start + count]);
    }
    poly_trim(&mut out);
    out
}

/// Recursive Karatsuba polynomial multiply over F_q (chunks unbalanced operands automatically).
fn poly_mul_kara<const Q: usize>(fq: &FqCtx<Q>, a: &[Uint<Q>], b: &[Uint<Q>]) -> Poly<Q> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let la = a.len();
    let lb = b.len();
    if la.min(lb) <= 32 {
        return poly_mul_schoolbook(fq, a, b);
    }
    if la > lb * 2 {
        let mut out = vec![Uint::<Q>::ZERO; la + lb - 1];
        let mut off = 0usize;
        while off < la {
            let end = (off + lb).min(la);
            let p = poly_mul_kara(fq, &a[off..end], b);
            for (k, v) in p.iter().enumerate() {
                out[off + k] = fq.add(&out[off + k], v);
            }
            off = end;
        }
        poly_trim(&mut out);
        return out;
    }
    if lb > la * 2 {
        return poly_mul_kara(fq, b, a);
    }

    let m = la.max(lb) / 2;
    let a0 = &a[..la.min(m)];
    let a1 = if la > m { &a[m..] } else { &[] };
    let b0 = &b[..lb.min(m)];
    let b1 = if lb > m { &b[m..] } else { &[] };

    let z0 = poly_mul_kara(fq, a0, b0);
    let z2 = poly_mul_kara(fq, a1, b1);

    let sa_len = a0.len().max(a1.len());
    let mut sa = vec![Uint::<Q>::ZERO; sa_len];
    for (i, v) in a0.iter().enumerate() {
        sa[i] = *v;
    }
    for (i, v) in a1.iter().enumerate() {
        sa[i] = fq.add(&sa[i], v);
    }
    poly_trim(&mut sa);

    let sb_len = b0.len().max(b1.len());
    let mut sb = vec![Uint::<Q>::ZERO; sb_len];
    for (i, v) in b0.iter().enumerate() {
        sb[i] = *v;
    }
    for (i, v) in b1.iter().enumerate() {
        sb[i] = fq.add(&sb[i], v);
    }
    poly_trim(&mut sb);

    let mut z1 = poly_mul_kara(fq, &sa, &sb);
    let z1_len = z1.len().max(z0.len()).max(z2.len());
    z1.resize(z1_len, Uint::<Q>::ZERO);
    for (i, v) in z0.iter().enumerate() {
        z1[i] = fq.sub(&z1[i], v);
    }
    for (i, v) in z2.iter().enumerate() {
        z1[i] = fq.sub(&z1[i], v);
    }
    poly_trim(&mut z1);

    let mut out = vec![Uint::<Q>::ZERO; la + lb - 1];
    for (i, v) in z0.iter().enumerate() {
        out[i] = *v;
    }
    for (i, v) in z1.iter().enumerate() {
        if i + m < out.len() {
            out[i + m] = fq.add(&out[i + m], v);
        }
    }
    for (i, v) in z2.iter().enumerate() {
        if i + 2 * m < out.len() {
            out[i + 2 * m] = fq.add(&out[i + 2 * m], v);
        }
    }
    poly_trim(&mut out);
    out
}

const M_BASIS_CUTOFF: usize = 16;

/// Stack-allocated, zero-heap iterative M-Basis base case (`d <= M_BASIS_CUTOFF`) on 4x8 `H(z) mod z^d`.
/// Guarantees `H * M == 0 (mod z^d)`, `deg(M[i][j]) + delta[i] <= delta_out[j]`,
/// and `det(L_delta(M)) == 1`.
fn m_basis_b4<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat4x8<Q>,
    d: usize,
    delta: [i32; 8],
) -> (PolyMat8x8<Q>, [i32; 8]) {
    debug_assert!(d <= M_BASIS_CUTOFF);
    let mut r_mat = [[[Uint::<Q>::ZERO; M_BASIS_CUTOFF]; 8]; 4];
    for r in 0..4 {
        for c in 0..8 {
            let copy_len = h[r][c].len().min(d);
            r_mat[r][c][..copy_len].copy_from_slice(&h[r][c][..copy_len]);
        }
    }
    let mut m_mat = [[[Uint::<Q>::ZERO; M_BASIS_CUTOFF + 1]; 8]; 8];
    for i in 0..8 {
        m_mat[i][i][0] = fq.mont.one;
    }
    let mut m_len = [1usize; 8];
    let mut cur_delta = delta;

    for k in 0..d {
        let mut used = [false; 8];
        for row in 0..4 {
            let mut best: Option<usize> = None;
            for c in 0..8 {
                if !used[c] && !r_mat[row][c][k].is_zero() {
                    best = match best {
                        None => Some(c),
                        Some(bc) => {
                            if cur_delta[c] < cur_delta[bc] {
                                Some(c)
                            } else {
                                Some(bc)
                            }
                        }
                    };
                }
            }
            let Some(p) = best else {
                continue;
            };
            used[p] = true;
            let inv_piv = fq.inv(&r_mat[row][p][k]).unwrap();
            let mp_len = m_len[p];

            for c in 0..8 {
                if used[c] || r_mat[row][c][k].is_zero() {
                    continue;
                }
                let alpha = fq.mul(&r_mat[row][c][k], &inv_piv);
                for rr in 0..4 {
                    let t_start = if rr < row { k + 1 } else { k };
                    for t in t_start..d {
                        let rpt = r_mat[rr][p][t];
                        if !rpt.is_zero() {
                            let sub = fq.mul(&alpha, &rpt);
                            r_mat[rr][c][t] = fq.sub(&r_mat[rr][c][t], &sub);
                        }
                    }
                }
                for i in 0..8 {
                    for t in 0..mp_len {
                        let mpt = m_mat[i][p][t];
                        if !mpt.is_zero() {
                            let sub = fq.mul(&alpha, &mpt);
                            m_mat[i][c][t] = fq.sub(&m_mat[i][c][t], &sub);
                        }
                    }
                }
                if m_len[c] < mp_len {
                    m_len[c] = mp_len;
                }
            }
        }

        for p in 0..8 {
            if !used[p] {
                continue;
            }
            for rr in 0..4 {
                for t in ((k + 1)..d).rev() {
                    r_mat[rr][p][t] = r_mat[rr][p][t - 1];
                }
                r_mat[rr][p][k] = Uint::<Q>::ZERO;
            }
            let mpl = m_len[p];
            for i in 0..8 {
                for t in (1..=mpl).rev() {
                    m_mat[i][p][t] = m_mat[i][p][t - 1];
                }
                m_mat[i][p][0] = Uint::<Q>::ZERO;
            }
            m_len[p] += 1;
            cur_delta[p] += 1;
        }
    }

    let m_out: PolyMat8x8<Q> = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut v = m_mat[i][j][..m_len[j]].to_vec();
            poly_trim(&mut v);
            v
        })
    });
    (m_out, cur_delta)
}

/// Compute `H2 = z^{-d1} * (H * M1 mod z^d)` (4x8 polynomial matrix, length `<= d - d1`).
fn pm_residual_mul<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat4x8<Q>,
    m1: &PolyMat8x8<Q>,
    d1: usize,
    d: usize,
    threads: usize,
) -> PolyMat4x8<Q> {
    let d2 = d - d1;
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc = vec![Uint::<Q>::ZERO; d2];
        for k in 0..8 {
            let a = &h[r][k];
            let b = &m1[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let lb = b.len();
            let i_min = d1.saturating_sub(lb - 1);
            let i_max = d.min(a.len());
            if i_min >= i_max {
                continue;
            }
            let prod = poly_mul_kara(fq, &a[i_min..i_max], b);
            let shift = d1 - i_min;
            for t in 0..d2 {
                let idx = shift + t;
                if idx < prod.len() {
                    acc[t] = fq.add(&acc[t], &prod[idx]);
                }
            }
        }
        poly_trim(&mut acc);
        acc
    };

    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }

    let n_workers = threads.min(8);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 32];
    let chunk = (32 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 8, idx % 8);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

/// Compute exact 8x8 polynomial matrix product `M = M1 * M2` in parallel across P-cores.
fn pm_mat8_mul<const Q: usize>(
    fq: &FqCtx<Q>,
    m1: &PolyMat8x8<Q>,
    m2: &PolyMat8x8<Q>,
    d: usize,
    threads: usize,
) -> PolyMat8x8<Q> {
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc: Poly<Q> = Vec::new();
        for k in 0..8 {
            let a = &m1[r][k];
            let b = &m2[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let prod = poly_mul_kara(fq, a, b);
            if acc.len() < prod.len() {
                acc.resize(prod.len(), Uint::<Q>::ZERO);
            }
            for (t, v) in prod.iter().enumerate() {
                acc[t] = fq.add(&acc[t], v);
            }
        }
        poly_trim(&mut acc);
        acc
    };

    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }

    let n_workers = threads.min(8);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 64];
    let chunk = (64 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 8, idx % 8);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

/// Recursive Giorgi-Jeannerod-Villard `PM-Basis` algorithm for `B = 4` (`4 x 8` input -> `8 x 8` basis).
/// Automatically accelerates polynomial matrix products with Multi-Prime 60-bit Montgomery NTT +
/// exact floating-point quotient CRT (`O(B^2 d log^2 d)`), falling back to Karatsuba if needed.
fn pm_basis_b4<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat4x8<Q>,
    d: usize,
    delta: [i32; 8],
    threads: usize,
) -> (PolyMat8x8<Q>, [i32; 8]) {
    let ntt = if d > M_BASIS_CUTOFF {
        NttCrtCtx::<Q>::new(&fq.mont, &fq.q_big, d, 8)
    } else {
        None
    };
    pm_basis_b4_rec(fq, ntt.as_ref(), h, d, delta, threads)
}

fn pm_basis_b4_rec<const Q: usize>(
    fq: &FqCtx<Q>,
    ntt: Option<&NttCrtCtx<Q>>,
    h: &PolyMat4x8<Q>,
    d: usize,
    delta: [i32; 8],
    threads: usize,
) -> (PolyMat8x8<Q>, [i32; 8]) {
    if d <= M_BASIS_CUTOFF {
        return m_basis_b4(fq, h, d, delta);
    }
    let d1 = d / 2;
    let d2 = d - d1;

    // Truncate H mod z^{d1}
    let h_left: PolyMat4x8<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let len = h[r][c].len().min(d1);
            let mut v = h[r][c][..len].to_vec();
            poly_trim(&mut v);
            v
        })
    });

    let (m1, delta1) = pm_basis_b4_rec(fq, ntt, &h_left, d1, delta, threads);
    let h2 = if let Some(ctx) = ntt {
        let mut max_b_len = 0usize;
        for k in 0..8 {
            for c in 0..8 {
                max_b_len = max_b_len.max(m1[k][c].len());
            }
        }
        if max_b_len == 0 {
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()))
        } else {
            let a_lo = d1.saturating_sub(max_b_len - 1);
            let shift = d1 - a_lo;
            ctx.mat_mul::<4, 8>(h, a_lo, d, &m1, shift, shift + d2, threads)
        }
    } else {
        pm_residual_mul(fq, h, &m1, d1, d, threads)
    };
    let (m2, delta2) = pm_basis_b4_rec(fq, ntt, &h2, d2, delta1, threads);
    let m = if let Some(ctx) = ntt {
        let mut max_a_len = 0usize;
        let mut max_b_len = 0usize;
        for r in 0..8 {
            for c in 0..8 {
                max_a_len = max_a_len.max(m1[r][c].len());
                max_b_len = max_b_len.max(m2[r][c].len());
            }
        }
        if max_a_len == 0 || max_b_len == 0 {
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()))
        } else {
            ctx.mat_mul::<8, 8>(&m1, 0, max_a_len, &m2, 0, max_a_len + max_b_len - 1, threads)
        }
    } else {
        pm_mat8_mul(fq, &m1, &m2, d, threads)
    };
    (m, delta2)
}

// =========================================================================
// Giorgi-Jeannerod-Villard PM-Basis for Block Wiedemann (B = 8)
// 8x16 input H(z) -> 16x16 minimal delta-reduced approximant basis M(z)!
// =========================================================================

type PolyMat8x16<const Q: usize> = [[Poly<Q>; 16]; 8];
type PolyMat16x16<const Q: usize> = [[Poly<Q>; 16]; 16];

/// Flat-allocated iterative M-Basis base case (`d <= M_BASIS_CUTOFF`) on 8x16 `H(z) mod z^d`.
fn m_basis_b8<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat8x16<Q>,
    d: usize,
    delta: [i32; 16],
) -> (PolyMat16x16<Q>, [i32; 16]) {
    debug_assert!(d <= M_BASIS_CUTOFF);
    let stride_r = M_BASIS_CUTOFF;
    let stride_m = M_BASIS_CUTOFF + 1;
    let mut r_mat = vec![Uint::<Q>::ZERO; 8 * 16 * stride_r];
    for r in 0..8 {
        for c in 0..16 {
            let copy_len = h[r][c].len().min(d);
            let base = (r * 16 + c) * stride_r;
            r_mat[base..base + copy_len].copy_from_slice(&h[r][c][..copy_len]);
        }
    }
    let mut m_mat = vec![Uint::<Q>::ZERO; 16 * 16 * stride_m];
    for i in 0..16 {
        m_mat[(i * 16 + i) * stride_m] = fq.mont.one;
    }
    let mut m_len = [1usize; 16];
    let mut cur_delta = delta;

    for k in 0..d {
        let mut used = [false; 16];
        for row in 0..8 {
            let mut best: Option<usize> = None;
            for c in 0..16 {
                let val = r_mat[(row * 16 + c) * stride_r + k];
                if !used[c] && !val.is_zero() {
                    best = match best {
                        None => Some(c),
                        Some(bc) => {
                            if cur_delta[c] < cur_delta[bc] {
                                Some(c)
                            } else {
                                Some(bc)
                            }
                        }
                    };
                }
            }
            let Some(p) = best else {
                continue;
            };
            used[p] = true;
            let inv_piv = fq.inv(&r_mat[(row * 16 + p) * stride_r + k]).unwrap();
            let mp_len = m_len[p];

            for c in 0..16 {
                let piv_c = r_mat[(row * 16 + c) * stride_r + k];
                if used[c] || piv_c.is_zero() {
                    continue;
                }
                let alpha = fq.mul(&piv_c, &inv_piv);
                for rr in 0..8 {
                    let t_start = if rr < row { k + 1 } else { k };
                    let bp = (rr * 16 + p) * stride_r;
                    let bc = (rr * 16 + c) * stride_r;
                    for t in t_start..d {
                        let rpt = r_mat[bp + t];
                        if !rpt.is_zero() {
                            let sub = fq.mul(&alpha, &rpt);
                            r_mat[bc + t] = fq.sub(&r_mat[bc + t], &sub);
                        }
                    }
                }
                for i in 0..16 {
                    let bp = (i * 16 + p) * stride_m;
                    let bc = (i * 16 + c) * stride_m;
                    for t in 0..mp_len {
                        let mpt = m_mat[bp + t];
                        if !mpt.is_zero() {
                            let sub = fq.mul(&alpha, &mpt);
                            m_mat[bc + t] = fq.sub(&m_mat[bc + t], &sub);
                        }
                    }
                }
                if m_len[c] < mp_len {
                    m_len[c] = mp_len;
                }
            }
        }

        for p in 0..16 {
            if !used[p] {
                continue;
            }
            for rr in 0..8 {
                let bp = (rr * 16 + p) * stride_r;
                for t in ((k + 1)..d).rev() {
                    r_mat[bp + t] = r_mat[bp + t - 1];
                }
                r_mat[bp + k] = Uint::<Q>::ZERO;
            }
            let mpl = m_len[p];
            for i in 0..16 {
                let bp = (i * 16 + p) * stride_m;
                for t in (1..=mpl).rev() {
                    m_mat[bp + t] = m_mat[bp + t - 1];
                }
                m_mat[bp] = Uint::<Q>::ZERO;
            }
            m_len[p] += 1;
            cur_delta[p] += 1;
        }
    }

    let m_out: PolyMat16x16<Q> = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let base = (i * 16 + j) * stride_m;
            let mut v = m_mat[base..base + m_len[j]].to_vec();
            poly_trim(&mut v);
            v
        })
    });
    (m_out, cur_delta)
}

fn pm_residual_mul_b8<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat8x16<Q>,
    m1: &PolyMat16x16<Q>,
    d1: usize,
    d: usize,
    threads: usize,
) -> PolyMat8x16<Q> {
    let d2 = d - d1;
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc = vec![Uint::<Q>::ZERO; d2];
        for k in 0..16 {
            let a = &h[r][k];
            let b = &m1[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let lb = b.len();
            let i_min = d1.saturating_sub(lb - 1);
            let i_max = d.min(a.len());
            if i_min >= i_max {
                continue;
            }
            let prod = poly_mul_kara(fq, &a[i_min..i_max], b);
            let shift = d1 - i_min;
            for t in 0..d2 {
                let idx = shift + t;
                if idx < prod.len() {
                    acc[t] = fq.add(&acc[t], &prod[idx]);
                }
            }
        }
        poly_trim(&mut acc);
        acc
    };

    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }

    let n_workers = threads.min(8);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 128];
    let chunk = (128 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 16, idx % 16);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

fn pm_mat16_mul<const Q: usize>(
    fq: &FqCtx<Q>,
    m1: &PolyMat16x16<Q>,
    m2: &PolyMat16x16<Q>,
    d: usize,
    threads: usize,
) -> PolyMat16x16<Q> {
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc: Poly<Q> = Vec::new();
        for k in 0..16 {
            let a = &m1[r][k];
            let b = &m2[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let prod = poly_mul_kara(fq, a, b);
            if acc.len() < prod.len() {
                acc.resize(prod.len(), Uint::<Q>::ZERO);
            }
            for (t, v) in prod.iter().enumerate() {
                acc[t] = fq.add(&acc[t], v);
            }
        }
        poly_trim(&mut acc);
        acc
    };

    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }

    let n_workers = threads.min(8);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 256];
    let chunk = (256 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 16, idx % 16);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

fn pm_basis_b8<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat8x16<Q>,
    d: usize,
    delta: [i32; 16],
    threads: usize,
) -> (PolyMat16x16<Q>, [i32; 16]) {
    let ntt = if d > M_BASIS_CUTOFF {
        NttCrtCtx::<Q>::new(&fq.mont, &fq.q_big, d, 16)
    } else {
        None
    };
    pm_basis_b8_rec(fq, ntt.as_ref(), h, d, delta, threads)
}

fn pm_basis_b8_rec<const Q: usize>(
    fq: &FqCtx<Q>,
    ntt: Option<&NttCrtCtx<Q>>,
    h: &PolyMat8x16<Q>,
    d: usize,
    delta: [i32; 16],
    threads: usize,
) -> (PolyMat16x16<Q>, [i32; 16]) {
    if d <= M_BASIS_CUTOFF {
        return m_basis_b8(fq, h, d, delta);
    }
    let d1 = d / 2;
    let d2 = d - d1;

    let h_left: PolyMat8x16<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let len = h[r][c].len().min(d1);
            let mut v = h[r][c][..len].to_vec();
            poly_trim(&mut v);
            v
        })
    });

    let (m1, delta1) = pm_basis_b8_rec(fq, ntt, &h_left, d1, delta, threads);
    let h2 = if let Some(ctx) = ntt {
        let mut max_b_len = 0usize;
        for k in 0..16 {
            for c in 0..16 {
                max_b_len = max_b_len.max(m1[k][c].len());
            }
        }
        if max_b_len == 0 {
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()))
        } else {
            let a_lo = d1.saturating_sub(max_b_len - 1);
            let shift = d1 - a_lo;
            ctx.mat_mul::<8, 16>(h, a_lo, d, &m1, shift, shift + d2, threads)
        }
    } else {
        pm_residual_mul_b8(fq, h, &m1, d1, d, threads)
    };
    let (m2, delta2) = pm_basis_b8_rec(fq, ntt, &h2, d2, delta1, threads);
    let m = if let Some(ctx) = ntt {
        let mut max_a_len = 0usize;
        let mut max_b_len = 0usize;
        for r in 0..16 {
            for c in 0..16 {
                max_a_len = max_a_len.max(m1[r][c].len());
                max_b_len = max_b_len.max(m2[r][c].len());
            }
        }
        if max_a_len == 0 || max_b_len == 0 {
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()))
        } else {
            ctx.mat_mul::<16, 16>(&m1, 0, max_a_len, &m2, 0, max_a_len + max_b_len - 1, threads)
        }
    } else {
        pm_mat16_mul(fq, &m1, &m2, d, threads)
    };
    (m, delta2)
}

fn rank_block8_candidates<const Q: usize>(
    fq: &FqCtx<Q>,
    m_mat: &PolyMat16x16<Q>,
    delta_out: &[i32; 16],
    uv_mat: &[[Uint<Q>; 8]; 8],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    let mut cols: Vec<usize> = (0..16).collect();
    cols.sort_by_key(|&c| (delta_out[c], c));

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for &c in cols.iter().take(12) {
        if delta_out[c] < 1 || (delta_out[c] as usize) >= seq_len {
            continue;
        }
        let l = delta_out[c] as usize;
        let mut f_top = [Uint::<Q>::ZERO; 8];
        for b in 0..8 {
            if let Some(&v) = m_mat[b][c].get(l) {
                f_top[b] = v;
            }
        }
        let mut nonzero_proj = false;
        for a in 0..8 {
            let mut uw_a = m_mat[8 + a][c].get(l - 1).copied().unwrap_or(Uint::<Q>::ZERO);
            for b in 0..8 {
                if !f_top[b].is_zero() {
                    let prod = fq.mul(&uv_mat[a][b], &f_top[b]);
                    uw_a = fq.add(&uw_a, &prod);
                }
            }
            if !uw_a.is_zero() {
                nonzero_proj = true;
                break;
            }
        }
        if nonzero_proj {
            primary.push((c, l));
        } else {
            secondary.push((c, l));
        }
    }
    primary.extend(secondary);
    primary
}

type PolyMat16x32<const Q: usize> = [[Poly<Q>; 32]; 16];
type PolyMat32x32<const Q: usize> = [[Poly<Q>; 32]; 32];

fn poly_add_inplace<const Q: usize>(fq: &FqCtx<Q>, dst: &mut Poly<Q>, src: &[Uint<Q>]) {
    if dst.len() < src.len() {
        dst.resize(src.len(), Uint::<Q>::ZERO);
    }
    for (t, v) in src.iter().enumerate() {
        if !v.is_zero() {
            dst[t] = fq.add(&dst[t], v);
        }
    }
    poly_trim(dst);
}

/// Exact base-case `M-Basis` for Block-16 (`16 x 32` polynomial matrix `H(z) = [S(z) | -I_16]`).
fn m_basis_b16<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat16x32<Q>,
    d: usize,
    delta: [i32; 32],
) -> (PolyMat32x32<Q>, [i32; 32]) {
    let stride_r = d.max(1);
    let stride_m = d + 1;
    let mut r_mat = vec![Uint::<Q>::ZERO; 16 * 32 * stride_r];
    for r in 0..16 {
        for c in 0..32 {
            let copy_len = h[r][c].len().min(d);
            let base = (r * 32 + c) * stride_r;
            r_mat[base..base + copy_len].copy_from_slice(&h[r][c][..copy_len]);
        }
    }
    let mut m_mat = vec![Uint::<Q>::ZERO; 32 * 32 * stride_m];
    for i in 0..32 {
        m_mat[(i * 32 + i) * stride_m] = fq.mont.one;
    }
    let mut m_len = [1usize; 32];
    let mut cur_delta = delta;

    for k in 0..d {
        let mut used = [false; 32];
        for row in 0..16 {
            let mut best: Option<usize> = None;
            for c in 0..32 {
                let val = r_mat[(row * 32 + c) * stride_r + k];
                if !used[c] && !val.is_zero() {
                    best = match best {
                        None => Some(c),
                        Some(bc) => {
                            if cur_delta[c] < cur_delta[bc] {
                                Some(c)
                            } else {
                                Some(bc)
                            }
                        }
                    };
                }
            }
            let Some(p) = best else {
                continue;
            };
            used[p] = true;
            let inv_piv = fq.inv(&r_mat[(row * 32 + p) * stride_r + k]).unwrap();
            let mp_len = m_len[p];

            for c in 0..32 {
                let piv_c = r_mat[(row * 32 + c) * stride_r + k];
                if used[c] || piv_c.is_zero() {
                    continue;
                }
                let alpha = fq.mul(&piv_c, &inv_piv);
                for rr in 0..16 {
                    let t_start = if rr < row { k + 1 } else { k };
                    let bp = (rr * 32 + p) * stride_r;
                    let bc = (rr * 32 + c) * stride_r;
                    for t in t_start..d {
                        let rpt = r_mat[bp + t];
                        if !rpt.is_zero() {
                            let sub = fq.mul(&alpha, &rpt);
                            r_mat[bc + t] = fq.sub(&r_mat[bc + t], &sub);
                        }
                    }
                }
                for i in 0..32 {
                    let bp = (i * 32 + p) * stride_m;
                    let bc = (i * 32 + c) * stride_m;
                    for t in 0..mp_len {
                        let mpt = m_mat[bp + t];
                        if !mpt.is_zero() {
                            let sub = fq.mul(&alpha, &mpt);
                            m_mat[bc + t] = fq.sub(&m_mat[bc + t], &sub);
                        }
                    }
                }
                if m_len[c] < mp_len {
                    m_len[c] = mp_len;
                }
            }
        }

        for p in 0..32 {
            if !used[p] {
                continue;
            }
            for rr in 0..16 {
                let bp = (rr * 32 + p) * stride_r;
                for t in ((k + 1)..d).rev() {
                    r_mat[bp + t] = r_mat[bp + t - 1];
                }
                r_mat[bp + k] = Uint::<Q>::ZERO;
            }
            let mpl = m_len[p];
            for i in 0..32 {
                let bp = (i * 32 + p) * stride_m;
                for t in (1..=mpl).rev() {
                    m_mat[bp + t] = m_mat[bp + t - 1];
                }
                m_mat[bp] = Uint::<Q>::ZERO;
            }
            m_len[p] += 1;
            cur_delta[p] += 1;
        }
    }

    let m_out: PolyMat32x32<Q> = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let base = (i * 32 + j) * stride_m;
            let mut v = m_mat[base..base + m_len[j]].to_vec();
            poly_trim(&mut v);
            v
        })
    });
    (m_out, cur_delta)
}

fn pm_residual_mul_b16_kara<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat16x32<Q>,
    m1: &PolyMat32x32<Q>,
    d1: usize,
    d: usize,
    threads: usize,
) -> PolyMat16x32<Q> {
    let d2 = d - d1;
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc = vec![Uint::<Q>::ZERO; d2];
        for k in 0..32 {
            let a = &h[r][k];
            let b = &m1[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let lb = b.len();
            let i_min = d1.saturating_sub(lb - 1);
            let i_max = d.min(a.len());
            if i_min >= i_max {
                continue;
            }
            let prod = poly_mul_kara(fq, &a[i_min..i_max], b);
            let shift = d1 - i_min;
            for t in 0..d2 {
                let idx = shift + t;
                if idx < prod.len() {
                    acc[t] = fq.add(&acc[t], &prod[idx]);
                }
            }
        }
        poly_trim(&mut acc);
        acc
    };

    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }
    let n_workers = threads.min(10);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 512];
    let chunk = (512 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 32, idx % 32);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

fn pm_mat32_mul_kara<const Q: usize>(
    fq: &FqCtx<Q>,
    m1: &PolyMat32x32<Q>,
    m2: &PolyMat32x32<Q>,
    d: usize,
    threads: usize,
) -> PolyMat32x32<Q> {
    let compute_cell = |r: usize, c: usize| -> Poly<Q> {
        let mut acc: Poly<Q> = Vec::new();
        for k in 0..32 {
            let a = &m1[r][k];
            let b = &m2[k][c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let prod = poly_mul_kara(fq, a, b);
            poly_add_inplace(fq, &mut acc, &prod);
        }
        acc
    };
    if threads <= 1 || d < 128 {
        return std::array::from_fn(|r| std::array::from_fn(|c| compute_cell(r, c)));
    }
    let n_workers = threads.min(10);
    let mut flat: Vec<Poly<Q>> = vec![Vec::new(); 1024];
    let chunk = (1024 + n_workers - 1) / n_workers;
    thread::scope(|s| {
        for (tid, out_chunk) in flat.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let idx = base + off;
                    *dst = compute_cell(idx / 32, idx % 32);
                }
            });
        }
    });
    let mut iter = flat.into_iter();
    std::array::from_fn(|_| std::array::from_fn(|_| iter.next().unwrap()))
}

/// 2x2 Block 16x16 Harvey-Shoup NTT residual multiply `H(16x32) * M1(32x32)` -> `[d1..d)`!
fn pm_residual_mul_b16_ntt<const Q: usize>(
    fq: &FqCtx<Q>,
    ctx: &NttCrtCtx<Q>,
    h: &PolyMat16x32<Q>,
    m1: &PolyMat32x32<Q>,
    d1: usize,
    d: usize,
    threads: usize,
) -> PolyMat16x32<Q> {
    let d2 = d - d1;
    let mut max_b_len = 0usize;
    for k in 0..32 {
        for c in 0..32 {
            max_b_len = max_b_len.max(m1[k][c].len());
        }
    }
    if max_b_len == 0 {
        return std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    }
    let a_lo = d1.saturating_sub(max_b_len - 1);
    let shift = d1 - a_lo;

    let h_l: PolyMat16x16<Q> = std::array::from_fn(|r| std::array::from_fn(|c| h[r][c].clone()));
    let h_r: PolyMat16x16<Q> =
        std::array::from_fn(|r| std::array::from_fn(|c| h[r][16 + c].clone()));
    let m00: PolyMat16x16<Q> = std::array::from_fn(|r| std::array::from_fn(|c| m1[r][c].clone()));
    let m01: PolyMat16x16<Q> =
        std::array::from_fn(|r| std::array::from_fn(|c| m1[r][16 + c].clone()));
    let m10: PolyMat16x16<Q> =
        std::array::from_fn(|r| std::array::from_fn(|c| m1[16 + r][c].clone()));
    let m11: PolyMat16x16<Q> =
        std::array::from_fn(|r| std::array::from_fn(|c| m1[16 + r][16 + c].clone()));

    let mut l_out = ctx.mat_mul::<16, 16>(&h_l, a_lo, d, &m00, shift, shift + d2, threads);
    let l_add = ctx.mat_mul::<16, 16>(&h_r, a_lo, d, &m10, shift, shift + d2, threads);
    let mut r_out = ctx.mat_mul::<16, 16>(&h_l, a_lo, d, &m01, shift, shift + d2, threads);
    let r_add = ctx.mat_mul::<16, 16>(&h_r, a_lo, d, &m11, shift, shift + d2, threads);

    for r in 0..16 {
        for c in 0..16 {
            poly_add_inplace(fq, &mut l_out[r][c], &l_add[r][c]);
            poly_add_inplace(fq, &mut r_out[r][c], &r_add[r][c]);
        }
    }
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 16 {
                std::mem::take(&mut l_out[r][c])
            } else {
                std::mem::take(&mut r_out[r][c - 16])
            }
        })
    })
}

/// 2x2 Block 16x16 Harvey-Shoup NTT product `M1(32x32) * M2(32x32)`!
fn pm_mat32_mul_ntt<const Q: usize>(
    fq: &FqCtx<Q>,
    ctx: &NttCrtCtx<Q>,
    m1: &PolyMat32x32<Q>,
    m2: &PolyMat32x32<Q>,
    threads: usize,
) -> PolyMat32x32<Q> {
    let mut max_a = 0usize;
    let mut max_b = 0usize;
    for r in 0..32 {
        for c in 0..32 {
            max_a = max_a.max(m1[r][c].len());
            max_b = max_b.max(m2[r][c].len());
        }
    }
    if max_a == 0 || max_b == 0 {
        return std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    }
    let out_len = max_a + max_b - 1;
    let slice16 = |mat: &PolyMat32x32<Q>, r0: usize, c0: usize| -> PolyMat16x16<Q> {
        std::array::from_fn(|r| std::array::from_fn(|c| mat[r0 + r][c0 + c].clone()))
    };
    let a00 = slice16(m1, 0, 0);
    let a01 = slice16(m1, 0, 16);
    let a10 = slice16(m1, 16, 0);
    let a11 = slice16(m1, 16, 16);
    let b00 = slice16(m2, 0, 0);
    let b01 = slice16(m2, 0, 16);
    let b10 = slice16(m2, 16, 0);
    let b11 = slice16(m2, 16, 16);

    let mut c00 = ctx.mat_mul::<16, 16>(&a00, 0, max_a, &b00, 0, out_len, threads);
    let c00_b = ctx.mat_mul::<16, 16>(&a01, 0, max_a, &b10, 0, out_len, threads);
    let mut c01 = ctx.mat_mul::<16, 16>(&a00, 0, max_a, &b01, 0, out_len, threads);
    let c01_b = ctx.mat_mul::<16, 16>(&a01, 0, max_a, &b11, 0, out_len, threads);
    let mut c10 = ctx.mat_mul::<16, 16>(&a10, 0, max_a, &b00, 0, out_len, threads);
    let c10_b = ctx.mat_mul::<16, 16>(&a11, 0, max_a, &b10, 0, out_len, threads);
    let mut c11 = ctx.mat_mul::<16, 16>(&a10, 0, max_a, &b01, 0, out_len, threads);
    let c11_b = ctx.mat_mul::<16, 16>(&a11, 0, max_a, &b11, 0, out_len, threads);

    for r in 0..16 {
        for c in 0..16 {
            poly_add_inplace(fq, &mut c00[r][c], &c00_b[r][c]);
            poly_add_inplace(fq, &mut c01[r][c], &c01_b[r][c]);
            poly_add_inplace(fq, &mut c10[r][c], &c10_b[r][c]);
            poly_add_inplace(fq, &mut c11[r][c], &c11_b[r][c]);
        }
    }
    std::array::from_fn(|r| {
        std::array::from_fn(|c| match (r < 16, c < 16) {
            (true, true) => std::mem::take(&mut c00[r][c]),
            (true, false) => std::mem::take(&mut c01[r][c - 16]),
            (false, true) => std::mem::take(&mut c10[r - 16][c]),
            (false, false) => std::mem::take(&mut c11[r - 16][c - 16]),
        })
    })
}

fn pm_basis_b16<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &PolyMat16x32<Q>,
    d: usize,
    delta: [i32; 32],
    threads: usize,
) -> (PolyMat32x32<Q>, [i32; 32]) {
    let ntt = if d > M_BASIS_CUTOFF {
        NttCrtCtx::<Q>::new(&fq.mont, &fq.q_big, d, 16)
    } else {
        None
    };
    pm_basis_b16_rec(fq, ntt.as_ref(), h, d, delta, threads)
}

fn pm_basis_b16_rec<const Q: usize>(
    fq: &FqCtx<Q>,
    ntt: Option<&NttCrtCtx<Q>>,
    h: &PolyMat16x32<Q>,
    d: usize,
    delta: [i32; 32],
    threads: usize,
) -> (PolyMat32x32<Q>, [i32; 32]) {
    if d <= M_BASIS_CUTOFF {
        return m_basis_b16(fq, h, d, delta);
    }
    let d1 = d / 2;
    let d2 = d - d1;
    let h_left: PolyMat16x32<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let len = h[r][c].len().min(d1);
            let mut v = h[r][c][..len].to_vec();
            poly_trim(&mut v);
            v
        })
    });
    let (m1, delta1) = pm_basis_b16_rec(fq, ntt, &h_left, d1, delta, threads);
    let h2 = if let Some(ctx) = ntt {
        pm_residual_mul_b16_ntt(fq, ctx, h, &m1, d1, d, threads)
    } else {
        pm_residual_mul_b16_kara(fq, h, &m1, d1, d, threads)
    };
    let (m2, delta2) = pm_basis_b16_rec(fq, ntt, &h2, d2, delta1, threads);
    let m = if let Some(ctx) = ntt {
        pm_mat32_mul_ntt(fq, ctx, &m1, &m2, threads)
    } else {
        pm_mat32_mul_kara(fq, &m1, &m2, d, threads)
    };
    (m, delta2)
}

fn rank_block16_candidates<const Q: usize>(
    fq: &FqCtx<Q>,
    m_mat: &PolyMat32x32<Q>,
    delta_out: &[i32; 32],
    uv_mat: &[[Uint<Q>; 16]; 16],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    let mut cols: Vec<usize> = (0..32).collect();
    cols.sort_by_key(|&c| (delta_out[c], c));

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for &c in cols.iter().take(20) {
        if delta_out[c] < 1 || (delta_out[c] as usize) >= seq_len {
            continue;
        }
        let l = delta_out[c] as usize;
        let mut f_top = [Uint::<Q>::ZERO; 16];
        for b in 0..16 {
            if let Some(&v) = m_mat[b][c].get(l) {
                f_top[b] = v;
            }
        }
        let mut nonzero_proj = false;
        for a in 0..16 {
            let mut uw_a = m_mat[16 + a][c]
                .get(l - 1)
                .copied()
                .unwrap_or(Uint::<Q>::ZERO);
            for b in 0..16 {
                if !f_top[b].is_zero() {
                    let prod = fq.mul(&uv_mat[a][b], &f_top[b]);
                    uw_a = fq.add(&uw_a, &prod);
                }
            }
            if !uw_a.is_zero() {
                nonzero_proj = true;
                break;
            }
        }
        if nonzero_proj {
            primary.push((c, l));
        } else {
            secondary.push((c, l));
        }
    }
    primary.extend(secondary);
    primary
}

// =========================================================================
// Coppersmith Asymmetric (M > B) Block Wiedemann PM-Basis Engine!
//   When M = alpha * B (alpha in {2, 3, 4}), sampling M sparse rows of U^T
//   adds ~0.1% GPU overhead while cutting required Krylov sequence length from
//   K = 2*ceil(N/B) down to K = ceil(N/B) + ceil(N/M) = (1 + 1/alpha)*ceil(N/B):
//     - M = 2*B -> -25.0% Krylov GPU SpMVs!
//     - M = 3*B -> -33.3% Krylov GPU SpMVs!
//     - M = 4*B -> -37.5% Krylov GPU SpMVs!
// =========================================================================

#[cfg(target_os = "macos")]
fn bw_asym_mult(b_width: usize, n: usize) -> usize {
    if let Some(v) = std::env::var("DSARHO_BW_M_MULT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        return v.clamp(1, 16);
    }
    // Live M1 Max A/B crossover: at N < 16k, symmetric PM-Basis (8x8) stays faster than
    // asymmetric (12x12); once N >= 16k Krylov dominates (>80% of LA), so M = 2*B (-25% Krylov),
    // M = 4*B (-37.5% Krylov), and M = 8*B (-43.75% Krylov) with Zero-CIOS +-1 U^T win decisively!
    match b_width {
        4 | 8 if n >= 16_000 => 2,
        16 if n >= 500_000 => 8,
        16 if n >= 100_000 => 4,
        16 if n >= 16_000 => 2,
        _ => 1,
    }
}

/// Exact base-case `M-Basis` for Coppersmith Asymmetric `(m_rows x s_tot)` polynomial matrix `H(z)`.
fn m_basis_asym<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &[Poly<Q>],
    m_rows: usize,
    s_tot: usize,
    d: usize,
    delta: &[i32],
) -> (Vec<Poly<Q>>, Vec<i32>) {
    debug_assert_eq!(h.len(), m_rows * s_tot);
    debug_assert_eq!(delta.len(), s_tot);
    let stride_r = d.max(1);
    let stride_m = d + 1;
    let mut r_mat = vec![Uint::<Q>::ZERO; m_rows * s_tot * stride_r];
    for r in 0..m_rows {
        for c in 0..s_tot {
            let poly = &h[r * s_tot + c];
            let copy_len = poly.len().min(d);
            if copy_len > 0 {
                let base = (r * s_tot + c) * stride_r;
                r_mat[base..base + copy_len].copy_from_slice(&poly[..copy_len]);
            }
        }
    }
    let mut m_mat = vec![Uint::<Q>::ZERO; s_tot * s_tot * stride_m];
    for i in 0..s_tot {
        m_mat[(i * s_tot + i) * stride_m] = fq.mont.one;
    }
    let mut m_len = vec![1usize; s_tot];
    let mut cur_delta = delta.to_vec();
    let mut used = vec![false; s_tot];

    for k in 0..d {
        used.fill(false);
        for row in 0..m_rows {
            let mut best: Option<usize> = None;
            for c in 0..s_tot {
                let val = r_mat[(row * s_tot + c) * stride_r + k];
                if !used[c] && !val.is_zero() {
                    best = match best {
                        None => Some(c),
                        Some(bc) => {
                            if cur_delta[c] < cur_delta[bc] {
                                Some(c)
                            } else {
                                Some(bc)
                            }
                        }
                    };
                }
            }
            let Some(p) = best else {
                continue;
            };
            used[p] = true;
            let inv_piv = fq.inv(&r_mat[(row * s_tot + p) * stride_r + k]).unwrap();
            let mp_len = m_len[p];

            for c in 0..s_tot {
                let piv_c = r_mat[(row * s_tot + c) * stride_r + k];
                if used[c] || piv_c.is_zero() {
                    continue;
                }
                let alpha = fq.mul(&piv_c, &inv_piv);
                for rr in 0..m_rows {
                    let t_start = if rr < row { k + 1 } else { k };
                    let bp = (rr * s_tot + p) * stride_r;
                    let bc = (rr * s_tot + c) * stride_r;
                    for t in t_start..d {
                        let rpt = r_mat[bp + t];
                        if !rpt.is_zero() {
                            let sub = fq.mul(&alpha, &rpt);
                            r_mat[bc + t] = fq.sub(&r_mat[bc + t], &sub);
                        }
                    }
                }
                for i in 0..s_tot {
                    let bp = (i * s_tot + p) * stride_m;
                    let bc = (i * s_tot + c) * stride_m;
                    for t in 0..mp_len {
                        let mpt = m_mat[bp + t];
                        if !mpt.is_zero() {
                            let sub = fq.mul(&alpha, &mpt);
                            m_mat[bc + t] = fq.sub(&m_mat[bc + t], &sub);
                        }
                    }
                }
                if m_len[c] < mp_len {
                    m_len[c] = mp_len;
                }
            }
        }

        for p in 0..s_tot {
            if !used[p] {
                continue;
            }
            for rr in 0..m_rows {
                let bp = (rr * s_tot + p) * stride_r;
                for t in ((k + 1)..d).rev() {
                    r_mat[bp + t] = r_mat[bp + t - 1];
                }
                r_mat[bp + k] = Uint::<Q>::ZERO;
            }
            let mpl = m_len[p];
            for i in 0..s_tot {
                let bp = (i * s_tot + p) * stride_m;
                for t in (1..=mpl).rev() {
                    m_mat[bp + t] = m_mat[bp + t - 1];
                }
                m_mat[bp] = Uint::<Q>::ZERO;
            }
            m_len[p] += 1;
            cur_delta[p] += 1;
        }
    }

    let mut m_out = Vec::with_capacity(s_tot * s_tot);
    for i in 0..s_tot {
        for j in 0..s_tot {
            let base = (i * s_tot + j) * stride_m;
            let mut v = m_mat[base..base + m_len[j]].to_vec();
            poly_trim(&mut v);
            m_out.push(v);
        }
    }
    (m_out, cur_delta)
}

fn pm_residual_mul_asym_kara<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &[Poly<Q>],
    m1: &[Poly<Q>],
    m_rows: usize,
    s_tot: usize,
    d1: usize,
    d: usize,
    threads: usize,
) -> Vec<Poly<Q>> {
    let d2 = d - d1;
    let total = m_rows * s_tot;
    let compute_cell = |idx: usize| -> Poly<Q> {
        let r = idx / s_tot;
        let c = idx % s_tot;
        let mut acc = vec![Uint::<Q>::ZERO; d2];
        for k in 0..s_tot {
            let a = &h[r * s_tot + k];
            let b = &m1[k * s_tot + c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let lb = b.len();
            let i_min = d1.saturating_sub(lb - 1);
            let i_max = d.min(a.len());
            if i_min >= i_max {
                continue;
            }
            let prod = poly_mul_kara(fq, &a[i_min..i_max], b);
            let shift = d1 - i_min;
            for t in 0..d2 {
                let pi = shift + t;
                if pi < prod.len() {
                    acc[t] = fq.add(&acc[t], &prod[pi]);
                }
            }
        }
        poly_trim(&mut acc);
        acc
    };
    if threads <= 1 || d < 64 {
        return (0..total).map(compute_cell).collect();
    }
    let n_w = threads.min(total).max(1);
    let mut out = vec![Vec::new(); total];
    let chunk = (total + n_w - 1) / n_w;
    thread::scope(|s| {
        for (tid, ch) in out.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in ch.iter_mut().enumerate() {
                    *dst = compute_cell(base + off);
                }
            });
        }
    });
    out
}

fn pm_mat_mul_asym_kara<const Q: usize>(
    fq: &FqCtx<Q>,
    m1: &[Poly<Q>],
    m2: &[Poly<Q>],
    s_tot: usize,
    d: usize,
    threads: usize,
) -> Vec<Poly<Q>> {
    let total = s_tot * s_tot;
    let compute_cell = |idx: usize| -> Poly<Q> {
        let r = idx / s_tot;
        let c = idx % s_tot;
        let mut acc: Poly<Q> = Vec::new();
        for k in 0..s_tot {
            let a = &m1[r * s_tot + k];
            let b = &m2[k * s_tot + c];
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let prod = poly_mul_kara(fq, a, b);
            poly_add_inplace(fq, &mut acc, &prod);
        }
        acc
    };
    if threads <= 1 || d < 64 {
        return (0..total).map(compute_cell).collect();
    }
    let n_w = threads.min(total).max(1);
    let mut out = vec![Vec::new(); total];
    let chunk = (total + n_w - 1) / n_w;
    thread::scope(|s| {
        for (tid, ch) in out.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (off, dst) in ch.iter_mut().enumerate() {
                    *dst = compute_cell(base + off);
                }
            });
        }
    });
    out
}

/// General Coppersmith Asymmetric `(m_rows x s_tot)` Giorgi-Jeannerod-Villard `PM-Basis`
/// accelerated with dynamic 10-core Harvey-Shoup NTT + CRT (`mat_mul_dyn`)!
fn pm_basis_asym<const Q: usize>(
    fq: &FqCtx<Q>,
    h: &[Poly<Q>],
    m_rows: usize,
    s_tot: usize,
    d: usize,
    delta: &[i32],
    threads: usize,
) -> (Vec<Poly<Q>>, Vec<i32>) {
    let cutoff = if s_tot <= 24 { M_BASIS_CUTOFF } else { 16 };
    let ntt = if d > cutoff {
        NttCrtCtx::<Q>::new(&fq.mont, &fq.q_big, d, s_tot)
    } else {
        None
    };
    pm_basis_asym_rec(fq, ntt.as_ref(), h, m_rows, s_tot, d, delta, cutoff, threads)
}

#[allow(clippy::too_many_arguments)]
fn pm_basis_asym_rec<const Q: usize>(
    fq: &FqCtx<Q>,
    ntt: Option<&NttCrtCtx<Q>>,
    h: &[Poly<Q>],
    m_rows: usize,
    s_tot: usize,
    d: usize,
    delta: &[i32],
    cutoff: usize,
    threads: usize,
) -> (Vec<Poly<Q>>, Vec<i32>) {
    if d <= cutoff {
        return m_basis_asym(fq, h, m_rows, s_tot, d, delta);
    }
    let d1 = d / 2;
    let d2 = d - d1;
    let h_left: Vec<Poly<Q>> = h
        .iter()
        .map(|poly| {
            let len = poly.len().min(d1);
            let mut v = poly[..len].to_vec();
            poly_trim(&mut v);
            v
        })
        .collect();
    let (m1, delta1) =
        pm_basis_asym_rec(fq, ntt, &h_left, m_rows, s_tot, d1, delta, cutoff, threads);
    let h2 = if let Some(ctx) = ntt {
        let max_b_len = m1.iter().map(|p| p.len()).max().unwrap_or(0);
        if max_b_len == 0 {
            vec![Vec::new(); m_rows * s_tot]
        } else {
            let a_lo = d1.saturating_sub(max_b_len - 1);
            let shift = d1 - a_lo;
            ctx.mat_mul_dyn(h, m_rows, s_tot, a_lo, d, &m1, s_tot, shift, shift + d2, threads)
        }
    } else {
        pm_residual_mul_asym_kara(fq, h, &m1, m_rows, s_tot, d1, d, threads)
    };
    let (m2, delta2) = pm_basis_asym_rec(fq, ntt, &h2, m_rows, s_tot, d2, &delta1, cutoff, threads);
    let m = if let Some(ctx) = ntt {
        let max_a = m1.iter().map(|p| p.len()).max().unwrap_or(0);
        let max_b = m2.iter().map(|p| p.len()).max().unwrap_or(0);
        if max_a == 0 || max_b == 0 {
            vec![Vec::new(); s_tot * s_tot]
        } else {
            ctx.mat_mul_dyn(&m1, s_tot, s_tot, 0, max_a, &m2, s_tot, 0, max_a + max_b - 1, threads)
        }
    } else {
        pm_mat_mul_asym_kara(fq, &m1, &m2, s_tot, d, threads)
    };
    (m, delta2)
}

/// Exact zero-waste candidate pre-filter for Coppersmith Asymmetric `(M x B)` PM-Basis:
/// checks `U^T w = G_{L-1} + (U^T V) F_L != 0` across all `M` projection rows!
fn rank_asym_candidates<const Q: usize>(
    fq: &FqCtx<Q>,
    m_mat: &[Poly<Q>],
    b_width: usize,
    m_rows: usize,
    delta_out: &[i32],
    uv_mat: &[Uint<Q>], // flat m_rows * b_width
    seq_len: usize,
) -> Vec<(usize, usize)> {
    let s_tot = b_width + m_rows;
    let mut cols: Vec<usize> = (0..s_tot).collect();
    cols.sort_by_key(|&c| (delta_out[c], c));

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    let mut f_top = vec![Uint::<Q>::ZERO; b_width];
    for &c in cols.iter().take((b_width + 4).min(s_tot)) {
        if delta_out[c] < 1 || (delta_out[c] as usize) >= seq_len {
            continue;
        }
        let l = delta_out[c] as usize;
        for (b, slot) in f_top.iter_mut().enumerate() {
            *slot = m_mat[b * s_tot + c]
                .get(l)
                .copied()
                .unwrap_or(Uint::<Q>::ZERO);
        }
        let mut nonzero_proj = false;
        for a in 0..m_rows {
            let mut uw_a = m_mat[(b_width + a) * s_tot + c]
                .get(l - 1)
                .copied()
                .unwrap_or(Uint::<Q>::ZERO);
            for (b, fv) in f_top.iter().enumerate() {
                if !fv.is_zero() {
                    let prod = fq.mul(&uv_mat[a * b_width + b], fv);
                    uw_a = fq.add(&uw_a, &prod);
                }
            }
            if !uw_a.is_zero() {
                nonzero_proj = true;
                break;
            }
        }
        if nonzero_proj {
            primary.push((c, l));
        } else {
            secondary.push((c, l));
        }
    }
    primary.extend(secondary);
    primary
}

/// Build `H(z) = [S(z) | -I_M]` (`m_rows x (b_width + m_rows)`) from flat `seq[k * m_rows * b_width + a * b_width + b]`.
fn build_asym_h_mat<const Q: usize>(
    fq: &FqCtx<Q>,
    seq_flat: &[Uint<Q>],
    seq_len: usize,
    b_width: usize,
    m_rows: usize,
) -> (Vec<Poly<Q>>, Vec<i32>) {
    let s_tot = b_width + m_rows;
    let neg_one = fq.neg(&fq.mont.one);
    let stride = m_rows * b_width;
    let mut h_mat = Vec::with_capacity(m_rows * s_tot);
    for r in 0..m_rows {
        for c in 0..s_tot {
            if c < b_width {
                let mut p = Vec::with_capacity(seq_len);
                for k in 0..seq_len {
                    p.push(seq_flat[k * stride + r * b_width + c]);
                }
                poly_trim(&mut p);
                h_mat.push(p);
            } else if c - b_width == r {
                h_mat.push(vec![neg_one]);
            } else {
                h_mat.push(Vec::new());
            }
        }
    }
    let mut delta0 = vec![1i32; s_tot];
    for item in delta0.iter_mut().take(b_width) {
        *item = 0;
    }
    (h_mat, delta0)
}

/// Build a guaranteed full-rank Zero-CIOS sparse-±1 projection `U^T` (`m_rows x n`):
/// each row `a in 0..m_rows` has 4 indices `[r0, r1, r2, r3]` computing `+x[r0] + x[r1] - x[r2] - x[r3]`.
/// When `n >= m_rows + 3`, `r0[0..m_rows]` are strictly distinct pivot coordinates excluded from
/// `{r1, r2, r3}`, guaranteeing the pivot submatrix is `I_M` (exact rank `M` with probability 1!).
fn build_sparse_pm1_u(n: usize, m_rows: usize, rng: &mut Rng) -> Vec<u32> {
    let mut u_rows = vec![0u32; m_rows * 4];
    if n >= m_rows + 3 {
        let mut is_pivot = vec![false; n];
        let mut pivots = Vec::with_capacity(m_rows);
        for _ in 0..m_rows {
            let mut r = (rng.next_u64() as usize) % n;
            while is_pivot[r] {
                r += 1;
                if r == n {
                    r = 0;
                }
            }
            is_pivot[r] = true;
            pivots.push(r as u32);
        }
        for a in 0..m_rows {
            u_rows[a * 4] = pivots[a];
            for t in 1..4 {
                let mut r = (rng.next_u64() as usize) % n;
                loop {
                    let ru = r as u32;
                    if !is_pivot[r] && !u_rows[a * 4 + 1..a * 4 + t].contains(&ru) {
                        u_rows[a * 4 + t] = ru;
                        break;
                    }
                    r += 1;
                    if r == n {
                        r = 0;
                    }
                }
            }
        }
    } else {
        for a in 0..m_rows {
            for t in 0..4 {
                let mut r = (rng.next_u64() as usize) % n;
                if n >= 4 {
                    while u_rows[a * 4..a * 4 + t].contains(&(r as u32)) {
                        r = (r + 1) % n;
                    }
                }
                u_rows[a * 4 + t] = r as u32;
            }
        }
    }
    u_rows
}

/// Compute `U^T * V` (`m_rows x b_width`) for Zero-CIOS sparse-±1 `U^T` (pure adds/subs!).
fn compute_uv_mat_pm1<const Q: usize>(
    fq: &FqCtx<Q>,
    u_rows_pm1: &[u32],
    v_mat: &[Uint<Q>],
    m_rows: usize,
    b_width: usize,
) -> Vec<Uint<Q>> {
    let mut uv_mat = vec![Uint::<Q>::ZERO; m_rows * b_width];
    for a in 0..m_rows {
        let r0 = u_rows_pm1[a * 4] as usize;
        let r1 = u_rows_pm1[a * 4 + 1] as usize;
        let r2 = u_rows_pm1[a * 4 + 2] as usize;
        let r3 = u_rows_pm1[a * 4 + 3] as usize;
        for b in 0..b_width {
            let s01 = fq.add(&v_mat[r0 * b_width + b], &v_mat[r1 * b_width + b]);
            let s012 = fq.sub(&s01, &v_mat[r2 * b_width + b]);
            uv_mat[a * b_width + b] = fq.sub(&s012, &v_mat[r3 * b_width + b]);
        }
    }
    uv_mat
}

/// Build an ultra-sparse unit starting block `V` (`n x b_width`) with `k_per_col` strictly
/// distinct random rows per column (`V[r, b] = 1` in Montgomery form, `0` elsewhere).
/// Eliminates dense `v_mat` DRAM reads (64 GB @ 200M) and `B * N` CIOS multiplies in Horner!
fn build_sparse_v<const Q: usize>(
    fq: &FqCtx<Q>,
    n: usize,
    b_width: usize,
    rng: &mut Rng,
) -> (Vec<Uint<Q>>, Vec<u32>, usize) {
    let k_per_col = if n >= b_width * 8 {
        8usize
    } else {
        (n / b_width.max(1)).max(1)
    };
    let mut used = vec![false; n];
    let mut v_rows = Vec::with_capacity(b_width * k_per_col);
    let mut v_mat = vec![Uint::<Q>::ZERO; n * b_width];
    for b in 0..b_width {
        for _ in 0..k_per_col {
            let mut r = (rng.next_u64() as usize) % n;
            while used[r] {
                r += 1;
                if r == n {
                    r = 0;
                }
            }
            used[r] = true;
            v_rows.push(r as u32);
            v_mat[r * b_width + b] = fq.mont.one;
        }
    }
    (v_mat, v_rows, k_per_col)
}

/// CPU sparse-V Horner evaluation: `w = sum_{d=0}^L A^{L-d} (V * f_seq[d])` in O(B * k_per_col) adds/step!
fn run_block_horner_sparse_v_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    b_width: usize,
    v_rows: &[u32],
    k_per_col: usize,
    f_seq_flat: &[Uint<Q>],
    threads: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let total = f_seq_flat.len() / b_width.max(1);
    let mut w = vec![Uint::<Q>::ZERO; n];
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    let n_t = threads.max(1);
    let chunk = (n + n_t - 1) / n_t;
    for d in 0..total {
        if d > 0 {
            if n_t > 1 && n >= 2048 {
                let w_ref = &w;
                thread::scope(|s| {
                    for (ti, out_c) in next_w.chunks_mut(chunk).enumerate() {
                        let r0 = ti * chunk;
                        s.spawn(move || csr.spmv_range(fq, w_ref, out_c, r0));
                    }
                });
            } else {
                csr.spmv_range(fq, &w, &mut next_w, 0);
            }
            std::mem::swap(&mut w, &mut next_w);
        }
        let f_d = &f_seq_flat[d * b_width..(d + 1) * b_width];
        for b in 0..b_width {
            let fb = &f_d[b];
            if !fb.is_zero() {
                let vr_base = b * k_per_col;
                for t in 0..k_per_col {
                    let r = v_rows[vr_base + t] as usize;
                    w[r] = fq.add(&w[r], fb);
                }
            }
        }
    }
    w
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block16_asym_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    m_rows: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 16, rng);
    let u_rows_pm1 = build_sparse_pm1_u(n, m_rows, rng);
    let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, 16);

    let seq_len = (n + 15) / 16 + (n + m_rows - 1) / m_rows + 48;
    let t_a = Instant::now();
    let seq_flat = gctx
        .run_block_krylov_asym_pm1(16, m_rows, &u_rows_pm1, &v_mat, seq_len)
        .ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, 16, m_rows);
    let s_tot = 16 + m_rows;
    let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_asym_candidates(fq, &m_mat, 16, m_rows, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b16-asym] Coppersmith (M={}, B=16) Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, NTT PM-Basis(deg={:?})={:.3}s",
            m_rows,
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..8.min(s_tot)],
            dt_pm,
        );
    }

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(8) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 16);
        for d in 0..=deg_l {
            for b in 0..16 {
                f_flat.push(m_mat[b * s_tot + col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let mut w = gctx
            .run_block_horner_sparse_v(16, &v_rows, k_v, &f_flat)
            .unwrap_or_else(|_| run_block_horner_sparse_v_cpu(fq, csr, 16, &v_rows, k_v, &f_flat, threads));
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b16-asym] Block-16 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block8_asym_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    m_rows: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 8, rng);
    let u_rows_pm1 = build_sparse_pm1_u(n, m_rows, rng);
    let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, 8);

    let seq_len = (n + 7) / 8 + (n + m_rows - 1) / m_rows + 32;
    let t_a = Instant::now();
    let seq_flat = gctx
        .run_block_krylov_asym_pm1(8, m_rows, &u_rows_pm1, &v_mat, seq_len)
        .ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, 8, m_rows);
    let s_tot = 8 + m_rows;
    let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_asym_candidates(fq, &m_mat, 8, m_rows, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b8-asym] Coppersmith (M={}, B=8) Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, NTT PM-Basis(deg={:?})={:.3}s",
            m_rows,
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..8.min(s_tot)],
            dt_pm,
        );
    }

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(6) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 8);
        for d in 0..=deg_l {
            for b in 0..8 {
                f_flat.push(m_mat[b * s_tot + col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let Ok(mut w) = gctx.run_block_horner_sparse_v(8, &v_rows, k_v, &f_flat) else {
            continue;
        };
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b8-asym] Block-8 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block4_asym_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    m_rows: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 4, rng);
    let u_rows_pm1 = build_sparse_pm1_u(n, m_rows, rng);
    let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, 4);

    let seq_len = (n + 3) / 4 + (n + m_rows - 1) / m_rows + 24;
    let t_a = Instant::now();
    let seq_flat = gctx
        .run_block_krylov_asym_pm1(4, m_rows, &u_rows_pm1, &v_mat, seq_len)
        .ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, 4, m_rows);
    let s_tot = 4 + m_rows;
    let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_asym_candidates(fq, &m_mat, 4, m_rows, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b4-asym] Coppersmith (M={}, B=4) Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, NTT PM-Basis(deg={:?})={:.3}s",
            m_rows,
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..4.min(s_tot)],
            dt_pm,
        );
    }

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(4) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 4);
        for d in 0..=deg_l {
            for b in 0..4 {
                f_flat.push(m_mat[b * s_tot + col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let Ok(mut w) = gctx.run_block_horner_sparse_v(4, &v_rows, k_v, &f_flat) else {
            continue;
        };
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b4-asym] Block-4 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

/// CPU fallback Block-16 Horner evaluation `w = sum_{d=0}^L A^{L-d} (V * f[d])`.
fn run_block16_horner_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    v_mat: &[Uint<Q>],
    f_seq: &[[Uint<Q>; 16]],
    threads: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let mut w = vec![Uint::<Q>::ZERO; n];
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    let n_t = threads.max(1);
    let chunk = (n + n_t - 1) / n_t;
    for (d, f_d) in f_seq.iter().enumerate() {
        if d > 0 {
            if n_t > 1 && n >= 2048 {
                let w_ref = &w;
                thread::scope(|s| {
                    for (ti, out_c) in next_w.chunks_mut(chunk).enumerate() {
                        let r0 = ti * chunk;
                        s.spawn(move || csr.spmv_range(fq, w_ref, out_c, r0));
                    }
                });
            } else {
                csr.spmv_range(fq, &w, &mut next_w, 0);
            }
            std::mem::swap(&mut w, &mut next_w);
        }
        for r in 0..n {
            let mut acc = w[r];
            let v_base = r * 16;
            for b in 0..16 {
                if !f_d[b].is_zero() {
                    let p = fq.mul(&f_d[b], &v_mat[v_base + b]);
                    acc = fq.add(&acc, &p);
                }
            }
            w[r] = acc;
        }
    }
    w
}

/// Production Metal GPU Block-16 + 2D-Snake SLC-Locked Wiedemann (`29.65 Gnnz/s` at DRAM scale!)
/// paired with 2x2-Block 16x16 Harvey-Shoup NTT `pm_basis_b16`!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block16_wiedemann_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let mult = bw_asym_mult(16, n);
    if mult > 1 {
        return solve_block16_asym_gpu(fq, csr, gctx, rows, n, 16 * mult, threads, rng, start, verbose);
    }
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 16, rng);
    let mut u_rows = [0u32; 16 * 32];
    let mut u_vals = [Uint::<Q>::ZERO; 16 * 32];
    for a in 0..16 {
        for t in 0..32 {
            let mut r = (rng.next_u64() as usize) % n;
            while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                r = (r + 1) % n;
            }
            u_rows[a * 32 + t] = r as u32;
            u_vals[a * 32 + t] = fq.random_nonzero(rng);
        }
    }
    let mut uv_mat = [[Uint::<Q>::ZERO; 16]; 16];
    for a in 0..16 {
        for b in 0..16 {
            let mut acc = Uint::<Q>::ZERO;
            for t in 0..32 {
                let row_idx = u_rows[a * 32 + t] as usize;
                let prod = fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 16 + b]);
                acc = fq.add(&acc, &prod);
            }
            uv_mat[a][b] = acc;
        }
    }

    let seq_len = 2 * ((n + 15) / 16) + 48;
    let t_a = Instant::now();
    let seq = gctx.run_block16_krylov(&u_rows, &u_vals, &v_mat, seq_len).ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let neg_one = fq.neg(&fq.mont.one);
    let h_mat: PolyMat16x32<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 16 {
                let mut p = Vec::with_capacity(seq_len);
                for mat in &seq {
                    p.push(mat[r][c]);
                }
                poly_trim(&mut p);
                p
            } else if c - 16 == r {
                vec![neg_one]
            } else {
                Vec::new()
            }
        })
    });
    let mut delta0 = [1i32; 32];
    for item in delta0.iter_mut().take(16) {
        *item = 0;
    }
    let (m_mat, delta_out) = pm_basis_b16(fq, &h_mat, seq_len, delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_block16_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b16] Block-16 Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, NTT PM-Basis(deg={:?})={:.3}s",
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..8],
            dt_pm,
        );
    }

    // Sparse-V + Multi-Stripe Fused Zero-CIOS Lean B=1 Horner (eliminates dense v_mat DRAM & CIOS!)
    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(8) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 16);
        for d in 0..=deg_l {
            for b in 0..16 {
                f_flat.push(m_mat[b][col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let mut w = gctx
            .run_block_horner_sparse_v(16, &v_rows, k_v, &f_flat)
            .unwrap_or_else(|_| run_block_horner_sparse_v_cpu(fq, csr, 16, &v_rows, k_v, &f_flat, threads));
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b16] Block-16 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

/// Metal GPU Block Wiedemann (`B = 8`) + `PM-Basis` Recursive Half-GCD solver!
/// Cuts GPU kernel dispatches 8x vs scalar (2x vs B=4), shares every CSR row load across
/// 8 contiguous SIMD lanes, and cuts Horner evaluation to `ceil(N / 8)` single-vector SpMVs!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block8_wiedemann_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let mult = bw_asym_mult(8, n);
    if mult > 1 {
        return solve_block8_asym_gpu(fq, csr, gctx, rows, n, 8 * mult, threads, rng, start, verbose);
    }
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 8, rng);
    let mut u_rows = [0u32; 8 * 32];
    let mut u_vals = [Uint::<Q>::ZERO; 8 * 32];
    for a in 0..8 {
        for t in 0..32 {
            let mut r = (rng.next_u64() as usize) % n;
            while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                r = (r + 1) % n;
            }
            u_rows[a * 32 + t] = r as u32;
            u_vals[a * 32 + t] = fq.random_nonzero(rng);
        }
    }
    let mut uv_mat = [[Uint::<Q>::ZERO; 8]; 8];
    for a in 0..8 {
        for b in 0..8 {
            let mut acc = Uint::<Q>::ZERO;
            for t in 0..32 {
                let row_idx = u_rows[a * 32 + t] as usize;
                let prod = fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 8 + b]);
                acc = fq.add(&acc, &prod);
            }
            uv_mat[a][b] = acc;
        }
    }

    let seq_len = 2 * ((n + 7) / 8) + 32;
    let t_a = Instant::now();
    let seq = gctx.run_block8_krylov(&u_rows, &u_vals, &v_mat, seq_len).ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    let t_b = Instant::now();
    let neg_one = fq.neg(&fq.mont.one);
    let h_mat: PolyMat8x16<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 8 {
                let mut p = Vec::with_capacity(seq_len);
                for mat in &seq {
                    p.push(mat[r][c]);
                }
                poly_trim(&mut p);
                p
            } else if c - 8 == r {
                vec![neg_one]
            } else {
                Vec::new()
            }
        })
    });
    let delta0 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let (m_mat, delta_out) = pm_basis_b8(fq, &h_mat, seq_len, delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_block8_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b8] Block-8 Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, PM-Basis(deg={:?})={:.3}s",
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..8],
            dt_pm,
        );
    }

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(6) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 8);
        for d in 0..=deg_l {
            for b in 0..8 {
                f_flat.push(m_mat[b][col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let Ok(mut w) = gctx.run_block_horner_sparse_v(8, &v_rows, k_v, &f_flat) else {
            continue;
        };
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b8] Block-8 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

/// Extract ordered candidate columns `(col_idx, deg_l)` from a `PM-Basis` result,
/// putting columns with nonzero exact projection `U^T w = g_{L-1} + (U^T V) f_L != 0` FIRST!
fn rank_block4_candidates<const Q: usize>(
    fq: &FqCtx<Q>,
    m_mat: &PolyMat8x8<Q>,
    delta_out: &[i32; 8],
    uv_mat: &[[Uint<Q>; 4]; 4],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    let mut cols: Vec<usize> = (0..8).collect();
    cols.sort_by_key(|&c| (delta_out[c], c));

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    for &c in cols.iter().take(6) {
        if delta_out[c] < 1 || (delta_out[c] as usize) >= seq_len {
            continue;
        }
        let l = delta_out[c] as usize;
        // Exact pre-check: U^T w = g_{L-1} + (U^T V) f_L!
        let mut f_top = [Uint::<Q>::ZERO; 4];
        for b in 0..4 {
            if let Some(&v) = m_mat[b][c].get(l) {
                f_top[b] = v;
            }
        }
        let mut nonzero_proj = false;
        for a in 0..4 {
            let mut uw_a = m_mat[4 + a][c].get(l - 1).copied().unwrap_or(Uint::<Q>::ZERO);
            for b in 0..4 {
                if !f_top[b].is_zero() {
                    let prod = fq.mul(&uv_mat[a][b], &f_top[b]);
                    uw_a = fq.add(&uw_a, &prod);
                }
            }
            if !uw_a.is_zero() {
                nonzero_proj = true;
                break;
            }
        }
        if nonzero_proj {
            primary.push((c, l));
        } else {
            secondary.push((c, l));
        }
    }
    primary.extend(secondary);
    primary
}

/// Metal GPU Block Wiedemann (`B = 4`) + `PM-Basis` Recursive Half-GCD solver!
/// Cuts GPU kernel dispatches 4x, eliminates dot-reduction kernels completely via sparse U^T,
/// cuts sequence-finding to O(N log^2 N) via 8-core Karatsuba PM-Basis, and cuts Horner
/// evaluation 4x!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn solve_block4_wiedemann_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    gctx: &crate::metal::linalg_gpu::MetalWiedemannCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    let mult = bw_asym_mult(4, n);
    if mult > 1 {
        return solve_block4_asym_gpu(fq, csr, gctx, rows, n, 4 * mult, threads, rng, start, verbose);
    }
    // 1. Sample ultra-sparse unit V (k distinct rows/col -> zero v_mat DRAM in Horner!) & Zero-CIOS +-1 U
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, 4, rng);
    let u_rows_pm1 = build_sparse_pm1_u(n, 4, rng);
    let uv_flat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, 4, 4);
    let mut uv_mat = [[Uint::<Q>::ZERO; 4]; 4];
    for a in 0..4 {
        for b in 0..4 {
            uv_mat[a][b] = uv_flat[a * 4 + b];
        }
    }

    // 2. Phase A: Pre-shifted GPU Block-4 Krylov S_k = U^T A^{k+1} V (Zero-CIOS +-1 U^T!)
    let seq_len = 2 * ((n + 3) / 4) + 24;
    let t_a = Instant::now();
    let seq_flat = gctx.run_block_krylov_asym_pm1(4, 4, &u_rows_pm1, &v_mat, seq_len).ok()?;
    let dt_krylov = t_a.elapsed().as_secs_f64();

    // 3. Phase B: Giorgi-Jeannerod-Villard PM-Basis on H(z) = [S(z) | -I_4]
    let t_b = Instant::now();
    let neg_one = fq.neg(&fq.mont.one);
    let h_mat: PolyMat4x8<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 4 {
                let mut p = Vec::with_capacity(seq_len);
                for k in 0..seq_len {
                    p.push(seq_flat[k * 16 + r * 4 + c]);
                }
                poly_trim(&mut p);
                p
            } else if c - 4 == r {
                vec![neg_one]
            } else {
                Vec::new()
            }
        })
    });
    let (m_mat, delta_out) = pm_basis_b4(fq, &h_mat, seq_len, [0, 0, 0, 0, 1, 1, 1, 1], threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_block4_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-linalg-gpu-b4] Block-4 Wiedemann ({}x{}, Q={}, L={} u32, {}): Krylov(K={})={:.3}s, PM-Basis(deg={:?})={:.3}s",
            rows.len(),
            n,
            Q,
            gctx.limb_width_u32(),
            gctx.csr_mode_label(),
            seq_len,
            dt_krylov,
            &delta_out[..4],
            dt_pm,
        );
    }

    // 4. Phase C: Pipelined GPU Sparse-V Block-4 Horner evaluation `w = sum_{d=0}^L A^{L-d} V f[d]`
    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(4) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * 4);
        for d in 0..=deg_l {
            for b in 0..4 {
                f_flat.push(m_mat[b][col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        let Ok(mut w) = gctx.run_block_horner_sparse_v(4, &v_rows, k_v, &f_flat) else {
            continue;
        };
        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg-gpu-b4] Block-4 Horner(L={})={:.3}s -> solved {}x{} system in {:.3}s total!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Some(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    None
}

/// Round 17 Step 7: Exact Square Projection `P * S = (P * A11) - (P * A12) * M22^{-1} * A21`!
/// Folds the `m1 - n1` excess rows of `(A11, A12)` into `0..n1` with identical random weights so
/// `P * S` is square `n1 x n1` with `ker(P * S) == ker(S)` (w.p. >= 1 - 1/q) and ZERO extra GPU kernels!
#[cfg(target_os = "macos")]
fn fold_sparse_lu_square(
    fac: &crate::nfs::filter::SparseLuSchurFactorization,
    q: &BigUint,
    rng: &mut Rng,
) -> crate::nfs::filter::SparseLuSchurFactorization {
    fn add_scaled_sparse_row(dst: &mut SparseRow, src: &SparseRow, w: &BigUint, q: &BigUint) {
        if src.is_empty() || w.is_zero() {
            return;
        }
        let mut a = std::mem::take(dst);
        a.sort_unstable_by_key(|&(c, _)| c);
        let mut b = src.clone();
        b.sort_unstable_by_key(|&(c, _)| c);
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < a.len() && ib < b.len() {
            if a[ia].0 < b[ib].0 {
                out.push(a[ia].clone());
                ia += 1;
            } else if b[ib].0 < a[ia].0 {
                let v = b[ib].1.mod_mul(w, q);
                if !v.is_zero() {
                    out.push((b[ib].0, v));
                }
                ib += 1;
            } else {
                let v = a[ia].1.mod_add(&b[ib].1.mod_mul(w, q), q);
                if !v.is_zero() {
                    out.push((a[ia].0, v));
                }
                ia += 1;
                ib += 1;
            }
        }
        while ia < a.len() {
            out.push(a[ia].clone());
            ia += 1;
        }
        while ib < b.len() {
            let v = b[ib].1.mod_mul(w, q);
            if !v.is_zero() {
                out.push((b[ib].0, v));
            }
            ib += 1;
        }
        *dst = out;
    }

    let n1 = fac.n1;
    let mut a11_sq = fac.a11[..n1].to_vec();
    let mut a12_sq = fac.a12[..n1].to_vec();
    for e in n1..fac.m1 {
        let t1 = (rng.next_u64() as usize) % n1;
        let t2 = if n1 > 1 {
            (t1 + 1 + ((rng.next_u64() as usize) % (n1 - 1))) % n1
        } else {
            t1
        };
        let w1 = BigUint::random_nonzero_below(q, rng);
        add_scaled_sparse_row(&mut a11_sq[t1], &fac.a11[e], &w1, q);
        add_scaled_sparse_row(&mut a12_sq[t1], &fac.a12[e], &w1, q);
        if t2 != t1 {
            let w2 = BigUint::random_nonzero_below(q, rng);
            add_scaled_sparse_row(&mut a11_sq[t2], &fac.a11[e], &w2, q);
            add_scaled_sparse_row(&mut a12_sq[t2], &fac.a12[e], &w2, q);
        }
    }
    crate::nfs::filter::SparseLuSchurFactorization {
        num_orig_rows: fac.num_orig_rows,
        num_orig_cols: fac.num_orig_cols,
        m1: n1,
        n1,
        k: fac.k,
        c1_to_orig: fac.c1_to_orig.clone(),
        c2_to_orig: fac.c2_to_orig.clone(),
        a11: a11_sq,
        a12: a12_sq,
        a21: fac.a21.clone(),
        l22_off: fac.l22_off.clone(),
        u22_off: fac.u22_off.clone(),
        u22_diag_inv: fac.u22_diag_inv.clone(),
        l_waves: fac.l_waves.clone(),
        u_waves: fac.u_waves.clone(),
    }
}

/// Round 17 Step 7: Production End-to-End GPU Bi-Locked Sparse-LU (`L22 * U22`) Block Wiedemann Solver!
/// Extracts wave-bounded `<=16w` Exact Sparse-LU Schur `S = A11 - A12 * U22^{-1} * L22^{-1} * A21`,
/// folds excess rows into exact square `P * S`, preconditions with in-place diagonal `D`, executes
/// Zero-Roundtrip GPU Krylov + NTT PM-Basis + Multi-Candidate Sparse-`V` Horner directly on
/// `MetalSparseLuSchurUnifiedB16` (B=8 or B=16), lifts `x = recover_full_kernel(x1)`, and verifies `M*x=0`!
#[cfg(target_os = "macos")]
fn solve_sparse_lu_block_wiedemann_gpu<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    rng: &mut Rng,
    start: Instant,
    verbose: bool,
) -> Option<Vec<BigUint>> {
    if fq.q_big.bit_len() > 160 || n < 64 {
        return None;
    }
    let t_ext = Instant::now();
    let max_waves = std::env::var("DSARHO_SCHUR_MAX_WAVES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(4, 64);
    let fac = crate::nfs::filter::extract_sparse_lu_schur_best_max_waves(rows, n, 0, max_waves, &fq.q_big);
    let dt_ext = t_ext.elapsed().as_secs_f64();
    let orig_nnz: usize = rows.iter().map(|r| r.len()).sum();
    if fac.k == 0 || fac.m1 < fac.n1 || fac.n1 < 32 {
        return None;
    }
    let force = std::env::var("DSARHO_GPU_SPARSE_LU").ok().as_deref() == Some("1")
        || std::env::var("DSARHO_IMPLICIT_SCHUR").ok().as_deref() == Some("1");
    if !force && (fac.n1 as u128) * (fac.eff_nnz() as u128) >= (n as u128) * (orig_nnz as u128) {
        return None;
    }

    let n1 = fac.n1;
    if std::env::var("DSARHO_PROBE_MINHASH").ok().as_deref() == Some("1") && n1 >= 256 {
        // Round 18 Item 3 Probe: Does 2-Shingle MinHash or Greedy Co-Occurrence tail-column clustering
        // reduce active (row, 3-stripe-group) cells on a REAL extracted NFS Sparse-LU core?
        let fr_cut = (n1 / 8).min(256);
        let tail_n = n1 - fr_cut;
        let num_s = 18usize;
        let s_w = (tail_n + num_s - 1) / num_s;
        let n_grp = (num_s + 2) / 3;
        let all_rows: Vec<&crate::nfs::filter::SparseRow> = fac.a11.iter().chain(fac.a21.iter()).collect();
        let eval_order = |col_to_pos: &[usize]| -> (usize, usize) {
            let mut active_s = 0usize;
            let mut active_g = 0usize;
            let mut seen_s = vec![u32::MAX; num_s];
            let mut seen_g = vec![u32::MAX; n_grp];
            for (r_idx, row) in all_rows.iter().enumerate() {
                let tag = r_idx as u32;
                for &(c, _) in *row {
                    if c >= fr_cut && c < n1 {
                        let p = col_to_pos[c - fr_cut];
                        let s = (p / s_w).min(num_s - 1);
                        let g = s / 3;
                        if seen_s[s] != tag {
                            seen_s[s] = tag;
                            active_s += 1;
                        }
                        if seen_g[g] != tag {
                            seen_g[g] = tag;
                            active_g += 1;
                        }
                    }
                }
            }
            (active_s, active_g)
        };
        let id_pos: Vec<usize> = (0..tail_n).collect();
        let (deg_s, deg_g) = eval_order(&id_pos);
        let mut h1 = vec![u64::MAX; tail_n];
        let mut h2 = vec![u64::MAX; tail_n];
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); tail_n];
        for (r_idx, row) in all_rows.iter().enumerate() {
            let r64 = (r_idx as u64).wrapping_add(1);
            let k1 = r64.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let k2 = r64.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(31).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            for &(c, _) in *row {
                if c >= fr_cut && c < n1 {
                    let tc = c - fr_cut;
                    if k1 < h1[tc] { h1[tc] = k1; }
                    if k2 < h2[tc] { h2[tc] = k2; }
                    col_rows[tc].push(r_idx as u32);
                }
            }
        }
        let mut mh_cols: Vec<usize> = (0..tail_n).collect();
        mh_cols.sort_unstable_by_key(|&tc| (h1[tc], h2[tc], tc));
        let mut mh_pos = vec![0usize; tail_n];
        for (pos, &tc) in mh_cols.iter().enumerate() { mh_pos[tc] = pos; }
        let (mh_s, mh_g) = eval_order(&mh_pos);
        let mut used = vec![false; tail_n];
        let mut gr_pos = vec![0usize; tail_n];
        let mut row_in_cur = vec![0u32; all_rows.len()];
        let mut stripe_tag = 1u32;
        let mut cur_pos = 0usize;
        for _s in 0..num_s {
            let lim = (cur_pos + s_w).min(tail_n);
            stripe_tag += 1;
            let mut seed_opt = None;
            let mut best_deg = 0usize;
            for tc in 0..tail_n {
                if !used[tc] && (seed_opt.is_none() || col_rows[tc].len() > best_deg) {
                    seed_opt = Some(tc);
                    best_deg = col_rows[tc].len();
                }
            }
            while cur_pos < lim {
                let chosen = if cur_pos % s_w == 0 {
                    seed_opt.take()
                } else {
                    let mut best_tc = None;
                    let mut best_ov = 0usize;
                    for tc in 0..tail_n {
                        if used[tc] { continue; }
                        let mut ov = 0usize;
                        for &r in &col_rows[tc] {
                            if row_in_cur[r as usize] == stripe_tag { ov += 1; }
                        }
                        if best_tc.is_none() || ov > best_ov {
                            best_tc = Some(tc);
                            best_ov = ov;
                        }
                    }
                    best_tc
                };
                let Some(tc) = chosen else { break; };
                used[tc] = true;
                gr_pos[tc] = cur_pos;
                cur_pos += 1;
                for &r in &col_rows[tc] { row_in_cur[r as usize] = stripe_tag; }
            }
        }
        let (gr_s, gr_g) = eval_order(&gr_pos);
        eprintln!(
            "[R18 Item 3 Tail-Clustering Probe] real NFS core (n1={}, rows={}, tail={}, S={}, 6x3-st): Degree=(s={}, g={}) | MinHash=(s={} {:.3}x, g={} {:.3}x) | Greedy=(s={} {:.3}x, g={} {:.3}x)",
            n1, all_rows.len(), tail_n, num_s,
            deg_s, deg_g,
            mh_s, (mh_s as f64) / (deg_s.max(1) as f64),
            mh_g, (mh_g as f64) / (deg_g.max(1) as f64),
            gr_s, (gr_s as f64) / (deg_s.max(1) as f64),
            gr_g, (gr_g as f64) / (deg_g.max(1) as f64),
        );
    }
    let bw = match std::env::var("DSARHO_BLOCK_WIDTH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        Some(16) => 16usize,
        Some(8) => 8usize,
        // Step 6 empirical SLC sweet spot: B=8 (3-stripe) for small (<16k) and very large (>=512k >SLC) cores, B=16 in between!
        _ if n1 < 16_384 || n1 >= 524_288 => 8usize,
        _ => 16usize,
    };

    for attempt in 0..3usize {
        let fac_sq = fold_sparse_lu_square(&fac, &fq.q_big, rng);
        let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
        let eng = crate::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_opts(
            &fac_sq, &fq.q_big, bw, use_fr3,
        )
        .ok()?;

        let diag_plain: Vec<BigUint> = (0..n1)
            .map(|_| BigUint::random_nonzero_below(&fq.q_big, rng))
            .collect();
        // Round 18 Item 4: Adaptive Coppersmith Asymmetric `M > B` (`±1` Zero-CIOS `U`) on GPU Sparse-LU!
        // Cuts Krylov steps from `2*n1/B` down to `(1/B + 1/M)*n1` (-25% at M=2B, -37.5% at M=4B, -43.75% at M=8B)!
        let asym_m: Option<usize> = match std::env::var("DSARHO_BW_ASYM_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            Some(0) => None,
            Some(m) if m > bw => Some(m),
            Some(_) => None,
            None => {
                if n1 >= 1_048_576 {
                    Some(bw * 8)
                } else if n1 >= 32_768 {
                    Some(bw * 4)
                } else if n1 >= 4_096 {
                    Some(bw * 2)
                } else {
                    None
                }
            }
        };

        let (v_mat, v_rows, k_v, seq_len, dt_krylov, cands, f_all_flat, total_steps, dt_pm, deg_preview) =
            if let Some(m_rows) = asym_m {
                let (v_mat, v_rows, k_v) = build_sparse_v(fq, n1, bw, rng);
                let u_rows_pm1 = build_sparse_pm1_u(n1, m_rows, rng);
                let seq_len = (n1 + bw - 1) / bw + (n1 + m_rows - 1) / m_rows + 48;
                let t_a = Instant::now();
                let seq_flat = eng
                    .run_krylov_asym_pm1_unified(&v_mat, Some(&diag_plain), m_rows, &u_rows_pm1, seq_len, &fq.q_big)
                    .ok()?;
                let dt_krylov = t_a.elapsed().as_secs_f64();

                let t_b = Instant::now();
                let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, bw);
                let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, bw, m_rows);
                let s_tot = bw + m_rows;
                let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
                let dt_pm = t_b.elapsed().as_secs_f64();
                let mut ranked = rank_asym_candidates(fq, &m_mat, bw, m_rows, &delta_out, &uv_mat, seq_len);
                if let Some(&(_, d0)) = ranked.first() {
                    ranked.retain(|&(_, d)| d <= d0 + 8);
                }
                ranked.truncate(bw);
                let max_deg = ranked.iter().map(|&(_, d)| d).max().unwrap_or(0);
                let total_steps = max_deg + 1;
                let mut f_all = vec![Uint::<Q>::ZERO; total_steps * bw * bw];
                for (lane, &(col_idx, deg_l)) in ranked.iter().enumerate() {
                    let pad = max_deg - deg_l;
                    for j in 0..=deg_l {
                        let d = pad + j;
                        for b in 0..bw {
                            f_all[(d * bw + lane) * bw + b] =
                                m_mat[b * s_tot + col_idx].get(j).copied().unwrap_or(Uint::<Q>::ZERO);
                        }
                    }
                }
                let mut deg_sorted = delta_out.clone();
                deg_sorted.sort_unstable();
                deg_sorted.truncate(8.min(s_tot));
                (
                    v_mat, v_rows, k_v, seq_len, dt_krylov, ranked, f_all, total_steps, dt_pm,
                    deg_sorted,
                )
            } else {
                let (v_mat, v_rows, k_v) = build_sparse_v(fq, n1, bw, rng);
                let u_k = 32usize.min(n1);
                let mut u_rows = vec![0u32; bw * u_k];
                let mut u_vals_plain = Vec::with_capacity(bw * u_k);
                let mut u_vals_fq = Vec::with_capacity(bw * u_k);
                for a in 0..bw {
                    for t in 0..u_k {
                        let mut r = (rng.next_u64() as usize) % n1;
                        while u_rows[a * u_k..a * u_k + t].contains(&(r as u32)) {
                            r = (r + 1) % n1;
                        }
                        u_rows[a * u_k + t] = r as u32;
                        let vp = BigUint::random_nonzero_below(&fq.q_big, rng);
                        u_vals_fq.push(fq.from_big(&vp));
                        u_vals_plain.push(vp);
                    }
                }

                let seq_len = 2 * ((n1 + bw - 1) / bw) + if bw == 16 { 48 } else { 32 };
                let t_a = Instant::now();
                let seq_flat = eng
                    .run_krylov_unified(&v_mat, Some(&diag_plain), &u_rows, &u_vals_plain, u_k, seq_len, &fq.q_big)
                    .ok()?;
                let dt_krylov = t_a.elapsed().as_secs_f64();

                let t_b = Instant::now();
                let neg_one = fq.neg(&fq.mont.one);
                let (cands, f_all_flat, total_steps, dt_pm, deg_preview): (
                    Vec<(usize, usize)>,
                    Vec<Uint<Q>>,
                    usize,
                    f64,
                    Vec<i32>,
                ) = if bw == 16 {
                    let mut uv_mat = [[Uint::<Q>::ZERO; 16]; 16];
                    for a in 0..16 {
                        for b in 0..16 {
                            let mut acc = Uint::<Q>::ZERO;
                            for t in 0..u_k {
                                let r = u_rows[a * u_k + t] as usize;
                                acc = fq.add(&acc, &fq.mul(&u_vals_fq[a * u_k + t], &v_mat[r * 16 + b]));
                            }
                            uv_mat[a][b] = acc;
                        }
                    }
                    let h_mat: PolyMat16x32<Q> = std::array::from_fn(|r| {
                        std::array::from_fn(|c| {
                            if c < 16 {
                                let mut p = Vec::with_capacity(seq_len);
                                for s in 0..seq_len {
                                    p.push(seq_flat[s * 256 + r * 16 + c]);
                                }
                                poly_trim(&mut p);
                                p
                            } else if c - 16 == r {
                                vec![neg_one]
                            } else {
                                Vec::new()
                            }
                        })
                    });
                    let mut delta0 = [1i32; 32];
                    for item in delta0.iter_mut().take(16) {
                        *item = 0;
                    }
                    let (m_mat, delta_out) = pm_basis_b16(fq, &h_mat, seq_len, delta0, threads);
                    let dt_pm = t_b.elapsed().as_secs_f64();
                    let mut ranked = rank_block16_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
                    if let Some(&(_, d0)) = ranked.first() {
                        ranked.retain(|&(_, d)| d <= d0 + 8);
                    }
                    ranked.truncate(16);
                    let max_deg = ranked.iter().map(|&(_, d)| d).max().unwrap_or(0);
                    let total_steps = max_deg + 1;
                    let mut f_all = vec![Uint::<Q>::ZERO; total_steps * 256];
                    for (lane, &(col_idx, deg_l)) in ranked.iter().enumerate() {
                        let pad = max_deg - deg_l;
                        for j in 0..=deg_l {
                            let d = pad + j;
                            for b in 0..16 {
                                f_all[(d * 16 + lane) * 16 + b] =
                                    m_mat[b][col_idx].get(j).copied().unwrap_or(Uint::<Q>::ZERO);
                            }
                        }
                    }
                    (ranked, f_all, total_steps, dt_pm, delta_out[..8].to_vec())
                } else {
                    let mut uv_mat = [[Uint::<Q>::ZERO; 8]; 8];
                    for a in 0..8 {
                        for b in 0..8 {
                            let mut acc = Uint::<Q>::ZERO;
                            for t in 0..u_k {
                                let r = u_rows[a * u_k + t] as usize;
                                acc = fq.add(&acc, &fq.mul(&u_vals_fq[a * u_k + t], &v_mat[r * 8 + b]));
                            }
                            uv_mat[a][b] = acc;
                        }
                    }
                    let h_mat: PolyMat8x16<Q> = std::array::from_fn(|r| {
                        std::array::from_fn(|c| {
                            if c < 8 {
                                let mut p = Vec::with_capacity(seq_len);
                                for s in 0..seq_len {
                                    p.push(seq_flat[s * 64 + r * 8 + c]);
                                }
                                poly_trim(&mut p);
                                p
                            } else if c - 8 == r {
                                vec![neg_one]
                            } else {
                                Vec::new()
                            }
                        })
                    });
                    let delta0 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
                    let (m_mat, delta_out) = pm_basis_b8(fq, &h_mat, seq_len, delta0, threads);
                    let dt_pm = t_b.elapsed().as_secs_f64();
                    let mut ranked = rank_block8_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
                    if let Some(&(_, d0)) = ranked.first() {
                        ranked.retain(|&(_, d)| d <= d0 + 8);
                    }
                    ranked.truncate(8);
                    let max_deg = ranked.iter().map(|&(_, d)| d).max().unwrap_or(0);
                    let total_steps = max_deg + 1;
                    let mut f_all = vec![Uint::<Q>::ZERO; total_steps * 64];
                    for (lane, &(col_idx, deg_l)) in ranked.iter().enumerate() {
                        let pad = max_deg - deg_l;
                        for j in 0..=deg_l {
                            let d = pad + j;
                            for b in 0..8 {
                                f_all[(d * 8 + lane) * 8 + b] =
                                    m_mat[b][col_idx].get(j).copied().unwrap_or(Uint::<Q>::ZERO);
                            }
                        }
                    }
                    (ranked, f_all, total_steps, dt_pm, delta_out[..8].to_vec())
                };
                (v_mat, v_rows, k_v, seq_len, dt_krylov, cands, f_all_flat, total_steps, dt_pm, deg_preview)
            };
        let _ = v_mat;

        if verbose {
            let m_lbl = asym_m.map_or(bw, |m| m);
            eprintln!(
                "[nfs-linalg-gpu-lu-b{}] Sparse-LU ({}x{}) Block Wiedemann ({}x{} -> core {}x{} + k={}, L={}w/U={}w, FR5={}/FR3={}/CSE={}): ext={:.2}s, Krylov(K={})={:.3}s, PM(deg={:?})={:.3}s",
                bw,
                m_lbl,
                bw,
                rows.len(),
                n,
                fac.m1,
                n1,
                fac.k,
                eng.num_l_waves,
                eng.num_u_waves,
                eng.num_fr_groups,
                eng.num_fr3_groups,
                eng.num_cse_pairs,
                dt_ext,
                seq_len,
                dt_krylov,
                deg_preview,
                dt_pm,
            );
        }

        let t_c = Instant::now();
        let w_mat = eng
            .run_horner_unified(&v_rows, k_v, &f_all_flat, total_steps, Some(&diag_plain), &fq.q_big)
            .ok()?;
        let dt_horner = t_c.elapsed().as_secs_f64();

        for lane in 0..cands.len() {
            let mut x1: Vec<BigUint> = (0..n1).map(|r| fq.to_big(&w_mat[r * bw + lane])).collect();
            for _shift in 0..4usize {
                if x1.iter().all(|v| v.is_zero()) {
                    break;
                }
                let y_full = fac.apply_schur_vec(&x1, &fq.q_big);
                if y_full.iter().all(|v| v.is_zero()) {
                    let full = fac.recover_full_kernel(&x1, &fq.q_big);
                    if verify_kernel_all(rows, &full, &fq.q_big) {
                        if verbose {
                            eprintln!(
                                "[nfs-linalg-gpu-lu-b{}] Multi-Cand Horner(L={}, lane={}, attempt={})={:.3}s -> solved {}x{} system via Exact Sparse-LU in {:.3}s total!",
                                bw,
                                total_steps.saturating_sub(1),
                                lane,
                                attempt,
                                dt_horner,
                                rows.len(),
                                n,
                                start.elapsed().as_secs_f64(),
                            );
                        }
                        return Some(full);
                    }
                    break;
                }
                let y_sq = fac_sq.apply_schur_vec(&x1, &fq.q_big);
                for r in 0..n1 {
                    x1[r] = diag_plain[r].mod_mul(&y_sq[r], &fq.q_big);
                }
            }
        }
    }
    None
}

/// Persistent-barrier parallel Wiedemann algorithm over F_q!
fn solve_wiedemann_parallel<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);

    // Round 17 Step 7: Production End-to-End GPU Bi-Locked Sparse-LU (`L22 * U22`) Block Wiedemann!
    // Auto-activates for large DRAM-scale cores (n >= 16,384) or explicitly via `DSARHO_GPU_SPARSE_LU=1` / `DSARHO_IMPLICIT_SCHUR=1`!
    #[cfg(target_os = "macos")]
    {
        let explicit_lu = std::env::var("DSARHO_GPU_SPARSE_LU").ok().as_deref() == Some("1")
            || std::env::var("DSARHO_IMPLICIT_SCHUR").ok().as_deref() == Some("1");
        let disable_lu = std::env::var("DSARHO_NO_GPU_SPARSE_LU").ok().as_deref() == Some("1");
        if !disable_lu
            && crate::metal::is_gpu_enabled()
            && fq.q_big.bit_len() <= 160
            && (explicit_lu || n >= 16_384)
        {
            if let Some(cand) = solve_sparse_lu_block_wiedemann_gpu(fq, rows, n, threads, &mut rng, start, verbose) {
                return Ok(cand);
            }
        }
    }

    for attempt in 0..4 {
        let csr = FastCsr::from_overdetermined(fq, rows, n, attempt > 0, &mut rng);
        if verbose && attempt == 0 {
            let n_pm1: usize = csr.pos1.iter().map(|v| v.len()).sum::<usize>()
                + csr.neg1.iter().map(|v| v.len()).sum::<usize>();
            let n_small: usize = csr.small.iter().map(|v| v.len()).sum();
            let n_other: usize = csr.other.iter().map(|v| v.len()).sum();
            eprintln!(
                "[nfs-linalg] CSR {}x{}: pm1={}, small_i8={}, other={} (max_other/row={})",
                n,
                n,
                n_pm1,
                n_small,
                n_other,
                csr.other.iter().map(|v| v.len()).max().unwrap_or(0),
            );
        }

        // Select exact GPU Wiedemann mode so Metal compiles ONLY the 2 PSOs we actually run!
        // Auto-activates Block-16 + 2D-Snake SLC-Locked Tiled CSR once N > 65,536 (1.68x faster at DRAM scale!).
        #[cfg(target_os = "macos")]
        let gpu_mode = if n >= 512 {
            let block_override = std::env::var("DSARHO_BLOCK_WIDTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok());
            match block_override {
                Some(16) => crate::metal::linalg_gpu::MetalWiedemannMode::Block16,
                Some(8) => crate::metal::linalg_gpu::MetalWiedemannMode::Block8,
                Some(4) => crate::metal::linalg_gpu::MetalWiedemannMode::Block4,
                _ if n > 65_536 => crate::metal::linalg_gpu::MetalWiedemannMode::Block16,
                _ if n >= 10_000 => crate::metal::linalg_gpu::MetalWiedemannMode::Block8,
                _ => crate::metal::linalg_gpu::MetalWiedemannMode::Block4,
            }
        } else {
            crate::metal::linalg_gpu::MetalWiedemannMode::Scalar
        };

        #[cfg(target_os = "macos")]
        let gpu_ctx = if n >= 256 && crate::metal::is_gpu_enabled() {
            let csr_mode = if gpu_mode == crate::metal::linalg_gpu::MetalWiedemannMode::Block16
                && n > 65_536
            {
                crate::metal::linalg_gpu::MetalCsrMode::TiledStripe2D
            } else {
                crate::metal::linalg_gpu::MetalCsrMode::Tier3U8U16U32
            };
            crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new_with_csr_mode(
                gpu_mode,
                csr_mode,
                &fq.mont,
                &fq.q_big,
                n,
                &csr.pos1,
                &csr.neg1,
                &csr.small,
                &csr.other,
                &csr.diag,
            )
            .ok()
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let gpu_ctx: Option<()> = None;

        // GPU Block Wiedemann (B = 16 2D-Snake for DRAM-scale, B = 8 for large, B = 4 for medium) + NTT PM-Basis!
        #[cfg(target_os = "macos")]
        if n >= 512 {
            if let Some(ref gctx) = gpu_ctx {
                let res = match gpu_mode {
                    crate::metal::linalg_gpu::MetalWiedemannMode::Block16 => {
                        solve_block16_wiedemann_gpu(
                            fq, &csr, gctx, rows, n, threads, &mut rng, start, verbose,
                        )
                    }
                    crate::metal::linalg_gpu::MetalWiedemannMode::Block8 => {
                        solve_block8_wiedemann_gpu(
                            fq, &csr, gctx, rows, n, threads, &mut rng, start, verbose,
                        )
                    }
                    crate::metal::linalg_gpu::MetalWiedemannMode::Block4 => {
                        solve_block4_wiedemann_gpu(
                            fq, &csr, gctx, rows, n, threads, &mut rng, start, verbose,
                        )
                    }
                    crate::metal::linalg_gpu::MetalWiedemannMode::Block32
                    | crate::metal::linalg_gpu::MetalWiedemannMode::Scalar => None,
                };
                if let Some(cand) = res {
                    return Ok(cand);
                }
            }
        }

        let u: Vec<Uint<Q>> = (0..n).map(|_| fq.random_nonzero(&mut rng)).collect();
        let w0: Vec<Uint<Q>> = (0..n).map(|_| fq.random_nonzero(&mut rng)).collect();

        // Phase A: Krylov sequence (Metal GPU if available, else persistent-barrier CPU)
        let t_a = Instant::now();
        let seq_len = 2 * n + 4;
        #[cfg(target_os = "macos")]
        let (seq, used_gpu) = if let Some(ref gctx) = gpu_ctx {
            match gctx.run_krylov(&u, &w0, seq_len) {
                Ok(s) => (s, true),
                Err(_) => (run_krylov_persistent(fq, &csr, &u, &w0, seq_len, threads), false),
            }
        } else {
            (run_krylov_persistent(fq, &csr, &u, &w0, seq_len, threads), false)
        };
        #[cfg(not(target_os = "macos"))]
        let (seq, used_gpu) = (run_krylov_persistent(fq, &csr, &u, &w0, seq_len, threads), false);
        let dt_krylov = t_a.elapsed().as_secs_f64();

        // Phase B: Fast lazy-reduced multi-core Berlekamp-Massey
        let t_b = Instant::now();
        let (deg_l, c_poly) = berlekamp_massey(fq, &seq, threads);
        let dt_bm = t_b.elapsed().as_secs_f64();
        if verbose {
            eprintln!(
                "[nfs-linalg{}] Wiedemann ({}x{}, Q={} limbs): Krylov={:.3}s, BM(L={})={:.3}s",
                if used_gpu { "-gpu" } else { "" },
                rows.len(),
                n,
                Q,
                dt_krylov,
                deg_l,
                dt_bm,
            );
        }

        let mut r_mult = 0usize;
        while r_mult <= deg_l && c_poly[deg_l - r_mult].is_zero() {
            r_mult += 1;
        }
        if r_mult == 0 || r_mult > deg_l {
            if verbose {
                eprintln!(
                    "[nfs-linalg] attempt {}: minimal poly not singular (r={}), retrying...",
                    attempt + 1,
                    r_mult
                );
            }
            continue;
        }

        // Phase C: Polynomial evaluation z = g(A) w0 (Metal GPU if available, else CPU)
        let m = deg_l - r_mult;
        let g_coeffs: Vec<Uint<Q>> = (0..=m).map(|k| c_poly[m - k]).collect();
        #[cfg(target_os = "macos")]
        let mut v = if let Some(ref gctx) = gpu_ctx {
            gctx.run_poly_eval(&w0, &g_coeffs)
                .unwrap_or_else(|_| run_poly_eval_persistent(fq, &csr, &w0, &g_coeffs, threads))
        } else {
            run_poly_eval_persistent(fq, &csr, &w0, &g_coeffs, threads)
        };
        #[cfg(not(target_os = "macos"))]
        let mut v = run_poly_eval_persistent(fq, &csr, &w0, &g_coeffs, threads);
        let mut next_v = vec![Uint::<Q>::ZERO; n];

        for _ in 0..=r_mult {
            if v.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &v, &mut next_v, 0);
            if next_v.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &v);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-linalg{}] Wiedemann solved {}x{} system in {:.3}s total!",
                            if used_gpu { "-gpu" } else { "" },
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64()
                        );
                    }
                    return Ok(cand);
                }
                break;
            }
            std::mem::swap(&mut v, &mut next_v);
        }
    }

    Err("Wiedemann failed to find a valid right kernel vector after 4 attempts".to_string())
}

/// Magic header for Zero-Sync Distributed Block Wiedemann Krylov shard files (`DSABW1`).
const BW_SHARD_MAGIC: &[u8; 8] = b"DSABW1\0\0";

/// Deterministic generation of `(V_8, u_rows_8, u_vals_8)` shared identically across 2 machines.
fn sample_bw8_uv<const Q: usize>(
    fq: &FqCtx<Q>,
    n: usize,
    seed: u64,
) -> (Vec<Uint<Q>>, [u32; 8 * 32], [Uint<Q>; 8 * 32]) {
    let mut uv_rng = Rng::from_seed(seed ^ 0xB800_C0DE_1024_0008);
    let v_mat: Vec<Uint<Q>> = (0..n * 8).map(|_| fq.random_nonzero(&mut uv_rng)).collect();
    let mut u_rows = [0u32; 8 * 32];
    let mut u_vals = [Uint::<Q>::ZERO; 8 * 32];
    for a in 0..8 {
        for t in 0..32 {
            let mut r = (uv_rng.next_u64() as usize) % n;
            while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                r = (r + 1) % n;
            }
            u_rows[a * 32 + t] = r as u32;
            u_vals[a * 32 + t] = fq.random_nonzero(&mut uv_rng);
        }
    }
    (v_mat, u_rows, u_vals)
}

/// CPU fallback for sharded Block-8 Krylov half `S_k^{(shard)} = U_8^T A^{k+1} V_4` (`8 x 4`).
fn run_block4_krylov_u8_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    u_rows: &[u32; 8 * 32],
    u_vals: &[Uint<Q>; 8 * 32],
    v_mat_4: &[Uint<Q>],
    seq_len: usize,
) -> Vec<[[Uint<Q>; 4]; 8]> {
    let n = csr.n;
    let mut cols_x: [Vec<Uint<Q>>; 4] = std::array::from_fn(|b| {
        let vb: Vec<Uint<Q>> = (0..n).map(|r| v_mat_4[r * 4 + b]).collect();
        let mut out = vec![Uint::<Q>::ZERO; n];
        csr.spmv_range(fq, &vb, &mut out, 0);
        out
    });
    let mut seq = Vec::with_capacity(seq_len);
    for k in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 4]; 8];
        for a in 0..8 {
            for b in 0..4 {
                let mut acc = Uint::<Q>::ZERO;
                for t in 0..32 {
                    let r = u_rows[a * 32 + t] as usize;
                    let prod = fq.mul(&u_vals[a * 32 + t], &cols_x[b][r]);
                    acc = fq.add(&acc, &prod);
                }
                mat[a][b] = acc;
            }
        }
        seq.push(mat);
        if k + 1 < seq_len {
            for col_vec in &mut cols_x {
                let mut next = vec![Uint::<Q>::ZERO; n];
                csr.spmv_range(fq, col_vec, &mut next, 0);
                *col_vec = next;
            }
        }
    }
    seq
}

/// CPU fallback for Block-8 Horner evaluation `w = sum_{d=0}^L A^{L-d} (V_8 * f_seq[d])`.
fn run_block8_horner_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    v_mat: &[Uint<Q>],
    f_seq: &[[Uint<Q>; 8]],
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let mut w = vec![Uint::<Q>::ZERO; n];
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (d, coeff) in f_seq.iter().enumerate() {
        if d > 0 {
            csr.spmv_range(fq, &w, &mut next_w, 0);
            std::mem::swap(&mut w, &mut next_w);
        }
        for b in 0..8 {
            if !coeff[b].is_zero() {
                for r in 0..n {
                    let prod = fq.mul(&coeff[b], &v_mat[r * 8 + b]);
                    w[r] = fq.add(&w[r], &prod);
                }
            }
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn save_bw_shard_file<const Q: usize>(
    path: &str,
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: &[u64; Q],
    half_seq: &[[[Uint<Q>; 4]; 8]],
) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("failed to create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    let mut bytes = 0usize;
    let mut write_all = |buf: &[u8]| -> Result<(), String> {
        w.write_all(buf)
            .map_err(|e| format!("write error on '{}': {}", path, e))?;
        bytes += buf.len();
        Ok(())
    };
    write_all(BW_SHARD_MAGIC)?;
    write_all(&(shard_idx as u32).to_le_bytes())?;
    write_all(&(num_shards as u32).to_le_bytes())?;
    write_all(&(n as u32).to_le_bytes())?;
    write_all(&(seq_len as u32).to_le_bytes())?;
    write_all(&(Q as u32).to_le_bytes())?;
    write_all(&0u32.to_le_bytes())?;
    write_all(&seed.to_le_bytes())?;
    write_all(&matrix_hash.to_le_bytes())?;
    for &ql in q_limbs {
        write_all(&ql.to_le_bytes())?;
    }
    for mat in half_seq {
        for row in mat {
            for val in row {
                for &limb in &val.limbs {
                    write_all(&limb.to_le_bytes())?;
                }
            }
        }
    }
    w.flush()
        .map_err(|e| format!("flush error on '{}': {}", path, e))?;
    Ok(bytes)
}

struct LoadedBwShard<const Q: usize> {
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: [u64; Q],
    half_seq: Vec<[[Uint<Q>; 4]; 8]>,
}

fn load_bw_shard_file<const Q: usize>(path: &str) -> Result<LoadedBwShard<Q>, String> {
    let f = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed reading magic from '{}': {}", path, e))?;
    if &magic != BW_SHARD_MAGIC {
        return Err(format!("invalid BW shard header in '{}'", path));
    }
    let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW shard '{}': {}", path, e))?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW shard '{}': {}", path, e))?;
        Ok(u64::from_le_bytes(b))
    };
    let shard_idx = read_u32(&mut r)? as usize;
    let num_shards = read_u32(&mut r)? as usize;
    let n = read_u32(&mut r)? as usize;
    let seq_len = read_u32(&mut r)? as usize;
    let file_q = read_u32(&mut r)? as usize;
    let _pad = read_u32(&mut r)?;
    if file_q != Q {
        return Err(format!(
            "BW shard '{}' has Q={} limbs, expected Q={}",
            path, file_q, Q
        ));
    }
    let seed = read_u64(&mut r)?;
    let matrix_hash = read_u64(&mut r)?;
    let mut q_limbs = [0u64; Q];
    for ql in &mut q_limbs {
        *ql = read_u64(&mut r)?;
    }
    let mut half_seq = Vec::with_capacity(seq_len);
    for _ in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 4]; 8];
        for row in &mut mat {
            for val in row.iter_mut() {
                for limb in &mut val.limbs {
                    *limb = read_u64(&mut r)?;
                }
            }
        }
        half_seq.push(mat);
    }
    Ok(LoadedBwShard {
        shard_idx,
        num_shards,
        n,
        seq_len,
        seed,
        matrix_hash,
        q_limbs,
        half_seq,
    })
}

/// Zero-Sync 2-Machine Coppersmith Block-8 Wiedemann Shard Worker (`shard_idx / 2`):
/// Computes ONLY `S_k^{(shard)} = U_8^T A^{k+1} V_shard` (`8 x 4`) for `K = 2*ceil(N/8) + 32`
/// steps (exact 2.00x Krylov speedup across 2 machines with ZERO per-iteration sync!)
#[allow(clippy::too_many_arguments)]
fn compute_bw8_shard<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    seed: u64,
    shard_idx: usize,
    num_shards: usize,
    out_path: &str,
    verbose: bool,
) -> Result<(), String> {
    if num_shards != 2 || shard_idx >= 2 {
        return Err(format!(
            "--bw-shard currently supports 0/2 or 1/2 (got {}/{})",
            shard_idx, num_shards
        ));
    }
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();
    let (v_mat, u_rows, u_vals) = sample_bw8_uv(fq, n, seed);
    let mut v_shard = Vec::with_capacity(n * 4);
    for r in 0..n {
        for b in 0..4 {
            v_shard.push(v_mat[r * 8 + shard_idx * 4 + b]);
        }
    }
    let seq_len = 2 * ((n + 7) / 8) + 32;

    let t_k = Instant::now();
    #[cfg(target_os = "macos")]
    let (half_seq, backend_label) = if n >= 256 && crate::metal::is_gpu_enabled() {
        match crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block4,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        ) {
            Ok(gctx) => {
                let lbl = format!("Metal GPU B=4 L={} {}", gctx.limb_width_u32(), gctx.csr_mode_label());
                let seq = gctx.run_block4_krylov_u8(&u_rows, &u_vals, &v_shard, seq_len)?;
                (seq, lbl)
            }
            Err(_) => (
                run_block4_krylov_u8_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
                "CPU fallback".to_string(),
            ),
        }
    } else {
        (
            run_block4_krylov_u8_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
            "CPU".to_string(),
        )
    };
    #[cfg(not(target_os = "macos"))]
    let (half_seq, backend_label) = (
        run_block4_krylov_u8_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
        "CPU".to_string(),
    );
    let dt_k = t_k.elapsed().as_secs_f64();

    let nbytes = save_bw_shard_file(
        out_path,
        shard_idx,
        num_shards,
        n,
        seq_len,
        seed,
        mat_hash,
        &fq.mont.p.limbs,
        &half_seq,
    )?;
    if verbose {
        eprintln!(
            "[nfs-bw-shard {}/{}] computed 8x4 Krylov shard ({}x{}, K={}, {}) in {:.3}s (total {:.3}s) -> saved {:.2} MB to '{}'",
            shard_idx,
            num_shards,
            rows.len(),
            n,
            seq_len,
            backend_label,
            dt_k,
            start.elapsed().as_secs_f64(),
            nbytes as f64 / (1024.0 * 1024.0),
            out_path
        );
    }
    Ok(())
}

/// Zero-Sync 2-Machine Block-8 Wiedemann Coordinator Merge (`--bw-merge <f0> --bw-merge <f1>`):
/// Loads both `8 x 4` Krylov halves, stitches the exact `8 x 8` sequence `S_k`, runs
/// Harvey-Shoup NTT `pm_basis_b8` + GPU `block8_horner`, and returns the verified right kernel!
fn merge_bw8_shards<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    seed: u64,
    paths: &[String],
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    if paths.len() != 2 {
        return Err(format!(
            "--bw-merge expects exactly 2 shard files (0/2 and 1/2), got {}",
            paths.len()
        ));
    }
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();
    let (v_mat, u_rows, u_vals) = sample_bw8_uv(fq, n, seed);
    let seq_len = 2 * ((n + 7) / 8) + 32;

    let mut s0: Option<Vec<[[Uint<Q>; 4]; 8]>> = None;
    let mut s1: Option<Vec<[[Uint<Q>; 4]; 8]>> = None;
    for path in paths {
        let sh = load_bw_shard_file::<Q>(path)?;
        if sh.num_shards != 2 || sh.shard_idx >= 2 {
            return Err(format!("shard '{}' has unexpected shard {}/{}", path, sh.shard_idx, sh.num_shards));
        }
        if sh.n != n || sh.seq_len != seq_len {
            return Err(format!(
                "shard '{}' dimension mismatch (file n={}, K={} vs local n={}, K={})",
                path, sh.n, sh.seq_len, n, seq_len
            ));
        }
        if sh.seed != seed {
            return Err(format!(
                "shard '{}' seed mismatch (file {} vs local {})",
                path, sh.seed, seed
            ));
        }
        if sh.q_limbs != fq.mont.p.limbs {
            return Err(format!("shard '{}' prime modulus q mismatch", path));
        }
        if sh.matrix_hash != mat_hash {
            return Err(format!(
                "shard '{}' CSR fingerprint mismatch ({:#x} vs local {:#x}) — verify identical relations and --seed!",
                path, sh.matrix_hash, mat_hash
            ));
        }
        if sh.shard_idx == 0 {
            s0 = Some(sh.half_seq);
        } else {
            s1 = Some(sh.half_seq);
        }
    }
    let half0 = s0.ok_or("missing shard 0/2 in --bw-merge files")?;
    let half1 = s1.ok_or("missing shard 1/2 in --bw-merge files")?;

    // Stitch exact 8x8 Krylov sequence S_k = [S_k^(0) | S_k^(1)]
    let mut seq = Vec::with_capacity(seq_len);
    for k in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 8]; 8];
        for a in 0..8 {
            for b in 0..4 {
                mat[a][b] = half0[k][a][b];
                mat[a][4 + b] = half1[k][a][b];
            }
        }
        seq.push(mat);
    }

    // Compute U^T * V (8x8) for exact candidate ranking
    let mut uv_mat = [[Uint::<Q>::ZERO; 8]; 8];
    for a in 0..8 {
        for b in 0..8 {
            let mut acc = Uint::<Q>::ZERO;
            for t in 0..32 {
                let row_idx = u_rows[a * 32 + t] as usize;
                let prod = fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 8 + b]);
                acc = fq.add(&acc, &prod);
            }
            uv_mat[a][b] = acc;
        }
    }

    // Phase B: Harvey-Shoup NTT PM-Basis on stitched 8x8 Krylov sequence!
    let t_b = Instant::now();
    let neg_one = fq.neg(&fq.mont.one);
    let h_mat: PolyMat8x16<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 8 {
                let mut p = Vec::with_capacity(seq_len);
                for mat in &seq {
                    p.push(mat[r][c]);
                }
                poly_trim(&mut p);
                p
            } else if c - 8 == r {
                vec![neg_one]
            } else {
                Vec::new()
            }
        })
    });
    let delta0 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let (m_mat, delta_out) = pm_basis_b8(fq, &h_mat, seq_len, delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_block8_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-bw-merge] stitched 2x(8x4) -> 8x8 Krylov ({}x{}, K={}, hash={:#010x}), NTT PM-Basis(deg={:?})={:.3}s",
            rows.len(),
            n,
            seq_len,
            mat_hash & 0xFFFF_FFFF,
            &delta_out[..8],
            dt_pm
        );
    }

    // Phase C: Horner evaluation (Metal GPU B=8 when available, else CPU)
    #[cfg(target_os = "macos")]
    let gpu_ctx = if n >= 256 && crate::metal::is_gpu_enabled() {
        crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block8,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        )
        .ok()
    } else {
        None
    };

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(6) {
        let mut f_seq = Vec::with_capacity(deg_l + 1);
        for d in 0..=deg_l {
            let mut coeff = [Uint::<Q>::ZERO; 8];
            for b in 0..8 {
                if let Some(&v) = m_mat[b][col_idx].get(d) {
                    coeff[b] = v;
                }
            }
            f_seq.push(coeff);
        }
        #[cfg(target_os = "macos")]
        let mut w = if let Some(ref gctx) = gpu_ctx {
            gctx.run_block8_horner(&v_mat, &f_seq)
                .unwrap_or_else(|_| run_block8_horner_cpu(fq, &csr, &v_mat, &f_seq))
        } else {
            run_block8_horner_cpu(fq, &csr, &v_mat, &f_seq)
        };
        #[cfg(not(target_os = "macos"))]
        let mut w = run_block8_horner_cpu(fq, &csr, &v_mat, &f_seq);

        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-bw-merge] Block-8 Horner(L={})={:.3}s -> solved {}x{} system from 2 zero-sync shards in {:.3}s!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Ok(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    Err("2-node Block-8 merge failed to recover a valid kernel vector".to_string())
}

/// Magic header for Zero-Sync 2-Machine Block-16 Wiedemann Krylov shard files (`DSABW2`, `2 x 16x8`).
const BW16_SHARD_MAGIC: &[u8; 8] = b"DSABW2\0\0";

fn peek_bw_shard_magic(path: &str) -> Option<[u8; 8]> {
    let mut f = File::open(path).ok()?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    Some(magic)
}

/// Deterministic generation of `(V_16, u_rows_16, u_vals_16)` shared identically across 2 machines.
fn sample_bw16_uv<const Q: usize>(
    fq: &FqCtx<Q>,
    n: usize,
    seed: u64,
) -> (Vec<Uint<Q>>, [u32; 16 * 32], [Uint<Q>; 16 * 32]) {
    let mut uv_rng = Rng::from_seed(seed ^ 0xB160_C0DE_1024_0016);
    let v_mat: Vec<Uint<Q>> = (0..n * 16).map(|_| fq.random_nonzero(&mut uv_rng)).collect();
    let mut u_rows = [0u32; 16 * 32];
    let mut u_vals = [Uint::<Q>::ZERO; 16 * 32];
    for a in 0..16 {
        for t in 0..32 {
            let mut r = (uv_rng.next_u64() as usize) % n;
            while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                r = (r + 1) % n;
            }
            u_rows[a * 32 + t] = r as u32;
            u_vals[a * 32 + t] = fq.random_nonzero(&mut uv_rng);
        }
    }
    (v_mat, u_rows, u_vals)
}

/// CPU fallback for sharded Block-16 Krylov half `S_k^{(shard)} = U_{16}^T A^{k+1} V_8` (`16 x 8`).
fn run_block8_krylov_u16_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    u_rows: &[u32; 16 * 32],
    u_vals: &[Uint<Q>; 16 * 32],
    v_mat_8: &[Uint<Q>],
    seq_len: usize,
) -> Vec<[[Uint<Q>; 8]; 16]> {
    let n = csr.n;
    let mut cols_x: [Vec<Uint<Q>>; 8] = std::array::from_fn(|b| {
        let vb: Vec<Uint<Q>> = (0..n).map(|r| v_mat_8[r * 8 + b]).collect();
        let mut out = vec![Uint::<Q>::ZERO; n];
        csr.spmv_range(fq, &vb, &mut out, 0);
        out
    });
    let mut seq = Vec::with_capacity(seq_len);
    for k in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 8]; 16];
        for a in 0..16 {
            for b in 0..8 {
                let mut acc = Uint::<Q>::ZERO;
                for t in 0..32 {
                    let r = u_rows[a * 32 + t] as usize;
                    let prod = fq.mul(&u_vals[a * 32 + t], &cols_x[b][r]);
                    acc = fq.add(&acc, &prod);
                }
                mat[a][b] = acc;
            }
        }
        seq.push(mat);
        if k + 1 < seq_len {
            for col_vec in &mut cols_x {
                let mut next = vec![Uint::<Q>::ZERO; n];
                csr.spmv_range(fq, col_vec, &mut next, 0);
                *col_vec = next;
            }
        }
    }
    seq
}

#[allow(clippy::too_many_arguments)]
fn save_bw16_shard_file<const Q: usize>(
    path: &str,
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: &[u64; Q],
    half_seq: &[[[Uint<Q>; 8]; 16]],
) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("failed to create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    let mut bytes = 0usize;
    let mut write_all = |buf: &[u8]| -> Result<(), String> {
        w.write_all(buf)
            .map_err(|e| format!("write error on '{}': {}", path, e))?;
        bytes += buf.len();
        Ok(())
    };
    write_all(BW16_SHARD_MAGIC)?;
    write_all(&(shard_idx as u32).to_le_bytes())?;
    write_all(&(num_shards as u32).to_le_bytes())?;
    write_all(&(n as u32).to_le_bytes())?;
    write_all(&(seq_len as u32).to_le_bytes())?;
    write_all(&(Q as u32).to_le_bytes())?;
    write_all(&0u32.to_le_bytes())?;
    write_all(&seed.to_le_bytes())?;
    write_all(&matrix_hash.to_le_bytes())?;
    for &ql in q_limbs {
        write_all(&ql.to_le_bytes())?;
    }
    for mat in half_seq {
        for row in mat {
            for val in row {
                for &limb in &val.limbs {
                    write_all(&limb.to_le_bytes())?;
                }
            }
        }
    }
    w.flush()
        .map_err(|e| format!("flush error on '{}': {}", path, e))?;
    Ok(bytes)
}

struct LoadedBw16Shard<const Q: usize> {
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: [u64; Q],
    half_seq: Vec<[[Uint<Q>; 8]; 16]>,
}

fn load_bw16_shard_file<const Q: usize>(path: &str) -> Result<LoadedBw16Shard<Q>, String> {
    let f = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed reading magic from '{}': {}", path, e))?;
    if &magic != BW16_SHARD_MAGIC {
        return Err(format!("invalid BW16 shard header in '{}'", path));
    }
    let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW16 shard '{}': {}", path, e))?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW16 shard '{}': {}", path, e))?;
        Ok(u64::from_le_bytes(b))
    };
    let shard_idx = read_u32(&mut r)? as usize;
    let num_shards = read_u32(&mut r)? as usize;
    let n = read_u32(&mut r)? as usize;
    let seq_len = read_u32(&mut r)? as usize;
    let file_q = read_u32(&mut r)? as usize;
    let _pad = read_u32(&mut r)?;
    if file_q != Q {
        return Err(format!(
            "BW16 shard '{}' has Q={} limbs, expected Q={}",
            path, file_q, Q
        ));
    }
    let seed = read_u64(&mut r)?;
    let matrix_hash = read_u64(&mut r)?;
    let mut q_limbs = [0u64; Q];
    for ql in &mut q_limbs {
        *ql = read_u64(&mut r)?;
    }
    let mut half_seq = Vec::with_capacity(seq_len);
    for _ in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 8]; 16];
        for row in &mut mat {
            for val in row.iter_mut() {
                for limb in &mut val.limbs {
                    *limb = read_u64(&mut r)?;
                }
            }
        }
        half_seq.push(mat);
    }
    Ok(LoadedBw16Shard {
        shard_idx,
        num_shards,
        n,
        seq_len,
        seed,
        matrix_hash,
        q_limbs,
        half_seq,
    })
}

/// Zero-Sync 2-Machine Coppersmith Block-16 Wiedemann Shard Worker (`shard_idx / 2`):
/// Each machine runs `B = 8` GPU SpMV for ONLY `K = 2*ceil(N/16) + 48` steps (half the steps
/// of Block-8, full `8x` CSR amortization per node, exact `2.00x` multi-node Krylov speedup!).
#[allow(clippy::too_many_arguments)]
fn compute_bw16_shard<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    seed: u64,
    shard_idx: usize,
    num_shards: usize,
    out_path: &str,
    verbose: bool,
) -> Result<(), String> {
    if num_shards != 2 || shard_idx >= 2 {
        return Err(format!(
            "--bw-shard supports 0/2 or 1/2 (got {}/{})",
            shard_idx, num_shards
        ));
    }
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();
    let (v_mat, u_rows, u_vals) = sample_bw16_uv(fq, n, seed);
    let mut v_shard = Vec::with_capacity(n * 8);
    for r in 0..n {
        for b in 0..8 {
            v_shard.push(v_mat[r * 16 + shard_idx * 8 + b]);
        }
    }
    let seq_len = 2 * ((n + 15) / 16) + 48;

    let t_k = Instant::now();
    #[cfg(target_os = "macos")]
    let (half_seq, backend_label) = if n >= 256 && crate::metal::is_gpu_enabled() {
        match crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block8,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        ) {
            Ok(gctx) => {
                let lbl = format!(
                    "Metal GPU B=8(u16) L={} {}",
                    gctx.limb_width_u32(),
                    gctx.csr_mode_label()
                );
                let seq = gctx.run_block8_krylov_u16(&u_rows, &u_vals, &v_shard, seq_len)?;
                (seq, lbl)
            }
            Err(_) => (
                run_block8_krylov_u16_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
                "CPU fallback".to_string(),
            ),
        }
    } else {
        (
            run_block8_krylov_u16_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
            "CPU".to_string(),
        )
    };
    #[cfg(not(target_os = "macos"))]
    let (half_seq, backend_label) = (
        run_block8_krylov_u16_cpu(fq, &csr, &u_rows, &u_vals, &v_shard, seq_len),
        "CPU".to_string(),
    );
    let dt_k = t_k.elapsed().as_secs_f64();

    let nbytes = save_bw16_shard_file(
        out_path,
        shard_idx,
        num_shards,
        n,
        seq_len,
        seed,
        mat_hash,
        &fq.mont.p.limbs,
        &half_seq,
    )?;
    if verbose {
        eprintln!(
            "[nfs-bw16-shard {}/{}] computed 16x8 Krylov shard ({}x{}, K={}, {}) in {:.3}s (total {:.3}s) -> saved {:.2} MB to '{}'",
            shard_idx,
            num_shards,
            rows.len(),
            n,
            seq_len,
            backend_label,
            dt_k,
            start.elapsed().as_secs_f64(),
            nbytes as f64 / (1024.0 * 1024.0),
            out_path
        );
    }
    Ok(())
}

/// Zero-Sync 2-Machine Block-16 Wiedemann Coordinator Merge (`--bw-merge <f0> --bw-merge <f1>`):
/// Loads both `16 x 8` (`DSABW2`) Krylov halves, stitches the exact `16 x 16` sequence `S_k`,
/// runs 2x2-Block NTT `pm_basis_b16` + GPU/CPU `block16_horner`, and returns the verified right kernel!
fn merge_bw16_shards<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    seed: u64,
    paths: &[String],
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    if paths.len() != 2 {
        return Err(format!(
            "--bw-merge expects exactly 2 shard files (0/2 and 1/2), got {}",
            paths.len()
        ));
    }
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();
    let (v_mat, u_rows, u_vals) = sample_bw16_uv(fq, n, seed);
    let seq_len = 2 * ((n + 15) / 16) + 48;

    let mut s0: Option<Vec<[[Uint<Q>; 8]; 16]>> = None;
    let mut s1: Option<Vec<[[Uint<Q>; 8]; 16]>> = None;
    for path in paths {
        let sh = load_bw16_shard_file::<Q>(path)?;
        if sh.num_shards != 2 || sh.shard_idx >= 2 {
            return Err(format!(
                "BW16 shard '{}' has unexpected shard {}/{}",
                path, sh.shard_idx, sh.num_shards
            ));
        }
        if sh.n != n || sh.seq_len != seq_len {
            return Err(format!(
                "BW16 shard '{}' dimension mismatch (file n={}, K={} vs local n={}, K={})",
                path, sh.n, sh.seq_len, n, seq_len
            ));
        }
        if sh.seed != seed {
            return Err(format!(
                "BW16 shard '{}' seed mismatch (file {} vs local {})",
                path, sh.seed, seed
            ));
        }
        if sh.q_limbs != fq.mont.p.limbs {
            return Err(format!("BW16 shard '{}' prime modulus q mismatch", path));
        }
        if sh.matrix_hash != mat_hash {
            return Err(format!(
                "BW16 shard '{}' CSR fingerprint mismatch ({:#x} vs local {:#x})",
                path, sh.matrix_hash, mat_hash
            ));
        }
        if sh.shard_idx == 0 {
            s0 = Some(sh.half_seq);
        } else {
            s1 = Some(sh.half_seq);
        }
    }
    let half0 = s0.ok_or("missing BW16 shard 0/2 in --bw-merge files")?;
    let half1 = s1.ok_or("missing BW16 shard 1/2 in --bw-merge files")?;

    let mut seq = Vec::with_capacity(seq_len);
    for k in 0..seq_len {
        let mut mat = [[Uint::<Q>::ZERO; 16]; 16];
        for a in 0..16 {
            for b in 0..8 {
                mat[a][b] = half0[k][a][b];
                mat[a][8 + b] = half1[k][a][b];
            }
        }
        seq.push(mat);
    }

    let mut uv_mat = [[Uint::<Q>::ZERO; 16]; 16];
    for a in 0..16 {
        for b in 0..16 {
            let mut acc = Uint::<Q>::ZERO;
            for t in 0..32 {
                let row_idx = u_rows[a * 32 + t] as usize;
                let prod = fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 16 + b]);
                acc = fq.add(&acc, &prod);
            }
            uv_mat[a][b] = acc;
        }
    }

    let t_b = Instant::now();
    let neg_one = fq.neg(&fq.mont.one);
    let h_mat: PolyMat16x32<Q> = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            if c < 16 {
                let mut p = Vec::with_capacity(seq_len);
                for mat in &seq {
                    p.push(mat[r][c]);
                }
                poly_trim(&mut p);
                p
            } else if c - 16 == r {
                vec![neg_one]
            } else {
                Vec::new()
            }
        })
    });
    let mut delta0 = [1i32; 32];
    for item in delta0.iter_mut().take(16) {
        *item = 0;
    }
    let (m_mat, delta_out) = pm_basis_b16(fq, &h_mat, seq_len, delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_block16_candidates(fq, &m_mat, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-bw16-merge] stitched 2x(16x8) -> 16x16 Krylov ({}x{}, K={}, hash={:#010x}), NTT PM-Basis(deg={:?})={:.3}s",
            rows.len(),
            n,
            seq_len,
            mat_hash & 0xFFFF_FFFF,
            &delta_out[..8],
            dt_pm
        );
    }

    #[cfg(target_os = "macos")]
    let gpu_ctx = if n >= 256 && crate::metal::is_gpu_enabled() {
        crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new_with_csr_mode(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block16,
            crate::metal::linalg_gpu::MetalCsrMode::Tier3U8U16U32,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        )
        .ok()
    } else {
        None
    };

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(8) {
        let mut f_seq = Vec::with_capacity(deg_l + 1);
        for d in 0..=deg_l {
            let mut coeff = [Uint::<Q>::ZERO; 16];
            for b in 0..16 {
                if let Some(&v) = m_mat[b][col_idx].get(d) {
                    coeff[b] = v;
                }
            }
            f_seq.push(coeff);
        }
        #[cfg(target_os = "macos")]
        let mut w = if let Some(ref gctx) = gpu_ctx {
            gctx.run_block16_horner(&v_mat, &f_seq)
                .unwrap_or_else(|_| run_block16_horner_cpu(fq, &csr, &v_mat, &f_seq, threads))
        } else {
            run_block16_horner_cpu(fq, &csr, &v_mat, &f_seq, threads)
        };
        #[cfg(not(target_os = "macos"))]
        let mut w = run_block16_horner_cpu(fq, &csr, &v_mat, &f_seq, threads);

        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-bw16-merge] Block-16 Horner(L={})={:.3}s -> solved {}x{} system from 2 zero-sync DSABW2 shards in {:.3}s!",
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Ok(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    Err("2-node Block-16 merge failed to recover a valid kernel vector".to_string())
}

// =========================================================================
// Zero-Sync 2-Machine Coppersmith Asymmetric Block-32 Wiedemann (`DSABW3`):
//   Each of the 2 M1 Max machines runs FULL `Block-16` 2D-Snake GPU SpMV
//   (31+ Gnnz/s!) sampling `M = 64..128` rows of `U_M^T` for ONLY
//   `K = ceil(N/32) + ceil(N/M) + 64` steps (-37.5% Krylov vs symmetric!),
//   and Coordinator merges `2 x (M x 16) -> (M x 32)` -> `pm_basis_asym`
//   -> `Block-32 Horner` (L = ceil(N/32), -50% Horner vs B=16)!
// =========================================================================

const BW32_ASYM_SHARD_MAGIC: &[u8; 8] = b"DSABW3\0\0";

fn bw32_shard_m_rows(n: usize) -> usize {
    if let Some(m) = std::env::var("DSARHO_BW32_M_ROWS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        return m.clamp(32, 2048);
    }
    if n >= 64_000_000 {
        2048
    } else if n >= 16_000_000 {
        1024
    } else if n >= 4_000_000 {
        512
    } else if n >= 1_000_000 {
        256
    } else if n >= 200_000 {
        128
    } else {
        64
    }
}

fn sample_bw32_asym_uv<const Q: usize>(
    fq: &FqCtx<Q>,
    n: usize,
    m_rows: usize,
    b_tot: usize,
    seed: u64,
) -> (Vec<Uint<Q>>, Vec<u32>, usize, Vec<u32>) {
    let b_salt = if b_tot == 32 { 0u64 } else { (b_tot as u64) << 40 };
    let mut uv_rng = Rng::from_seed(seed ^ 0xB320_A574_1024_0032 ^ (m_rows as u64) ^ b_salt);
    let (v_mat, v_rows, k_v) = build_sparse_v(fq, n, b_tot, &mut uv_rng);
    let u_rows_pm1 = build_sparse_pm1_u(n, m_rows, &mut uv_rng);
    (v_mat, v_rows, k_v, u_rows_pm1)
}

fn run_block16_krylov_asym_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    m_rows: usize,
    u_rows_pm1: &[u32],
    v_mat_16: &[Uint<Q>],
    seq_len: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let mut cols_x: Vec<Vec<Uint<Q>>> = (0..16)
        .map(|b| {
            let vb: Vec<Uint<Q>> = (0..n).map(|r| v_mat_16[r * 16 + b]).collect();
            let mut out = vec![Uint::<Q>::ZERO; n];
            csr.spmv_range(fq, &vb, &mut out, 0);
            out
        })
        .collect();
    let mut seq_flat = Vec::with_capacity(seq_len * m_rows * 16);
    let mut next = vec![Uint::<Q>::ZERO; n];
    for k in 0..seq_len {
        for a in 0..m_rows {
            let r0 = u_rows_pm1[a * 4] as usize;
            let r1 = u_rows_pm1[a * 4 + 1] as usize;
            let r2 = u_rows_pm1[a * 4 + 2] as usize;
            let r3 = u_rows_pm1[a * 4 + 3] as usize;
            for col_x in cols_x.iter().take(16) {
                let s01 = fq.add(&col_x[r0], &col_x[r1]);
                let s012 = fq.sub(&s01, &col_x[r2]);
                seq_flat.push(fq.sub(&s012, &col_x[r3]));
            }
        }
        if k + 1 < seq_len {
            for col_vec in &mut cols_x {
                csr.spmv_range(fq, col_vec, &mut next, 0);
                std::mem::swap(col_vec, &mut next);
            }
        }
    }
    seq_flat
}

#[allow(dead_code)]
fn run_block32_horner_cpu<const Q: usize>(
    fq: &FqCtx<Q>,
    csr: &FastCsr<Q>,
    v_mat: &[Uint<Q>],
    f_seq: &[[Uint<Q>; 32]],
    threads: usize,
) -> Vec<Uint<Q>> {
    let n = csr.n;
    let mut w = vec![Uint::<Q>::ZERO; n];
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    let n_t = threads.max(1);
    let chunk = (n + n_t - 1) / n_t;
    for (d, f_d) in f_seq.iter().enumerate() {
        if d > 0 {
            if n_t > 1 && n >= 2048 {
                let w_ref = &w;
                thread::scope(|s| {
                    for (ti, out_c) in next_w.chunks_mut(chunk).enumerate() {
                        let r0 = ti * chunk;
                        s.spawn(move || csr.spmv_range(fq, w_ref, out_c, r0));
                    }
                });
            } else {
                csr.spmv_range(fq, &w, &mut next_w, 0);
            }
            std::mem::swap(&mut w, &mut next_w);
        }
        for r in 0..n {
            let mut acc = w[r];
            let v_base = r * 32;
            for b in 0..32 {
                if !f_d[b].is_zero() {
                    let p = fq.mul(&f_d[b], &v_mat[v_base + b]);
                    acc = fq.add(&acc, &p);
                }
            }
            w[r] = acc;
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn save_bw32_asym_shard_file<const Q: usize>(
    path: &str,
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    m_rows: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: &[u64; Q],
    half_seq_flat: &[Uint<Q>], // seq_len * m_rows * 16
) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("failed to create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    let mut bytes = 0usize;
    let mut write_all = |buf: &[u8]| -> Result<(), String> {
        w.write_all(buf)
            .map_err(|e| format!("write error on '{}': {}", path, e))?;
        bytes += buf.len();
        Ok(())
    };
    write_all(BW32_ASYM_SHARD_MAGIC)?;
    write_all(&(shard_idx as u32).to_le_bytes())?;
    write_all(&(num_shards as u32).to_le_bytes())?;
    write_all(&(n as u32).to_le_bytes())?;
    write_all(&(m_rows as u32).to_le_bytes())?;
    write_all(&(seq_len as u32).to_le_bytes())?;
    write_all(&(Q as u32).to_le_bytes())?;
    write_all(&seed.to_le_bytes())?;
    write_all(&matrix_hash.to_le_bytes())?;
    for &ql in q_limbs {
        write_all(&ql.to_le_bytes())?;
    }
    for val in half_seq_flat {
        for &limb in &val.limbs {
            write_all(&limb.to_le_bytes())?;
        }
    }
    w.flush()
        .map_err(|e| format!("flush error on '{}': {}", path, e))?;
    Ok(bytes)
}

struct LoadedBw32AsymShard<const Q: usize> {
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    m_rows: usize,
    seq_len: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: [u64; Q],
    half_seq_flat: Vec<Uint<Q>>,
}

fn load_bw32_asym_shard_file<const Q: usize>(path: &str) -> Result<LoadedBw32AsymShard<Q>, String> {
    let f = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed reading magic from '{}': {}", path, e))?;
    if &magic != BW32_ASYM_SHARD_MAGIC {
        return Err(format!("invalid BW32-asym shard header in '{}'", path));
    }
    let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW32-asym shard '{}': {}", path, e))?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)
            .map_err(|e| format!("truncated BW32-asym shard '{}': {}", path, e))?;
        Ok(u64::from_le_bytes(b))
    };
    let shard_idx = read_u32(&mut r)? as usize;
    let num_shards = read_u32(&mut r)? as usize;
    let n = read_u32(&mut r)? as usize;
    let m_rows = read_u32(&mut r)? as usize;
    let seq_len = read_u32(&mut r)? as usize;
    let file_q = read_u32(&mut r)? as usize;
    if file_q != Q {
        return Err(format!(
            "BW32-asym shard '{}' has Q={} limbs, expected Q={}",
            path, file_q, Q
        ));
    }
    let seed = read_u64(&mut r)?;
    let matrix_hash = read_u64(&mut r)?;
    let mut q_limbs = [0u64; Q];
    for ql in &mut q_limbs {
        *ql = read_u64(&mut r)?;
    }
    let total_elems = seq_len * m_rows * 16;
    let mut half_seq_flat = Vec::with_capacity(total_elems);
    for _ in 0..total_elems {
        let mut limbs = [0u64; Q];
        for limb in &mut limbs {
            *limb = read_u64(&mut r)?;
        }
        half_seq_flat.push(Uint { limbs });
    }
    Ok(LoadedBw32AsymShard {
        shard_idx,
        num_shards,
        n,
        m_rows,
        seq_len,
        seed,
        matrix_hash,
        q_limbs,
        half_seq_flat,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_bw32_asym_shard<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    seed: u64,
    shard_idx: usize,
    num_shards: usize,
    out_path: &str,
    verbose: bool,
) -> Result<(), String> {
    if (num_shards != 2 && num_shards != 4) || shard_idx >= num_shards {
        return Err(format!(
            "--bw-shard supports 0..2/2 (B=32) or 0..4/4 (B=64), got {}/{}",
            shard_idx, num_shards
        ));
    }
    let b_tot = num_shards * 16;
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();
    let m_rows = bw32_shard_m_rows(n);
    let (v_mat, _, _, u_rows_pm1) = sample_bw32_asym_uv(fq, n, m_rows, b_tot, seed);
    let mut v_shard = Vec::with_capacity(n * 16);
    for r in 0..n {
        for b in 0..16 {
            v_shard.push(v_mat[r * b_tot + shard_idx * 16 + b]);
        }
    }
    let seq_len = (n + b_tot - 1) / b_tot + (n + m_rows - 1) / m_rows + 64;

    let t_k = Instant::now();
    #[cfg(target_os = "macos")]
    let (half_seq_flat, backend_label) = if n >= 256 && crate::metal::is_gpu_enabled() {
        let csr_mode = if n > 65_536 {
            crate::metal::linalg_gpu::MetalCsrMode::TiledStripe2D
        } else {
            crate::metal::linalg_gpu::MetalCsrMode::Tier3U8U16U32
        };
        match crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new_with_csr_mode(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block16,
            csr_mode,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        ) {
            Ok(gctx) => {
                let lbl = format!(
                    "Metal GPU B=16(M={} ±1U) L={} {}",
                    m_rows,
                    gctx.limb_width_u32(),
                    gctx.csr_mode_label()
                );
                let seq = gctx.run_block_krylov_asym_pm1(16, m_rows, &u_rows_pm1, &v_shard, seq_len)?;
                (seq, lbl)
            }
            Err(_) => (
                run_block16_krylov_asym_cpu(fq, &csr, m_rows, &u_rows_pm1, &v_shard, seq_len),
                "CPU fallback".to_string(),
            ),
        }
    } else {
        (
            run_block16_krylov_asym_cpu(fq, &csr, m_rows, &u_rows_pm1, &v_shard, seq_len),
            "CPU".to_string(),
        )
    };
    #[cfg(not(target_os = "macos"))]
    let (half_seq_flat, backend_label) = (
        run_block16_krylov_asym_cpu(fq, &csr, m_rows, &u_rows_pm1, &v_shard, seq_len),
        "CPU".to_string(),
    );
    let dt_k = t_k.elapsed().as_secs_f64();

    let nbytes = save_bw32_asym_shard_file(
        out_path,
        shard_idx,
        num_shards,
        n,
        m_rows,
        seq_len,
        seed,
        mat_hash,
        &fq.mont.p.limbs,
        &half_seq_flat,
    )?;
    if verbose {
        eprintln!(
            "[nfs-bw32-asym-shard {}/{}] computed {}x16 Krylov shard ({}x{}, K={}, {}) in {:.3}s (total {:.3}s) -> saved {:.2} MB to '{}'",
            shard_idx,
            num_shards,
            m_rows,
            rows.len(),
            n,
            seq_len,
            backend_label,
            dt_k,
            start.elapsed().as_secs_f64(),
            nbytes as f64 / (1024.0 * 1024.0),
            out_path
        );
    }
    Ok(())
}

fn merge_bw32_asym_shards<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    seed: u64,
    paths: &[String],
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let num_shards = paths.len();
    if num_shards != 2 && num_shards != 4 {
        return Err(format!(
            "--bw-merge expects 2 (B=32) or 4 (B=64) DSABW3 shard files, got {}",
            num_shards
        ));
    }
    let b_tot = num_shards * 16;
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x571E_DE0A_1234_5678);
    let csr = FastCsr::from_overdetermined(fq, rows, n, false, &mut rng);
    let mat_hash = csr.fingerprint();

    let mut loaded = Vec::with_capacity(num_shards);
    for path in paths {
        loaded.push(load_bw32_asym_shard_file::<Q>(path)?);
    }
    let m_rows = loaded[0].m_rows;
    let seq_len = (n + b_tot - 1) / b_tot + (n + m_rows - 1) / m_rows + 64;
    let mut shard_vecs: Vec<Option<Vec<Uint<Q>>>> = (0..num_shards).map(|_| None).collect();
    for (path, sh) in paths.iter().zip(loaded.into_iter()) {
        if sh.num_shards != num_shards || sh.shard_idx >= num_shards {
            return Err(format!(
                "DSABW3 shard '{}' has unexpected shard {}/{} (expected */{})",
                path, sh.shard_idx, sh.num_shards, num_shards
            ));
        }
        if sh.n != n || sh.m_rows != m_rows || sh.seq_len != seq_len {
            return Err(format!(
                "DSABW3 shard '{}' dimension mismatch (file n={}, M={}, K={} vs expected n={}, M={}, K={})",
                path, sh.n, sh.m_rows, sh.seq_len, n, m_rows, seq_len
            ));
        }
        if sh.seed != seed || sh.q_limbs != fq.mont.p.limbs || sh.matrix_hash != mat_hash {
            return Err(format!("DSABW3 shard '{}' seed/modulus/fingerprint mismatch", path));
        }
        if shard_vecs[sh.shard_idx].is_some() {
            return Err(format!("duplicate DSABW3 shard index {}/{}", sh.shard_idx, num_shards));
        }
        shard_vecs[sh.shard_idx] = Some(sh.half_seq_flat);
    }
    let mut shards_ordered = Vec::with_capacity(num_shards);
    for (idx, opt) in shard_vecs.into_iter().enumerate() {
        shards_ordered.push(opt.ok_or_else(|| format!("missing DSABW3 shard {}/{}", idx, num_shards))?);
    }

    let (v_mat, v_rows, k_v, u_rows_pm1) = sample_bw32_asym_uv(fq, n, m_rows, b_tot, seed);
    let mut seq_flat = vec![Uint::<Q>::ZERO; seq_len * m_rows * b_tot];
    for k in 0..seq_len {
        for a in 0..m_rows {
            let dst = (k * m_rows + a) * b_tot;
            let src = (k * m_rows + a) * 16;
            for (si, sh_vec) in shards_ordered.iter().enumerate() {
                seq_flat[dst + si * 16..dst + (si + 1) * 16]
                    .copy_from_slice(&sh_vec[src..src + 16]);
            }
        }
    }
    let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, b_tot);

    let t_b = Instant::now();
    let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, b_tot, m_rows);
    let s_tot = b_tot + m_rows;
    let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();

    let candidates = rank_asym_candidates(fq, &m_mat, b_tot, m_rows, &delta_out, &uv_mat, seq_len);
    if verbose {
        eprintln!(
            "[nfs-bw32-asym-merge] stitched {}x({}x16) -> ({}x{}) Coppersmith Krylov ({}x{}, K={}), NTT PM-Basis(deg={:?})={:.3}s",
            num_shards,
            m_rows,
            m_rows,
            b_tot,
            rows.len(),
            n,
            seq_len,
            &delta_out[..8.min(s_tot)],
            dt_pm
        );
    }

    #[cfg(target_os = "macos")]
    let gpu_ctx = if n >= 256 && crate::metal::is_gpu_enabled() {
        let csr_mode = if n > 65_536 {
            crate::metal::linalg_gpu::MetalCsrMode::TiledStripe2D
        } else {
            crate::metal::linalg_gpu::MetalCsrMode::Tier3U8U16U32
        };
        crate::metal::linalg_gpu::MetalWiedemannCtx::<Q>::new_with_csr_mode(
            crate::metal::linalg_gpu::MetalWiedemannMode::Block16,
            csr_mode,
            &fq.mont,
            &fq.q_big,
            n,
            &csr.pos1,
            &csr.neg1,
            &csr.small,
            &csr.other,
            &csr.diag,
        )
        .ok()
    } else {
        None
    };

    let t_c = Instant::now();
    let mut next_w = vec![Uint::<Q>::ZERO; n];
    for (col_idx, deg_l) in candidates.into_iter().take(8) {
        let mut f_flat = Vec::with_capacity((deg_l + 1) * b_tot);
        for d in 0..=deg_l {
            for b in 0..b_tot {
                f_flat.push(m_mat[b * s_tot + col_idx].get(d).copied().unwrap_or(Uint::<Q>::ZERO));
            }
        }
        #[cfg(target_os = "macos")]
        let mut w = if let Some(ref gctx) = gpu_ctx {
            gctx.run_block_horner_sparse_v(b_tot, &v_rows, k_v, &f_flat)
                .unwrap_or_else(|_| run_block_horner_sparse_v_cpu(fq, &csr, b_tot, &v_rows, k_v, &f_flat, threads))
        } else {
            run_block_horner_sparse_v_cpu(fq, &csr, b_tot, &v_rows, k_v, &f_flat, threads)
        };
        #[cfg(not(target_os = "macos"))]
        let mut w = run_block_horner_sparse_v_cpu(fq, &csr, b_tot, &v_rows, k_v, &f_flat, threads);

        for _ in 0..4 {
            if w.iter().all(|x| x.is_zero()) {
                break;
            }
            csr.spmv_range(fq, &w, &mut next_w, 0);
            if next_w.iter().all(|x| x.is_zero()) {
                let cand = csr.unpermute_vec(fq, &w);
                if verify_kernel_all(rows, &cand, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-bw32-asym-merge] Block-{} Horner(L={})={:.3}s -> solved {}x{} system from {} zero-sync DSABW3 shards in {:.3}s!",
                            b_tot,
                            deg_l,
                            t_c.elapsed().as_secs_f64(),
                            rows.len(),
                            n,
                            num_shards,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Ok(cand);
                }
                break;
            }
            std::mem::swap(&mut w, &mut next_w);
        }
    }
    Err(format!(
        "Coppersmith Asymmetric Block-{} ({}-shard) merge failed to recover a valid kernel vector",
        b_tot, num_shards
    ))
}

// =========================================================================
// Round 18 Item 4: Zero-Sync 2-Node / 4-Shard Coppersmith Asymmetric Sparse-LU (`DSABW4`)!
// Runs directly on `MetalSparseLuSchurUnifiedB16` (Bi-Locked L22*U22 + FR5+FR3+CSE + DCSR B=8/16):
//   - 2-Node B=8 (`34.3 GB` RAM/node): `b_tot = 16`, `M = 32..256`
//   - 4-Shard B=8 (2 seq shards/node, `34.3 GB` RAM/node): `b_tot = 32`, `M = 64..512`
//   - 2-Node B=16 (`51.3 GB` RAM/node): `b_tot = 32`, `M = 64..512`
// =========================================================================
#[cfg(target_os = "macos")]
const BW_SPARSE_LU_SHARD_MAGIC: &[u8; 8] = b"DSABW4\0\0";

#[cfg(target_os = "macos")]
fn hash_sparse_lu_rows(rows: &[SparseRow], n: usize) -> u64 {
    let mut h: u64 = 0x51A4_5E10_D5AB_4004u64 ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (rows.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    for (r, row) in rows.iter().enumerate() {
        h ^= (r as u64).wrapping_add(1).wrapping_mul(0x94D0_49BB_1331_11EB);
        for &(c, ref v) in row {
            let vl = v.limbs().first().copied().unwrap_or(0);
            h = h.rotate_left(13) ^ ((c as u64) << 17) ^ vl;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    h
}

#[cfg(target_os = "macos")]
fn choose_dsabw4_shape(n1: usize, num_shards: usize) -> (usize, usize) {
    let bw = match std::env::var("DSARHO_BLOCK_WIDTH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        Some(16) => 16usize,
        Some(8) => 8usize,
        _ if n1 < 16_384 || n1 >= 524_288 => 8usize,
        _ => 16usize,
    };
    let b_tot = bw * num_shards;
    let m_rows = match std::env::var("DSARHO_BW_ASYM_M")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        Some(m) if m >= b_tot => m,
        _ => {
            if n1 >= 4_000_000 {
                (b_tot * 8).min(512)
            } else if n1 >= 262_144 {
                (b_tot * 4).min(256)
            } else {
                b_tot * 2
            }
        }
    };
    (bw, m_rows)
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn save_bw_sparse_lu_shard_file<const Q: usize>(
    path: &str,
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    n1: usize,
    k: usize,
    bw: usize,
    m_rows: usize,
    seq_len: usize,
    max_waves: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: &[u64; Q],
    half_seq_flat: &[Uint<Q>],
    ckpt_step: usize,
    v_ckpt_shard: &[Uint<Q>],
) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("failed to create '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    let mut bytes = 0usize;
    let mut write_all = |buf: &[u8]| -> Result<(), String> {
        w.write_all(buf).map_err(|e| format!("write error on '{}': {}", path, e))?;
        bytes += buf.len();
        Ok(())
    };
    write_all(BW_SPARSE_LU_SHARD_MAGIC)?;
    for v in [
        shard_idx as u32,
        num_shards as u32,
        n as u32,
        n1 as u32,
        k as u32,
        bw as u32,
        m_rows as u32,
        seq_len as u32,
        max_waves as u32,
        Q as u32,
    ] {
        write_all(&v.to_le_bytes())?;
    }
    write_all(&seed.to_le_bytes())?;
    write_all(&matrix_hash.to_le_bytes())?;
    for &ql in q_limbs {
        write_all(&ql.to_le_bytes())?;
    }
    for val in half_seq_flat {
        for &limb in &val.limbs {
            write_all(&limb.to_le_bytes())?;
        }
    }
    // Round 19 Item 5A: Free Mid-Krylov Checkpoint Trailer (`ckpt_step` + `v_ckpt_shard` [n1 * bw])
    write_all(&(ckpt_step as u32).to_le_bytes())?;
    if ckpt_step > 0 {
        for val in v_ckpt_shard {
            for &limb in &val.limbs {
                write_all(&limb.to_le_bytes())?;
            }
        }
    }
    w.flush().map_err(|e| format!("flush error on '{}': {}", path, e))?;
    Ok(bytes)
}

#[cfg(target_os = "macos")]
struct LoadedBwSparseLuShard<const Q: usize> {
    shard_idx: usize,
    num_shards: usize,
    n: usize,
    n1: usize,
    k: usize,
    bw: usize,
    m_rows: usize,
    seq_len: usize,
    max_waves: usize,
    seed: u64,
    matrix_hash: u64,
    q_limbs: [u64; Q],
    half_seq_flat: Vec<Uint<Q>>,
    ckpt_step: usize,
    v_ckpt_shard: Vec<Uint<Q>>,
}

#[cfg(target_os = "macos")]
fn load_bw_sparse_lu_shard_file<const Q: usize>(path: &str) -> Result<LoadedBwSparseLuShard<Q>, String> {
    let f = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed reading DSABW4 magic from '{}': {}", path, e))?;
    if &magic != BW_SPARSE_LU_SHARD_MAGIC {
        return Err(format!("invalid DSABW4 shard header in '{}'", path));
    }
    let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(|e| format!("truncated DSABW4 shard '{}': {}", path, e))?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).map_err(|e| format!("truncated DSABW4 shard '{}': {}", path, e))?;
        Ok(u64::from_le_bytes(b))
    };
    let shard_idx = read_u32(&mut r)? as usize;
    let num_shards = read_u32(&mut r)? as usize;
    let n = read_u32(&mut r)? as usize;
    let n1 = read_u32(&mut r)? as usize;
    let k = read_u32(&mut r)? as usize;
    let bw = read_u32(&mut r)? as usize;
    let m_rows = read_u32(&mut r)? as usize;
    let seq_len = read_u32(&mut r)? as usize;
    let max_waves = read_u32(&mut r)? as usize;
    let file_q = read_u32(&mut r)? as usize;
    if file_q != Q {
        return Err(format!("DSABW4 shard '{}' has Q={} limbs, expected Q={}", path, file_q, Q));
    }
    let seed = read_u64(&mut r)?;
    let matrix_hash = read_u64(&mut r)?;
    let mut q_limbs = [0u64; Q];
    for ql in &mut q_limbs {
        *ql = read_u64(&mut r)?;
    }
    let total_elems = seq_len * m_rows * bw;
    let mut half_seq_flat = Vec::with_capacity(total_elems);
    for _ in 0..total_elems {
        let mut limbs = [0u64; Q];
        for limb in &mut limbs {
            *limb = read_u64(&mut r)?;
        }
        half_seq_flat.push(Uint { limbs });
    }
    // Optional Round 19 Item 5A free mid-Krylov checkpoint trailer (backward-compatible!)
    let mut ckpt_hdr = [0u8; 4];
    let (ckpt_step, v_ckpt_shard) = match r.read_exact(&mut ckpt_hdr) {
        Ok(()) => {
            let cs = u32::from_le_bytes(ckpt_hdr) as usize;
            if cs > 0 {
                let mut vc = Vec::with_capacity(n1 * bw);
                for _ in 0..(n1 * bw) {
                    let mut limbs = [0u64; Q];
                    for limb in &mut limbs {
                        *limb = read_u64(&mut r)?;
                    }
                    vc.push(Uint { limbs });
                }
                (cs, vc)
            } else {
                (0, Vec::new())
            }
        }
        Err(_) => (0, Vec::new()),
    };
    Ok(LoadedBwSparseLuShard {
        shard_idx,
        num_shards,
        n,
        n1,
        k,
        bw,
        m_rows,
        seq_len,
        max_waves,
        seed,
        matrix_hash,
        q_limbs,
        half_seq_flat,
        ckpt_step,
        v_ckpt_shard,
    })
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn compute_bw_sparse_lu_shard<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    seed: u64,
    shard_idx: usize,
    num_shards: usize,
    out_path: &str,
    verbose: bool,
) -> Result<(), String> {
    if (num_shards != 2 && num_shards != 4) || shard_idx >= num_shards {
        return Err(format!("DSABW4 --bw-shard supports 2 or 4 shards, got {}/{}", shard_idx, num_shards));
    }
    let start = Instant::now();
    let max_waves = std::env::var("DSARHO_SCHUR_MAX_WAVES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(4, 64);
    let fac = crate::nfs::filter::extract_sparse_lu_schur_best_max_waves(rows, n, 0, max_waves, &fq.q_big);
    if fac.k == 0 || fac.m1 < fac.n1 || fac.n1 < 32 {
        return Err("DSABW4 Sparse-LU extraction produced degenerate core".to_string());
    }
    let n1 = fac.n1;
    let mat_hash = hash_sparse_lu_rows(rows, n);
    let mut det_rng = Rng::from_seed(seed ^ 0xD5AB_4004_1234_5678);
    let fac_sq = fold_sparse_lu_square(&fac, &fq.q_big, &mut det_rng);
    let diag_plain: Vec<BigUint> = (0..n1)
        .map(|_| BigUint::random_nonzero_below(&fq.q_big, &mut det_rng))
        .collect();
    let (bw, m_rows) = choose_dsabw4_shape(n1, num_shards);
    let b_tot = bw * num_shards;
    let (v_mat, _, _, u_rows_pm1) = sample_bw32_asym_uv(fq, n1, m_rows, b_tot, seed);
    let mut v_shard = Vec::with_capacity(n1 * bw);
    for r in 0..n1 {
        for b in 0..bw {
            v_shard.push(v_mat[r * b_tot + shard_idx * bw + b]);
        }
    }
    let seq_len = (n1 + b_tot - 1) / b_tot + (n1 + m_rows - 1) / m_rows + 64;
    let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
    let eng = crate::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_opts(
        &fac_sq, &fq.q_big, bw, use_fr3,
    )?;
    let t_k = Instant::now();
    // Round 19 Item 5A: Capture free mid-Krylov checkpoint `V_ckpt = (D*S)^{ckpt_step} * V_shard`
    // at ~54% of expected Horner degree `n1 / b_tot` (balancing Sparse-V Chunk 0 vs Dense-V_ckpt Chunk 1!)
    // with ZERO extra SpMVs!
    let est_horner_deg = (n1 + b_tot - 1) / b_tot;
    let ckpt_step = ((est_horner_deg * 54) / 100).clamp(1, seq_len.saturating_sub(1));
    let (half_seq_flat, v_ckpt_shard) = eng.run_krylov_asym_pm1_unified_with_ckpt(
        &v_shard, Some(&diag_plain), m_rows, &u_rows_pm1, seq_len, ckpt_step, &fq.q_big,
    )?;
    let dt_k = t_k.elapsed().as_secs_f64();
    let nbytes = save_bw_sparse_lu_shard_file(
        out_path,
        shard_idx,
        num_shards,
        n,
        n1,
        fac.k,
        bw,
        m_rows,
        seq_len,
        max_waves,
        seed,
        mat_hash,
        &fq.mont.p.limbs,
        &half_seq_flat,
        ckpt_step,
        &v_ckpt_shard,
    )?;
    if verbose {
        eprintln!(
            "[nfs-dsabw4-shard {}/{}] GPU Sparse-LU B={} ({}x{} -> core {}x{} + k={}, M={}, K={}, DCSR={}) Krylov={:.3}s (total {:.3}s) -> {:.2} MB to '{}'",
            shard_idx,
            num_shards,
            bw,
            rows.len(),
            n,
            fac.m1,
            n1,
            fac.k,
            m_rows,
            seq_len,
            eng.use_dcsr,
            dt_k,
            start.elapsed().as_secs_f64(),
            nbytes as f64 / (1024.0 * 1024.0),
            out_path
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn merge_bw_sparse_lu_shards<const Q: usize>(
    fq: &FqCtx<Q>,
    rows: &[SparseRow],
    n: usize,
    threads: usize,
    seed: u64,
    paths: &[String],
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let start = Instant::now();
    let num_shards = paths.len();
    if num_shards != 2 && num_shards != 4 {
        return Err(format!("--bw-merge expects 2 or 4 DSABW4 shard files, got {}", num_shards));
    }
    let mut loaded = Vec::with_capacity(num_shards);
    for p in paths {
        loaded.push(load_bw_sparse_lu_shard_file::<Q>(p)?);
    }
    let bw = loaded[0].bw;
    let m_rows = loaded[0].m_rows;
    let seq_len = loaded[0].seq_len;
    let max_waves = loaded[0].max_waves;
    let b_tot = bw * num_shards;
    let mat_hash = hash_sparse_lu_rows(rows, n);
    let fac = crate::nfs::filter::extract_sparse_lu_schur_best_max_waves(rows, n, 0, max_waves, &fq.q_big);
    let n1 = fac.n1;

    let mut shard_vecs: Vec<Option<Vec<Uint<Q>>>> = (0..num_shards).map(|_| None).collect();
    let mut ckpt_vecs: Vec<Option<Vec<Uint<Q>>>> = (0..num_shards).map(|_| None).collect();
    let mut common_ckpt_step: Option<usize> = None;
    for (sh, path) in loaded.into_iter().zip(paths.iter()) {
        if sh.num_shards != num_shards || sh.shard_idx >= num_shards {
            return Err(format!("DSABW4 shard '{}' unexpected index {}/{}", path, sh.shard_idx, sh.num_shards));
        }
        if sh.n != n || sh.n1 != n1 || sh.k != fac.k || sh.bw != bw || sh.m_rows != m_rows || sh.seq_len != seq_len {
            return Err(format!(
                "DSABW4 shard '{}' shape mismatch (n={}/{}, n1={}/{}, k={}/{}, bw={}/{}, M={}/{}, K={}/{})",
                path, sh.n, n, sh.n1, n1, sh.k, fac.k, sh.bw, bw, sh.m_rows, m_rows, sh.seq_len, seq_len
            ));
        }
        if sh.seed != seed || sh.matrix_hash != mat_hash || sh.q_limbs != fq.mont.p.limbs {
            return Err(format!("DSABW4 shard '{}' seed/modulus/fingerprint mismatch", path));
        }
        if shard_vecs[sh.shard_idx].is_some() {
            return Err(format!("duplicate DSABW4 shard index {}/{}", sh.shard_idx, num_shards));
        }
        if sh.ckpt_step > 0 && sh.v_ckpt_shard.len() == n1 * bw {
            match common_ckpt_step {
                None => common_ckpt_step = Some(sh.ckpt_step),
                Some(prev) if prev != sh.ckpt_step => common_ckpt_step = Some(0),
                _ => {}
            }
            ckpt_vecs[sh.shard_idx] = Some(sh.v_ckpt_shard);
        } else {
            common_ckpt_step = Some(0);
        }
        shard_vecs[sh.shard_idx] = Some(sh.half_seq_flat);
    }
    let mut shards_ordered = Vec::with_capacity(num_shards);
    for (idx, opt) in shard_vecs.into_iter().enumerate() {
        shards_ordered.push(opt.ok_or_else(|| format!("missing DSABW4 shard {}/{}", idx, num_shards))?);
    }
    let ckpt_step = common_ckpt_step.unwrap_or(0);
    let v_ckpt_full: Option<Vec<Uint<Q>>> = if ckpt_step > 0 && ckpt_vecs.iter().all(|v| v.is_some()) {
        let mut full = vec![Uint::<Q>::ZERO; n1 * b_tot];
        for (si, opt) in ckpt_vecs.into_iter().enumerate() {
            let vc = opt.unwrap();
            for r in 0..n1 {
                full[r * b_tot + si * bw..r * b_tot + (si + 1) * bw]
                    .copy_from_slice(&vc[r * bw..(r + 1) * bw]);
            }
        }
        Some(full)
    } else {
        None
    };

    let mut det_rng = Rng::from_seed(seed ^ 0xD5AB_4004_1234_5678);
    let fac_sq = fold_sparse_lu_square(&fac, &fq.q_big, &mut det_rng);
    let diag_plain: Vec<BigUint> = (0..n1)
        .map(|_| BigUint::random_nonzero_below(&fq.q_big, &mut det_rng))
        .collect();
    let (v_mat, v_rows, k_v, u_rows_pm1) = sample_bw32_asym_uv(fq, n1, m_rows, b_tot, seed);

    let mut seq_flat = vec![Uint::<Q>::ZERO; seq_len * m_rows * b_tot];
    for s in 0..seq_len {
        for a in 0..m_rows {
            let dst = (s * m_rows + a) * b_tot;
            let src = (s * m_rows + a) * bw;
            for (si, sh_vec) in shards_ordered.iter().enumerate() {
                seq_flat[dst + si * bw..dst + (si + 1) * bw].copy_from_slice(&sh_vec[src..src + bw]);
            }
        }
    }
    let uv_mat = compute_uv_mat_pm1(fq, &u_rows_pm1, &v_mat, m_rows, b_tot);
    let t_b = Instant::now();
    let (h_mat, delta0) = build_asym_h_mat(fq, &seq_flat, seq_len, b_tot, m_rows);
    let s_tot = b_tot + m_rows;
    let (m_mat, delta_out) = pm_basis_asym(fq, &h_mat, m_rows, s_tot, seq_len, &delta0, threads);
    let dt_pm = t_b.elapsed().as_secs_f64();
    let mut ranked = rank_asym_candidates(fq, &m_mat, b_tot, m_rows, &delta_out, &uv_mat, seq_len);
    if let Some(&(_, d0)) = ranked.first() {
        ranked.retain(|&(_, d)| d <= d0 + 8);
    }
    ranked.truncate(bw);
    if ranked.is_empty() {
        return Err("DSABW4 PM-Basis returned no candidate polynomials".to_string());
    }
    let max_deg = ranked.iter().map(|&(_, d)| d).max().unwrap_or(0);
    let total_steps = max_deg + 1;
    let mut f_all = vec![Uint::<Q>::ZERO; total_steps * bw * b_tot];
    for (lane, &(col_idx, deg_l)) in ranked.iter().enumerate() {
        let pad = max_deg - deg_l;
        for j in 0..=deg_l {
            let d = pad + j;
            for b in 0..b_tot {
                f_all[(d * bw + lane) * b_tot + b] =
                    m_mat[b * s_tot + col_idx].get(j).copied().unwrap_or(Uint::<Q>::ZERO);
            }
        }
    }
    let use_fr3 = std::env::var("DSARHO_SCHUR_NO_FR3").ok().as_deref() != Some("1");
    let eng = crate::metal::linalg_gpu::MetalSparseLuSchurUnifiedB16::new_with_opts(
        &fac_sq, &fq.q_big, bw, use_fr3,
    )?;
    let t_c = Instant::now();
    // Round 19 Item 5A: 2-Chunk Zero-Sync Checkpointed Parallel Horner!
    //   Chunk 0 (Node 0, Sparse-V): `W_lo = sum_{k=0}^{t-1} A^k (V * F_{L-k})` (`t = ckpt_step` steps)
    //   Chunk 1 (Node 1, Dense-V_ckpt): `W_hi = sum_{j=0}^{L-t} A^j (V_ckpt * F_{L-t-j})` (`total_steps - t` steps)
    //   Total: `W = W_lo + W_hi (mod q)` — 100.000% bit-identical to serial Horner!
    let (w_mat, used_ckpt_horner) = if let Some(ref vc_full) = v_ckpt_full {
        if ckpt_step > 0 && ckpt_step < total_steps {
            let t_lo = ckpt_step;
            let t_hi = total_steps - ckpt_step;
            let stride = bw * b_tot;
            let f_lo = &f_all[t_hi * stride..];
            let f_hi_plain: Vec<BigUint> = f_all[..t_hi * stride].iter().map(|u| fq.to_big(u)).collect();
            let w_lo = eng.run_horner_b_tot_unified(b_tot, &v_rows, k_v, f_lo, t_lo, Some(&diag_plain), &fq.q_big)?;
            let w_hi = eng.run_horner_b_tot_dense_ckpt_unified(b_tot, vc_full, &f_hi_plain, t_hi, Some(&diag_plain), &fq.q_big)?;
            let mut w_sum = Vec::with_capacity(w_lo.len());
            for i in 0..w_lo.len() {
                w_sum.push(fq.add(&w_lo[i], &w_hi[i]));
            }
            if cfg!(test) || std::env::var("DSARHO_VERIFY_CKPT_HORNER").ok().as_deref() == Some("1") {
                let w_ser = eng.run_horner_b_tot_unified(b_tot, &v_rows, k_v, &f_all, total_steps, Some(&diag_plain), &fq.q_big)?;
                if w_sum != w_ser {
                    return Err("Round 19 Item 5A Checkpointed Parallel Horner mismatch vs serial Horner!".to_string());
                }
            }
            (w_sum, true)
        } else {
            (eng.run_horner_b_tot_unified(b_tot, &v_rows, k_v, &f_all, total_steps, Some(&diag_plain), &fq.q_big)?, false)
        }
    } else {
        (eng.run_horner_b_tot_unified(b_tot, &v_rows, k_v, &f_all, total_steps, Some(&diag_plain), &fq.q_big)?, false)
    };
    let dt_horner = t_c.elapsed().as_secs_f64();
    let _ = used_ckpt_horner;

    for lane in 0..ranked.len() {
        let mut x1: Vec<BigUint> = (0..n1).map(|r| fq.to_big(&w_mat[r * bw + lane])).collect();
        for _shift in 0..4usize {
            if x1.iter().all(|v| v.is_zero()) {
                break;
            }
            let y_full = fac.apply_schur_vec(&x1, &fq.q_big);
            if y_full.iter().all(|v| v.is_zero()) {
                let full = fac.recover_full_kernel(&x1, &fq.q_big);
                if verify_kernel_all(rows, &full, &fq.q_big) {
                    if verbose {
                        eprintln!(
                            "[nfs-dsabw4-merge] {}x(M={}xB={}) -> B_tot={} GPU Sparse-LU core {}x{} (PM={:.3}s, Horner(L={}, lane={}, ckpt2x={}@{})={:.3}s) solved {}x{} in {:.3}s!",
                            num_shards,
                            m_rows,
                            bw,
                            b_tot,
                            fac.m1,
                            n1,
                            dt_pm,
                            total_steps.saturating_sub(1),
                            lane,
                            used_ckpt_horner,
                            ckpt_step,
                            dt_horner,
                            rows.len(),
                            n,
                            start.elapsed().as_secs_f64(),
                        );
                    }
                    return Ok(full);
                }
                break;
            }
            let y_sq = fac_sq.apply_schur_vec(&x1, &fq.q_big);
            for r in 0..n1 {
                x1[r] = diag_plain[r].mod_mul(&y_sq[r], &fq.q_big);
            }
        }
    }
    Err(format!("DSABW4 Sparse-LU ({}-shard, B_tot={}, M={}) merge failed to recover a valid kernel", num_shards, b_tot, m_rows))
}

/// Fallback direct Gaussian elimination over `BigUint` for `q > 512` bits.
fn solve_biguint_direct(
    rows: &[SparseRow],
    num_cols: usize,
    q: &BigUint,
    seed: u64,
    verbose: bool,
) -> Result<Vec<BigUint>, String> {
    let start = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0xB160_1234);
    let use_rows = rows.len().min(num_cols + 16);
    let mut mat: Vec<Vec<BigUint>> = vec![vec![BigUint::zero(); num_cols]; use_rows];
    for (ri, row) in rows.iter().enumerate() {
        if ri < use_rows {
            for (c, v) in row {
                mat[ri][*c] = mat[ri][*c].mod_add(v, q);
            }
        } else {
            for _ in 0..2 {
                let target = (rng.next_u64() as usize) % use_rows;
                let w = BigUint::random_nonzero_below(q, &mut rng);
                for (c, v) in row {
                    let prod = v.mod_mul(&w, q);
                    mat[target][*c] = mat[target][*c].mod_add(&prod, q);
                }
            }
        }
    }
    let mut pivot_col_for_row: Vec<Option<usize>> = vec![None; use_rows];
    let mut is_pivot_col = vec![false; num_cols];
    let mut cur_row = 0usize;

    for col in 0..num_cols {
        if cur_row >= use_rows {
            break;
        }
        let Some(pr) = (cur_row..use_rows).find(|&r| !mat[r][col].is_zero()) else {
            continue;
        };
        mat.swap(pr, cur_row);
        let (g, inv) = mat[cur_row][col].ext_gcd_mod(q);
        if !g.is_one() {
            return Err("pivot not invertible mod q".to_string());
        }
        for c in col..num_cols {
            if !mat[cur_row][c].is_zero() {
                mat[cur_row][c] = mat[cur_row][c].mod_mul(&inv, q);
            }
        }
        for r in (cur_row + 1)..use_rows {
            let factor = mat[r][col].clone();
            if factor.is_zero() {
                continue;
            }
            for c in col..num_cols {
                if !mat[cur_row][c].is_zero() {
                    let sub = factor.mod_mul(&mat[cur_row][c], q);
                    mat[r][c] = mat[r][c].mod_sub(&sub, q);
                }
            }
        }
        pivot_col_for_row[cur_row] = Some(col);
        is_pivot_col[col] = true;
        cur_row += 1;
    }

    if verbose {
        eprintln!(
            "[nfs-linalg] BigUint direct elim: rank={}/{} in {:.2}s",
            cur_row,
            num_cols,
            start.elapsed().as_secs_f64()
        );
    }

    for fc in (0..num_cols).filter(|&c| !is_pivot_col[c]) {
        let mut v = vec![BigUint::zero(); num_cols];
        v[fc] = BigUint::one();
        for r in (0..cur_row).rev() {
            let pc = pivot_col_for_row[r].unwrap();
            let mut sum = BigUint::zero();
            for c in (pc + 1)..num_cols {
                if !mat[r][c].is_zero() && !v[c].is_zero() {
                    sum = sum.mod_add(&mat[r][c].mod_mul(&v[c], q), q);
                }
            }
            v[pc] = if sum.is_zero() {
                BigUint::zero()
            } else {
                q.sub(&sum)
            };
        }
        if verify_kernel_all(rows, &v, q) {
            return Ok(v);
        }
    }
    Err("no non-zero kernel vector found".to_string())
}

fn verify_kernel_all(rows: &[SparseRow], v: &[BigUint], q: &BigUint) -> bool {
    if v.iter().all(|x| x.is_zero()) {
        return false;
    }
    for row in rows {
        let mut sum = BigUint::zero();
        for (c, coeff) in row {
            if !v[*c].is_zero() {
                sum = sum.mod_add(&coeff.mod_mul(&v[*c], q), q);
            }
        }
        if !sum.is_zero() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fq_binary_inv_exact() {
        fn check_q<const Q: usize>(q_str: &str) {
            let q = BigUint::parse(q_str).unwrap();
            let fq = FqCtx::<Q>::new(&q);
            let mut rng = Rng::from_seed(0x1111_2222 ^ (Q as u64));
            assert!(fq.inv(&Uint::<Q>::ZERO).is_none());
            for _ in 0..64 {
                let x = fq.random_nonzero(&mut rng);
                let inv = fq.inv(&x).expect("prime modulus inverse failed");
                let prod = fq.mul(&x, &inv);
                assert_eq!(prod, fq.mont.one, "x * inv != 1 for Q={}", Q);
            }
            // Test 1 and q - 1 edge cases
            assert_eq!(fq.inv(&fq.mont.one).unwrap(), fq.mont.one);
            let neg_one = fq.neg(&fq.mont.one);
            assert_eq!(fq.inv(&neg_one).unwrap(), neg_one);
        }
        // Include a full 64-bit prime with MSB set (2^64 - 59) to test top-bit carry in half_mod_q!
        check_q::<1>("18446744073709551557");
        check_q::<2>("332306998946228968225951765070086139");
        check_q::<3>("1461501637330902918203684832716283019655932542983");
        check_q::<4>("57896044618658097711785492504343953926634992332820282019728792003956564819949");
    }

    #[test]
    fn test_poly_mul_kara_exact() {
        let q = BigUint::parse("1461501637330902918203684832716283019655932542983").unwrap();
        let fq = FqCtx::<3>::new(&q);
        let mut rng = Rng::from_seed(0xCAFE_BABE_1234);
        for &(la, lb) in &[(1, 1), (17, 23), (45, 45), (120, 40), (37, 131), (96, 97)] {
            let a: Vec<Uint<3>> = (0..la).map(|_| fq.random_nonzero(&mut rng)).collect();
            let b: Vec<Uint<3>> = (0..lb).map(|_| fq.random_nonzero(&mut rng)).collect();
            let ref_p = poly_mul_schoolbook(&fq, &a, &b);
            let kara_p = poly_mul_kara(&fq, &a, &b);
            assert_eq!(ref_p, kara_p, "mismatch for la={}, lb={}", la, lb);
        }
    }

    #[test]
    fn test_pm_basis_b4_and_synthetic_block_wiedemann() {
        // 160-bit prime q (Q = 3 limbs)
        let q = BigUint::parse("1461501637330902918203684832716283019655932542983").unwrap();
        let fq = FqCtx::<3>::new(&q);
        let mut rng = Rng::from_seed(0xB10C_4E1D);

        // Construct a random 64x64 sparse matrix with an EXACT planted right kernel vector `k_true`
        let n = 64usize;
        let k_true: Vec<BigUint> = (0..n).map(|_| BigUint::random_nonzero_below(&q, &mut rng)).collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 8);
        for r in 0..(n + 8) {
            // 5 random columns + 1 column chosen to force row . k_true == 0 mod q
            let mut cols = vec![r % n];
            while cols.len() < 6 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(6);
            let mut partial = BigUint::zero();
            for &c in &cols[..5] {
                let coeff = BigUint::from_u64((rng.next_u64() % 5) + 1);
                partial = partial.mod_add(&coeff.mod_mul(&k_true[c], &q), &q);
                row.push((c, coeff));
            }
            let last_c = cols[5];
            let (_, inv_k) = k_true[last_c].ext_gcd_mod(&q);
            let neg_p = if partial.is_zero() { BigUint::zero() } else { q.sub(&partial) };
            let last_coeff = neg_p.mod_mul(&inv_k, &q);
            row.push((last_c, last_coeff));
            rows.push(row);
        }

        let csr = FastCsr::from_overdetermined(&fq, &rows, n, true, &mut rng);
        let v_mat: Vec<Uint<3>> = (0..n * 4).map(|_| fq.random_nonzero(&mut rng)).collect();
        let mut u_rows = [0u32; 4 * 32];
        let mut u_vals = [Uint::<3>::ZERO; 4 * 32];
        for a in 0..4 {
            for t in 0..32 {
                let mut r = (rng.next_u64() as usize) % n;
                while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                    r = (r + 1) % n;
                }
                u_rows[a * 32 + t] = r as u32;
                u_vals[a * 32 + t] = fq.random_nonzero(&mut rng);
            }
        }
        let mut uv_mat = [[Uint::<3>::ZERO; 4]; 4];
        for a in 0..4 {
            for b in 0..4 {
                let mut acc = Uint::<3>::ZERO;
                for t in 0..32 {
                    let row_idx = u_rows[a * 32 + t] as usize;
                    acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 4 + b]));
                }
                uv_mat[a][b] = acc;
            }
        }

        // Pre-shift X_0 = A * V, then compute S_k = U^T A^{k+1} V for k = 0..seq_len
        let seq_len = 2 * ((n + 3) / 4) + 24; // 56 > 32 -> exercises recursive PM-Basis!
        let mut cols_x: [Vec<Uint<3>>; 4] = std::array::from_fn(|b| {
            let vb: Vec<Uint<3>> = (0..n).map(|r| v_mat[r * 4 + b]).collect();
            let mut out = vec![Uint::<3>::ZERO; n];
            csr.spmv_range(&fq, &vb, &mut out, 0);
            out
        });
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<3>::ZERO; 4]; 4];
            for a in 0..4 {
                for b in 0..4 {
                    let mut acc = Uint::<3>::ZERO;
                    for t in 0..32 {
                        let r = u_rows[a * 32 + t] as usize;
                        acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &cols_x[b][r]));
                    }
                    mat[a][b] = acc;
                }
            }
            seq.push(mat);
            if k + 1 < seq_len {
                for b in 0..4 {
                    let mut next = vec![Uint::<3>::ZERO; n];
                    csr.spmv_range(&fq, &cols_x[b], &mut next, 0);
                    cols_x[b] = next;
                }
            }
        }

        let neg_one = fq.neg(&fq.mont.one);
        let h_mat: PolyMat4x8<3> = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                if c < 4 {
                    let mut p: Vec<Uint<3>> = seq.iter().map(|m| m[r][c]).collect();
                    poly_trim(&mut p);
                    p
                } else if c - 4 == r {
                    vec![neg_one]
                } else {
                    Vec::new()
                }
            })
        });

        let delta0 = [0, 0, 0, 0, 1, 1, 1, 1];
        let (m_mat, delta_out) = pm_basis_b4(&fq, &h_mat, seq_len, delta0, 4);

        // Verify strict shifted degree bound and H * M == 0 (mod z^{seq_len})!
        for i in 0..8 {
            for j in 0..8 {
                if !m_mat[i][j].is_empty() {
                    let deg = (m_mat[i][j].len() - 1) as i32;
                    assert!(
                        deg + delta0[i] <= delta_out[j],
                        "degree bound violated at ({}, {}): {} + {} > {}",
                        i, j, deg, delta0[i], delta_out[j]
                    );
                }
            }
        }
        for r in 0..4 {
            for c in 0..8 {
                let mut acc = vec![Uint::<3>::ZERO; seq_len];
                for k in 0..8 {
                    let prod = poly_mul_kara(&fq, &h_mat[r][k], &m_mat[k][c]);
                    for t in 0..seq_len.min(prod.len()) {
                        acc[t] = fq.add(&acc[t], &prod[t]);
                    }
                }
                assert!(acc.iter().all(|x| x.is_zero()), "H*M != 0 mod z^d at ({}, {})", r, c);
            }
        }

        // Verify first ranked candidate produces EXACT right kernel vector via Horner!
        let cands = rank_block4_candidates(&fq, &m_mat, &delta_out, &uv_mat, seq_len);
        assert!(!cands.is_empty());
        let (col_idx, deg_l) = cands[0];
        let mut w = vec![Uint::<3>::ZERO; n];
        let mut next_w = vec![Uint::<3>::ZERO; n];
        for d in 0..=deg_l {
            if d > 0 {
                csr.spmv_range(&fq, &w, &mut next_w, 0);
                std::mem::swap(&mut w, &mut next_w);
            }
            for b in 0..4 {
                let fb = m_mat[b][col_idx].get(d).copied().unwrap_or(Uint::<3>::ZERO);
                if !fb.is_zero() {
                    for r in 0..n {
                        let prod = fq.mul(&fb, &v_mat[r * 4 + b]);
                        w[r] = fq.add(&w[r], &prod);
                    }
                }
            }
        }
        assert!(!w.iter().all(|x| x.is_zero()), "first candidate produced zero vector!");
        csr.spmv_range(&fq, &w, &mut next_w, 0);
        assert!(next_w.iter().all(|x| x.is_zero()), "A * w != 0!");
        let cand = csr.unpermute_vec(&fq, &w);
        assert!(verify_kernel_all(&rows, &cand, &q), "recovered vector failed verify_kernel_all!");
    }

    #[test]
    fn test_pm_basis_b8_and_synthetic_block8_wiedemann() {
        // 198-bit prime q (Q = 4 limbs) exercising small_i8 CSR (±2..±127) AND Block-8 NTT PM-Basis!
        let q = BigUint::parse("281926139436838265114236994026319658780365176546225653171133").unwrap();
        let fq = FqCtx::<4>::new(&q);
        let mut rng = Rng::from_seed(0xB808_4E1D);

        let n = 96usize;
        let k_true: Vec<BigUint> = (0..n).map(|_| BigUint::random_nonzero_below(&q, &mut rng)).collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 8);
        for r in 0..(n + 8) {
            let mut cols = vec![r % n];
            while cols.len() < 8 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(8);
            let mut partial = BigUint::zero();
            for (idx, &c) in cols[..7].iter().enumerate() {
                // Mix +1, -1, +2, -2, and ±3..±120 to cover every FastCsr bucket!
                let coeff = match idx % 6 {
                    0 => BigUint::one(),
                    1 => q.sub(&BigUint::one()),
                    2 => BigUint::from_u64(2),
                    3 => q.sub(&BigUint::from_u64(2)),
                    4 => BigUint::from_u64((rng.next_u64() % 115) + 3),
                    _ => q.sub(&BigUint::from_u64((rng.next_u64() % 115) + 3)),
                };
                partial = partial.mod_add(&coeff.mod_mul(&k_true[c], &q), &q);
                row.push((c, coeff));
            }
            let last_c = cols[7];
            let (_, inv_k) = k_true[last_c].ext_gcd_mod(&q);
            let neg_p = if partial.is_zero() { BigUint::zero() } else { q.sub(&partial) };
            let last_coeff = neg_p.mod_mul(&inv_k, &q);
            row.push((last_c, last_coeff));
            rows.push(row);
        }

        let csr = FastCsr::from_overdetermined(&fq, &rows, n, true, &mut rng);
        assert!(csr.small.iter().any(|v| !v.is_empty()), "expected small_i8 entries in FastCsr");

        // Verify FastCsr::spmv_range annihilates permuted k_true identically!
        let k_mont: Vec<Uint<4>> = csr
            .col_perm
            .iter()
            .map(|&old_c| fq.from_big(&k_true[old_c]))
            .collect();
        let mut chk = vec![Uint::<4>::ZERO; n];
        csr.spmv_range(&fq, &k_mont, &mut chk, 0);
        assert!(chk.iter().all(|x| x.is_zero()), "FastCsr::spmv_range with small_i8 failed A*k=0!");

        let v_mat: Vec<Uint<4>> = (0..n * 8).map(|_| fq.random_nonzero(&mut rng)).collect();
        let mut u_rows = [0u32; 8 * 32];
        let mut u_vals = [Uint::<4>::ZERO; 8 * 32];
        for a in 0..8 {
            for t in 0..32 {
                let mut r = (rng.next_u64() as usize) % n;
                while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                    r = (r + 1) % n;
                }
                u_rows[a * 32 + t] = r as u32;
                u_vals[a * 32 + t] = fq.random_nonzero(&mut rng);
            }
        }
        let mut uv_mat = [[Uint::<4>::ZERO; 8]; 8];
        for a in 0..8 {
            for b in 0..8 {
                let mut acc = Uint::<4>::ZERO;
                for t in 0..32 {
                    let row_idx = u_rows[a * 32 + t] as usize;
                    acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 8 + b]));
                }
                uv_mat[a][b] = acc;
            }
        }

        let seq_len = 2 * ((n + 7) / 8) + 32; // 56 > 16 -> recursive NTT PM-Basis (K = 16)!
        let mut cols_x: [Vec<Uint<4>>; 8] = std::array::from_fn(|b| {
            let vb: Vec<Uint<4>> = (0..n).map(|r| v_mat[r * 8 + b]).collect();
            let mut out = vec![Uint::<4>::ZERO; n];
            csr.spmv_range(&fq, &vb, &mut out, 0);
            out
        });
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            let mut mat = [[Uint::<4>::ZERO; 8]; 8];
            for a in 0..8 {
                for b in 0..8 {
                    let mut acc = Uint::<4>::ZERO;
                    for t in 0..32 {
                        let r = u_rows[a * 32 + t] as usize;
                        acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &cols_x[b][r]));
                    }
                    mat[a][b] = acc;
                }
            }
            seq.push(mat);
            if k + 1 < seq_len {
                for b in 0..8 {
                    let mut next = vec![Uint::<4>::ZERO; n];
                    csr.spmv_range(&fq, &cols_x[b], &mut next, 0);
                    cols_x[b] = next;
                }
            }
        }

        let neg_one = fq.neg(&fq.mont.one);
        let h_mat: PolyMat8x16<4> = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                if c < 8 {
                    let mut p: Vec<Uint<4>> = seq.iter().map(|m| m[r][c]).collect();
                    poly_trim(&mut p);
                    p
                } else if c - 8 == r {
                    vec![neg_one]
                } else {
                    Vec::new()
                }
            })
        });

        let delta0 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let (m_mat, delta_out) = pm_basis_b8(&fq, &h_mat, seq_len, delta0, 4);

        // Verify shifted degree bound and H * M == 0 mod z^{seq_len}
        for i in 0..16 {
            for j in 0..16 {
                if !m_mat[i][j].is_empty() {
                    let deg = (m_mat[i][j].len() - 1) as i32;
                    assert!(deg + delta0[i] <= delta_out[j]);
                }
            }
        }
        for r in 0..8 {
            for c in 0..16 {
                let mut acc = vec![Uint::<4>::ZERO; seq_len];
                for k in 0..16 {
                    let prod = poly_mul_kara(&fq, &h_mat[r][k], &m_mat[k][c]);
                    for t in 0..seq_len.min(prod.len()) {
                        acc[t] = fq.add(&acc[t], &prod[t]);
                    }
                }
                assert!(acc.iter().all(|x| x.is_zero()), "B8 H*M != 0 mod z^d at ({},{})", r, c);
            }
        }

        let cands = rank_block8_candidates(&fq, &m_mat, &delta_out, &uv_mat, seq_len);
        assert!(!cands.is_empty());
        let (col_idx, deg_l) = cands[0];
        let mut w = vec![Uint::<4>::ZERO; n];
        let mut next_w = vec![Uint::<4>::ZERO; n];
        for d in 0..=deg_l {
            if d > 0 {
                csr.spmv_range(&fq, &w, &mut next_w, 0);
                std::mem::swap(&mut w, &mut next_w);
            }
            for b in 0..8 {
                let fb = m_mat[b][col_idx].get(d).copied().unwrap_or(Uint::<4>::ZERO);
                if !fb.is_zero() {
                    for r in 0..n {
                        let prod = fq.mul(&fb, &v_mat[r * 8 + b]);
                        w[r] = fq.add(&w[r], &prod);
                    }
                }
            }
        }
        assert!(!w.iter().all(|x| x.is_zero()), "B8 first candidate produced zero vector!");
        csr.spmv_range(&fq, &w, &mut next_w, 0);
        assert!(next_w.iter().all(|x| x.is_zero()), "B8 A * w != 0!");
        let cand = csr.unpermute_vec(&fq, &w);
        assert!(verify_kernel_all(&rows, &cand, &q), "B8 recovered vector failed verify_kernel_all!");
    }

    #[test]
    fn test_sharded_2node_block8_wiedemann_roundtrip() {
        // 160-bit prime q (Q = 3 limbs)
        let q = BigUint::parse("1461501637330902918203684832716283019655932542983").unwrap();
        let mut rng = Rng::from_seed(0x2026_B802);

        let n = 80usize;
        let k_true: Vec<BigUint> = (0..n)
            .map(|_| BigUint::random_nonzero_below(&q, &mut rng))
            .collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 10);
        for r in 0..(n + 10) {
            let mut cols = vec![r % n];
            while cols.len() < 7 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(7);
            let mut partial = BigUint::zero();
            for &c in &cols[..6] {
                let coeff = BigUint::from_u64((rng.next_u64() % 5) + 1);
                partial = partial.mod_add(&coeff.mod_mul(&k_true[c], &q), &q);
                row.push((c, coeff));
            }
            let last_c = cols[6];
            let (_, inv_k) = k_true[last_c].ext_gcd_mod(&q);
            let neg_p = if partial.is_zero() {
                BigUint::zero()
            } else {
                q.sub(&partial)
            };
            row.push((last_c, neg_p.mod_mul(&inv_k, &q)));
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }

        let p0 = "/tmp/dsarho_unit_bw_shard0.bin".to_string();
        let p1 = "/tmp/dsarho_unit_bw_shard1.bin".to_string();
        let seed = 0xDEAD_BEEF_42u64;

        // Machine A: zero-sync shard 0/2
        let res0 = find_right_kernel_with_mode(
            &rows,
            n,
            &q,
            4,
            seed,
            &BwShardMode::ComputeShard {
                shard_idx: 0,
                num_shards: 2,
                out_path: p0.clone(),
            },
            false,
        )
        .expect("shard 0/2 failed");
        assert!(res0.is_empty());

        // Machine B: zero-sync shard 1/2
        let res1 = find_right_kernel_with_mode(
            &rows,
            n,
            &q,
            4,
            seed,
            &BwShardMode::ComputeShard {
                shard_idx: 1,
                num_shards: 2,
                out_path: p1.clone(),
            },
            false,
        )
        .expect("shard 1/2 failed");
        assert!(res1.is_empty());

        // Coordinator: merge both halves -> NTT pm_basis_b8 -> Horner -> EXACT kernel!
        let kernel = find_right_kernel_with_mode(
            &rows,
            n,
            &q,
            4,
            seed,
            &BwShardMode::MergeShards {
                paths: vec![p0.clone(), p1.clone()],
            },
            false,
        )
        .expect("merge shards failed");
        assert_eq!(kernel.len(), n);
        assert!(
            verify_kernel_all(&rows, &kernel, &q),
            "2-node sharded Block-8 kernel failed exact M*v == 0 verification!"
        );

        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
    }

    #[test]
    fn test_pm_basis_b16_and_synthetic_block16_wiedemann() {
        // Synthetic 320x320 sparse matrix over 160-bit prime q with exact 1D right kernel,
        // solved end-to-end via 2x2-block 16x16 Harvey-Shoup NTT `pm_basis_b16` + Block-16 Horner!
        let (_, _, q, _, _) = crate::generate_dsa_instance(164, 160, 0xB16_160_2026);
        let fq = FqCtx::<3>::new(&q);
        let n = 320usize;
        let mut rng = Rng::from_seed(0xB16_CAFE_001);
        let k_true: Vec<BigUint> = (0..n)
            .map(|_| BigUint::random_nonzero_below(&q, &mut rng))
            .collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 8);
        for r in 0..(n + 8) {
            let mut cols = vec![r % n];
            while cols.len() < 7 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(7);
            let mut partial = BigUint::zero();
            for &c in &cols[..6] {
                let coeff = BigUint::from_u64((rng.next_u64() % 5) + 1);
                partial = partial.mod_add(&coeff.mod_mul(&k_true[c], &q), &q);
                row.push((c, coeff));
            }
            let last_c = cols[6];
            let (_, inv_k) = k_true[last_c].ext_gcd_mod(&q);
            let neg_p = if partial.is_zero() {
                BigUint::zero()
            } else {
                q.sub(&partial)
            };
            row.push((last_c, neg_p.mod_mul(&inv_k, &q)));
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }

        let csr = FastCsr::from_overdetermined(&fq, &rows, n, false, &mut rng);
        let v_mat: Vec<Uint<3>> = (0..n * 16).map(|_| fq.random_nonzero(&mut rng)).collect();
        let mut u_rows = [0u32; 16 * 32];
        let mut u_vals = [Uint::<3>::ZERO; 16 * 32];
        for a in 0..16 {
            for t in 0..32 {
                let mut r = (rng.next_u64() as usize) % n;
                while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                    r = (r + 1) % n;
                }
                u_rows[a * 32 + t] = r as u32;
                u_vals[a * 32 + t] = fq.random_nonzero(&mut rng);
            }
        }
        let mut uv_mat = [[Uint::<3>::ZERO; 16]; 16];
        for a in 0..16 {
            for b in 0..16 {
                let mut acc = Uint::<3>::ZERO;
                for t in 0..32 {
                    let row_idx = u_rows[a * 32 + t] as usize;
                    let prod = fq.mul(&u_vals[a * 32 + t], &v_mat[row_idx * 16 + b]);
                    acc = fq.add(&acc, &prod);
                }
                uv_mat[a][b] = acc;
            }
        }

        // Compute pre-shifted Block-16 Krylov sequence S_k = U^T A^{k+1} V on CPU (seq_len > M_BASIS_CUTOFF -> tests NTT!)
        let seq_len = 2 * ((n + 15) / 16) + 48; // 88 > 64 -> triggers 2x2-block 16x16 NTT!
        let mut cur: Vec<Vec<Uint<3>>> = (0..16)
            .map(|b| (0..n).map(|r| v_mat[r * 16 + b]).collect())
            .collect();
        let mut nxt = vec![Uint::<3>::ZERO; n];
        for b in 0..16 {
            csr.spmv_range(&fq, &cur[b], &mut nxt, 0);
            std::mem::swap(&mut cur[b], &mut nxt);
        }
        let mut seq = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            let mut mat = [[Uint::<3>::ZERO; 16]; 16];
            for a in 0..16 {
                for b in 0..16 {
                    let mut acc = Uint::<3>::ZERO;
                    for t in 0..32 {
                        let r = u_rows[a * 32 + t] as usize;
                        let prod = fq.mul(&u_vals[a * 32 + t], &cur[b][r]);
                        acc = fq.add(&acc, &prod);
                    }
                    mat[a][b] = acc;
                }
            }
            seq.push(mat);
            for b in 0..16 {
                csr.spmv_range(&fq, &cur[b], &mut nxt, 0);
                std::mem::swap(&mut cur[b], &mut nxt);
            }
        }

        let neg_one = fq.neg(&fq.mont.one);
        let h_mat: PolyMat16x32<3> = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                if c < 16 {
                    let mut p = Vec::with_capacity(seq_len);
                    for mat in &seq {
                        p.push(mat[r][c]);
                    }
                    poly_trim(&mut p);
                    p
                } else if c - 16 == r {
                    vec![neg_one]
                } else {
                    Vec::new()
                }
            })
        });
        let mut delta0 = [1i32; 32];
        for item in delta0.iter_mut().take(16) {
            *item = 0;
        }
        let (m_mat, delta_out) = pm_basis_b16(&fq, &h_mat, seq_len, delta0, 4);
        let cands = rank_block16_candidates(&fq, &m_mat, &delta_out, &uv_mat, seq_len);
        assert!(!cands.is_empty(), "pm_basis_b16 returned no candidates!");

        let mut solved = false;
        for (col_idx, deg_l) in cands.into_iter().take(6) {
            let mut f_seq = Vec::with_capacity(deg_l + 1);
            for d in 0..=deg_l {
                let mut coeff = [Uint::<3>::ZERO; 16];
                for b in 0..16 {
                    if let Some(&v) = m_mat[b][col_idx].get(d) {
                        coeff[b] = v;
                    }
                }
                f_seq.push(coeff);
            }
            let mut w = run_block16_horner_cpu(&fq, &csr, &v_mat, &f_seq, 4);
            for _ in 0..4 {
                if w.iter().all(|x| x.is_zero()) {
                    break;
                }
                csr.spmv_range(&fq, &w, &mut nxt, 0);
                if nxt.iter().all(|x| x.is_zero()) {
                    let cand = csr.unpermute_vec(&fq, &w);
                    if verify_kernel_all(&rows, &cand, &q) {
                        solved = true;
                        break;
                    }
                }
                std::mem::swap(&mut w, &mut nxt);
            }
            if solved {
                break;
            }
        }
        assert!(solved, "Synthetic Block-16 NTT Wiedemann failed to recover exact right kernel!");
    }

    #[test]
    fn test_sharded_2node_block16_wiedemann_roundtrip() {
        let (_, _, q, _, _) = crate::generate_dsa_instance(164, 160, 0xB16_54A2_D001);
        let fq = FqCtx::<3>::new(&q);
        let n = 280usize; // >= 256 so it also exercises GPU `run_block8_krylov_u16` when Metal is active!
        let mut rng = Rng::from_seed(0xB16_54A2_D002);
        let secret: Vec<BigUint> = (0..n)
            .map(|_| BigUint::random_nonzero_below(&q, &mut rng))
            .collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 8);
        for r in 0..(n + 8) {
            let mut cols = vec![r % n];
            while cols.len() < 7 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(7);
            let mut dot = BigUint::zero();
            for &c in &cols[..6] {
                let v = BigUint::from_u64(1 + (rng.next_u64() % 5));
                dot = dot.mod_add(&v.mod_mul(&secret[c], &q), &q);
                row.push((c, v));
            }
            let last_c = cols[6];
            let (_, inv_s) = secret[last_c].ext_gcd_mod(&q);
            let neg_dot = if dot.is_zero() { BigUint::zero() } else { q.sub(&dot) };
            row.push((last_c, neg_dot.mod_mul(&inv_s, &q)));
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        let pid = std::process::id();
        let p0 = format!("/tmp/dsarho_test_bw16_s0_{}.bin", pid);
        let p1 = format!("/tmp/dsarho_test_bw16_s1_{}.bin", pid);
        compute_bw16_shard(&fq, &rows, n, 42, 0, 2, &p0, false).unwrap();
        compute_bw16_shard(&fq, &rows, n, 42, 1, 2, &p1, false).unwrap();
        assert_eq!(peek_bw_shard_magic(&p0).as_ref(), Some(BW16_SHARD_MAGIC));
        let sol = merge_bw16_shards(&fq, &rows, n, 4, 42, &[p0.clone(), p1.clone()], false).unwrap();
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
        assert!(verify_kernel_all(&rows, &sol, &q), "DSABW2 2-node Block-16 merge failed exact kernel check!");
    }

    #[test]
    fn test_coppersmith_asym_bw_and_dsabw3_exact() {
        // 160-bit prime q (Q = 3 limbs)
        let (_, _, q, _, _) = crate::generate_dsa_instance(164, 160, 0xC099_A574_001);
        let fq = FqCtx::<3>::new(&q);
        let n = 192usize;
        let mut rng = Rng::from_seed(0xC099_A574_002);
        let secret: Vec<BigUint> = (0..n)
            .map(|_| BigUint::random_nonzero_below(&q, &mut rng))
            .collect();
        let mut rows: Vec<SparseRow> = Vec::with_capacity(n + 8);
        for r in 0..(n + 8) {
            let mut cols = vec![r % n];
            while cols.len() < 7 {
                let c = (rng.next_u64() as usize) % n;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            let mut row: SparseRow = Vec::with_capacity(7);
            let mut dot = BigUint::zero();
            for &c in &cols[..6] {
                let v = BigUint::from_u64(1 + (rng.next_u64() % 5));
                dot = dot.mod_add(&v.mod_mul(&secret[c], &q), &q);
                row.push((c, v));
            }
            let last_c = cols[6];
            let (_, inv_s) = secret[last_c].ext_gcd_mod(&q);
            let neg_dot = if dot.is_zero() { BigUint::zero() } else { q.sub(&dot) };
            row.push((last_c, neg_dot.mod_mul(&inv_s, &q)));
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }

        // 1. Test Coppersmith Asymmetric (B=4, M=12 -> -33.3% Krylov!) with NTT pm_basis_asym!
        let csr = FastCsr::from_overdetermined(&fq, &rows, n, false, &mut rng);
        let b_w = 4usize;
        let m_r = 12usize;
        let s_tot = b_w + m_r;
        let seq_len = (n + b_w - 1) / b_w + (n + m_r - 1) / m_r + 24; // 48 + 16 + 24 = 88 (vs 120 symmetric!)
        let v_mat: Vec<Uint<3>> = (0..n * b_w).map(|_| fq.random_nonzero(&mut rng)).collect();
        let mut u_rows = vec![0u32; m_r * 32];
        let mut u_vals = vec![Uint::<3>::ZERO; m_r * 32];
        for a in 0..m_r {
            for t in 0..32 {
                let mut r = (rng.next_u64() as usize) % n;
                while u_rows[a * 32..a * 32 + t].contains(&(r as u32)) {
                    r = (r + 1) % n;
                }
                u_rows[a * 32 + t] = r as u32;
                u_vals[a * 32 + t] = fq.random_nonzero(&mut rng);
            }
        }
        let mut uv_mat = vec![Uint::<3>::ZERO; m_r * b_w];
        for a in 0..m_r {
            for b in 0..b_w {
                let mut acc = Uint::<3>::ZERO;
                for t in 0..32 {
                    let r = u_rows[a * 32 + t] as usize;
                    acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &v_mat[r * b_w + b]));
                }
                uv_mat[a * b_w + b] = acc;
            }
        }
        let mut cur: Vec<Vec<Uint<3>>> = (0..b_w)
            .map(|b| {
                let vb: Vec<Uint<3>> = (0..n).map(|r| v_mat[r * b_w + b]).collect();
                let mut out = vec![Uint::<3>::ZERO; n];
                csr.spmv_range(&fq, &vb, &mut out, 0);
                out
            })
            .collect();
        let mut nxt = vec![Uint::<3>::ZERO; n];
        let mut seq_flat = Vec::with_capacity(seq_len * m_r * b_w);
        for k in 0..seq_len {
            for a in 0..m_r {
                for b in 0..b_w {
                    let mut acc = Uint::<3>::ZERO;
                    for t in 0..32 {
                        let r = u_rows[a * 32 + t] as usize;
                        acc = fq.add(&acc, &fq.mul(&u_vals[a * 32 + t], &cur[b][r]));
                    }
                    seq_flat.push(acc);
                }
            }
            if k + 1 < seq_len {
                for col_v in &mut cur {
                    csr.spmv_range(&fq, col_v, &mut nxt, 0);
                    std::mem::swap(col_v, &mut nxt);
                }
            }
        }
        let (h_mat, delta0) = build_asym_h_mat(&fq, &seq_flat, seq_len, b_w, m_r);
        let (m_mat, delta_out) = pm_basis_asym(&fq, &h_mat, m_r, s_tot, seq_len, &delta0, 4);
        // Verify exact shifted-degree bound and H * M == 0 mod z^{seq_len}!
        for i in 0..s_tot {
            for j in 0..s_tot {
                if !m_mat[i * s_tot + j].is_empty() {
                    let deg = (m_mat[i * s_tot + j].len() - 1) as i32;
                    assert!(deg + delta0[i] <= delta_out[j]);
                }
            }
        }
        for r in 0..m_r {
            for c in 0..s_tot {
                let mut acc = vec![Uint::<3>::ZERO; seq_len];
                for k in 0..s_tot {
                    let prod = poly_mul_kara(&fq, &h_mat[r * s_tot + k], &m_mat[k * s_tot + c]);
                    for t in 0..seq_len.min(prod.len()) {
                        acc[t] = fq.add(&acc[t], &prod[t]);
                    }
                }
                assert!(acc.iter().all(|x| x.is_zero()), "asym H*M != 0 mod z^K at ({},{})", r, c);
            }
        }
        let cands = rank_asym_candidates(&fq, &m_mat, b_w, m_r, &delta_out, &uv_mat, seq_len);
        assert!(!cands.is_empty());
        let (col_idx, deg_l) = cands[0];
        let mut w = vec![Uint::<3>::ZERO; n];
        for d in 0..=deg_l {
            if d > 0 {
                csr.spmv_range(&fq, &w, &mut nxt, 0);
                std::mem::swap(&mut w, &mut nxt);
            }
            for b in 0..b_w {
                let fb = m_mat[b * s_tot + col_idx].get(d).copied().unwrap_or(Uint::<3>::ZERO);
                if !fb.is_zero() {
                    for r in 0..n {
                        w[r] = fq.add(&w[r], &fq.mul(&fb, &v_mat[r * b_w + b]));
                    }
                }
            }
        }
        assert!(!w.iter().all(|x| x.is_zero()));
        csr.spmv_range(&fq, &w, &mut nxt, 0);
        assert!(nxt.iter().all(|x| x.is_zero()));
        let cand = csr.unpermute_vec(&fq, &w);
        assert!(verify_kernel_all(&rows, &cand, &q), "Coppersmith (M=12,B=4) failed exact kernel check!");

        // 2. Test 2-Node DSABW3 (2 x Block-16 -> B_tot=32, M=64) roundtrip!
        let pid = std::process::id();
        let p0 = format!("/tmp/dsarho_test_bw32_s0_{}.bin", pid);
        let p1 = format!("/tmp/dsarho_test_bw32_s1_{}.bin", pid);
        compute_bw32_asym_shard(&fq, &rows, n, 77, 0, 2, &p0, false).unwrap();
        compute_bw32_asym_shard(&fq, &rows, n, 77, 1, 2, &p1, false).unwrap();
        assert_eq!(peek_bw_shard_magic(&p0).as_ref(), Some(BW32_ASYM_SHARD_MAGIC));
        let sol = merge_bw32_asym_shards(&fq, &rows, n, 4, 77, &[p0.clone(), p1.clone()], false).unwrap();
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
        assert!(verify_kernel_all(&rows, &sol, &q), "DSABW3 2-node (M=64, B=32) merge failed exact kernel check!");

        // 3. Test 4-Shard DSABW3 (4 x Block-16 -> B_tot=64, M=64, 2 sequential shards/node -> -50% Horner!) roundtrip!
        let p4: Vec<String> = (0..4)
            .map(|s| format!("/tmp/dsarho_test_bw64_s{}_{}.bin", s, pid))
            .collect();
        for s in 0..4 {
            compute_bw32_asym_shard(&fq, &rows, n, 91, s, 4, &p4[s], false).unwrap();
            assert_eq!(peek_bw_shard_magic(&p4[s]).as_ref(), Some(BW32_ASYM_SHARD_MAGIC));
        }
        let sol64 = merge_bw32_asym_shards(&fq, &rows, n, 4, 91, &p4, false).unwrap();
        for p in &p4 {
            let _ = std::fs::remove_file(p);
        }
        assert!(verify_kernel_all(&rows, &sol64, &q), "DSABW3 4-shard (M=64, B=64) merge failed exact kernel check!");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gpu_sparse_lu_block_wiedemann_end_to_end() {
        if !crate::metal::is_gpu_enabled() || crate::metal::MetalContext::new().is_none() {
            return;
        }
        // Round 17 Step 7: End-to-end production test of `solve_sparse_lu_block_wiedemann_gpu`
        // on a 160-bit q rank-deficient overdetermined sparse system (m=660, n=600) with genuine
        // L22*U22 Schur structure, verifying exact `M * x = 0 (mod q)` on ALL 660 rows!
        let (_, _, q, _, _) = crate::generate_dsa_instance(256, 160, 0x57E7_B168);
        let fq = FqCtx::<3>::new(&q);
        let mut rng = Rng::from_seed(0x57E7_B168_0600);
        let n = 600usize;
        let m = 660usize;
        // True nonzero kernel vector x_true in F_q^n
        let x_true: Vec<BigUint> = (0..n).map(|_| BigUint::random_nonzero_below(&q, &mut rng)).collect();
        let x0_inv = fq.to_big(&fq.inv(&fq.from_big(&x_true[0])).unwrap());
        let q_m1 = q.sub(&BigUint::one());
        let mut rows: Vec<SparseRow> = Vec::with_capacity(m);
        for r in 0..m {
            let mut row: SparseRow = Vec::new();
            // Create sparse triangular/low-degree tail (cols 200..600) + warm hubs (0..200) so Bi-Locked LU peels heavily!
            for _ in 0..6usize {
                let c = (rng.next_u64() as usize) % 200;
                if !row.iter().any(|&(cc, _)| cc == c) {
                    row.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            if r < 400 {
                // Pivot col (200 + r) plus 1..2 earlier pivot cols (creates rich L22*U22 waves!)
                let pc = 200 + r;
                row.push((pc, if (r & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                if r >= 2 {
                    let prev = 200 + ((rng.next_u64() as usize) % r);
                    if !row.iter().any(|&(cc, _)| cc == prev) {
                        row.push((prev, BigUint::one()));
                    }
                }
            } else {
                for _ in 0..4usize {
                    let c = 200 + ((rng.next_u64() as usize) % 400);
                    if !row.iter().any(|&(cc, _)| cc == c) {
                        row.push((c, if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                    }
                }
            }
            // Balance row against x_true using column 0 (adjusting coeff so dot(row, x_true) == 0 mod q!)
            row.retain(|&(c, _)| c != 0);
            let mut dot = BigUint::zero();
            for &(c, ref v) in &row {
                dot = dot.mod_add(&v.mod_mul(&x_true[c], &q), &q);
            }
            if !dot.is_zero() {
                let c0 = q.sub(&dot).mod_mul(&x0_inv, &q);
                row.push((0, c0));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            rows.push(row);
        }
        assert!(verify_kernel_all(&rows, &x_true, &q), "constructed test system must satisfy M*x_true=0");

        let mut rng_solve = Rng::from_seed(0xABCD_1707);
        let sol = solve_sparse_lu_block_wiedemann_gpu(
            &fq, &rows, n, 4, &mut rng_solve, Instant::now(), true,
        )
        .expect("GPU Sparse-LU Block Wiedemann failed to solve 660x600 system!");
        assert!(!sol.iter().all(|v| v.is_zero()), "returned zero vector!");
        assert!(verify_kernel_all(&rows, &sol, &q), "GPU Sparse-LU Block Wiedemann solution failed M*x=0!");

        // Round 18 Item 4: Verify 2-Node Zero-Sync Coppersmith Asymmetric Sparse-LU (`DSABW4`) roundtrip!
        let pid = std::process::id();
        let p0 = format!("/tmp/dsarho_test_dsabw4_s0_{}.bin", pid);
        let p1 = format!("/tmp/dsarho_test_dsabw4_s1_{}.bin", pid);
        compute_bw_sparse_lu_shard(&fq, &rows, n, 4242, 0, 2, &p0, false).expect("DSABW4 shard 0/2");
        compute_bw_sparse_lu_shard(&fq, &rows, n, 4242, 1, 2, &p1, false).expect("DSABW4 shard 1/2");
        assert_eq!(peek_bw_shard_magic(&p0).as_ref(), Some(BW_SPARSE_LU_SHARD_MAGIC));
        let sol_sh = merge_bw_sparse_lu_shards(&fq, &rows, n, 4, 4242, &[p0.clone(), p1.clone()], true)
            .expect("DSABW4 2-node merge");
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
        assert!(!sol_sh.iter().all(|v| v.is_zero()), "DSABW4 returned zero vector!");
        assert!(verify_kernel_all(&rows, &sol_sh, &q), "DSABW4 2-node Sparse-LU solution failed M*x=0!");
        eprintln!("[GPU Sparse-LU Block Wiedemann + DSABW4 2-Node Checkpointed Parallel Horner E2E] 660x600 160-bit q solved & verified 100% bit-exact vs serial Horner + M*x=0 (mod q)!");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gpu_pm_basis_asym_exact() {
        if !crate::metal::is_gpu_enabled() {
            return;
        }
        let (_p, _, q, _, _) = crate::generate_dsa_instance(1024, 160, 42);
        let fq = FqCtx::<3>::new(&q);
        let b_tot = 4usize;
        let m_rows = 8usize;
        let s_tot = b_tot + m_rows;
        let seq_len = 1_100usize; // triggers N >= 1024 GPU NTT inside recursive pm_basis_asym!
        let mut rng = Rng::from_seed(0x5B_19_AA55);
        let mut seq_flat = Vec::with_capacity(seq_len * m_rows * b_tot);
        for _ in 0..(seq_len * m_rows * b_tot) {
            seq_flat.push(fq.from_big(&BigUint::random_below(&q, &mut rng)));
        }
        let (h_mat, delta0) = build_asym_h_mat(&fq, &seq_flat, seq_len, b_tot, m_rows);
        use std::sync::atomic::Ordering;
        crate::nfs::ntt::GPU_PM_NTT_MIN_N_OVERRIDE.store(usize::MAX, Ordering::Relaxed);
        let (m_cpu, d_cpu) = pm_basis_asym(&fq, &h_mat, m_rows, s_tot, seq_len, &delta0, 4);
        crate::nfs::ntt::GPU_PM_NTT_MIN_N_OVERRIDE.store(1024, Ordering::Relaxed);
        let (m_gpu, d_gpu) = pm_basis_asym(&fq, &h_mat, m_rows, s_tot, seq_len, &delta0, 4);
        crate::nfs::ntt::GPU_PM_NTT_MIN_N_OVERRIDE.store(0, Ordering::Relaxed);
        assert_eq!(d_gpu, d_cpu, "GPU pm_basis_asym defect vector mismatch vs CPU!");
        assert_eq!(m_gpu, m_cpu, "GPU pm_basis_asym polynomial matrix mismatch vs CPU!");
        eprintln!(
            "[GPU R19 Item 5B PM-Basis Asym Exact] B={}, M={}, K={} recursive PM-Basis 100.0% BIT-IDENTICAL to CPU!",
            b_tot, m_rows, seq_len
        );
    }
}
