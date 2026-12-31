//! End-to-End Barbulescu-Pierrot **Multiple Number Field Sieve `MNFS-JL(d_f, d_g; V)`** Engine!
//!
//! Full 6-stage solver using ONE shared small-coeff algebraic field `f(x)` (`deg = d_f`) PLUS
//! `V` (`2 <= V <= d_g + 1`) linearly independent, root-sieved, irreducible degree-`d_g` fields
//! `g_0(x), ..., g_{V-1}(x)` all sharing the exact same root `r mod p`:
//!   `f(r) ≡ g_0(r) ≡ g_1(r) ≡ ... ≡ g_{V-1}(r) ≡ 0 (mod p)`.
//!
//! Features:
//! - Barbulescu-Pierrot constant-total-FB sizing (`B_k = B_1 / V`, shared `LP`) so total matrix columns
//!   stay flat while special-q norms start `V`x smaller and smoothness probability jumps across `V` fields!
//! - Supports BOTH:
//!   1. Default `--mnfs`: `V` Metal GPU dual-poly engines sharing cached `MTLBinaryArchive` PSOs (~2 ms init!)
//!   2. `--mnfs --s1-bern`: Single-Side `f`-Only Metal GPU sieve + ONE Shared-Tree 2-Stage Bernstein
//!      filter (`+0.0 MB` extra tree RAM across all `V` fields!) with cross-field relation harvesting!
//! - Exact `(1 + V)` unit-rank Schirokauer maps (`SM_f` + per-field `SM_{g_k}`) and exact per-field
//!   non-monic denominator ideals `IdealKey::MnfsSide(k, ALG_J0_PRIME, 0)` (`log(J_{g_k} / J_f)`).
//! - Shared Cavallar SGE + Metal GPU Block Wiedemann (`--bw-shard`/`--bw-merge` compatible) + `V`-field
//!   Stage-6 LLL `sqrt(p)` initial splitting & multi-field recursive descent with exact `g^x ≡ y (mod p)` check!

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::bigint::BigUint;
use crate::nfs::bernstein::TwoStageBernsteinFilter;
use crate::nfs::driver::{NfsConfig, NfsResult};
use crate::nfs::filter::{SparseRow, VlogMap, filter_and_merge_rows, reconstruct_vlogs};
use crate::nfs::jl::{
    JlFactorBase, JlRelation, build_fast_div_table, complete_cofactor_with_hint,
    factor_jl_element_ideals_prescreened, finalize_jl_relation, sieve_jl_single_q_cpu,
    trial_divide_fb_fast, verify_jl_candidate,
};
use crate::nfs::linalg::{BwShardMode, find_right_kernel_with_mode};
use crate::nfs::math::{
    BigInt, ProductTreeBatcher, factor_smooth_biguint, factor_u64, gauss_reduce_2d_skewed,
    gcd_u64, is_prime_u64, lll_reduce_fast, mod_inv_u64, mod_mul_u64, sieve_primes, split_cofactor,
};
use crate::nfs::poly::{PolyI, poly_bigint_resultant};
use crate::nfs::polyselect::{JlPolyPair, MnfsJlPolySet, select_mnfs_jl_poly_set_deep};
use crate::nfs::schirokauer::SchirokauerCtx;
use crate::nfs::sieve::{
    ALG_J0_PRIME, IdealKey, PROJ_ROOT, SieveParams, rem_i64_mod_u64,
};
use crate::rng::Rng;

/// Verified multi-field `MNFS-JL` relation `(a, b)` linking shared `f` with field `g_{field_idx}`:
///   `sum_f e * log(Side0Alg) + SM_f + log(J_{g_k}/J_f) - sum_{g_k} e' * log(MnfsSide(k)) - SM_{g_k} ≡ 0 (mod q)`
#[derive(Clone, Debug)]
pub struct MnfsRelation {
    pub field_idx: u8,
    pub rel: JlRelation,
}

/// Choose `(d_f, d_g)` for `MNFS-JL(d_f, d_g; V)` based on `p` bit length and optional `--degree`.
fn choose_mnfs_degrees(p_bits: usize, degree_override: Option<usize>, use_s1_bern: bool) -> (usize, usize) {
    if let Some(d) = degree_override {
        let df = d.clamp(3, 6);
        return (df, df - 1);
    }
    if p_bits <= 240 {
        (3, 2)
    } else if use_s1_bern && p_bits >= 640 {
        (5, 4)
    } else {
        (4, 3)
    }
}

/// Incremental multi-field singleton pruning tracker across `Side0Alg` and all `V` `MnfsSide(k, r, s)`.
struct MnfsPruneTracker {
    key_to_id: HashMap<IdealKey, usize>,
    col_deg: Vec<usize>,
    col_rows: Vec<Vec<usize>>,
    rel_cols: Vec<Vec<usize>>,
    num_schir: usize,
    j0_cols: Vec<Option<usize>>,
}

impl MnfsPruneTracker {
    fn new(num_schir: usize, has_j0_per_field: &[bool]) -> Self {
        let mut tracker = Self {
            key_to_id: HashMap::with_capacity(65_536),
            col_deg: Vec::with_capacity(65_536),
            col_rows: Vec::with_capacity(65_536),
            rel_cols: Vec::with_capacity(65_536),
            num_schir,
            j0_cols: Vec::with_capacity(has_j0_per_field.len()),
        };
        for (k, &has_j0) in has_j0_per_field.iter().enumerate() {
            let cid = if has_j0 {
                Some(tracker.intern(IdealKey::MnfsSide(k as u8, ALG_J0_PRIME, 0)))
            } else {
                None
            };
            tracker.j0_cols.push(cid);
        }
        tracker
    }

    fn intern(&mut self, key: IdealKey) -> usize {
        if let Some(&id) = self.key_to_id.get(&key) {
            id
        } else {
            let id = self.col_deg.len();
            self.key_to_id.insert(key, id);
            self.col_deg.push(0);
            self.col_rows.push(Vec::new());
            id
        }
    }

    fn push_relation(&mut self, mrel: &MnfsRelation) {
        let fk = mrel.field_idx;
        let rel = &mrel.rel;
        let mut cols = Vec::with_capacity(rel.side0_factors.len() + rel.side1_factors.len() + 1);
        for &(r, s, _) in &rel.side0_factors {
            cols.push(self.intern(IdealKey::Side0Alg(r, s)));
        }
        for &(r, s, _) in &rel.side1_factors {
            cols.push(self.intern(IdealKey::MnfsSide(fk, r, s)));
        }
        if let Some(j0c) = self.j0_cols.get(fk as usize).copied().flatten() {
            cols.push(j0c);
        }
        cols.sort_unstable();
        cols.dedup();
        let ri = self.rel_cols.len();
        for &c in &cols {
            self.col_deg[c] += 1;
            self.col_rows[c].push(ri);
        }
        self.rel_cols.push(cols);
    }

    fn compute_excess(&self) -> (usize, usize, isize) {
        let n_rels = self.rel_cols.len();
        let n_cols = self.col_deg.len();
        let mut deg = self.col_deg.clone();
        let mut active = vec![true; n_rels];
        let mut queue: Vec<usize> = (0..n_cols).filter(|&c| deg[c] == 1).collect();
        while let Some(c) = queue.pop() {
            if deg[c] != 1 {
                continue;
            }
            let Some(&ri) = self.col_rows[c].iter().find(|&&r| active[r]) else {
                continue;
            };
            active[ri] = false;
            for &oc in &self.rel_cols[ri] {
                if deg[oc] > 0 {
                    deg[oc] -= 1;
                    if deg[oc] == 1 {
                        queue.push(oc);
                    }
                }
            }
        }
        let act_r = active.iter().filter(|&&a| a).count();
        let act_c = deg.iter().filter(|&&d| d > 0).count() + self.num_schir;
        (act_r, act_c, act_r as isize - act_c as isize)
    }
}

/// Pre-Schirokauer pure-integer singleton pruning across all `(1 + V)` fields,
/// preceded by Round 19 Item 6 Mode-1 Streaming 2-Bit Counting Bloom Pre-Purge (`SeenLpBloomGate`)
/// which strips dead singleton-LP relations BEFORE exact `HashMap` / adjacency allocation with
/// **100.000% exact cycle recall** (zero false negatives)!
fn prune_mnfs_before_schirokauer(
    rels: Vec<MnfsRelation>,
    fb_keep_bound: u64,
) -> Vec<MnfsRelation> {
    if rels.len() < 2_000 {
        return rels;
    }
    let orig_len = rels.len();
    let bench_i6 = std::env::var("DSARHO_BENCH_ITEM6").ok().as_deref() == Some("1");

    // Extract compact 64-bit LP keys (`r > fb_keep_bound`) per relation for Streaming Bloom Pre-Purge.
    let extract_lps = |rs: &[MnfsRelation]| -> Vec<Vec<u64>> {
        rs.iter()
            .map(|mrel| {
                let fk = mrel.field_idx as u64;
                let mut lps = Vec::new();
                for &(r, s, _) in &mrel.rel.side0_factors {
                    if r > fb_keep_bound {
                        let k = r.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s.rotate_left(19) ^ 0xA5A5_0000;
                        lps.push(k);
                    }
                }
                for &(r, s, _) in &mrel.rel.side1_factors {
                    if r > fb_keep_bound {
                        let k = r.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            ^ s.rotate_left(23)
                            ^ ((fk + 1) << 56);
                        lps.push(k);
                    }
                }
                lps.sort_unstable();
                lps.dedup();
                lps
            })
            .collect()
    };

    let rel_lps = extract_lps(&rels);
    let bloom_buckets = (orig_len * 16).max(65_536);
    let mut bloom = crate::nfs::filter::SeenLpBloomGate::new(bloom_buckets);
    let (kept_idx, b_stats) = bloom.prepurge_streaming(&rel_lps, 3);

    // Optional Mode 2 (Online Late-Stage 70% Gate) telemetry + exact parity check against un-gated exact purge!
    let mut mode2_kept_set: Option<HashSet<usize>> = None;
    if bench_i6 {
        let mut online_b = crate::nfs::filter::SeenLpBloomGate::new(bloom_buckets);
        let warm = (orig_len * 70) / 100;
        let mut m2 = HashSet::with_capacity(orig_len);
        for (ri, lps) in rel_lps.iter().enumerate() {
            if online_b.online_admit(lps, ri >= warm, 2) {
                m2.insert(ri);
            }
        }
        mode2_kept_set = Some(m2);
    }

    let kept_mask: Vec<bool> = {
        let mut m = vec![false; orig_len];
        for &i in &kept_idx {
            m[i] = true;
        }
        m
    };

    // Exact HashMap cascading singleton purge:
    //   - Production: runs ONLY on the Bloom-surviving subset (`kept_idx`), saving HashMap & adjacency RAM!
    //   - `DSARHO_BENCH_ITEM6=1`: runs on ALL `orig_len` relations to verify 100.000% exact parity & measure Mode 2 recall!
    let run_exact_subset = if bench_i6 { None } else { Some(&kept_idx) };
    let subset_len = run_exact_subset.map_or(orig_len, |v| v.len());
    let mut key_to_id: HashMap<IdealKey, usize> = HashMap::with_capacity(subset_len * 2);
    let mut is_large: Vec<bool> = Vec::with_capacity(subset_len * 2);
    let mut rel_cols: Vec<Vec<usize>> = Vec::with_capacity(subset_len);

    let mut push_rel_cols = |mrel: &MnfsRelation| {
        let fk = mrel.field_idx;
        let mut cols =
            Vec::with_capacity(mrel.rel.side0_factors.len() + mrel.rel.side1_factors.len());
        for &(r, s, _) in &mrel.rel.side0_factors {
            let k = IdealKey::Side0Alg(r, s);
            let id = *key_to_id.entry(k).or_insert_with(|| {
                let nid = is_large.len();
                is_large.push(r > fb_keep_bound);
                nid
            });
            cols.push(id);
        }
        for &(r, s, _) in &mrel.rel.side1_factors {
            let k = IdealKey::MnfsSide(fk, r, s);
            let id = *key_to_id.entry(k).or_insert_with(|| {
                let nid = is_large.len();
                is_large.push(r > fb_keep_bound);
                nid
            });
            cols.push(id);
        }
        cols.sort_unstable();
        cols.dedup();
        rel_cols.push(cols);
    };
    if let Some(sub) = run_exact_subset {
        for &ri in sub {
            push_rel_cols(&rels[ri]);
        }
    } else {
        for mrel in &rels {
            push_rel_cols(mrel);
        }
    }

    let n_cols = is_large.len();
    let mut col_deg = vec![0usize; n_cols];
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n_cols];
    for (ri, cols) in rel_cols.iter().enumerate() {
        for &c in cols {
            col_deg[c] += 1;
            col_rows[c].push(ri);
        }
    }

    let mut active = vec![true; subset_len];
    let mut queue: Vec<usize> = (0..n_cols)
        .filter(|&c| is_large[c] && col_deg[c] == 1)
        .collect();
    while let Some(c) = queue.pop() {
        if !is_large[c] || col_deg[c] != 1 {
            continue;
        }
        let Some(&ri) = col_rows[c].iter().find(|&&r| active[r]) else {
            continue;
        };
        active[ri] = false;
        for &oc in &rel_cols[ri] {
            if col_deg[oc] > 0 {
                col_deg[oc] -= 1;
                if is_large[oc] && col_deg[oc] == 1 {
                    queue.push(oc);
                }
            }
        }
    }

    if bench_i6 {
        let exact_cnt = active.iter().filter(|&&a| a).count();
        let bloom_missed = active
            .iter()
            .enumerate()
            .filter(|&(i, &a)| a && !kept_mask[i])
            .count();
        let m2_set = mode2_kept_set.as_ref().unwrap();
        let m2_exact_kept = active
            .iter()
            .enumerate()
            .filter(|&(i, &a)| a && m2_set.contains(&i))
            .count();
        eprintln!(
            "[R19 Item 6 Real-NFS Bloom Gate] raw={} -> exact_core={} | Mode1(3-rnd, {:.1}KB): kept={} (dropped {:.1}% dead before HashMap, exact_recall={:.2}%, missed={}) | Mode2(70% online): admitted={}/{} (dropped {:.1}%, exact_core_recall={:.2}%!)",
            orig_len,
            exact_cnt,
            (b_stats.bloom_bytes as f64) / 1024.0,
            b_stats.kept_rels,
            100.0 * (b_stats.dropped_rels as f64) / (orig_len as f64),
            100.0 * ((exact_cnt.saturating_sub(bloom_missed)) as f64) / (exact_cnt.max(1) as f64),
            bloom_missed,
            m2_set.len(),
            orig_len,
            100.0 * ((orig_len - m2_set.len()) as f64) / (orig_len as f64),
            100.0 * (m2_exact_kept as f64) / (exact_cnt.max(1) as f64),
        );
    }

    if let Some(sub) = run_exact_subset {
        let mut final_keep = vec![false; orig_len];
        for (local_i, &orig_i) in sub.iter().enumerate() {
            if active[local_i] {
                final_keep[orig_i] = true;
            }
        }
        rels.into_iter()
            .enumerate()
            .filter_map(|(i, rel)| if final_keep[i] { Some(rel) } else { None })
            .collect()
    } else {
        rels.into_iter()
            .enumerate()
            .filter_map(|(i, rel)| if active[i] { Some(rel) } else { None })
            .collect()
    }
}

/// Multi-field Metal GPU + CPU interleaved relation collection across all `V` fields `(f, g_0..g_{V-1})`.
#[allow(clippy::too_many_arguments)]
fn collect_mnfs_relations_dual(
    pairs: &[JlPolyPair],
    f_deriv: &PolyI,
    g_derivs: &[PolyI],
    fbs: &[JlFactorBase],
    q: &BigUint,
    params: &SieveParams,
    num_schir: usize,
    has_j0_per_field: &[bool],
    q_shard: (usize, usize),
    target_rels: Option<usize>,
    #[cfg(target_os = "macos")] gpu_engines: &[Option<crate::metal::sieve_gpu::MetalSieveEngine>],
    threads: usize,
    verbose: bool,
) -> Result<Vec<MnfsRelation>, String> {
    let start = Instant::now();
    let v_count = pairs.len();
    let q_u64 = q.to_u64();

    let b_k_min = fbs.iter().map(|fb| fb.b1).min().unwrap_or(2000);
    let q_min = params.special_q_min.max(b_k_min + 1);
    let q_max = params.special_q_max.max(q_min + 120_000);
    let primes_up = sieve_primes(q_max);

    // Build per-field special-q lists (with optional multi-node strided sharding!)
    let (shard_idx, num_shards) = q_shard;
    let mut sq_lists: Vec<Vec<(u64, u64)>> = vec![Vec::new(); v_count];
    for (fk, pair) in pairs.iter().enumerate() {
        let mut all_k = Vec::new();
        let q_lo = params.special_q_min.max(fbs[fk].b1 + 1);
        for &qs in &primes_up {
            if qs < q_lo || q_u64 == Some(qs) {
                continue;
            }
            for sq in pair.g.roots_mod_prime(qs) {
                if g_derivs[fk].eval_mod_u64(sq, qs) != 0 {
                    all_k.push((qs, sq));
                }
            }
        }
        sq_lists[fk] = if num_shards > 1 {
            all_k
                .into_iter()
                .enumerate()
                .filter_map(|(i, sq)| if i % num_shards == shard_idx { Some(sq) } else { None })
                .collect()
        } else {
            all_k
        };
    }
    if sq_lists.iter().all(|v| v.is_empty()) {
        return Err("MNFS-JL: no valid special-q ideals found across any g_k field".to_string());
    }

    let half_i = params.half_width.max(8192);
    let max_j = params.lattice_j.max(128) as usize;
    let fudge_bits = if fbs[0].b0 >= 16_000 { 5.0 } else { 3.5 };
    let total_fb_ideals: usize = fbs[0].side0_ideals.len()
        + fbs.iter().map(|fb| fb.side1_ideals.len()).sum::<usize>();
    let min_raw = total_fb_ideals / 2 + 256;

    let mut seen_abf: HashSet<(i64, u64, u8)> = HashSet::with_capacity(65_536);
    let mut rels: Vec<MnfsRelation> = Vec::with_capacity(65_536);
    let mut per_field_cnt = vec![0usize; v_count];
    let mut tracker = MnfsPruneTracker::new(num_schir, has_j0_per_field);
    let mut cursors = vec![0usize; v_count];

    #[cfg(target_os = "macos")]
    let any_gpu = gpu_engines.iter().any(|e| e.is_some());
    #[cfg(not(target_os = "macos"))]
    let any_gpu = false;

    let batch_q = if any_gpu { 24usize } else { (threads * 2).max(8) };

    struct PendingCof {
        a: i64,
        b: u64,
        f_facs: Vec<(u64, u32)>,
        f_cof: BigUint,
        g_facs: Vec<(u64, u32)>,
        g_cof: BigUint,
        f_gpu_idx: Option<usize>,
        g_gpu_idx: Option<usize>,
    }

    let verify_field_batch = |fk: usize, raw_cands: &[(i64, u64, u64, u64, u64)]| -> Vec<MnfsRelation> {
        if raw_cands.is_empty() {
            return Vec::new();
        }
        let pair = &pairs[fk];
        let g_deriv = &g_derivs[fk];
        let fb = &fbs[fk];
        let max_cof_screen: u128 = {
            #[cfg(target_os = "macos")]
            {
                crate::metal::sieve_gpu::compute_mfb_max_cof(fb.b0.max(fb.b1), fb.lp_bound, fb.max_lps)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let lp128 = fb.lp_bound as u128;
                if fb.max_lps >= 3 {
                    lp128.saturating_mul(lp128).saturating_mul(lp128)
                } else if fb.max_lps >= 2 {
                    lp128.saturating_mul(lp128)
                } else {
                    lp128
                }
            }
        };

        let (mut done_rels, mut pending): (Vec<MnfsRelation>, Vec<PendingCof>) = thread::scope(|s| {
            let nt = threads.min(raw_cands.len()).max(1);
            let ch = (raw_cands.len() + nt - 1) / nt;
            let mut handles = Vec::with_capacity(nt);
            for chunk in raw_cands.chunks(ch) {
                handles.push(s.spawn(move || {
                    let mut local_done = Vec::new();
                    let mut local_pend = Vec::new();
                    let lp_b = fb.lp_bound;
                    let max_lps = fb.max_lps;
                    for &(a, b, qs, gpu_rcof, gpu_acof) in chunk {
                        if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
                            continue;
                        }
                        if gpu_rcof > lp_b && (gpu_rcof as u128) > max_cof_screen {
                            continue;
                        }
                        if gpu_acof > lp_b && (gpu_acof as u128) > max_cof_screen {
                            continue;
                        }
                        if gpu_rcof > lp_b && is_prime_u64(gpu_rcof) {
                            continue;
                        }
                        if gpu_acof > lp_b && is_prime_u64(gpu_acof) {
                            continue;
                        }
                        let mut sing = false;
                        for &(r, sr) in &fb.side0_singular {
                            if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, sr, r) {
                                sing = true;
                                break;
                            }
                        }
                        if sing {
                            continue;
                        }
                        for &(r, sr) in &fb.side1_singular {
                            if rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, sr, r) {
                                sing = true;
                                break;
                            }
                        }
                        if sing {
                            continue;
                        }
                        if fb.side0_proj_singular.iter().any(|&r| b % r == 0)
                            || fb.side1_proj_singular.iter().any(|&r| b % r == 0)
                        {
                            continue;
                        }

                        let f_val = pair.f.eval_homogeneous(a, b).mag;
                        if f_val.is_zero() {
                            continue;
                        }
                        let Some((mut f_facs, f_cof)) =
                            trial_divide_fb_fast(f_val, &fb.side0_fast_div, None, q_u64)
                        else {
                            continue;
                        };
                        let f_bits = f_cof.bit_len();
                        let f_needs_gpu =
                            !f_cof.is_one() && f_bits > 40 && f_bits <= 128 && max_lps >= 2;
                        if !f_needs_gpu {
                            if complete_cofactor_with_hint(
                                &f_cof, gpu_rcof as u128, lp_b, max_lps, q_u64, &mut f_facs,
                            )
                            .is_none()
                            {
                                continue;
                            }
                        }

                        let g_val = pair.g.eval_homogeneous(a, b).mag;
                        if g_val.is_zero() {
                            continue;
                        }
                        let Some((mut g_facs, g_cof)) =
                            trial_divide_fb_fast(g_val, &fb.side1_fast_div, Some(qs), q_u64)
                        else {
                            continue;
                        };
                        let g_bits = g_cof.bit_len();
                        let g_needs_gpu =
                            !g_cof.is_one() && g_bits > 40 && g_bits <= 128 && max_lps >= 2;
                        if !g_needs_gpu {
                            if complete_cofactor_with_hint(
                                &g_cof, gpu_acof as u128, lp_b, max_lps, q_u64, &mut g_facs,
                            )
                            .is_none()
                            {
                                continue;
                            }
                        }

                        if !f_needs_gpu && !g_needs_gpu {
                            if let Some(rel) =
                                finalize_jl_relation(a, b, f_facs, g_facs, pair, f_deriv, g_deriv)
                            {
                                local_done.push(MnfsRelation {
                                    field_idx: fk as u8,
                                    rel,
                                });
                            }
                        } else {
                            local_pend.push(PendingCof {
                                a,
                                b,
                                f_facs,
                                f_cof: if f_needs_gpu { f_cof } else { BigUint::one() },
                                g_facs,
                                g_cof: if g_needs_gpu { g_cof } else { BigUint::one() },
                                f_gpu_idx: None,
                                g_gpu_idx: None,
                            });
                        }
                    }
                    (local_done, local_pend)
                }));
            }
            let mut all_d = Vec::new();
            let mut all_p = Vec::new();
            for h in handles {
                let (d, p) = h.join().unwrap_or_default();
                all_d.extend(d);
                all_p.extend(p);
            }
            (all_d, all_p)
        });

        if !pending.is_empty() {
            let mut gpu_inputs: Vec<u128> = Vec::with_capacity(pending.len() * 2);
            for cand in &mut pending {
                if !cand.f_cof.is_one() {
                    if let Some(v) = cand.f_cof.to_u128() {
                        cand.f_gpu_idx = Some(gpu_inputs.len());
                        gpu_inputs.push(v);
                    }
                }
                if !cand.g_cof.is_one() {
                    if let Some(v) = cand.g_cof.to_u128() {
                        cand.g_gpu_idx = Some(gpu_inputs.len());
                        gpu_inputs.push(v);
                    }
                }
            }
            #[cfg(target_os = "macos")]
            let gpu_splits: Option<Vec<u128>> = if gpu_inputs.len() >= 128 {
                crate::metal::cofactor_gpu::try_split_batch_u128_gpu(&gpu_inputs, 1024)
            } else {
                None
            };
            #[cfg(not(target_os = "macos"))]
            let gpu_splits: Option<Vec<u128>> = None;

            let lp_b = fb.lp_bound;
            let max_lps = fb.max_lps;
            for mut cand in pending {
                if !cand.f_cof.is_one() {
                    let hint = cand
                        .f_gpu_idx
                        .and_then(|i| gpu_splits.as_ref().map(|v| v[i]))
                        .unwrap_or(0);
                    if complete_cofactor_with_hint(
                        &cand.f_cof,
                        hint,
                        lp_b,
                        max_lps,
                        q_u64,
                        &mut cand.f_facs,
                    )
                    .is_none()
                    {
                        continue;
                    }
                }
                if !cand.g_cof.is_one() {
                    let hint = cand
                        .g_gpu_idx
                        .and_then(|i| gpu_splits.as_ref().map(|v| v[i]))
                        .unwrap_or(0);
                    if complete_cofactor_with_hint(
                        &cand.g_cof,
                        hint,
                        lp_b,
                        max_lps,
                        q_u64,
                        &mut cand.g_facs,
                    )
                    .is_none()
                    {
                        continue;
                    }
                }
                if let Some(rel) = finalize_jl_relation(
                    cand.a,
                    cand.b,
                    cand.f_facs,
                    cand.g_facs,
                    pair,
                    f_deriv,
                    g_deriv,
                ) {
                    done_rels.push(MnfsRelation {
                        field_idx: fk as u8,
                        rel,
                    });
                }
            }
        }
        done_rels
    };

    let cpu_sieve_field = |fk: usize, slice: &[(u64, u64)]| -> Vec<(i64, u64, u64, u64, u64)> {
        let pair = &pairs[fk];
        let fb = &fbs[fk];
        let nt = threads.min(slice.len()).max(1);
        let ch = (slice.len() + nt - 1) / nt;
        let parts: Vec<Vec<(i64, u64, u64, u64, u64)>> = thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for chunk in slice.chunks(ch) {
                hs.push(s.spawn(move || {
                    let mut out = Vec::new();
                    for &(qs, sq) in chunk {
                        for (a, b) in sieve_jl_single_q_cpu(
                            qs, sq, false, pair, fb, half_i, max_j, fudge_bits, fb.lp_bound, fb.max_lps,
                        ) {
                            out.push((a, b, qs, 0u64, 0u64));
                        }
                    }
                    out
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        parts.into_iter().flatten().collect()
    };

    // Interleaved round-robin across all `V` fields `g_0..g_{V-1}`!
    let mut round = 0usize;
    loop {
        let mut any_work = false;
        for fk in 0..v_count {
            if cursors[fk] >= sq_lists[fk].len() {
                continue;
            }
            any_work = true;
            let end = (cursors[fk] + batch_q).min(sq_lists[fk].len());
            let slice = &sq_lists[fk][cursors[fk]..end];
            cursors[fk] = end;

            let use_buckets = fbs[fk].b0.max(fbs[fk].b1) >= (2 * half_i) as u64;
            let raw_cands: Vec<(i64, u64, u64, u64, u64)> = {
                #[cfg(target_os = "macos")]
                if let Some(ref engine) = gpu_engines[fk] {
                    match engine.submit_dual_batch_async(
                        slice,
                        pairs[fk].skewness,
                        fbs[fk].lp_bound,
                        fbs[fk].max_lps,
                        half_i,
                        max_j,
                        fudge_bits,
                        use_buckets,
                        threads,
                    ) {
                        Ok(inflight) => inflight.wait_and_collect_with_cofs(),
                        Err(_) => cpu_sieve_field(fk, slice),
                    }
                } else {
                    cpu_sieve_field(fk, slice)
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = use_buckets;
                    cpu_sieve_field(fk, slice)
                }
            };

            let batch_rels = verify_field_batch(fk, &raw_cands);
            for mrel in batch_rels {
                if seen_abf.insert((mrel.rel.a, mrel.rel.b, mrel.field_idx)) {
                    per_field_cnt[mrel.field_idx as usize] += 1;
                    tracker.push_relation(&mrel);
                    rels.push(mrel);
                }
            }
        }
        round += 1;

        if let Some(cap) = target_rels {
            if rels.len() >= cap {
                break;
            }
        } else if rels.len() >= min_raw {
            let (pr_r, pr_c, excess) = tracker.compute_excess();
            if verbose {
                let tot_sq: usize = cursors.iter().sum();
                eprintln!(
                    "[nfs-mnfs-sieve] {:5.1}s | rnd={} sq={} | raw rels: {:6} {:?} | pruned: {:6}x{:6} (excess {:+}) | {:.0} rels/s",
                    start.elapsed().as_secs_f64(),
                    round,
                    tot_sq,
                    rels.len(),
                    per_field_cnt,
                    pr_r,
                    pr_c,
                    excess,
                    rels.len() as f64 / start.elapsed().as_secs_f64().max(1e-6),
                );
            }
            let excess_mult: f64 = std::env::var("DSARHO_EXCESS_MULT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 3.0);
            let req_rows = if excess_mult > 1.05 {
                ((pr_c as f64) * excess_mult).ceil() as usize
            } else {
                pr_c.saturating_add(params.target_excess)
            };
            if pr_r >= req_rows && excess >= params.target_excess as isize && pr_r > num_schir + 10 {
                break;
            }
        }
        if !any_work {
            break;
        }
    }

    if target_rels.is_none() {
        let (_, _, final_excess) = tracker.compute_excess();
        if final_excess < 1 {
            return Err(format!(
                "MNFS-JL sieve exhausted special-qs with insufficient excess ({})",
                final_excess
            ));
        }
    }
    Ok(rels)
}

/// Shared-Tree `MNFS-JL x S1-Bern2St` relation collection:
/// Sieves ONLY shared Side-0 (`f`) on Metal GPU (or CPU fallback), then tests ALL `V` fields
/// `g_0..g_{V-1}` simultaneously against ONE shared `TwoStageBernsteinFilter` tree (`+0.0 MB` extra tree RAM!),
/// harvesting primary special-q relations AND FREE cross-field relations on every other smooth `g_m`!
#[allow(clippy::too_many_arguments)]
fn collect_mnfs_relations_s1_bernstein(
    pairs: &[JlPolyPair],
    f_deriv: &PolyI,
    g_derivs: &[PolyI],
    fbs: &[JlFactorBase],
    q: &BigUint,
    params: &SieveParams,
    num_schir: usize,
    has_j0_per_field: &[bool],
    q_shard: (usize, usize),
    target_rels: Option<usize>,
    #[cfg(target_os = "macos")] gpu_engines: &[Option<crate::metal::sieve_gpu::MetalSieveEngine>],
    threads: usize,
    verbose: bool,
) -> Result<Vec<MnfsRelation>, String> {
    let start = Instant::now();
    let v_count = pairs.len();
    let q_u64 = q.to_u64();

    let b_stage1 = fbs[0].b1.max(2048).min(1_000_000);
    let lp_bound = fbs[0].lp_bound;
    let bern_filter =
        TwoStageBernsteinFilter::new_with_max_lps(b_stage1, lp_bound, fbs[0].max_lps, threads);
    let lp_bits = (lp_bound as f64).log2().ceil() as usize;
    let max_rough_bits_st1 = ((fbs[0].max_lps.max(2) + 1) * lp_bits).min(140);
    if verbose {
        if let Some(ref rts) = bern_filter.rem_tree_stage {
            eprintln!(
                "[nfs-mnfs-s1bern] Round 19 shared RemTree+160b-ECM for V={} fields in {:.3}s | St1 <= {} ({:.1} KB) | RemTree ({}, {}] ({:.1} KB, +0.0 MB/field!) -> 160b GPU ECM (LP <= {})",
                v_count,
                bern_filter.stage1.build_secs + rts.tree.build_secs,
                b_stage1,
                bern_filter.stage1.prime_product_bytes() as f64 / 1024.0,
                rts.b_lo_excl,
                rts.b_tree_hi,
                rts.tree.prime_product_bytes() as f64 / 1024.0,
                lp_bound,
            );
        } else {
            eprintln!(
                "[nfs-mnfs-s1bern] shared 1-tree Bernstein filter for V={} fields in {:.3}s | St1 <= {} ({:.1} KB) | St2 <= {} ({:.1} KB, +0.0 MB/field!)",
                v_count,
                bern_filter.stage1.build_secs + bern_filter.stage2.build_secs,
                b_stage1,
                bern_filter.stage1.prime_product_bytes() as f64 / 1024.0,
                lp_bound,
                bern_filter.stage2.prime_product_bytes() as f64 / 1024.0,
            );
        }
    }

    // Round 19 #119: Special-q Side Rebalancing!
    // Putting special-q on `g_k` (`pierrot_qf = false`) beats `q`-on-`f` by 2.87x-3.32x at 1024-bit
    // and 3.12x exact 4LP/s at 560-bit (`10.5x` less Multi-G traffic); opt-in `DSARHO_PIERROT_QF=1` preserved!
    let pierrot_qf = std::env::var("DSARHO_PIERROT_QF").ok().as_deref() == Some("1");
    let b_k_min = fbs.iter().map(|fb| fb.b1).min().unwrap_or(2000);
    let q_min = if pierrot_qf {
        params.special_q_min.max(fbs[0].b0 + 1)
    } else {
        params.special_q_min.max(b_k_min + 1)
    };
    let q_max = params.special_q_max.max(q_min + 120_000);
    let primes_up = sieve_primes(q_max);
    let (shard_idx, num_shards) = q_shard;
    let sq_lists: Vec<Vec<(u64, u64)>> = if pierrot_qf {
        let mut all_f = Vec::new();
        for &qs in &primes_up {
            if qs < q_min || q_u64 == Some(qs) {
                continue;
            }
            for sq in pairs[0].f.roots_mod_prime(qs) {
                if f_deriv.eval_mod_u64(sq, qs) != 0 {
                    all_f.push((qs, sq));
                }
            }
        }
        let sharded_f: Vec<(u64, u64)> = if num_shards > 1 {
            all_f
                .into_iter()
                .enumerate()
                .filter_map(|(i, sq)| if i % num_shards == shard_idx { Some(sq) } else { None })
                .collect()
        } else {
            all_f
        };
        vec![sharded_f]
    } else {
        let mut lists = vec![Vec::new(); v_count];
        for (fk, pair) in pairs.iter().enumerate() {
            let mut all_k = Vec::new();
            let q_lo = params.special_q_min.max(fbs[fk].b1 + 1);
            for &qs in &primes_up {
                if qs < q_lo || q_u64 == Some(qs) {
                    continue;
                }
                for sq in pair.g.roots_mod_prime(qs) {
                    if g_derivs[fk].eval_mod_u64(sq, qs) != 0 {
                        all_k.push((qs, sq));
                    }
                }
            }
            lists[fk] = if num_shards > 1 {
                all_k
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, sq)| if i % num_shards == shard_idx { Some(sq) } else { None })
                    .collect()
            } else {
                all_k
            };
        }
        lists
    };

    let half_i = std::env::var("DSARHO_HALF_I")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(params.half_width)
        .max(4096);
    let max_j = std::env::var("DSARHO_MAX_J")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(params.lattice_j as usize)
        .max(128);
    let fudge_bits = if fbs[0].b0 >= 16_000 { 6.0 } else { 4.5 };
    let total_fb_ideals: usize = fbs[0].side0_ideals.len()
        + fbs.iter().map(|fb| fb.side1_ideals.len()).sum::<usize>();
    let min_raw = total_fb_ideals / 2 + 256;

    let mut seen_abf: HashSet<(i64, u64, u8)> = HashSet::with_capacity(65_536);
    let mut rels: Vec<MnfsRelation> = Vec::with_capacity(65_536);
    let mut per_field_cnt = vec![0usize; v_count];
    let mut tracker = MnfsPruneTracker::new(num_schir, has_j0_per_field);
    let mut cursors = vec![0usize; sq_lists.len()];
    let sq_batch = if pierrot_qf { 32usize } else { 16usize };
    if verbose && pierrot_qf {
        eprintln!(
            "[nfs-mnfs-s1bern] Round 12 Pierrot-Symmetric q-on-shared-f active: {} special-qs on f(x) shared across all V={} fields!",
            sq_lists[0].len(),
            v_count
        );
    }

    struct SharedS0Surv {
        a: i64,
        b: u64,
        primary_fk: usize,
        qs: u64,
        side0_factors: Vec<(u64, u64, u32)>,
    }

    let fb0 = &fbs[0];
    let lc_f = &pairs[0].f.coeffs[pairs[0].d_f].mag;
    let f_dm1 = &pairs[0].f.coeffs[pairs[0].d_f - 1];

    #[cfg(target_os = "macos")]
    let mut gpu_mnfs_prefilt = if std::env::var("DSARHO_NO_GPU_GPRE").ok().as_deref() != Some("1")
        && gpu_engines.iter().any(|e| e.is_some())
        && v_count <= 16
    {
        let g_refs: Vec<&PolyI> = pairs.iter().map(|p| &p.g).collect();
        let b_pre = b_stage1.min(65_535);
        crate::metal::cofactor_gpu::MetalMultiGPrefilter::new(&g_refs, b_pre, threads).ok()
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let mnfs_max_rem_bits: Vec<f64> = if let Some(ref mp) = gpu_mnfs_prefilt {
        let rt_slack = if bern_filter.rem_tree_stage.is_some() { 24.0 } else { 0.0 };
        (0..v_count)
            .map(|m| {
                if mp.b_pre() >= fbs[m].b1 {
                    (fbs[m].max_lps.max(2) as f64) * (lp_bits as f64) + 12.0 + rt_slack
                } else {
                    (max_rough_bits_st1 as f64) + 12.0 + rt_slack
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    #[cfg(target_os = "macos")]
    if verbose {
        if let Some(ref mp) = gpu_mnfs_prefilt {
            eprintln!(
                "[nfs-mnfs-s1bern] Round 11 GPU Multi-G PreFilter active: V={} fields, B_pre={} ({} total entries)",
                mp.v_count(),
                mp.b_pre(),
                mp.total_entries()
            );
        }
    }

    loop {
        let mut any_work = false;
        let mut all_survs: Vec<SharedS0Surv> = Vec::new();
        let mut flat_norms: Vec<BigUint> = Vec::new();
        // Track `(surv_idx, field_idx, qs_opt, qs_exp)` for every norm fed to the shared Bernstein tree!
        let mut norm_meta: Vec<(usize, usize, Option<(u64, u32)>)> = Vec::new();

        for fk in 0..sq_lists.len() {
            if cursors[fk] >= sq_lists[fk].len() {
                continue;
            }
            any_work = true;
            let end = (cursors[fk] + sq_batch).min(sq_lists[fk].len());
            let slice = &sq_lists[fk][cursors[fk]..end];
            cursors[fk] = end;

            let s0_cands: Vec<(i64, u64, u64)> = {
                #[cfg(target_os = "macos")]
                if let Some(ref engine) = gpu_engines[fk] {
                    let use_buckets = fb0.b0 >= (2 * half_i) as u64;
                    engine
                        .sieve_side0_only_batch_cands_full(
                            slice,
                            pairs[fk].skewness,
                            fb0.lp_bound,
                            fb0.max_lps,
                            half_i,
                            max_j,
                            fudge_bits,
                            use_buckets,
                            false,
                            pierrot_qf,
                            threads,
                        )
                        .map(|t| t.0)
                        .unwrap_or_default()
                } else if pierrot_qf {
                    crate::nfs::sieve::sieve_side0_only_batch_cpu_neon_ex(
                        &pairs[0].f,
                        pairs[0].skewness,
                        &fb0.side0_ideals,
                        &fb0.side0_proj_primes,
                        &fb0.side0_prime_pows,
                        fb0.b0,
                        fb0.lp_bound,
                        fb0.max_lps,
                        fb0.log_scale,
                        slice,
                        half_i,
                        max_j,
                        fudge_bits,
                        true,
                        threads,
                    )
                } else {
                    slice
                        .iter()
                        .flat_map(|&(qs, sq)| {
                            sieve_jl_single_q_cpu(
                                qs, sq, false, &pairs[fk], &fbs[fk], half_i, max_j, fudge_bits,
                                fb0.lp_bound, fb0.max_lps,
                            )
                            .into_iter()
                            .map(move |(a, b)| (a, b, qs))
                        })
                        .collect()
                }
                #[cfg(not(target_os = "macos"))]
                if pierrot_qf {
                    crate::nfs::sieve::sieve_side0_only_batch_cpu_neon_ex(
                        &pairs[0].f,
                        pairs[0].skewness,
                        &fb0.side0_ideals,
                        &fb0.side0_proj_primes,
                        &fb0.side0_prime_pows,
                        fb0.b0,
                        fb0.lp_bound,
                        fb0.max_lps,
                        fb0.log_scale,
                        slice,
                        half_i,
                        max_j,
                        fudge_bits,
                        true,
                        threads,
                    )
                } else {
                    slice
                        .iter()
                        .flat_map(|&(qs, sq)| {
                            sieve_jl_single_q_cpu(
                                qs, sq, false, &pairs[fk], &fbs[fk], half_i, max_j, fudge_bits,
                                fb0.lp_bound, fb0.max_lps,
                            )
                            .into_iter()
                            .map(move |(a, b)| (a, b, qs))
                        })
                        .collect()
                }
            };

            if s0_cands.is_empty() {
                continue;
            }

            // Verify Side-0 (`f`) ONCE across all CPU threads!
            let nt = threads.min(s0_cands.len()).max(1);
            let ch = (s0_cands.len() + nt - 1) / nt;
            let f_poly = &pairs[0].f;
            let verified_s0: Vec<SharedS0Surv> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                for chunk in s0_cands.chunks(ch) {
                    hs.push(s.spawn(move || {
                        let mut loc = Vec::new();
                        for &(a, b, qs) in chunk {
                            if b == 0 || gcd_u64(a.unsigned_abs(), b) != 1 {
                                continue;
                            }
                            if fb0.side0_proj_singular.iter().any(|&r| b % r == 0) {
                                continue;
                            }
                            if fb0
                                .side0_singular
                                .iter()
                                .any(|&(r, sr)| rem_i64_mod_u64(a, r) == mod_mul_u64(b % r, sr, r))
                            {
                                continue;
                            }
                            let f_val = f_poly.eval_homogeneous(a, b).mag;
                            if f_val.is_zero() {
                                continue;
                            }
                            let Some((mut f_facs, f_cof)) = trial_divide_fb_fast(
                                f_val,
                                &fb0.side0_fast_div,
                                if pierrot_qf { Some(qs) } else { None },
                                q_u64,
                            ) else {
                                continue;
                            };
                            if !f_cof.is_one() {
                                let Some(lps) = split_cofactor(&f_cof, fb0.lp_bound, fb0.max_lps) else {
                                    continue;
                                };
                                let mut hit_q = false;
                                for (lp, e) in lps {
                                    if q_u64 == Some(lp) {
                                        hit_q = true;
                                        break;
                                    }
                                    f_facs.push((lp, e));
                                }
                                if hit_q {
                                    continue;
                                }
                            }
                            f_facs.sort_unstable_by_key(|&(r, _)| r);
                            let mut side0_factors = Vec::with_capacity(f_facs.len());
                            let mut idx = 0usize;
                            let mut ok_s0 = true;
                            while idx < f_facs.len() {
                                let r = f_facs[idx].0;
                                let mut e = f_facs[idx].1;
                                while idx + 1 < f_facs.len() && f_facs[idx + 1].0 == r {
                                    idx += 1;
                                    e += f_facs[idx].1;
                                }
                                idx += 1;
                                let b_mod = b % r;
                                if b_mod == 0 {
                                    if lc_f.rem_u64(r) != 0 || f_dm1.rem_u64_fast(r) == 0 {
                                        ok_s0 = false;
                                        break;
                                    }
                                    side0_factors.push((r, PROJ_ROOT, e));
                                } else {
                                    let Some(b_inv) = mod_inv_u64(b_mod, r) else {
                                        ok_s0 = false;
                                        break;
                                    };
                                    let sr = mod_mul_u64(rem_i64_mod_u64(a, r), b_inv, r);
                                    if f_deriv.eval_mod_u64(sr, r) == 0 {
                                        ok_s0 = false;
                                        break;
                                    }
                                    side0_factors.push((r, sr, e));
                                }
                            }
                            if ok_s0 {
                                loc.push(SharedS0Surv {
                                    a,
                                    b,
                                    primary_fk: if pierrot_qf { usize::MAX } else { fk },
                                    qs,
                                    side0_factors,
                                });
                            }
                        }
                        loc
                    }));
                }
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });

            // Accumulate verified `f`-smooth survivors across all V fields before batched GPU Multi-G PreFilter!
            all_survs.extend(verified_s0);
        }

        // Round 11 Breakthrough #2: Single 2D Metal GPU Multi-Field PreFilter across ALL V fields
        // BEFORE CPU BigUint `eval_homogeneous` and shared Bernstein Stage-1+2!
        let gpu_pairs_opt: Option<Vec<(usize, usize)>> = {
            #[cfg(target_os = "macos")]
            if let Some(ref mut mp) = gpu_mnfs_prefilt {
                if all_survs.len() >= 128 {
                    let mnfs_cands: Vec<(i64, u64, u64, usize)> = all_survs
                        .iter()
                        .map(|s| (s.a, s.b, s.qs, s.primary_fk))
                        .collect();
                    mp.filter_mnfs_candidates(&mnfs_cands, true, &mnfs_max_rem_bits).ok()
                } else {
                    None
                }
            } else {
                None
            }
            #[cfg(not(target_os = "macos"))]
            None
        };

        if let Some(surv_pairs) = gpu_pairs_opt {
            for (sidx, m) in surv_pairs {
                let surv = &all_survs[sidx];
                let mut g_cof = pairs[m].g.eval_homogeneous(surv.a, surv.b).mag;
                if g_cof.is_zero() {
                    continue;
                }
                let qs_info = if m == surv.primary_fk {
                    let mut qe = 0u32;
                    while g_cof.rem_u64(surv.qs) == 0 {
                        g_cof.div_rem_u64_in_place(surv.qs);
                        qe += 1;
                    }
                    if qe == 0 {
                        continue;
                    }
                    Some((surv.qs, qe))
                } else {
                    None
                };
                flat_norms.push(g_cof);
                norm_meta.push((sidx, m, qs_info));
            }
        } else {
            for (sidx, surv) in all_survs.iter().enumerate() {
                for m in 0..v_count {
                    let mut g_cof = pairs[m].g.eval_homogeneous(surv.a, surv.b).mag;
                    if g_cof.is_zero() {
                        continue;
                    }
                    let qs_info = if m == surv.primary_fk {
                        let mut qe = 0u32;
                        while g_cof.rem_u64(surv.qs) == 0 {
                            g_cof.div_rem_u64_in_place(surv.qs);
                            qe += 1;
                        }
                        if qe == 0 {
                            continue;
                        }
                        Some((surv.qs, qe))
                    } else {
                        None
                    };
                    flat_norms.push(g_cof);
                    norm_meta.push((sidx, m, qs_info));
                }
            }
        }

        // Single shared-tree 2-Stage Bernstein (or Round 19 RemTree+160b-ECM!) pass across ALL `V` fields!
        if !flat_norms.is_empty() {
            let (smooth_hits, _) = bern_filter.filter_smooth_with_factors_mode(
                &flat_norms,
                max_rough_bits_st1,
                128,
                threads,
                true,
            );
            for (norm_idx, sm1, sm2, pref_sm2) in smooth_hits {
                let (sidx, m, qs_info) = norm_meta[norm_idx];
                let surv = &all_survs[sidx];
                if seen_abf.contains(&(surv.a, surv.b, m as u8)) {
                    continue;
                }
                let fb_m = &fbs[m];
                if fb_m.side1_proj_singular.iter().any(|&r| surv.b % r == 0) {
                    continue;
                }
                if fb_m
                    .side1_singular
                    .iter()
                    .any(|&(r, sr)| rem_i64_mod_u64(surv.a, r) == mod_mul_u64(surv.b % r, sr, r))
                {
                    continue;
                }
                let mut g_facs: Vec<(u64, u32)> = Vec::with_capacity(16);
                if let Some((qs, qe)) = qs_info {
                    g_facs.push((qs, qe));
                }
                if !sm1.is_one() {
                    let Some((f1, r1)) =
                        trial_divide_fb_fast(sm1, &fb_m.side1_fast_div, None, q_u64)
                    else {
                        continue;
                    };
                    if !r1.is_one() {
                        continue;
                    }
                    g_facs.extend(f1);
                }
                if !sm2.is_one() {
                    if let Some(pf) = pref_sm2 {
                        let mut bad = false;
                        for (pr, e) in pf {
                            if q_u64 == Some(pr) || pr > lp_bound {
                                bad = true;
                                break;
                            }
                            g_facs.push((pr, e));
                        }
                        if bad {
                            continue;
                        }
                    } else if let Some(u) = sm2.to_u64() {
                        let mut bad = false;
                        for (pr, e) in factor_u64(u) {
                            if q_u64 == Some(pr) || pr > lp_bound {
                                bad = true;
                                break;
                            }
                            g_facs.push((pr, e));
                        }
                        if bad {
                            continue;
                        }
                    } else {
                        let Some(f2) = factor_smooth_biguint(&sm2, lp_bound, 400, 4, 0x4D4E_51BE)
                        else {
                            continue;
                        };
                        let mut bad = false;
                        for (pr, e) in f2 {
                            if q_u64 == Some(pr) || pr > lp_bound {
                                bad = true;
                                break;
                            }
                            g_facs.push((pr, e));
                        }
                        if bad {
                            continue;
                        }
                    }
                }
                let lc_g = &pairs[m].g.coeffs[pairs[m].d_g].mag;
                let g_dm1 = &pairs[m].g.coeffs[pairs[m].d_g - 1];
                g_facs.sort_unstable_by_key(|&(r, _)| r);
                let mut side1_factors = Vec::with_capacity(g_facs.len());
                let mut jdx = 0usize;
                let mut ok_s1 = true;
                while jdx < g_facs.len() {
                    let r = g_facs[jdx].0;
                    let mut e = g_facs[jdx].1;
                    while jdx + 1 < g_facs.len() && g_facs[jdx + 1].0 == r {
                        jdx += 1;
                        e += g_facs[jdx].1;
                    }
                    jdx += 1;
                    let b_mod = surv.b % r;
                    if b_mod == 0 {
                        if lc_g.rem_u64(r) != 0 || g_dm1.rem_u64_fast(r) == 0 {
                            ok_s1 = false;
                            break;
                        }
                        side1_factors.push((r, PROJ_ROOT, e));
                    } else {
                        let Some(b_inv) = mod_inv_u64(b_mod, r) else {
                            ok_s1 = false;
                            break;
                        };
                        let sr = mod_mul_u64(rem_i64_mod_u64(surv.a, r), b_inv, r);
                        if g_derivs[m].eval_mod_u64(sr, r) == 0 {
                            ok_s1 = false;
                            break;
                        }
                        side1_factors.push((r, sr, e));
                    }
                }
                if ok_s1 && seen_abf.insert((surv.a, surv.b, m as u8)) {
                    let mrel = MnfsRelation {
                        field_idx: m as u8,
                        rel: JlRelation {
                            a: surv.a,
                            b: surv.b,
                            side0_factors: surv.side0_factors.clone(),
                            side1_factors,
                        },
                    };
                    per_field_cnt[m] += 1;
                    tracker.push_relation(&mrel);
                    rels.push(mrel);
                }
            }
        }

        if let Some(cap) = target_rels {
            if rels.len() >= cap {
                break;
            }
        } else if rels.len() >= min_raw {
            let (pr_r, pr_c, excess) = tracker.compute_excess();
            if verbose {
                let tot_sq: usize = cursors.iter().sum();
                eprintln!(
                    "[nfs-mnfs-s1bern] {:5.1}s | sq={} | raw rels: {:6} {:?} | pruned: {:6}x{:6} (excess {:+}) | {:.0} rels/s",
                    start.elapsed().as_secs_f64(),
                    tot_sq,
                    rels.len(),
                    per_field_cnt,
                    pr_r,
                    pr_c,
                    excess,
                    rels.len() as f64 / start.elapsed().as_secs_f64().max(1e-6),
                );
            }
            let excess_mult: f64 = std::env::var("DSARHO_EXCESS_MULT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0)
                .clamp(1.0, 3.0);
            let req_rows = if excess_mult > 1.05 {
                ((pr_c as f64) * excess_mult).ceil() as usize
            } else {
                pr_c.saturating_add(params.target_excess)
            };
            if pr_r >= req_rows && excess >= params.target_excess as isize && pr_r > num_schir + 10 {
                break;
            }
        }
        if !any_work {
            break;
        }
    }

    if target_rels.is_none() {
        let (_, _, final_excess) = tracker.compute_excess();
        if final_excess < 1 {
            return Err(format!(
                "MNFS-JL S1-Bern2St sieve exhausted special-qs with insufficient excess ({})",
                final_excess
            ));
        }
    }
    Ok(rels)
}

/// Multi-field recursive special-q lattice descent for ANY unknown `Side0Alg(r, s)` OR `MnfsSide(fk, r, s)`:
/// - `Side0Alg(r, s)`: tries descending against ALL `V` fields `g_0..g_{V-1}` (`V`x more smooth paths!)
/// - `MnfsSide(fk, r, s)`: descends on `(f, g_{fk})` using `gpu_engines[fk]`!
#[allow(clippy::too_many_arguments)]
fn descend_mnfs_ideal(
    target_key: IdealKey,
    pairs: &[JlPolyPair],
    f_deriv: &PolyI,
    g_derivs: &[PolyI],
    fbs: &[JlFactorBase],
    schir_f: &SchirokauerCtx,
    schir_gs: &[SchirokauerCtx],
    sm_offsets: &[usize],
    has_j0_per_field: &[bool],
    vlogs: &mut VlogMap,
    q: &BigUint,
    #[cfg(target_os = "macos")] gpu_engines: &[Option<crate::metal::sieve_gpu::MetalSieveEngine>],
    in_progress: &mut HashSet<IdealKey>,
    depth: usize,
) -> Result<BigUint, String> {
    if let Some(v) = vlogs.ideal_logs.get(&target_key) {
        return Ok(v.clone());
    }
    let (is_side0, fixed_fk, target_r, target_s) = match target_key {
        IdealKey::Side0Alg(r, s) => (true, None, r, s),
        IdealKey::MnfsSide(fk, r, s) => (false, Some(fk as usize), r, s),
        other => return Err(format!("MNFS descent unexpected key {:?}", other)),
    };
    if target_s == PROJ_ROOT {
        return Err(format!("cannot special-q descend projective ideal {:?}", target_key));
    }
    if depth > 8 || !in_progress.insert(target_key) {
        return Err(format!("MNFS descent depth/cycle limit on {:?}", target_key));
    }

    let q_u64 = q.to_u64();
    let lp_ref = fbs[0].lp_bound;
    let max_child_p = ((target_r as f64) * 0.85)
        .floor()
        .max(lp_ref as f64) as u64;
    let try_bounds = [
        (8192i64, 128usize, 6.0f64, max_child_p.min(lp_ref.max(target_r.saturating_sub(1))), 2usize),
        (16384, 256, 8.0, max_child_p.min(target_r.saturating_sub(1)), 2),
        (32768, 256, 10.0, target_r.saturating_sub(1), 3),
    ];

    let field_candidates: Vec<usize> = match fixed_fk {
        Some(fk) => vec![fk],
        None => (0..pairs.len()).collect(),
    };

    let ((u0_d, u1_d), (v0_d, v1_d)) = gauss_reduce_2d_skewed(target_r, target_s, pairs[0].skewness);

    for &(half_i, max_j, fudge, child_lp, child_max_lps) in &try_bounds {
        for &fk in &field_candidates {
            let pair = &pairs[fk];
            let fb = &fbs[fk];
            let g_deriv = &g_derivs[fk];

            let cands: Vec<(i64, u64)> = {
                #[cfg(target_os = "macos")]
                if let Some(ref engine) = gpu_engines[fk] {
                    engine
                        .sieve_single_descent_ideal(
                            target_r,
                            u0_d,
                            u1_d,
                            v0_d,
                            v1_d,
                            is_side0,
                            child_lp.max(fb.lp_bound),
                            child_max_lps as u32,
                            half_i,
                            max_j,
                        )
                        .unwrap_or_else(|_| {
                            sieve_jl_single_q_cpu(
                                target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                                child_lp.max(fb.lp_bound), child_max_lps,
                            )
                        })
                } else {
                    sieve_jl_single_q_cpu(
                        target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                        child_lp.max(fb.lp_bound), child_max_lps,
                    )
                }
                #[cfg(not(target_os = "macos"))]
                sieve_jl_single_q_cpu(
                    target_r, target_s, is_side0, pair, fb, half_i, max_j, fudge,
                    child_lp.max(fb.lp_bound), child_max_lps,
                )
            };

            for (a, b) in cands {
                let Some(rel) = verify_jl_candidate(
                    a,
                    b,
                    pair,
                    f_deriv,
                    g_deriv,
                    fb,
                    q_u64,
                    Some((is_side0, target_r)),
                    Some(child_lp.max(fb.lp_bound)),
                    Some(child_max_lps),
                ) else {
                    continue;
                };

                let mut target_exp = 0u32;
                let mut unknowns: Vec<IdealKey> = Vec::new();
                let mut bad = false;
                for &(r, s, e) in &rel.side0_factors {
                    let k = IdealKey::Side0Alg(r, s);
                    if k == target_key {
                        target_exp += e;
                    } else if !vlogs.ideal_logs.contains_key(&k) {
                        if r >= target_r {
                            bad = true;
                            break;
                        }
                        unknowns.push(k);
                    }
                }
                if bad || (is_side0 && target_exp != 1) {
                    continue;
                }
                for &(r, s, e) in &rel.side1_factors {
                    let k = IdealKey::MnfsSide(fk as u8, r, s);
                    if k == target_key {
                        target_exp += e;
                    } else if !vlogs.ideal_logs.contains_key(&k) {
                        if r >= target_r {
                            bad = true;
                            break;
                        }
                        unknowns.push(k);
                    }
                }
                if bad || target_exp != 1 {
                    continue;
                }
                let Some(lam_f) = schir_f.eval(a, b) else {
                    continue;
                };
                let Some(lam_g) = schir_gs[fk].eval(a, b) else {
                    continue;
                };

                // Recursively descend any smaller unknown ideals across all `V` fields!
                let mut ok_children = true;
                for &ck in &unknowns {
                    if descend_mnfs_ideal(
                        ck,
                        pairs,
                        f_deriv,
                        g_derivs,
                        fbs,
                        schir_f,
                        schir_gs,
                        sm_offsets,
                        has_j0_per_field,
                        vlogs,
                        q,
                        #[cfg(target_os = "macos")]
                        gpu_engines,
                        in_progress,
                        depth + 1,
                    )
                    .is_err()
                    {
                        ok_children = false;
                        break;
                    }
                }
                if !ok_children {
                    continue;
                }

                // Exact multi-field identity for `(f, g_{fk})`:
                //   sum_s0 (+e * x) + lam_f . w_f + x_{J_{fk}} - sum_s1 (e' * y_{fk}) - lam_{g_fk} . w_{g_fk} ≡ 0 (mod q)
                let mut sum_s0 = BigUint::zero();
                for &(r, s, e) in &rel.side0_factors {
                    let k = IdealKey::Side0Alg(r, s);
                    if k != target_key {
                        let v = &vlogs.ideal_logs[&k];
                        sum_s0 = sum_s0.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
                    }
                }
                for (j, lv) in lam_f.iter().enumerate() {
                    let w = &vlogs.schirokauer_weights[j];
                    sum_s0 = sum_s0.mod_add(&lv.mod_mul(w, q), q);
                }
                if has_j0_per_field[fk] {
                    if let Some(j0_log) =
                        vlogs.ideal_logs.get(&IdealKey::MnfsSide(fk as u8, ALG_J0_PRIME, 0))
                    {
                        sum_s0 = sum_s0.mod_add(j0_log, q);
                    }
                }

                let mut sum_s1 = BigUint::zero();
                for &(r, s, e) in &rel.side1_factors {
                    let k = IdealKey::MnfsSide(fk as u8, r, s);
                    if k != target_key {
                        let v = &vlogs.ideal_logs[&k];
                        sum_s1 = sum_s1.mod_add(&v.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
                    }
                }
                let sm_off = sm_offsets[fk];
                for (j, lv) in lam_g.iter().enumerate() {
                    let w = &vlogs.schirokauer_weights[sm_off + j];
                    sum_s1 = sum_s1.mod_add(&lv.mod_mul(w, q), q);
                }

                let target_log = if is_side0 {
                    sum_s1.mod_sub(&sum_s0, q)
                } else {
                    sum_s0.mod_sub(&sum_s1, q)
                };
                vlogs.ideal_logs.insert(target_key, target_log.clone());
                in_progress.remove(&target_key);
                return Ok(target_log);
            }
        }
    }

    in_progress.remove(&target_key);
    Err(format!("failed to descend MNFS ideal {:?}", target_key))
}

/// Compute virtual log of `target` in `F_p^*` via `2*d_f`-dim exact LLL `sqrt(p)` initial splitting
/// on shared `f(x)` followed by `V`-field recursive descent across `g_0..g_{V-1}`!
#[allow(clippy::too_many_arguments)]
fn mnfs_compute_target_vlog(
    target: &BigUint,
    g_gen: &BigUint,
    is_gen_itself: bool,
    p: &BigUint,
    q: &BigUint,
    set: &MnfsJlPolySet,
    pairs: &[JlPolyPair],
    f_deriv: &PolyI,
    g_derivs: &[PolyI],
    fbs: &[JlFactorBase],
    schir_f: &SchirokauerCtx,
    schir_gs: &[SchirokauerCtx],
    sm_offsets: &[usize],
    has_j0_per_field: &[bool],
    vlogs: &mut VlogMap,
    small_fast_divs: &[(u64, u64, u64)],
    pt_batcher: &ProductTreeBatcher,
    #[cfg(target_os = "macos")] gpu_engines: &[Option<crate::metal::sieve_gpu::MetalSieveEngine>],
    threads: usize,
    seed: u64,
    verbose: bool,
) -> Result<(BigUint, u64), String> {
    let start = Instant::now();
    let d_f = set.d_f;
    let dim = 2 * d_f;
    let r_mod_p = &set.root_mod_p;

    let mut r_pows = Vec::with_capacity(d_f);
    let mut rp = BigUint::one();
    for _ in 0..d_f {
        r_pows.push(rp.clone());
        rp = rp.mod_mul(r_mod_p, p);
    }

    let lp_ref = fbs[0].lp_bound;
    let smooth_bound = if p.bit_len() <= 130 {
        (lp_ref * 8).max(500_000)
    } else if p.bit_len() <= 190 {
        (lp_ref * 40).max(10_000_000)
    } else {
        (lp_ref * 160).max(100_000_000).min(2_000_000_000)
    };
    let sb_bits = (64 - smooth_bound.leading_zeros()) as usize;
    let found = Arc::new(AtomicBool::new(false));
    let winner: Arc<Mutex<Option<(u64, PolyI, PolyI, Vec<(u64, u64, u32)>, Vec<(u64, u64, u32)>)>>> =
        Arc::new(Mutex::new(None));

    let n_threads = threads.max(1);
    let max_k_per_thread = 1024u64;

    thread::scope(|s| {
        for tid in 0..n_threads {
            let found = Arc::clone(&found);
            let winner = Arc::clone(&winner);
            let r_pows = &r_pows;
            s.spawn(move || {
                let mut rng = Rng::from_seed(
                    seed ^ 0x4D4E_DE5C_0001 ^ (tid as u64).wrapping_mul(0x9E37_79B9),
                );
                let mut batch: Vec<(u64, BigUint, PolyI, PolyI, BigUint, BigUint)> =
                    Vec::with_capacity(12);

                let flush_batch =
                    |batch: &mut Vec<(u64, BigUint, PolyI, PolyI, BigUint, BigUint)>| -> bool {
                        if batch.is_empty() || found.load(Ordering::Relaxed) {
                            batch.clear();
                            return found.load(Ordering::Relaxed);
                        }
                        let mut res_flat = Vec::with_capacity(batch.len() * 2);
                        for (_, _, _, _, ra, rb) in batch.iter() {
                            res_flat.push(ra.clone());
                            res_flat.push(rb.clone());
                        }
                        let residues = pt_batcher.batch_smooth_residues(&res_flat);
                        for (idx, (k_cand, z_cand, a_poly, b_poly, _, _)) in
                            batch.drain(..).enumerate()
                        {
                            if found.load(Ordering::Relaxed) {
                                return true;
                            }
                            let (sm_a, rc_a) = residues[2 * idx].clone();
                            let (sm_b, rc_b) = residues[2 * idx + 1].clone();
                            let rough_ok = |rc: &BigUint| -> bool {
                                if rc.is_one() {
                                    return true;
                                }
                                if rc.bit_len() > sb_bits * 3 + 12 {
                                    return false;
                                }
                                if let Some(r64) = rc.to_u64() {
                                    !(r64 > smooth_bound && is_prime_u64(r64))
                                } else {
                                    !crate::is_probable_prime(rc)
                                }
                            };
                            if !rough_ok(&rc_a) || !rough_ok(&rc_b) {
                                continue;
                            }
                            let b_eval = b_poly.eval_mod_big(r_mod_p, p);
                            if b_eval.is_zero()
                                || a_poly.eval_mod_big(r_mod_p, p) != z_cand.mod_mul(&b_eval, p)
                            {
                                continue;
                            }
                            let Some(a_ideals) = factor_jl_element_ideals_prescreened(
                                &a_poly,
                                &set.f,
                                f_deriv,
                                q,
                                smooth_bound,
                                small_fast_divs,
                                sm_a,
                                rc_a,
                            ) else {
                                continue;
                            };
                            let Some(b_ideals) = factor_jl_element_ideals_prescreened(
                                &b_poly,
                                &set.f,
                                f_deriv,
                                q,
                                smooth_bound,
                                small_fast_divs,
                                sm_b,
                                rc_b,
                            ) else {
                                continue;
                            };
                            if !found.swap(true, Ordering::AcqRel) {
                                *winner.lock().unwrap() =
                                    Some((k_cand, a_poly, b_poly, a_ideals, b_ideals));
                            }
                            return true;
                        }
                        false
                    };

                let k0 = if is_gen_itself {
                    (tid as u64) * max_k_per_thread + 1
                } else {
                    1 + (rng.next_u64() % 1_000_000_000)
                };
                let gk0 = g_gen.mod_pow(&BigUint::from_u64(k0), p);
                let mut z = if is_gen_itself {
                    gk0
                } else {
                    target.mod_mul(&gk0, p)
                };

                for step in 0..max_k_per_thread {
                    if found.load(Ordering::Relaxed) {
                        return;
                    }
                    let k = k0 + step;
                    if step > 0 {
                        z = z.mod_mul(g_gen, p);
                    }
                    let mut basis = vec![vec![BigInt::zero(); dim]; dim];
                    basis[0][0] = BigInt::from_biguint(p.clone());
                    for i in 1..d_f {
                        basis[i][0] = BigInt::from_parts(true, r_pows[i].clone());
                        basis[i][i] = BigInt::one();
                    }
                    for j in 0..d_f {
                        let zr = z.mod_mul(&r_pows[j], p);
                        basis[d_f + j][0] = BigInt::from_biguint(zr);
                        basis[d_f + j][d_f + j] = BigInt::one();
                    }
                    lll_reduce_fast(&mut basis, 99, 100);

                    let mut cand_vecs: Vec<Vec<BigInt>> = Vec::with_capacity(dim + 6);
                    for row in &basis {
                        cand_vecs.push(row.clone());
                    }
                    if dim >= 2 {
                        cand_vecs.push((0..dim).map(|c| basis[0][c].add(&basis[1][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[0][c].sub(&basis[1][c])).collect());
                    }
                    if dim >= 3 {
                        cand_vecs.push((0..dim).map(|c| basis[0][c].add(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[0][c].sub(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[1][c].add(&basis[2][c])).collect());
                        cand_vecs.push((0..dim).map(|c| basis[1][c].sub(&basis[2][c])).collect());
                    }

                    for row in &cand_vecs {
                        if found.load(Ordering::Relaxed) {
                            return;
                        }
                        let a_poly = PolyI::new(row[0..d_f].to_vec());
                        let b_poly = PolyI::new(row[d_f..dim].to_vec());
                        if a_poly.coeffs.iter().all(|c| c.is_zero())
                            || b_poly.coeffs.iter().all(|c| c.is_zero())
                        {
                            continue;
                        }
                        if !set.f.is_monic() && a_poly.degree() != b_poly.degree() {
                            continue;
                        }
                        let res_a = poly_bigint_resultant(&set.f, &a_poly).mag;
                        if res_a.is_zero() {
                            continue;
                        }
                        let res_b = poly_bigint_resultant(&set.f, &b_poly).mag;
                        if res_b.is_zero() {
                            continue;
                        }
                        batch.push((k, z.clone(), a_poly, b_poly, res_a, res_b));
                        if batch.len() >= 8 && flush_batch(&mut batch) {
                            return;
                        }
                    }
                }
                let _ = flush_batch(&mut batch);
            });
        }
    });

    let Some((k_used, a_poly, b_poly, a_ideals, b_ideals)) = winner.lock().unwrap().take() else {
        return Err("MNFS 2d_f-dim LLL initial splitting failed to smooth target".to_string());
    };
    let max_p = a_ideals
        .iter()
        .chain(b_ideals.iter())
        .map(|&(r, _, _)| r)
        .max()
        .unwrap_or(1);
    if verbose {
        eprintln!(
            "[nfs-mnfs-descent] LLL({}D) smoothed {} in {:.3}s (max prime: {}, {}+{} ideals)",
            dim,
            if is_gen_itself { "generator g" } else { "target y" },
            start.elapsed().as_secs_f64(),
            max_p,
            a_ideals.len(),
            b_ideals.len(),
        );
    }

    let lam_a = schir_f
        .eval_poly(&a_poly.coeffs)
        .ok_or("Schirokauer map failed on MNFS initial split A(alpha_f)")?;
    let lam_b = schir_f
        .eval_poly(&b_poly.coeffs)
        .ok_or("Schirokauer map failed on MNFS initial split B(alpha_f)")?;

    let mut in_prog = HashSet::new();
    let mut eval_side0_elem =
        |ideals: &[(u64, u64, u32)], lams: &[BigUint]| -> Result<BigUint, String> {
            let mut acc = BigUint::zero();
            for &(r, s, e) in ideals {
                let k = IdealKey::Side0Alg(r, s);
                let vlog = if let Some(v) = vlogs.ideal_logs.get(&k) {
                    v.clone()
                } else {
                    descend_mnfs_ideal(
                        k,
                        pairs,
                        f_deriv,
                        g_derivs,
                        fbs,
                        schir_f,
                        schir_gs,
                        sm_offsets,
                        has_j0_per_field,
                        vlogs,
                        q,
                        #[cfg(target_os = "macos")]
                        gpu_engines,
                        &mut in_prog,
                        0,
                    )?
                };
                acc = acc.mod_add(&vlog.mod_mul(&BigUint::from_u64(e as u64).rem(q), q), q);
            }
            for (j, lv) in lams.iter().enumerate() {
                let w = &vlogs.schirokauer_weights[j];
                acc = acc.mod_add(&lv.mod_mul(w, q), q);
            }
            Ok(acc)
        };

    let va = eval_side0_elem(&a_ideals, &lam_a)?;
    let vb = eval_side0_elem(&b_ideals, &lam_b)?;
    Ok((va.mod_sub(&vb, q), k_used))
}

/// Full end-to-end **Multiple Number Field Sieve `MNFS-JL(d_f, d_g; V)`** Discrete Logarithm Solver!
pub fn solve_dlp_nfs_mnfs(
    p: &BigUint,
    g_in: &BigUint,
    q: &BigUint,
    y_in: &BigUint,
    cfg: &NfsConfig,
) -> Result<NfsResult, String> {
    let total_start = Instant::now();
    let g_gen = g_in.rem(p);
    let y = y_in.rem(p);
    if y.is_one() {
        return Ok(NfsResult {
            x: BigUint::zero(),
            elapsed: total_start.elapsed(),
            poly_degree: 0,
            raw_relations: 0,
            core_rows: 0,
            core_cols: 0,
            vlogs_recovered: 0,
            sieve_time: Duration::ZERO,
            filter_time: Duration::ZERO,
            linalg_time: Duration::ZERO,
            descent_time: Duration::ZERO,
        });
    }
    if y == g_gen {
        return Ok(NfsResult {
            x: BigUint::one(),
            elapsed: total_start.elapsed(),
            poly_degree: 0,
            raw_relations: 0,
            core_rows: 0,
            core_cols: 0,
            vlogs_recovered: 0,
            sieve_time: Duration::ZERO,
            filter_time: Duration::ZERO,
            linalg_time: Duration::ZERO,
            descent_time: Duration::ZERO,
        });
    }

    // Stage 1: Multi-Field Barbulescu-Pierrot `MNFS-JL(d_f, d_g; V)` Polynomial Selection!
    let t_poly = Instant::now();
    let (d_f, d_g) = choose_mnfs_degrees(p.bit_len(), cfg.degree, cfg.use_s1_bernstein);
    let v_count = cfg.mnfs_v.clamp(2, d_g + 1);
    let set = select_mnfs_jl_poly_set_deep(p, Some(q), d_f, d_g, v_count, cfg.seed, cfg.poly_secs)?;
    if cfg.verbose {
        let lc_f = set.f.coeffs[d_f].mag.to_u64().unwrap_or(1);
        eprintln!(
            "[nfs-mnfs-poly] selected MNFS-JL({},{}; V={}) in {:.3}s | ||f||={}b (lc={}), ||g||={:?}b | alpha=({:+.2}; {:?}) | E_constFB={:.2e} ({:.2}x vs single) | skew={:.1}",
            d_f,
            d_g,
            v_count,
            t_poly.elapsed().as_secs_f64(),
            set.max_f_bits,
            lc_f,
            set.max_g_bits,
            set.alpha_f,
            set.alpha_gs.iter().map(|a| (a * 100.0).round() / 100.0).collect::<Vec<_>>(),
            set.murphy_e_mnfs_const_fb,
            set.murphy_e_mnfs_const_fb / set.murphy_e_single_best.max(1e-300),
            set.skewness,
        );
    }

    // Stage 2: `(1 + V)` Exact Unit-Rank Schirokauer Contexts!
    let schir_f = SchirokauerCtx::new(&set.f, q)?;
    let mut schir_gs = Vec::with_capacity(v_count);
    let mut sm_offsets = Vec::with_capacity(v_count);
    let mut sm_cursor = schir_f.num_maps;
    for g_poly in &set.g_polys {
        let sg = SchirokauerCtx::new(g_poly, q)?;
        sm_offsets.push(sm_cursor);
        sm_cursor += sg.num_maps;
        schir_gs.push(sg);
    }
    let total_schir = sm_cursor;
    if cfg.verbose {
        let g_maps: Vec<usize> = schir_gs.iter().map(|s| s.num_maps).collect();
        eprintln!(
            "[nfs-mnfs-schir] {}+{:?}={} exact unit-rank Schirokauer maps (f: r1={},r2={})",
            schir_f.num_maps, g_maps, total_schir, schir_f.r1, schir_f.r2,
        );
    }

    // Build `V` lightweight paired views + constant-total-FB `JlFactorBase`s (`B_k = B_1 / V`)!
    let mut params = SieveParams::for_bits(p.bit_len());
    params.use_lattice = true;
    if params.lattice_j == 0 {
        params.lattice_j = 128;
    }
    if let Some(b) = cfg.fb_bound {
        params.b_rat = b;
        params.b_alg = b;
    } else if p.bit_len() >= 400 {
        params.b_alg = params.b_alg.max(params.b_rat.saturating_mul(3));
    } else if p.bit_len() >= 220 {
        params.b_alg = params.b_alg.max(params.b_rat.saturating_mul(2));
    }
    if let Some(lp) = cfg.lp_bound {
        params.lp_bound = lp;
    }
    let b0 = params.b_rat;
    let b_k = (params.b_alg / (v_count as u64)).max(1_800);

    let f_deriv = set.f.derivative();
    let mut pairs = Vec::with_capacity(v_count);
    let mut g_derivs = Vec::with_capacity(v_count);
    let mut fbs = Vec::with_capacity(v_count);
    let mut has_j0_per_field = Vec::with_capacity(v_count);
    for (k, g_poly) in set.g_polys.iter().enumerate() {
        let pair_k = JlPolyPair {
            f: set.f.clone(),
            g: g_poly.clone(),
            root_mod_p: set.root_mod_p.clone(),
            d_f,
            d_g,
            alpha_f: set.alpha_f,
            alpha_g: set.alpha_gs[k],
            skewness: set.skewness,
            murphy_e: set.murphy_e_mnfs_const_fb,
            max_f_bits: set.max_f_bits,
            max_g_bits: set.max_g_bits[k],
            avg_norm_product_bits: 0.0,
        };
        let fb_k = JlFactorBase::build(
            &pair_k,
            q,
            b0,
            b_k,
            params.lp_bound,
            params.max_lps,
            params.log_scale,
        );
        has_j0_per_field.push(!set.f.is_monic() || !g_poly.is_monic());
        g_derivs.push(g_poly.derivative());
        fbs.push(fb_k);
        pairs.push(pair_k);
    }
    if cfg.verbose {
        let s1_counts: Vec<usize> = fbs.iter().map(|fb| fb.side1_ideals.len()).collect();
        let s1_sum: usize = s1_counts.iter().sum();
        eprintln!(
            "[nfs-mnfs-fb]   B_0={}, B_k={} (x{}), LP={} ({}-LP) | {} side0(f) + {:?} (= {}) side1(g_k) = {} total ideals",
            b0,
            b_k,
            v_count,
            params.lp_bound,
            params.max_lps,
            fbs[0].side0_ideals.len(),
            s1_counts,
            s1_sum,
            fbs[0].side0_ideals.len() + s1_sum,
        );
    }

    // Build `V` Metal GPU sieve engines sharing our cached `MTLBinaryArchive` PSOs (~2 ms total!)
    #[cfg(target_os = "macos")]
    let gpu_engines: Vec<Option<crate::metal::sieve_gpu::MetalSieveEngine>> =
        if crate::metal::is_gpu_enabled() && fbs[0].total_size() >= 400 {
            (0..v_count)
                .map(|k| {
                    crate::metal::sieve_gpu::MetalSieveEngine::new_dual_poly_with_pows(
                        &pairs[k].f,
                        &pairs[k].g,
                        &fbs[k].side0_ideals,
                        &fbs[k].side0_proj_primes,
                        &fbs[k].side0_prime_pows,
                        &fbs[k].side1_ideals,
                        &fbs[k].side1_proj_primes,
                        &fbs[k].side1_prime_pows,
                        fbs[k].log_scale,
                    )
                    .ok()
                })
                .collect()
        } else {
            (0..v_count).map(|_| None).collect()
        };

    // Stage 3: Multi-Field Relation Collection (Dual-Poly GPU or Shared-Tree S1-Bern2St!)
    let t_sieve = Instant::now();
    let rels = if cfg.use_s1_bernstein {
        collect_mnfs_relations_s1_bernstein(
            &pairs,
            &f_deriv,
            &g_derivs,
            &fbs,
            q,
            &params,
            total_schir,
            &has_j0_per_field,
            cfg.q_shard,
            cfg.target_rels,
            #[cfg(target_os = "macos")]
            &gpu_engines,
            cfg.threads,
            cfg.verbose,
        )?
    } else {
        collect_mnfs_relations_dual(
            &pairs,
            &f_deriv,
            &g_derivs,
            &fbs,
            q,
            &params,
            total_schir,
            &has_j0_per_field,
            cfg.q_shard,
            cfg.target_rels,
            #[cfg(target_os = "macos")]
            &gpu_engines,
            cfg.threads,
            cfg.verbose,
        )?
    };
    let sieve_time = t_sieve.elapsed();
    let raw_relations = rels.len();

    // Stage 4: Pre-Schirokauer Singleton Pruning + `(1 + V)`-Field SM + Shared Cavallar SGE!
    let t_filter = Instant::now();
    let fb_keep_bound = b0.max(b_k).max(100_000);
    let rels = prune_mnfs_before_schirokauer(rels, fb_keep_bound);
    let all_ab: Vec<(i64, u64)> = rels.iter().map(|m| (m.rel.a, m.rel.b)).collect();
    let sf_res = schir_f.eval_batch(&all_ab, cfg.threads);

    // Evaluate each field `g_k`'s Schirokauer maps ONLY on field `k`'s relations (zero wasted SM work!)
    let mut sg_res: Vec<Option<Vec<BigUint>>> = vec![None; rels.len()];
    for fk in 0..v_count {
        let idxs: Vec<usize> = rels
            .iter()
            .enumerate()
            .filter_map(|(i, m)| if m.field_idx as usize == fk { Some(i) } else { None })
            .collect();
        if idxs.is_empty() {
            continue;
        }
        let ab_k: Vec<(i64, u64)> = idxs.iter().map(|&i| all_ab[i]).collect();
        let res_k = schir_gs[fk].eval_batch(&ab_k, cfg.threads);
        for (pos, r_opt) in res_k.into_iter().enumerate() {
            sg_res[idxs[pos]] = r_opt;
        }
    }
    if cfg.verbose {
        eprintln!(
            "[nfs-mnfs-filter] pre-pruned {} -> {} rels; computed (1+{})-field SM ({} maps) in {:.2}s",
            raw_relations,
            rels.len(),
            v_count,
            total_schir,
            t_filter.elapsed().as_secs_f64()
        );
    }

    let mut ideal_to_id: HashMap<IdealKey, usize> = HashMap::with_capacity(rels.len() * 2);
    let mut id_to_ideal: Vec<IdealKey> = Vec::with_capacity(rels.len() * 2);
    let mut intern = |key: IdealKey| -> usize {
        *ideal_to_id.entry(key).or_insert_with(|| {
            let id = id_to_ideal.len();
            id_to_ideal.push(key);
            id
        })
    };
    let mut j0_ids: Vec<Option<usize>> = Vec::with_capacity(v_count);
    for (fk, &has_j0) in has_j0_per_field.iter().enumerate() {
        j0_ids.push(if has_j0 {
            Some(intern(IdealKey::MnfsSide(fk as u8, ALG_J0_PRIME, 0)))
        } else {
            None
        });
    }
    for (idx, mrel) in rels.iter().enumerate() {
        if sf_res[idx].is_none() || sg_res[idx].is_none() {
            continue;
        }
        let fk = mrel.field_idx;
        for &(r, s, _) in &mrel.rel.side0_factors {
            intern(IdealKey::Side0Alg(r, s));
        }
        for &(r, s, _) in &mrel.rel.side1_factors {
            intern(IdealKey::MnfsSide(fk, r, s));
        }
    }
    let num_ideals = id_to_ideal.len();
    let exp_cache = crate::nfs::filter::SmallExpCache::new(q);
    let mut raw_row: Vec<(usize, BigUint)> = Vec::with_capacity(64);
    let mut rows: Vec<SparseRow> = Vec::with_capacity(rels.len());
    for (idx, mrel) in rels.iter().enumerate() {
        let (Some(lf), Some(lg)) = (&sf_res[idx], &sg_res[idx]) else {
            continue;
        };
        let fk = mrel.field_idx as usize;
        let sm_off = sm_offsets[fk];
        raw_row.clear();
        // Side 0 (`f`) ideals: +e
        for &(r, s, e) in &mrel.rel.side0_factors {
            let cid = ideal_to_id[&IdealKey::Side0Alg(r, s)];
            exp_cache.push_pos(&mut raw_row, cid, e, q);
        }
        // Side 0 Schirokauer: +lam_f[j]
        for (j, lv) in lf.iter().enumerate() {
            if !lv.is_zero() {
                raw_row.push((num_ideals + j, lv.clone()));
            }
        }
        // Per-field denominator ideal `log(J_{g_k} / J_f)`: +1
        if let Some(j0c) = j0_ids[fk] {
            exp_cache.push_pos(&mut raw_row, j0c, 1, q);
        }
        // Side 1 (`g_k`) ideals: -e'
        for &(r, s, e) in &mrel.rel.side1_factors {
            let cid = ideal_to_id[&IdealKey::MnfsSide(mrel.field_idx, r, s)];
            exp_cache.push_neg(&mut raw_row, cid, e, q);
        }
        // Field `g_k` Schirokauer: -lam_{g_k}[j]
        for (j, lv) in lg.iter().enumerate() {
            if !lv.is_zero() {
                raw_row.push((num_ideals + sm_off + j, q.sub(lv)));
            }
        }

        let row = crate::nfs::filter::finalize_flat_sparse_row(&mut raw_row, q);
        if !row.is_empty() {
            rows.push(row);
        }
    }

    let sys = filter_and_merge_rows(rows, id_to_ideal, total_schir, q, t_filter, cfg.verbose)?;
    let filter_time = t_filter.elapsed();
    let core_rows = sys.core_rows.len();
    let core_cols = sys.num_core_cols;

    // Stage 5: Shared Metal GPU Block Wiedemann (`--bw-shard`/`--bw-merge` supported!)
    let t_linalg = Instant::now();
    let core_kernel = find_right_kernel_with_mode(
        &sys.core_rows,
        sys.num_core_cols,
        q,
        cfg.threads,
        cfg.seed,
        &cfg.bw_mode,
        cfg.verbose,
    )?;
    if matches!(cfg.bw_mode, BwShardMode::ComputeShard { .. }) {
        return Ok(NfsResult {
            x: BigUint::zero(),
            elapsed: total_start.elapsed(),
            poly_degree: d_f,
            raw_relations,
            core_rows,
            core_cols,
            vlogs_recovered: 0,
            sieve_time,
            filter_time,
            linalg_time: t_linalg.elapsed(),
            descent_time: Duration::ZERO,
        });
    }
    let mut vlogs = reconstruct_vlogs(&sys, &core_kernel, q)?;
    let linalg_time = t_linalg.elapsed();
    let vlogs_recovered = vlogs.ideal_logs.len();
    if cfg.verbose {
        eprintln!(
            "[nfs-mnfs-vlogs] reconstructed & verified {} (1+{})-field virtual logs in {:.3}s",
            vlogs_recovered,
            v_count,
            linalg_time.as_secs_f64()
        );
    }

    // Stage 6: `2*d_f`-Dim Exact LLL `sqrt(p)` Initial Splitting on `f` + `V`-Field Recursive Descent!
    let t_descent = Instant::now();
    let descent_small_p = sieve_primes(b0.max(4096));
    let descent_fast_divs = build_fast_div_table(&descent_small_p);
    let descent_pt_batcher = ProductTreeBatcher::new(&descent_small_p);

    let (vg_k, kg) = mnfs_compute_target_vlog(
        &g_gen,
        &g_gen,
        true,
        p,
        q,
        &set,
        &pairs,
        &f_deriv,
        &g_derivs,
        &fbs,
        &schir_f,
        &schir_gs,
        &sm_offsets,
        &has_j0_per_field,
        &mut vlogs,
        &descent_fast_divs,
        &descent_pt_batcher,
        #[cfg(target_os = "macos")]
        &gpu_engines,
        cfg.threads,
        cfg.seed ^ 0x1111_4D4E,
        cfg.verbose,
    )?;
    let (gg, inv_kg) = BigUint::from_u64(kg).rem(q).ext_gcd_mod(q);
    if !gg.is_one() || vg_k.is_zero() {
        return Err("MNFS generator virtual log is zero or non-invertible mod q".to_string());
    }
    let vlog_g = vg_k.mod_mul(&inv_kg, q);

    let (vy_k, ky) = mnfs_compute_target_vlog(
        &y,
        &g_gen,
        false,
        p,
        q,
        &set,
        &pairs,
        &f_deriv,
        &g_derivs,
        &fbs,
        &schir_f,
        &schir_gs,
        &sm_offsets,
        &has_j0_per_field,
        &mut vlogs,
        &descent_fast_divs,
        &descent_pt_batcher,
        #[cfg(target_os = "macos")]
        &gpu_engines,
        cfg.threads,
        cfg.seed ^ 0x2222_4D4E,
        cfg.verbose,
    )?;
    let ky_vg = BigUint::from_u64(ky).rem(q).mod_mul(&vlog_g, q);
    let vlog_y = vy_k.mod_sub(&ky_vg, q);

    let (gv, inv_vg) = vlog_g.ext_gcd_mod(q);
    if !gv.is_one() {
        return Err("MNFS vlog(g) not invertible mod q".to_string());
    }
    let x = vlog_y.mod_mul(&inv_vg, q);
    if g_gen.mod_pow(&x, p) != y {
        return Err("MNFS recovered x failed verification g^x ≡ y (mod p)!".to_string());
    }
    let descent_time = t_descent.elapsed();

    Ok(NfsResult {
        x,
        elapsed: total_start.elapsed(),
        poly_degree: d_f,
        raw_relations,
        core_rows,
        core_cols,
        vlogs_recovered,
        sieve_time,
        filter_time,
        linalg_time,
        descent_time,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_dsa_instance;

    #[test]
    fn test_nfs_end_to_end_mnfs_jl_full_q() {
        // Genuine 104-bit p, 102-bit prime q solved end-to-end with 3-field MNFS-JL(3,2; V=3)!
        let (p, g, q, x_true, y) = generate_dsa_instance(104, 102, 0x4D4E_4653_2026);
        let cfg = NfsConfig {
            threads: 4,
            seed: 42,
            verbose: false,
            use_mnfs: true,
            mnfs_v: 3,
            ..NfsConfig::default()
        };
        let res = solve_dlp_nfs_mnfs(&p, &g, &q, &y, &cfg)
            .expect("MNFS-JL(3,2; V=3) end-to-end solve failed");
        assert_eq!(g.mod_pow(&res.x, &p), y, "MNFS recovered x failed g^x ≡ y (mod p)");
        assert_eq!(res.x, x_true, "MNFS recovered exact hidden x");
    }

    #[test]
    fn test_nfs_end_to_end_mnfs_jl_s1_bernstein_shared_tree() {
        // Genuine 96-bit p, 94-bit prime q solved end-to-end with MNFS-JL(3,2; V=3) x Shared-Tree S1-Bern2St!
        let (p, g, q, x_true, y) = generate_dsa_instance(96, 94, 0x4D4E_51BE_2026);
        let cfg = NfsConfig {
            threads: 4,
            seed: 77,
            verbose: false,
            use_mnfs: true,
            use_s1_bernstein: true,
            mnfs_v: 3,
            ..NfsConfig::default()
        };
        let res = solve_dlp_nfs_mnfs(&p, &g, &q, &y, &cfg)
            .expect("MNFS-JL x S1-Bern2St shared-tree solve failed");
        assert_eq!(g.mod_pow(&res.x, &p), y, "MNFS-S1Bern recovered x failed g^x ≡ y (mod p)");
        assert_eq!(res.x, x_true, "MNFS-S1Bern recovered exact hidden x");
    }
}
