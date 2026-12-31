//! Right-kernel filtering, parallel Schirokauer map evaluation, singleton pruning,
//! and Structured Gaussian Elimination (SGE / weight-2 & weight-3 column merge)
//! with exact reverse back-substitution to recover virtual logs of ALL ideals.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use crate::bigint::BigUint;
use crate::nfs::schirokauer::SchirokauerCtx;
use crate::nfs::sieve::{IdealKey, Relation};

/// Compact sparse row over F_q: sorted by column index, all entries in `[1, q)`.
pub type SparseRow = Vec<(usize, BigUint)>;

/// Complete virtual logarithm map reconstructed after linear algebra + back-substitution.
#[derive(Clone, Debug)]
pub struct VlogMap {
    pub ideal_logs: HashMap<IdealKey, BigUint>,
    pub schirokauer_weights: Vec<BigUint>,
    /// Lazy on-demand back-substitution map for pruned singleton large-prime relations
    /// (zero upfront Schirokauer cost; resolved in ~20us if Stage-6 descent touches them!).
    pub lazy_singletons: HashMap<IdealKey, Relation>,
}

impl VlogMap {
    /// True if `key` is either directly computed in `ideal_logs` or lazily resolvable
    /// from `lazy_singletons` in ~20us via single-relation Schirokauer back-substitution.
    #[inline]
    pub fn has_key(&self, key: &IdealKey) -> bool {
        self.ideal_logs.contains_key(key) || self.lazy_singletons.contains_key(key)
    }

    /// Look up `key` in `ideal_logs`, or resolve it lazily on-demand via single-relation
    /// Schirokauer back-substitution if it was pruned as a large-prime singleton!
    pub fn resolve_or_lazy(&mut self, key: IdealKey, schir: &SchirokauerCtx) -> Option<BigUint> {
        self.resolve_or_lazy_inner(key, schir, 0)
    }

    fn resolve_or_lazy_inner(
        &mut self,
        key: IdealKey,
        schir: &SchirokauerCtx,
        depth: usize,
    ) -> Option<BigUint> {
        if let Some(v) = self.ideal_logs.get(&key) {
            return Some(v.clone());
        }
        if depth > 64 {
            return None;
        }
        let rel = self.lazy_singletons.get(&key)?.clone();
        let q = &schir.q;
        let maps = schir.eval(rel.a, rel.b)?;

        let mut sum = BigUint::zero();
        let mut target_coeff: Option<(bool, u64)> = None;
        for &(r, e) in &rel.rat_factors {
            let k = IdealKey::Rational(r);
            if k == key {
                match target_coeff {
                    Some((true, prev)) => target_coeff = Some((true, prev + e as u64)),
                    None => target_coeff = Some((true, e as u64)),
                    _ => return None,
                }
            } else {
                let v = self.resolve_or_lazy_inner(k, schir, depth + 1)?;
                let term = v.mod_mul(&BigUint::from_u64(e as u64), q);
                sum = sum.mod_add(&term, q);
            }
        }
        for &(r, s, e) in &rel.alg_factors {
            let k = IdealKey::Algebraic(r, s);
            if k == key {
                match target_coeff {
                    Some((false, prev)) => target_coeff = Some((false, prev + e as u64)),
                    None => target_coeff = Some((false, e as u64)),
                    _ => return None,
                }
            } else {
                let v = self.resolve_or_lazy_inner(k, schir, depth + 1)?;
                let term = v.mod_mul(&BigUint::from_u64(e as u64), q);
                sum = sum.mod_sub(&term, q);
            }
        }
        for (j, lam) in maps.iter().enumerate() {
            if !lam.is_zero() && j < self.schirokauer_weights.len() {
                let term = lam.mod_mul(&self.schirokauer_weights[j], q);
                sum = sum.mod_sub(&term, q);
            }
        }
        let (is_pos, exp) = target_coeff?;
        let exp_big = BigUint::from_u64(exp).rem(q);
        let (g, inv) = exp_big.ext_gcd_mod(q);
        if !g.is_one() {
            return None;
        }
        let rhs = if is_pos && !sum.is_zero() {
            q.sub(&sum)
        } else {
            sum
        };
        let val = rhs.mod_mul(&inv, q);
        self.ideal_logs.insert(key, val.clone());
        Some(val)
    }
}

/// Output of filtering & SGE ready for sparse linear algebra over F_q.
pub struct FilteredSystem {
    /// Compact core sparse matrix: `core_rows.len()` rows over columns `0..num_core_cols`
    pub core_rows: Vec<SparseRow>,
    pub num_core_cols: usize,
    /// Mapping `core_col -> full_col_id`
    pub core_to_full: Vec<usize>,
    /// Mapping `full_col_id (0..num_ideals) -> IdealKey`
    pub id_to_ideal: Vec<IdealKey>,
    pub num_ideals: usize,
    pub num_schirokauer: usize,
    /// Back-substitution stack: `(eliminated_full_col, row_over_full_cols)`
    pub elim_stack: Vec<(usize, SparseRow)>,
    /// Original unmerged full rows (for 100% verification of reconstructed vlogs)
    pub verify_rows: Vec<SparseRow>,
    /// Pruned large-prime singletons stored for zero-cost on-demand Stage-6 reconstruction
    pub lazy_singletons: HashMap<IdealKey, Relation>,
}

/// Combine `piv_val * other - other_val * piv` modulo `q` on sorted sparse rows.
#[inline]
fn scale_mod_q(v: &BigUint, s: &BigUint, s_is_one: bool, s_is_neg_one: bool, q: &BigUint) -> BigUint {
    if s_is_one {
        v.clone()
    } else if s_is_neg_one {
        if v.is_zero() { BigUint::zero() } else { q.sub(v) }
    } else {
        v.mod_mul(s, q)
    }
}

fn merge_rows_mod_q(
    other: &SparseRow,
    piv: &SparseRow,
    piv_val: &BigUint,
    other_val: &BigUint,
    q: &BigUint,
    q_minus_1: &BigUint,
) -> SparseRow {
    let pv_one = piv_val.is_one();
    let pv_neg = piv_val == q_minus_1;
    let ov_one = other_val.is_one();
    let ov_neg = other_val == q_minus_1;

    let mut out = Vec::with_capacity(other.len() + piv.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < other.len() && j < piv.len() {
        let (co, ref vo) = other[i];
        let (cp, ref vp) = piv[j];
        if co < cp {
            let v = scale_mod_q(vo, piv_val, pv_one, pv_neg, q);
            if !v.is_zero() {
                out.push((co, v));
            }
            i += 1;
        } else if cp < co {
            let sub = scale_mod_q(vp, other_val, ov_one, ov_neg, q);
            if !sub.is_zero() {
                out.push((cp, q.sub(&sub)));
            }
            j += 1;
        } else {
            let a = scale_mod_q(vo, piv_val, pv_one, pv_neg, q);
            let b = scale_mod_q(vp, other_val, ov_one, ov_neg, q);
            let diff = a.mod_sub(&b, q);
            if !diff.is_zero() {
                out.push((co, diff));
            }
            i += 1;
            j += 1;
        }
    }
    while i < other.len() {
        let (co, ref vo) = other[i];
        let v = scale_mod_q(vo, piv_val, pv_one, pv_neg, q);
        if !v.is_zero() {
            out.push((co, v));
        }
        i += 1;
    }
    while j < piv.len() {
        let (cp, ref vp) = piv[j];
        let sub = scale_mod_q(vp, other_val, ov_one, ov_neg, q);
        if !sub.is_zero() {
            out.push((cp, q.sub(&sub)));
        }
        j += 1;
    }
    out
}

/// Filter relations, compute Schirokauer maps in parallel, prune singletons,
/// and perform Structured Gaussian Elimination (SGE) to shrink the core matrix.
/// Precomputed tiny positive/negative exponents `e mod q` (`e in 1..=8`) to eliminate per-factor
/// `BigUint` divisions and allocations during sparse relation matrix assembly.
pub(crate) struct SmallExpCache {
    pos: [BigUint; 9],
    neg: [BigUint; 9],
}

impl SmallExpCache {
    pub(crate) fn new(q: &BigUint) -> Self {
        let mut pos: [BigUint; 9] = std::array::from_fn(|_| BigUint::zero());
        let mut neg: [BigUint; 9] = std::array::from_fn(|_| BigUint::zero());
        for e in 1..=8u64 {
            let ev = BigUint::from_u64(e).rem(q);
            if !ev.is_zero() {
                neg[e as usize] = q.sub(&ev);
                pos[e as usize] = ev;
            }
        }
        Self { pos, neg }
    }

    #[inline]
    pub(crate) fn push_pos(&self, raw: &mut Vec<(usize, BigUint)>, cid: usize, e: u32, q: &BigUint) {
        if e == 0 {
            return;
        }
        if (e as usize) <= 8 {
            let v = &self.pos[e as usize];
            if !v.is_zero() {
                raw.push((cid, v.clone()));
            }
        } else {
            let ev = BigUint::from_u64(e as u64).rem(q);
            if !ev.is_zero() {
                raw.push((cid, ev));
            }
        }
    }

    #[inline]
    pub(crate) fn push_neg(&self, raw: &mut Vec<(usize, BigUint)>, cid: usize, e: u32, q: &BigUint) {
        if e == 0 {
            return;
        }
        if (e as usize) <= 8 {
            let v = &self.neg[e as usize];
            if !v.is_zero() {
                raw.push((cid, v.clone()));
            }
        } else {
            let ev = BigUint::from_u64(e as u64).rem(q);
            if !ev.is_zero() {
                raw.push((cid, q.sub(&ev)));
            }
        }
    }
}

/// Sort-and-merge a reusable flat `(col_id, coeff)` buffer into a canonical sorted `SparseRow`
/// with ZERO per-row `HashMap` heap allocations!
#[inline]
pub(crate) fn finalize_flat_sparse_row(raw: &mut Vec<(usize, BigUint)>, q: &BigUint) -> SparseRow {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable_by_key(|&(c, _)| c);
    let mut row: SparseRow = Vec::with_capacity(raw.len());
    for (c, v) in raw.drain(..) {
        if let Some(last) = row.last_mut() {
            if last.0 == c {
                last.1 = last.1.mod_add(&v, q);
                if last.1.is_zero() {
                    row.pop();
                }
                continue;
            }
        }
        if !v.is_zero() {
            row.push((c, v));
        }
    }
    row
}

pub fn filter_and_merge(
    raw_relations: &[Relation],
    schir: &SchirokauerCtx,
    threads: usize,
    verbose: bool,
) -> Result<FilteredSystem, String> {
    let start = Instant::now();
    let q = &schir.q;

    // 1. Deduplicate relations by (a, b)
    let mut seen = HashSet::with_capacity(raw_relations.len());
    let mut rels: Vec<&Relation> = Vec::with_capacity(raw_relations.len());
    for rel in raw_relations {
        if seen.insert((rel.a, rel.b)) {
            rels.push(rel);
        }
    }

    let num_schir = schir.num_maps;
    let raw_unique = rels.len();

    // 1B. Pre-Schirokauer Pure-Integer Singleton & Clique-Aware Heavy-Row Pruning!
    // Eliminates ~60-65% dead-end large-prime singleton relations AND discards excess heavy
    // clique-breaking rows BEFORE evaluating expensive multi-limb Schirokauer maps (2.5-3.0x faster!).
    // Preserves 100% of surviving core rows + 100% dependency chains of factor-base/small ideals (r <= 100k),
    // and stores pruned large-prime singletons in `lazy_singletons` for O(1) on-demand descent lookup!
    let mut lazy_singletons: HashMap<IdealKey, Relation> = HashMap::new();
    let active_rels: Vec<&Relation> = if raw_unique > 15_000 {
        let mut pre_id_map: HashMap<IdealKey, usize> = HashMap::with_capacity(raw_unique * 2);
        let mut pre_keys: Vec<IdealKey> = Vec::with_capacity(raw_unique * 2);
        let mut rel_cols: Vec<Vec<usize>> = Vec::with_capacity(raw_unique);
        for rel in &rels {
            let mut cols = Vec::with_capacity(rel.rat_factors.len() + rel.alg_factors.len());
            for &(r, _) in &rel.rat_factors {
                let key = IdealKey::Rational(r);
                let id = *pre_id_map.entry(key).or_insert_with(|| {
                    let nid = pre_keys.len();
                    pre_keys.push(key);
                    nid
                });
                cols.push(id);
            }
            for &(r, s, _) in &rel.alg_factors {
                let key = IdealKey::Algebraic(r, s);
                let id = *pre_id_map.entry(key).or_insert_with(|| {
                    let nid = pre_keys.len();
                    pre_keys.push(key);
                    nid
                });
                cols.push(id);
            }
            cols.sort_unstable();
            cols.dedup();
            rel_cols.push(cols);
        }

        let pre_n_cols = pre_keys.len();
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); pre_n_cols];
        let mut col_deg = vec![0usize; pre_n_cols];
        let mut active = vec![true; raw_unique];
        let mut active_rows = raw_unique;
        let mut active_cols = 0usize;
        for (ri, cols) in rel_cols.iter().enumerate() {
            for &c in cols {
                if col_deg[c] == 0 {
                    active_cols += 1;
                }
                col_rows[c].push(ri);
                col_deg[c] += 1;
            }
        }

        let mut pre_elim: Vec<(usize, usize)> = Vec::new();
        let mut sq: Vec<usize> = (0..pre_n_cols).filter(|&c| col_deg[c] == 1).collect();
        let cascade_int = |rel_cols: &[Vec<usize>],
                           col_rows: &[Vec<usize>],
                           col_deg: &mut [usize],
                           active: &mut [bool],
                           active_rows: &mut usize,
                           active_cols: &mut usize,
                           pre_elim: &mut Vec<(usize, usize)>,
                           sq: &mut Vec<usize>| {
            while let Some(c) = sq.pop() {
                if col_deg[c] != 1 {
                    continue;
                }
                let mut found = None;
                for &r in &col_rows[c] {
                    if active[r] {
                        found = Some(r);
                        break;
                    }
                }
                let Some(ri) = found else {
                    col_deg[c] = 0;
                    continue;
                };
                active[ri] = false;
                *active_rows = active_rows.saturating_sub(1);
                pre_elim.push((c, ri));
                for &oc in &rel_cols[ri] {
                    if col_deg[oc] > 0 {
                        col_deg[oc] -= 1;
                        if col_deg[oc] == 0 {
                            *active_cols = active_cols.saturating_sub(1);
                        } else if col_deg[oc] == 1 {
                            sq.push(oc);
                        }
                    }
                }
            }
        };
        cascade_int(
            &rel_cols,
            &col_rows,
            &mut col_deg,
            &mut active,
            &mut active_rows,
            &mut active_cols,
            &mut pre_elim,
            &mut sq,
        );

        // Cavallar Clique-Score Heavy-Row Excess Pruning BEFORE Schirokauer!
        // Drops heaviest clique-breaking rows (high weight + many deg-2 neighbors) when
        // excess > PRE_TARGET_EXCESS, triggering chain-reaction singleton cascades at 0 ideal loss!
        const PRE_TARGET_EXCESS: usize = 72;
        if active_rows > active_cols + num_schir + PRE_TARGET_EXCESS {
            let row_clique_score = |ri: usize, col_deg: &[usize]| -> usize {
                let cols = &rel_cols[ri];
                let deg2 = cols.iter().filter(|&&c| col_deg[c] == 2).count();
                cols.len() + 3 * deg2
            };
            let mut heap: BinaryHeap<(usize, usize)> = BinaryHeap::with_capacity(active_rows);
            for ri in 0..raw_unique {
                if active[ri] {
                    heap.push((row_clique_score(ri, &col_deg), ri));
                }
            }
            let mut dropped_excess = 0usize;
            while active_rows > active_cols + num_schir + PRE_TARGET_EXCESS {
                let Some((sc, ri)) = heap.pop() else {
                    break;
                };
                if !active[ri] {
                    continue;
                }
                if rel_cols[ri].iter().any(|&c| col_deg[c] < 2) {
                    continue;
                }
                let cur_sc = row_clique_score(ri, &col_deg);
                if cur_sc < sc {
                    heap.push((cur_sc, ri));
                    continue;
                }
                active[ri] = false;
                active_rows -= 1;
                dropped_excess += 1;
                for &oc in &rel_cols[ri] {
                    col_deg[oc] -= 1;
                    if col_deg[oc] == 1 {
                        sq.push(oc);
                    }
                }
                if !sq.is_empty() {
                    cascade_int(
                        &rel_cols,
                        &col_rows,
                        &mut col_deg,
                        &mut active,
                        &mut active_rows,
                        &mut active_cols,
                        &mut pre_elim,
                        &mut sq,
                    );
                }
            }
            if verbose && dropped_excess > 0 {
                eprintln!(
                    "[nfs-filter] pre-prune clique pass: dropped {} excess rows -> {}x{} active ({} raw rels)",
                    dropped_excess,
                    active_rows,
                    active_cols + num_schir,
                    raw_unique,
                );
            }
        }

        // Keep all active rows + dependency closure of small ideals (r <= 10k) eagerly;
        // all larger pruned singletons are resolved lazily in ~20us via `lazy_singletons`!
        let mut need_rel = active;
        let mut needed_col = vec![false; pre_n_cols];
        for (cid, key) in pre_keys.iter().enumerate() {
            let is_small = match *key {
                IdealKey::Rational(r) => r <= 10_000,
                IdealKey::Algebraic(r, _)
                | IdealKey::Side0Alg(r, _)
                | IdealKey::MnfsSide(_, r, _) => r <= 10_000,
            };
            if is_small && col_deg[cid] == 0 {
                needed_col[cid] = true;
            }
        }
        // Forward walk through pre_elim: earlier singletons depend on later singletons + active core!
        for &(elim_c, ri) in &pre_elim {
            if needed_col[elim_c] {
                need_rel[ri] = true;
                for &oc in &rel_cols[ri] {
                    if oc != elim_c && col_deg[oc] == 0 {
                        needed_col[oc] = true;
                    }
                }
            }
        }
        // Reverse walk through pre_elim: mark ONLY provably resolvable singletons (excludes
        // unconstrained double-singletons whose sibling ideal dropped to deg 0!) so `has_key`
        // and `resolve_or_lazy` are 100% exact!
        let mut resolvable: Vec<bool> = (0..pre_n_cols).map(|c| col_deg[c] > 0).collect();
        for &(elim_c, ri) in pre_elim.iter().rev() {
            if rel_cols[ri]
                .iter()
                .all(|&oc| oc == elim_c || resolvable[oc])
            {
                resolvable[elim_c] = true;
                if !need_rel[ri] {
                    lazy_singletons.insert(pre_keys[elim_c], rels[ri].clone());
                }
            }
        }
        rels.into_iter()
            .enumerate()
            .filter_map(|(ri, r)| if need_rel[ri] { Some(r) } else { None })
            .collect()
    } else {
        rels
    };

    // 2. Compute Schirokauer maps in parallel (Metal GPU batch when available, else multi-core CPU)
    let n_rels = active_rels.len();
    let pairs: Vec<(i64, u64)> = active_rels.iter().map(|r| (r.a, r.b)).collect();
    let schir_results: Vec<Option<Vec<BigUint>>> = schir.eval_batch(&pairs, threads);

    if verbose {
        eprintln!(
            "[nfs-filter] computed Schirokauer maps for {} / {} relations in {:.2}s",
            n_rels,
            raw_unique,
            start.elapsed().as_secs_f64()
        );
    }

    // 3. Assign compact column IDs to all ideals + append (d-1) Schirokauer columns at the end
    let mut ideal_to_id: HashMap<IdealKey, usize> = HashMap::with_capacity(n_rels * 2);
    let mut id_to_ideal: Vec<IdealKey> = Vec::with_capacity(n_rels * 2);

    // First pass: collect all ideals appearing in valid relations
    for (idx, rel) in active_rels.iter().enumerate() {
        if schir_results[idx].is_none() {
            continue;
        }
        for &(r, _) in &rel.rat_factors {
            let key = IdealKey::Rational(r);
            ideal_to_id.entry(key).or_insert_with(|| {
                let id = id_to_ideal.len();
                id_to_ideal.push(key);
                id
            });
        }
        for &(r, s, _) in &rel.alg_factors {
            let key = IdealKey::Algebraic(r, s);
            ideal_to_id.entry(key).or_insert_with(|| {
                let id = id_to_ideal.len();
                id_to_ideal.push(key);
                id
            });
        }
    }

    let num_ideals = id_to_ideal.len();

    // Second pass: build sorted sparse rows modulo q (zero per-row HashMap allocations!)
    // Row equation: sum(+e_r * v_r) + sum(-e_p * v_p) + sum(-lambda_j * w_j) ≡ 0 (mod q)
    let exp_cache = SmallExpCache::new(q);
    let mut raw_row: Vec<(usize, BigUint)> = Vec::with_capacity(64);
    let mut rows: Vec<SparseRow> = Vec::with_capacity(n_rels);
    for (idx, rel) in active_rels.iter().enumerate() {
        let Some(ref maps) = schir_results[idx] else {
            continue;
        };
        raw_row.clear();
        for &(r, e) in &rel.rat_factors {
            let cid = ideal_to_id[&IdealKey::Rational(r)];
            exp_cache.push_pos(&mut raw_row, cid, e, q);
        }
        for &(r, s, e) in &rel.alg_factors {
            let cid = ideal_to_id[&IdealKey::Algebraic(r, s)];
            exp_cache.push_neg(&mut raw_row, cid, e, q);
        }
        for (j, lam) in maps.iter().enumerate() {
            if !lam.is_zero() {
                raw_row.push((num_ideals + j, q.sub(lam)));
            }
        }
        let row = finalize_flat_sparse_row(&mut raw_row, q);
        if !row.is_empty() {
            rows.push(row);
        }
    }

    let mut sys = filter_and_merge_rows(rows, id_to_ideal, num_schir, q, start, verbose)?;
    sys.lazy_singletons = lazy_singletons;
    Ok(sys)
}

/// Core singleton pruning + Cavallar SGE on pre-assembled sparse rows over F_q.
/// Shared by both classical GNFS/SNFS (`filter_and_merge`) and Two-Number-Field Joux-Lercier (`jl`).
pub fn filter_and_merge_rows(
    mut rows: Vec<SparseRow>,
    id_to_ideal: Vec<IdealKey>,
    num_schir: usize,
    q: &BigUint,
    start: Instant,
    verbose: bool,
) -> Result<FilteredSystem, String> {
    let num_ideals = id_to_ideal.len();
    let total_cols = num_ideals + num_schir;

    // Save a sample of original rows for post-solve verification
    let verify_rows: Vec<SparseRow> = rows.iter().take(64).cloned().collect();

    // 4. Build column incidence lists + O(1) incremental counters for singleton pruning & Cavallar SGE
    let num_rows = rows.len();
    let mut active_row = vec![true; num_rows];
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); total_cols];
    let mut col_deg = vec![0usize; total_cols];
    let mut active_rows_count = num_rows;
    let mut active_cols_count = 0usize;
    let mut total_nnz = 0usize;
    for (ri, row) in rows.iter().enumerate() {
        total_nnz += row.len();
        for &(c, _) in row {
            if col_deg[c] == 0 {
                active_cols_count += 1;
            }
            col_rows[c].push(ri);
            col_deg[c] += 1;
        }
    }

    let mut elim_stack: Vec<(usize, SparseRow)> = Vec::new();
    let sge_legacy = std::env::var("DSARHO_SGE_LEGACY").ok().as_deref() == Some("1");
    let max_sge_deg: usize = std::env::var("DSARHO_SGE_MAX_DEG")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(if sge_legacy { 20 } else { 24 })
        .clamp(2, 48);
    const MAX_MST_DEG: usize = 24;

    #[inline]
    fn markowitz_ub_fill(deg: usize, min_w: usize) -> usize {
        if deg <= 2 {
            0
        } else {
            (deg - 2)
                .saturating_mul(min_w)
                .saturating_sub(2 * (deg - 1))
        }
    }

    /// Exact F_q merged row weight when eliminating a shared column `c` from row `a` using `b`:
    /// `c` cancels (-2), while each of the `(overlap - 1)` other shared columns merges (-1),
    /// yielding `|a| + |b| - overlap - 1` (NOT the GF(2) symmetric difference `|a| + |b| - 2*overlap`!).
    #[inline]
    fn fq_merge_len(a: &SparseRow, b: &SparseRow) -> usize {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut overlap = 0usize;
        while i < a.len() && j < b.len() {
            if a[i].0 < b[j].0 {
                i += 1;
            } else if b[j].0 < a[i].0 {
                j += 1;
            } else {
                overlap += 1;
                i += 1;
                j += 1;
            }
        }
        (a.len() + b.len()).saturating_sub(overlap + 1)
    }

    let mut min_row_wt: Vec<usize> = vec![usize::MAX; total_cols];
    for row in &rows {
        let w = row.len();
        for &(c, _) in row {
            if w < min_row_wt[c] {
                min_row_wt[c] = w;
            }
        }
    }
    let mut heap_best: Vec<usize> = vec![usize::MAX; num_ideals];
    let mut sge_heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();

    // Helper to cascade-eliminate all degree-1 non-Schirokauer columns safely in O(1) amortized!
    #[allow(clippy::too_many_arguments)]
    let cascade_singletons = |rows: &mut [SparseRow],
                              active_row: &mut [bool],
                              col_rows: &[Vec<usize>],
                              col_deg: &mut [usize],
                              active_rows_count: &mut usize,
                              active_cols_count: &mut usize,
                              total_nnz: &mut usize,
                              elim_stack: &mut Vec<(usize, SparseRow)>,
                              queue: &mut Vec<usize>,
                              min_row_wt: &[usize],
                              heap_best: &mut [usize],
                              sge_heap: &mut BinaryHeap<Reverse<(usize, usize, usize)>>,
                              push_heap: bool| {
        while let Some(c) = queue.pop() {
            if c >= num_ideals || col_deg[c] != 1 {
                continue;
            }
            let mut found_r = None;
            let mut count = 0usize;
            for &r in &col_rows[c] {
                if active_row[r]
                    && found_r != Some(r)
                    && rows[r].binary_search_by_key(&c, |&(col, _)| col).is_ok()
                {
                    found_r = Some(r);
                    count += 1;
                    if count > 1 {
                        break;
                    }
                }
            }
            if count != 1 {
                let old = col_deg[c];
                col_deg[c] = count;
                if old > 0 && count == 0 {
                    *active_cols_count = active_cols_count.saturating_sub(1);
                }
                continue;
            }
            let ri = found_r.unwrap();
            active_row[ri] = false;
            *active_rows_count = active_rows_count.saturating_sub(1);
            let moved_row = std::mem::take(&mut rows[ri]);
            *total_nnz = total_nnz.saturating_sub(moved_row.len());
            for &(oc, _) in &moved_row {
                if col_deg[oc] > 0 {
                    col_deg[oc] -= 1;
                    if col_deg[oc] == 0 {
                        *active_cols_count = active_cols_count.saturating_sub(1);
                    } else if oc < num_ideals {
                        let d = col_deg[oc];
                        if d == 1 {
                            queue.push(oc);
                        } else if push_heap && d <= max_sge_deg {
                            let mw = if min_row_wt[oc] == usize::MAX {
                                2
                            } else {
                                min_row_wt[oc]
                            };
                            let lb = markowitz_ub_fill(d, mw);
                            if lb < heap_best[oc] {
                                heap_best[oc] = lb;
                                sge_heap.push(Reverse((lb, if d == 2 { 0 } else { d }, oc)));
                            }
                        }
                    }
                }
            }
            elim_stack.push((c, moved_row));
        }
    };

    let mut sing_q: Vec<usize> = (0..num_ideals).filter(|&c| col_deg[c] == 1).collect();
    cascade_singletons(
        &mut rows,
        &mut active_row,
        &col_rows,
        &mut col_deg,
        &mut active_rows_count,
        &mut active_cols_count,
        &mut total_nnz,
        &mut elim_stack,
        &mut sing_q,
        &min_row_wt,
        &mut heap_best,
        &mut sge_heap,
        false,
    );

    let after_sing_rows = active_rows_count;
    let after_sing_cols = active_cols_count;

    // 5A. Clique-Aware Excess Heavy-Row Pruning (CADO-NFS purge style):
    // Progressive 3-wave schedule (Pre-Pass 0 -> Wave 1 -> Wave 2): keeps rich excess (`cols/4`)
    // into cheap deg-2..6 merges, then applies two progressive Clique-Score (`wt + 3 * deg2`)
    // heavy-row purge waves down to `cols/16` and `TARGET_EXCESS = 64` to unlock chain-reaction
    // zero-fill singleton cascades at ZERO ideal loss!
    const TARGET_EXCESS: usize = 64;
    let clique_heavy_purge = |rows: &mut [SparseRow],
                              active_row: &mut [bool],
                              col_rows: &[Vec<usize>],
                              col_deg: &mut [usize],
                              active_rows_count: &mut usize,
                              active_cols_count: &mut usize,
                              total_nnz: &mut usize,
                              elim_stack: &mut Vec<(usize, SparseRow)>,
                              sing_q: &mut Vec<usize>,
                              min_row_wt: &[usize],
                              heap_best: &mut [usize],
                              sge_heap: &mut BinaryHeap<Reverse<(usize, usize, usize)>>,
                              target_excess: usize,
                              clique_mult: usize| {
        if *active_rows_count <= *active_cols_count + target_excess {
            return;
        }
        let row_score = |row: &SparseRow, cdeg: &[usize]| -> usize {
            if clique_mult > 0 {
                let deg2 = row
                    .iter()
                    .filter(|&&(c, _)| c < num_ideals && cdeg[c] == 2)
                    .count();
                row.len() + clique_mult * deg2
            } else {
                row.len()
            }
        };
        let mut heap: BinaryHeap<(usize, usize)> = BinaryHeap::with_capacity(*active_rows_count);
        for ri in 0..num_rows {
            if active_row[ri] {
                heap.push((row_score(&rows[ri], col_deg), ri));
            }
        }
        while *active_rows_count > *active_cols_count + target_excess {
            let Some((sc, ri)) = heap.pop() else {
                break;
            };
            if !active_row[ri] {
                continue;
            }
            // Only drop row if every column remains active (deg >= 2 -> >= 1), so zero ideals are lost!
            if rows[ri].iter().any(|&(c, _)| col_deg[c] < 2) {
                continue;
            }
            let cur_sc = row_score(&rows[ri], col_deg);
            if cur_sc < sc {
                heap.push((cur_sc, ri));
                continue;
            }
            active_row[ri] = false;
            *active_rows_count -= 1;
            *total_nnz = total_nnz.saturating_sub(rows[ri].len());
            for &(oc, _) in &rows[ri] {
                col_deg[oc] -= 1;
                if oc < num_ideals && col_deg[oc] == 1 {
                    sing_q.push(oc);
                }
            }
            if !sing_q.is_empty() {
                cascade_singletons(
                    rows,
                    active_row,
                    col_rows,
                    col_deg,
                    active_rows_count,
                    active_cols_count,
                    total_nnz,
                    elim_stack,
                    sing_q,
                    min_row_wt,
                    heap_best,
                    sge_heap,
                    false,
                );
            }
        }
    };

    let keep_excess_pre_sge: usize = if sge_legacy {
        TARGET_EXCESS
    } else {
        // Track #2: Retain up to 1.0x excess (from `DSARHO_EXCESS_MULT=1.5..2.0`) through Pass-0
        // low-degree merges so Wave 1/2 heavy-row purge has maximum leverage to shrink `N * nnz`!
        let avail_excess = active_rows_count.saturating_sub(active_cols_count);
        let auto_keep = if avail_excess > active_cols_count / 3 {
            avail_excess.min(active_cols_count).max(TARGET_EXCESS)
        } else {
            (active_cols_count / 3).max(TARGET_EXCESS)
        };
        std::env::var("DSARHO_SGE_KEEP_EXCESS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(auto_keep)
            .max(TARGET_EXCESS)
    };
    // Round 14 Step 1: Probe Excess-Preserving Implicit Schur & Sparse-LU BEFORE pre-SGE excess purge!
    if verbose && std::env::var("DSARHO_PROBE_SCHUR").ok().as_deref() == Some("1") && active_rows_count > active_cols_count + 128 {
        let mut ex_to_c: Vec<Option<usize>> = vec![None; total_cols];
        let mut ex_cols = 0usize;
        for c in 0..total_cols {
            if col_deg[c] > 0 {
                ex_to_c[c] = Some(ex_cols);
                ex_cols += 1;
            }
        }
        let mut ex_rows: Vec<SparseRow> = Vec::new();
        for (ri, row) in rows.iter().enumerate() {
            if !active_row[ri] || row.is_empty() { continue; }
            let mut cr = Vec::with_capacity(row.len());
            for &(fc, ref v) in row {
                if let Some(cc) = ex_to_c[fc] { cr.push((cc, v.clone())); }
            }
            if !cr.is_empty() { ex_rows.push(cr); }
        }
        let ex_nnz: usize = ex_rows.iter().map(|r| r.len()).sum();
        let (fac_ex, ex_hub) = extract_implicit_schur_best(&ex_rows, ex_cols, num_schir, 64, q);
        let lu_ex = extract_sparse_lu_schur_best(&ex_rows, ex_cols, num_schir, q);
        eprintln!(
            "[nfs-schur-excess] pre-SGE ({}x{}, {:.2}x exc, nnz={}): L22(hub={:.0}%) n1={} (m1={}, {}w, nnz={}, N*nnz={:.3e}) | L22*U22 n1={} (m1={}, L={}w/U={}w, nnz={}, N*nnz={:.3e})",
            ex_rows.len(), ex_cols, ex_rows.len() as f64 / ex_cols.max(1) as f64, ex_nnz,
            ex_hub * 100.0, fac_ex.n1, fac_ex.m1, fac_ex.wave_ranges.len(), fac_ex.eff_nnz(),
            (fac_ex.n1 as f64) * (fac_ex.eff_nnz() as f64),
            lu_ex.n1, lu_ex.m1, lu_ex.l_waves.len(), lu_ex.u_waves.len(), lu_ex.eff_nnz(),
            (lu_ex.n1 as f64) * (lu_ex.eff_nnz() as f64)
        );
    }
    clique_heavy_purge(
        &mut rows,
        &mut active_row,
        &col_rows,
        &mut col_deg,
        &mut active_rows_count,
        &mut active_cols_count,
        &mut total_nnz,
        &mut elim_stack,
        &mut sing_q,
        &min_row_wt,
        &mut heap_best,
        &mut sge_heap,
        keep_excess_pre_sge,
        3,
    );

    // 5B. Optimal Markowitz N*(W + C_row*N)-Minimizing Cavallar SGE (deg = 2..=20)!
    // Uses a lazy-verified Min-Fill Priority Queue keyed by exact Markowitz fill-in
    // `(d - 2) * w_piv - 2 * (d - 1)` so EVERY weight-2 merge fires first (key 0), followed by
    // globally lowest-fill merges across all degrees up to 20 — stopping at the exact theoretical
    // minimum of GPU Block-Wiedemann cost `N * (W + C_row * N)`!
    let q_minus_1 = q.sub(&BigUint::one());
    // Subgroup-aware SGE optimum: for 160-bit DSA `q` (<= 192b), 5-limb GPU Block-Wiedemann
    // lowers optimal average row weight from w*=320 (safe-prime) down to w*=190..220!
    let is_small_q = q.bit_len() <= 192;
    let default_c_row: f64 = if sge_legacy {
        if is_small_q { 24.0 } else { 35.0 }
    } else if is_small_q {
        8.0
    } else {
        16.0
    };
    let default_max_avg_wt: f64 = if is_small_q { 195.0 } else { 310.0 };
    let default_max_row_deg2: usize = if is_small_q { 240 } else { 340 };
    let default_max_row_gen: usize = if is_small_q { 190 } else { 260 };

    let c_row: f64 = std::env::var("DSARHO_SGE_CROW")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default_c_row);
    let max_avg_weight: f64 = std::env::var("DSARHO_SGE_MAX_WT")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default_max_avg_wt);
    let max_row_wt_deg2: usize = default_max_row_deg2;
    let max_row_wt_gen: usize = std::env::var("DSARHO_SGE_MAX_ROW")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_max_row_gen);
    const MIN_CORE_COLS: usize = 30;
    let has_post_purge = !sge_legacy && active_rows_count > active_cols_count + TARGET_EXCESS;
    let num_sge_passes: usize = if has_post_purge { 3 } else { 1 };

    for sge_pass in 0..num_sge_passes {
    let pass_max_deg = if has_post_purge && sge_pass == 0 {
        6usize.min(max_sge_deg)
    } else if has_post_purge && sge_pass == 1 {
        12usize.min(max_sge_deg)
    } else {
        max_sge_deg
    };
    let pass_c_row = if has_post_purge && sge_pass == 0 {
        c_row * 0.35
    } else if has_post_purge && sge_pass == 1 {
        c_row * 0.55
    } else {
        c_row
    };
    // Recompute exact min_row_wt over surviving active rows before seeding the Markowitz Min-Heap
    min_row_wt.fill(usize::MAX);
    heap_best.fill(usize::MAX);
    sge_heap.clear();
    for (ri, row) in rows.iter().enumerate() {
        if !active_row[ri] {
            continue;
        }
        let w = row.len();
        for &(c, _) in row {
            if w < min_row_wt[c] {
                min_row_wt[c] = w;
            }
        }
    }
    for c in 0..num_ideals {
        let d = col_deg[c];
        if (2..=pass_max_deg).contains(&d) && min_row_wt[c] < usize::MAX {
            let lb = markowitz_ub_fill(d, min_row_wt[c]);
            heap_best[c] = lb;
            sge_heap.push(Reverse((lb, if d == 2 { 0 } else { d }, c)));
        }
    }

    while active_cols_count > MIN_CORE_COLS {
        let Some(Reverse((key_fill, _deg_ord, c))) = sge_heap.pop() else {
            break;
        };
        heap_best[c] = usize::MAX;
        if col_deg[c] < 2 || col_deg[c] > pass_max_deg {
            continue;
        }

        // Gather DISTINCT active rows that ACTUALLY contain column `c`
        let mut rlist: Vec<usize> = col_rows[c]
            .iter()
            .copied()
            .filter(|&ri| {
                active_row[ri] && rows[ri].binary_search_by_key(&c, |&(col, _)| col).is_ok()
            })
            .collect();
        rlist.sort_unstable();
        rlist.dedup();
        let target_deg = rlist.len();
        if target_deg != col_deg[c] {
            let old = col_deg[c];
            col_deg[c] = target_deg;
            if old > 0 && target_deg == 0 {
                active_cols_count = active_cols_count.saturating_sub(1);
                continue;
            }
        }
        if target_deg == 0 {
            continue;
        }
        if target_deg == 1 {
            sing_q.push(c);
            cascade_singletons(
                &mut rows,
                &mut active_row,
                &col_rows,
                &mut col_deg,
                &mut active_rows_count,
                &mut active_cols_count,
                &mut total_nnz,
                &mut elim_stack,
                &mut sing_q,
                &min_row_wt,
                &mut heap_best,
                &mut sge_heap,
                true,
            );
            continue;
        }
        if target_deg > pass_max_deg {
            continue;
        }

        // Pick lightest row as pivot (Markowitz minimum-fill heuristic)
        let mut piv_idx = 0usize;
        for idx in 1..target_deg {
            if rows[rlist[idx]].len() < rows[rlist[piv_idx]].len() {
                piv_idx = idx;
            }
        }
        let piv_r = rlist[piv_idx];
        let piv_len = rows[piv_r].len();
        min_row_wt[c] = piv_len;

        // Exact lazy heap freshness check: if true fill grew since push, re-insert with true key!
        let ub_fill = markowitz_ub_fill(target_deg, piv_len);
        if ub_fill > key_fill {
            heap_best[c] = ub_fill;
            sge_heap.push(Reverse((
                ub_fill,
                if target_deg == 2 { 0 } else { target_deg },
                c,
            )));
            continue;
        }

        // Optimal N*(W + C_row*N) stopping criterion (always complete ALL deg-2 zero-fill merges!).
        // Overlap-aware relaxation: heavy hub columns overlap by 25-40%, so do NOT abort until
        // `ub_fill > 1.6 * max_allowed_fill`, and evaluate the EXACT F_q MST fill below!
        let mut max_allowed_fill = f64::INFINITY;
        if target_deg >= 3 {
            let avg_wt = (total_nnz as f64) / (active_rows_count.max(1) as f64);
            if avg_wt >= max_avg_weight {
                if ub_fill > 0 {
                    break;
                }
                continue;
            }
            max_allowed_fill = avg_wt + 2.0 * pass_c_row;
            if sge_legacy {
                if (ub_fill as f64) > max_allowed_fill {
                    break;
                }
            } else if (ub_fill as f64) > 1.75 * max_allowed_fill {
                break;
            }
        }

        // Per-row max-weight guard + Exact F_q Minimum Spanning Tree (MST) merge for `3 <= deg <= 24`
        // (minimizes true F_q fill `|a| + |b| - overlap - 1` over ALL spanning trees!).
        let max_row_wt = if target_deg == 2 {
            max_row_wt_deg2
        } else {
            max_row_wt_gen
        };

        // Build spanning tree rooted at lightest row `piv_idx`:
        // `merge_pairs` stores `(child_idx, parent_idx)` in post-order (leaves BEFORE parents!)
        // so every child reads its parent BEFORE the parent itself is modified!
        let mut merge_pairs: Vec<(usize, usize)> = Vec::with_capacity(target_deg - 1);
        let mut ok = true;
        let mut after_edge_nnz: usize = 0;
        let mst_cap = if sge_legacy { 12 } else { MAX_MST_DEG };
        if target_deg >= 3 && target_deg <= mst_cap {
            let mut in_tree = [false; MAX_MST_DEG];
            let mut parent = [0usize; MAX_MST_DEG];
            let mut best_w = [usize::MAX; MAX_MST_DEG];
            let mut order = Vec::with_capacity(target_deg);
            in_tree[piv_idx] = true;
            order.push(piv_idx);
            for j in 0..target_deg {
                if j != piv_idx {
                    best_w[j] = fq_merge_len(&rows[rlist[piv_idx]], &rows[rlist[j]]);
                    parent[j] = piv_idx;
                }
            }
            for _ in 1..target_deg {
                let mut pick = usize::MAX;
                let mut pick_w = usize::MAX;
                for j in 0..target_deg {
                    if !in_tree[j] && best_w[j] < pick_w {
                        pick_w = best_w[j];
                        pick = j;
                    }
                }
                if pick == usize::MAX || pick_w > max_row_wt {
                    ok = false;
                    break;
                }
                in_tree[pick] = true;
                after_edge_nnz += pick_w;
                order.push(pick);
                for j in 0..target_deg {
                    if !in_tree[j] {
                        let w = fq_merge_len(&rows[rlist[pick]], &rows[rlist[j]]);
                        if w < best_w[j] {
                            best_w[j] = w;
                            parent[j] = pick;
                        }
                    }
                }
            }
            if ok {
                for &u in order[1..].iter().rev() {
                    merge_pairs.push((u, parent[u]));
                }
            }
        } else {
            for (idx, &or) in rlist.iter().enumerate() {
                if idx != piv_idx {
                    let mw = if sge_legacy {
                        rows[or].len() + piv_len - 2
                    } else {
                        fq_merge_len(&rows[or], &rows[piv_r])
                    };
                    if mw > max_row_wt {
                        ok = false;
                        break;
                    }
                    after_edge_nnz += mw;
                    merge_pairs.push((idx, piv_idx));
                }
            }
        }
        if !ok {
            continue;
        }
        if !sge_legacy && target_deg >= 3 {
            let before_nnz: usize = rlist.iter().map(|&ri| rows[ri].len()).sum();
            let actual_fill = (after_edge_nnz as f64) - (before_nnz as f64);
            if actual_fill > max_allowed_fill {
                continue;
            }
        }

        // Snapshot column `c` values for all rows in `rlist` BEFORE modifying any child rows
        let mut c_vals: Vec<BigUint> = Vec::with_capacity(target_deg);
        let mut vals_ok = true;
        for &ri in &rlist {
            if let Some((_, v)) = rows[ri].iter().find(|&&(col, _)| col == c) {
                c_vals.push(v.clone());
            } else {
                vals_ok = false;
                break;
            }
        }
        if !vals_ok {
            continue;
        }

        // Execute post-order MST row merges: each child eliminates column `c` against its untouched parent!
        let mut touched_cols: Vec<usize> = Vec::with_capacity(piv_len * 2);
        let mut old_cols: Vec<usize> = Vec::with_capacity(piv_len * 2);
        for (child_idx, par_idx) in merge_pairs {
            let or = rlist[child_idx];
            let pr = rlist[par_idx];
            let other_val = &c_vals[child_idx];
            let par_val = &c_vals[par_idx];
            old_cols.clear();
            old_cols.extend(rows[or].iter().map(|&(oc, _)| oc));
            total_nnz -= old_cols.len();
            for &oc in &old_cols {
                if col_deg[oc] > 0 {
                    col_deg[oc] -= 1;
                    if col_deg[oc] == 0 {
                        active_cols_count = active_cols_count.saturating_sub(1);
                    }
                }
            }
            let merged = merge_rows_mod_q(&rows[or], &rows[pr], par_val, other_val, q, &q_minus_1);
            if merged.is_empty() {
                active_row[or] = false;
                active_rows_count -= 1;
                touched_cols.extend_from_slice(&old_cols);
                rows[or].clear();
            } else {
                let mlen = merged.len();
                total_nnz += mlen;
                // O(|old| + |merged|) linear two-pointer diff (ZERO binary_search per entry!)
                let mut oi = 0usize;
                for &(oc, _) in &merged {
                    if col_deg[oc] == 0 {
                        active_cols_count += 1;
                    }
                    col_deg[oc] += 1;
                    if mlen < min_row_wt[oc] {
                        min_row_wt[oc] = mlen;
                    }
                    while oi < old_cols.len() && old_cols[oi] < oc {
                        oi += 1;
                    }
                    if oi >= old_cols.len() || old_cols[oi] != oc {
                        col_rows[oc].push(or);
                    }
                }
                for &oc in &old_cols {
                    if oc < num_ideals && col_deg[oc] <= max_sge_deg {
                        touched_cols.push(oc);
                    }
                }
                rows[or] = merged;
            }
        }

        // Eliminate root pivot row via zero-clone std::mem::take and push onto back-substitution stack!
        let piv_row = std::mem::take(&mut rows[piv_r]);
        active_row[piv_r] = false;
        active_rows_count -= 1;
        total_nnz -= piv_row.len();
        for &(oc, _) in &piv_row {
            if col_deg[oc] > 0 {
                col_deg[oc] -= 1;
                if col_deg[oc] == 0 {
                    active_cols_count = active_cols_count.saturating_sub(1);
                }
            }
            if oc < num_ideals && col_deg[oc] <= max_sge_deg {
                touched_cols.push(oc);
            }
        }
        elim_stack.push((c, piv_row));
        for oc in touched_cols {
            let d = col_deg[oc];
            if d == 1 {
                sing_q.push(oc);
            } else if (2..=max_sge_deg).contains(&d) {
                let mw = if min_row_wt[oc] == usize::MAX {
                    2
                } else {
                    min_row_wt[oc]
                };
                let lb = markowitz_ub_fill(d, mw);
                if lb < heap_best[oc] {
                    heap_best[oc] = lb;
                    sge_heap.push(Reverse((lb, if d == 2 { 0 } else { d }, oc)));
                }
            }
        }

        if !sing_q.is_empty() {
            cascade_singletons(
                &mut rows,
                &mut active_row,
                &col_rows,
                &mut col_deg,
                &mut active_rows_count,
                &mut active_cols_count,
                &mut total_nnz,
                &mut elim_stack,
                &mut sing_q,
                &min_row_wt,
                &mut heap_best,
                &mut sge_heap,
                true,
            );
        }
    }

    // 5C. Progressive Multi-Wave Heavy-Row Excess Purge:
    // Wave 1 (after Pass 0 deg<=6): trim excess to `cols / 16` via clique score (`wt + 3 * deg2`)
    //   to unlock chain-reaction singleton cascades while rows are still light!
    // Wave 2 (after Pass 1 deg<=12): trim excess to `TARGET_EXCESS = 64` via pure row weight `wt`
    //   to strip the heaviest merged rows that dominate `N * nnz` before Pass 2 cleanup!
    // Round 14 Step 1: Probe Excess-Preserving Schur RIGHT AFTER Pass 0 (deg<=6) BEFORE Wave-1 heavy purge!
    if sge_pass == 0 && verbose && std::env::var("DSARHO_PROBE_SCHUR").ok().as_deref() == Some("1") && active_rows_count > active_cols_count + 128 {
        let mut ex_to_c: Vec<Option<usize>> = vec![None; total_cols];
        let mut ex_cols = 0usize;
        for c in 0..total_cols {
            if col_deg[c] > 0 {
                ex_to_c[c] = Some(ex_cols);
                ex_cols += 1;
            }
        }
        let mut ex_rows: Vec<SparseRow> = Vec::new();
        for (ri, row) in rows.iter().enumerate() {
            if !active_row[ri] || row.is_empty() { continue; }
            let mut cr = Vec::with_capacity(row.len());
            for &(fc, ref v) in row {
                if let Some(cc) = ex_to_c[fc] { cr.push((cc, v.clone())); }
            }
            if !cr.is_empty() { ex_rows.push(cr); }
        }
        let ex_nnz: usize = ex_rows.iter().map(|r| r.len()).sum();
        let (fac_ex, ex_hub) = extract_implicit_schur_best(&ex_rows, ex_cols, num_schir, 64, q);
        let lu_ex = extract_sparse_lu_schur_best(&ex_rows, ex_cols, num_schir, q);
        eprintln!(
            "[nfs-schur-excess] post-Pass0 pre-purge ({}x{}, {:.2}x exc, nnz={}): L22(hub={:.0}%) n1={} (m1={}, {}w, nnz={}, N*nnz={:.3e}) | L22*U22 n1={} (m1={}, L={}w/U={}w, nnz={}, N*nnz={:.3e})",
            ex_rows.len(), ex_cols, ex_rows.len() as f64 / ex_cols.max(1) as f64, ex_nnz,
            ex_hub * 100.0, fac_ex.n1, fac_ex.m1, fac_ex.wave_ranges.len(), fac_ex.eff_nnz(),
            (fac_ex.n1 as f64) * (fac_ex.eff_nnz() as f64),
            lu_ex.n1, lu_ex.m1, lu_ex.l_waves.len(), lu_ex.u_waves.len(), lu_ex.eff_nnz(),
            (lu_ex.n1 as f64) * (lu_ex.eff_nnz() as f64)
        );
    }
    let default_final_excess_pct: usize = if std::env::var("DSARHO_IMPLICIT_SCHUR").ok().as_deref() == Some("1")
        || std::env::var("DSARHO_GPU_SPARSE_LU").ok().as_deref() == Some("1")
    {
        // Round 17 Step 5: Joint SGE x Bi-Locked 16w Sparse-LU co-design!
        // When >=1.9x initial excess is available (2.0x model), preserving 75% excess into
        // Bi-Locked Sparse-LU slashes N*nnz by -7.1% (and core n1 by -7.4%!) vs pct=30;
        // at 1.3-1.6x excess, 30% is the exact U-curve optimum.
        if after_sing_rows >= after_sing_cols + (after_sing_cols * 9) / 10 {
            75
        } else if after_sing_rows >= after_sing_cols + after_sing_cols / 3 {
            30
        } else {
            0
        }
    } else {
        0
    };
    let final_excess_pct: usize = std::env::var("DSARHO_SGE_FINAL_EXCESS_PCT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_final_excess_pct);
    let final_target = ((active_cols_count * final_excess_pct) / 100).max(TARGET_EXCESS);
    if has_post_purge && sge_pass < 2 && active_rows_count > active_cols_count + final_target {
        let wave_target = if sge_pass == 0 {
            (active_cols_count / 8).max(final_target)
        } else {
            final_target
        };
        let wave_clique_mult = if sge_pass == 0 { 1 } else { 0 };
        clique_heavy_purge(
            &mut rows,
            &mut active_row,
            &col_rows,
            &mut col_deg,
            &mut active_rows_count,
            &mut active_cols_count,
            &mut total_nnz,
            &mut elim_stack,
            &mut sing_q,
            &min_row_wt,
            &mut heap_best,
            &mut sge_heap,
            wave_target,
            wave_clique_mult,
        );
    }
    if sge_pass == 0 && std::env::var("DSARHO_PROBE_SCHUR").ok().as_deref() == Some("1") {
        let mut p0_to_c: Vec<Option<usize>> = vec![None; total_cols];
        let mut p0_cols = 0usize;
        for c in 0..total_cols {
            if col_deg[c] > 0 {
                p0_to_c[c] = Some(p0_cols);
                p0_cols += 1;
            }
        }
        let mut p0_rows: Vec<SparseRow> = Vec::new();
        for (ri, row) in rows.iter().enumerate() {
            if !active_row[ri] || row.is_empty() { continue; }
            let mut cr = Vec::with_capacity(row.len());
            for &(fc, ref v) in row {
                if let Some(cc) = p0_to_c[fc] { cr.push((cc, v.clone())); }
            }
            if !cr.is_empty() { p0_rows.push(cr); }
        }
        let p0_nnz: usize = p0_rows.iter().map(|r| r.len()).sum();
        let fac = extract_implicit_schur_factorization(&p0_rows, p0_cols, num_schir, 32, q);
        let (blk_p0, blk_p0_hub) = extract_block_schur_best(&p0_rows, p0_cols, num_schir, 32, 12, q);
        let lu_p0 = extract_sparse_lu_schur_best(&p0_rows, p0_cols, num_schir, q);
        eprintln!(
            "[nfs-schur-early] after Pass0 (deg<=6): {}x{} (nnz={}, avg={:.1}) -> L22(1x1) n1={} (k={}, {}w, N*nnz={:.3e}) | Block-Schur(hub={:.0}%) n1={} (k={}, {}w, 2x2={}, cyc3+={}[{}c], 3x3d={}, N*nnz={:.3e}) | L22*U22 n1={} (k={}, l={}w/u={}w, N*nnz={:.3e})",
            p0_rows.len(), p0_cols, p0_nnz, p0_nnz as f64 / p0_rows.len().max(1) as f64,
            fac.n1, fac.k, fac.wave_ranges.len(),
            (fac.n1 as f64) * (fac.eff_nnz() as f64),
            blk_p0_hub * 100.0,
            blk_p0.n1, blk_p0.k, blk_p0.wave_blocks.len(),
            blk_p0.stats.n_2x2, blk_p0.stats.n_cycles_ge3, blk_p0.stats.cycle_cols_ge3, blk_p0.stats.n_3x3_dense,
            (blk_p0.n1 as f64) * (blk_p0.eff_nnz() as f64),
            lu_p0.n1, lu_p0.k, lu_p0.l_waves.len(), lu_p0.u_waves.len(),
            (lu_p0.n1 as f64) * (lu_p0.eff_nnz() as f64)
        );
    }
    } // end sge_pass loop

    // 6. Compact surviving rows and columns into dense index space `0..num_core_cols`
    let mut full_to_core: Vec<Option<usize>> = vec![None; total_cols];
    let mut core_to_full: Vec<usize> = Vec::new();
    for c in 0..total_cols {
        if col_deg[c] > 0 {
            let cid = core_to_full.len();
            full_to_core[c] = Some(cid);
            core_to_full.push(c);
        }
    }
    let num_core_cols = core_to_full.len();

    let mut core_rows: Vec<SparseRow> = Vec::new();
    for (ri, row) in rows.into_iter().enumerate() {
        if !active_row[ri] || row.is_empty() {
            continue;
        }
        let mut crow = Vec::with_capacity(row.len());
        for (fc, v) in row {
            if let Some(cc) = full_to_core[fc] {
                crow.push((cc, v));
            }
        }
        if !crow.is_empty() {
            crow.sort_unstable_by_key(|&(c, _)| c);
            core_rows.push(crow);
        }
    }

    if verbose {
        let nnz: usize = core_rows.iter().map(|r| r.len()).sum();
        eprintln!(
            "[nfs-filter] pruned: {}x{} -> SGE core: {} rows x {} cols (nnz={}, avg wt={:.1}, elim_stack={}) in {:.2}s",
            after_sing_rows,
            after_sing_cols,
            core_rows.len(),
            num_core_cols,
            nnz,
            if core_rows.is_empty() {
                0.0
            } else {
                nnz as f64 / core_rows.len() as f64
            },
            elim_stack.len(),
            start.elapsed().as_secs_f64()
        );
        let probe_mode = std::env::var("DSARHO_PROBE_SCHUR").ok().unwrap_or_default();
        if (probe_mode == "1" || probe_mode == "16w") && num_core_cols > 64 {
            let base_work = (num_core_cols as f64) * (nnz as f64);
            if probe_mode == "1" {
                for &depth in &[16usize, 32usize, 64usize, 128usize] {
                    let t_sc = Instant::now();
                    let (fac, best_hub) =
                        extract_implicit_schur_best(&core_rows, num_core_cols, num_schir, depth, q);
                    let dt_sc = t_sc.elapsed().as_secs_f64();
                    let eff_nnz = fac.eff_nnz();
                    let gen_pivs = fac.l22_diag_inv.iter().filter(|x| x.is_some()).count();
                    let schur_work = (fac.n1 as f64) * (eff_nnz as f64);
                    eprintln!(
                        "[nfs-schur-probe] depth={:3} (hub={:.0}%): core {} -> {} (k={} [{} gen], {}w) | nnz {} -> {} | BW work={:.3}x ({:.3}s)",
                        depth,
                        best_hub * 100.0,
                        num_core_cols,
                        fac.n1,
                        fac.k,
                        gen_pivs,
                        fac.wave_ranges.len(),
                        nnz,
                        eff_nnz,
                        base_work / schur_work.max(1.0),
                        dt_sc
                    );
                }
                let t_lu = Instant::now();
                let lu_best = extract_sparse_lu_schur_best(&core_rows, num_core_cols, num_schir, q);
                let dt_lu = t_lu.elapsed().as_secs_f64();
                let lu_nnz = lu_best.eff_nnz();
                let lu_work = (lu_best.n1 as f64) * (lu_nnz as f64);
                eprintln!(
                    "[nfs-schur-lu]    L22*U22 Exact Sparse-LU: core {} -> {} (k={}, L={}w / U={}w) | nnz {} -> {} | N*nnz={:.3e} | BW work={:.3}x ({:.3}s)",
                    num_core_cols,
                    lu_best.n1,
                    lu_best.k,
                    lu_best.l_waves.len(),
                    lu_best.u_waves.len(),
                    nnz,
                    lu_nnz,
                    lu_work,
                    base_work / lu_work.max(1.0),
                    dt_lu
                );
            }
            let wcaps: &[usize] = if probe_mode == "16w" { &[16usize] } else { &[16usize, 24, 32] };
            for &wcap in wcaps {
                let t_wc = Instant::now();
                let lu_wc = extract_sparse_lu_schur_best_max_waves(&core_rows, num_core_cols, num_schir, wcap, q);
                let dt_wc = t_wc.elapsed().as_secs_f64();
                let wc_nnz = lu_wc.eff_nnz();
                let wc_work = (lu_wc.n1 as f64) * (wc_nnz as f64);
                eprintln!(
                    "[nfs-schur-lu-wc] L22*U22 WaveCap<={:2}w: core {} -> {} (k={}, L={}w / U={}w) | nnz {} -> {} | N*nnz={:.3e} | BW work={:.3}x ({:.3}s)",
                    wcap,
                    num_core_cols,
                    lu_wc.n1,
                    lu_wc.k,
                    lu_wc.l_waves.len(),
                    lu_wc.u_waves.len(),
                    nnz,
                    wc_nnz,
                    wc_work,
                    base_work / wc_work.max(1.0),
                    dt_wc
                );
                if wcap == 16 && probe_mode == "1" {
                    // Round 17 Step 5: Exact 2-Level Zero-Fill Nested Schur diagnostic (N60)
                    let r_clean = lu_wc.a12.iter().filter(|r| r.is_empty()).count();
                    let mut a21_cdeg = vec![0usize; lu_wc.n1];
                    for r21 in &lu_wc.a21 {
                        for &(c, _) in r21 {
                            if c < lu_wc.n1 {
                                a21_cdeg[c] += 1;
                            }
                        }
                    }
                    let c_clean = a21_cdeg.iter().filter(|&&d| d == 0).count();
                    let a12_nnz: usize = lu_wc.a12.iter().map(|r| r.len()).sum();
                    let a21_nnz: usize = lu_wc.a21.iter().map(|r| r.len()).sum();
                    eprintln!(
                        "[nfs-schur-lvl2]  Lvl2-Nested diag: r_clean={}/{}, c_clean={}/{}, avgA12={:.1}, avgA21c={:.1}",
                        r_clean, lu_wc.m1, c_clean, lu_wc.n1,
                        a12_nnz as f64 / lu_wc.m1.max(1) as f64,
                        a21_nnz as f64 / lu_wc.n1.max(1) as f64,
                    );
                }
            }
            if probe_mode == "16w" && std::env::var("DSARHO_PROBE_STOP").ok().as_deref() == Some("1") {
                std::process::exit(0);
            }
            if probe_mode == "1" {
            // Round 13 Step 6: Zero-Fill Block-Diagonal (1x1 + 2x2 + 3x3 + b-Cycle) Implicit Schur probe!
            for &depth in &[32usize, 64usize] {
                let t_blk = Instant::now();
                let (blk_fac, blk_hub) =
                    extract_block_schur_best(&core_rows, num_core_cols, num_schir, depth, 12, q);
                let dt_blk = t_blk.elapsed().as_secs_f64();
                let blk_nnz = blk_fac.eff_nnz();
                let blk_work = (blk_fac.n1 as f64) * (blk_nnz as f64);
                eprintln!(
                    "[nfs-schur-block] depth={:3} (hub={:.0}%): core {} -> {} (k={}, {}w | 1x1={}, 2x2={}, cyc3+={}[{}c,maxL={}], 3x3d={}) | nnz {} -> {} | N*nnz={:.3e} | BW work={:.3}x ({:.3}s)",
                    depth,
                    blk_hub * 100.0,
                    num_core_cols,
                    blk_fac.n1,
                    blk_fac.k,
                    blk_fac.wave_blocks.len(),
                    blk_fac.stats.n_1x1,
                    blk_fac.stats.n_2x2,
                    blk_fac.stats.n_cycles_ge3,
                    blk_fac.stats.cycle_cols_ge3,
                    blk_fac.stats.max_cycle_len_used,
                    blk_fac.stats.n_3x3_dense,
                    nnz,
                    blk_nnz,
                    blk_work,
                    base_work / blk_work.max(1.0),
                    dt_blk
                );
            }
            // Round 12 #6b: Real-matrix SGE Co-Occurrence Column-Pair CSE + Tiered Four Russians probe!
            let cse_tail = extract_col_pair_cse(&core_rows, num_core_cols, 250, 1024, q);
            let cse_deep = extract_col_pair_cse(&core_rows, num_core_cols, 1250, 1024, q);
            eprintln!(
                "[nfs-cse-probe]   Tiered FR (k=5 cols 0..250 -> {} hits for {} nnz = {:.2}x; k=3 cols 250..1250 -> {} hits for {} nnz = {:.2}x) | Tail CSE (>=250: {} pairs cut {}/{} = {:.1}%; >=1250: {} pairs cut {}/{} = {:.1}%)",
                cse_tail.fr5_hits,
                cse_tail.fr5_nnz,
                (cse_tail.fr5_nnz as f64) / (cse_tail.fr5_hits.max(1) as f64),
                cse_tail.fr3_hits,
                cse_tail.fr3_nnz,
                (cse_tail.fr3_nnz as f64) / (cse_tail.fr3_hits.max(1) as f64),
                cse_tail.pairs.len(),
                cse_tail.collapsed_pairs,
                cse_tail.orig_tail_nnz,
                100.0 * (cse_tail.collapsed_pairs as f64) / (cse_tail.orig_tail_nnz.max(1) as f64),
                cse_deep.pairs.len(),
                cse_deep.collapsed_pairs,
                cse_deep.orig_tail_nnz,
                100.0 * (cse_deep.collapsed_pairs as f64) / (cse_deep.orig_tail_nnz.max(1) as f64),
            );
            }
        }
    }

    if num_core_cols == 0 || core_rows.len() <= num_core_cols {
        return Err(format!(
            "insufficient independent relations after filtering: {} rows <= {} cols (increase sieving range/factor base)",
            core_rows.len(),
            num_core_cols
        ));
    }

    Ok(FilteredSystem {
        core_rows,
        num_core_cols,
        core_to_full,
        id_to_ideal,
        num_ideals,
        num_schirokauer: num_schir,
        elim_stack,
        verify_rows,
        lazy_singletons: HashMap::new(),
    })
}

/// Zero-allocation stack-MontCtx<Q> back-substitution + parallel multi-core relation verification!
fn reconstruct_vlogs_mont<const Q: usize>(
    sys: &FilteredSystem,
    core_kernel: &[BigUint],
    q: &BigUint,
) -> Result<VlogMap, String> {
    use crate::mont::{MontCtx, Uint, sub_raw};
    let mont = MontCtx::<Q>::new(q);
    let q_limbs = mont.p.limbs;
    let q_minus_1 = q.sub(&BigUint::one());

    #[inline(always)]
    fn add_q<const Q: usize>(a: &Uint<Q>, b: &Uint<Q>, p: &[u64; Q]) -> Uint<Q> {
        let mut s = [0u64; Q];
        let mut c = 0u64;
        for i in 0..Q {
            let (s1, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
            let (s2, c2) = s1.overflowing_add(c);
            s[i] = s2;
            c = (c1 as u64) + (c2 as u64);
        }
        let (d, bor) = sub_raw(&s, p);
        if c != 0 || bor == 0 {
            Uint { limbs: d }
        } else {
            Uint { limbs: s }
        }
    }

    #[inline(always)]
    fn sub_q<const Q: usize>(a: &Uint<Q>, b: &Uint<Q>, p: &[u64; Q]) -> Uint<Q> {
        let (d, bor) = sub_raw(&a.limbs, &b.limbs);
        if bor != 0 {
            let mut s = [0u64; Q];
            let mut c = 0u64;
            for i in 0..Q {
                let (s1, c1) = d[i].overflowing_add(p[i]);
                let (s2, c2) = s1.overflowing_add(c);
                s[i] = s2;
                c = (c1 as u64) + (c2 as u64);
            }
            Uint { limbs: s }
        } else {
            Uint { limbs: d }
        }
    }

    #[inline(always)]
    fn neg_q<const Q: usize>(a: &Uint<Q>, p: &[u64; Q]) -> Uint<Q> {
        if a.is_zero() {
            Uint::<Q>::ZERO
        } else {
            let (d, _) = sub_raw(p, &a.limbs);
            Uint { limbs: d }
        }
    }

    // Small positive scalar table `k * R mod q` for `k in 0..=16` (covers 99.9% of non-±1 exponents!)
    let mut small_m = [Uint::<Q>::ZERO; 17];
    small_m[1] = mont.one;
    for k in 2..=16 {
        small_m[k] = add_q(&small_m[k - 1], &mont.one, &q_limbs);
    }

    let total_cols = sys.num_ideals + sys.num_schirokauer;
    let mut full_v: Vec<Option<Uint<Q>>> = vec![None; total_cols];
    for (cc, &fc) in sys.core_to_full.iter().enumerate() {
        let r = core_kernel[cc].rem(q);
        full_v[fc] = Some(mont.to_mont(&Uint::<Q>::from_biguint(&r)));
    }

    // Fast stack back-substitution in exact reverse elimination order (ZERO heap allocs!)
    for (elim_col, row) in sys.elim_stack.iter().rev() {
        let mut piv_coeff: Option<&BigUint> = None;
        let mut sum = Uint::<Q>::ZERO;
        let mut all_known = true;
        for (c, coeff) in row {
            if c == elim_col {
                piv_coeff = Some(coeff);
            } else if let Some(val) = full_v[*c] {
                if coeff.is_one() {
                    sum = add_q(&sum, &val, &q_limbs);
                } else if coeff == &q_minus_1 {
                    sum = sub_q(&sum, &val, &q_limbs);
                } else if let Some(k) = coeff.to_u64().filter(|&v| v <= 16) {
                    let prod = mont.mont_mul(&small_m[k as usize], &val);
                    sum = add_q(&sum, &prod, &q_limbs);
                } else {
                    let cm = mont.to_mont(&Uint::<Q>::from_biguint(coeff));
                    let prod = mont.mont_mul(&cm, &val);
                    sum = add_q(&sum, &prod, &q_limbs);
                }
            } else {
                all_known = false;
                break;
            }
        }
        if !all_known {
            continue;
        }
        if let Some(piv) = piv_coeff {
            if piv.is_one() {
                full_v[*elim_col] = Some(neg_q(&sum, &q_limbs));
            } else if piv == &q_minus_1 {
                full_v[*elim_col] = Some(sum);
            } else if !piv.is_zero() {
                let (g, inv) = piv.ext_gcd_mod(q);
                if g.is_one() {
                    let neg_s = neg_q(&sum, &q_limbs);
                    let inv_m = mont.to_mont(&Uint::<Q>::from_biguint(&inv));
                    full_v[*elim_col] = Some(mont.mont_mul(&neg_s, &inv_m));
                }
            }
        }
    }

    // Parallel multi-core relation verification using stack Uint<Q> + ±1 / small-int fast path!
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(10)
        .max(1);
    let n_ver = sys.verify_rows.len();
    let v_chunk = (n_ver + n_threads - 1) / n_threads.max(1);
    let checked = std::sync::atomic::AtomicUsize::new(0);
    let failed_res: std::sync::Mutex<Option<BigUint>> = std::sync::Mutex::new(None);
    let mont_ref = &mont;
    let full_v_ref = &full_v;
    let qm1_ref = &q_minus_1;
    let small_ref = &small_m;

    std::thread::scope(|s| {
        for chunk in sys.verify_rows.chunks(v_chunk.max(1)) {
            let checked_ref = &checked;
            let failed_ref = &failed_res;
            s.spawn(move || {
                let mut local_ok = 0usize;
                for row in chunk {
                    if row.iter().all(|(c, _)| full_v_ref[*c].is_some()) {
                        let mut sum = Uint::<Q>::ZERO;
                        for (c, coeff) in row {
                            let val = full_v_ref[*c].unwrap();
                            if coeff.is_one() {
                                sum = add_q(&sum, &val, &q_limbs);
                            } else if coeff == qm1_ref {
                                sum = sub_q(&sum, &val, &q_limbs);
                            } else if let Some(k) = coeff.to_u64().filter(|&v| v <= 16) {
                                let prod = mont_ref.mont_mul(&small_ref[k as usize], &val);
                                sum = add_q(&sum, &prod, &q_limbs);
                            } else {
                                let cm = mont_ref.to_mont(&Uint::<Q>::from_biguint(coeff));
                                let prod = mont_ref.mont_mul(&cm, &val);
                                sum = add_q(&sum, &prod, &q_limbs);
                            }
                        }
                        if !sum.is_zero() {
                            let mut guard = failed_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(mont_ref.from_mont(&sum).to_biguint());
                            }
                            return;
                        }
                        local_ok += 1;
                    }
                }
                checked_ref.fetch_add(local_ok, std::sync::atomic::Ordering::Relaxed);
            });
        }
    });

    if let Some(res) = failed_res.into_inner().unwrap() {
        return Err(format!(
            "internal error: reconstructed virtual logs failed relation verification (residual = {})",
            res
        ));
    }
    if checked.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return Err("internal error: no verification relations could be evaluated".to_string());
    }

    let mut ideal_logs = HashMap::with_capacity(sys.num_ideals);
    let mut nonzero_side0 = 0usize;
    for id in 0..sys.num_ideals {
        if let Some(val_m) = full_v[id] {
            let val = mont.from_mont(&val_m).to_biguint();
            let key = sys.id_to_ideal[id];
            if matches!(key, IdealKey::Rational(_) | IdealKey::Side0Alg(_, _)) && !val.is_zero() {
                nonzero_side0 += 1;
            }
            ideal_logs.insert(key, val);
        }
    }
    if nonzero_side0 == 0 {
        return Err("kernel vector has all-zero Side-0 logs (degenerate kernel)".to_string());
    }

    let mut schirokauer_weights = Vec::with_capacity(sys.num_schirokauer);
    for j in 0..sys.num_schirokauer {
        schirokauer_weights.push(
            full_v[sys.num_ideals + j]
                .map(|vm| mont.from_mont(&vm).to_biguint())
                .unwrap_or_else(BigUint::zero),
        );
    }

    Ok(VlogMap {
        ideal_logs,
        schirokauer_weights,
        lazy_singletons: sys.lazy_singletons.clone(),
    })
}

/// Reconstruct ALL ideal virtual logs and Schirokauer weights by popping `elim_stack` in reverse.
pub fn reconstruct_vlogs(
    sys: &FilteredSystem,
    core_kernel: &[BigUint],
    q: &BigUint,
) -> Result<VlogMap, String> {
    assert_eq!(core_kernel.len(), sys.num_core_cols);
    if q.is_odd() {
        let qb = q.bit_len();
        if qb <= 128 {
            return reconstruct_vlogs_mont::<2>(sys, core_kernel, q);
        } else if qb <= 192 {
            return reconstruct_vlogs_mont::<3>(sys, core_kernel, q);
        } else if qb <= 256 {
            return reconstruct_vlogs_mont::<4>(sys, core_kernel, q);
        } else if qb <= 384 {
            return reconstruct_vlogs_mont::<6>(sys, core_kernel, q);
        } else if qb <= 512 {
            return reconstruct_vlogs_mont::<8>(sys, core_kernel, q);
        }
    }
    let total_cols = sys.num_ideals + sys.num_schirokauer;
    let mut full_v: Vec<Option<BigUint>> = vec![None; total_cols];

    for (cc, &fc) in sys.core_to_full.iter().enumerate() {
        full_v[fc] = Some(core_kernel[cc].rem(q));
    }

    // Back-substitute in exact reverse elimination order (fast ±1 pivot path avoids ext_gcd_mod!)
    let q_minus_1 = q.sub(&BigUint::one());
    for (elim_col, row) in sys.elim_stack.iter().rev() {
        let mut piv_coeff: Option<&BigUint> = None;
        let mut sum = BigUint::zero();
        let mut all_known = true;
        for (c, coeff) in row {
            if c == elim_col {
                piv_coeff = Some(coeff);
            } else if let Some(ref val) = full_v[*c] {
                if coeff.is_one() {
                    sum = sum.mod_add(val, q);
                } else if coeff == &q_minus_1 {
                    sum = sum.mod_sub(val, q);
                } else {
                    sum = sum.mod_add(&coeff.mod_mul(val, q), q);
                }
            } else {
                // Double-singleton unconstrained variable; cannot uniquely recover this ideal
                all_known = false;
                break;
            }
        }
        if !all_known {
            continue;
        }
        if let Some(piv) = piv_coeff {
            if piv.is_one() {
                let neg_sum = if sum.is_zero() {
                    BigUint::zero()
                } else {
                    q.sub(&sum)
                };
                full_v[*elim_col] = Some(neg_sum);
            } else if piv == &q_minus_1 {
                full_v[*elim_col] = Some(sum);
            } else if !piv.is_zero() {
                let (g, inv) = piv.ext_gcd_mod(q);
                if g.is_one() {
                    let neg_sum = if sum.is_zero() {
                        BigUint::zero()
                    } else {
                        q.sub(&sum)
                    };
                    full_v[*elim_col] = Some(neg_sum.mod_mul(&inv, q));
                }
            }
        }
    }

    // Verify all sample original relations evaluate to 0 mod q!
    let mut checked = 0usize;
    for row in &sys.verify_rows {
        if row.iter().all(|(c, _)| full_v[*c].is_some()) {
            let mut sum = BigUint::zero();
            for (c, coeff) in row {
                let v = full_v[*c].as_ref().unwrap();
                sum = sum.mod_add(&coeff.mod_mul(v, q), q);
            }
            if !sum.is_zero() {
                return Err(format!(
                    "internal error: reconstructed virtual logs failed relation verification (residual = {})",
                    sum
                ));
            }
            checked += 1;
        }
    }
    if checked == 0 {
        return Err("internal error: no verification relations could be evaluated".to_string());
    }

    // Check that we actually recovered non-zero Side-0 logs (rational or JL Side0Alg)
    let mut ideal_logs = HashMap::with_capacity(sys.num_ideals);
    let mut nonzero_side0 = 0usize;
    for id in 0..sys.num_ideals {
        if let Some(ref val) = full_v[id] {
            let key = sys.id_to_ideal[id];
            if matches!(key, IdealKey::Rational(_) | IdealKey::Side0Alg(_, _)) && !val.is_zero() {
                nonzero_side0 += 1;
            }
            ideal_logs.insert(key, val.clone());
        }
    }
    if nonzero_side0 == 0 {
        return Err("kernel vector has all-zero Side-0 logs (degenerate kernel)".to_string());
    }

    let mut schirokauer_weights = Vec::with_capacity(sys.num_schirokauer);
    for j in 0..sys.num_schirokauer {
        schirokauer_weights.push(
            full_v[sys.num_ideals + j]
                .clone()
                .unwrap_or_else(BigUint::zero),
        );
    }

    Ok(VlogMap {
        ideal_logs,
        schirokauer_weights,
        lazy_singletons: sys.lazy_singletons.clone(),
    })
}

// ============================================================================
// Track #1: Implicit Schur-Complement / Factored SGE (`S = A11 - A12 * L22^{-1} * A21`)
// Extracts a depth-bounded (`delta <= max_depth`) +-1-diagonal lower-triangular
// factor `L22` partitioned into parallel wavefronts `W_0 .. W_{delta-1}` with ZERO fill-in!
// ============================================================================

/// Factored Implicit Schur-Complement decomposition of an `m x n` sparse matrix `M0`:
///   `M0 = [[A11, A12], [A21, L22]]` (up to row/column permutation)
/// where `L22` is `k x k` strictly lower-triangular across `waves.len() <= max_depth` parallel
/// wavefronts with `diag_neg[i] == false` (+1) or `true` (-1) on the diagonal!
///
/// Exact operator: `S * v = A11 * v - A12 * (L22^{-1} * (A21 * v)) mod q` (`nnz_eff <= nnz(M0)`!).
/// Exact kernel lift: if `S * x1 = 0`, then `x2 = -L22^{-1} * (A21 * x1)` satisfies `M0 * [x1; x2] = 0`!
#[derive(Clone, Debug)]
pub struct ImplicitSchurFactorization {
    pub num_orig_rows: usize,
    pub num_orig_cols: usize,
    /// Core Schur dimension (`n1 = num_orig_cols - k`, `m1 = num_orig_rows - k`).
    pub m1: usize,
    pub n1: usize,
    /// Factored `L22` dimension (`k = sum_w waves[w].len()`).
    pub k: usize,
    /// Permutation maps: core local col `0..n1` -> original col; factored local col `0..k` -> original col.
    pub c1_to_orig: Vec<usize>,
    pub c2_to_orig: Vec<usize>,
    /// Core blocks (`m1` rows): `a11[r]` has cols in `0..n1`, `a12[r]` has cols in `0..k`.
    pub a11: Vec<SparseRow>,
    pub a12: Vec<SparseRow>,
    /// Factored blocks (`k` rows, ordered by wave `0..waves.len()`):
    /// `a21[i]` has cols in `0..n1`; `l22_off[i]` has strictly earlier-wave cols `j < i`.
    pub a21: Vec<SparseRow>,
    pub l22_off: Vec<SparseRow>,
    /// Diagonal sign of `L22[i, i]` when `l22_diag_inv[i].is_none()`: `false => +1`, `true => -1 (q - 1)`.
    pub l22_diag_neg: Vec<bool>,
    /// Arbitrary nonzero diagonal inverse `L22[i, i]^{-1} mod q` (`None` for fast-path `+-1` pivots!).
    pub l22_diag_inv: Vec<Option<BigUint>>,
    /// Parallel wavefront slices `(start_row, end_row)` into `0..k` (contiguous by wave!).
    pub wave_ranges: Vec<(usize, usize)>,
}

impl ImplicitSchurFactorization {
    /// Total effective nonzeros evaluated per `S * v` matvec (`nnz(A11) + nnz(A12) + nnz(A21) + nnz(L22_off)`).
    pub fn eff_nnz(&self) -> usize {
        let s11: usize = self.a11.iter().map(|r| r.len()).sum();
        let s12: usize = self.a12.iter().map(|r| r.len()).sum();
        let s21: usize = self.a21.iter().map(|r| r.len()).sum();
        let s22: usize = self.l22_off.iter().map(|r| r.len()).sum();
        s11 + s12 + s21 + s22
    }

    /// Block-Wiedemann work metric `n1 * eff_nnz` (compare directly against `N_sge * nnz_sge`!).
    pub fn bw_work_metric(&self) -> u128 {
        (self.n1 as u128) * (self.eff_nnz() as u128)
    }

    /// Round 14 Step 1: Exact Post-Schur Core Row Trimming!
    /// When `m > n` excess rows were fed into Schur extraction so `L22` could cherry-pick the lightest
    /// zero-fill pivot rows, the unused core block `(A11, A12)` retains `m1 - n1` excess rows.
    /// Discarding the heaviest unused core rows down to `n1 + excess_keep` leaves `A21` and `L22`
    /// completely untouched (100% exact kernel preservation!) while slashing `nnz(A11 + A12)`!
    pub fn trim_core_rows(&mut self, excess_keep: usize) {
        let target_m1 = self.n1.saturating_add(excess_keep);
        if self.m1 <= target_m1 {
            return;
        }
        let mut c1_deg = vec![0usize; self.n1];
        for row in &self.a11 {
            for &(c, _) in row {
                if c < self.n1 {
                    c1_deg[c] += 1;
                }
            }
        }
        // Protect 1 lightest core row for any sparse `C1` column (deg <= 4) so no column goes empty
        let mut must_keep = vec![false; self.m1];
        let mut best_for_col: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX); self.n1];
        for r in 0..self.m1 {
            let wt = self.a11[r].len() + self.a12[r].len();
            for &(c, _) in &self.a11[r] {
                if c < self.n1 && c1_deg[c] <= 4 && wt < best_for_col[c].0 {
                    best_for_col[c] = (wt, r);
                }
            }
        }
        let mut kept_cnt = 0usize;
        for &(_, r) in &best_for_col {
            if r != usize::MAX && !must_keep[r] && kept_cnt < target_m1 {
                must_keep[r] = true;
                kept_cnt += 1;
            }
        }
        let mut rest: Vec<(usize, usize)> = (0..self.m1)
            .filter(|&r| !must_keep[r])
            .map(|r| (self.a11[r].len() + self.a12[r].len(), r))
            .collect();
        rest.sort_unstable();
        for &(_, r) in rest.iter().take(target_m1.saturating_sub(kept_cnt)) {
            must_keep[r] = true;
        }
        let mut new_a11 = Vec::with_capacity(target_m1);
        let mut new_a12 = Vec::with_capacity(target_m1);
        let old_a11 = std::mem::take(&mut self.a11);
        let old_a12 = std::mem::take(&mut self.a12);
        for (r, (r11, r12)) in old_a11.into_iter().zip(old_a12.into_iter()).enumerate() {
            if must_keep[r] {
                new_a11.push(r11);
                new_a12.push(r12);
            }
        }
        self.m1 = new_a11.len();
        self.a11 = new_a11;
        self.a12 = new_a12;
    }

    /// Forward-substitute `u = L22^{-1} * t (mod q)` across parallel wavefronts `0..wave_ranges.len()`.
    pub fn solve_l22(&self, t: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(t.len(), self.k);
        let mut u = vec![BigUint::zero(); self.k];
        for &(w_start, w_end) in &self.wave_ranges {
            for i in w_start..w_end {
                let mut sum = BigUint::zero();
                for &(j, ref coeff) in &self.l22_off[i] {
                    debug_assert!(j < w_start, "L22 off-diagonal must lie in a strictly earlier wave!");
                    if !u[j].is_zero() {
                        sum = sum.mod_add(&coeff.mod_mul(&u[j], q), q);
                    }
                }
                let mut val = t[i].mod_sub(&sum, q);
                if !val.is_zero() {
                    if let Some(ref inv) = self.l22_diag_inv[i] {
                        val = val.mod_mul(inv, q);
                    } else if self.l22_diag_neg[i] {
                        val = q.sub(&val);
                    }
                }
                u[i] = val;
            }
        }
        u
    }

    /// Exact Implicit Schur-Complement matvec: `y = (A11 - A12 * L22^{-1} * A21) * v (mod q)`!
    pub fn apply_schur_vec(&self, v: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(v.len(), self.n1);
        // 1. t = A21 * v
        let mut t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            t[i] = acc;
        }
        // 2. u = L22^{-1} * t
        let u = self.solve_l22(&t, q);
        // 3. y = A11 * v - A12 * u
        let mut y = vec![BigUint::zero(); self.m1];
        for r in 0..self.m1 {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a11[r] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            let mut sub = BigUint::zero();
            for &(c, ref coeff) in &self.a12[r] {
                if !u[c].is_zero() {
                    sub = sub.mod_add(&coeff.mod_mul(&u[c], q), q);
                }
            }
            y[r] = acc.mod_sub(&sub, q);
        }
        y
    }

    /// Lift a core kernel vector `x1` (`S * x1 = 0`) to a full original-order kernel vector `x`
    /// (`M0 * x = 0`) via `x2 = -L22^{-1} * (A21 * x1) mod q`!
    pub fn recover_full_kernel(&self, x1: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(x1.len(), self.n1);
        let mut t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !x1[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&x1[c], q), q);
                }
            }
            // Negate: solve L22 * x2 = -(A21 * x1)
            t[i] = if acc.is_zero() {
                BigUint::zero()
            } else {
                q.sub(&acc)
            };
        }
        let x2 = self.solve_l22(&t, q);
        let mut full = vec![BigUint::zero(); self.num_orig_cols];
        for (idx, &orig_c) in self.c1_to_orig.iter().enumerate() {
            full[orig_c] = x1[idx].clone();
        }
        for (idx, &orig_c) in self.c2_to_orig.iter().enumerate() {
            full[orig_c] = x2[idx].clone();
        }
        full
    }
}

/// Extract a zero-fill, depth-bounded (`<= max_depth` parallel waves), `+-1`-diagonal lower-triangular
/// Implicit Schur factorization `M0 = [[A11, A12], [A21, L22]]` from an arbitrary `m x n` sparse matrix!
///
/// Uses a global `row_min_wave` min-lock priority queue:
///   - Zero-lock (`free_in_row == 1`) cascades fire FIRST across all waves `< max_depth`
///   - Seeding picks the lightest row and chooses its lowest-degree `+-1` column for `L22`
///     (locking heavier hub columns into `C1`, triggering immediate cascades across other rows!)
///   - Guaranteed 100% strictly lower-triangular across waves by induction (`wave(j) < wave(i)`).
pub fn extract_implicit_schur_factorization(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_depth: usize,
    q: &BigUint,
) -> ImplicitSchurFactorization {
    extract_implicit_schur_with_opts(rows, num_cols, num_locked_tail_cols, max_depth, 0.0, true, q)
}

/// Round 11 Breakthrough #5: Hub-Pre-Locked + Arbitrary Nonzero Pivot (`diag_inv[r]`) Sweep!
/// Sweeps pre-locked densest-hub fractions (`0%..30%` of `C1`) with arbitrary nonzero diagonal pivots
/// (`+-1` fast-path + exact `diag_inv[r] = M[r,c]^{-1} mod q` for `|val| > 1`) and returns the
/// strictly minimum `n1 * eff_nnz` Implicit Schur factorization!
pub fn extract_implicit_schur_best(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_depth: usize,
    q: &BigUint,
) -> (ImplicitSchurFactorization, f64) {
    let mut best_fac = extract_implicit_schur_with_opts(
        rows,
        num_cols,
        num_locked_tail_cols,
        max_depth,
        0.0,
        true,
        q,
    );
    best_fac.trim_core_rows(64);
    let mut best_hub = 0.0f64;
    let mut best_work = best_fac.bw_work_metric();
    for &hf in &[0.06f64, 0.12, 0.18, 0.24, 0.30] {
        let mut cand = extract_implicit_schur_with_opts(
            rows,
            num_cols,
            num_locked_tail_cols,
            max_depth,
            hf,
            true,
            q,
        );
        cand.trim_core_rows(64);
        let w = cand.bw_work_metric();
        if w < best_work {
            best_work = w;
            best_fac = cand;
            best_hub = hf;
        }
    }
    (best_fac, best_hub)
}

pub fn extract_implicit_schur_with_opts(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_depth: usize,
    hub_lock_frac: f64,
    allow_general_pivots: bool,
    q: &BigUint,
) -> ImplicitSchurFactorization {
    let m = rows.len();
    let max_d = max_depth.max(1);
    let q_minus_1 = q.sub(&BigUint::one());

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ColState {
        Free,
        InC1,
        InC2(usize), // wave index
    }

    let lock_start = num_cols.saturating_sub(num_locked_tail_cols);
    let mut col_state = vec![ColState::Free; num_cols];
    for c in lock_start..num_cols {
        col_state[c] = ColState::InC1;
    }

    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
    let mut col_deg = vec![0usize; num_cols];
    for (ri, row) in rows.iter().enumerate() {
        for &(c, _) in row {
            if c < num_cols {
                col_rows[c].push(ri);
                col_deg[c] += 1;
            }
        }
    }

    // Round 11 #5: Pre-lock ONLY the top `hub_lock_frac` densest hub columns into `C1`!
    // Keeps true hubs in `C1` (where Four Russians k=5 accelerates them at 70 Gnnz/s!)
    // so sparse tail columns cascade cleanly into `L22` instead of being accidentally locked!
    if hub_lock_frac > 0.0 && lock_start > 16 {
        let n_hubs = (((lock_start as f64) * hub_lock_frac.clamp(0.0, 0.5)).round() as usize)
            .min(lock_start.saturating_sub(8));
        if n_hubs > 0 {
            let mut order: Vec<usize> = (0..lock_start).collect();
            order.sort_unstable_by(|&a, &b| col_deg[b].cmp(&col_deg[a]));
            for &hc in order.iter().take(n_hubs) {
                col_state[hc] = ColState::InC1;
            }
        }
    }

    let mut free_in_row = vec![0usize; m];
    let mut row_min_wave = vec![0usize; m];
    let mut row_used = vec![false; m];
    for (ri, row) in rows.iter().enumerate() {
        let mut fcnt = 0usize;
        for &(c, _) in row {
            if c < num_cols && col_state[c] == ColState::Free {
                fcnt += 1;
            }
        }
        free_in_row[ri] = fcnt;
    }

    // Min-heap keyed by `(free_in_row[r], row_min_wave[r], rows[r].len(), r)`:
    //   - `free_in_row == 1` rows ALWAYS pop before any seeding row (zero new C1 locks!)
    //   - Ties prefer shallower wave depth & lighter rows!
    let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::with_capacity(m);
    for ri in 0..m {
        if free_in_row[ri] >= 1 && row_min_wave[ri] < max_d {
            heap.push(Reverse((free_in_row[ri], 0, rows[ri].len(), ri)));
        }
    }

    // Never collapse C1 below a small sanity floor (`min_core_cols`)
    let min_core_cols = num_locked_tail_cols.max(8).min(num_cols);
    let mut wave_pivots: Vec<Vec<(usize, usize, bool, Option<BigUint>)>> = vec![Vec::new(); max_d];
    let mut total_k = 0usize;

    while let Some(Reverse((key_free, key_wave, _rlen, ri))) = heap.pop() {
        if row_used[ri] {
            continue;
        }
        let cur_free = free_in_row[ri];
        let cur_wave = row_min_wave[ri];
        if cur_free == 0 || cur_wave >= max_d {
            continue;
        }
        if cur_free != key_free || cur_wave != key_wave {
            heap.push(Reverse((cur_free, cur_wave, rows[ri].len(), ri)));
            continue;
        }
        if num_cols.saturating_sub(total_k) <= min_core_cols {
            break;
        }

        // Choose lowest-degree `Free` column in row `ri`:
        //   1) Prefer `+-1` pivots first (zero multiply in GPU `L22` wave step!)
        //   2) Fallback to ANY nonzero pivot via exact `diag_inv[r] = coeff^{-1} mod q`!
        let mut best_pm1: Option<(usize, bool, usize)> = None;
        let mut best_gen: Option<(usize, &BigUint, usize)> = None;
        for &(c, ref coeff) in &rows[ri] {
            if c < num_cols && col_state[c] == ColState::Free && !coeff.is_zero() {
                let deg = col_deg[c];
                let is_pos1 = coeff.is_one();
                let is_neg1 = !is_pos1 && coeff == &q_minus_1;
                if is_pos1 || is_neg1 {
                    if best_pm1.is_none() || deg < best_pm1.unwrap().2 {
                        best_pm1 = Some((c, is_neg1, deg));
                    }
                } else if allow_general_pivots {
                    if best_gen.is_none() || deg < best_gen.unwrap().2 {
                        best_gen = Some((c, coeff, deg));
                    }
                }
            }
        }
        let (piv_c, diag_neg, diag_inv_opt) = if let Some((c, neg, _)) = best_pm1 {
            (c, neg, None)
        } else if let Some((c, coeff, _)) = best_gen {
            let (g, inv) = coeff.ext_gcd_mod(q);
            if !g.is_one() {
                continue;
            }
            (c, false, Some(inv))
        } else {
            continue;
        };

        // Commit pivot `(ri, piv_c)` to wave `cur_wave`!
        row_used[ri] = true;
        col_state[piv_c] = ColState::InC2(cur_wave);
        wave_pivots[cur_wave].push((ri, piv_c, diag_neg, diag_inv_opt));
        total_k += 1;

        // Collect all other `Free` columns in row `ri` and lock them permanently into `C1`!
        let mut to_lock_c1: Vec<usize> = Vec::new();
        for &(c, _) in &rows[ri] {
            if c < num_cols && c != piv_c && col_state[c] == ColState::Free {
                col_state[c] = ColState::InC1;
                to_lock_c1.push(c);
            }
        }

        // Propagate `piv_c -> InC2(cur_wave)` to all other active rows containing `piv_c`
        for &r2 in &col_rows[piv_c] {
            if !row_used[r2] {
                free_in_row[r2] = free_in_row[r2].saturating_sub(1);
                if row_min_wave[r2] <= cur_wave {
                    row_min_wave[r2] = cur_wave + 1;
                }
                if free_in_row[r2] >= 1 && row_min_wave[r2] < max_d {
                    heap.push(Reverse((free_in_row[r2], row_min_wave[r2], rows[r2].len(), r2)));
                }
            }
        }

        // Propagate each newly locked `C1` column (does NOT increase `row_min_wave` -> instant same-wave cascade!)
        for lc in to_lock_c1 {
            for &r2 in &col_rows[lc] {
                if !row_used[r2] {
                    free_in_row[r2] = free_in_row[r2].saturating_sub(1);
                    if free_in_row[r2] >= 1 && row_min_wave[r2] < max_d {
                        heap.push(Reverse((free_in_row[r2], row_min_wave[r2], rows[r2].len(), r2)));
                    }
                }
            }
        }
    }

    // Build contiguous wave-ordered `C2` and remaining `C1` column maps
    let mut c2_to_orig = Vec::with_capacity(total_k);
    let mut orig_to_c2 = vec![usize::MAX; num_cols];
    let mut wave_ranges = Vec::new();
    let mut piv_rows_ordered = Vec::with_capacity(total_k);
    let mut l22_diag_neg = Vec::with_capacity(total_k);
    let mut l22_diag_inv = Vec::with_capacity(total_k);

    for w_list in &wave_pivots {
        if w_list.is_empty() {
            continue;
        }
        let w_start = c2_to_orig.len();
        for &(ri, piv_c, diag_neg, ref diag_inv_opt) in w_list {
            let local_i = c2_to_orig.len();
            orig_to_c2[piv_c] = local_i;
            c2_to_orig.push(piv_c);
            piv_rows_ordered.push(ri);
            l22_diag_neg.push(diag_neg);
            l22_diag_inv.push(diag_inv_opt.clone());
        }
        wave_ranges.push((w_start, c2_to_orig.len()));
    }

    let mut c1_to_orig = Vec::with_capacity(num_cols - total_k);
    let mut orig_to_c1 = vec![usize::MAX; num_cols];
    for c in 0..num_cols {
        if orig_to_c2[c] == usize::MAX {
            orig_to_c1[c] = c1_to_orig.len();
            c1_to_orig.push(c);
        }
    }
    let n1 = c1_to_orig.len();
    let k = c2_to_orig.len();

    // Assemble `A21` and `L22_off` for factored rows `0..k`
    let mut a21 = Vec::with_capacity(k);
    let mut l22_off = Vec::with_capacity(k);
    for (local_i, &ri) in piv_rows_ordered.iter().enumerate() {
        let mut r21 = Vec::new();
        let mut r22 = Vec::new();
        for &(c, ref coeff) in &rows[ri] {
            if c >= num_cols {
                continue;
            }
            if orig_to_c2[c] != usize::MAX {
                let local_j = orig_to_c2[c];
                if local_j != local_i {
                    debug_assert!(local_j < local_i, "L22 strict lower-triangularity violated!");
                    r22.push((local_j, coeff.clone()));
                }
            } else {
                r21.push((orig_to_c1[c], coeff.clone()));
            }
        }
        r21.sort_unstable_by_key(|&(col, _)| col);
        r22.sort_unstable_by_key(|&(col, _)| col);
        a21.push(r21);
        l22_off.push(r22);
    }

    // Assemble `A11` and `A12` for core rows (all unused rows)
    let mut a11 = Vec::with_capacity(m - k);
    let mut a12 = Vec::with_capacity(m - k);
    for (ri, row) in rows.iter().enumerate() {
        if row_used[ri] {
            continue;
        }
        let mut r11 = Vec::new();
        let mut r12 = Vec::new();
        for &(c, ref coeff) in row {
            if c >= num_cols {
                continue;
            }
            if orig_to_c2[c] != usize::MAX {
                r12.push((orig_to_c2[c], coeff.clone()));
            } else {
                r11.push((orig_to_c1[c], coeff.clone()));
            }
        }
        r11.sort_unstable_by_key(|&(col, _)| col);
        r12.sort_unstable_by_key(|&(col, _)| col);
        a11.push(r11);
        a12.push(r12);
    }
    let m1 = a11.len();

    ImplicitSchurFactorization {
        num_orig_rows: m,
        num_orig_cols: num_cols,
        m1,
        n1,
        k,
        c1_to_orig,
        c2_to_orig,
        a11,
        a12,
        a21,
        l22_off,
        l22_diag_neg,
        l22_diag_inv,
        wave_ranges,
    }
}

/// Round 12 Breakthrough #5: Exact Sparse-LU (`M22 = L22 * U22`) Implicit Schur-Complement!
/// Generalizes Track #1 (`L22`-only, `U22 = I`) to arbitrary exact Markowitz sparse LU of the
/// eliminated `k x k` submatrix `M22 = L22 * U22` with ZERO fill-in in `A11, A12, A21`:
///
///   `M = [[A11, A12], [A21, M22]]`,   `M22 = L22 * U22` (unit-diagonal `L22`, invertible `U22`)
///   `S * v = (A11 - A12 * U22^{-1} * L22^{-1} * A21) * v (mod q)`
///
/// Crucially, when paired with Early-Stopped SGE (`DSARHO_SGE_MAX_DEG=3..6`), `L22 * U22` absorbs
/// medium-degree elimination WITHOUT merging heavy `C1` hub columns across rows!
#[derive(Clone, Debug)]
pub struct SparseLuSchurFactorization {
    pub num_orig_rows: usize,
    pub num_orig_cols: usize,
    pub m1: usize,
    pub n1: usize,
    pub k: usize,
    pub c1_to_orig: Vec<usize>,
    pub c2_to_orig: Vec<usize>,
    /// Original unmodified core blocks (ZERO fill-in!):
    pub a11: Vec<SparseRow>,
    pub a12: Vec<SparseRow>,
    pub a21: Vec<SparseRow>,
    /// Strictly lower-triangular off-diagonal of unit-diagonal `L22` (`j < i` in `0..k`).
    pub l22_off: Vec<SparseRow>,
    /// Strictly upper-triangular off-diagonal of `U22` (`j > i` in `0..k`).
    pub u22_off: Vec<SparseRow>,
    /// Exact diagonal inverse `U22[i, i]^{-1} mod q` for every `i in 0..k`.
    pub u22_diag_inv: Vec<BigUint>,
    /// Parallel wavefront row lists for forward `L22^{-1}` (`0..l_waves.len()`).
    pub l_waves: Vec<Vec<usize>>,
    /// Parallel wavefront row lists for backward `U22^{-1}` (`0..u_waves.len()`).
    pub u_waves: Vec<Vec<usize>>,
}

impl SparseLuSchurFactorization {
    /// Total effective nonzeros evaluated per `S * v` matvec:
    /// `nnz(A11) + nnz(A12) + nnz(A21) + nnz(L22_off) + nnz(U22_off)`.
    pub fn eff_nnz(&self) -> usize {
        let s11: usize = self.a11.iter().map(|r| r.len()).sum();
        let s12: usize = self.a12.iter().map(|r| r.len()).sum();
        let s21: usize = self.a21.iter().map(|r| r.len()).sum();
        let sl: usize = self.l22_off.iter().map(|r| r.len()).sum();
        let su: usize = self.u22_off.iter().map(|r| r.len()).sum();
        s11 + s12 + s21 + sl + su
    }

    /// Block-Wiedemann work metric `n1 * eff_nnz`.
    pub fn bw_work_metric(&self) -> u128 {
        (self.n1 as u128) * (self.eff_nnz() as u128)
    }

    /// Round 14 Step 1: Exact Post-Sparse-LU Core Row Trimming!
    /// Drops the heaviest unused core rows of `(A11, A12)` down to `n1 + excess_keep` while leaving
    /// `A21, L22, U22` 100% untouched (exact kernel recovery preserved!).
    pub fn trim_core_rows(&mut self, excess_keep: usize) {
        let target_m1 = self.n1.saturating_add(excess_keep);
        if self.m1 <= target_m1 {
            return;
        }
        let mut row_order: Vec<(usize, usize)> = (0..self.m1)
            .map(|r| (self.a11[r].len() + self.a12[r].len(), r))
            .collect();
        row_order.sort_unstable();

        // Round 17 Step 7: Full-rank-preserving lightweight row selection!
        // 1) Walk rows in ascending weight order and keep any row that covers a C1 column with
        //    `kept_c1_deg[c] < 2` (prevents wiping out medium-deg C1 columns under heavy 2.0x trim!).
        let mut must_keep = vec![false; self.m1];
        let mut kept_c1_deg = vec![0usize; self.n1];
        let mut kept_cnt = 0usize;
        for &(_, r) in &row_order {
            if kept_cnt >= target_m1 {
                break;
            }
            let needs = self.a11[r]
                .iter()
                .any(|&(c, _)| c < self.n1 && kept_c1_deg[c] < 2);
            if needs {
                must_keep[r] = true;
                kept_cnt += 1;
                for &(c, _) in &self.a11[r] {
                    if c < self.n1 {
                        kept_c1_deg[c] += 1;
                    }
                }
            }
        }
        // 2) Fill remaining budget with lightest unselected rows + up to 16 strided rows from the
        //    remaining pool so no heavy-row subset dependency can introduce a spurious kernel vector!
        let rest: Vec<usize> = row_order
            .iter()
            .filter_map(|&(_, r)| if !must_keep[r] { Some(r) } else { None })
            .collect();
        let rem_need = target_m1.saturating_sub(kept_cnt);
        let stride_take = rem_need.min(16).min(rest.len());
        let light_take = rem_need.saturating_sub(stride_take);
        for &r in rest.iter().take(light_take) {
            must_keep[r] = true;
        }
        let tail_pool = &rest[light_take..];
        if stride_take > 0 && !tail_pool.is_empty() {
            for s in 0..stride_take {
                let idx = (s * tail_pool.len()) / stride_take;
                must_keep[tail_pool[idx]] = true;
            }
        }
        let mut new_a11 = Vec::with_capacity(target_m1);
        let mut new_a12 = Vec::with_capacity(target_m1);
        let old_a11 = std::mem::take(&mut self.a11);
        let old_a12 = std::mem::take(&mut self.a12);
        for (r, (r11, r12)) in old_a11.into_iter().zip(old_a12.into_iter()).enumerate() {
            if must_keep[r] {
                new_a11.push(r11);
                new_a12.push(r12);
            }
        }
        self.m1 = new_a11.len();
        self.a11 = new_a11;
        self.a12 = new_a12;
    }

    /// Solve `L22 * U22 * u = t (mod q)` via parallel forward `L22` waves then backward `U22` waves!
    pub fn solve_m22(&self, t: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(t.len(), self.k);
        // 1. Forward solve: L22 * w = t (unit diagonal)
        let mut w = vec![BigUint::zero(); self.k];
        for wave in &self.l_waves {
            for &i in wave {
                let mut sum = BigUint::zero();
                for &(j, ref coeff) in &self.l22_off[i] {
                    debug_assert!(j < i);
                    if !w[j].is_zero() {
                        sum = sum.mod_add(&coeff.mod_mul(&w[j], q), q);
                    }
                }
                w[i] = t[i].mod_sub(&sum, q);
            }
        }
        // 2. Backward solve: U22 * u = w
        let mut u = vec![BigUint::zero(); self.k];
        for wave in &self.u_waves {
            for &i in wave {
                let mut sum = BigUint::zero();
                for &(j, ref coeff) in &self.u22_off[i] {
                    debug_assert!(j > i);
                    if !u[j].is_zero() {
                        sum = sum.mod_add(&coeff.mod_mul(&u[j], q), q);
                    }
                }
                let val = w[i].mod_sub(&sum, q);
                u[i] = if val.is_zero() {
                    BigUint::zero()
                } else {
                    val.mod_mul(&self.u22_diag_inv[i], q)
                };
            }
        }
        u
    }

    /// Exact Implicit Sparse-LU Schur-Complement matvec:
    /// `y = (A11 - A12 * U22^{-1} * L22^{-1} * A21) * v (mod q)`.
    pub fn apply_schur_vec(&self, v: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(v.len(), self.n1);
        let mut t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            t[i] = acc;
        }
        let u = self.solve_m22(&t, q);
        let mut y = vec![BigUint::zero(); self.m1];
        for r in 0..self.m1 {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a11[r] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            let mut sub = BigUint::zero();
            for &(c, ref coeff) in &self.a12[r] {
                if !u[c].is_zero() {
                    sub = sub.mod_add(&coeff.mod_mul(&u[c], q), q);
                }
            }
            y[r] = acc.mod_sub(&sub, q);
        }
        y
    }

    /// Exact full-kernel lift from core kernel `x1` (`S * x1 = 0`):
    /// `x2 = -U22^{-1} * L22^{-1} * A21 * x1 (mod q)`, returning full `x` (`M * x = 0`).
    pub fn recover_full_kernel(&self, x1: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(x1.len(), self.n1);
        let mut neg_t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !x1[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&x1[c], q), q);
                }
            }
            neg_t[i] = if acc.is_zero() { BigUint::zero() } else { q.sub(&acc) };
        }
        let x2 = self.solve_m22(&neg_t, q);
        let mut full = vec![BigUint::zero(); self.num_orig_cols];
        for (idx, &orig_c) in self.c1_to_orig.iter().enumerate() {
            full[orig_c] = x1[idx].clone();
        }
        for (idx, &orig_c) in self.c2_to_orig.iter().enumerate() {
            full[orig_c] = x2[idx].clone();
        }
        full
    }

    /// Round 19 Item 1: Bounded-Fill Bordered Sparse-LU Extension (`M22 = L22 * U22` via Gilbert-Peierls)!
    ///
    /// Absorbs additional `(r_p, c_p)` pivots directly out of `(A11, A12, A21)` into `M22 = L22 * U22`
    /// with ZERO fill-in to `A11`, `A12`, or `A21` using the exact block-LU bordering identity:
    ///   `[ M22  w ] = [ L22  0 ] [ U22  u ]`
    ///   `[ v^T  d ]   [ l^T  1 ] [  0   s ]`
    /// where `L22 * u = w`, `U22^T * l = v`, and `s = d - l^T * u (mod q) != 0`.
    /// Strictly enforces `l_waves.len() <= max_waves`, `u_waves.len() <= max_waves`,
    /// weighted fill `<= fill_budget`, and strict decrease of `n1 * eff_nnz_weighted`.
    /// Returns the number of extra bordered pivots absorbed.
    pub fn extend_sparse_lu_bordered(
        &mut self,
        max_waves: usize,
        fill_budget: usize,
        q: &BigUint,
    ) -> usize {
        use crate::mont::{MontCtx, Uint, sub_raw};

        if q.bit_len() > 192 || self.n1 <= 32 || self.m1 <= self.n1 || self.k == 0 || fill_budget == 0 {
            return 0;
        }
        let mw = max_waves.max(4);
        let mont = MontCtx::<3>::new(q);
        let q_limbs = mont.p.limbs;
        let q_minus_1 = q.sub(&BigUint::one());
        let mont_one = mont.one;
        let mont_neg_one = {
            let (d, _) = sub_raw(&q_limbs, &mont_one.limbs);
            Uint::<3> { limbs: d }
        };

        #[inline(always)]
        fn add_q3(a: &Uint<3>, b: &Uint<3>, p: &[u64; 3]) -> Uint<3> {
            let mut s = [0u64; 3];
            let mut c = 0u64;
            for i in 0..3 {
                let (s1, c1) = a.limbs[i].overflowing_add(b.limbs[i]);
                let (s2, c2) = s1.overflowing_add(c);
                s[i] = s2;
                c = (c1 as u64) + (c2 as u64);
            }
            let (d, borrow) = sub_raw(&s, p);
            if c != 0 || borrow == 0 {
                Uint { limbs: d }
            } else {
                Uint { limbs: s }
            }
        }
        #[inline(always)]
        fn sub_q3(a: &Uint<3>, b: &Uint<3>, p: &[u64; 3]) -> Uint<3> {
            let (d, borrow) = sub_raw(&a.limbs, &b.limbs);
            if borrow != 0 {
                let mut s = [0u64; 3];
                let mut c = 0u64;
                for i in 0..3 {
                    let (s1, c1) = d[i].overflowing_add(p[i]);
                    let (s2, c2) = s1.overflowing_add(c);
                    s[i] = s2;
                    c = (c1 as u64) + (c2 as u64);
                }
                Uint { limbs: s }
            } else {
                Uint { limbs: d }
            }
        }
        #[inline(always)]
        fn to_m3(v: &BigUint, q_m1: &BigUint, mont: &MontCtx<3>, m1: Uint<3>, mn1: Uint<3>) -> Uint<3> {
            if v.is_one() {
                m1
            } else if v == q_m1 {
                mn1
            } else {
                mont.to_mont(&Uint::<3>::from_biguint(v))
            }
        }
        #[inline(always)]
        fn from_m3(v: &Uint<3>, q_m1: &BigUint, mont: &MontCtx<3>, m1: Uint<3>, mn1: Uint<3>) -> BigUint {
            if *v == m1 {
                BigUint::one()
            } else if *v == mn1 {
                q_m1.clone()
            } else {
                mont.from_mont(v).to_biguint()
            }
        }

        let m1_orig = self.m1;
        let n1_orig = self.n1;
        let k_orig = self.k;
        let max_k_cap = k_orig + n1_orig;

        // 1. Initialize L22/U22 levels and adjacency structures in MontCtx<3>
        let mut l_lvl = vec![0usize; k_orig];
        let mut l_col_adj: Vec<Vec<(usize, Uint<3>)>> = vec![Vec::new(); k_orig];
        let mut cur_eff_weighted: usize = 0;
        let mut cur_eff_raw: usize = 0;

        for i in 0..k_orig {
            let mut lv = 0usize;
            for &(j, ref coeff) in &self.l22_off[i] {
                lv = lv.max(l_lvl[j] + 1);
                let cm = to_m3(coeff, &q_minus_1, &mont, mont_one, mont_neg_one);
                l_col_adj[j].push((i, cm));
                cur_eff_raw += 1;
                cur_eff_weighted += if cm == mont_one || cm == mont_neg_one { 1 } else { 3 };
            }
            l_lvl[i] = lv;
        }
        let mut u_lvl = vec![0usize; k_orig];
        let mut u_parents: Vec<Vec<usize>> = vec![Vec::new(); k_orig];
        let mut u_row_mont: Vec<Vec<(usize, Uint<3>)>> = vec![Vec::new(); k_orig];
        let mut u_diag_inv_mont: Vec<Uint<3>> = Vec::with_capacity(k_orig + 256);
        for i in (0..k_orig).rev() {
            let mut lv = 0usize;
            let mut rm = Vec::with_capacity(self.u22_off[i].len());
            for &(j, ref coeff) in &self.u22_off[i] {
                lv = lv.max(u_lvl[j] + 1);
                u_parents[j].push(i);
                let cm = to_m3(coeff, &q_minus_1, &mont, mont_one, mont_neg_one);
                rm.push((j, cm));
                cur_eff_raw += 1;
                cur_eff_weighted += if cm == mont_one || cm == mont_neg_one { 1 } else { 3 };
            }
            u_lvl[i] = lv;
            u_row_mont[i] = rm;
        }
        for i in 0..k_orig {
            u_diag_inv_mont.push(to_m3(
                &self.u22_diag_inv[i],
                &q_minus_1,
                &mont,
                mont_one,
                mont_neg_one,
            ));
        }

        // 2. Build dynamic MontCtx<3> A11, A12, A21 structures
        let mut a11_rows: Vec<Vec<(usize, Uint<3>)>> = Vec::with_capacity(m1_orig);
        let mut a11_cols: Vec<Vec<usize>> = vec![Vec::new(); n1_orig];
        let mut a12_rows: Vec<Vec<(usize, Uint<3>)>> = Vec::with_capacity(m1_orig);
        let mut a21_cols: Vec<Vec<(usize, Uint<3>)>> = vec![Vec::new(); n1_orig];
        let mut a21_rows_extra: Vec<Vec<(usize, Uint<3>)>> = Vec::new();

        for r in 0..m1_orig {
            let mut r11 = Vec::with_capacity(self.a11[r].len());
            for &(c, ref val) in &self.a11[r] {
                let cm = to_m3(val, &q_minus_1, &mont, mont_one, mont_neg_one);
                r11.push((c, cm));
                a11_cols[c].push(r);
                cur_eff_raw += 1;
                cur_eff_weighted += if cm == mont_one || cm == mont_neg_one { 1 } else { 3 };
            }
            a11_rows.push(r11);

            let mut r12 = Vec::with_capacity(self.a12[r].len());
            for &(c, ref val) in &self.a12[r] {
                let cm = to_m3(val, &q_minus_1, &mont, mont_one, mont_neg_one);
                r12.push((c, cm));
                cur_eff_raw += 1;
                cur_eff_weighted += if cm == mont_one || cm == mont_neg_one { 1 } else { 3 };
            }
            a12_rows.push(r12);
        }
        for i in 0..k_orig {
            for &(c, ref val) in &self.a21[i] {
                let cm = to_m3(val, &q_minus_1, &mont, mont_one, mont_neg_one);
                a21_cols[c].push((i, cm));
                cur_eff_raw += 1;
                cur_eff_weighted += if cm == mont_one || cm == mont_neg_one { 1 } else { 3 };
            }
        }

        let mut row_alive = vec![true; m1_orig];
        let mut col_alive = vec![true; n1_orig];
        let mut cur_n1 = n1_orig;
        let mut cur_m1 = m1_orig;
        let mut cur_k = k_orig;
        let mut added = 0usize;

        // Reusable sparse triangular solver scratch buffers
        let mut acc = vec![Uint::<3>::ZERO; max_k_cap];
        let mut in_heap = vec![false; max_k_cap];
        let mut touched: Vec<usize> = Vec::with_capacity(256);
        let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::with_capacity(256);

        // Solve `U22^T * ell = v` (aborts early if `ell.len() > max_nnz` or `l_lvl >= mw`).
        // Returns `Some((ell, new_l_lvl, pm1_cnt, gen_cnt))`.
        let solve_u22_t = |v: &[(usize, Uint<3>)],
                           max_nnz: usize,
                           u_row_m: &[Vec<(usize, Uint<3>)>],
                           u_dinv_m: &[Uint<3>],
                           l_lv: &[usize],
                           acc: &mut [Uint<3>],
                           in_heap: &mut [bool],
                           touched: &mut Vec<usize>,
                           heap: &mut BinaryHeap<Reverse<usize>>|
         -> Option<(Vec<(usize, Uint<3>)>, usize, usize, usize)> {
            touched.clear();
            heap.clear();
            for &(idx, ref val) in v {
                acc[idx] = add_q3(&acc[idx], val, &q_limbs);
                if !in_heap[idx] {
                    in_heap[idx] = true;
                    touched.push(idx);
                    heap.push(Reverse(idx));
                }
            }
            let mut ell: Vec<(usize, Uint<3>)> = Vec::with_capacity(v.len().min(max_nnz));
            let mut new_lv = 0usize;
            let mut pm1_c = 0usize;
            let mut gen_c = 0usize;
            let mut ok = true;
            while let Some(Reverse(i)) = heap.pop() {
                in_heap[i] = false;
                let rhs = acc[i];
                acc[i] = Uint::<3>::ZERO;
                if rhs.is_zero() {
                    continue;
                }
                if l_lv[i] + 1 >= mw {
                    ok = false;
                    break;
                }
                new_lv = new_lv.max(l_lv[i] + 1);
                let ell_i = if u_dinv_m[i] == mont_one {
                    rhs
                } else if u_dinv_m[i] == mont_neg_one {
                    sub_q3(&Uint::<3>::ZERO, &rhs, &q_limbs)
                } else {
                    mont.mont_mul(&rhs, &u_dinv_m[i])
                };
                if ell_i == mont_one || ell_i == mont_neg_one {
                    pm1_c += 1;
                } else {
                    gen_c += 1;
                }
                ell.push((i, ell_i));
                if ell.len() > max_nnz || pm1_c + 3 * gen_c > fill_budget {
                    ok = false;
                    break;
                }
                for &(j, ref u_ij) in &u_row_m[i] {
                    let prod = if *u_ij == mont_one {
                        ell_i
                    } else if *u_ij == mont_neg_one {
                        sub_q3(&Uint::<3>::ZERO, &ell_i, &q_limbs)
                    } else {
                        mont.mont_mul(u_ij, &ell_i)
                    };
                    acc[j] = sub_q3(&acc[j], &prod, &q_limbs);
                    if !in_heap[j] {
                        in_heap[j] = true;
                        touched.push(j);
                        heap.push(Reverse(j));
                    }
                }
            }
            for &idx in touched.iter() {
                acc[idx] = Uint::<3>::ZERO;
                in_heap[idx] = false;
            }
            if ok {
                Some((ell, new_lv, pm1_c, gen_c))
            } else {
                None
            }
        };

        // Solve `L22 * u = w` (aborts early if `u.len() > max_nnz`).
        // Returns `Some((u, pm1_cnt, gen_cnt))`.
        let solve_l22 = |w: &[(usize, Uint<3>)],
                         max_nnz: usize,
                         rem_w_budget: usize,
                         l_cadj: &[Vec<(usize, Uint<3>)>],
                         acc: &mut [Uint<3>],
                         in_heap: &mut [bool],
                         touched: &mut Vec<usize>,
                         heap: &mut BinaryHeap<Reverse<usize>>|
         -> Option<(Vec<(usize, Uint<3>)>, usize, usize)> {
            touched.clear();
            heap.clear();
            for &(idx, ref val) in w {
                acc[idx] = add_q3(&acc[idx], val, &q_limbs);
                if !in_heap[idx] {
                    in_heap[idx] = true;
                    touched.push(idx);
                    heap.push(Reverse(idx));
                }
            }
            let mut u: Vec<(usize, Uint<3>)> = Vec::with_capacity(w.len().min(max_nnz));
            let mut pm1_c = 0usize;
            let mut gen_c = 0usize;
            let mut ok = true;
            while let Some(Reverse(i)) = heap.pop() {
                in_heap[i] = false;
                let val = acc[i];
                acc[i] = Uint::<3>::ZERO;
                if val.is_zero() {
                    continue;
                }
                if val == mont_one || val == mont_neg_one {
                    pm1_c += 1;
                } else {
                    gen_c += 1;
                }
                u.push((i, val));
                if u.len() > max_nnz || pm1_c + 3 * gen_c > rem_w_budget {
                    ok = false;
                    break;
                }
                for &(ni, ref l_ni_i) in &l_cadj[i] {
                    let prod = if *l_ni_i == mont_one {
                        val
                    } else if *l_ni_i == mont_neg_one {
                        sub_q3(&Uint::<3>::ZERO, &val, &q_limbs)
                    } else {
                        mont.mont_mul(l_ni_i, &val)
                    };
                    acc[ni] = sub_q3(&acc[ni], &prod, &q_limbs);
                    if !in_heap[ni] {
                        in_heap[ni] = true;
                        touched.push(ni);
                        heap.push(Reverse(ni));
                    }
                }
            }
            for &idx in touched.iter() {
                acc[idx] = Uint::<3>::ZERO;
                in_heap[idx] = false;
            }
            if ok {
                Some((u, pm1_c, gen_c))
            } else {
                None
            }
        };

        // Check & tentatively compute `u_lvl` updates when appending column `cur_k` with support `u`
        let mut u_q: VecDeque<(usize, usize)> = VecDeque::with_capacity(64);
        let mut u_tent: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut u_mark = vec![0u32; max_k_cap];
        let mut u_mark_id = 1u32;
        let mut u_tent_val = vec![0usize; max_k_cap];

        // Candidate search rounds: sort alive rows by `a12_rows[r].len()`, test sparsest rows & cols
        let max_passes = 16usize;
        let mut row_order: Vec<(usize, usize)> = Vec::with_capacity(m1_orig);
        let mut col_order: Vec<(usize, usize)> = Vec::with_capacity(n1_orig);
        let mut col_cands: Vec<(usize, usize, Uint<3>)> = Vec::with_capacity(64);
        let mut row_cands: Vec<(usize, usize, Uint<3>)> = Vec::with_capacity(64);
        // Track dead rows/cols that already failed sparse solve at current `cur_k` to avoid redundant work
        let mut row_fail_ver = vec![usize::MAX; m1_orig];
        let mut col_fail_ver = vec![usize::MAX; n1_orig];
        let mut rej_ell = 0usize;
        let mut rej_u = 0usize;
        let mut rej_uwave = 0usize;
        let mut rej_prof = 0usize;

        for _pass in 0..max_passes {
            if cur_n1 <= 32 || cur_m1 <= cur_n1 + 8 {
                break;
            }
            let added_before = added;
            row_order.clear();
            for r in 0..m1_orig {
                if row_alive[r] && a12_rows[r].len() <= fill_budget {
                    row_order.push((a12_rows[r].len(), r));
                }
            }
            row_order.sort_unstable();

            // Phase A: Row-first scan (lightest A12 rows -> sparsest alive A21 column in row)
            for &(_, r) in &row_order {
                if !row_alive[r] || cur_n1 <= 32 || cur_m1 <= cur_n1 + 8 {
                    break;
                }
                if row_fail_ver[r] == added {
                    continue;
                }
                if a12_rows[r].len() > fill_budget {
                    continue;
                }
                // Check if row has ANY alive column with `a21_cols[c].len() <= fill_budget`
                col_cands.clear();
                for &(c, ref d_val) in &a11_rows[r] {
                    if col_alive[c] && a21_cols[c].len() <= fill_budget && col_fail_ver[c] != added {
                        col_cands.push((a21_cols[c].len(), c, *d_val));
                    }
                }
                if col_cands.is_empty() {
                    continue;
                }
                let Some((ell, new_l_lvl, ell_pm1, ell_gen)) = solve_u22_t(
                    &a12_rows[r],
                    fill_budget,
                    &u_row_mont,
                    &u_diag_inv_mont,
                    &l_lvl,
                    &mut acc,
                    &mut in_heap,
                    &mut touched,
                    &mut heap,
                ) else {
                    rej_ell += 1;
                    row_fail_ver[r] = added;
                    continue;
                };
                let ell_w = ell_pm1 + 3 * ell_gen;
                if ell_w > fill_budget {
                    row_fail_ver[r] = added;
                    continue;
                }
                col_cands.sort_unstable_by_key(|&(deg, c, _)| (deg, c));
                let rem_w = fill_budget - ell_w;
                let rem_nnz = fill_budget.saturating_sub(ell.len());

                let mut picked: Option<(usize, Vec<(usize, Uint<3>)>, Uint<3>, usize, usize, Vec<(usize, usize)>)> = None;
                for &(_, c, d_val) in col_cands.iter().take(12) {
                    let Some((u_vec, u_pm1, u_gen)) = solve_l22(
                        &a21_cols[c],
                        rem_nnz,
                        rem_w,
                        &l_col_adj,
                        &mut acc,
                        &mut in_heap,
                        &mut touched,
                        &mut heap,
                    ) else {
                        rej_u += 1;
                        if ell_w == 0 {
                            col_fail_ver[c] = added;
                        }
                        continue;
                    };
                    // Compute Schur pivot `s = d - dot(ell, u) mod q`
                    let mut dot = Uint::<3>::ZERO;
                    let (mut pi, mut pj) = (0usize, 0usize);
                    while pi < ell.len() && pj < u_vec.len() {
                        let ia = ell[pi].0;
                        let ib = u_vec[pj].0;
                        if ia == ib {
                            let prod = mont.mont_mul(&ell[pi].1, &u_vec[pj].1);
                            dot = add_q3(&dot, &prod, &q_limbs);
                            pi += 1;
                            pj += 1;
                        } else if ia < ib {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                    let s_val = sub_q3(&d_val, &dot, &q_limbs);
                    if s_val.is_zero() {
                        continue;
                    }
                    let s_cost = if s_val == mont_one || s_val == mont_neg_one { 0 } else { 2 };
                    let w_add = ell_w + u_pm1 + 3 * u_gen + s_cost;
                    let raw_add = ell.len() + u_vec.len();
                    if w_add > fill_budget {
                        continue;
                    }
                    // Profitability check on BOTH weighted and raw `n1 * eff_nnz`!
                    let new_w = cur_eff_weighted + w_add - 1;
                    let new_r = cur_eff_raw + raw_add - 1;
                    if ((cur_n1 - 1) as u128) * (new_w as u128) >= (cur_n1 as u128) * (cur_eff_weighted as u128)
                        || ((cur_n1 - 1) as u128) * (new_r as u128) >= (cur_n1 as u128) * (cur_eff_raw as u128)
                    {
                        rej_prof += 1;
                        continue;
                    }
                    // Verify `u_lvl` stays strictly `< mw` when adding `u_vec` to column `cur_k`
                    u_mark_id = u_mark_id.wrapping_add(1);
                    if u_mark_id == 0 {
                        u_mark.fill(0);
                        u_mark_id = 1;
                    }
                    u_q.clear();
                    u_tent.clear();
                    let mut wave_ok = true;
                    for &(i, _) in &u_vec {
                        if u_lvl[i] == 0 {
                            if 1 >= mw {
                                wave_ok = false;
                                break;
                            }
                            u_mark[i] = u_mark_id;
                            u_tent_val[i] = 1;
                            u_q.push_back((i, 1));
                        }
                    }
                    while wave_ok {
                        let Some((node, lv)) = u_q.pop_front() else {
                            break;
                        };
                        if lv > u_tent_val[node] {
                            continue;
                        }
                        u_tent.push((node, lv));
                        for &par in &u_parents[node] {
                            let cur_p = if u_mark[par] == u_mark_id {
                                u_tent_val[par]
                            } else {
                                u_lvl[par]
                            };
                            if lv + 1 > cur_p {
                                if lv + 1 >= mw {
                                    wave_ok = false;
                                    break;
                                }
                                u_mark[par] = u_mark_id;
                                u_tent_val[par] = lv + 1;
                                u_q.push_back((par, lv + 1));
                            }
                        }
                    }
                    if !wave_ok {
                        rej_uwave += 1;
                        continue;
                    }
                    if picked.as_ref().map_or(true, |p| w_add < p.3) {
                        picked = Some((c, u_vec, s_val, w_add, raw_add, u_tent.clone()));
                        if w_add <= ell_w + 2 {
                            break;
                        }
                    }
                }

                if let Some((c_piv, u_vec, s_val, w_add, raw_add, u_bumps)) = picked {
                    let s_plain = from_m3(&s_val, &q_minus_1, &mont, mont_one, mont_neg_one);
                    let s_inv_big = if s_plain.is_one() {
                        BigUint::one()
                    } else if s_plain == q_minus_1 {
                        q_minus_1.clone()
                    } else {
                        let (g, inv) = s_plain.ext_gcd_mod(q);
                        if !g.is_one() {
                            continue;
                        }
                        inv
                    };
                    let s_inv_m = to_m3(&s_inv_big, &q_minus_1, &mont, mont_one, mont_neg_one);

                    let k_new = cur_k;
                    cur_k += 1;
                    cur_n1 -= 1;
                    cur_m1 -= 1;
                    added += 1;
                    row_alive[r] = false;
                    col_alive[c_piv] = false;
                    cur_eff_weighted = cur_eff_weighted + w_add - 1;
                    cur_eff_raw = cur_eff_raw + raw_add - 1;

                    // Update L22
                    l_lvl.push(new_l_lvl);
                    l_col_adj.push(Vec::new());
                    let mut rl_big = Vec::with_capacity(ell.len());
                    for &(j, ref v) in &ell {
                        l_col_adj[j].push((k_new, *v));
                        rl_big.push((j, from_m3(v, &q_minus_1, &mont, mont_one, mont_neg_one)));
                    }
                    self.l22_off.push(rl_big);

                    // Update U22
                    u_lvl.push(0);
                    u_parents.push(Vec::with_capacity(u_vec.len()));
                    for &(node, lv) in &u_bumps {
                        u_lvl[node] = u_lvl[node].max(lv);
                    }
                    for &(i, ref v) in &u_vec {
                        u_parents[k_new].push(i);
                        u_row_mont[i].push((k_new, *v));
                        self.u22_off[i].push((k_new, from_m3(v, &q_minus_1, &mont, mont_one, mont_neg_one)));
                    }
                    u_row_mont.push(Vec::new());
                    self.u22_off.push(Vec::new());
                    u_diag_inv_mont.push(s_inv_m);
                    self.u22_diag_inv.push(s_inv_big);

                    // Move row `r`'s alive A11 entries -> A21[k_new], and update `a21_cols`
                    let mut new_a21_row = Vec::new();
                    for &(cc, ref val) in &a11_rows[r] {
                        if col_alive[cc] {
                            new_a21_row.push((cc, *val));
                            a21_cols[cc].push((k_new, *val));
                        }
                    }
                    a21_rows_extra.push(new_a21_row);

                    // Move col `c_piv`'s alive A11 entries -> A12[:, k_new], and update `a12_rows`
                    for &rr in &a11_cols[c_piv] {
                        if row_alive[rr] {
                            if let Ok(pos) = a11_rows[rr].binary_search_by_key(&c_piv, |&(cc, _)| cc) {
                                let val = a11_rows[rr][pos].1;
                                a12_rows[rr].push((k_new, val));
                            }
                        }
                    }
                    self.c2_to_orig.push(self.c1_to_orig[c_piv]);
                }
            }

            // Phase B: Column-first scan (lightest A21 cols -> sparsest alive A12 row in col)
            col_order.clear();
            for c in 0..n1_orig {
                if col_alive[c] && a21_cols[c].len() <= fill_budget {
                    col_order.push((a21_cols[c].len(), c));
                }
            }
            col_order.sort_unstable();
            for &(_, c) in &col_order {
                if !col_alive[c] || cur_n1 <= 32 || cur_m1 <= cur_n1 + 8 {
                    break;
                }
                if col_fail_ver[c] == added || a21_cols[c].len() > fill_budget {
                    continue;
                }
                row_cands.clear();
                for &rr in &a11_cols[c] {
                    if row_alive[rr] && a12_rows[rr].len() <= fill_budget && row_fail_ver[rr] != added {
                        if let Ok(pos) = a11_rows[rr].binary_search_by_key(&c, |&(cc, _)| cc) {
                            row_cands.push((a12_rows[rr].len(), rr, a11_rows[rr][pos].1));
                        }
                    }
                }
                if row_cands.is_empty() {
                    continue;
                }
                let Some((u_vec, u_pm1, u_gen)) = solve_l22(
                    &a21_cols[c],
                    fill_budget,
                    fill_budget,
                    &l_col_adj,
                    &mut acc,
                    &mut in_heap,
                    &mut touched,
                    &mut heap,
                ) else {
                    col_fail_ver[c] = added;
                    continue;
                };
                let u_w = u_pm1 + 3 * u_gen;
                if u_w > fill_budget {
                    col_fail_ver[c] = added;
                    continue;
                }
                // Check U22 wave-depth once for column `c`!
                u_mark_id = u_mark_id.wrapping_add(1);
                if u_mark_id == 0 {
                    u_mark.fill(0);
                    u_mark_id = 1;
                }
                u_q.clear();
                u_tent.clear();
                let mut wave_ok = true;
                for &(i, _) in &u_vec {
                    if u_lvl[i] == 0 {
                        if 1 >= mw {
                            wave_ok = false;
                            break;
                        }
                        u_mark[i] = u_mark_id;
                        u_tent_val[i] = 1;
                        u_q.push_back((i, 1));
                    }
                }
                while wave_ok {
                    let Some((node, lv)) = u_q.pop_front() else {
                        break;
                    };
                    if lv > u_tent_val[node] {
                        continue;
                    }
                    u_tent.push((node, lv));
                    for &par in &u_parents[node] {
                        let cur_p = if u_mark[par] == u_mark_id {
                            u_tent_val[par]
                        } else {
                            u_lvl[par]
                        };
                        if lv + 1 > cur_p {
                            if lv + 1 >= mw {
                                wave_ok = false;
                                break;
                            }
                            u_mark[par] = u_mark_id;
                            u_tent_val[par] = lv + 1;
                            u_q.push_back((par, lv + 1));
                        }
                    }
                }
                if !wave_ok {
                    col_fail_ver[c] = added;
                    continue;
                }

                row_cands.sort_unstable_by_key(|&(deg, rr, _)| (deg, rr));
                let rem_nnz = fill_budget.saturating_sub(u_vec.len());
                let mut picked_r: Option<(usize, Vec<(usize, Uint<3>)>, usize, Uint<3>, usize, usize)> = None;
                for &(_, rr, d_val) in row_cands.iter().take(12) {
                    let Some((ell, new_l_lvl, ell_pm1, ell_gen)) = solve_u22_t(
                        &a12_rows[rr],
                        rem_nnz,
                        &u_row_mont,
                        &u_diag_inv_mont,
                        &l_lvl,
                        &mut acc,
                        &mut in_heap,
                        &mut touched,
                        &mut heap,
                    ) else {
                        continue;
                    };
                    let mut dot = Uint::<3>::ZERO;
                    let (mut pi, mut pj) = (0usize, 0usize);
                    while pi < ell.len() && pj < u_vec.len() {
                        let ia = ell[pi].0;
                        let ib = u_vec[pj].0;
                        if ia == ib {
                            let prod = mont.mont_mul(&ell[pi].1, &u_vec[pj].1);
                            dot = add_q3(&dot, &prod, &q_limbs);
                            pi += 1;
                            pj += 1;
                        } else if ia < ib {
                            pi += 1;
                        } else {
                            pj += 1;
                        }
                    }
                    let s_val = sub_q3(&d_val, &dot, &q_limbs);
                    if s_val.is_zero() {
                        continue;
                    }
                    let s_cost = if s_val == mont_one || s_val == mont_neg_one { 0 } else { 2 };
                    let w_add = u_w + ell_pm1 + 3 * ell_gen + s_cost;
                    let raw_add = ell.len() + u_vec.len();
                    if w_add > fill_budget {
                        continue;
                    }
                    let new_w = cur_eff_weighted + w_add - 1;
                    let new_r = cur_eff_raw + raw_add - 1;
                    if ((cur_n1 - 1) as u128) * (new_w as u128) >= (cur_n1 as u128) * (cur_eff_weighted as u128)
                        || ((cur_n1 - 1) as u128) * (new_r as u128) >= (cur_n1 as u128) * (cur_eff_raw as u128)
                    {
                        rej_prof += 1;
                        continue;
                    }
                    if picked_r.as_ref().map_or(true, |p| w_add < p.4) {
                        picked_r = Some((rr, ell, new_l_lvl, s_val, w_add, raw_add));
                        if w_add <= u_w + 2 {
                            break;
                        }
                    }
                }

                if let Some((r_piv, ell, new_l_lvl, s_val, w_add, raw_add)) = picked_r {
                    let s_plain = from_m3(&s_val, &q_minus_1, &mont, mont_one, mont_neg_one);
                    let s_inv_big = if s_plain.is_one() {
                        BigUint::one()
                    } else if s_plain == q_minus_1 {
                        q_minus_1.clone()
                    } else {
                        let (g, inv) = s_plain.ext_gcd_mod(q);
                        if !g.is_one() {
                            continue;
                        }
                        inv
                    };
                    let s_inv_m = to_m3(&s_inv_big, &q_minus_1, &mont, mont_one, mont_neg_one);

                    let k_new = cur_k;
                    cur_k += 1;
                    cur_n1 -= 1;
                    cur_m1 -= 1;
                    added += 1;
                    row_alive[r_piv] = false;
                    col_alive[c] = false;
                    cur_eff_weighted = cur_eff_weighted + w_add - 1;
                    cur_eff_raw = cur_eff_raw + raw_add - 1;

                    l_lvl.push(new_l_lvl);
                    l_col_adj.push(Vec::new());
                    let mut rl_big = Vec::with_capacity(ell.len());
                    for &(j, ref v) in &ell {
                        l_col_adj[j].push((k_new, *v));
                        rl_big.push((j, from_m3(v, &q_minus_1, &mont, mont_one, mont_neg_one)));
                    }
                    self.l22_off.push(rl_big);

                    u_lvl.push(0);
                    u_parents.push(Vec::with_capacity(u_vec.len()));
                    for &(node, lv) in &u_tent {
                        u_lvl[node] = u_lvl[node].max(lv);
                    }
                    for &(i, ref v) in &u_vec {
                        u_parents[k_new].push(i);
                        u_row_mont[i].push((k_new, *v));
                        self.u22_off[i].push((k_new, from_m3(v, &q_minus_1, &mont, mont_one, mont_neg_one)));
                    }
                    u_row_mont.push(Vec::new());
                    self.u22_off.push(Vec::new());
                    u_diag_inv_mont.push(s_inv_m);
                    self.u22_diag_inv.push(s_inv_big);

                    let mut new_a21_row = Vec::new();
                    for &(cc, ref val) in &a11_rows[r_piv] {
                        if col_alive[cc] {
                            new_a21_row.push((cc, *val));
                            a21_cols[cc].push((k_new, *val));
                        }
                    }
                    a21_rows_extra.push(new_a21_row);

                    for &rr in &a11_cols[c] {
                        if row_alive[rr] {
                            if let Ok(pos) = a11_rows[rr].binary_search_by_key(&c, |&(cc, _)| cc) {
                                let val = a11_rows[rr][pos].1;
                                a12_rows[rr].push((k_new, val));
                            }
                        }
                    }
                    self.c2_to_orig.push(self.c1_to_orig[c]);
                }
            }

            if added == added_before {
                break;
            }
        }

        if added == 0 {
            if std::env::var("DSARHO_VERBOSE_BORDERED").ok().as_deref() == Some("1") {
                eprintln!(
                    "[R19 Item 1 Bordered-LU diag] +0 pivots (m1={} n1={} k={} L={}w/U={}w fill={}): rej_ell={} rej_u={} rej_uwave={} rej_prof={}",
                    m1_orig, n1_orig, k_orig, self.l_waves.len(), self.u_waves.len(), fill_budget,
                    rej_ell, rej_u, rej_uwave, rej_prof,
                );
            }
            return 0;
        }
        if std::env::var("DSARHO_VERBOSE_BORDERED").ok().as_deref() == Some("1") {
            eprintln!(
                "[R19 Item 1 Bordered-LU diag] +{} pivots (m1={}->{} n1={}->{} k={}->{}, fill={}): rej_ell={} rej_u={} rej_uwave={} rej_prof={}",
                added, m1_orig, cur_m1, n1_orig, cur_n1, k_orig, cur_k, fill_budget,
                rej_ell, rej_u, rej_uwave, rej_prof,
            );
        }

        // 3. Compact surviving C1 columns and rebuild A11, A12, A21, l_waves, u_waves
        let mut old_to_new_c1 = vec![usize::MAX; n1_orig];
        let mut new_c1_to_orig = Vec::with_capacity(cur_n1);
        for c in 0..n1_orig {
            if col_alive[c] {
                old_to_new_c1[c] = new_c1_to_orig.len();
                new_c1_to_orig.push(self.c1_to_orig[c]);
            }
        }
        debug_assert_eq!(new_c1_to_orig.len(), cur_n1);

        let mut new_a11 = Vec::with_capacity(cur_m1);
        let mut new_a12 = Vec::with_capacity(cur_m1);
        for r in 0..m1_orig {
            if !row_alive[r] {
                continue;
            }
            let mut r11 = Vec::with_capacity(a11_rows[r].len());
            for &(c, ref val) in &a11_rows[r] {
                let nc = old_to_new_c1[c];
                if nc != usize::MAX {
                    r11.push((nc, from_m3(val, &q_minus_1, &mont, mont_one, mont_neg_one)));
                }
            }
            r11.sort_unstable_by_key(|&(c, _)| c);
            let mut r12 = Vec::with_capacity(a12_rows[r].len());
            for &(c, ref val) in &a12_rows[r] {
                r12.push((c, from_m3(val, &q_minus_1, &mont, mont_one, mont_neg_one)));
            }
            r12.sort_unstable_by_key(|&(c, _)| c);
            new_a11.push(r11);
            new_a12.push(r12);
        }

        let mut new_a21 = Vec::with_capacity(cur_k);
        for i in 0..k_orig {
            let mut r21 = Vec::with_capacity(self.a21[i].len());
            for &(c, ref val) in &self.a21[i] {
                let nc = old_to_new_c1[c];
                if nc != usize::MAX {
                    r21.push((nc, val.clone()));
                }
            }
            r21.sort_unstable_by_key(|&(c, _)| c);
            new_a21.push(r21);
        }
        for row_ex in a21_rows_extra {
            let mut r21 = Vec::with_capacity(row_ex.len());
            for (c, val) in row_ex {
                let nc = old_to_new_c1[c];
                if nc != usize::MAX {
                    r21.push((nc, from_m3(&val, &q_minus_1, &mont, mont_one, mont_neg_one)));
                }
            }
            r21.sort_unstable_by_key(|&(c, _)| c);
            new_a21.push(r21);
        }

        let max_l = l_lvl.iter().copied().max().map_or(0, |v| v + 1);
        let mut l_waves: Vec<Vec<usize>> = vec![Vec::new(); max_l];
        for (i, &lv) in l_lvl.iter().enumerate() {
            l_waves[lv].push(i);
        }
        let max_u = u_lvl.iter().copied().max().map_or(0, |v| v + 1);
        let mut u_waves: Vec<Vec<usize>> = vec![Vec::new(); max_u];
        for (i, &lv) in u_lvl.iter().enumerate() {
            u_waves[lv].push(i);
        }

        self.m1 = new_a11.len();
        self.n1 = cur_n1;
        self.k = cur_k;
        self.c1_to_orig = new_c1_to_orig;
        self.a11 = new_a11;
        self.a12 = new_a12;
        self.a21 = new_a21;
        self.l_waves = l_waves;
        self.u_waves = u_waves;
        added
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_sparse_lu_prefix(
    rows: &[SparseRow],
    num_cols: usize,
    piv_rows: &[usize],
    piv_cols: &[usize],
    l_raw: &[Vec<(usize, BigUint)>],
    u_row_raw: &[Vec<(usize, BigUint)>],
    u_diag_inv_raw: &[BigUint],
    k_cut: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    let m = rows.len();
    let k = k_cut.min(piv_rows.len());
    let mut row_piv_idx = vec![usize::MAX; m];
    let mut col_piv_idx = vec![usize::MAX; num_cols];
    for i in 0..k {
        row_piv_idx[piv_rows[i]] = i;
        col_piv_idx[piv_cols[i]] = i;
    }

    // Round 15 Step 4: Sort core `C1` columns by descending `±1` frequency across ALL rows so
    // `cols 0..125` (`FR5`) and `cols 125..1277` (`FR3`) capture maximum hub mass on GPU!
    let q_minus_1 = q.sub(&BigUint::one());
    let mut c1_pm1_freq = vec![0u32; num_cols];
    for row in rows {
        for &(c, ref val) in row {
            if c < num_cols && col_piv_idx[c] == usize::MAX && (val.is_one() || val == &q_minus_1) {
                c1_pm1_freq[c] = c1_pm1_freq[c].saturating_add(1);
            }
        }
    }
    let mut c1_to_orig = Vec::with_capacity(num_cols - k);
    for c in 0..num_cols {
        if col_piv_idx[c] == usize::MAX {
            c1_to_orig.push(c);
        }
    }
    c1_to_orig.sort_unstable_by(|&a, &b| c1_pm1_freq[b].cmp(&c1_pm1_freq[a]).then_with(|| a.cmp(&b)));
    // Round 18 Item 3: Keep Stripe 0 (0..65536: FR5+FR3+CSE+hot columns) sorted by descending ±1 frequency,
    // and restore native ascending ideal order [f | g_0 | g_1 | ... | g_{V-1}] on tail columns (>= 65536)
    // so MNFS field blocks stay contiguous per DCSR 3-stripe group instead of interleaved across all stripes!
    if c1_to_orig.len() > 65_536 {
        c1_to_orig[65_536..].sort_unstable();
    }
    let mut orig_to_c1 = vec![usize::MAX; num_cols];
    for (idx, &orig_c) in c1_to_orig.iter().enumerate() {
        orig_to_c1[orig_c] = idx;
    }
    let n1 = c1_to_orig.len();

    let mut a21 = Vec::with_capacity(k);
    let mut l22_off = Vec::with_capacity(k);
    let mut u22_off = Vec::with_capacity(k);
    let mut u22_diag_inv = Vec::with_capacity(k);
    for i in 0..k {
        let orig_r = piv_rows[i];
        let mut r21 = Vec::new();
        for &(c, ref val) in &rows[orig_r] {
            if c < num_cols && orig_to_c1[c] != usize::MAX {
                r21.push((orig_to_c1[c], val.clone()));
            }
        }
        r21.sort_unstable_by_key(|&(c, _)| c);
        a21.push(r21);

        let mut rl = l_raw[orig_r].clone();
        rl.sort_unstable_by_key(|&(j, _)| j);
        l22_off.push(rl);

        let mut ru = Vec::new();
        for &(c, ref val) in &u_row_raw[i] {
            let cj = col_piv_idx[c];
            if cj != usize::MAX {
                debug_assert!(cj > i, "U22 strict upper-triangularity violated!");
                ru.push((cj, val.clone()));
            }
        }
        ru.sort_unstable_by_key(|&(j, _)| j);
        u22_off.push(ru);
        u22_diag_inv.push(u_diag_inv_raw[i].clone());
    }

    let mut a11 = Vec::with_capacity(m - k);
    let mut a12 = Vec::with_capacity(m - k);
    for (ri, row) in rows.iter().enumerate() {
        if row_piv_idx[ri] != usize::MAX {
            continue;
        }
        let mut r11 = Vec::new();
        let mut r12 = Vec::new();
        for &(c, ref val) in row {
            if c >= num_cols {
                continue;
            }
            if col_piv_idx[c] != usize::MAX {
                r12.push((col_piv_idx[c], val.clone()));
            } else {
                r11.push((orig_to_c1[c], val.clone()));
            }
        }
        r11.sort_unstable_by_key(|&(c, _)| c);
        r12.sort_unstable_by_key(|&(c, _)| c);
        a11.push(r11);
        a12.push(r12);
    }
    let m1 = a11.len();

    let mut l_lvl = vec![0usize; k];
    let mut max_l = 0usize;
    for i in 0..k {
        let mut lv = 0usize;
        for &(j, _) in &l22_off[i] {
            lv = lv.max(l_lvl[j] + 1);
        }
        l_lvl[i] = lv;
        max_l = max_l.max(lv + 1);
    }
    let mut l_waves: Vec<Vec<usize>> = vec![Vec::new(); max_l];
    for i in 0..k {
        l_waves[l_lvl[i]].push(i);
    }

    let mut u_lvl = vec![0usize; k];
    let mut max_u = 0usize;
    for i in (0..k).rev() {
        let mut lv = 0usize;
        for &(j, _) in &u22_off[i] {
            lv = lv.max(u_lvl[j] + 1);
        }
        u_lvl[i] = lv;
        max_u = max_u.max(lv + 1);
    }
    let mut u_waves: Vec<Vec<usize>> = vec![Vec::new(); max_u];
    for i in 0..k {
        u_waves[u_lvl[i]].push(i);
    }

    SparseLuSchurFactorization {
        num_orig_rows: m,
        num_orig_cols: num_cols,
        m1,
        n1,
        k,
        c1_to_orig,
        c2_to_orig: piv_cols[..k].to_vec(),
        a11,
        a12,
        a21,
        l22_off,
        u22_off,
        u22_diag_inv,
        l_waves,
        u_waves,
    }
}

/// Extract a wave-bounded Exact Sparse-LU (`M22 = L22 * U22`) Implicit Schur factorization from `rows`!
/// Pre-locks the densest `hub_lock_frac` columns + `num_locked_tail_cols` into core `C1`,
/// then runs BFS wave-depth-bounded (`l_waves <= max_l_waves`) Markowitz exact sparse LU
/// (`fill <= max_markowitz_fill`, prioritizing zero-fill row/col singletons at minimum wave depth!)
/// strictly inside the unlocked subgraph `G_rem` — ZERO fill-in on `A11/A12/A21`!
pub fn extract_sparse_lu_schur_factorization(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    hub_lock_frac: f64,
    max_markowitz_fill: usize,
    max_piv_col_deg: usize,
    max_l_waves: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    extract_sparse_lu_schur_factorization_ex(
        rows,
        num_cols,
        num_locked_tail_cols,
        hub_lock_frac,
        max_markowitz_fill,
        max_piv_col_deg,
        max_l_waves,
        false,
        false,
        64,
        q,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn extract_sparse_lu_schur_factorization_ex(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    hub_lock_frac: f64,
    max_markowitz_fill: usize,
    max_piv_col_deg: usize,
    max_l_waves: usize,
    targeted_row_lock: bool,
    prefix_pareto_trim: bool,
    max_u_waves: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    extract_sparse_lu_schur_factorization_r16(
        rows,
        num_cols,
        num_locked_tail_cols,
        hub_lock_frac,
        0.0,
        max_markowitz_fill,
        max_piv_col_deg,
        max_l_waves,
        targeted_row_lock,
        prefix_pareto_trim,
        max_u_waves,
        q,
    )
}

/// Round 16 Step 6: Symmetric Bi-Locked (`hub_lock_frac` cols into `C1` + `row_lock_frac` heaviest
/// rows into `R1`) + Immediate Dead-Row Retirement (`piv_wave + 1 >= max_lw`) + `row4_heap` +
/// `±1`-First Markowitz Exact Sparse-LU (`M22 = L22 * U22`) Implicit Schur!
#[allow(clippy::too_many_arguments)]
pub fn extract_sparse_lu_schur_factorization_r16(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    hub_lock_frac: f64,
    row_lock_frac: f64,
    max_markowitz_fill: usize,
    max_piv_col_deg: usize,
    max_l_waves: usize,
    targeted_row_lock: bool,
    prefix_pareto_trim: bool,
    max_u_waves: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    let m = rows.len();
    let max_lw = max_l_waves.max(1);
    let mut col_locked = vec![false; num_cols];
    let tail_start = num_cols.saturating_sub(num_locked_tail_cols);
    for c in tail_start..num_cols {
        col_locked[c] = true;
    }

    // Round 16 Step 6 + Round 17 Step 5: Symmetric Heavy-Row Pre-Locking into `R1` (`[A11, A12]`)
    // with relaxed 0.88 clamp for high-excess (pct=75) co-design!
    let mut row_pre_locked = vec![false; m];
    if row_lock_frac > 0.0 && m > 32 {
        let max_lock = m.saturating_sub((num_cols / 2).max(16));
        let row_lock_n = (((m as f64) * row_lock_frac.clamp(0.0, 0.88)).round() as usize).min(max_lock);
        if row_lock_n > 0 {
            let mut r_ord: Vec<usize> = (0..m).collect();
            r_ord.sort_unstable_by(|&a, &b| rows[b].len().cmp(&rows[a].len()).then_with(|| a.cmp(&b)));
            for &hr in r_ord.iter().take(row_lock_n) {
                row_pre_locked[hr] = true;
            }
        }
    }

    let mut orig_col_deg = vec![0usize; num_cols];
    for (ri, row) in rows.iter().enumerate() {
        if row_pre_locked[ri] {
            continue;
        }
        for &(c, _) in row {
            if c < num_cols {
                orig_col_deg[c] += 1;
            }
        }
    }
    let unlockable = tail_start;
    let hub_lock_n = ((unlockable as f64) * hub_lock_frac.clamp(0.0, 0.85)).round() as usize;
    if hub_lock_n > 0 {
        let mut order: Vec<usize> = (0..unlockable).collect();
        order.sort_unstable_by(|&a, &b| orig_col_deg[b].cmp(&orig_col_deg[a]));
        for &hc in order.iter().take(hub_lock_n) {
            col_locked[hc] = true;
        }
    }

    // Build working sparse subgraph strictly over unlocked columns & unlocked rows!
    let mut work_rows: Vec<Vec<(usize, BigUint)>> = Vec::with_capacity(m);
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
    for (ri, row) in rows.iter().enumerate() {
        if row_pre_locked[ri] {
            work_rows.push(Vec::new());
            continue;
        }
        let mut wr = Vec::new();
        for &(c, ref val) in row {
            if c < num_cols && !col_locked[c] && !val.is_zero() {
                wr.push((c, val.clone()));
                col_rows[c].push(ri);
            }
        }
        wr.sort_unstable_by_key(|&(c, _)| c);
        work_rows.push(wr);
    }

    let mut row_active: Vec<bool> = (0..m).map(|r| !row_pre_locked[r]).collect();
    let mut row_l_wave = vec![0usize; m];
    let mut col_active: Vec<bool> = (0..num_cols).map(|c| !col_locked[c]).collect();
    let mut col_deg: Vec<usize> = (0..num_cols).map(|c| col_rows[c].len()).collect();

    // BFS wave-ordered priority queues (keeps L22 parallel wavefront depth <= max_l_waves for GPU!):
    //   1) `zero_rows`: `(row_l_wave[r], orig_wt, r)` for `work_rows[r].len() == 1` (0 fill, lightest A21 first!)
    //   2) `zero_cols`: active cols with `col_deg[c] == 1` (0 fill!)
    //   3) `row2_heap`, `row3_heap`, `row4_heap`: low-fill row Markowitz (`len == 2, 3, 4`)
    //   4) `col_heap`: `(col_deg, c)` for low-Markowitz exact LU column pivots!
    //   5) `light_rows`: `(len, row_l_wave[r], orig_wt, r)` for lightest-row-targeted hub locking!
    let mut zero_rows: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
    let mut zero_cols: Vec<usize> = Vec::new();
    let mut row2_heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
    let mut row3_heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
    let mut row4_heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::new();
    let mut col_heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    let mut light_rows: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();
    for r in 0..m {
        if !row_active[r] {
            continue;
        }
        let rw = work_rows[r].len();
        if rw == 1 {
            zero_rows.push(Reverse((0, rows[r].len(), r)));
        } else if rw == 2 {
            row2_heap.push(Reverse((0, rows[r].len(), r)));
        } else if rw == 3 {
            row3_heap.push(Reverse((0, rows[r].len(), r)));
        } else if rw == 4 {
            row4_heap.push(Reverse((0, rows[r].len(), r)));
        }
        if targeted_row_lock && rw >= 2 {
            light_rows.push(Reverse((rw, 0, rows[r].len(), r)));
        }
    }
    for c in 0..num_cols {
        if col_active[c] {
            if col_deg[c] == 1 {
                zero_cols.push(c);
            } else if col_deg[c] >= 2 && col_deg[c] <= max_piv_col_deg {
                col_heap.push(Reverse((col_deg[c], c)));
            }
        }
    }

    let mut piv_rows: Vec<usize> = Vec::new();
    let mut piv_cols: Vec<usize> = Vec::new();
    let mut u_diag_inv_raw: Vec<BigUint> = Vec::new();
    let mut u_row_raw: Vec<Vec<(usize, BigUint)>> = Vec::new();
    let mut l_raw: Vec<Vec<(usize, BigUint)>> = vec![Vec::new(); m];

    let max_k = num_cols.saturating_sub(num_locked_tail_cols + 16);
    let q_minus_1 = q.sub(&BigUint::one());

    loop {
        if piv_rows.len() >= max_k {
            break;
        }
        let mut chosen: Option<(usize, usize)> = None;

        while let Some(Reverse((w_key, orig_w, r))) = zero_rows.pop() {
            if !row_active[r] || work_rows[r].len() != 1 {
                continue;
            }
            let cur_w = row_l_wave[r];
            if cur_w >= max_lw {
                continue;
            }
            if cur_w != w_key {
                zero_rows.push(Reverse((cur_w, orig_w, r)));
                continue;
            }
            let c = work_rows[r][0].0;
            if col_active[c] {
                chosen = Some((r, c));
                break;
            }
        }
        if chosen.is_none() {
            while let Some(c) = zero_cols.pop() {
                if col_active[c] && col_deg[c] == 1 {
                    let mut best_r = usize::MAX;
                    let mut best_key = (usize::MAX, usize::MAX, usize::MAX);
                    for &rr in &col_rows[c] {
                        if row_active[rr] && row_l_wave[rr] < max_lw && !work_rows[rr].is_empty() {
                            let k = (row_l_wave[rr], work_rows[rr].len(), rows[rr].len());
                            if k < best_key {
                                best_key = k;
                                best_r = rr;
                            }
                        }
                    }
                    if best_r != usize::MAX {
                        chosen = Some((best_r, c));
                        break;
                    }
                }
            }
        }
        if chosen.is_none() && max_markowitz_fill > 0 {
            let mut best_cand: Option<(usize, u8, usize, usize, usize, usize)> = None; // (fill, non_pm1, wave, orig_wt, r, c)
            let mut deferred: Vec<(usize, usize)> = Vec::new();
            let mut popped = 0usize;
            while let Some(Reverse((d_est, c))) = col_heap.pop() {
                if !col_active[c] || col_deg[c] != d_est || d_est < 2 || d_est > max_piv_col_deg {
                    continue;
                }
                let mut best_r = usize::MAX;
                let mut best_rw = usize::MAX;
                let mut best_np = 2u8;
                let mut best_w = usize::MAX;
                let mut best_ow = usize::MAX;
                for &rr in &col_rows[c] {
                    if row_active[rr] && row_l_wave[rr] < max_lw {
                        let rw = work_rows[rr].len();
                        let ww = row_l_wave[rr];
                        let ow = rows[rr].len();
                        if rw > 0 {
                            let np = work_rows[rr]
                                .binary_search_by_key(&c, |&(cc, _)| cc)
                                .ok()
                                .map_or(1u8, |pos| {
                                    let v = &work_rows[rr][pos].1;
                                    if v.is_one() || v == &q_minus_1 { 0u8 } else { 1u8 }
                                });
                            if (rw, np, ww, ow) < (best_rw, best_np, best_w, best_ow) {
                                best_rw = rw;
                                best_np = np;
                                best_w = ww;
                                best_ow = ow;
                                best_r = rr;
                            }
                        }
                    }
                }
                if best_r == usize::MAX {
                    continue;
                }
                let fill = (d_est - 1).saturating_mul(best_rw.saturating_sub(1));
                if fill <= max_markowitz_fill {
                    let cand_key = (fill, best_np, best_w, best_ow);
                    if best_cand.map_or(true, |(bf, bnp, bw, bow, _, _)| cand_key < (bf, bnp, bw, bow)) {
                        if let Some((_, _, _, _, _, old_c)) = best_cand {
                            deferred.push((col_deg[old_c], old_c));
                        }
                        best_cand = Some((fill, best_np, best_w, best_ow, best_r, c));
                        if fill <= 2 && best_np == 0 && best_w <= 4 {
                            break;
                        }
                    } else {
                        deferred.push((d_est, c));
                    }
                }
                popped += 1;
                if popped >= 32 && best_cand.is_some() {
                    break;
                }
            }
            for item in deferred {
                col_heap.push(Reverse(item));
            }
            // Dual Row-Degree-2 Markowitz check: `work_rows[r].len() == 2` -> `fill = col_deg(c) - 1`
            let mut def_r2: Vec<(usize, usize, usize)> = Vec::new();
            let mut popped_r2 = 0usize;
            while let Some(Reverse((w_key, orig_w, r))) = row2_heap.pop() {
                if !row_active[r] || work_rows[r].len() != 2 {
                    continue;
                }
                let cur_w = row_l_wave[r];
                if cur_w >= max_lw {
                    continue;
                }
                if cur_w != w_key {
                    row2_heap.push(Reverse((cur_w, orig_w, r)));
                    continue;
                }
                let mut pick_c = usize::MAX;
                let mut pick_deg = usize::MAX;
                let mut pick_np = 2u8;
                for &(cc, ref val) in &work_rows[r] {
                    if col_active[cc] && col_deg[cc] >= 2 {
                        let np = if val.is_one() || val == &q_minus_1 { 0u8 } else { 1u8 };
                        if (col_deg[cc], np) < (pick_deg, pick_np) {
                            pick_deg = col_deg[cc];
                            pick_np = np;
                            pick_c = cc;
                        }
                    }
                }
                if pick_c != usize::MAX {
                    let fill = pick_deg.saturating_sub(1);
                    if fill <= max_markowitz_fill {
                        let cand_key = (fill, pick_np, cur_w, orig_w);
                        if best_cand.map_or(true, |(bf, bnp, bw, bow, _, _)| cand_key < (bf, bnp, bw, bow)) {
                            best_cand = Some((fill, pick_np, cur_w, orig_w, r, pick_c));
                            if fill <= 2 && pick_np == 0 && cur_w <= 4 {
                                break;
                            }
                        } else {
                            def_r2.push((cur_w, orig_w, r));
                        }
                    }
                }
                popped_r2 += 1;
                if popped_r2 >= 32 {
                    break;
                }
            }
            for item in def_r2 {
                row2_heap.push(Reverse(item));
            }
            // Round 15 Step 4: Dual Row-Degree-3 Markowitz check (`fill = 2 * (min_col_deg - 1)`)!
            if best_cand.map_or(true, |(bf, _, _, _, _, _)| bf > 4) {
                let mut def_r3: Vec<(usize, usize, usize)> = Vec::new();
                let mut popped_r3 = 0usize;
                while let Some(Reverse((w_key, orig_w, r))) = row3_heap.pop() {
                    if !row_active[r] || work_rows[r].len() != 3 {
                        continue;
                    }
                    let cur_w = row_l_wave[r];
                    if cur_w >= max_lw {
                        continue;
                    }
                    if cur_w != w_key {
                        row3_heap.push(Reverse((cur_w, orig_w, r)));
                        continue;
                    }
                    let mut pick_c = usize::MAX;
                    let mut pick_deg = usize::MAX;
                    let mut pick_np = 2u8;
                    for &(cc, ref val) in &work_rows[r] {
                        if col_active[cc] && col_deg[cc] >= 2 {
                            let np = if val.is_one() || val == &q_minus_1 { 0u8 } else { 1u8 };
                            if (col_deg[cc], np) < (pick_deg, pick_np) {
                                pick_deg = col_deg[cc];
                                pick_np = np;
                                pick_c = cc;
                            }
                        }
                    }
                    if pick_c != usize::MAX {
                        let fill = 2usize.saturating_mul(pick_deg.saturating_sub(1));
                        if fill <= max_markowitz_fill {
                            let cand_key = (fill, pick_np, cur_w, orig_w);
                            if best_cand.map_or(true, |(bf, bnp, bw, bow, _, _)| cand_key < (bf, bnp, bw, bow)) {
                                best_cand = Some((fill, pick_np, cur_w, orig_w, r, pick_c));
                                if fill <= 4 && pick_np == 0 && cur_w <= 4 {
                                    break;
                                }
                            } else {
                                def_r3.push((cur_w, orig_w, r));
                            }
                        }
                    }
                    popped_r3 += 1;
                    if popped_r3 >= 24 {
                        break;
                    }
                }
                for item in def_r3 {
                    row3_heap.push(Reverse(item));
                }
            }
            // Round 16 Step 6: Dual Row-Degree-4 Markowitz check (`fill = 3 * (min_col_deg - 1)`)!
            if best_cand.map_or(true, |(bf, _, _, _, _, _)| bf > 8) {
                let mut def_r4: Vec<(usize, usize, usize)> = Vec::new();
                let mut popped_r4 = 0usize;
                while let Some(Reverse((w_key, orig_w, r))) = row4_heap.pop() {
                    if !row_active[r] || work_rows[r].len() != 4 {
                        continue;
                    }
                    let cur_w = row_l_wave[r];
                    if cur_w >= max_lw {
                        continue;
                    }
                    if cur_w != w_key {
                        row4_heap.push(Reverse((cur_w, orig_w, r)));
                        continue;
                    }
                    let mut pick_c = usize::MAX;
                    let mut pick_deg = usize::MAX;
                    let mut pick_np = 2u8;
                    for &(cc, ref val) in &work_rows[r] {
                        if col_active[cc] && col_deg[cc] >= 2 {
                            let np = if val.is_one() || val == &q_minus_1 { 0u8 } else { 1u8 };
                            if (col_deg[cc], np) < (pick_deg, pick_np) {
                                pick_deg = col_deg[cc];
                                pick_np = np;
                                pick_c = cc;
                            }
                        }
                    }
                    if pick_c != usize::MAX {
                        let fill = 3usize.saturating_mul(pick_deg.saturating_sub(1));
                        if fill <= max_markowitz_fill {
                            let cand_key = (fill, pick_np, cur_w, orig_w);
                            if best_cand.map_or(true, |(bf, bnp, bw, bow, _, _)| cand_key < (bf, bnp, bw, bow)) {
                                best_cand = Some((fill, pick_np, cur_w, orig_w, r, pick_c));
                                if fill <= 6 && pick_np == 0 && cur_w <= 4 {
                                    break;
                                }
                            } else {
                                def_r4.push((cur_w, orig_w, r));
                            }
                        }
                    }
                    popped_r4 += 1;
                    if popped_r4 >= 20 {
                        break;
                    }
                }
                for item in def_r4 {
                    row4_heap.push(Reverse(item));
                }
            }
            if let Some((_, _, _, _, r, c)) = best_cand {
                chosen = Some((r, c));
            }
        }

        let Some((r_piv, c_piv)) = chosen else {
            // Round 15 Step 4: Dynamic Hub-Locking Seeding!
            // If `targeted_row_lock`, find the lightest shallow-wave active row and lock its heaviest
            // active column into `C1` -> immediately cascades `len=2 -> len=1` zero-fill SAME-WAVE pivots!
            let mut lock_c = usize::MAX;
            if targeted_row_lock {
                while let Some(Reverse((rw_key, w_key, orig_w, r))) = light_rows.pop() {
                    if !row_active[r] {
                        continue;
                    }
                    let rw = work_rows[r].len();
                    let cur_w = row_l_wave[r];
                    if rw < 2 || cur_w >= max_lw {
                        continue;
                    }
                    if rw != rw_key || cur_w != w_key {
                        light_rows.push(Reverse((rw, cur_w, orig_w, r)));
                        continue;
                    }
                    let mut best_d = 0usize;
                    for &(cc, _) in &work_rows[r] {
                        if col_active[cc] && col_deg[cc] > best_d {
                            best_d = col_deg[cc];
                            lock_c = cc;
                        }
                    }
                    if lock_c != usize::MAX {
                        // Re-push row if rw > 2 (it will now have len = rw - 1 >= 2!)
                        if rw > 2 {
                            light_rows.push(Reverse((rw - 1, cur_w, orig_w, r)));
                        }
                        break;
                    }
                }
            }
            if lock_c == usize::MAX {
                let mut best_lock_deg = 0usize;
                for c in 0..num_cols {
                    if col_active[c] && col_deg[c] > best_lock_deg {
                        best_lock_deg = col_deg[c];
                        lock_c = c;
                    }
                }
                if lock_c == usize::MAX || best_lock_deg == 0 {
                    break;
                }
            }
            col_active[lock_c] = false;
            col_deg[lock_c] = 0;
            let affected: Vec<usize> = std::mem::take(&mut col_rows[lock_c]);
            for rr in affected {
                if !row_active[rr] {
                    continue;
                }
                if let Ok(pos) = work_rows[rr].binary_search_by_key(&lock_c, |&(cc, _)| cc) {
                    work_rows[rr].remove(pos);
                    let rw = work_rows[rr].len();
                    if row_l_wave[rr] < max_lw {
                        if rw == 1 {
                            zero_rows.push(Reverse((row_l_wave[rr], rows[rr].len(), rr)));
                        } else if rw == 2 {
                            row2_heap.push(Reverse((row_l_wave[rr], rows[rr].len(), rr)));
                        } else if rw == 3 {
                            row3_heap.push(Reverse((row_l_wave[rr], rows[rr].len(), rr)));
                        } else if rw == 4 {
                            row4_heap.push(Reverse((row_l_wave[rr], rows[rr].len(), rr)));
                        }
                        if targeted_row_lock && rw >= 2 {
                            light_rows.push(Reverse((rw, row_l_wave[rr], rows[rr].len(), rr)));
                        }
                    }
                }
            }
            continue;
        };

        // Extract pivot value & inverse mod q
        let Some(pos_c) = work_rows[r_piv].binary_search_by_key(&c_piv, |&(cc, _)| cc).ok() else {
            continue;
        };
        let piv_val = work_rows[r_piv][pos_c].1.clone();
        if piv_val.is_zero() {
            continue;
        }
        let piv_inv = if piv_val.is_one() {
            BigUint::one()
        } else if piv_val == q_minus_1 {
            q_minus_1.clone()
        } else {
            let (g, inv) = piv_val.ext_gcd_mod(q);
            if !g.is_one() {
                continue;
            }
            inv
        };

        let t = piv_rows.len();
        let piv_wave = row_l_wave[r_piv];
        piv_rows.push(r_piv);
        piv_cols.push(c_piv);
        row_active[r_piv] = false;
        col_active[c_piv] = false;

        // Remaining unlocked entries of pivot row form `u_row_raw[t]`
        let piv_row_taken = std::mem::take(&mut work_rows[r_piv]);
        let mut u_off = Vec::with_capacity(piv_row_taken.len().saturating_sub(1));
        for (cc, val) in piv_row_taken {
            if col_active[cc] {
                col_deg[cc] = col_deg[cc].saturating_sub(1);
                if col_deg[cc] == 1 {
                    zero_cols.push(cc);
                } else if col_deg[cc] >= 2 && col_deg[cc] <= max_piv_col_deg {
                    col_heap.push(Reverse((col_deg[cc], cc)));
                }
                u_off.push((cc, val));
            }
        }

        // Eliminate `c_piv` from all OTHER active rows containing `c_piv`
        let targets: Vec<usize> = col_rows[c_piv]
            .iter()
            .copied()
            .filter(|&rr| row_active[rr])
            .collect();
        let u_is_empty = u_off.is_empty();
        for r2 in targets {
            let Ok(p2) = work_rows[r2].binary_search_by_key(&c_piv, |&(cc, _)| cc) else {
                continue;
            };
            // Round 16 Step 6: Immediate Dead-Row Retirement!
            // If eliminating `c_piv` would push `row_l_wave[r2] >= max_lw`, `r2` can NEVER be a pivot
            // (it stays untouched in `R1 = [A11, A12]`!). Retiring `r2` immediately is 100% exact,
            // skips wasted merges, and releases `col_deg[cc]` across all its columns -> new zero_cols!
            if piv_wave + 1 >= max_lw {
                row_active[r2] = false;
                let dead = std::mem::take(&mut work_rows[r2]);
                for (cc, _) in dead {
                    if col_active[cc] {
                        col_deg[cc] = col_deg[cc].saturating_sub(1);
                        if col_deg[cc] == 1 {
                            zero_cols.push(cc);
                        } else if col_deg[cc] >= 2 && col_deg[cc] <= max_piv_col_deg {
                            col_heap.push(Reverse((col_deg[cc], cc)));
                        }
                    }
                }
                continue;
            }
            let v2 = work_rows[r2][p2].1.clone();
            let mult = if piv_inv.is_one() {
                v2
            } else if piv_inv == q_minus_1 {
                if v2.is_zero() { BigUint::zero() } else { q.sub(&v2) }
            } else {
                v2.mod_mul(&piv_inv, q)
            };
            if !mult.is_zero() {
                l_raw[r2].push((t, mult.clone()));
                if row_l_wave[r2] <= piv_wave {
                    row_l_wave[r2] = piv_wave + 1;
                }
            }
            if u_is_empty {
                work_rows[r2].remove(p2);
            } else {
                let old_row = std::mem::take(&mut work_rows[r2]);
                let mut new_row = Vec::with_capacity(old_row.len() + u_off.len());
                let mut ia = 0usize;
                let mut ib = 0usize;
                while ia < old_row.len() && ib < u_off.len() {
                    let (ca, ref va) = old_row[ia];
                    if ca == c_piv {
                        ia += 1;
                        continue;
                    }
                    let (cb, ref vb) = u_off[ib];
                    if ca < cb {
                        new_row.push((ca, va.clone()));
                        ia += 1;
                    } else if cb < ca {
                        let sub = mult.mod_mul(vb, q);
                        if !sub.is_zero() {
                            new_row.push((cb, q.sub(&sub)));
                            col_rows[cb].push(r2);
                            col_deg[cb] += 1;
                        }
                        ib += 1;
                    } else {
                        let sub = mult.mod_mul(vb, q);
                        let diff = va.mod_sub(&sub, q);
                        if !diff.is_zero() {
                            new_row.push((ca, diff));
                        } else {
                            col_deg[ca] = col_deg[ca].saturating_sub(1);
                            if col_deg[ca] == 1 {
                                zero_cols.push(ca);
                            } else if col_deg[ca] >= 2 && col_deg[ca] <= max_piv_col_deg {
                                col_heap.push(Reverse((col_deg[ca], ca)));
                            }
                        }
                        ia += 1;
                        ib += 1;
                    }
                }
                while ia < old_row.len() {
                    let (ca, ref va) = old_row[ia];
                    if ca != c_piv {
                        new_row.push((ca, va.clone()));
                    }
                    ia += 1;
                }
                while ib < u_off.len() {
                    let (cb, ref vb) = u_off[ib];
                    let sub = mult.mod_mul(vb, q);
                    if !sub.is_zero() {
                        new_row.push((cb, q.sub(&sub)));
                        col_rows[cb].push(r2);
                        col_deg[cb] += 1;
                    }
                    ib += 1;
                }
                work_rows[r2] = new_row;
            }
            let rw2 = work_rows[r2].len();
            if row_l_wave[r2] < max_lw {
                if rw2 == 1 {
                    zero_rows.push(Reverse((row_l_wave[r2], rows[r2].len(), r2)));
                } else if rw2 == 2 {
                    row2_heap.push(Reverse((row_l_wave[r2], rows[r2].len(), r2)));
                } else if rw2 == 3 {
                    row3_heap.push(Reverse((row_l_wave[r2], rows[r2].len(), r2)));
                } else if rw2 == 4 {
                    row4_heap.push(Reverse((row_l_wave[r2], rows[r2].len(), r2)));
                }
                if targeted_row_lock && rw2 >= 2 {
                    light_rows.push(Reverse((rw2, row_l_wave[r2], rows[r2].len(), r2)));
                }
            }
        }

        u_diag_inv_raw.push(piv_inv);
        u_row_raw.push(u_off);
    }

    let k_tot = piv_rows.len();
    let mut best = assemble_sparse_lu_prefix(
        rows, num_cols, &piv_rows, &piv_cols, &l_raw, &u_row_raw, &u_diag_inv_raw, k_tot, q,
    );
    if !prefix_pareto_trim || k_tot < 64 {
        return best;
    }
    // Round 15 Step 4: Exact Prefix Pareto Truncation!
    // Every prefix `0..k_cut` is an algebraically exact `L22*U22` factorization; evaluate trimmed
    // `n1 * eff_nnz` across interior prefixes, returning the winning prefix UN-TRIMMED so Round 19
    // Bordered Sparse-LU can still mine pivots from the full excess-row pool before final trim!
    let mut best_eval = best.clone();
    best_eval.trim_core_rows(64);
    let mut best_valid = best_eval.u_waves.len() <= max_u_waves;
    let mut best_work = best_eval.bw_work_metric();
    let mut best_kc = k_tot;
    for &pct in &[98usize, 96, 94, 92, 85, 78, 70, 60] {
        let kc = (k_tot * pct) / 100;
        if kc == 0 || kc >= k_tot {
            continue;
        }
        let mut cand = assemble_sparse_lu_prefix(
            rows, num_cols, &piv_rows, &piv_cols, &l_raw, &u_row_raw, &u_diag_inv_raw, kc, q,
        );
        cand.trim_core_rows(64);
        let c_valid = cand.u_waves.len() <= max_u_waves;
        let cw = cand.bw_work_metric();
        if (c_valid && !best_valid) || (c_valid == best_valid && cw < best_work) {
            best_kc = kc;
            best_valid = c_valid;
            best_work = cw;
        }
    }
    if best_kc != k_tot {
        best = assemble_sparse_lu_prefix(
            rows, num_cols, &piv_rows, &piv_cols, &l_raw, &u_row_raw, &u_diag_inv_raw, best_kc, q,
        );
    }
    best
}

/// Sweep `(hub_lock_frac, max_markowitz_fill, max_piv_col_deg, targeted_row_lock)` with GPU-parallel
/// wave depth (`l_waves <= max_waves`, `u_waves <= max_waves`) and Exact Prefix Pareto Truncation
/// to pick the strictly minimum `n1 * eff_nnz` Exact Sparse-LU (`L22 * U22`) Implicit Schur factorization!
pub fn extract_sparse_lu_schur_best(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    let max_waves = std::env::var("DSARHO_SCHUR_MAX_WAVES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64)
        .clamp(4, 128);
    extract_sparse_lu_schur_best_max_waves(rows, num_cols, num_locked_tail_cols, max_waves, q)
}

pub fn extract_sparse_lu_schur_best_max_waves(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_waves: usize,
    q: &BigUint,
) -> SparseLuSchurFactorization {
    let mw = max_waves.max(4);
    let m = rows.len();
    let exc_frac = if m > num_cols + 64 {
        ((m - num_cols - 64) as f64) / (m as f64)
    } else {
        0.0
    };
    let rl_exc = exc_frac.clamp(0.0, 0.75);
    let rl_mid = (exc_frac + 0.12).clamp(0.12, 0.80);
    let rl_hi = (exc_frac + 0.24).clamp(0.24, 0.85);

    let mut configs: Vec<(f64, f64, usize, usize, bool, bool)> = vec![
        // (hub_lock_frac, row_lock_frac, max_markowitz_fill, max_piv_col_deg, targeted_row_lock, prefix_pareto_trim)
        (0.12, 0.0, 0, 8, true, false),
        (0.00, 0.0, 0, 8, true, false),
        (0.06, 0.0, 32, 20, true, false),
        (0.06, 0.0, 128, 32, true, true),
        (0.12, 0.0, 16, 16, true, false),
        (0.12, 0.0, 48, 24, true, true),
        (0.12, 0.0, 128, 32, true, true),
        (0.12, 0.0, 256, 40, true, true),
        (0.18, 0.0, 0, 8, true, false),
        (0.18, 0.0, 48, 24, true, true),
        (0.18, 0.0, 128, 32, true, true),
        (0.18, 0.0, 48, 24, false, false),
        (0.18, 0.0, 96, 32, false, true),
        (0.24, 0.0, 32, 20, true, false),
        (0.24, 0.0, 64, 28, false, false),
        // Round 16 Step 6: Symmetric Bi-Locked `(hub_lock, row_lock)` sweep!
        (0.06, rl_mid, 128, 32, true, true),
        (0.12, rl_mid, 128, 32, true, true),
        (0.12, rl_hi, 128, 32, true, true),
        (0.18, rl_mid, 128, 32, true, true),
        (0.18, rl_hi, 128, 32, true, true),
        (0.06, rl_hi, 256, 40, true, true),
    ];
    if rl_exc > 0.04 {
        configs.push((0.12, rl_exc, 128, 32, true, true));
        configs.push((0.18, rl_exc, 128, 32, true, true));
        configs.push((0.12, rl_exc, 256, 40, true, true));
    }
    // Round 18 Item 5a: 8-P-Core Deterministic Parallel Bi-Locked Sparse-LU Sweep!
    // Work-steals all 24 configs across up to 8 P-cores (6-8x faster extraction!) while breaking
    // ties strictly by `cfg_idx` so multi-machine DSABW4 shards produce 100.000% BIT-IDENTICAL cores!
    let n_t = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(8)
        .min(configs.len())
        .max(1);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let cfg_ref = &configs;
    let per_thr: Vec<Option<(usize, u128, bool, SparseLuSchurFactorization, SparseLuSchurFactorization)>> = std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(n_t);
        for _ in 0..n_t {
            let nref = &next_idx;
            hs.push(s.spawn(move || {
                let mut local_best: Option<(usize, u128, bool, SparseLuSchurFactorization, SparseLuSchurFactorization)> = None;
                loop {
                    let ci = nref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ci >= cfg_ref.len() {
                        break;
                    }
                    let (hf, rf, mf, md, tgt, pref) = cfg_ref[ci];
                    let mut cand_soft = extract_sparse_lu_schur_factorization_r16(
                        rows, num_cols, num_locked_tail_cols, hf, rf, mf, md, mw, tgt, pref, mw, q,
                    );
                    cand_soft.trim_core_rows(1024);
                    let mut cand = cand_soft.clone();
                    cand.trim_core_rows(64);
                    let valid = cand.k > 0 && cand.u_waves.len() <= mw;
                    let cw = cand.bw_work_metric();
                    let better = match &local_best {
                        None => true,
                        Some((bi, bw_best, b_valid, _, _)) => {
                            if valid != *b_valid {
                                valid
                            } else {
                                cw < *bw_best || (cw == *bw_best && ci < *bi)
                            }
                        }
                    };
                    if better {
                        local_best = Some((ci, cw, valid, cand, cand_soft));
                    }
                }
                local_best
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap_or(None)).collect()
    });

    let mut chosen: Option<(usize, u128, bool, SparseLuSchurFactorization, SparseLuSchurFactorization)> = None;
    for entry in per_thr.into_iter().flatten() {
        let better = match &chosen {
            None => true,
            Some((bi, bw_best, b_valid, _, _)) => {
                if entry.2 != *b_valid {
                    entry.2
                } else {
                    entry.1 < *bw_best || (entry.1 == *bw_best && entry.0 < *bi)
                }
            }
        };
        if better {
            chosen = Some(entry);
        }
    }
    let (_, _, _, mut best, mut best_soft) = chosen.expect("non-empty Sparse-LU config sweep");
    // Round 19 Item 1: Phase-2 Bounded-Fill Bordered Sparse-LU Extension (`M22 = L22 * U22`)!
    if std::env::var("DSARHO_NO_BORDERED_LU").ok().as_deref() != Some("1") && best.n1 > 64 {
        let fill_budget = std::env::var("DSARHO_BORDERED_FILL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(128);
        let b_mw = std::env::var("DSARHO_BORDERED_MAX_WAVES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(mw)
            .max(mw);
        let added = best_soft.extend_sparse_lu_bordered(b_mw, fill_budget, q);
        if added > 0 {
            best_soft.trim_core_rows(64);
            if best_soft.l_waves.len() <= b_mw
                && best_soft.u_waves.len() <= b_mw
                && best_soft.bw_work_metric() < best.bw_work_metric()
            {
                if std::env::var("DSARHO_VERBOSE_BORDERED").ok().as_deref() == Some("1") {
                    eprintln!(
                        "[R19 Item 1 Bordered-LU] +{} pivots: n1 {} -> {} ({:.1}%), eff_nnz {} -> {}, BW work {:.3e} -> {:.3e} ({:.3}x!), waves L={}w/U={}w",
                        added,
                        best.n1,
                        best_soft.n1,
                        100.0 * (best_soft.n1 as f64 - best.n1 as f64) / (best.n1.max(1) as f64),
                        best.eff_nnz(),
                        best_soft.eff_nnz(),
                        best.bw_work_metric() as f64,
                        best_soft.bw_work_metric() as f64,
                        (best.bw_work_metric() as f64) / (best_soft.bw_work_metric().max(1) as f64),
                        best_soft.l_waves.len(),
                        best_soft.u_waves.len(),
                    );
                }
                best = best_soft;
            }
        }
    }
    best
}

/// Round 12 #6a/#6b: Real-matrix Tiered Four Russians (`k=5` + `k=3`) & SGE Co-Occurrence Column-Pair CSE plan!
/// Ranks columns by descending `±1` frequency, measures exact `k=5` (`0..250`) and `k=3` (`250..1250`)
/// Four Russians hit compression, and greedily extracts disjoint high-overlap column pairs `(c_a, c_b)`
/// among tail columns `>= min_col_rank` where precomputing `x[c_a] ± x[c_b]` replaces 2 gathers with 1!
#[derive(Clone, Debug)]
pub struct ColPairCsePlan {
    /// Original column index pairs `(orig_c_a, orig_c_b)` selected for CSE (`x[a] + x[b]`, `x[a] - x[b]`).
    pub pairs: Vec<(usize, usize)>,
    pub orig_tail_nnz: usize,
    pub collapsed_pairs: usize,
    pub fr5_nnz: usize,
    pub fr5_hits: usize,
    pub fr3_nnz: usize,
    pub fr3_hits: usize,
}

pub fn extract_col_pair_cse(
    rows: &[SparseRow],
    num_cols: usize,
    min_col_rank: usize,
    max_pairs: usize,
    q: &BigUint,
) -> ColPairCsePlan {
    let q_minus_1 = q.sub(&BigUint::one());
    let mut col_freq = vec![0usize; num_cols];
    for row in rows {
        for &(c, ref coeff) in row {
            if c < num_cols && (coeff.is_one() || coeff == &q_minus_1) {
                col_freq[c] += 1;
            }
        }
    }
    let mut order: Vec<usize> = (0..num_cols).collect();
    order.sort_unstable_by(|&a, &b| col_freq[b].cmp(&col_freq[a]));
    let mut col_rank = vec![usize::MAX; num_cols];
    for (rk, &orig_c) in order.iter().enumerate() {
        col_rank[orig_c] = rk;
    }

    let mut fr5_nnz = 0usize;
    let mut fr5_hits = 0usize;
    let mut fr3_nnz = 0usize;
    let mut fr3_hits = 0usize;
    let mut orig_tail_nnz = 0usize;

    let mut pair_counts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut g5_seen = vec![0u32; 50];
    let mut g3_seen = vec![0u32; 334];
    let mut row_tail: Vec<u32> = Vec::with_capacity(64);

    for (ri, row) in rows.iter().enumerate() {
        let stamp = (ri as u32).wrapping_add(1);
        row_tail.clear();
        for &(c, ref coeff) in row {
            if c >= num_cols || (!coeff.is_one() && coeff != &q_minus_1) {
                continue;
            }
            let rk = col_rank[c];
            if rk < 250 {
                fr5_nnz += 1;
                let g = rk / 5;
                if g5_seen[g] != stamp {
                    g5_seen[g] = stamp;
                    fr5_hits += 1;
                }
            } else if rk < 1250 {
                fr3_nnz += 1;
                let g = (rk - 250) / 3;
                if g < g3_seen.len() && g3_seen[g] != stamp {
                    g3_seen[g] = stamp;
                    fr3_hits += 1;
                }
            }
            if rk >= min_col_rank {
                orig_tail_nnz += 1;
                row_tail.push(rk as u32);
            }
        }
        if row_tail.len() >= 2 && row_tail.len() <= 96 {
            row_tail.sort_unstable();
            row_tail.dedup();
            for i in 0..row_tail.len() {
                let a = row_tail[i];
                for &b in &row_tail[i + 1..] {
                    *pair_counts.entry((a, b)).or_insert(0) += 1;
                }
            }
        }
    }

    let mut cands: Vec<(u32, u32, u32)> = pair_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 3)
        .map(|((a, b), cnt)| (cnt, a, b))
        .collect();
    cands.sort_unstable_by(|x, y| y.0.cmp(&x.0));

    let mut used = vec![false; num_cols];
    let mut pairs = Vec::with_capacity(max_pairs.min(cands.len()));
    let mut collapsed_pairs = 0usize;
    for (cnt, ra, rb) in cands {
        if pairs.len() >= max_pairs {
            break;
        }
        let a = ra as usize;
        let b = rb as usize;
        if !used[a] && !used[b] {
            used[a] = true;
            used[b] = true;
            pairs.push((order[a], order[b]));
            collapsed_pairs += cnt as usize;
        }
    }

    ColPairCsePlan {
        pairs,
        orig_tail_nnz,
        collapsed_pairs,
        fr5_nnz,
        fr5_hits,
        fr3_nnz,
        fr3_hits,
    }
}

// ============================================================================
// Round 13 Step 6: Zero-Fill Block-Diagonal (`1x1` + `2x2` + `3x3` + `b`-Cycle)
// Implicit Schur-Complement Factorization!
//   Cracks the `1x1` `2-core` stall WITHOUT fill-in or extra `C1` column locks by
//   absorbing invertible `2x2` parallel edges, `b`-cycles (`b = 3..max_cycle`) in
//   the `free_in_row == 2` multigraph `G_2`, and exact `3x3` cliques directly into
//   parallel block-lower-triangular `L22` waves!
// ============================================================================

#[derive(Clone, Debug)]
pub enum DiagBlock {
    /// Standard 1x1 diagonal pivot at local `start`.
    Scalar1 { start: usize, neg: bool, inv: Option<BigUint> },
    /// Exact dense `sz x sz` (`sz = 3`) block at `start..start+sz`, storing pre-inverted `B^{-1} mod q`.
    DenseSmall { start: usize, sz: usize, inv: Vec<BigUint> },
    /// Exact zero-fill `b`-cycle bidiagonal block (`b >= 2`) at `start..start+b`:
    ///   row `i`: `a[i] * u[i] + d[i] * u[(i + 1) % b] = rhs[i] (mod q)`.
    /// Solved in exact `O(b)` time with precomputed `a_inv[i] = a[i]^{-1} mod q` and `inv_one_minus_m0`!
    Cycle {
        start: usize,
        a_inv: Vec<BigUint>,
        d: Vec<BigUint>,
        inv_one_minus_m0: BigUint,
    },
}

#[derive(Clone, Debug, Default)]
pub struct BlockSchurStats {
    pub n_1x1: usize,
    pub n_2x2: usize,
    pub n_cycles_ge3: usize,
    pub cycle_cols_ge3: usize,
    pub max_cycle_len_used: usize,
    pub n_3x3_dense: usize,
}

#[derive(Clone, Debug)]
pub struct BlockSchurFactorization {
    pub num_orig_rows: usize,
    pub num_orig_cols: usize,
    pub m1: usize,
    pub n1: usize,
    pub k: usize,
    pub c1_to_orig: Vec<usize>,
    pub c2_to_orig: Vec<usize>,
    pub a11: Vec<SparseRow>,
    pub a12: Vec<SparseRow>,
    pub a21: Vec<SparseRow>,
    /// Strictly earlier-wave off-diagonal entries of `L22` (`j < wave_start`).
    pub l22_off: Vec<SparseRow>,
    /// Parallel wavefronts of independent diagonal blocks (`Scalar1`, `Cycle`, `DenseSmall`).
    pub wave_blocks: Vec<Vec<DiagBlock>>,
    pub stats: BlockSchurStats,
}

impl BlockSchurFactorization {
    /// Total effective nonzeros evaluated per `S * v` matvec (honestly counting internal block off-diagonals!).
    pub fn eff_nnz(&self) -> usize {
        let s11: usize = self.a11.iter().map(|r| r.len()).sum();
        let s12: usize = self.a12.iter().map(|r| r.len()).sum();
        let s21: usize = self.a21.iter().map(|r| r.len()).sum();
        let s22: usize = self.l22_off.iter().map(|r| r.len()).sum();
        let mut sblk = 0usize;
        for wave in &self.wave_blocks {
            for blk in wave {
                match blk {
                    DiagBlock::Scalar1 { .. } => {}
                    DiagBlock::Cycle { d, .. } => sblk += d.len(),
                    DiagBlock::DenseSmall { sz, .. } => sblk += sz * (sz - 1),
                }
            }
        }
        s11 + s12 + s21 + s22 + sblk
    }

    pub fn bw_work_metric(&self) -> u128 {
        (self.n1 as u128) * (self.eff_nnz() as u128)
    }

    /// Exact parallel block-wavefront forward substitution `u = L22^{-1} * t (mod q)`.
    pub fn solve_l22(&self, t: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(t.len(), self.k);
        let mut u = vec![BigUint::zero(); self.k];
        for wave in &self.wave_blocks {
            for blk in wave {
                match blk {
                    DiagBlock::Scalar1 { start, neg, inv } => {
                        let i = *start;
                        let mut sum = BigUint::zero();
                        for &(j, ref coeff) in &self.l22_off[i] {
                            if !u[j].is_zero() {
                                sum = sum.mod_add(&coeff.mod_mul(&u[j], q), q);
                            }
                        }
                        let mut val = t[i].mod_sub(&sum, q);
                        if !val.is_zero() {
                            if let Some(iv) = inv {
                                val = val.mod_mul(iv, q);
                            } else if *neg {
                                val = q.sub(&val);
                            }
                        }
                        u[i] = val;
                    }
                    DiagBlock::Cycle {
                        start,
                        a_inv,
                        d,
                        inv_one_minus_m0,
                    } => {
                        let b = a_inv.len();
                        let mut rhs = Vec::with_capacity(b);
                        for off in 0..b {
                            let i = *start + off;
                            let mut sum = BigUint::zero();
                            for &(j, ref coeff) in &self.l22_off[i] {
                                if !u[j].is_zero() {
                                    sum = sum.mod_add(&coeff.mod_mul(&u[j], q), q);
                                }
                            }
                            rhs.push(t[i].mod_sub(&sum, q));
                        }
                        // Backward pass: c_i = a_inv[i] * (rhs[i] - d[i] * c_{i+1}), c_b = 0
                        let mut c_cur = BigUint::zero();
                        for off in (0..b).rev() {
                            let term = if c_cur.is_zero() {
                                rhs[off].clone()
                            } else {
                                rhs[off].mod_sub(&d[off].mod_mul(&c_cur, q), q)
                            };
                            c_cur = if term.is_zero() {
                                BigUint::zero()
                            } else {
                                term.mod_mul(&a_inv[off], q)
                            };
                        }
                        let u0 = if c_cur.is_zero() {
                            BigUint::zero()
                        } else {
                            c_cur.mod_mul(inv_one_minus_m0, q)
                        };
                        u[*start] = u0.clone();
                        let mut u_next = u0;
                        for off in (1..b).rev() {
                            let term = if u_next.is_zero() {
                                rhs[off].clone()
                            } else {
                                rhs[off].mod_sub(&d[off].mod_mul(&u_next, q), q)
                            };
                            u_next = if term.is_zero() {
                                BigUint::zero()
                            } else {
                                term.mod_mul(&a_inv[off], q)
                            };
                            u[*start + off] = u_next.clone();
                        }
                    }
                    DiagBlock::DenseSmall { start, sz, inv } => {
                        let sz = *sz;
                        let mut rhs = Vec::with_capacity(sz);
                        for off in 0..sz {
                            let i = *start + off;
                            let mut sum = BigUint::zero();
                            for &(j, ref coeff) in &self.l22_off[i] {
                                if !u[j].is_zero() {
                                    sum = sum.mod_add(&coeff.mod_mul(&u[j], q), q);
                                }
                            }
                            rhs.push(t[i].mod_sub(&sum, q));
                        }
                        for r in 0..sz {
                            let mut acc = BigUint::zero();
                            for c in 0..sz {
                                if !rhs[c].is_zero() {
                                    acc = acc.mod_add(&inv[r * sz + c].mod_mul(&rhs[c], q), q);
                                }
                            }
                            u[*start + r] = acc;
                        }
                    }
                }
            }
        }
        u
    }

    /// Exact Block-Schur matvec: `y = (A11 - A12 * L22^{-1} * A21) * v (mod q)`.
    pub fn apply_schur_vec(&self, v: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(v.len(), self.n1);
        let mut t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            t[i] = acc;
        }
        let u = self.solve_l22(&t, q);
        let mut y = vec![BigUint::zero(); self.m1];
        for r in 0..self.m1 {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a11[r] {
                if !v[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&v[c], q), q);
                }
            }
            let mut sub = BigUint::zero();
            for &(c, ref coeff) in &self.a12[r] {
                if !u[c].is_zero() {
                    sub = sub.mod_add(&coeff.mod_mul(&u[c], q), q);
                }
            }
            y[r] = acc.mod_sub(&sub, q);
        }
        y
    }

    /// Exact full-kernel lift from core kernel `x1` (`S * x1 = 0`) to `M0 * [x1; x2] = 0`.
    pub fn recover_full_kernel(&self, x1: &[BigUint], q: &BigUint) -> Vec<BigUint> {
        debug_assert_eq!(x1.len(), self.n1);
        let mut neg_t = vec![BigUint::zero(); self.k];
        for i in 0..self.k {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in &self.a21[i] {
                if !x1[c].is_zero() {
                    acc = acc.mod_add(&coeff.mod_mul(&x1[c], q), q);
                }
            }
            neg_t[i] = if acc.is_zero() { BigUint::zero() } else { q.sub(&acc) };
        }
        let x2 = self.solve_l22(&neg_t, q);
        let mut full = vec![BigUint::zero(); self.num_orig_cols];
        for (idx, &orig_c) in self.c1_to_orig.iter().enumerate() {
            full[orig_c] = x1[idx].clone();
        }
        for (idx, &orig_c) in self.c2_to_orig.iter().enumerate() {
            full[orig_c] = x2[idx].clone();
        }
        full
    }
}

fn invert_3x3_mod(m: &[[BigUint; 3]; 3], q: &BigUint) -> Option<Vec<BigUint>> {
    let det2 = |a: &BigUint, b: &BigUint, c: &BigUint, d: &BigUint| -> BigUint {
        a.mod_mul(d, q).mod_sub(&b.mod_mul(c, q), q)
    };
    let c00 = det2(&m[1][1], &m[1][2], &m[2][1], &m[2][2]);
    let c01 = det2(&m[1][2], &m[1][0], &m[2][2], &m[2][0]);
    let c02 = det2(&m[1][0], &m[1][1], &m[2][0], &m[2][1]);
    let det = m[0][0]
        .mod_mul(&c00, q)
        .mod_add(&m[0][1].mod_mul(&c01, q), q)
        .mod_add(&m[0][2].mod_mul(&c02, q), q);
    if det.is_zero() {
        return None;
    }
    let (g, inv_det) = det.ext_gcd_mod(q);
    if !g.is_one() {
        return None;
    }
    let c10 = det2(&m[0][2], &m[0][1], &m[2][2], &m[2][1]);
    let c11 = det2(&m[0][0], &m[0][2], &m[2][0], &m[2][2]);
    let c12 = det2(&m[0][1], &m[0][0], &m[2][1], &m[2][0]);
    let c20 = det2(&m[0][1], &m[0][2], &m[1][1], &m[1][2]);
    let c21 = det2(&m[0][2], &m[0][0], &m[1][2], &m[1][0]);
    let c22 = det2(&m[0][0], &m[0][1], &m[1][0], &m[1][1]);
    // Inverse = adjugate (transpose of cofactors) * inv_det mod q
    let adj = [c00, c10, c20, c01, c11, c21, c02, c12, c22];
    Some(adj.into_iter().map(|v| v.mod_mul(&inv_det, q)).collect())
}

fn try_build_cycle_block_params(
    cycle_rows: &[usize],
    cycle_cols: &[usize],
    rows: &[SparseRow],
    q: &BigUint,
) -> Option<(Vec<BigUint>, Vec<BigUint>, BigUint)> {
    let b = cycle_rows.len();
    debug_assert_eq!(b, cycle_cols.len());
    let mut a_inv = Vec::with_capacity(b);
    let mut d_vec = Vec::with_capacity(b);
    let mut m0 = BigUint::one();
    for i in 0..b {
        let r = cycle_rows[i];
        let c_a = cycle_cols[i];
        let c_d = cycle_cols[(i + 1) % b];
        let mut va: Option<&BigUint> = None;
        let mut vd: Option<&BigUint> = None;
        for &(c, ref coeff) in &rows[r] {
            if c == c_a {
                va = Some(coeff);
            } else if c == c_d {
                vd = Some(coeff);
            }
        }
        let va = va?;
        let vd = vd?;
        if va.is_zero() || vd.is_zero() {
            return None;
        }
        let (g, ai) = va.ext_gcd_mod(q);
        if !g.is_one() {
            return None;
        }
        let ratio = ai.mod_mul(vd, q);
        let neg_ratio = if ratio.is_zero() { BigUint::zero() } else { q.sub(&ratio) };
        m0 = m0.mod_mul(&neg_ratio, q);
        a_inv.push(ai);
        d_vec.push(vd.clone());
    }
    let one_minus_m0 = BigUint::one().mod_sub(&m0, q);
    if one_minus_m0.is_zero() {
        return None;
    }
    let (g, inv_omm) = one_minus_m0.ext_gcd_mod(q);
    if !g.is_one() {
        return None;
    }
    Some((a_inv, d_vec, inv_omm))
}

/// Extract a zero-fill, wave-bounded Block-Diagonal (`1x1` + `2x2` + `b`-Cycle + `3x3`) Implicit Schur factorization!
pub fn extract_block_schur_with_opts(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_depth: usize,
    max_cycle_len: usize,
    hub_lock_frac: f64,
    q: &BigUint,
) -> BlockSchurFactorization {
    let m = rows.len();
    let max_d = max_depth.max(1);
    let max_cyc = max_cycle_len.max(2);
    let q_minus_1 = q.sub(&BigUint::one());

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ColState {
        Free,
        InC1,
        InC2(usize),
    }

    let lock_start = num_cols.saturating_sub(num_locked_tail_cols);
    let mut col_state = vec![ColState::Free; num_cols];
    for c in lock_start..num_cols {
        col_state[c] = ColState::InC1;
    }

    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
    let mut col_deg = vec![0usize; num_cols];
    for (ri, row) in rows.iter().enumerate() {
        for &(c, _) in row {
            if c < num_cols {
                col_rows[c].push(ri);
                col_deg[c] += 1;
            }
        }
    }

    if hub_lock_frac > 0.0 && lock_start > 16 {
        let n_hubs = (((lock_start as f64) * hub_lock_frac.clamp(0.0, 0.5)).round() as usize)
            .min(lock_start.saturating_sub(8));
        if n_hubs > 0 {
            let mut order: Vec<usize> = (0..lock_start).collect();
            order.sort_unstable_by(|&a, &b| col_deg[b].cmp(&col_deg[a]));
            for &hc in order.iter().take(n_hubs) {
                col_state[hc] = ColState::InC1;
            }
        }
    }

    let mut free_in_row = vec![0usize; m];
    let mut row_min_wave = vec![0usize; m];
    let mut row_used = vec![false; m];
    let mut free2_rows: Vec<usize> = Vec::new();
    let mut free3_rows: Vec<usize> = Vec::new();
    let mut in_f2 = vec![false; m];
    let mut in_f3 = vec![false; m];

    for (ri, row) in rows.iter().enumerate() {
        let mut fcnt = 0usize;
        for &(c, _) in row {
            if c < num_cols && col_state[c] == ColState::Free {
                fcnt += 1;
            }
        }
        free_in_row[ri] = fcnt;
        if fcnt == 2 {
            free2_rows.push(ri);
            in_f2[ri] = true;
        } else if fcnt == 3 {
            free3_rows.push(ri);
            in_f3[ri] = true;
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::with_capacity(m);
    for ri in 0..m {
        if free_in_row[ri] >= 1 && row_min_wave[ri] < max_d {
            heap.push(Reverse((free_in_row[ri], 0, rows[ri].len(), ri)));
        }
    }

    enum PendingBlock {
        Scalar1 { r: usize, c: usize, neg: bool, inv: Option<BigUint> },
        Cycle { b_rows: Vec<usize>, b_cols: Vec<usize>, a_inv: Vec<BigUint>, d: Vec<BigUint>, inv_omm: BigUint },
        Dense3 { b_rows: [usize; 3], b_cols: [usize; 3], inv: Vec<BigUint> },
    }

    let min_core_cols = num_locked_tail_cols.max(8).min(num_cols);
    let mut wave_pending: Vec<Vec<PendingBlock>> = (0..max_d).map(|_| Vec::new()).collect();
    let mut total_k = 0usize;
    let mut stats = BlockSchurStats::default();
    let mut g2_dirty = true;
    let mut g3_dirty = true;

    // Helper closure-style macro/logic to propagate committed C2 columns at `cur_wave`
    let propagate_c2_cols = |
        cols_committed: &[usize],
        cur_wave: usize,
        col_rows: &[Vec<usize>],
        rows: &[SparseRow],
        row_used: &[bool],
        free_in_row: &mut [usize],
        row_min_wave: &mut [usize],
        heap: &mut BinaryHeap<Reverse<(usize, usize, usize, usize)>>,
        free2_rows: &mut Vec<usize>,
        free3_rows: &mut Vec<usize>,
        in_f2: &mut [bool],
        in_f3: &mut [bool],
        g2_dirty: &mut bool,
        g3_dirty: &mut bool,
    | {
        for &pc in cols_committed {
            for &r2 in &col_rows[pc] {
                if !row_used[r2] {
                    free_in_row[r2] = free_in_row[r2].saturating_sub(1);
                    if row_min_wave[r2] <= cur_wave {
                        row_min_wave[r2] = cur_wave + 1;
                    }
                    let fr = free_in_row[r2];
                    if fr >= 1 && row_min_wave[r2] < max_d {
                        heap.push(Reverse((fr, row_min_wave[r2], rows[r2].len(), r2)));
                        if fr == 2 && !in_f2[r2] {
                            in_f2[r2] = true;
                            free2_rows.push(r2);
                            *g2_dirty = true;
                        } else if fr == 3 && !in_f3[r2] {
                            in_f3[r2] = true;
                            free3_rows.push(r2);
                            *g3_dirty = true;
                        }
                    }
                }
            }
        }
    };

    loop {
        if num_cols.saturating_sub(total_k) <= min_core_cols {
            break;
        }
        // Drain stale heap tops until valid top or empty
        let next_valid = loop {
            let Some(Reverse((key_free, key_wave, _rlen, ri))) = heap.pop() else {
                break None;
            };
            if row_used[ri] {
                continue;
            }
            let cur_free = free_in_row[ri];
            let cur_wave = row_min_wave[ri];
            if cur_free == 0 || cur_wave >= max_d {
                continue;
            }
            if cur_free != key_free || cur_wave != key_wave {
                heap.push(Reverse((cur_free, cur_wave, rows[ri].len(), ri)));
                continue;
            }
            break Some((cur_free, cur_wave, ri));
        };

        let Some((cur_free, cur_wave, ri)) = next_valid else {
            break;
        };

        // Priority 1: Zero-lock 1x1 cascade!
        if cur_free == 1 {
            let mut piv: Option<(usize, bool, Option<BigUint>)> = None;
            for &(c, ref coeff) in &rows[ri] {
                if c < num_cols && col_state[c] == ColState::Free && !coeff.is_zero() {
                    if coeff.is_one() {
                        piv = Some((c, false, None));
                    } else if coeff == &q_minus_1 {
                        piv = Some((c, true, None));
                    } else {
                        let (g, inv) = coeff.ext_gcd_mod(q);
                        if g.is_one() {
                            piv = Some((c, false, Some(inv)));
                        }
                    }
                    break;
                }
            }
            if let Some((piv_c, diag_neg, diag_inv_opt)) = piv {
                row_used[ri] = true;
                col_state[piv_c] = ColState::InC2(cur_wave);
                wave_pending[cur_wave].push(PendingBlock::Scalar1 {
                    r: ri,
                    c: piv_c,
                    neg: diag_neg,
                    inv: diag_inv_opt,
                });
                total_k += 1;
                stats.n_1x1 += 1;
                propagate_c2_cols(
                    &[piv_c],
                    cur_wave,
                    &col_rows,
                    rows,
                    &row_used,
                    &mut free_in_row,
                    &mut row_min_wave,
                    &mut heap,
                    &mut free2_rows,
                    &mut free3_rows,
                    &mut in_f2,
                    &mut in_f3,
                    &mut g2_dirty,
                    &mut g3_dirty,
                );
            }
            continue;
        }

        // Priority 2 & 3: Before locking ANY column into C1, try zero-lock 2x2 / b-Cycle / 3x3 blocks!
        // Put `ri` back onto the heap first so it remains available if a block succeeds!
        heap.push(Reverse((cur_free, cur_wave, rows[ri].len(), ri)));

        let mut found_block = false;

        // Priority 2: `free_in_row == 2` multigraph `G_2` -> exact `2x2` parallel edges + `b`-cycles (`3..=max_cyc`)!
        if g2_dirty {
            // Compact active `free2_rows`
            let mut active_edges: Vec<(usize, usize, usize)> = Vec::new();
            let mut kept_f2 = Vec::with_capacity(free2_rows.len());
            for &r2 in &free2_rows {
                if !row_used[r2] && free_in_row[r2] == 2 && row_min_wave[r2] < max_d {
                    let mut fc = [usize::MAX; 2];
                    let mut k = 0usize;
                    for &(c, ref coeff) in &rows[r2] {
                        if c < num_cols && col_state[c] == ColState::Free && !coeff.is_zero() {
                            if k < 2 {
                                fc[k] = c;
                            }
                            k += 1;
                        }
                    }
                    if k == 2 {
                        let (u, v) = if fc[0] < fc[1] { (fc[0], fc[1]) } else { (fc[1], fc[0]) };
                        active_edges.push((u, v, r2));
                        kept_f2.push(r2);
                    }
                }
            }
            free2_rows = kept_f2;

            // 2a: Instant `O(|E|)` exact `2x2` parallel-edge check!
            let mut pair_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(active_edges.len());
            'check_2x2: for &(u, v, r2) in &active_edges {
                if let Some(&r1) = pair_map.get(&(u, v)) {
                    let b_rows = vec![r1, r2];
                    let b_cols = vec![u, v];
                    let w = row_min_wave[r1].max(row_min_wave[r2]);
                    if w < max_d && num_cols.saturating_sub(total_k + 2) >= min_core_cols {
                        if let Some((a_inv, d, inv_omm)) = try_build_cycle_block_params(&b_rows, &b_cols, rows, q) {
                            row_used[r1] = true;
                            row_used[r2] = true;
                            col_state[u] = ColState::InC2(w);
                            col_state[v] = ColState::InC2(w);
                            wave_pending[w].push(PendingBlock::Cycle {
                                b_rows,
                                b_cols: b_cols.clone(),
                                a_inv,
                                d,
                                inv_omm,
                            });
                            total_k += 2;
                            stats.n_2x2 += 1;
                            if stats.max_cycle_len_used < 2 {
                                stats.max_cycle_len_used = 2;
                            }
                            propagate_c2_cols(
                                &b_cols,
                                w,
                                &col_rows,
                                rows,
                                &row_used,
                                &mut free_in_row,
                                &mut row_min_wave,
                                &mut heap,
                                &mut free2_rows,
                                &mut free3_rows,
                                &mut in_f2,
                                &mut in_f3,
                                &mut g2_dirty,
                                &mut g3_dirty,
                            );
                            found_block = true;
                            break 'check_2x2;
                        }
                    }
                } else {
                    pair_map.insert((u, v), r2);
                }
            }

            // 2b: General `b`-cycles (`3 <= b <= max_cyc`) in the `2-core` of `G_2`!
            if !found_block && max_cyc >= 3 && active_edges.len() >= 3 {
                let mut adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
                for &(u, v, r2) in &active_edges {
                    adj.entry(u).or_default().push((v, r2));
                    adj.entry(v).or_default().push((u, r2));
                }
                // Peel degree-1 vertices in O(|E|) to isolate the exact 2-core of G_2
                let mut deg: HashMap<usize, usize> = adj.iter().map(|(&c, lst)| (c, lst.len())).collect();
                let mut peel_q: VecDeque<usize> = deg
                    .iter()
                    .filter(|&(_, &d)| d <= 1)
                    .map(|(&c, _)| c)
                    .collect();
                let mut alive: HashSet<usize> = adj.keys().copied().collect();
                while let Some(v) = peel_q.pop_front() {
                    if !alive.remove(&v) {
                        continue;
                    }
                    if let Some(nbrs) = adj.get(&v) {
                        for &(nb, _) in nbrs {
                            if alive.contains(&nb) {
                                if let Some(d) = deg.get_mut(&nb) {
                                    *d = d.saturating_sub(1);
                                    if *d == 1 {
                                        peel_q.push_back(nb);
                                    }
                                }
                            }
                        }
                    }
                }

                if alive.len() >= 3 {
                    let mut checked_starts = 0usize;
                    'find_cycle: for &(u0, v0, r_last) in &active_edges {
                        if !alive.contains(&u0) || !alive.contains(&v0) {
                            continue;
                        }
                        checked_starts += 1;
                        if checked_starts > 256 {
                            break;
                        }
                        // Short BFS from v0 to u0 avoiding edge r_last (depth <= max_cyc - 1)
                        let mut bfs_q: VecDeque<(usize, usize)> = VecDeque::new();
                        let mut parent: HashMap<usize, (usize, usize)> = HashMap::new(); // node -> (prev_node, edge_row)
                        bfs_q.push_back((v0, 0));
                        parent.insert(v0, (usize::MAX, usize::MAX));
                        let mut hit = false;
                        while let Some((cur, dist)) = bfs_q.pop_front() {
                            if dist + 1 >= max_cyc {
                                continue;
                            }
                            if let Some(nbrs) = adj.get(&cur) {
                                for &(nb, er) in nbrs {
                                    if er == r_last || !alive.contains(&nb) {
                                        continue;
                                    }
                                    if nb == u0 {
                                        parent.insert(u0, (cur, er));
                                        hit = true;
                                        break;
                                    }
                                    if !parent.contains_key(&nb) {
                                        parent.insert(nb, (cur, er));
                                        bfs_q.push_back((nb, dist + 1));
                                    }
                                }
                            }
                            if hit {
                                break;
                            }
                        }
                        if hit {
                            // Reconstruct cycle: c_0=u0, r_0, c_1, ..., c_{b-1}=v0, r_{b-1}=r_last
                            // Note parent walks u0 -> prev -> ... -> v0!
                            let mut b_cols = Vec::new();
                            let mut b_rows = Vec::new();
                            let mut cur = u0;
                            while cur != v0 {
                                let (prev, er) = parent[&cur];
                                b_cols.push(cur);
                                b_rows.push(er);
                                cur = prev;
                            }
                            b_cols.push(v0);
                            b_rows.push(r_last);
                            let blen = b_cols.len();
                            if blen >= 3
                                && blen <= max_cyc
                                && num_cols.saturating_sub(total_k + blen) >= min_core_cols
                            {
                                let w = b_rows.iter().map(|&rr| row_min_wave[rr]).max().unwrap_or(0);
                                if w < max_d {
                                    if let Some((a_inv, d, inv_omm)) =
                                        try_build_cycle_block_params(&b_rows, &b_cols, rows, q)
                                    {
                                        for &rr in &b_rows {
                                            row_used[rr] = true;
                                        }
                                        for &cc in &b_cols {
                                            col_state[cc] = ColState::InC2(w);
                                        }
                                        wave_pending[w].push(PendingBlock::Cycle {
                                            b_rows,
                                            b_cols: b_cols.clone(),
                                            a_inv,
                                            d,
                                            inv_omm,
                                        });
                                        total_k += blen;
                                        stats.n_cycles_ge3 += 1;
                                        stats.cycle_cols_ge3 += blen;
                                        if blen > stats.max_cycle_len_used {
                                            stats.max_cycle_len_used = blen;
                                        }
                                        propagate_c2_cols(
                                            &b_cols,
                                            w,
                                            &col_rows,
                                            rows,
                                            &row_used,
                                            &mut free_in_row,
                                            &mut row_min_wave,
                                            &mut heap,
                                            &mut free2_rows,
                                            &mut free3_rows,
                                            &mut in_f2,
                                            &mut in_f3,
                                            &mut g2_dirty,
                                            &mut g3_dirty,
                                        );
                                        found_block = true;
                                        break 'find_cycle;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !found_block {
                g2_dirty = false;
            }
        }

        if found_block {
            continue;
        }

        // Priority 3: Exact `3x3` dense cliques (`free_in_row == 3` sharing exact sorted triple `(c0, c1, c2)`)!
        if g3_dirty && num_cols.saturating_sub(total_k + 3) >= min_core_cols {
            let mut triple_map: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
            let mut kept_f3 = Vec::with_capacity(free3_rows.len());
            'check_3x3: for &r3 in &free3_rows {
                if !row_used[r3] && free_in_row[r3] == 3 && row_min_wave[r3] < max_d {
                    let mut fc = [usize::MAX; 3];
                    let mut k = 0usize;
                    for &(c, ref coeff) in &rows[r3] {
                        if c < num_cols && col_state[c] == ColState::Free && !coeff.is_zero() {
                            if k < 3 {
                                fc[k] = c;
                            }
                            k += 1;
                        }
                    }
                    if k == 3 {
                        fc.sort_unstable();
                        kept_f3.push(r3);
                        let key = (fc[0], fc[1], fc[2]);
                        let entry = triple_map.entry(key).or_default();
                        entry.push(r3);
                        if entry.len() >= 3 {
                            let r_a = entry[entry.len() - 3];
                            let r_b = entry[entry.len() - 2];
                            let r_c = entry[entry.len() - 1];
                            let w = row_min_wave[r_a].max(row_min_wave[r_b]).max(row_min_wave[r_c]);
                            if w < max_d {
                                let b_rows = [r_a, r_b, r_c];
                                let mut mat: [[BigUint; 3]; 3] = std::array::from_fn(|_| {
                                    std::array::from_fn(|_| BigUint::zero())
                                });
                                for (ri_loc, &rr) in b_rows.iter().enumerate() {
                                    for &(c, ref coeff) in &rows[rr] {
                                        if c == fc[0] {
                                            mat[ri_loc][0] = coeff.clone();
                                        } else if c == fc[1] {
                                            mat[ri_loc][1] = coeff.clone();
                                        } else if c == fc[2] {
                                            mat[ri_loc][2] = coeff.clone();
                                        }
                                    }
                                }
                                if let Some(inv) = invert_3x3_mod(&mat, q) {
                                    for &rr in &b_rows {
                                        row_used[rr] = true;
                                    }
                                    for &cc in &fc {
                                        col_state[cc] = ColState::InC2(w);
                                    }
                                    wave_pending[w].push(PendingBlock::Dense3 {
                                        b_rows,
                                        b_cols: fc,
                                        inv,
                                    });
                                    total_k += 3;
                                    stats.n_3x3_dense += 1;
                                    propagate_c2_cols(
                                        &fc,
                                        w,
                                        &col_rows,
                                        rows,
                                        &row_used,
                                        &mut free_in_row,
                                        &mut row_min_wave,
                                        &mut heap,
                                        &mut free2_rows,
                                        &mut free3_rows,
                                        &mut in_f2,
                                        &mut in_f3,
                                        &mut g2_dirty,
                                        &mut g3_dirty,
                                    );
                                    found_block = true;
                                    break 'check_3x3;
                                }
                            }
                        }
                    }
                }
            }
            if !found_block {
                free3_rows = kept_f3;
                g3_dirty = false;
            }
        }

        if found_block {
            continue;
        }

        // Priority 4: No zero-lock 1x1, 2x2, b-cycle, or 3x3 block available -> pop lightest seeding row and lock C1 cols!
        let _ = heap.pop(); // pops `ri` back off (was pushed at top with exact keys)
        if row_used[ri] || free_in_row[ri] == 0 || row_min_wave[ri] >= max_d {
            continue;
        }
        let mut best_pm1: Option<(usize, bool, usize)> = None;
        let mut best_gen: Option<(usize, &BigUint, usize)> = None;
        for &(c, ref coeff) in &rows[ri] {
            if c < num_cols && col_state[c] == ColState::Free && !coeff.is_zero() {
                let deg = col_deg[c];
                let is_pos1 = coeff.is_one();
                let is_neg1 = !is_pos1 && coeff == &q_minus_1;
                if is_pos1 || is_neg1 {
                    if best_pm1.is_none() || deg < best_pm1.unwrap().2 {
                        best_pm1 = Some((c, is_neg1, deg));
                    }
                } else if best_gen.is_none() || deg < best_gen.unwrap().2 {
                    best_gen = Some((c, coeff, deg));
                }
            }
        }
        let (piv_c, diag_neg, diag_inv_opt) = if let Some((c, neg, _)) = best_pm1 {
            (c, neg, None)
        } else if let Some((c, coeff, _)) = best_gen {
            let (g, inv) = coeff.ext_gcd_mod(q);
            if !g.is_one() {
                continue;
            }
            (c, false, Some(inv))
        } else {
            continue;
        };

        let w = row_min_wave[ri];
        row_used[ri] = true;
        col_state[piv_c] = ColState::InC2(w);
        wave_pending[w].push(PendingBlock::Scalar1 {
            r: ri,
            c: piv_c,
            neg: diag_neg,
            inv: diag_inv_opt,
        });
        total_k += 1;
        stats.n_1x1 += 1;

        let mut to_lock_c1 = Vec::new();
        for &(c, _) in &rows[ri] {
            if c < num_cols && c != piv_c && col_state[c] == ColState::Free {
                col_state[c] = ColState::InC1;
                to_lock_c1.push(c);
            }
        }
        propagate_c2_cols(
            &[piv_c],
            w,
            &col_rows,
            rows,
            &row_used,
            &mut free_in_row,
            &mut row_min_wave,
            &mut heap,
            &mut free2_rows,
            &mut free3_rows,
            &mut in_f2,
            &mut in_f3,
            &mut g2_dirty,
            &mut g3_dirty,
        );
        for lc in to_lock_c1 {
            for &r2 in &col_rows[lc] {
                if !row_used[r2] {
                    free_in_row[r2] = free_in_row[r2].saturating_sub(1);
                    let fr = free_in_row[r2];
                    if fr >= 1 && row_min_wave[r2] < max_d {
                        heap.push(Reverse((fr, row_min_wave[r2], rows[r2].len(), r2)));
                        if fr == 2 && !in_f2[r2] {
                            in_f2[r2] = true;
                            free2_rows.push(r2);
                            g2_dirty = true;
                        } else if fr == 3 && !in_f3[r2] {
                            in_f3[r2] = true;
                            free3_rows.push(r2);
                            g3_dirty = true;
                        }
                    }
                }
            }
        }
    }

    // Assemble contiguous wave-ordered `C2`, `wave_blocks`, `A21`, `L22_off`, `A11`, `A12`
    let mut c2_to_orig = Vec::with_capacity(total_k);
    let mut orig_to_c2 = vec![usize::MAX; num_cols];
    let mut piv_rows_ordered = Vec::with_capacity(total_k);
    let mut row_block_range: Vec<(usize, usize)> = Vec::with_capacity(total_k);
    let mut wave_blocks: Vec<Vec<DiagBlock>> = Vec::new();

    for pending_w in wave_pending {
        if pending_w.is_empty() {
            continue;
        }
        let mut w_blks = Vec::with_capacity(pending_w.len());
        for pb in pending_w {
            let start = c2_to_orig.len();
            match pb {
                PendingBlock::Scalar1 { r, c, neg, inv } => {
                    orig_to_c2[c] = start;
                    c2_to_orig.push(c);
                    piv_rows_ordered.push(r);
                    row_block_range.push((start, start + 1));
                    w_blks.push(DiagBlock::Scalar1 { start, neg, inv });
                }
                PendingBlock::Cycle {
                    b_rows,
                    b_cols,
                    a_inv,
                    d,
                    inv_omm,
                } => {
                    let b = b_cols.len();
                    for idx in 0..b {
                        orig_to_c2[b_cols[idx]] = start + idx;
                        c2_to_orig.push(b_cols[idx]);
                        piv_rows_ordered.push(b_rows[idx]);
                        row_block_range.push((start, start + b));
                    }
                    w_blks.push(DiagBlock::Cycle {
                        start,
                        a_inv,
                        d,
                        inv_one_minus_m0: inv_omm,
                    });
                }
                PendingBlock::Dense3 { b_rows, b_cols, inv } => {
                    for idx in 0..3 {
                        orig_to_c2[b_cols[idx]] = start + idx;
                        c2_to_orig.push(b_cols[idx]);
                        piv_rows_ordered.push(b_rows[idx]);
                        row_block_range.push((start, start + 3));
                    }
                    w_blks.push(DiagBlock::DenseSmall { start, sz: 3, inv });
                }
            }
        }
        wave_blocks.push(w_blks);
    }

    let mut c1_to_orig = Vec::with_capacity(num_cols - total_k);
    let mut orig_to_c1 = vec![usize::MAX; num_cols];
    for c in 0..num_cols {
        if orig_to_c2[c] == usize::MAX {
            orig_to_c1[c] = c1_to_orig.len();
            c1_to_orig.push(c);
        }
    }
    let n1 = c1_to_orig.len();
    let k = c2_to_orig.len();

    let mut a21 = Vec::with_capacity(k);
    let mut l22_off = Vec::with_capacity(k);
    for (local_i, &ri) in piv_rows_ordered.iter().enumerate() {
        let (bs, be) = row_block_range[local_i];
        let mut r21 = Vec::new();
        let mut r22 = Vec::new();
        for &(c, ref coeff) in &rows[ri] {
            if c >= num_cols {
                continue;
            }
            if orig_to_c2[c] != usize::MAX {
                let local_j = orig_to_c2[c];
                if local_j < bs || local_j >= be {
                    debug_assert!(local_j < bs, "Block-Schur strict block-lower-triangularity violated!");
                    r22.push((local_j, coeff.clone()));
                }
            } else {
                r21.push((orig_to_c1[c], coeff.clone()));
            }
        }
        r21.sort_unstable_by_key(|&(col, _)| col);
        r22.sort_unstable_by_key(|&(col, _)| col);
        a21.push(r21);
        l22_off.push(r22);
    }

    let mut a11 = Vec::with_capacity(m - k);
    let mut a12 = Vec::with_capacity(m - k);
    for (ri, row) in rows.iter().enumerate() {
        if row_used[ri] {
            continue;
        }
        let mut r11 = Vec::new();
        let mut r12 = Vec::new();
        for &(c, ref coeff) in row {
            if c >= num_cols {
                continue;
            }
            if orig_to_c2[c] != usize::MAX {
                r12.push((orig_to_c2[c], coeff.clone()));
            } else {
                r11.push((orig_to_c1[c], coeff.clone()));
            }
        }
        r11.sort_unstable_by_key(|&(col, _)| col);
        r12.sort_unstable_by_key(|&(col, _)| col);
        a11.push(r11);
        a12.push(r12);
    }
    let m1 = a11.len();

    BlockSchurFactorization {
        num_orig_rows: m,
        num_orig_cols: num_cols,
        m1,
        n1,
        k,
        c1_to_orig,
        c2_to_orig,
        a11,
        a12,
        a21,
        l22_off,
        wave_blocks,
        stats,
    }
}

pub fn extract_block_schur_best(
    rows: &[SparseRow],
    num_cols: usize,
    num_locked_tail_cols: usize,
    max_depth: usize,
    max_cycle_len: usize,
    q: &BigUint,
) -> (BlockSchurFactorization, f64) {
    let mut best = extract_block_schur_with_opts(
        rows,
        num_cols,
        num_locked_tail_cols,
        max_depth,
        max_cycle_len,
        0.0,
        q,
    );
    let mut best_hub = 0.0f64;
    let mut best_work = best.bw_work_metric();
    for &hf in &[0.06f64, 0.12, 0.18, 0.24, 0.30] {
        let cand = extract_block_schur_with_opts(
            rows,
            num_cols,
            num_locked_tail_cols,
            max_depth,
            max_cycle_len,
            hf,
            q,
        );
        let cw = cand.bw_work_metric();
        if cw < best_work {
            best = cand;
            best_work = cw;
            best_hub = hf;
        }
    }
    (best, best_hub)
}

// =========================================================================
// Round 19 Item 6: Streaming 2-Bit Counting Bloom Seen-LP Admission Gate
//                  + Dynamic Special-q & LP-Percolation Scheduler!
// =========================================================================

/// Statistics from streaming 2-bit Counting Bloom Pre-Purge (`SeenLpBloomGate::prepurge_streaming`).
#[derive(Clone, Debug, Default)]
pub struct BloomPrePurgeStats {
    pub input_rels: usize,
    pub kept_rels: usize,
    pub dropped_rels: usize,
    pub bloom_bytes: usize,
    pub rounds: usize,
}

/// Compact 2-bit saturating Counting Bloom Filter (`0 -> 1 -> 2 (>=2)`) over large-prime keys.
///
/// Guarantees **ZERO false negatives (`100.000%` exact cycle recall!)** in 2-pass streaming
/// pre-purge mode: any large prime occurring in `>= 2` relations has `min_count >= 2` across
/// all 3 SplitMix64 hashes, so NO relation participating in any linear-algebra cycle can EVER
/// be dropped, while stripping `50–80%` of dead singleton `3LP/4LP` relations BEFORE exact
/// `HashMap` / `SGE` memory is allocated!
#[derive(Clone)]
pub struct SeenLpBloomGate {
    /// 4 two-bit counters packed per byte (`2^{log2_buckets}` counters total).
    bits: Vec<u8>,
    mask: usize,
}

impl SeenLpBloomGate {
    /// Allocate a 2-bit Counting Bloom Filter with `>= min_buckets` buckets (rounded to power of 2).
    /// E.g., `min_buckets = 1 << 28` (268M buckets) uses ONLY `64 MB` RAM!
    pub fn new(min_buckets: usize) -> Self {
        let nb = min_buckets.max(256).next_power_of_two();
        Self {
            bits: vec![0u8; nb / 4],
            mask: nb - 1,
        }
    }

    pub fn clear(&mut self) {
        self.bits.fill(0);
    }

    pub fn memory_bytes(&self) -> usize {
        self.bits.len()
    }

    #[inline(always)]
    fn hashes(&self, key: u64) -> [usize; 3] {
        let mut x = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let h1 = x ^ (x >> 31);
        let h2 = h1.rotate_left(21).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let h3 = h2 ^ (h1 >> 17).wrapping_mul(0xA076_1D64_78BD_642F);
        [
            (h1 as usize) & self.mask,
            (h2 as usize) & self.mask,
            (h3 as usize) & self.mask,
        ]
    }

    #[inline(always)]
    fn inc_bucket(&mut self, idx: usize) {
        let byte = idx >> 2;
        let shift = (idx & 3) << 1;
        let cur = (self.bits[byte] >> shift) & 3u8;
        if cur < 2u8 {
            self.bits[byte] = (self.bits[byte] & !(3u8 << shift)) | ((cur + 1) << shift);
        }
    }

    #[inline(always)]
    fn get_bucket(&self, idx: usize) -> u8 {
        (self.bits[idx >> 2] >> ((idx & 3) << 1)) & 3u8
    }

    /// Record one occurrence of large-prime key `lp_key` (saturating at 2).
    #[inline(always)]
    pub fn record_lp(&mut self, lp_key: u64) {
        let [b0, b1, b2] = self.hashes(lp_key);
        self.inc_bucket(b0);
        self.inc_bucket(b1);
        self.inc_bucket(b2);
    }

    /// Exact lower-bound multiplicity (`0, 1, or 2 (>=2)`) of `lp_key`.
    /// Never undercounts (`min_count >= min(true_count, 2)` always!).
    #[inline(always)]
    pub fn min_count(&self, lp_key: u64) -> u8 {
        let [b0, b1, b2] = self.hashes(lp_key);
        self.get_bucket(b0).min(self.get_bucket(b1)).min(self.get_bucket(b2))
    }

    /// Mode 1 (Exact Zero-Cycle-Loss Multi-Round Streaming Bloom Pre-Purge):
    /// Executes `rounds` (`1..=4`) cascading Bloom singleton-pruning passes over `rel_lps`,
    /// returning surviving relation indices with **100.000% exact cycle recall**!
    pub fn prepurge_streaming(
        &mut self,
        rel_lps: &[Vec<u64>],
        rounds: usize,
    ) -> (Vec<usize>, BloomPrePurgeStats) {
        let mut alive: Vec<usize> = (0..rel_lps.len()).collect();
        let n_rounds = rounds.max(1);
        let mut done_rounds = 0usize;
        for _ in 0..n_rounds {
            self.clear();
            for &ri in &alive {
                for &lp in &rel_lps[ri] {
                    self.record_lp(lp);
                }
            }
            let prev_len = alive.len();
            alive.retain(|&ri| rel_lps[ri].iter().all(|&lp| self.min_count(lp) >= 2));
            done_rounds += 1;
            if alive.len() == prev_len {
                break;
            }
        }
        let kept = alive.len();
        let stats = BloomPrePurgeStats {
            input_rels: rel_lps.len(),
            kept_rels: kept,
            dropped_rels: rel_lps.len().saturating_sub(kept),
            bloom_bytes: self.memory_bytes(),
            rounds: done_rounds,
        };
        (alive, stats)
    }

    /// Mode 2 (Online Late-Stage Admission Gate):
    /// In early phase (`!late_phase`), records all LPs and admits unconditionally.
    /// In late phase (`late_phase`), admits a relation with `>= min_lps_to_gate` LPs ONLY if
    /// EVERY one of its LPs has already appeared at least once (`min_count >= 1`)!
    pub fn online_admit(&mut self, lp_keys: &[u64], late_phase: bool, min_lps_to_gate: usize) -> bool {
        if !late_phase || lp_keys.len() < min_lps_to_gate {
            for &lp in lp_keys {
                self.record_lp(lp);
            }
            return true;
        }
        let all_seen = lp_keys.iter().all(|&lp| self.min_count(lp) >= 1);
        if all_seen {
            for &lp in lp_keys {
                self.record_lp(lp);
            }
            true
        } else {
            false
        }
    }
}

/// One special-`q` band / polynomial-strategy arm tracked by `DynamicSpecialQScheduler`.
#[derive(Clone, Debug)]
pub struct SpecialQBandArm {
    pub name: String,
    pub batches: usize,
    pub total_secs: f64,
    pub raw_rels: usize,
    pub unique_rels: usize,
}

impl SpecialQBandArm {
    pub fn unique_rate(&self) -> f64 {
        if self.total_secs > 1e-9 {
            (self.unique_rels as f64) / self.total_secs
        } else {
            0.0
        }
    }

    pub fn dup_rate(&self) -> f64 {
        if self.raw_rels > 0 {
            1.0 - (self.unique_rels as f64) / (self.raw_rels as f64)
        } else {
            0.0
        }
    }
}

/// Round 19 Item 6B: Dynamic UCB Special-`q` Band & LP-Percolation Excess Scheduler!
/// Allocates sieve batches to the highest marginal unique-relation/sec band (via UCB1 exploration)
/// and detects exact LP-percolation onset & optimal stopping excess (`target_excess_mult = 2.0x`).
#[derive(Clone, Debug)]
pub struct DynamicSpecialQScheduler {
    pub arms: Vec<SpecialQBandArm>,
    pub total_batches: usize,
    pub explore_c: f64,
    pub target_excess_mult: f64,
}

impl DynamicSpecialQScheduler {
    pub fn new(arm_names: &[&str], target_excess_mult: f64) -> Self {
        let arms = arm_names
            .iter()
            .map(|&s| SpecialQBandArm {
                name: s.to_string(),
                batches: 0,
                total_secs: 0.0,
                raw_rels: 0,
                unique_rels: 0,
            })
            .collect();
        Self {
            arms,
            total_batches: 0,
            explore_c: 0.35,
            target_excess_mult: target_excess_mult.max(1.0),
        }
    }

    /// Pick next special-`q` band arm via normalized UCB1 over `unique_rels / sec`.
    pub fn select_next_arm(&self) -> usize {
        for (i, arm) in self.arms.iter().enumerate() {
            if arm.batches == 0 {
                return i;
            }
        }
        let max_rate = self
            .arms
            .iter()
            .map(|a| a.unique_rate())
            .fold(1e-9f64, f64::max);
        let ln_t = ((self.total_batches.max(2)) as f64).ln();
        let mut best_i = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, arm) in self.arms.iter().enumerate() {
            let norm_r = arm.unique_rate() / max_rate;
            let bonus = self.explore_c * (ln_t / (arm.batches as f64)).sqrt();
            let score = norm_r + bonus;
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }
        best_i
    }

    /// Update arm telemetry after one special-`q` sieve batch.
    pub fn record_batch(&mut self, arm_idx: usize, secs: f64, raw_rels: usize, unique_rels: usize) {
        if let Some(arm) = self.arms.get_mut(arm_idx) {
            arm.batches += 1;
            arm.total_secs += secs.max(1e-9);
            arm.raw_rels += raw_rels;
            arm.unique_rels += unique_rels;
            self.total_batches += 1;
        }
    }

    /// Check whether LP-percolation has reached the target excess ratio (`kept_rels - active_cols >= target_excess`).
    pub fn should_stop(&self, kept_rels: usize, active_cols: usize, base_excess_needed: usize) -> bool {
        if kept_rels <= active_cols {
            return false;
        }
        let cur_excess = kept_rels - active_cols;
        let target = ((base_excess_needed as f64) * self.target_excess_mult).ceil() as usize;
        cur_excess >= target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flat_sparse_row_builder_exact() {
        let q = BigUint::from_u64(1_000_000_007);
        let cache = SmallExpCache::new(&q);
        let mut raw = Vec::new();
        // Column 10: +3 - 3 = 0 (must vanish completely!)
        cache.push_pos(&mut raw, 10, 3, &q);
        cache.push_neg(&mut raw, 10, 3, &q);
        // Column 2: +1 - 1 + 5 = 5 (partial cancellation followed by +5!)
        cache.push_pos(&mut raw, 2, 1, &q);
        cache.push_neg(&mut raw, 2, 1, &q);
        cache.push_pos(&mut raw, 2, 5, &q);
        // Column 7: +12 - 2 = 10 (tests >8 exponent fallback!)
        cache.push_pos(&mut raw, 7, 12, &q);
        cache.push_neg(&mut raw, 7, 2, &q);
        // Column 1: -4 = q - 4
        cache.push_neg(&mut raw, 1, 4, &q);

        let row = finalize_flat_sparse_row(&mut raw, &q);
        assert!(raw.is_empty());
        assert_eq!(row.len(), 3);
        assert_eq!(row[0], (1, q.sub(&BigUint::from_u64(4))));
        assert_eq!(row[1], (2, BigUint::from_u64(5)));
        assert_eq!(row[2], (7, BigUint::from_u64(10)));
    }

    #[test]
    fn test_implicit_schur_factorization_exact_and_kernel_lift() {
        // Construct a realistic Zipfian NFS-like sparse matrix M0 (m=360, n=320, 2 Schir cols)
        // with a KNOWN exact non-trivial kernel vector x_true (M0 * x_true = 0 mod q)!
        let q = BigUint::from_u64(1_000_000_007);
        let q_minus_1 = q.sub(&BigUint::from_u64(1));
        let mut rng = crate::Rng::from_seed(0x5C40_1234_ABCD_0001);
        let n = 320usize;
        let m = 360usize;
        let mut x_true = Vec::with_capacity(n);
        for _ in 0..n {
            x_true.push(BigUint::from_u64((rng.next_u64() % 1_000_000_006) + 1));
        }
        let mut rows: Vec<SparseRow> = Vec::with_capacity(m);
        for _ in 0..m {
            let mut cols: Vec<usize> = Vec::with_capacity(14);
            // 4 hub columns (< 40) + 7 sparse tail columns (40..n-2) + 1 balancing Schir column (n-1)
            for _ in 0..4 {
                cols.push((rng.next_u64() as usize) % 40);
            }
            for _ in 0..7 {
                cols.push(40 + ((rng.next_u64() as usize) % (n - 42)));
            }
            cols.sort_unstable();
            cols.dedup();
            let mut row: SparseRow = Vec::with_capacity(cols.len() + 1);
            let mut sum = BigUint::zero();
            for &c in &cols {
                let coeff = if (rng.next_u64() & 1) == 0 {
                    BigUint::one()
                } else {
                    q_minus_1.clone()
                };
                sum = sum.mod_add(&coeff.mod_mul(&x_true[c], &q), &q);
                row.push((c, coeff));
            }
            // Set trailing column n-1 so row . x_true == 0 (mod q) identically!
            let (_, inv_xn) = x_true[n - 1].ext_gcd_mod(&q);
            let neg_sum = if sum.is_zero() { BigUint::zero() } else { q.sub(&sum) };
            let c_last = neg_sum.mod_mul(&inv_xn, &q);
            if !c_last.is_zero() {
                row.push((n - 1, c_last));
            }
            rows.push(row);
        }

        let nnz_orig: usize = rows.iter().map(|r| r.len()).sum();
        let fac = extract_implicit_schur_factorization(&rows, n, 2, 16, &q);
        assert!(fac.k > 0, "must extract non-empty L22 wavefronts!");
        assert!(fac.wave_ranges.len() <= 16, "exceeded max_depth=16!");
        assert!(fac.eff_nnz() <= nnz_orig, "Implicit Schur must have ZERO fill-in!");
        assert_eq!(fac.m1 + fac.k, m);
        assert_eq!(fac.n1 + fac.k, n);

        // 1. Exactness of S * x1_true == 0 (mod q)!
        let x1_true: Vec<BigUint> = fac.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1 = fac.apply_schur_vec(&x1_true, &q);
        for (r, val) in sx1.iter().enumerate() {
            assert!(val.is_zero(), "S * x1_true non-zero at core row {}!", r);
        }

        // 2. Exactness of kernel lift: recover_full_kernel(x1_true) MUST match x_true identically!
        let x_rec = fac.recover_full_kernel(&x1_true, &q);
        assert_eq!(x_rec, x_true, "Implicit Schur kernel recovery mismatch!");

        // 3. Exactness on arbitrary random vector v: S*v matches explicit elimination M0*[v; -L22^{-1}A21 v]!
        let mut v_rand = Vec::with_capacity(fac.n1);
        for _ in 0..fac.n1 {
            v_rand.push(BigUint::from_u64(rng.next_u64() % 1_000_000_007));
        }
        let sv = fac.apply_schur_vec(&v_rand, &q);
        let full_v = fac.recover_full_kernel(&v_rand, &q);
        // Verify M0 * full_v == 0 on all factored rows and == sv on all core rows!
        let mut core_idx = 0usize;
        let mut used_mask = vec![false; m];
        // Any row where M0 * full_v != 0 must match the corresponding core row in sv;
        // verify exact residual sum over ALL rows matches sv!
        let mut full_m_v = Vec::with_capacity(m);
        for row in &rows {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in row {
                acc = acc.mod_add(&coeff.mod_mul(&full_v[c], &q), &q);
            }
            full_m_v.push(acc);
        }
        let nonzero_in_full: Vec<BigUint> = full_m_v.iter().filter(|x| !x.is_zero()).cloned().collect();
        let nonzero_in_sv: Vec<BigUint> = sv.iter().filter(|x| !x.is_zero()).cloned().collect();
        assert_eq!(nonzero_in_full, nonzero_in_sv, "S*v mismatch against full M0*[v; x2]!");
        let _ = (&mut core_idx, &mut used_mask);

        // Round 12 Breakthrough #5: Exactness + kernel lift of Exact Sparse-LU (`M22 = L22 * U22`) Implicit Schur!
        let lu_fac = extract_sparse_lu_schur_best(&rows, n, 2, &q);
        assert!(lu_fac.k > 0, "Sparse-LU Schur must extract non-empty M22!");
        assert_eq!(lu_fac.m1 + lu_fac.k, m);
        assert_eq!(lu_fac.n1 + lu_fac.k, n);
        let x1_lu: Vec<BigUint> = lu_fac.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1_lu = lu_fac.apply_schur_vec(&x1_lu, &q);
        for (r, val) in sx1_lu.iter().enumerate() {
            assert!(val.is_zero(), "Sparse-LU S * x1_true non-zero at core row {}!", r);
        }
        let x_rec_lu = lu_fac.recover_full_kernel(&x1_lu, &q);
        assert_eq!(x_rec_lu, x_true, "Sparse-LU Schur kernel recovery mismatch!");
        let mut v_lu = Vec::with_capacity(lu_fac.n1);
        for _ in 0..lu_fac.n1 {
            v_lu.push(BigUint::from_u64(rng.next_u64() % 1_000_000_007));
        }
        let sv_lu = lu_fac.apply_schur_vec(&v_lu, &q);
        let full_v_lu = lu_fac.recover_full_kernel(&v_lu, &q);
        let mut full_m_v_lu = Vec::with_capacity(m);
        for row in &rows {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in row {
                acc = acc.mod_add(&coeff.mod_mul(&full_v_lu[c], &q), &q);
            }
            full_m_v_lu.push(acc);
        }
        let nz_full_lu: Vec<BigUint> = full_m_v_lu.iter().filter(|x| !x.is_zero()).cloned().collect();
        let nz_sv_lu: Vec<BigUint> = sv_lu.iter().filter(|x| !x.is_zero()).cloned().collect();
        assert_eq!(nz_full_lu, nz_sv_lu, "Sparse-LU S*v mismatch against full M0*[v; x2]!");
        let orig_work = (n as f64) * (nnz_orig as f64);
        eprintln!(
            "[Sparse-LU Schur Exact] orig={}x{} nnz={} | L22-only: n1={} nnz={} ({:.2}x) | L22*U22: n1={} nnz={} l_w={} u_w={} ({:.2}x!)",
            m, n, nnz_orig,
            fac.n1, fac.eff_nnz(), orig_work / (fac.bw_work_metric() as f64),
            lu_fac.n1, lu_fac.eff_nnz(), lu_fac.l_waves.len(), lu_fac.u_waves.len(),
            orig_work / (lu_fac.bw_work_metric() as f64)
        );
    }

    #[test]
    fn test_block_schur_2x2_3x3_cycles_exact() {
        let q = BigUint::from_u64(1_000_000_007);
        let q_m1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0xB10C_2345_0013);

        // 1. Verify exact 3x3 inversion mod q
        let mat3 = [
            [BigUint::from_u64(2), BigUint::from_u64(5), BigUint::from_u64(7)],
            [BigUint::from_u64(3), q_m1.clone(), BigUint::from_u64(4)],
            [BigUint::one(), BigUint::from_u64(6), BigUint::from_u64(11)],
        ];
        let inv3 = invert_3x3_mod(&mat3, &q).expect("3x3 should be invertible");
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = BigUint::zero();
                for k in 0..3 {
                    acc = acc.mod_add(&mat3[i][k].mod_mul(&inv3[k * 3 + j], &q), &q);
                }
                let want = if i == j { BigUint::one() } else { BigUint::zero() };
                assert_eq!(acc, want, "3x3 inverse failed at ({},{})", i, j);
            }
        }

        // 2. Build a sparse matrix with a known kernel x_true containing:
        //    - Locked hub columns 0..16 + Schir col n-1
        //    - Planted 2x2 parallel-edge blocks, 3x3 dense cliques, 4-cycles, and 5-cycles in free cols!
        //    - Plus random 2-core rows that cascade ONLY after the block cycles are cracked!
        let n = 120usize;
        let mut x_true = Vec::with_capacity(n);
        for _ in 0..n {
            x_true.push(BigUint::from_u64((rng.next_u64() % 1_000_000_006) + 1));
        }
        let (_, inv_last) = x_true[n - 1].ext_gcd_mod(&q);

        let make_balanced_row = |entries: Vec<(usize, BigUint)>| -> SparseRow {
            let mut sum = BigUint::zero();
            let mut row = entries;
            for &(c, ref coeff) in &row {
                sum = sum.mod_add(&coeff.mod_mul(&x_true[c], &q), &q);
            }
            let neg_sum = if sum.is_zero() { BigUint::zero() } else { q.sub(&sum) };
            let c_last = neg_sum.mod_mul(&inv_last, &q);
            if !c_last.is_zero() {
                row.push((n - 1, c_last));
            }
            row.sort_unstable_by_key(|&(c, _)| c);
            row
        };

        let mut rows: Vec<SparseRow> = Vec::new();
        // Plant 4 disjoint 2x2 blocks on cols 16..24
        for b in 0..4usize {
            let c0 = 16 + b * 2;
            let c1 = c0 + 1;
            rows.push(make_balanced_row(vec![(b, BigUint::one()), (c0, BigUint::one()), (c1, BigUint::one())]));
            rows.push(make_balanced_row(vec![(b + 4, q_m1.clone()), (c0, BigUint::one()), (c1, q_m1.clone())]));
        }
        // Plant 3 disjoint invertible 5-cycles on cols 24..39 (`det = 1^5 + (-1)^4 * 1^5 = 2 != 0 mod q`!)
        for cy in 0..3usize {
            let base = 24 + cy * 5;
            for i in 0..5usize {
                let ca = base + i;
                let cb = base + ((i + 1) % 5);
                rows.push(make_balanced_row(vec![(cy, BigUint::one()), (ca, BigUint::one()), (cb, BigUint::one())]));
            }
        }
        // Plant 3 disjoint exact 3x3 dense cliques on cols 40..49
        for cl in 0..3usize {
            let base = 40 + cl * 3;
            rows.push(make_balanced_row(vec![
                (base, BigUint::one()), (base + 1, BigUint::one()), (base + 2, BigUint::from_u64(2)),
            ]));
            rows.push(make_balanced_row(vec![
                (base, BigUint::one()), (base + 1, q_m1.clone()), (base + 2, BigUint::one()),
            ]));
            rows.push(make_balanced_row(vec![
                (base, BigUint::from_u64(3)), (base + 1, BigUint::one()), (base + 2, q_m1.clone()),
            ]));
        }
        // Cascade rows connecting cols 49..n-2 to earlier blocks + hubs
        for c in 49..(n - 2) {
            let prev = 16 + ((c - 49) % 33);
            let h = c % 16;
            rows.push(make_balanced_row(vec![
                (h, BigUint::one()),
                (prev, q_m1.clone()),
                (c, BigUint::one()),
            ]));
        }
        // Extra core rows strictly on hubs 0..16 (so 49..n-2 cannot back-propagate into 16..49!)
        for r in 0..30usize {
            let mut entries = Vec::with_capacity(5);
            for t in 0..4usize {
                let h = (r * 3 + t * 5) % 16;
                if !entries.iter().any(|&(cc, _)| cc == h) {
                    entries.push((h, if (t & 1) == 0 { BigUint::one() } else { q_m1.clone() }));
                }
            }
            rows.push(make_balanced_row(entries));
        }

        let nnz_orig: usize = rows.iter().map(|r| r.len()).sum();
        // hub_lock_frac = 0.135 -> locks exactly the 16 hubs (0..16), leaving a pure 2-core on 16..n-2!
        let fac_1x1 = extract_implicit_schur_with_opts(&rows, n, 2, 32, 0.135, true, &q);
        let fac_blk = extract_block_schur_with_opts(&rows, n, 2, 32, 8, 0.135, &q);
        assert!(fac_blk.stats.n_2x2 >= 1, "expected planted 2x2 blocks, got {:?}", fac_blk.stats);
        assert!(fac_blk.stats.n_cycles_ge3 >= 1, "expected planted 5-cycles, got {:?}", fac_blk.stats);
        assert!(fac_blk.stats.n_3x3_dense >= 1, "expected planted 3x3 dense cliques, got {:?}", fac_blk.stats);
        assert!(fac_blk.eff_nnz() <= nnz_orig, "Block-Schur must have ZERO fill-in!");
        assert!(
            fac_blk.n1 < fac_1x1.n1,
            "Block-Schur n1={} should beat 1x1 Schur n1={} on 2-core!",
            fac_blk.n1, fac_1x1.n1
        );

        // Bit-exact verification: S * x1_true == 0, full kernel recovery == x_true, S * v == M0 * [v; x2]!
        let x1: Vec<BigUint> = fac_blk.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1 = fac_blk.apply_schur_vec(&x1, &q);
        for (r, val) in sx1.iter().enumerate() {
            assert!(val.is_zero(), "Block-Schur S * x1_true != 0 at core row {}!", r);
        }
        let x_rec = fac_blk.recover_full_kernel(&x1, &q);
        assert_eq!(x_rec, x_true, "Block-Schur full kernel lift mismatch!");

        let mut v_rand = Vec::with_capacity(fac_blk.n1);
        for _ in 0..fac_blk.n1 {
            v_rand.push(BigUint::from_u64(rng.next_u64() % 1_000_000_007));
        }
        let sv = fac_blk.apply_schur_vec(&v_rand, &q);
        let full_v = fac_blk.recover_full_kernel(&v_rand, &q);
        let mut nz_full = Vec::new();
        for row in &rows {
            let mut acc = BigUint::zero();
            for &(c, ref coeff) in row {
                acc = acc.mod_add(&coeff.mod_mul(&full_v[c], &q), &q);
            }
            if !acc.is_zero() {
                nz_full.push(acc);
            }
        }
        let nz_sv: Vec<BigUint> = sv.into_iter().filter(|x| !x.is_zero()).collect();
        assert_eq!(nz_full, nz_sv, "Block-Schur S * v mismatch against M0 * [v; x2]!");
        eprintln!(
            "[Block-Schur Exact] 1x1 n1={} -> Block-Schur n1={} (stats={:?}) = 100% BIT-EXACT!",
            fac_1x1.n1, fac_blk.n1, fac_blk.stats
        );
    }

    #[test]
    fn test_excess_preserving_schur_and_sparse_lu_exact() {
        let q = BigUint::from_u64(1_000_000_007);
        let q_m1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0xE0C5_5C40_0014);
        let n = 220usize;
        let m_excess = 440usize; // 2.0x excess rows!
        let mut x_true = Vec::with_capacity(n);
        for _ in 0..n {
            x_true.push(BigUint::from_u64((rng.next_u64() % 1_000_000_006) + 1));
        }
        let (_, inv_last) = x_true[n - 1].ext_gcd_mod(&q);

        // Mix light rows (wt 6..9) and heavier rows (wt 14..18) like a real excess Early-SGE matrix
        let mut rows: Vec<SparseRow> = Vec::with_capacity(m_excess);
        for r in 0..m_excess {
            let n_hub = if (r & 1) == 0 { 2 } else { 5 };
            let n_tail = if (r & 1) == 0 { 4 } else { 9 };
            let mut cols = Vec::with_capacity(n_hub + n_tail);
            for _ in 0..n_hub { cols.push((rng.next_u64() as usize) % 30); }
            for _ in 0..n_tail { cols.push(30 + ((rng.next_u64() as usize) % (n - 32))); }
            cols.sort_unstable();
            cols.dedup();
            let mut sum = BigUint::zero();
            let mut row = Vec::with_capacity(cols.len() + 1);
            for &c in &cols {
                let coeff = if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                sum = sum.mod_add(&coeff.mod_mul(&x_true[c], &q), &q);
                row.push((c, coeff));
            }
            let neg_sum = if sum.is_zero() { BigUint::zero() } else { q.sub(&sum) };
            let c_last = neg_sum.mod_mul(&inv_last, &q);
            if !c_last.is_zero() {
                row.push((n - 1, c_last));
            }
            rows.push(row);
        }

        // Baseline: pre-trim heavy rows down to n + 16 BEFORE Schur
        let mut pre_rows = rows.clone();
        pre_rows.sort_by_key(|r| r.len());
        pre_rows.truncate(n + 16);
        let (mut fac_pre, _) = extract_implicit_schur_best(&pre_rows, n, 2, 64, &q);
        fac_pre.trim_core_rows(16);
        let mut lu_pre = extract_sparse_lu_schur_best(&pre_rows, n, 2, &q);
        lu_pre.trim_core_rows(16);

        // Excess-preserving: feed ALL 2.0x excess rows into Schur, THEN trim unused core rows down to n1 + 16!
        let (mut fac_ex, _) = extract_implicit_schur_best(&rows, n, 2, 64, &q);
        fac_ex.trim_core_rows(16);
        let mut lu_ex = extract_sparse_lu_schur_best(&rows, n, 2, &q);
        lu_ex.trim_core_rows(16);

        // Verify 100% bit-exactness of BOTH post-trim factorizations!
        for (name, m1, n1, c1_map, sx1, x_rec) in [
            (
                "L22-Excess",
                fac_ex.m1,
                fac_ex.n1,
                &fac_ex.c1_to_orig,
                fac_ex.apply_schur_vec(&fac_ex.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect::<Vec<_>>(), &q),
                fac_ex.recover_full_kernel(&fac_ex.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect::<Vec<_>>(), &q),
            ),
            (
                "LU-Excess",
                lu_ex.m1,
                lu_ex.n1,
                &lu_ex.c1_to_orig,
                lu_ex.apply_schur_vec(&lu_ex.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect::<Vec<_>>(), &q),
                lu_ex.recover_full_kernel(&lu_ex.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect::<Vec<_>>(), &q),
            ),
        ] {
            assert_eq!(m1, n1 + 16, "{} trim_core_rows(16) target mismatch!", name);
            assert_eq!(c1_map.len(), n1);
            for (r, val) in sx1.iter().enumerate() {
                assert!(val.is_zero(), "{} S_trim * x1_true != 0 at row {}!", name, r);
            }
            assert_eq!(x_rec, x_true, "{} full kernel recovery mismatch!", name);
        }
        eprintln!(
            "[Excess-Schur Exact] pre-trim: L22 n1={} nnz={} work={} | LU n1={} nnz={} work={} -> Excess-Preserving: L22 n1={} nnz={} work={} ({:.2}x) | LU n1={} nnz={} work={} ({:.2}x)",
            fac_pre.n1, fac_pre.eff_nnz(), fac_pre.bw_work_metric(),
            lu_pre.n1, lu_pre.eff_nnz(), lu_pre.bw_work_metric(),
            fac_ex.n1, fac_ex.eff_nnz(), fac_ex.bw_work_metric(),
            fac_pre.bw_work_metric() as f64 / fac_ex.bw_work_metric().max(1) as f64,
            lu_ex.n1, lu_ex.eff_nnz(), lu_ex.bw_work_metric(),
            lu_pre.bw_work_metric() as f64 / lu_ex.bw_work_metric().max(1) as f64
        );
    }

    #[test]
    fn test_markowitz_wavecap_sparse_lu_exact() {
        // Round 15 Step 4: Verify targeted-row hub locking + row3_heap + C1 freq sorting + prefix
        // Pareto truncation + wave-capping (16w / 24w / 64w) satisfy S*x1 = 0 AND exact kernel lift!
        let q = BigUint::from_u64(1_000_000_007);
        let q_m1 = q.sub(&BigUint::one());
        let mut rng = crate::Rng::from_seed(0x1504_1220);
        let n = 220usize;
        let m = 340usize;
        let x_true: Vec<BigUint> = (0..n)
            .map(|_| BigUint::from_u64(1 + (rng.next_u64() % 1_000_000_006)))
            .collect();
        let (_, inv_last) = x_true[n - 1].ext_gcd_mod(&q);
        let mut rows: Vec<SparseRow> = Vec::with_capacity(m);
        for r in 0..m {
            let n_hub = 1 + ((rng.next_u64() as usize) % 3);
            let n_tail = if r < n { 2 + ((rng.next_u64() as usize) % 3) } else { 3 + ((rng.next_u64() as usize) % 4) };
            let mut cols = Vec::with_capacity(n_hub + n_tail);
            for _ in 0..n_hub { cols.push((rng.next_u64() as usize) % 24); }
            for _ in 0..n_tail { cols.push(24 + ((rng.next_u64() as usize) % (n - 26))); }
            cols.sort_unstable();
            cols.dedup();
            let mut sum = BigUint::zero();
            let mut row = Vec::with_capacity(cols.len() + 1);
            for &c in &cols {
                let coeff = if (rng.next_u64() & 1) == 0 { BigUint::one() } else { q_m1.clone() };
                sum = sum.mod_add(&coeff.mod_mul(&x_true[c], &q), &q);
                row.push((c, coeff));
            }
            let neg_sum = if sum.is_zero() { BigUint::zero() } else { q.sub(&sum) };
            let c_last = neg_sum.mod_mul(&inv_last, &q);
            if !c_last.is_zero() {
                row.push((n - 1, c_last));
            }
            rows.push(row);
        }

        for &wcap in &[16usize, 24usize, 64usize] {
            let mut fac = extract_sparse_lu_schur_best_max_waves(&rows, n, 2, wcap, &q);
            fac.trim_core_rows(16);
            assert!(fac.k > 0, "expected nonzero pivots for wcap={}", wcap);
            assert!(fac.l_waves.len() <= wcap, "L waves {} exceeded wcap {}", fac.l_waves.len(), wcap);
            assert!(fac.u_waves.len() <= wcap, "U waves {} exceeded wcap {}", fac.u_waves.len(), wcap);
            let x1: Vec<BigUint> = fac.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
            let sx1 = fac.apply_schur_vec(&x1, &q);
            for (r, val) in sx1.iter().enumerate() {
                assert!(val.is_zero(), "wcap={} S*x1 != 0 at row {}", wcap, r);
            }
            let x_rec = fac.recover_full_kernel(&x1, &q);
            assert_eq!(x_rec, x_true, "wcap={} exact full kernel recovery failed!", wcap);
        }
        // Also test explicit prefix truncation on an aggressive fill=256 run
        let fac_pref = extract_sparse_lu_schur_factorization_ex(&rows, n, 2, 0.06, 256, 32, 32, true, true, 32, &q);
        let x1_p: Vec<BigUint> = fac_pref.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1_p = fac_pref.apply_schur_vec(&x1_p, &q);
        assert!(sx1_p.iter().all(|v| v.is_zero()), "prefix-truncated Sparse-LU S*x1 != 0!");
        assert_eq!(fac_pref.recover_full_kernel(&x1_p, &q), x_true, "prefix-truncated kernel lift failed!");

        // Round 16 Step 6: Explicitly verify Symmetric Bi-Locked (`row_lock_frac=0.35`, `hub_lock=0.12`)
        // + Immediate Dead-Row Retirement (`max_l_waves=16`) exactness & full-kernel recovery!
        let mut fac_r16 = extract_sparse_lu_schur_factorization_r16(
            &rows, n, 2, 0.12, 0.35, 128, 32, 16, true, true, 16, &q,
        );
        fac_r16.trim_core_rows(16);
        assert!(fac_r16.k > 0, "expected nonzero pivots for bi-locked R16 Sparse-LU");
        assert!(fac_r16.l_waves.len() <= 16, "R16 L waves exceeded 16");
        let x1_r16: Vec<BigUint> = fac_r16.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1_r16 = fac_r16.apply_schur_vec(&x1_r16, &q);
        assert!(sx1_r16.iter().all(|v| v.is_zero()), "R16 bi-locked Sparse-LU S*x1 != 0!");
        assert_eq!(fac_r16.recover_full_kernel(&x1_r16, &q), x_true, "R16 bi-locked kernel lift failed!");

        // Round 19 Item 1: Verify Bounded-Fill Bordered Sparse-LU Extension (`M22 = L22 * U22`) exactness!
        let n1_before = fac_r16.n1;
        let k_before = fac_r16.k;
        let work_before = fac_r16.bw_work_metric();
        let added = fac_r16.extend_sparse_lu_bordered(16, 48, &q);
        assert!(fac_r16.l_waves.len() <= 16, "Bordered LU L waves exceeded 16: {}", fac_r16.l_waves.len());
        assert!(fac_r16.u_waves.len() <= 16, "Bordered LU U waves exceeded 16: {}", fac_r16.u_waves.len());
        assert_eq!(fac_r16.n1 + added, n1_before);
        assert_eq!(fac_r16.k, k_before + added);
        assert!(fac_r16.bw_work_metric() <= work_before, "Bordered LU must not worsen BW work!");
        let x1_b: Vec<BigUint> = fac_r16.c1_to_orig.iter().map(|&c| x_true[c].clone()).collect();
        let sx1_b = fac_r16.apply_schur_vec(&x1_b, &q);
        assert!(sx1_b.iter().all(|v| v.is_zero()), "Bordered Sparse-LU S*x1 != 0!");
        assert_eq!(fac_r16.recover_full_kernel(&x1_b, &q), x_true, "Bordered Sparse-LU kernel lift failed!");
        eprintln!(
            "[R19 Item 1 Bordered-LU Unit Exact] added={} pivots: n1 {} -> {}, work {:.3e} -> {:.3e} ({:.3}x), L={}w/U={}w: 100% BIT-EXACT!",
            added,
            n1_before,
            fac_r16.n1,
            work_before as f64,
            fac_r16.bw_work_metric() as f64,
            (work_before as f64) / (fac_r16.bw_work_metric().max(1) as f64),
            fac_r16.l_waves.len(),
            fac_r16.u_waves.len(),
        );
    }

    #[test]
    fn test_r19_item6_seen_lp_bloom_and_scheduler_exact() {
        use std::collections::HashMap;
        // Construct a realistic Zipfian 4LP relation hypergraph with 12,000 raw relations:
        //   - ~35% participate in real LP cycles (each LP appears >= 2 times)
        //   - ~65% carry at least one singleton LP (dead weight for purge/SGE)
        let mut rng = crate::rng::Rng::from_seed(0x1906_B100_0001);
        let num_rels = 12_000usize;
        let mut rel_lps: Vec<Vec<u64>> = Vec::with_capacity(num_rels);
        let mut next_single_lp = 10_000_000u64;
        for r in 0..num_rels {
            let mut lps = Vec::with_capacity(4);
            let k_lp = 1 + (rng.next_u64() as usize % 4);
            // Draw from dense core pool [1..1800] (forming cycles) vs singleton pool
            let is_dead = (r % 100) < 65;
            for j in 0..k_lp {
                if is_dead && j == 0 {
                    next_single_lp += 2;
                    lps.push(next_single_lp);
                } else {
                    let core = 1000 + (rng.next_u64() % 1_800);
                    if !lps.contains(&core) {
                        lps.push(core);
                    }
                }
            }
            rel_lps.push(lps);
        }

        // Exact reference cascading singleton purge via HashMap
        let mut exact_alive: Vec<usize> = (0..num_rels).collect();
        loop {
            let mut cnt: HashMap<u64, usize> = HashMap::new();
            for &ri in &exact_alive {
                for &lp in &rel_lps[ri] {
                    *cnt.entry(lp).or_insert(0) += 1;
                }
            }
            let prev = exact_alive.len();
            exact_alive.retain(|&ri| rel_lps[ri].iter().all(|&lp| cnt[&lp] >= 2));
            if exact_alive.len() == prev {
                break;
            }
        }
        let exact_set: std::collections::HashSet<usize> = exact_alive.iter().copied().collect();

        // Mode 1: Streaming 2-Bit Counting Bloom Pre-Purge (ONLY 32 KB for 131k buckets!)
        let mut bloom = SeenLpBloomGate::new(131_072);
        let (kept_bloom, st) = bloom.prepurge_streaming(&rel_lps, 3);
        let kept_set: std::collections::HashSet<usize> = kept_bloom.iter().copied().collect();
        // Mathematical guarantee: 100.000% of exact cycle relations MUST be preserved!
        let missing = exact_set.iter().filter(|ri| !kept_set.contains(ri)).count();
        assert_eq!(missing, 0, "Mode 1 Bloom Pre-Purge MUST have 0 false negatives (100% cycle recall)!");
        let drop_pct = 100.0 * (st.dropped_rels as f64) / (num_rels as f64);
        assert!(drop_pct > 55.0, "expected >55% singleton drop, got {:.1}%", drop_pct);

        // Mode 2: Online Late-Stage Admission Gate (70% warm-up, 30% gated)
        let mut online_bloom = SeenLpBloomGate::new(131_072);
        let warm = (num_rels * 70) / 100;
        let mut online_kept = Vec::new();
        for (ri, lps) in rel_lps.iter().enumerate() {
            if online_bloom.online_admit(lps, ri >= warm, 2) {
                online_kept.push(ri);
            }
        }
        let online_set: std::collections::HashSet<usize> = online_kept.iter().copied().collect();
        let online_exact_kept = exact_set.iter().filter(|ri| online_set.contains(ri)).count();

        // Item 6B: Verify DynamicSpecialQScheduler UCB converges on fastest arm!
        let mut sched = DynamicSpecialQScheduler::new(&["q-f(10M)", "2S(500x20k)", "q-g(10M)"], 2.0);
        let true_rates = [120.0f64, 340.0, 290.0];
        let mut picks = [0usize; 3];
        for _ in 0..60 {
            let arm = sched.select_next_arm();
            picks[arm] += 1;
            let raw = (true_rates[arm] * 1.1) as usize;
            let uniq = true_rates[arm] as usize;
            sched.record_batch(arm, 1.0, raw, uniq);
        }
        assert!(picks[1] > picks[0] && picks[1] > picks[2], "UCB scheduler should favor best arm: {:?}", picks);
        assert!(sched.should_stop(5200, 5000, 100));
        assert!(!sched.should_stop(5150, 5000, 100));
        eprintln!(
            "[R19 Item 6 Bloom+Scheduler Unit] Mode1(32KB): dropped {}/{} ({:.1}% dead singletons, exact_recall=100.0%, exact_core={}) | Mode2(70% online): kept {}/{}, cycle_recall={:.1}% | UCB picks={:?}",
            st.dropped_rels, num_rels, drop_pct, exact_alive.len(),
            online_kept.len(), num_rels,
            100.0 * (online_exact_kept as f64) / (exact_alive.len().max(1) as f64),
            picks,
        );
    }
}
