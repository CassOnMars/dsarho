//! High-performance, sharded, bounded-memory open-addressing Distinguished Point table.
//!
//! Layout per slot (packed in a flat `Vec<u64>` with ZERO per-entry heap allocations):
//!   `[key_lo, key_hi, a_0..a_{q_limbs-1}, b_0..b_{q_limbs-1}]`
//! For standard 160-bit DSA `q` (`q_limbs = 3`), each entry is exactly 64 bytes (1 cache line).
//! Partitioned into 256 independent shards for virtually zero lock contention across threads.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bigint::BigUint;

const NUM_SHARDS: usize = 256;
const EMPTY_KEY: u128 = 0;

struct Shard {
    /// Flat backing storage: `cap * stride` u64s.
    data: Vec<u64>,
    /// Power-of-2 number of slots in this shard.
    cap: usize,
    /// Number of occupied slots.
    len: usize,
    /// Maximum allowed slots in this shard before switching to overwrite mode.
    max_cap: usize,
    /// Stride per slot in `u64` words: `2 + 2 * q_limbs`.
    stride: usize,
    q_limbs: usize,
    /// Eviction counter (used for pseudo-random replacement when bounded memory is full).
    evict_cursor: usize,
}

#[inline(always)]
fn mix_key_u64(key: u128) -> u64 {
    let mut h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((key >> 64) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h
}

impl Shard {
    fn new(q_limbs: usize, init_cap: usize, max_cap: usize) -> Self {
        let cap = init_cap.next_power_of_two().max(16);
        let max_cap = max_cap.next_power_of_two().max(cap);
        let stride = 2 + 2 * q_limbs;
        Self {
            data: vec![0u64; cap * stride],
            cap,
            len: 0,
            max_cap,
            stride,
            q_limbs,
            evict_cursor: 0,
        }
    }

    #[inline(always)]
    fn slot_key(&self, slot: usize) -> u128 {
        let off = slot * self.stride;
        let lo = self.data[off];
        let hi = self.data[off + 1];
        (lo as u128) | ((hi as u128) << 64)
    }

    #[inline(always)]
    fn read_ab(&self, slot: usize) -> (BigUint, BigUint) {
        let off = slot * self.stride + 2;
        let a = BigUint::from_limbs_slice(&self.data[off..off + self.q_limbs]);
        let b = BigUint::from_limbs_slice(&self.data[off + self.q_limbs..off + 2 * self.q_limbs]);
        (a, b)
    }

    #[inline(always)]
    fn write_slot(&mut self, slot: usize, key: u128, a: &[u64], b: &[u64]) {
        let off = slot * self.stride;
        self.data[off] = key as u64;
        self.data[off + 1] = (key >> 64) as u64;
        let a_off = off + 2;
        let b_off = a_off + self.q_limbs;
        for i in 0..self.q_limbs {
            self.data[a_off + i] = *a.get(i).unwrap_or(&0);
            self.data[b_off + i] = *b.get(i).unwrap_or(&0);
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.cap * 2).min(self.max_cap);
        if new_cap <= self.cap {
            return;
        }
        let mut new_data = vec![0u64; new_cap * self.stride];
        let mask = new_cap - 1;
        for old_slot in 0..self.cap {
            let key = self.slot_key(old_slot);
            if key == EMPTY_KEY {
                continue;
            }
            let mut idx = (mix_key_u64(key) as usize) & mask;
            loop {
                let off = idx * self.stride;
                if new_data[off] == 0 && new_data[off + 1] == 0 {
                    let src_off = old_slot * self.stride;
                    new_data[off..off + self.stride]
                        .copy_from_slice(&self.data[src_off..src_off + self.stride]);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        self.data = new_data;
        self.cap = new_cap;
    }

    /// Insert `(key, a, b)` or return `Some((existing_a, existing_b))` on collision.
    /// Returns `(Option<(existing_a, existing_b)>, inserted_new: bool)`.
    fn insert_or_collide(
        &mut self,
        key: u128,
        a: &[u64],
        b: &[u64],
    ) -> (Option<(BigUint, BigUint)>, bool) {
        // Grow at 70% load if under max_cap.
        if (self.len + 1) * 10 >= self.cap * 7 && self.cap < self.max_cap {
            self.grow();
        }

        let mask = self.cap - 1;
        let primary = (mix_key_u64(key) as usize) & mask;

        // If under 80% load (normal operation), standard linear probing.
        if self.len * 10 < self.cap * 8 {
            let mut idx = primary;
            loop {
                let k = self.slot_key(idx);
                if k == EMPTY_KEY {
                    self.write_slot(idx, key, a, b);
                    self.len += 1;
                    return (None, true);
                }
                if k == key {
                    return (Some(self.read_ab(idx)), false);
                }
                idx = (idx + 1) & mask;
            }
        } else {
            // Bounded-memory full mode: probe a bounded window for collisions, then overwrite.
            const PROBE_WIN: usize = 8;
            for step in 0..PROBE_WIN {
                let idx = (primary + step) & mask;
                let k = self.slot_key(idx);
                if k == EMPTY_KEY {
                    self.write_slot(idx, key, a, b);
                    self.len += 1;
                    return (None, true);
                }
                if k == key {
                    return (Some(self.read_ab(idx)), false);
                }
            }
            // Overwrite one slot in the window so table stays fresh without OOMing.
            let victim = (primary + (self.evict_cursor & (PROBE_WIN - 1))) & mask;
            self.evict_cursor = self.evict_cursor.wrapping_add(1);
            self.write_slot(victim, key, a, b);
            (None, false)
        }
    }
}

pub struct DpTable {
    shards: Vec<Mutex<Shard>>,
    total_entries: AtomicU64,
    entry_bytes: usize,
}

impl DpTable {
    /// Create a sharded DP table for exponents modulo `q` with a maximum memory budget in MiB.
    pub fn new(q_limbs: usize, max_mem_mb: usize) -> Self {
        let q_limbs = q_limbs.max(1);
        let stride = 2 + 2 * q_limbs;
        let entry_bytes = stride * 8;
        let max_bytes = max_mem_mb.max(1) * 1024 * 1024;
        let max_total_slots = (max_bytes / entry_bytes).max(NUM_SHARDS * 16);
        let max_cap_per_shard = (max_total_slots / NUM_SHARDS).max(16);
        let init_cap_per_shard = 64.min(max_cap_per_shard);

        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(Mutex::new(Shard::new(
                q_limbs,
                init_cap_per_shard,
                max_cap_per_shard,
            )));
        }
        Self {
            shards,
            total_entries: AtomicU64::new(0),
            entry_bytes,
        }
    }

    #[inline]
    pub fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.total_entries.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn approx_mem_bytes(&self) -> u64 {
        self.len() * (self.entry_bytes as u64)
    }

    /// Insert a distinguished point `(raw_key, a, b)`.
    /// Returns `Some((existing_a, existing_b))` if a matching DP was already in the table.
    pub fn insert_or_collide(
        &self,
        raw_key: u128,
        a: &BigUint,
        b: &BigUint,
    ) -> Option<(BigUint, BigUint)> {
        // Reserve 0 as EMPTY_KEY sentinel.
        let key = if raw_key == EMPTY_KEY { 1 } else { raw_key };
        let shard_idx = ((mix_key_u64(key) >> 56) as usize) & (NUM_SHARDS - 1);
        let mut shard = self.shards[shard_idx].lock().unwrap();
        let (hit, inserted) = shard.insert_or_collide(key, a.limbs(), b.limbs());
        if inserted {
            self.total_entries.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }
}
