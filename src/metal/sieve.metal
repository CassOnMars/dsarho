#include <metal_stdlib>
using namespace metal;

// Apple M1 Max On-Chip Threadgroup-SRAM Special-q Lattice Siever,
// Franke-Kleinjung 2D Lattice Bucket Siever, Multi-Width (192/384/512-bit)
// Dual-Side Granlund-Montgomery Pre-Filter, and Stage-5 GPU Cofactorizer!
//
// Compile-time specialization:
//   NORM_W = 3 (192-bit, p <= 240b), 6 (384-bit, p <= 520b), 8 (512-bit, p <= 1024b)
//   SIEVE_USE_BUCKETS = 0 (pure on-chip SRAM) or 1 (hybrid SRAM + FK 2D bucket sieve)

#ifndef NORM_W
#define NORM_W 3
#endif
#ifndef NORM_W0
#define NORM_W0 NORM_W
#endif
#ifndef NORM_W1
#define NORM_W1 NORM_W
#endif
#ifndef SIEVE_ROWS_TG
#define SIEVE_ROWS_TG 4
#endif
#ifndef SIEVE_TG_SIZE
#define SIEVE_TG_SIZE 512
#endif
#ifndef EVEN_TG_SIZE
#define EVEN_TG_SIZE SIEVE_TG_SIZE
#endif
#ifndef SIEVE_SEG_W
#define SIEVE_SEG_W 8192
#endif

constant uint SEG_W = uint(SIEVE_SEG_W);
constant uint SEG_LOG2 = (SIEVE_SEG_W == 32768) ? 15u : ((SIEVE_SEG_W == 16384) ? 14u : ((SIEVE_SEG_W == 8192) ? 13u : 12u));
constant uint SEG_MASK = SEG_W - 1u;
constant uint BUCKET_DLP_MAX = (1u << (16u - SEG_LOG2)) - 1u;
constant uint SEG_WORDS = SEG_W / 4u;
constant uint SIEVE_SLICE_B = SEG_W / uint(SIEVE_TG_SIZE); // 16B (8k/512), 32B (8k/256 or 16k/512), 64B (16k/256 or 32k/512)
constant uint SIEVE_SLICE_W = SIEVE_SLICE_B / 4u;          // 4, 8, or 16 u32 words
#define SIEVE_SLICE_64 ((SIEVE_SEG_W / SIEVE_TG_SIZE) >= 64)
constant uint XFORM_Q_BATCH = 8u;
#ifndef U30_Q_BATCH
#define U30_Q_BATCH 8
#endif
constant uint U30_BATCH = uint(U30_Q_BATCH);

struct SieveBatchParams {
    uint32_t n_rat;
    uint32_t n_alg;
    uint32_t small_rat_end;
    uint32_t small_alg_end;
    uint32_t med_rat_end;      // lock-free 1-hit register sieve cutoff (32 <= r <= cutoff)
    uint32_t med_alg_end;      // lock-free 1-hit register sieve cutoff (32 <= r <= cutoff)
    uint32_t seg_w_rat_start;  // first rat prime with r >= SEG_W (8192) -> branchless 1-hit/row!
    uint32_t seg_w_alg_start;  // first alg prime with r >= SEG_W (8192) -> branchless 1-hit/row!
    uint32_t bucket_rat_start; // primes >= bucket_rat_start handled by FK 2D bucket scatter
    uint32_t bucket_alg_start; // primes >= bucket_alg_start handled by FK 2D bucket scatter
    uint32_t num_q;
    uint32_t max_j;
    int32_t  half_i;
    uint32_t num_segs;
    uint32_t max_cands;
    uint32_t bucket_cap;       // max hits per (q_local, j_zero, seg, side) bucket
    uint32_t bucket_lp_base;   // min lp among bucket primes -> 3-bit lp_delta = min(lp - base, 7)
    uint32_t bucket_num_sides; // 2 for dual-side, 1 for S1-Bern2St f-only
};

struct SpecialQLattice {
    int64_t  u0;
    int64_t  u1;
    int64_t  v0;
    int64_t  v1;
    uint64_t qs;        // special-q prime (divided out before cofactor pre-filtering)
    uint64_t qs_inv64;  // qs^{-1} mod 2^64 (for odd qs)
    uint64_t qs_lim64;  // floor(UINT64_MAX / qs)
    uint32_t is_rat_q;  // 0 = algebraic special-q, 1 = rational special-q (descent)
    uint32_t _pad;
};

struct FbPrimeIn {
    uint32_t r;
    uint32_t s;
    uint32_t lp;
    uint32_t recip; // precomputed floor(0xFFFFFFFFu / r) on CPU once!
};

// L2-resident shared static FB metadata (8B/prime = 447 KB total for 1024-bit FB, shared by ALL q's!)
// Split from per-q 4-byte `root_ij` -> 3.0x less per-q SLC/DRAM traffic in transform + sieve + FK-bucket!
struct FbStatic {
    uint32_t r_lp;    // low 24 bits = r (< 2^24), high 8 bits = lp (0..255)
    uint32_t recip;   // floor(0xFFFFFFFFu / r) for division-free 32-bit Barrett mod!
};

struct GpuCand {
    uint32_t q_local;
    int32_t  i_val;
    uint32_t j_val;
    uint32_t _pad;
};

struct GpuFiltCand {
    uint32_t q_local;
    int32_t  i_val;
    uint32_t j_val;
    uint32_t _pad;
    uint64_t rat_cof; // exact u64 cofactor (0 if >2^64/unknown, 1 if smooth <= lp_bound)
    uint64_t alg_cof; // exact u64 cofactor (0 if >2^64/unknown, 1 if smooth <= lp_bound)
};

inline uint32_t barrett_mod_u32(uint32_t x, uint32_t r, uint32_t recip) {
    // Exact 1-correction Barrett reduction for all u32 x and r >= 2 (recip = floor((2^32 - 1) / r)):
    // q = floor(x * recip / 2^32) satisfies floor(x/r) - 1 <= q <= floor(x/r) -> rem in [0, 2r - 1].
    uint32_t q = mulhi(x, recip);
    uint32_t rem = x - q * r;
    return (rem >= r) ? (rem - r) : rem;
}

inline uint32_t rem_u64_mod_u32_fast(uint64_t mag, uint32_t r, uint32_t recip) {
    if ((mag >> 32) == 0ull) {
        return barrett_mod_u32(uint32_t(mag), r, recip);
    }
    if (r < (1u << 21) && (mag >> 43) == 0ull) {
        uint32_t t1 = barrett_mod_u32(uint32_t(mag >> 11), r, recip);
        return barrett_mod_u32((t1 << 11) | (uint32_t(mag) & 0x7FFu), r, recip);
    }
    if (r < (1u << 24) && (mag >> 40) == 0ull) {
        uint32_t t1 = barrett_mod_u32(uint32_t(mag >> 8), r, recip);
        return barrett_mod_u32((t1 << 8) | (uint32_t(mag) & 0xFFu), r, recip);
    }
    if (r < (1u << 24) && (mag >> 48) == 0ull) {
        uint32_t t1 = barrett_mod_u32(uint32_t(mag >> 16), r, recip);
        uint32_t t2 = barrett_mod_u32((t1 << 8) | ((uint32_t(mag) >> 8) & 0xFFu), r, recip);
        return barrett_mod_u32((t2 << 8) | (uint32_t(mag) & 0xFFu), r, recip);
    }
    return uint32_t(mag % uint64_t(r));
}

inline uint32_t rem_i64_mod_u32_fast(int64_t a, uint32_t r, uint32_t recip) {
    bool neg = (a < 0);
    uint64_t mag = neg ? uint64_t(-a) : uint64_t(a);
    uint32_t rem = rem_u64_mod_u32_fast(mag, r, recip);
    return (neg && rem != 0u) ? (r - rem) : rem;
}

inline uint32_t mul_mod_u32_fast(uint32_t a, uint32_t b, uint32_t r, uint32_t recip) {
    return rem_u64_mod_u32_fast(uint64_t(a) * uint64_t(b), r, recip);
}

// Round 16 Step 3 + Round 17 Step 2: Exact FP32-assisted `(a * b) mod r` for ALL `a, b < r < 2^25` (33.5M)!
// Uses 1-cycle hardware `inv_r = 1.0f / float(r)` (computed ONCE per prime) so `|a*b - q*r| < 4*r << 2^31`,
// allowing exact signed 32-bit remainder reconstruction (3x fewer ops than 3-step Barrett at B_0=4M..16M!).
inline uint32_t mul_mod_u23_fp32(uint32_t a, uint32_t b, uint32_t r, float inv_r) {
    uint64_t prod = uint64_t(a) * uint64_t(b);
    uint32_t q = uint32_t(float(prod) * inv_r);
    int32_t r_i = int32_t(r);
    int32_t rem = int32_t(uint32_t(prod) - q * r);
    while (rem < 0) rem += r_i;
    while (rem >= r_i) rem -= r_i;
    return uint32_t(rem);
}

#ifndef SIEVE_FK_EUCLID_MODE
#define SIEVE_FK_EUCLID_MODE 2
#endif

// Exact hardware FP32-assisted division for a < 2^24, 0 < b < 2^24 (IEEE-754 f32 inputs are 100% exact!).
// Zero overflow (q*b < 5*2^24 << 2^32); even under Metal fast-math (<=2.5 ULP), the fixup converges in
// 0-1 iterations (>99.999% 0 iterations) and is provably 100% bit-exact vs u32 integer division!
inline uint32_t fast_div_u24(uint32_t a, uint32_t b) {
    uint32_t q = uint32_t(fast::divide(float(a), float(b)));
    uint32_t prod = q * b;
    while (prod > a) {
        q--;
        prod -= b;
    }
    while (a - prod >= b) {
        q++;
        prod += b;
    }
    return q;
}

// Round 74/77/107/122 Track A1/A4/A2/C1+C4: Branchless Hardware `fast::divide` Quotient+Remainder for ALL
// `0 < b <= a < 2^32, b >= 32768` (and `a < 2^30, b >= 16384`)! Because `bridge.m` sets `fastMathEnabled = NO`,
// plain `/` compiled to full IEEE-754 software-emulated `fdiv` on ~80B Euclid steps/run; explicit `fast::divide`
// invokes Apple7's hardware `<= 2.5 ULP` reciprocal while `0.9999985f` guarantees `floor(a/b) - 1 <= q <= floor(a/b)`
// (`max q <= 131,072 -> err <= 0.26 << 1`, `q * b <= a` ALWAYS -> 100.000% bit-exact!).
inline uint32_t fk_div_rem_u30(uint32_t a, uint32_t b, thread uint32_t &rem_out) {
    uint32_t q = uint32_t(fast::divide(float(a) * 0.9999985f, float(b)));
    uint32_t rem = a - q * b;
    bool ge = (rem >= b);
    q += uint32_t(ge);
    rem -= ge ? b : 0u;
    rem_out = rem;
    return q;
}

// Round 76/122 Track A2/C1: Zero-`while` Branchless `fast::divide` Final-Tail Quotient for `a < 2^32, 1 <= b < W <= 65535`!
inline uint32_t fk_div_tail_u30(uint32_t a, uint32_t b) {
    if (a < b) return 0u;
    uint32_t q = uint32_t(fast::divide(float(a) * 0.9999985f, float(b)));
    if (q < 65536u) {
        uint32_t rem = a - q * b;
        q += uint32_t(rem >= b);
        return q;
    }
    return a / b;
}

// Round 165-B3: Zero-Software-Divider `fk_div_tail_u30_nodiv` — replaces cold `a / b` with pure `clz` shift-sub
// so the Metal compiler never embeds a 32-bit integer divider subroutine into `u31_lean_tgp_kal` / `u30_med_kal`!
inline uint32_t fk_div_tail_u30_nodiv(uint32_t a, uint32_t b) {
    if (a < b) return 0u;
    uint32_t q = uint32_t(fast::divide(float(a) * 0.9999985f, float(b)));
    if (q < 65536u) {
        uint32_t rem = a - q * b;
        q += uint32_t(rem >= b);
        return q;
    }
    uint32_t d = a;
    uint32_t qr = 0u;
    while (d >= b) {
        uint32_t sh = clz(b) - clz(d);
        uint32_t bs = b << sh;
        uint32_t s = sh - uint32_t(bs > d);
        d -= (b << s);
        qr += (1u << s);
    }
    return qr;
}

// Round 38/122 Track A1/C4: 100% Bit-Exact Zero-Emulated-Div Quotient for ALL `0 <= a < 2^31, 1 <= b < 2^31`!
inline uint32_t fast_div_u31(uint32_t a, uint32_t b) {
    if (a < b) return 0u;
    uint32_t d1 = a - b;
    if (d1 < b) return 1u;
    uint32_t d2 = d1 - b;
    if (d2 < b) return 2u;
    uint32_t q = uint32_t(fast::divide(float(a), float(b)));
    if (q < (1u << 18)) {
        uint32_t prod = q * b;
        while (prod > a) {
            q--;
            prod -= b;
        }
        while (a - prod >= b) {
            q++;
            prod += b;
        }
        return q;
    }
    return a / b;
}

// Pure unsigned 32-bit Extended Euclidean modular inverse (ZERO int64_t divisions on Apple7 GPU!).
// Invariant: t_k strictly increases and satisfies t_k <= m < 2^32 at every step (mathematically overflow-free).
inline uint32_t mod_inv_u32(uint32_t a, uint32_t m) {
    if (a == 0u || m <= 1u) return 0xFFFFFFFFu;
    uint32_t r0 = m;
    uint32_t r1 = (a >= m) ? (a % m) : a;
    if (r1 == 0u) return 0xFFFFFFFFu;
    uint32_t t0 = 0u;
    uint32_t t1 = 1u;
    bool neg = true;
#if SIEVE_FK_EUCLID_MODE >= 1
    if (m < (1u << 31)) {
        while (r1 != 0u) {
#if SIEVE_FK_EUCLID_MODE == 1
            uint32_t q;
            uint32_t r1_2 = r1 << 1;
            if (r0 < r1_2) {
                q = 1u;
            } else if (r0 < r1_2 + r1) {
                q = 2u;
            } else if (r0 < (r1 << 2)) {
                q = 3u;
            } else {
                q = fast_div_u31(r0, r1);
            }
#else
            uint32_t q = fast_div_u31(r0, r1);
#endif
            uint32_t r2 = r0 - q * r1;
            uint32_t t2 = t0 + q * t1;
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
            neg = !neg;
        }
        if (r0 != 1u) return 0xFFFFFFFFu;
        return neg ? (m - t0) : t0;
    }
#endif
    while (r1 != 0u) {
        uint32_t q = r0 / r1;
        uint32_t r2 = r0 - q * r1;
        uint32_t t2 = t0 + q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    if (r0 != 1u) return 0xFFFFFFFFu;
    return neg ? (m - t0) : t0;
}

// Round 114 Track A2: Branchless 2-step unrolled Euclidean modular inverse for ALL `0 < a < m < 2^32`!
// Eliminates SIMD-divergent `d1 < r1` / `d2 < r1` branches, `r0/r1/t0/t1` register swaps, `neg` sign tracking,
// and halves loop back-edges while remaining 100.000% bit-exact across `u30/u31/u32`!
inline uint32_t inv_div_rem_u32(uint32_t r0, uint32_t r1, thread uint32_t &rem_out) {
    uint32_t q = uint32_t(fast::divide(float(r0) * 0.9999985f, float(r1)));
    if (q < (1u << 17)) {
        uint32_t rem = r0 - q * r1;
        bool ge = (rem >= r1);
        q += uint32_t(ge);
        rem -= ge ? r1 : 0u;
        rem_out = rem;
        return q;
    }
    q = r0 / r1;
    rem_out = r0 - q * r1;
    return q;
}

inline uint32_t mod_inv_u32_u30(uint32_t a, uint32_t m) {
    if (a == 0u) return 0xFFFFFFFFu;
    // Round 115/135 Track A5/A1: Branchless `a > m/2` negation fold + `r <= 1` early-exit!
    // Exits as soon as `r0 == 1` or `r1 == 1` instead of executing an extra `inv_div_rem_u32(x, 1)` division
    // on 100% of primes (saves 1 full warp division/prime + eliminates `r0/1 >= 2^17` software u32 division!).
    bool neg_a = (a > (m >> 1));
    uint32_t r0 = m;
    uint32_t r1 = neg_a ? (m - a) : a;
    uint32_t t0 = 0u;
    uint32_t t1 = 1u;
    if (r1 <= 1u) {
        return (r1 == 1u) ? (neg_a ? (m - t1) : t1) : 0xFFFFFFFFu;
    }
    while (true) {
        uint32_t rem0;
        uint32_t q0 = inv_div_rem_u32(r0, r1, rem0);
        r0 = rem0;
        t0 += q0 * t1;
        if (r0 <= 1u) {
            return (r0 == 1u) ? (neg_a ? t0 : (m - t0)) : 0xFFFFFFFFu;
        }
        uint32_t rem1;
        uint32_t q1 = inv_div_rem_u32(r1, r0, rem1);
        r1 = rem1;
        t1 += q1 * t0;
        if (r1 <= 1u) {
            return (r1 == 1u) ? (neg_a ? (m - t1) : t1) : 0xFFFFFFFFu;
        }
    }
}

// Round 165-B: Zero-SFU Branchless `ctz` + Generalized `sh`-Bit Montgomery-Shift Binary Modular Inverse!
// Preconditions: odd `3 <= r < 2^31`, `0 <= a < r`, `r_inv32 = -r^{-1} mod 2^32`.
// Reuses existing `r_inv32` to compute `r_diff * 2^{-sh} mod r` in 3 integer ops with ZERO `float`,
// ZERO 1/4-rate SFU `frcp`, ZERO `r0/r1` software divider, and ZERO `if (u > v)` warp divergence!
inline uint32_t binary_mod_inv_u31(uint32_t a, uint32_t r, uint32_t r_inv32) {
    if (a <= 1u) return (a == 1u) ? 1u : 0xFFFFFFFFu;
    uint32_t u = r;
    uint32_t ru = 0u;
    uint32_t sh0 = ctz(a);
    uint32_t v = a >> sh0;
    uint32_t m0 = r_inv32 & ((1u << sh0) - 1u);
    uint32_t rv = uint32_t((1ull + uint64_t(m0) * uint64_t(r)) >> sh0);
    while (u != v) {
        bool gt = (u > v);
        uint32_t hi = gt ? u : v;
        uint32_t lo = gt ? v : u;
        uint32_t r_hi = gt ? ru : rv;
        uint32_t r_lo = gt ? rv : ru;
        uint32_t diff = hi - lo;
        uint32_t r_diff = (r_hi >= r_lo) ? (r_hi - r_lo) : (r_hi + r - r_lo);
        uint32_t sh = ctz(diff);
        diff >>= sh;
        uint32_t m_lo = (r_diff * r_inv32) & ((1u << sh) - 1u);
        r_diff = uint32_t((uint64_t(r_diff) + uint64_t(m_lo) * uint64_t(r)) >> sh);
        if (gt) {
            u = diff;
            ru = r_diff;
        } else {
            v = diff;
            rv = r_diff;
        }
    }
    return (u == 1u) ? ru : 0xFFFFFFFFu;
}

// Round 165-B2: Zero-Multiply, Zero-SFU, Zero-Branch 8-Op/Iter Kaliski Almost-Montgomery Inverse (`3 <= r < 2^31`)!
// Exact invariant at every step: `u * x2 + v * x1 == r < 2^31` (provably overflow-free on 32-bit `x1, x2, x1<<sh, x2<<sh`!)
// and `a * x2 ≡ +v * 2^k (mod r)` with `0 <= k <= 61`, terminating at `u == v == gcd(r, a)` -> `x2 * 2^{-k} mod r`
// in at most ONE `mont_red32_u30` + ONE `mont_red_sh`!
// Round 290-B: Self-Healing `fp32 fast::divide` 2-Step Alternating Extended Euclid Modular Inverse!
// Replaces Binary Kaliski (`21.05` avg / `25.43` warp-max iters + `ctz` + `if (gt)` + 2x 64-bit Mont reduction)
// with `8.99` avg / `12.40` warp-max iters (`2.34x` fewer avg / `2.05x` fewer warp-max iters, 0 `ctz`, 0 `k`,
// 0 post-reduction, 100.000% bit-exact for ALL `3 <= r < 2^32` via invariant `u*x2 + v*x1 == r < 2^32`)!
// Toggleable via `DSARHO_R290_NO_EUCLID_INV=1` (`R290_EUCLID_INV=0`) for clean A/B hardware profiling.
#ifndef R290_EUCLID_INV
#define R290_EUCLID_INV 1
#endif
#ifndef R297_FAST_Q1
#define R297_FAST_Q1 0
#endif
#ifndef R304_CACHE_FA
#define R304_CACHE_FA 1
#endif
inline uint32_t kaliski_mod_inv_u31(uint32_t a, uint32_t r, uint32_t r_inv32) {
    if (a <= 1u) return (a == 1u) ? 1u : 0xFFFFFFFFu;
#if R290_EUCLID_INV
    (void)r_inv32;
    uint32_t u = r;
    uint32_t v = a;
    uint32_t x1 = 0u;
    uint32_t x2 = 1u;
    while (true) {
        uint32_t q0 = max(uint32_t(u >= v), uint32_t(fast::divide(float(u) * 0.999995f, float(v))));
        u -= q0 * v;
        x1 += q0 * x2;
        if (u <= 1u) return (u == 1u) ? (r - x1) : 0xFFFFFFFFu;
        uint32_t q1 = max(uint32_t(v >= u), uint32_t(fast::divide(float(v) * 0.999995f, float(u))));
        v -= q1 * u;
        x2 += q1 * x1;
        if (v <= 1u) return (v == 1u) ? x2 : 0xFFFFFFFFu;
    }
#else
    uint32_t u = r;
    uint32_t x1 = 0u;
    uint32_t k = ctz(a);
    uint32_t v = a >> k;
    uint32_t x2 = 1u;
    while (u != v) {
        bool gt = (u > v);
        uint32_t diff = gt ? (u - v) : (v - u);
        uint32_t sh = ctz(diff);
        uint32_t xsum = x1 + x2;
        diff >>= sh;
        k += sh;
        if (gt) {
            u = diff;
            x1 = xsum;
            x2 <<= sh;
        } else {
            v = diff;
            x2 = xsum;
            x1 <<= sh;
        }
    }
    if (u != 1u) return 0xFFFFFFFFu;
    if (k >= 32u) {
        uint32_t m32 = x2 * r_inv32;
        x2 = uint32_t((uint64_t(x2) + uint64_t(m32) * uint64_t(r)) >> 32);
        k -= 32u;
    }
    if (k > 0u) {
        uint32_t m_lo = (x2 * r_inv32) & ((1u << k) - 1u);
        x2 = uint32_t((uint64_t(x2) + uint64_t(m_lo) * uint64_t(r)) >> k);
    }
    return x2;
#endif
}

// Round 90 Track A1: Zero-`mulhi64` 32-Bit Montgomery arithmetic for odd `3 <= r < 2^30`!
// Computes `-r^{-1} mod 2^32` in 4 single-cycle Hensel steps (`r^2 == 1 mod 8 -> 3->6->12->24->48b`).
inline uint32_t mont_inv32_u30(uint32_t r) {
    uint32_t inv = r;
    inv *= 2u - r * inv;
    inv *= 2u - r * inv;
    inv *= 2u - r * inv;
    inv *= 2u - r * inv;
    return 0u - inv;
}

// Exact `a * b * 2^{-32} mod r` for ALL odd `3 <= r < 2^32` (`u30/u31/u32`! `ab + m*r < 2*r*2^32`, carry iff `t < ab`).
inline uint32_t mont_mul_u30(uint32_t a, uint32_t b, uint32_t r, uint32_t r_inv32) {
    uint64_t ab = uint64_t(a) * uint64_t(b);
    uint32_t m = uint32_t(ab) * r_inv32;
    uint64_t t = ab + uint64_t(m) * uint64_t(r);
    uint32_t hi = uint32_t(t >> 32);
    return (t < ab || hi >= r) ? (hi - r) : hi;
}

// Exact `a * 2^{-32} mod r` for ALL `0 <= a < r < 2^32` (`a + m*r <= r*2^32 - 1` -> `hi < r` with zero carry & zero subtract!).
inline uint32_t mont_red32_u30(uint32_t a, uint32_t r, uint32_t r_inv32) {
    uint32_t m = a * r_inv32;
    uint64_t t = uint64_t(a) + uint64_t(m) * uint64_t(r);
    return uint32_t(t >> 32);
}

// Exact `ax * 2^{-32} mod r` for ALL `0 <= ax < r * 2^32` and odd `3 <= r < 2^32` (`t_true < 2*r*2^32`, carry iff `t < ax`).
inline uint32_t mont_red_u64_u30(uint64_t ax, uint32_t r, uint32_t r_inv32) {
    uint32_t m = uint32_t(ax) * r_inv32;
    uint64_t t = ax + uint64_t(m) * uint64_t(r);
    uint32_t hi = uint32_t(t >> 32);
    return (t < ax || hi >= r) ? (hi - r) : hi;
}

// Exact signed `x * 2^{-32} mod r` for `|x| < min(2^63, r * 2^32)` and odd `3 <= r < 2^32`.
inline uint32_t mont_red_i64_u30(int64_t x, uint32_t r, uint32_t r_inv32) {
    bool neg = (x < 0ll);
    uint64_t ax = neg ? uint64_t(-x) : uint64_t(x);
    uint32_t hi = mont_red_u64_u30(ax, r, r_inv32);
    return (neg && hi != 0u) ? (r - hi) : hi;
}

// Round 115 Track A1: Zero-carry-check `u31` Montgomery arithmetic for ALL odd `3 <= r < 2^31`!
// Since `a, b < r < 2^31` and `m < 2^32`, `ab + m*r < 2^62 + 2^63 < 2^64` (and `ax + m*r < 2^63 + 2^63 = 2^64`
// for all `ax < r * 2^32`), so 64-bit addition NEVER carries -> deletes `t < ab` / `t < ax` on 100% of `B_G = 2.14B`!
inline uint32_t mont_mul_u31(uint32_t a, uint32_t b, uint32_t r, uint32_t r_inv32) {
    uint64_t ab = uint64_t(a) * uint64_t(b);
    uint32_t m = uint32_t(ab) * r_inv32;
    uint32_t hi = uint32_t((ab + uint64_t(m) * uint64_t(r)) >> 32);
    return (hi >= r) ? (hi - r) : hi;
}

inline uint32_t mont_red_u64_u31(uint64_t ax, uint32_t r, uint32_t r_inv32) {
    uint32_t m = uint32_t(ax) * r_inv32;
    uint32_t hi = uint32_t((ax + uint64_t(m) * uint64_t(r)) >> 32);
    return (hi >= r) ? (hi - r) : hi;
}

// Round 117 Track D: Zero-carry signed `x * 2^{-32} mod r` for odd `3 <= r < 2^31` & `|x| < r * 2^32`.
inline uint32_t mont_red_i64_u31(int64_t x, uint32_t r, uint32_t r_inv32) {
    bool neg = (x < 0ll);
    uint64_t ax = neg ? uint64_t(-x) : uint64_t(x);
    uint32_t hi = mont_red_u64_u31(ax, r, r_inv32);
    return (neg && hi != 0u) ? (r - hi) : hi;
}

inline uint32_t single_barrett_sub_mod(uint32_t x, uint32_t off, uint32_t r, uint32_t recip) {
    // Branchless lockstep Barrett modular subtraction: eliminates warp divergence when x < off!
    bool ge = (x >= off);
    uint32_t diff = ge ? (x - off) : (off - x);
    uint32_t rem = barrett_mod_u32(diff, r, recip);
    return (ge || rem == 0u) ? rem : (r - rem);
}

// Fast Phase B1b single-prime emitter (r >= SEG_W) with compile-time hoisted segment mode:
//   MODE == 0: fast_pos (seg_off <= half_u) -> single Barrett with +seg_bias (ZERO mode branch!)
//   MODE == 1: fast_neg (seg_off - half_u <= SEG_W) -> single Barrett with +(r - seg_sub)
//   MODE == 2: general branchless single_barrett_sub_mod
// Compile-time half-row packed constants for Even-j Odd-i lattice sieving (gcd(i,j)=1 mod-2 elimination!):
// Even rows pack ONLY odd `i = seg_start + 2*k + 1` -> HALF width, DOUBLE rows per 32KB TG SRAM,
// IDENTICAL 16 `rw` registers (`EVEN_ROWS_TG * EVEN_SLICE_W == SIEVE_ROWS_TG * SIEVE_SLICE_W`)!
#define HALF_SEG_W (SEG_W / 2)
#define HALF_SEG_WORDS (SEG_WORDS / 2)
// Keep EVEN_ROWS_TG == SIEVE_ROWS_TG so Even-j uses HALF the TG SRAM (16 KB vs 32 KB -> 2x Apple7
// TG occupancy = 1024 threads/core!) AND HALF the `rw` registers (8 vs 16 -> zero reg spills!).
#ifndef EVEN_ROWS_TG
#define EVEN_ROWS_TG SIEVE_ROWS_TG
#endif
#define EVEN_SLICE_B (HALF_SEG_W / EVEN_TG_SIZE)
#define EVEN_SLICE_W (EVEN_SLICE_B / 4)

template<int MODE, uint ROW_STEP>
inline void b1b_emit_prime_mode(
    uint32_t step_j,
    FbStatic st,
    uint32_t j_first,
    uint32_t half_u,
    uint32_t seg_off,
    uint32_t n_rows,
    uint32_t seg_bias,
    uint32_t seg_sub,
    threadgroup atomic_uint *sieve_buf
) {
    if (step_j == 0xFFFFFFFFu) return;
    uint32_t r = st.r_lp & 0x00FFFFFFu;
    uint32_t lp = st.r_lp >> 24;
    uint32_t pos;
    if (MODE == 0) {
        pos = barrett_mod_u32(j_first * step_j + seg_bias, r, st.recip);
    } else if (MODE == 1) {
        pos = barrett_mod_u32(j_first * step_j + (r - seg_sub), r, st.recip);
    } else {
        pos = single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
    }
    if (ROW_STEP == 2u && SIEVE_ROWS_TG > 1) {
        step_j += step_j;
        if (step_j >= r) step_j -= r;
    }
    if (SIEVE_ROWS_TG == 1) {
        if (pos < SEG_W) {
            atomic_fetch_add_explicit(
                &sieve_buf[pos >> 2],
                lp << ((pos & 3u) * 8u),
                memory_order_relaxed
            );
        }
    } else if (SIEVE_ROWS_TG == 2 && n_rows == 2u) {
        if (pos < SEG_W) {
            atomic_fetch_add_explicit(
                &sieve_buf[pos >> 2],
                lp << ((pos & 3u) * 8u),
                memory_order_relaxed
            );
        }
        pos += step_j;
        if (pos >= r) pos -= r;
        if (pos < SEG_W) {
            atomic_fetch_add_explicit(
                &sieve_buf[SEG_WORDS + (pos >> 2)],
                lp << ((pos & 3u) * 8u),
                memory_order_relaxed
            );
        }
    } else {
        for (uint r_i = 0u; r_i < n_rows; r_i++) {
            if (pos < SEG_W) {
                atomic_fetch_add_explicit(
                    &sieve_buf[r_i * SEG_WORDS + (pos >> 2)],
                    lp << ((pos & 3u) * 8u),
                    memory_order_relaxed
                );
            }
            if (r_i + 1u < n_rows) {
                pos += step_j;
                if (pos >= r) pos -= r;
            }
        }
    }
}

// Hoisted-mode 2x lockstep-prefetched Phase B1b loop (Pure SRAM `!USE_BUCKETS` ONLY -> zero reg bloat!).
template<int MODE, uint ROW_STEP>
inline void b1b_sram_loop_2x(
    device const uint32_t *roots_q,
    device const FbStatic *fb_static,
    uint32_t start_idx,
    uint32_t end_idx,
    uint tid,
    uint32_t j_first,
    uint32_t half_u,
    uint32_t seg_off,
    uint32_t n_rows,
    uint32_t seg_bias,
    uint32_t seg_sub,
    threadgroup atomic_uint *sieve_buf
) {
    uint idx = start_idx + tid;
    const uint tg = uint(SIEVE_TG_SIZE);
    const uint step2 = tg * 2u;
    for (; idx + tg < end_idx; idx += step2) {
        uint32_t s0 = roots_q[idx];
        FbStatic t0 = fb_static[idx];
        uint32_t s1 = roots_q[idx + tg];
        FbStatic t1 = fb_static[idx + tg];
        b1b_emit_prime_mode<MODE, ROW_STEP>(s0, t0, j_first, half_u, seg_off, n_rows, seg_bias, seg_sub, sieve_buf);
        b1b_emit_prime_mode<MODE, ROW_STEP>(s1, t1, j_first, half_u, seg_off, n_rows, seg_bias, seg_sub, sieve_buf);
    }
    if (idx < end_idx) {
        b1b_emit_prime_mode<MODE, ROW_STEP>(roots_q[idx], fb_static[idx], j_first, half_u, seg_off, n_rows, seg_bias, seg_sub, sieve_buf);
    }
}

// Even-j Half-Row Packed Phase B1b (`EVEN_ROWS_TG` even rows, `HALF_SEG_W` packed width, step = literally `+step_j`!):
template<int MODE>
inline void b1b_emit_prime_even_mode(
    uint32_t step_j,
    FbStatic st,
    uint32_t m_first,
    uint32_t half_k,
    uint32_t k_seg_off,
    uint32_t n_rows,
    uint32_t seg_k_bias,
    uint32_t seg_k_sub,
    threadgroup atomic_uint *sieve_buf
) {
    if (step_j == 0xFFFFFFFFu) return;
    uint32_t r = st.r_lp & 0x00FFFFFFu;
    if ((r & 1u) == 0u) return;
    uint32_t lp = st.r_lp >> 24;
    uint32_t r_half = r >> 1;
    uint32_t pos;
    if (MODE == 0) {
        pos = barrett_mod_u32(m_first * step_j + seg_k_bias + r_half, r, st.recip);
    } else if (MODE == 1) {
        pos = barrett_mod_u32(m_first * step_j + (r - seg_k_sub) + r_half, r, st.recip);
    } else {
        pos = single_barrett_sub_mod(m_first * step_j + half_k + r_half, k_seg_off, r, st.recip);
    }
    if (EVEN_ROWS_TG == 2 && n_rows == 2u) {
        if (pos < HALF_SEG_W) {
            atomic_fetch_add_explicit(&sieve_buf[pos >> 2], lp << ((pos & 3u) * 8u), memory_order_relaxed);
        }
        pos += step_j; if (pos >= r) pos -= r;
        if (pos < HALF_SEG_W) {
            atomic_fetch_add_explicit(&sieve_buf[HALF_SEG_WORDS + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
        }
    } else {
        for (uint r_i = 0u; r_i < n_rows; r_i++) {
            if (pos < HALF_SEG_W) {
                atomic_fetch_add_explicit(
                    &sieve_buf[r_i * HALF_SEG_WORDS + (pos >> 2)],
                    lp << ((pos & 3u) * 8u),
                    memory_order_relaxed
                );
            }
            if (r_i + 1u < n_rows) {
                pos += step_j;
                if (pos >= r) pos -= r;
            }
        }
    }
}

template<int MODE>
inline void b1b_even_sram_loop_2x(
    device const uint32_t *roots_q,
    device const FbStatic *fb_static,
    uint32_t start_idx,
    uint32_t end_idx,
    uint tid,
    uint32_t m_first,
    uint32_t half_k,
    uint32_t k_seg_off,
    uint32_t n_rows,
    uint32_t seg_k_bias,
    uint32_t seg_k_sub,
    threadgroup atomic_uint *sieve_buf
) {
    uint idx = start_idx + tid;
    const uint tg = uint(EVEN_TG_SIZE);
    const uint step2 = tg * 2u;
    for (; idx + tg < end_idx; idx += step2) {
        uint32_t s0 = roots_q[idx];
        FbStatic t0 = fb_static[idx];
        uint32_t s1 = roots_q[idx + tg];
        FbStatic t1 = fb_static[idx + tg];
        b1b_emit_prime_even_mode<MODE>(s0, t0, m_first, half_k, k_seg_off, n_rows, seg_k_bias, seg_k_sub, sieve_buf);
        b1b_emit_prime_even_mode<MODE>(s1, t1, m_first, half_k, k_seg_off, n_rows, seg_k_bias, seg_k_sub, sieve_buf);
    }
    if (idx < end_idx) {
        b1b_emit_prime_even_mode<MODE>(roots_q[idx], fb_static[idx], m_first, half_k, k_seg_off, n_rows, seg_k_bias, seg_k_sub, sieve_buf);
    }
}

inline uint32_t gcd_u32(uint32_t a, uint32_t b) {
    if (a == 0u) return b;
    if (b == 0u) return a;
    uint32_t shift = ctz(a | b);
    a >>= ctz(a);
    do {
        b >>= ctz(b);
        if (a > b) {
            uint32_t tmp = a;
            a = b;
            b = tmp;
        }
        b -= a;
    } while (b != 0u);
    return a << shift;
}

inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    if (a == 0ull) return b;
    if (b == 0ull) return a;
    uint32_t shift = uint32_t(ctz(a | b));
    a >>= ctz(a);
    do {
        b >>= ctz(b);
        if (a > b) {
            uint64_t tmp = a;
            a = b;
            b = tmp;
        }
        b -= a;
    } while (b != 0ull);
    return a << shift;
}

inline uint32_t warp_atomic_alloc(device atomic_uint *counter, uint32_t my_count) {
    uint32_t warp_total = simd_sum(my_count);
    uint32_t warp_base = 0u;
    if (warp_total != 0u && simd_is_first()) {
        warp_base = atomic_fetch_add_explicit(counter, warp_total, memory_order_relaxed);
    }
    warp_base = simd_broadcast_first(warp_base);
    return warp_base + simd_prefix_exclusive_sum(my_count);
}

// Kernel 1: Transposed 2D 8x Montgomery Batch-Inversion Lattice Transform!
//   Grid = (ceil((n_rat + n_alg) / 256), ceil(num_q / 8)) -> 100% 32-core saturation,
//   1x FB prime read per 8 special-q's, TG-SRAM cached lattices, and 1 `mod_inv_u32`
//   instead of 8 (with exact prime-power certificate fallback)!
kernel void lattice_transform_fb(
    constant SieveBatchParams &params [[buffer(0)]],
    device const SpecialQLattice *lattices [[buffer(1)]],
    device const FbPrimeIn *rat_fb [[buffer(2)]],
    device const FbPrimeIn *alg_fb [[buffer(3)]],
    device uint32_t *rat_roots [[buffer(4)]],
    device uint32_t *alg_roots [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
#ifdef SIEVE_LEGACY_XFORM
    uint q_idx = tg_pos.x;
    if (q_idx >= params.num_q) return;
    SpecialQLattice lat = lattices[q_idx];

    uint rat_base = q_idx * params.n_rat;
    for (uint idx = tid; idx < params.n_rat; idx += 256u) {
        FbPrimeIn fp = rat_fb[idx];
        uint32_t r = fp.r;
        uint32_t s = fp.s;
        uint32_t recip = fp.recip;
        uint32_t cu, cv;
        if (s == 0xFFFFFFFFu) {
            cu = rem_i64_mod_u32_fast(lat.u1, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v1, r, recip);
        } else {
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u1s = mul_mod_u32_fast(u1m, s, r, recip);
            cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v1s = mul_mod_u32_fast(v1m, s, r, recip);
            cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
        }
        uint32_t cu_inv = mod_inv_u32(cu, r);
        uint32_t root_ij = 0xFFFFFFFFu;
        if (cu_inv != 0xFFFFFFFFu) {
            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
            root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
        }
        rat_roots[rat_base + idx] = root_ij;
    }

    uint alg_base = q_idx * params.n_alg;
    for (uint idx = tid; idx < params.n_alg; idx += 256u) {
        FbPrimeIn fp = alg_fb[idx];
        uint32_t r = fp.r;
        uint32_t s = fp.s;
        uint32_t recip = fp.recip;
        uint32_t cu, cv;
        if (s == 0xFFFFFFFFu) {
            cu = rem_i64_mod_u32_fast(lat.u1, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v1, r, recip);
        } else {
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u1s = mul_mod_u32_fast(u1m, s, r, recip);
            cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v1s = mul_mod_u32_fast(v1m, s, r, recip);
            cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
        }
        uint32_t cu_inv = mod_inv_u32(cu, r);
        uint32_t root_ij = 0xFFFFFFFFu;
        if (cu_inv != 0xFFFFFFFFu) {
            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
            root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
        }
        alg_roots[alg_base + idx] = root_ij;
    }
#else
    threadgroup SpecialQLattice tg_lats[XFORM_Q_BATCH];
    threadgroup bool tg_fast_i64[XFORM_Q_BATCH];
    uint q_base = tg_pos.y * XFORM_Q_BATCH;
    if (q_base >= params.num_q) return;
    uint q_cnt = min(XFORM_Q_BATCH, params.num_q - q_base);
    if (tid < q_cnt) {
        SpecialQLattice l = lattices[q_base + tid];
        tg_lats[tid] = l;
        // Exact overflow guard for fused `int64_t`: |u0|,|v0| < 2^59, |u1|,|v1| < 2^37, s < 2^24 => |u0 - u1*s| < 2^62!
        bool ok_u0 = (uint64_t(l.u0 + (1ll << 59)) < (1ull << 60));
        bool ok_v0 = (uint64_t(l.v0 + (1ll << 59)) < (1ull << 60));
        bool ok_u1 = (uint64_t(l.u1 + (1ll << 37)) < (1ull << 38));
        bool ok_v1 = (uint64_t(l.v1 + (1ll << 37)) < (1ull << 38));
        tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p_global = tg_pos.x * 256u + tid;
    uint total_p = params.n_rat + params.n_alg;
    if (p_global >= total_p) return;

    bool is_alg = (p_global >= params.n_rat);
    uint idx = is_alg ? (p_global - params.n_rat) : p_global;
    FbPrimeIn fp = is_alg ? alg_fb[idx] : rat_fb[idx];
    uint32_t r = fp.r;
    uint32_t s = fp.s;
    uint32_t recip = fp.recip;
    bool r_small24 = (r < (1u << 24));
    int64_t s64 = int64_t(s);
    device uint32_t *dst_base = is_alg ? alg_roots : rat_roots;
    uint stride = is_alg ? params.n_alg : params.n_rat;

    uint32_t cu_arr[XFORM_Q_BATCH];
    uint32_t cv_arr[XFORM_Q_BATCH];
    uint32_t pref[XFORM_Q_BATCH];
    uint32_t prod = 1u;

    for (uint k = 0u; k < q_cnt; k++) {
        SpecialQLattice lat = tg_lats[k];
        if (!is_alg && lat.is_rat_q >= 2u) {
            uint32_t q1 = uint32_t(lat.qs_inv64);
            uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
            uint32_t q3 = (lat.is_rat_q == 3u) ? uint32_t(lat.qs_lim64) : 0u;
            if (r == q1 || r == q2 || r == q3) {
                cu_arr[k] = 0u;
                cv_arr[k] = 0u;
                pref[k] = prod;
                continue;
            }
        }
        uint32_t cu, cv;
        if (s == 0xFFFFFFFFu) {
            cu = rem_i64_mod_u32_fast(lat.u1, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v1, r, recip);
        } else if ((s & 0x80000000u) != 0u) {
            uint32_t sp = s & 0x7FFFFFFFu;
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u0s = mul_mod_u32_fast(u0m, sp, r, recip);
            cu = (u1m >= u0s) ? (u1m - u0s) : (u1m + r - u0s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v0s = mul_mod_u32_fast(v0m, sp, r, recip);
            cv = (v1m >= v0s) ? (v1m - v0s) : (v1m + r - v0s);
        } else if (r_small24 && tg_fast_i64[k]) {
            // Fused signed i64 lattice transform: 2 reductions instead of 6 (3x less ALU)!
            cu = rem_i64_mod_u32_fast(lat.u0 - lat.u1 * s64, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v0 - lat.v1 * s64, r, recip);
        } else {
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u1s = mul_mod_u32_fast(u1m, s, r, recip);
            cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v1s = mul_mod_u32_fast(v1m, s, r, recip);
            cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
        }
        cu_arr[k] = cu;
        cv_arr[k] = cv;
        pref[k] = prod;
        if (cu != 0u) {
            prod = mul_mod_u32_fast(prod, cu, r, recip);
        }
    }

    uint32_t inv_all = mod_inv_u32(prod, r);
    if (inv_all != 0xFFFFFFFFu) {
        uint32_t run_inv = inv_all;
        for (int k = int(q_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            uint32_t root_ij = 0xFFFFFFFFu;
            if (cu != 0u) {
                uint32_t cu_inv = mul_mod_u32_fast(run_inv, pref[k], r, recip);
                run_inv = mul_mod_u32_fast(run_inv, cu, r, recip);
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
            } else if (is_alg && r == 2u) {
                root_ij = (cv_arr[k] == 0u) ? 0xFFFFFFFDu : 0xFFFFFFFEu;
            } else if (!is_alg && (r == 2u || r == 3u)) {
                root_ij = (cv_arr[k] != 0u) ? 0xFFFFFFFCu : 0xFFFFFFFFu;
            }
            dst_base[(q_base + uint(k)) * stride + idx] = root_ij;
        }
    } else {
        // Rare prime-power fallback (r = p^e with some cu divisible by p)
        for (uint k = 0u; k < q_cnt; k++) {
            uint32_t cu_inv = mod_inv_u32(cu_arr[k], r);
            uint32_t root_ij = 0xFFFFFFFFu;
            if (cu_inv != 0xFFFFFFFFu) {
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
            } else if (!is_alg && (r == 2u || r == 3u) && cu_arr[k] == 0u) {
                root_ij = (cv_arr[k] != 0u) ? 0xFFFFFFFCu : 0xFFFFFFFFu;
            }
            dst_base[(q_base + k) * stride + idx] = root_ij;
        }
    }
#endif
}

// Round 12 Breakthrough #4: SRAM-only subset of `lattice_transform_fb` (`0..bucket_rat_start` &
// `0..bucket_alg_start` ONLY -> ~3,500 primes = 0.45 MB vs 283k primes = 36.1 MB at B_0=4M!).
kernel void lattice_transform_fb_sram(
    constant SieveBatchParams &params [[buffer(0)]],
    device const SpecialQLattice *lattices [[buffer(1)]],
    device const FbPrimeIn *rat_fb [[buffer(2)]],
    device const FbPrimeIn *alg_fb [[buffer(3)]],
    device uint32_t *rat_roots [[buffer(4)]],
    device uint32_t *alg_roots [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup SpecialQLattice tg_lats[XFORM_Q_BATCH];
    threadgroup bool tg_fast_i64[XFORM_Q_BATCH];
    uint q_base = tg_pos.y * XFORM_Q_BATCH;
    if (q_base >= params.num_q) return;
    uint q_cnt = min(XFORM_Q_BATCH, params.num_q - q_base);
    if (tid < q_cnt) {
        SpecialQLattice l = lattices[q_base + tid];
        tg_lats[tid] = l;
        bool ok_u0 = (uint64_t(l.u0 + (1ll << 59)) < (1ull << 60));
        bool ok_v0 = (uint64_t(l.v0 + (1ll << 59)) < (1ull << 60));
        bool ok_u1 = (uint64_t(l.u1 + (1ll << 37)) < (1ull << 38));
        bool ok_v1 = (uint64_t(l.v1 + (1ll << 37)) < (1ull << 38));
        tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sram_rat = params.bucket_rat_start;
    uint sram_alg = params.bucket_alg_start;
    uint p_global = tg_pos.x * 256u + tid;
    uint total_p = sram_rat + sram_alg;
    if (p_global >= total_p) return;

    bool is_alg = (p_global >= sram_rat);
    uint idx = is_alg ? (p_global - sram_rat) : p_global;
    FbPrimeIn fp = is_alg ? alg_fb[idx] : rat_fb[idx];
    uint32_t r = fp.r;
    uint32_t s = fp.s;
    uint32_t recip = fp.recip;
    bool r_small24 = (r < (1u << 24));
    int64_t s64 = int64_t(s);
    device uint32_t *dst_base = is_alg ? alg_roots : rat_roots;
    uint stride = is_alg ? params.n_alg : params.n_rat;

    uint32_t cu_arr[XFORM_Q_BATCH];
    uint32_t cv_arr[XFORM_Q_BATCH];
    uint32_t pref[XFORM_Q_BATCH];
    uint32_t prod = 1u;

    for (uint k = 0u; k < q_cnt; k++) {
        SpecialQLattice lat = tg_lats[k];
        if (!is_alg && lat.is_rat_q >= 2u) {
            uint32_t q1 = uint32_t(lat.qs_inv64);
            uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
            uint32_t q3 = (lat.is_rat_q == 3u) ? uint32_t(lat.qs_lim64) : 0u;
            if (r == q1 || r == q2 || r == q3) {
                cu_arr[k] = 0u;
                cv_arr[k] = 0u;
                pref[k] = prod;
                continue;
            }
        }
        uint32_t cu, cv;
        if (s == 0xFFFFFFFFu) {
            cu = rem_i64_mod_u32_fast(lat.u1, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v1, r, recip);
        } else if ((s & 0x80000000u) != 0u) {
            uint32_t sp = s & 0x7FFFFFFFu;
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u0s = mul_mod_u32_fast(u0m, sp, r, recip);
            cu = (u1m >= u0s) ? (u1m - u0s) : (u1m + r - u0s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v0s = mul_mod_u32_fast(v0m, sp, r, recip);
            cv = (v1m >= v0s) ? (v1m - v0s) : (v1m + r - v0s);
        } else if (r_small24 && tg_fast_i64[k]) {
            cu = rem_i64_mod_u32_fast(lat.u0 - lat.u1 * s64, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v0 - lat.v1 * s64, r, recip);
        } else {
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u1s = mul_mod_u32_fast(u1m, s, r, recip);
            cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v1s = mul_mod_u32_fast(v1m, s, r, recip);
            cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
        }
        cu_arr[k] = cu;
        cv_arr[k] = cv;
        pref[k] = prod;
        if (cu != 0u) {
            prod = mul_mod_u32_fast(prod, cu, r, recip);
        }
    }

    uint32_t inv_all = mod_inv_u32(prod, r);
    if (inv_all != 0xFFFFFFFFu) {
        uint32_t run_inv = inv_all;
        for (int k = int(q_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            uint32_t root_ij = 0xFFFFFFFFu;
            if (cu != 0u) {
                uint32_t cu_inv = mul_mod_u32_fast(run_inv, pref[k], r, recip);
                run_inv = mul_mod_u32_fast(run_inv, cu, r, recip);
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
            } else if (is_alg && r == 2u) {
                root_ij = (cv_arr[k] == 0u) ? 0xFFFFFFFDu : 0xFFFFFFFEu;
            } else if (!is_alg && (r == 2u || r == 3u)) {
                root_ij = (cv_arr[k] != 0u) ? 0xFFFFFFFCu : 0xFFFFFFFFu;
            }
            dst_base[(q_base + uint(k)) * stride + idx] = root_ij;
        }
    } else {
        for (uint k = 0u; k < q_cnt; k++) {
            uint32_t cu_inv = mod_inv_u32(cu_arr[k], r);
            uint32_t root_ij = 0xFFFFFFFFu;
            if (cu_inv != 0xFFFFFFFFu) {
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
            } else if (!is_alg && (r == 2u || r == 3u) && cu_arr[k] == 0u) {
                root_ij = (cv_arr[k] != 0u) ? 0xFFFFFFFCu : 0xFFFFFFFFu;
            }
            dst_base[(q_base + k) * stride + idx] = root_ij;
        }
    }
}

// Tiny in-encoder u32 buffer clear for SLC-locked mini-batch FK bucket counts (< 3 us!)
kernel void zero_u32_buf(
    device uint32_t *buf [[buffer(0)]],
    constant uint32_t &n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) buf[gid] = 0u;
}

// Kernel 1B (SLC-Locked 16-Bit Mini-Batch Franke-Kleinjung 2D Lattice Bucket Sieve):
// Visits ONLY actual hits in `[-half_i, half_i) x [1, max_j]` in O(1) adds per hit (ZERO mods!)
// and scatters compact 16-bit updates `(loc [13b] | (lp_delta [3b] << 13))` into per-(q_local, j, seg, side)
// buckets sized to stay 100% locked inside Apple M1 Max's 48 MB System Level Cache (20-40 MB vs 2.2 GB)!
inline void fk_emit_hit(
    uint32_t b_q_base,
    uint32_t b_side_stride,
    uint16_t packed_dlp,
    uint32_t x,
    uint32_t j,
    bool even_pack,
    constant SieveBatchParams &params,
    device atomic_uint *bucket_counts,
    device uint16_t *bucket_data
) {
    uint32_t loc;
    if (even_pack && (j & 1u) == 0u) {
        if ((x & 1u) == 0u) return; // Skip mathematically dead (even i, even j) -> -25% FK DRAM atomics!
        loc = (x & SEG_MASK) >> 1;
    } else {
        loc = x & SEG_MASK;
    }
    uint32_t seg = x >> SEG_LOG2;
    uint32_t j_zero = j - 1u;
    uint32_t b_id = b_q_base + (j_zero * params.num_segs + seg) * b_side_stride;
    uint32_t pos = atomic_fetch_add_explicit(&bucket_counts[b_id], 1u, memory_order_relaxed);
    if (pos < params.bucket_cap) {
        bucket_data[b_id * params.bucket_cap + pos] = uint16_t(loc) | packed_dlp;
    }
}

inline uint32_t fk_div_u32(uint32_t a, uint32_t b, bool r_u31) {
#if SIEVE_FK_EUCLID_MODE == 3
    // Round 54 Track A4: Gauss-Kuzmin q=1 fast-path (41.5% of Euclid quotients!) avoiding emulated u32 `/`!
    if (a - b < b) return 1u;
    if (r_u31) return fast_div_u31(a, b);
    return a / b;
#elif SIEVE_FK_EUCLID_MODE >= 1
    if (r_u31) {
        return fast_div_u31(a, b);
    }
    return a / b;
#else
    return a / b;
#endif
}

inline uint32_t encode_dlp_from_lp(uint32_t lp, uint32_t lp_lo, uint32_t lp_shift) {
    if (lp <= lp_lo) return 0u;
    uint32_t diff = lp - lp_lo;
    if (lp_shift == 3u) return min((diff + 1u) / 3u, BUCKET_DLP_MAX);
    uint32_t lp_half = (lp_shift > 0u) ? (1u << (lp_shift - 1u)) : 0u;
    return min((diff + lp_half) >> lp_shift, BUCKET_DLP_MAX);
}

inline void fk_precompute_band(
    uint32_t lp,
    uint32_t is_alg,
    constant SieveBatchParams &params,
    thread uint32_t &out_band_base,
    thread uint32_t &out_q_stride,
    thread uint32_t &out_side_stride,
    thread uint16_t &out_packed_dlp
) {
    uint32_t max_j = params.max_j;
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t num_bands = ((params.bucket_lp_base >> 20) & 0xFu) + 1u;
    uint32_t lp_min = params.bucket_lp_base & 0xFFFFu;
    uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
    uint32_t dlp;
    if (num_bands > 1u && sides == 1u) {
        uint32_t band_step = (params.bucket_lp_base >> 24) & 0xFu;
        uint32_t q_slab = params.bucket_num_sides >> 8;
        uint32_t diff = (lp > lp_min) ? (lp - lp_min) : 0u;
        uint32_t band = (band_step == 4u) ? (diff >> 2u)
                      : ((band_step == 2u) ? (diff >> 1u)
                      : ((band_step == 1u) ? diff : (diff / band_step)));
        if (band >= num_bands) band = num_bands - 1u;
        uint32_t b_lp_base = lp_min + band * band_step;
        dlp = encode_dlp_from_lp(lp, b_lp_base, lp_shift);
        uint32_t q_step = max_j * params.num_segs;
        out_band_base = band * q_slab * q_step;
        out_q_stride = q_step;
        out_side_stride = 1u;
    } else {
        dlp = encode_dlp_from_lp(lp, lp_min, lp_shift);
        out_band_base = is_alg;
        out_q_stride = max_j * params.num_segs * sides;
        out_side_stride = sides;
    }
    out_packed_dlp = uint16_t(dlp << SEG_LOG2);
}

inline void fk_walk_prime_hoisted(
    uint32_t b_q_base,
    uint32_t b_side_stride,
    uint16_t packed_dlp,
    uint32_t r,
    uint32_t root_ij,
    bool even_pack,
    constant SieveBatchParams &params,
    device atomic_uint *bucket_counts,
    device uint16_t *bucket_data
) {
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1;
    uint32_t max_j = params.max_j;

    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_emit_hit(b_q_base, b_side_stride, packed_dlp, half_u, j, even_pack, params, bucket_counts, bucket_data);
        }
        return;
    }

    // Exact Franke-Kleinjung 2D lattice reduction until 0 < i0 < W, 0 < m1 < W, i0 + m1 >= W!
    // Uses hardware FP32-assisted exact `fast_div_u24` (Mode 2: lockstep, Mode 1: GK q=1,2,3 + FP32)
    // + early-exit whenever both j0, j1 already exceed max_j (guaranteed zero hits in walk!).
    bool r_u24 = (r < (1u << 31));
    uint32_t i0 = r, j0 = 0u;
    uint32_t m1 = r - root_ij, j1 = 1u;
    while (true) {
        if (i0 >= W) {
            if (m1 >= W) {
                if (j1 > max_j) return; // exact early-exit: j0_new = j0 + q*j1 > max_j too!
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(i0, m1, r_u24);
                i0 -= q * m1;
                j0 += q * j1;
#else
                // Overflow-free for ALL `3 <= r < 2^31` (avoids `3 * m1 >= 2^32` for `r >= 1.43G`!)
                uint32_t d1 = i0 - m1;
                if (d1 < m1) {
                    i0 = d1;
                    j0 += j1;
                } else {
                    uint32_t d2 = d1 - m1;
                    if (d2 < m1) {
                        i0 = d2;
                        j0 += (j1 << 1);
                    } else {
                        uint32_t q = fk_div_u32(i0, m1, r_u24);
                        i0 -= q * m1;
                        j0 += q * j1;
                    }
                }
#endif
                if (i0 == 0u) break;
            } else {
                uint32_t d = i0 - W;
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(d, m1, r_u24) + 1u;
                i0 -= q * m1;
                j0 += q * j1;
#else
                if (d < m1) {
                    i0 -= m1;
                    j0 += j1;
                } else if (d < (m1 << 1)) {
                    i0 -= (m1 << 1);
                    j0 += (j1 << 1);
#if SIEVE_FK_EUCLID_MODE == 1
                } else if (d < (m1 << 1) + m1) {
                    i0 -= (m1 << 1) + m1;
                    j0 += (j1 << 1) + j1;
#endif
                } else {
                    uint32_t q = fk_div_u32(d, m1, r_u24) + 1u;
                    i0 -= q * m1;
                    j0 += q * j1;
                }
#endif
                break;
            }
        }
        if (m1 >= W) {
            if (i0 >= W) {
                if (j0 > max_j) return; // exact early-exit: j1_new = j1 + q*j0 > max_j too!
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(m1, i0, r_u24);
                m1 -= q * i0;
                j1 += q * j0;
#else
                // Overflow-free for ALL `3 <= r < 2^31`!
                uint32_t d1 = m1 - i0;
                if (d1 < i0) {
                    m1 = d1;
                    j1 += j0;
                } else {
                    uint32_t d2 = d1 - i0;
                    if (d2 < i0) {
                        m1 = d2;
                        j1 += (j0 << 1);
                    } else {
                        uint32_t q = fk_div_u32(m1, i0, r_u24);
                        m1 -= q * i0;
                        j1 += q * j0;
                    }
                }
#endif
                if (m1 == 0u) break;
            } else {
                uint32_t d = m1 - W;
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(d, i0, r_u24) + 1u;
                m1 -= q * i0;
                j1 += q * j0;
#else
                if (d < i0) {
                    m1 -= i0;
                    j1 += j0;
                } else if (d < (i0 << 1)) {
                    m1 -= (i0 << 1);
                    j1 += (j0 << 1);
#if SIEVE_FK_EUCLID_MODE == 1
                } else if (d < (i0 << 1) + i0) {
                    m1 -= (i0 << 1) + i0;
                    j1 += (j0 << 1) + j0;
#endif
                } else {
                    uint32_t q = fk_div_u32(d, i0, r_u24) + 1u;
                    m1 -= q * i0;
                    j1 += q * j0;
                }
#endif
                break;
            }
        } else {
            break;
        }
        // Round 56 Track A2: Exact 0-extra-branch FK early exit: if `i0 >= half_u && m1 > half_u && j0 + j1 > max_j`,
        // every nonzero combination `a*(i0,j0) + b*(-m1,j1)` either falls outside `[-half_u, half_u)` or has `j > max_j`!
        if ((j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;
    }
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_emit_hit(b_q_base, b_side_stride, packed_dlp, x, j, even_pack, params, bucket_counts, bucket_data);
    }
}

inline void fk_walk_prime(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t lp,
    uint32_t is_alg,
    bool even_pack,
    constant SieveBatchParams &params,
    device atomic_uint *bucket_counts,
    device uint16_t *bucket_data
) {
    uint32_t band_base, q_stride, side_stride;
    uint16_t packed_dlp;
    fk_precompute_band(lp, is_alg, params, band_base, q_stride, side_stride, packed_dlp);
    fk_walk_prime_hoisted(
        band_base + q_local * q_stride, side_stride, packed_dlp,
        r, root_ij, even_pack, params, bucket_counts, bucket_data
    );
}

kernel void fk_bucket_scatter(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device atomic_uint *bucket_counts [[buffer(3)]],
    device uint16_t *bucket_data [[buffer(4)]],
    constant uint32_t &q_off [[buffer(5)]],
    device const FbStatic *rat_static [[buffer(6)]],
    device const FbStatic *alg_static [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    bool even_pack = (q_off & 0x40000000u) != 0u;
    uint32_t q_base = q_off & 0x3FFFFFFFu;
    uint32_t q_local = gid.y;
    uint32_t q_idx = q_base + q_local;
    if (q_idx >= params.num_q) return;
    uint32_t n_rat_big = params.n_rat - params.bucket_rat_start;
    uint32_t n_alg_big = params.n_alg - params.bucket_alg_start;
    uint32_t p_local = gid.x;
    if (p_local < n_rat_big) {
        uint32_t p_idx = params.bucket_rat_start + p_local;
        uint32_t root_ij = rat_roots[q_idx * params.n_rat + p_idx];
        if (root_ij != 0xFFFFFFFFu) {
            uint32_t r_lp = rat_static[p_idx].r_lp;
            uint32_t r = r_lp & 0x00FFFFFFu;
            uint32_t lp = r_lp >> 24;
            fk_walk_prime(q_local, r, root_ij, lp, 0u, even_pack, params, bucket_counts, bucket_data);
        }
    } else if (p_local < n_rat_big + n_alg_big) {
        uint32_t a_idx = params.bucket_alg_start + (p_local - n_rat_big);
        uint32_t root_ij = alg_roots[q_idx * params.n_alg + a_idx];
        if (root_ij != 0xFFFFFFFFu) {
            uint32_t r_lp = alg_static[a_idx].r_lp;
            uint32_t r = r_lp & 0x00FFFFFFu;
            uint32_t lp = r_lp >> 24;
            fk_walk_prime(q_local, r, root_ij, lp, 1u, even_pack, params, bucket_counts, bucket_data);
        }
    }
}

// Round 12 Breakthrough #4: Fused Zero-DRAM-Roundtrip `xform + fk_bucket_scatter`!
// Eliminates 98.8% of `rat_roots`/`alg_roots` DRAM writes & reads (72 MB -> 0.9 MB at B_0=4M!)
// by computing `root_ij` via 8x Montgomery batch inversion purely in registers and immediately
// scattering FK 2D lattice hits into the SLC-resident bucket slab!
kernel void fk_xform_bucket_scatter(
    constant SieveBatchParams &params [[buffer(0)]],
    device const SpecialQLattice *lattices [[buffer(1)]],
    device const FbPrimeIn *rat_fb [[buffer(2)]],
    device const FbPrimeIn *alg_fb [[buffer(3)]],
    device atomic_uint *bucket_counts [[buffer(4)]],
    device uint16_t *bucket_data [[buffer(5)]],
    constant uint2 &q_info [[buffer(6)]], // x = q_slab_off | (even_pack<<30), y = q_slab_cnt
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    bool even_pack = (q_info.x & 0x40000000u) != 0u;
    uint32_t q_slab_base = q_info.x & 0x3FFFFFFFu;
    uint32_t q_slab_cnt = q_info.y;
    uint32_t q_sub_base = tg_pos.y * XFORM_Q_BATCH;
    if (q_sub_base >= q_slab_cnt) return;
    uint32_t q_sub_cnt = min(XFORM_Q_BATCH, q_slab_cnt - q_sub_base);

    threadgroup SpecialQLattice tg_lats[XFORM_Q_BATCH];
    threadgroup bool tg_fast_i64[XFORM_Q_BATCH];
    threadgroup bool tg_small_lat[XFORM_Q_BATCH];
    if (tid < q_sub_cnt) {
        SpecialQLattice l = lattices[q_slab_base + q_sub_base + tid];
        tg_lats[tid] = l;
        bool ok_u0 = (uint64_t(l.u0 + (1ll << 59)) < (1ull << 60));
        bool ok_v0 = (uint64_t(l.v0 + (1ll << 59)) < (1ull << 60));
        bool ok_u1 = (uint64_t(l.u1 + (1ll << 37)) < (1ull << 38));
        bool ok_v1 = (uint64_t(l.v1 + (1ll << 37)) < (1ull << 38));
        tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
        bool sm = (uint64_t(l.u0 + 32767ll) < 65535ull)
               && (uint64_t(l.v0 + 32767ll) < 65535ull)
               && (uint64_t(l.u1 + 32767ll) < 65535ull)
               && (uint64_t(l.v1 + 32767ll) < 65535ull);
        tg_small_lat[tid] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_rat_b = params.n_rat - params.bucket_rat_start;
    uint32_t n_alg_b = params.n_alg - params.bucket_alg_start;
    uint32_t total_b = n_rat_b + n_alg_b;
    uint32_t p_global = tg_pos.x * 256u + tid;
    if (p_global >= total_b) return;

    bool is_alg = (p_global >= n_rat_b);
    uint32_t idx = is_alg
        ? (params.bucket_alg_start + (p_global - n_rat_b))
        : (params.bucket_rat_start + p_global);
    FbPrimeIn fp = is_alg ? alg_fb[idx] : rat_fb[idx];
    uint32_t r = fp.r;
    uint32_t s = fp.s;
    uint32_t lp = fp.lp;
    uint32_t recip = fp.recip;
    uint32_t is_alg_u = is_alg ? 1u : 0u;
    bool r_u23 = (r < (1u << 25));
    bool r_small24 = (r < (1u << 24));
    float inv_r = r_u23 ? (1.0f / float(r)) : 0.0f;
    int64_t s64 = int64_t(s);

    // Round 16 Step 3: Hoist band address & lossless packed_dlp ONCE outside the k=0..7 loop!
    uint32_t band_base, q_stride, side_stride;
    uint16_t packed_dlp;
    fk_precompute_band(lp, is_alg_u, params, band_base, q_stride, side_stride, packed_dlp);

    uint32_t cu_arr[XFORM_Q_BATCH];
    uint32_t cv_arr[XFORM_Q_BATCH];
    uint32_t pref[XFORM_Q_BATCH];
    uint32_t prod = 1u;

    for (uint k = 0u; k < q_sub_cnt; k++) {
        SpecialQLattice lat = tg_lats[k];
        uint32_t cu, cv;
        if (r_u23 && r >= 32768u && tg_small_lat[k]) {
            // 100% of Stay-Small q <= 32M FK primes: |u0|,|u1|,|v0|,|v1| < 32768 <= r -> ZERO i64 mods!
            int32_t u0i = int32_t(lat.u0), u1i = int32_t(lat.u1);
            int32_t v0i = int32_t(lat.v0), v1i = int32_t(lat.v1);
            uint32_t u1m = (u1i >= 0) ? uint32_t(u1i) : (r - uint32_t(-u1i));
            uint32_t v1m = (v1i >= 0) ? uint32_t(v1i) : (r - uint32_t(-v1i));
            if (s == 0xFFFFFFFFu) {
                cu = u1m;
                cv = v1m;
            } else {
                uint32_t u0m = (u0i >= 0) ? uint32_t(u0i) : (r - uint32_t(-u0i));
                uint32_t v0m = (v0i >= 0) ? uint32_t(v0i) : (r - uint32_t(-v0i));
                uint32_t u1s = mul_mod_u23_fp32(u1m, s, r, inv_r);
                uint32_t v1s = mul_mod_u23_fp32(v1m, s, r, inv_r);
                cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
                cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
            }
        } else if (s == 0xFFFFFFFFu) {
            cu = rem_i64_mod_u32_fast(lat.u1, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v1, r, recip);
        } else if (r_small24 && tg_fast_i64[k]) {
            cu = rem_i64_mod_u32_fast(lat.u0 - lat.u1 * s64, r, recip);
            cv = rem_i64_mod_u32_fast(lat.v0 - lat.v1 * s64, r, recip);
        } else {
            uint32_t u0m = rem_i64_mod_u32_fast(lat.u0, r, recip);
            uint32_t u1m = rem_i64_mod_u32_fast(lat.u1, r, recip);
            uint32_t u1s = r_u23 ? mul_mod_u23_fp32(u1m, s, r, inv_r) : mul_mod_u32_fast(u1m, s, r, recip);
            cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
            uint32_t v0m = rem_i64_mod_u32_fast(lat.v0, r, recip);
            uint32_t v1m = rem_i64_mod_u32_fast(lat.v1, r, recip);
            uint32_t v1s = r_u23 ? mul_mod_u23_fp32(v1m, s, r, inv_r) : mul_mod_u32_fast(v1m, s, r, recip);
            cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
        }
        cu_arr[k] = cu;
        cv_arr[k] = cv;
        pref[k] = prod;
        if (cu != 0u) {
            prod = r_u23 ? mul_mod_u23_fp32(prod, cu, r, inv_r) : mul_mod_u32_fast(prod, cu, r, recip);
        }
    }

    uint32_t inv_all = mod_inv_u32(prod, r);
    if (inv_all != 0xFFFFFFFFu) {
        uint32_t run_inv = inv_all;
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv = r_u23 ? mul_mod_u23_fp32(run_inv, pref[k], r, inv_r) : mul_mod_u32_fast(run_inv, pref[k], r, recip);
                run_inv = r_u23 ? mul_mod_u23_fp32(run_inv, cu, r, inv_r) : mul_mod_u32_fast(run_inv, cu, r, recip);
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                uint32_t root_ij = r_u23 ? mul_mod_u23_fp32(neg_cv, cu_inv, r, inv_r) : mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
                uint32_t b_q_base = band_base + (q_sub_base + uint(k)) * q_stride;
                fk_walk_prime_hoisted(b_q_base, side_stride, packed_dlp, r, root_ij, even_pack, params, bucket_counts, bucket_data);
            }
        }
    } else {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu_inv = mod_inv_u32(cu_arr[k], r);
            if (cu_inv != 0xFFFFFFFFu) {
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                uint32_t root_ij = r_u23 ? mul_mod_u23_fp32(neg_cv, cu_inv, r, inv_r) : mul_mod_u32_fast(neg_cv, cu_inv, r, recip);
                uint32_t b_q_base = band_base + (q_sub_base + k) * q_stride;
                fk_walk_prime_hoisted(b_q_base, side_stride, packed_dlp, r, root_ij, even_pack, params, bucket_counts, bucket_data);
            }
        }
    }
}

// ============================================================================
// Round 11 Breakthrough #6: 2-Level SLC-Resident Bucket-of-Buckets (`BoB`)!
//   Level 1 (`fk_bob_scatter_l1`): Scatters FK 2D hits into ONLY `num_stripes` (~8) coarse
//     row-stripe super-buckets per `(q_local, side)` -> ONLY 64 L1-locked atomic counters total
//     instead of 16,384 scattered DRAM atomic counters at true 1024-bit `B_0 = 2M-4M`!
//   Level 2 (`fk_bob_redist_l2`): 1 TG (256 threads) per super-bucket streams its coarse hits
//     in ONE single coalesced pass, writing `bucket_data` & `bucket_counts` using 1-cycle TG-SRAM
//     local cursors (`tg_cnt[256]`) with ZERO global atomics! Output format is 100% identical to
//     `fk_bucket_scatter`!
// ============================================================================

struct BobParams {
    uint32_t q_off_flags;   // low 24 bits = q_base, bits 24..27 = sb_cnt_shift, bit 28 = no_stagger, bit 30 = even_pack
    uint32_t stripe_shift;  // 6 (64 rows/stripe) or 5 (32 rows/stripe)
    uint32_t stripe_mask;   // (1 << stripe_shift) - 1
    uint32_t num_stripes;   // ceil(max_j / (1 << stripe_shift))
    uint32_t sb_cap;        // max uint32_t hits per super-bucket
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

inline void fk_bob_emit_hit(
    uint32_t q_local,
    uint32_t x,
    uint32_t j,
    uint32_t lp,
    uint32_t is_alg,
    bool even_pack,
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    if (even_pack && (j & 1u) == 0u && (x & 1u) == 0u) return;
    uint32_t j_zero = j - 1u;
    uint32_t stripe = j_zero >> bob.stripe_shift;
    uint32_t j_in = j_zero & bob.stripe_mask;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * (params.bucket_num_sides & 0xFFu) + is_alg;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
    if (pos < bob.sb_cap) {
        uint32_t lp_base = params.bucket_lp_base & 0xFFFFu;
        uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
        uint32_t dlp = encode_dlp_from_lp(lp, lp_base, lp_shift);
        sb_data[uint64_t(sb_id) * uint64_t(bob.sb_cap) + uint64_t(pos)] = (j_in << 22u) | (dlp << 17u) | (x & 0x1FFFFu);
    }
}

inline void fk_walk_prime_bob(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t lp,
    uint32_t is_alg,
    bool even_pack,
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1;
    uint32_t max_j = params.max_j;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit(q_local, half_u, j, lp, is_alg, even_pack, params, bob, sb_counts, sb_data);
        }
        return;
    }

    bool r_u24 = (r < (1u << 31));
    uint32_t i0 = r, j0 = 0u;
    uint32_t m1 = r - root_ij, j1 = 1u;
    while (true) {
        if (i0 >= W) {
            if (m1 >= W) {
                if (j1 > max_j) return; // exact early-exit: j0_new = j0 + q*j1 > max_j too!
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(i0, m1, r_u24);
                i0 -= q * m1;
                j0 += q * j1;
#else
                // Overflow-free for ALL `3 <= r < 2^31` (avoids `3 * m1 >= 2^32` for `r >= 1.43G`!)
                uint32_t d1 = i0 - m1;
                if (d1 < m1) {
                    i0 = d1;
                    j0 += j1;
                } else {
                    uint32_t d2 = d1 - m1;
                    if (d2 < m1) {
                        i0 = d2;
                        j0 += (j1 << 1);
                    } else {
                        uint32_t q = fk_div_u32(i0, m1, r_u24);
                        i0 -= q * m1;
                        j0 += q * j1;
                    }
                }
#endif
                if (i0 == 0u) break;
            } else {
                uint32_t d = i0 - W;
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(d, m1, r_u24) + 1u;
                i0 -= q * m1;
                j0 += q * j1;
#else
                if (d < m1) {
                    i0 -= m1;
                    j0 += j1;
                } else if (d < (m1 << 1)) {
                    i0 -= (m1 << 1);
                    j0 += (j1 << 1);
#if SIEVE_FK_EUCLID_MODE == 1
                } else if (d < (m1 << 1) + m1) {
                    i0 -= (m1 << 1) + m1;
                    j0 += (j1 << 1) + j1;
#endif
                } else {
                    uint32_t q = fk_div_u32(d, m1, r_u24) + 1u;
                    i0 -= q * m1;
                    j0 += q * j1;
                }
#endif
                break;
            }
        }
        if (m1 >= W) {
            if (i0 >= W) {
                if (j0 > max_j) return; // exact early-exit: j1_new = j1 + q*j0 > max_j too!
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(m1, i0, r_u24);
                m1 -= q * i0;
                j1 += q * j0;
#else
                // Overflow-free for ALL `3 <= r < 2^31`!
                uint32_t d1 = m1 - i0;
                if (d1 < i0) {
                    m1 = d1;
                    j1 += j0;
                } else {
                    uint32_t d2 = d1 - i0;
                    if (d2 < i0) {
                        m1 = d2;
                        j1 += (j0 << 1);
                    } else {
                        uint32_t q = fk_div_u32(m1, i0, r_u24);
                        m1 -= q * i0;
                        j1 += q * j0;
                    }
                }
#endif
                if (m1 == 0u) break;
            } else {
                uint32_t d = m1 - W;
#if SIEVE_FK_EUCLID_MODE == 2
                uint32_t q = fk_div_u32(d, i0, r_u24) + 1u;
                m1 -= q * i0;
                j1 += q * j0;
#else
                if (d < i0) {
                    m1 -= i0;
                    j1 += j0;
                } else if (d < (i0 << 1)) {
                    m1 -= (i0 << 1);
                    j1 += (j0 << 1);
#if SIEVE_FK_EUCLID_MODE == 1
                } else if (d < (i0 << 1) + i0) {
                    m1 -= (i0 << 1) + i0;
                    j1 += (j0 << 1) + j0;
#endif
                } else {
                    uint32_t q = fk_div_u32(d, i0, r_u24) + 1u;
                    m1 -= q * i0;
                    j1 += q * j0;
                }
#endif
                break;
            }
        } else {
            break;
        }
        // Round 56 Track A2: Exact 0-extra-branch FK early exit: if `i0 >= half_u && m1 > half_u && j0 + j1 > max_j`,
        // every nonzero combination `a*(i0,j0) + b*(-m1,j1)` either falls outside `[-half_u, half_u)` or has `j > max_j`!
        if ((j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;
    }
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit(q_local, x, j, lp, is_alg, even_pack, params, bob, sb_counts, sb_data);
    }
}

kernel void fk_bob_scatter_l1(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots  [[buffer(1)]],
    device const uint32_t *alg_roots  [[buffer(2)]],
    device atomic_uint *sb_counts     [[buffer(3)]],
    device uint32_t *sb_data          [[buffer(4)]],
    constant BobParams &bob           [[buffer(5)]],
    device const FbStatic *rat_static [[buffer(6)]],
    device const FbStatic *alg_static [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t q_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_local = gid.y;
    uint32_t q_idx = q_base + q_local;
    if (q_idx >= params.num_q) return;
    uint32_t n_rat_big = params.n_rat - params.bucket_rat_start;
    uint32_t n_alg_big = params.n_alg - params.bucket_alg_start;
    uint32_t p_local = gid.x;
    if (p_local < n_rat_big) {
        uint32_t p_idx = params.bucket_rat_start + p_local;
        uint32_t root_ij = rat_roots[q_idx * params.n_rat + p_idx];
        if (root_ij != 0xFFFFFFFFu) {
            uint32_t r_lp = rat_static[p_idx].r_lp;
            uint32_t r = r_lp & 0x00FFFFFFu;
            uint32_t lp = r_lp >> 24;
            fk_walk_prime_bob(q_local, r, root_ij, lp, 0u, even_pack, params, bob, sb_counts, sb_data);
        }
    } else if (p_local < n_rat_big + n_alg_big) {
        uint32_t a_idx = params.bucket_alg_start + (p_local - n_rat_big);
        uint32_t root_ij = alg_roots[q_idx * params.n_alg + a_idx];
        if (root_ij != 0xFFFFFFFFu) {
            uint32_t r_lp = alg_static[a_idx].r_lp;
            uint32_t r = r_lp & 0x00FFFFFFu;
            uint32_t lp = r_lp >> 24;
            fk_walk_prime_bob(q_local, r, root_ij, lp, 1u, even_pack, params, bob, sb_counts, sb_data);
        }
    }
}

kernel void fk_bob_redist_l2(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t is_alg = (sides == 1u) ? 0u : (tg_pos.x & 1u);
    uint32_t local_idx = (sides == 1u) ? tg_pos.x : (tg_pos.x >> 1u);
    // Round 71 Track A1: Multi-Band SLC-Coalesced L2 Redistribution!
    // When `bob._pad1` specifies `band_shift < bob.stripe_shift` (e.g. `stripe_shift=6,7,8` -> `band_shift=5`),
    // `n_bands = 1 << (stripe_shift - band_shift)` concurrent TGs per super-bucket keep `u30_l1` L2-TLB-resident
    // while each TG sorts `<= 256` sub-buckets at full `15 KB <= 16 KB` `2x`-occupancy!
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes) * uint64_t(sides);
    uint32_t band_shift = (bob._pad1 > 0u && bob._pad1 < s_shift) ? bob._pad1 : s_shift;
    uint32_t band_bits = s_shift - band_shift;
    uint32_t n_bands = 1u << band_bits;
    uint32_t band_id = (band_bits > 0u) ? (local_idx & (n_bands - 1u)) : 0u;
    uint32_t local_stripe = local_idx >> band_bits;
    uint32_t stripe = bob._pad2 + local_stripe;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * sides + is_alg;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = (stripe << s_shift) + (band_id << band_shift);
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t band_rows = 1u << band_shift;
    uint32_t band_mask = band_rows - 1u;
    uint32_t n_sub = band_rows * num_segs;
    // Round 53/60 Track A1: Instant 0-barrier fast exit on empty/dead-row stripes (`sb_cnt == 0`)!
    if (sb_cnt == 0u) {
        if (tid < n_sub) {
            uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }
    device const uint32_t *src = sb_data + uint64_t(sb_id) * uint64_t(bob.sb_cap);

    // Round 82/108 Track A1a/A2: Zero-Register-Spill `14,880 B <= 16 KB` `CHUNK = 6,144` (`6 * 1024`) `fk_bob_redist_l2`!
    // Keeps full Apple7 2-TG/core occupancy + 100% L1D-resident 24 KB chunk + exact 64B Pass-3 bursts (`6144/192=32 u16`)
    // AND hoists the 4 KB block pointer `bptr` ONCE per 1,024 elements (`bptr += blk_stride`), eliminating ~20B 64-bit muls!
    threadgroup uint32_t    tg_total[256];
    threadgroup atomic_uint tg_ccnt[256];
    threadgroup uint16_t    tg_coff[256];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[6144];

    tg_total[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t base = 0u; base < sb_cnt; base += 6144u) {
        uint32_t c_len = min(6144u, sb_cnt - base);
        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Coalesced 24 KB L1D histogram (hoisted 4 KB block pointers!)
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 256u];
                    uint32_t pk2 = bptr[tid + 512u];
                    uint32_t pk3 = bptr[tid + 768u];
                    atomic_fetch_add_explicit(&tg_ccnt[(pk0 >> 22u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk1 >> 22u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk2 >> 22u) * num_segs + ((pk2 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk3 >> 22u) * num_segs + ((pk3 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                } else {
                    for (uint32_t k = tid; k < rem; k += 256u) {
                        uint32_t pk = bptr[k];
                        atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                uint32_t lim = min(1024u, rem);
                for (uint32_t k = tid; k < lim; k += 256u) {
                    uint32_t pk = bptr[k];
                    uint32_t j_in_full = pk >> 22u;
                    if ((j_in_full >> band_shift) == band_id) {
                        atomic_fetch_add_explicit(&tg_ccnt[(j_in_full & band_mask) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-level 256-wide SIMD exclusive prefix sum in TG-SRAM
        uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
        uint32_t s_exc = simd_prefix_exclusive_sum(my_cnt);
        uint32_t w_tot = simd_sum(my_cnt);
        if (lane == 0u) tg_wsum[warp_id] = w_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 8u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 8u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t my_off = tg_wsum[warp_id] + s_exc;
        tg_coff[tid] = uint16_t(my_off);
        atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: L1D-hot scatter into `12 KB` `tg_buf[6144]` (hoisted 4 KB block pointers!)
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                for (uint32_t k = tid; k < min(1024u, rem); k += 256u) {
                    uint32_t pk = bptr[k];
                    uint32_t j_in = pk >> 22u;
                    uint32_t x = pk & 0x1FFFFu;
                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t j_zero = j_base + j_in;
                    uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                }
                bptr += blk_stride;
            }
        } else if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                uint32_t lim = min(1024u, rem);
                for (uint32_t k = tid; k < lim; k += 256u) {
                    uint32_t pk = bptr[k];
                    uint32_t j_in_full = pk >> 22u;
                    if ((j_in_full >> band_shift) == band_id) {
                        uint32_t j_in = j_in_full & band_mask;
                        uint32_t x = pk & 0x1FFFFu;
                        uint32_t dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t j_zero = j_base + j_in;
                        uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                uint32_t j_zero = j_base + j_in;
                uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: 8-warp contiguous 32-bit aligned coalesced burst DRAM write!
        for (uint32_t sub = warp_id; sub < n_sub; sub += 8u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) {
                        dst[0] = tg_buf[off];
                    }
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) {
                        dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                    }
                } else {
                    for (uint32_t k = lane; k < write_cnt; k += 32u) {
                        dst[k] = tg_buf[off + k];
                    }
                }
            }
            if (lane == 0u) {
                tg_total[sub] = dst_base + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sub) {
        uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
            bucket_counts[b_id] = min(tg_total[tid], b_cap);
        }
    }
}

// Round 121 Track D: 512-Thread 1-TG/Core Cache-Line-Aligned Double-Chunk `fk_bob_redist_l2_w512`!
// Uses `27,168 B <= 32 KB` TG-SRAM (`tg_buf[12288]`) with `512` threads/TG (`16` warps = identical
// 512 threads/core occupancy as 2x256!), dynamically selecting exact Apple Silicon 128B/256B bursts:
//   - `n_sub == 96` (`24k`): `CHUNK = 12,288` -> `128 u16 = 256 B` (2x fewer chunk loops & bursts!)
//   - `n_sub == 128` (`32k`): `CHUNK = 8,192` -> `64 u16 = 128 B` (eliminates 96B partial-line RMW!)
//   - `n_sub == 192` (`48k`): `CHUNK = 12,288` -> `64 u16 = 128 B` (eliminates 64B half-line RMW!)
kernel void fk_bob_redist_l2_w512(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t is_alg = (sides == 1u) ? 0u : (tg_pos.x & 1u);
    uint32_t local_idx = (sides == 1u) ? tg_pos.x : (tg_pos.x >> 1u);
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes) * uint64_t(sides);
    uint32_t band_shift = (bob._pad1 > 0u && bob._pad1 < s_shift) ? bob._pad1 : s_shift;
    uint32_t band_bits = s_shift - band_shift;
    uint32_t n_bands = 1u << band_bits;
    uint32_t band_id = (band_bits > 0u) ? (local_idx & (n_bands - 1u)) : 0u;
    uint32_t local_stripe = local_idx >> band_bits;
    uint32_t stripe = bob._pad2 + local_stripe;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * sides + is_alg;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = (stripe << s_shift) + (band_id << band_shift);
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t band_rows = 1u << band_shift;
    uint32_t band_mask = band_rows - 1u;
    uint32_t n_sub = band_rows * num_segs;
    if (sb_cnt == 0u) {
        if (tid < n_sub) {
            uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }
    device const uint32_t *src = sb_data + uint64_t(sb_id) * uint64_t(bob.sb_cap);

    threadgroup uint32_t    tg_total[256];
    threadgroup atomic_uint tg_ccnt[256];
    threadgroup uint16_t    tg_coff[256];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[14336]; // 28,672 B -> total 31,264 B <= 32,768 B (1 TG/core, +16.7% larger chunks at shift=6!)

    if (tid < 256u) {
        tg_total[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t blk_stride = total_sb << 10u;
    uint32_t chunk_sz = (n_sub == 128u) ? 8192u : ((n_sub > 128u) ? 14336u : 12288u);

    for (uint32_t base = 0u; base < sb_cnt; base += chunk_sz) {
        uint32_t c_len = min(chunk_sz, sb_cnt - base);
        if (tid < 256u) {
            atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: 512-thread coalesced histogram (2 loads/thread per 1024-elem block!)
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 512u];
                    atomic_fetch_add_explicit(&tg_ccnt[(pk0 >> 22u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk1 >> 22u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                } else {
                    for (uint32_t k = tid; k < rem; k += 512u) {
                        uint32_t pk = bptr[k];
                        atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                uint32_t lim = min(1024u, rem);
                for (uint32_t k = tid; k < lim; k += 512u) {
                    uint32_t pk = bptr[k];
                    uint32_t j_in_full = pk >> 22u;
                    if ((j_in_full >> band_shift) == band_id) {
                        atomic_fetch_add_explicit(&tg_ccnt[(j_in_full & band_mask) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 512u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-level 256-wide SIMD exclusive prefix sum (warps 0..7; all 512 threads hit barriers!)
        uint32_t s_exc = 0u;
        if (tid < 256u) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 8u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 8u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint32_t my_off = tg_wsum[warp_id] + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: 512-thread scatter into `28 KB` `tg_buf[14336]` (R163: 2x dual-load pipelining mirroring Pass 1!)
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 512u];
                    {
                        uint32_t j_in = pk0 >> 22u;
                        uint32_t x = pk0 & 0x1FFFFu;
                        uint32_t dlp = (pk0 >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                    {
                        uint32_t j_in = pk1 >> 22u;
                        uint32_t x = pk1 & 0x1FFFFu;
                        uint32_t dlp = (pk1 >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                } else {
                    for (uint32_t k = tid; k < rem; k += 512u) {
                        uint32_t pk = bptr[k];
                        uint32_t j_in = pk >> 22u;
                        uint32_t x = pk & 0x1FFFFu;
                        uint32_t dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                }
                bptr += blk_stride;
            }
        } else if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                uint32_t lim = min(1024u, rem);
                for (uint32_t k = tid; k < lim; k += 512u) {
                    uint32_t pk = bptr[k];
                    uint32_t j_in_full = pk >> 22u;
                    if ((j_in_full >> band_shift) == band_id) {
                        uint32_t j_in = j_in_full & band_mask;
                        uint32_t x = pk & 0x1FFFFu;
                        uint32_t dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t j_zero = j_base + j_in;
                        uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 512u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                uint32_t j_zero = j_base + j_in;
                uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: 16-warp contiguous 32-bit aligned coalesced 128B/256B burst DRAM write!
        for (uint32_t sub = warp_id; sub < n_sub; sub += 16u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) {
                        dst[0] = tg_buf[off];
                    }
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) {
                        dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                    }
                } else {
                    for (uint32_t k = lane; k < write_cnt; k += 32u) {
                        dst[k] = tg_buf[off + k];
                    }
                }
            }
            if (lane == 0u) {
                tg_total[sub] = dst_base + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sub) {
        uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
            bucket_counts[b_id] = min(tg_total[tid], b_cap);
        }
    }
}

// Round 171-A: Single-Read Register-Cached `fk_bob_redist_l2_rc<TG_SZ, N_BLKS>`!
// Host guarantees: `blk_shift == 10`, `band_bits == 0`, `sides == 1`, `n_sub <= 256`, `(b_cap & 1) == 0`.
// Reads each 4 KB-interleaved `sb_data` chunk ONCE into compile-time unrolled registers (`(sub << 16) | val16`),
// eliminating 100% of Pass-2 DRAM/SLC reads & bit-unpacking (`1.225x` on B0..B2 `shift=6` @ TG=1024/12B,
// `1.368x` on B3..B7 `shift=5` @ TG=512/8B, ZERO layout changes to `bucket_data`/`sieve_odd`/`sieve_even`!).
template <uint TG_SZ, uint N_BLKS>
inline void fk_bob_redist_l2_rc_impl(
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device const uint32_t *sb_counts,
    device const uint32_t *sb_data,
    device uint32_t *bucket_counts,
    device uint16_t *bucket_data,
    threadgroup uint32_t (&tg_total)[256],
    threadgroup atomic_uint (&tg_ccnt)[256],
    threadgroup uint16_t (&tg_coff)[256],
    threadgroup uint32_t (&tg_wsum)[8],
    threadgroup uint16_t (&tg_buf)[N_BLKS * 1024u],
    uint2 tg_pos,
    uint tid
) {
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes);
    uint32_t stripe = bob._pad2 + tg_pos.x;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = q_local * bob.num_stripes + stripe;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t n_sub = (1u << s_shift) * num_segs;
    if (sb_cnt == 0u) {
        if (tid < n_sub) {
            uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }

    if (tid < 256u) {
        tg_total[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr uint32_t N_WARPS = TG_SZ >> 5u;
    constexpr uint32_t E_PER_BLK = 1024u / TG_SZ;
    constexpr uint32_t REG_N = N_BLKS * E_PER_BLK;
    constexpr uint32_t CHUNK_SZ = N_BLKS * 1024u;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t base = 0u; base < sb_cnt; base += CHUNK_SZ) {
        uint32_t c_len = min(CHUNK_SZ, sb_cnt - base);
        if (tid < 256u) {
            atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t reg_pk[REG_N];
        device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                #pragma unroll
                for (uint e = 0u; e < E_PER_BLK; e++) {
                    uint32_t pk = bptr[tid + e * TG_SZ];
                    uint32_t j_in = pk >> 22u;
                    uint32_t x = pk & 0x1FFFFu;
                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    reg_pk[b * E_PER_BLK + e] = (sub << 16u) | loc | (dlp << SEG_LOG2);
                }
                bptr += blk_stride;
            }
        } else {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                uint32_t b_off = b << 10u;
                #pragma unroll
                for (uint e = 0u; e < E_PER_BLK; e++) {
                    uint32_t idx = tid + e * TG_SZ;
                    uint32_t v = 0xFFFFFFFFu;
                    if (b_off + idx < c_len) {
                        uint32_t pk = bptr[idx];
                        uint32_t j_in = pk >> 22u;
                        uint32_t x = pk & 0x1FFFFu;
                        uint32_t dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        v = (sub << 16u) | loc | (dlp << SEG_LOG2);
                    }
                    reg_pk[b * E_PER_BLK + e] = v;
                }
                bptr += blk_stride;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t s_exc = 0u;
        if (tid < 256u) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 8u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 8u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint32_t my_off = tg_wsum[warp_id] + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint k = 0u; k < REG_N; k++) {
                uint32_t v = reg_pk[k];
                uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                tg_buf[pos] = uint16_t(v & 0xFFFFu);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < REG_N; k++) {
                uint32_t v = reg_pk[k];
                if (v != 0xFFFFFFFFu) {
                    uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                    tg_buf[pos] = uint16_t(v & 0xFFFFu);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub = warp_id; sub < n_sub; sub += N_WARPS) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if (write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) {
                        dst[0] = tg_buf[off];
                    }
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) {
                        dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                    }
                } else if (lane == 0u) {
                    dst[0] = tg_buf[off];
                }
            }
            if (lane == 0u) {
                tg_total[sub] = dst_base + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sub) {
        uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
            bucket_counts[b_id] = min(tg_total[tid], b_cap);
        }
    }
}

kernel void fk_bob_redist_l2_rc_t1024_r12(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t    tg_total[256];
    threadgroup atomic_uint tg_ccnt[256];
    threadgroup uint16_t    tg_coff[256];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[12288];
    fk_bob_redist_l2_rc_impl<1024u, 12u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

kernel void fk_bob_redist_l2_rc_t512_r8(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t    tg_total[256];
    threadgroup atomic_uint tg_ccnt[256];
    threadgroup uint16_t    tg_coff[256];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[8192];
    fk_bob_redist_l2_rc_impl<512u, 8u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

// Round 226-B: Compact-Metadata `N_BLKS=15` (`30,720 B` buf) + 64-Bit Coalesced `uint2` Store `bob_l2`!
// Host guarantees: `blk_shift == 10`, `band_bits == 0`, `sides == 1`, `n_sub <= MAX_SUB`, `(b_cap & 3) == 0`, `b_cap <= 65535`.
// Upgrades `B0..B2` (`N_BLKS: 12 -> 15`, 64b stores) & `B3..B7` (`TG: 512 -> 1024`, `N_BLKS: 8 -> 15`, 64b stores)
// cleanly inside `32 KB` TG-SRAM (`32,288 B` for `MAX_SUB=192`, `31,776 B` for `MAX_SUB=128`, `maxTG = 1024`)!
template <uint MAX_SUB>
inline void fk_bob_redist_l2_rc_r15_impl(
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device const uint32_t *sb_counts,
    device const uint32_t *sb_data,
    device uint32_t *bucket_counts,
    device uint16_t *bucket_data,
    threadgroup uint16_t (&tg_total)[MAX_SUB],
    threadgroup atomic_uint (&tg_ccnt)[MAX_SUB],
    threadgroup uint16_t (&tg_coff)[MAX_SUB],
    threadgroup uint32_t (&tg_wsum)[8],
    threadgroup uint16_t (&tg_buf)[15u * 1024u],
    uint2 tg_pos,
    uint tid
) {
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes);
    uint32_t stripe = bob._pad2 + tg_pos.x;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = q_local * bob.num_stripes + stripe;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t n_sub = (1u << s_shift) * num_segs;
    if (sb_cnt == 0u) {
        if (tid < n_sub) {
            uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }

    if (tid < MAX_SUB) {
        tg_total[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr uint32_t N_BLKS = 15u;
    constexpr uint32_t CHUNK_SZ = N_BLKS * 1024u;
    constexpr uint32_t NW_S = (MAX_SUB + 31u) >> 5u;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t base = 0u; base < sb_cnt; base += CHUNK_SZ) {
        uint32_t c_len = min(CHUNK_SZ, sb_cnt - base);
        if (tid < MAX_SUB) {
            atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t reg_pk[N_BLKS];
        device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                uint32_t pk = bptr[tid];
                uint32_t j_in = pk >> 22u;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                reg_pk[b] = (sub << 16u) | loc | (dlp << SEG_LOG2);
                bptr += blk_stride;
            }
        } else {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                uint32_t v = 0xFFFFFFFFu;
                if ((b << 10u) + tid < c_len) {
                    uint32_t pk = bptr[tid];
                    uint32_t j_in = pk >> 22u;
                    uint32_t x = pk & 0x1FFFFu;
                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    v = (sub << 16u) | loc | (dlp << SEG_LOG2);
                }
                reg_pk[b] = v;
                bptr += blk_stride;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t s_exc = 0u;
        if (tid < MAX_SUB) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < NW_S) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < NW_S) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MAX_SUB) {
            uint32_t my_off = tg_wsum[warp_id] + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint k = 0u; k < N_BLKS; k++) {
                uint32_t v = reg_pk[k];
                uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                tg_buf[pos] = uint16_t(v & 0xFFFFu);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < N_BLKS; k++) {
                uint32_t v = reg_pk[k];
                if (v != 0xFFFFFFFFu) {
                    uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                    tg_buf[pos] = uint16_t(v & 0xFFFFu);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub = warp_id; sub < n_sub; sub += 32u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = uint32_t(tg_total[sub]);
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if (write_cnt >= 8u) {
                    uint32_t start = (4u - (dst_base & 3u)) & 3u;
                    if (lane < start) dst[lane] = tg_buf[off + lane];
                    uint32_t rem = write_cnt - start;
                    uint32_t quads = rem >> 2u;
                    device uint2 *dst64 = (device uint2 *)(dst + start);
                    for (uint32_t k = lane; k < quads; k += 32u) {
                        uint32_t idx0 = off + start + (k << 2u);
                        uint32_t lo = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                        uint32_t hi = uint32_t(tg_buf[idx0 + 2u]) | (uint32_t(tg_buf[idx0 + 3u]) << 16u);
                        dst64[k] = uint2(lo, hi);
                    }
                    uint32_t tail_off = start + (quads << 2u);
                    if (tail_off + lane < write_cnt) dst[tail_off + lane] = tg_buf[off + tail_off + lane];
                } else if (lane < write_cnt) {
                    dst[lane] = tg_buf[off + lane];
                }
            }
            if (lane == 0u) {
                tg_total[sub] = uint16_t(min(dst_base + cnt, b_cap));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sub) {
        uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
            bucket_counts[b_id] = min(uint32_t(tg_total[tid]), b_cap);
        }
    }
}

kernel void fk_bob_redist_l2_rc_t1024_r15_s6(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[192];
    threadgroup atomic_uint tg_ccnt[192];
    threadgroup uint16_t    tg_coff[192];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[15360];
    fk_bob_redist_l2_rc_r15_impl<192u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

kernel void fk_bob_redist_l2_rc_t1024_r15_s5(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[128];
    threadgroup atomic_uint tg_ccnt[128];
    threadgroup uint16_t    tg_coff[128];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[15360];
    fk_bob_redist_l2_rc_r15_impl<128u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

// Round 238-A: 5-Barrier Sub-Warp `uint4` (128-bit) DRAM Store + True 2-TG/Core `s5` (`<= 16 KB`) `bob_l2`!
// Cuts 7 -> 5 TG barriers/chunk (fused race-free `atomic_exchange` `tg_ccnt` zeroing + barrier-free register `tg_wsum` scan),
// uses 128-bit `uint4` coalesced DRAM stores (universal 16B alignment for ANY `b_cap`), and for `s5` (`n_sub <= 128`) packs
// `TG_SZ=512, N_BLKS=7` (`15,392 B <= 16 KB` -> 2 TGs/core, `uint2` coalesced `sb_data` loads, 4-lane sub-warp single-pass flush)
// for `1.55-1.63x` (`-36..-39%`) on real `j_chunk=1024, b_cap=16512` `s5` and `1.07x` on `s6` (100.000% bit-exact)!
template <uint TG_SZ, uint N_BLKS, uint MAX_SUB, uint SW_BITS>
inline void fk_bob_redist_l2_rc_r238_impl(
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device const uint32_t *sb_counts,
    device const uint32_t *sb_data,
    device uint32_t *bucket_counts,
    device uint16_t *bucket_data,
    threadgroup uint16_t (&tg_total)[MAX_SUB],
    threadgroup atomic_uint (&tg_ccnt)[MAX_SUB],
    threadgroup uint16_t (&tg_coff)[MAX_SUB],
    threadgroup uint32_t (&tg_wsum)[8],
    threadgroup uint16_t (&tg_buf)[N_BLKS * 1024u],
    uint2 tg_pos,
    uint tid
) {
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes);
    uint32_t stripe = bob._pad2 + tg_pos.x;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = q_local * bob.num_stripes + stripe;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t n_sub = (1u << s_shift) * num_segs;
    if (sb_cnt == 0u) {
        if (tid < n_sub) {
            uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }

    if (tid < MAX_SUB) {
        tg_total[tid] = 0u;
        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    constexpr uint32_t VEC = 1024u / TG_SZ; // 1 for t1024, 2 for t512
    constexpr uint32_t CHUNK_SZ = N_BLKS * 1024u;
    constexpr uint32_t NW_S = (MAX_SUB + 31u) >> 5u;
    constexpr uint32_t SW_SZ = 1u << SW_BITS;
    constexpr uint32_t SW_MASK = SW_SZ - 1u;
    constexpr uint32_t N_SUBW = TG_SZ >> SW_BITS;
    uint32_t sw_id = tid >> SW_BITS;
    uint32_t sw_lane = tid & SW_MASK;
    uint32_t sw_leader = lane & ~SW_MASK;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t base = 0u; base < sb_cnt; base += CHUNK_SZ) {
        uint32_t c_len = min(CHUNK_SZ, sb_cnt - base);
        uint32_t reg_pk[N_BLKS * VEC];
        device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                if (VEC == 1u) {
                    uint32_t pk = bptr[tid];
                    uint32_t j_in = pk >> 22u, x = pk & 0x1FFFFu, dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    reg_pk[b] = (sub << 16u) | loc | (dlp << SEG_LOG2);
                } else {
                    uint2 v2 = ((device const uint2 *)bptr)[tid];
                    uint32_t pks[2] = { v2.x, v2.y };
                    #pragma unroll
                    for (uint q = 0u; q < 2u; q++) {
                        uint32_t pk = pks[q];
                        uint32_t j_in = pk >> 22u, x = pk & 0x1FFFFu, dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        reg_pk[b * 2u + q] = (sub << 16u) | loc | (dlp << SEG_LOG2);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            #pragma unroll
            for (uint b = 0u; b < N_BLKS; b++) {
                uint32_t b_off = b << 10u;
                #pragma unroll
                for (uint q = 0u; q < VEC; q++) {
                    uint32_t idx = b_off + tid * VEC + q;
                    uint32_t v = 0xFFFFFFFFu;
                    if (idx < c_len) {
                        uint32_t pk = bptr[tid * VEC + q];
                        uint32_t j_in = pk >> 22u, x = pk & 0x1FFFFu, dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        v = (sub << 16u) | loc | (dlp << SEG_LOG2);
                    }
                    reg_pk[b * VEC + q] = v;
                }
                bptr += blk_stride;
            }
        }
        // Barrier 1: histogram complete
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Single-barrier prefix sum (`NW_S <= 6` warps -> register sum of `tg_wsum[0..warp_id-1]`)
        uint32_t s_exc = 0u;
        if (tid < MAX_SUB) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        // Barrier 2: tg_wsum ready
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MAX_SUB) {
            uint32_t w_base = 0u;
            #pragma unroll
            for (uint w = 0u; w < NW_S; w++) {
                if (w < warp_id) w_base += tg_wsum[w];
            }
            uint32_t my_off = w_base + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        // Barrier 3: tg_coff & tg_ccnt offsets ready
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint k = 0u; k < N_BLKS * VEC; k++) {
                uint32_t v = reg_pk[k];
                uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                tg_buf[pos] = uint16_t(v & 0xFFFFu);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < N_BLKS * VEC; k++) {
                uint32_t v = reg_pk[k];
                if (v != 0xFFFFFFFFu) {
                    uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                    tg_buf[pos] = uint16_t(v & 0xFFFFu);
                }
            }
        }
        // Barrier 4: tg_buf populated
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-warp 128-bit `uint4` flush + fused race-free `atomic_exchange` `tg_ccnt[sub] = 0` reset!
        for (uint32_t sub = sw_id; sub < MAX_SUB; sub += N_SUBW) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = 0u;
            if (sw_lane == 0u) {
                cnt = atomic_exchange_explicit(&tg_ccnt[sub], 0u, memory_order_relaxed) - off;
            }
            cnt = simd_shuffle(cnt, sw_leader);
            if (sub < n_sub && cnt > 0u) {
                uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
                uint32_t j_zero = j_base + j_in;
                if (j_zero < params.max_j) {
                    uint32_t dst_base = uint32_t(tg_total[sub]);
                    uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
                    if (write_cnt > 0u) {
                        uint32_t seg = sub - j_in * num_segs;
                        uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                        device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                        if (write_cnt >= 16u) {
                            uint32_t elem_mod8 = (((b_id & 7u) * (b_cap & 7u)) + dst_base) & 7u;
                            uint32_t start = (8u - elem_mod8) & 7u;
                            for (uint32_t s = sw_lane; s < start; s += SW_SZ) dst[s] = tg_buf[off + s];
                            uint32_t rem = write_cnt - start;
                            uint32_t octs = rem >> 3u;
                            device uint4 *dst128 = (device uint4 *)(dst + start);
                            for (uint32_t k = sw_lane; k < octs; k += SW_SZ) {
                                uint32_t i0 = off + start + (k << 3u);
                                uint32_t w0 = uint32_t(tg_buf[i0])      | (uint32_t(tg_buf[i0 + 1u]) << 16u);
                                uint32_t w1 = uint32_t(tg_buf[i0 + 2u]) | (uint32_t(tg_buf[i0 + 3u]) << 16u);
                                uint32_t w2 = uint32_t(tg_buf[i0 + 4u]) | (uint32_t(tg_buf[i0 + 5u]) << 16u);
                                uint32_t w3 = uint32_t(tg_buf[i0 + 6u]) | (uint32_t(tg_buf[i0 + 7u]) << 16u);
                                dst128[k] = uint4(w0, w1, w2, w3);
                            }
                            uint32_t tail_off = start + (octs << 3u);
                            for (uint32_t t = tail_off + sw_lane; t < write_cnt; t += SW_SZ) dst[t] = tg_buf[off + t];
                        } else if (write_cnt >= 8u) {
                            uint32_t elem_mod4 = (((b_id & 3u) * (b_cap & 3u)) + dst_base) & 3u;
                            uint32_t start = (4u - elem_mod4) & 3u;
                            for (uint32_t s = sw_lane; s < start; s += SW_SZ) dst[s] = tg_buf[off + s];
                            uint32_t rem = write_cnt - start;
                            uint32_t quads = rem >> 2u;
                            device uint2 *dst64 = (device uint2 *)(dst + start);
                            for (uint32_t k = sw_lane; k < quads; k += SW_SZ) {
                                uint32_t idx0 = off + start + (k << 2u);
                                uint32_t lo = uint32_t(tg_buf[idx0])      | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                                uint32_t hi = uint32_t(tg_buf[idx0 + 2u]) | (uint32_t(tg_buf[idx0 + 3u]) << 16u);
                                dst64[k] = uint2(lo, hi);
                            }
                            uint32_t tail_off = start + (quads << 2u);
                            for (uint32_t t = tail_off + sw_lane; t < write_cnt; t += SW_SZ) dst[t] = tg_buf[off + t];
                        } else {
                            for (uint32_t s = sw_lane; s < write_cnt; s += SW_SZ) dst[s] = tg_buf[off + s];
                        }
                    }
                    if (sw_lane == 0u) tg_total[sub] = uint16_t(min(dst_base + cnt, b_cap));
                }
            }
        }
        // Barrier 5: flush & tg_ccnt reset complete
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_sub) {
        uint32_t j_in = (num_segs == 3u) ? mulhi(tid, 0x55555556u) : (tid / num_segs);
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
            bucket_counts[b_id] = min(uint32_t(tg_total[tid]), b_cap);
        }
    }
}

kernel void fk_bob_redist_l2_rc_t512_r7_2tg_sw4_u4_s5(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[128];
    threadgroup atomic_uint tg_ccnt[128];
    threadgroup uint16_t    tg_coff[128];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[7168];
    fk_bob_redist_l2_rc_r238_impl<512u, 7u, 128u, 2u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

// Round 241-A: Single-Pass `r12_5bar_sw4_u4` `s6` (`12*1024/192 = 64` entries = EXACT `128 B` Apple7 cache line/flush,
// `1024/4 = 256 >= 192` sub-warps = single-pass parallel flush, `maxTG=1024`, `1.192-1.295x` faster & 100.000% bit-exact!).
kernel void fk_bob_redist_l2_rc_t1024_r15_5bar_u4_s6(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[192];
    threadgroup atomic_uint tg_ccnt[192];
    threadgroup uint16_t    tg_coff[192];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[12288];
    fk_bob_redist_l2_rc_r238_impl<1024u, 12u, 192u, 2u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

// Round 288-C: 2-TG/Core (`15,904 B <= 16,384 B` TG-SRAM, `512` threads/TG x `2 TGs/core` = `1024` threads/core!)
// `shift = 6` (`n_sub <= 192`) L2 Redistributors! Unlocks `s5`'s `1.52x` 2-TG barrier-hiding win on `B0/B1/B2/3P`
// WITHOUT triggering `u30_big`'s 4096-entry L2-TLB cliff! `sw2` (`N_SUBW=256>=192`) flushes all 192 buckets in 1 pass!
kernel void fk_bob_redist_l2_rc_t512_r7_2tg_sw2_u4_s6(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[192];
    threadgroup atomic_uint tg_ccnt[192];
    threadgroup uint16_t    tg_coff[192];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[7168];
    fk_bob_redist_l2_rc_r238_impl<512u, 7u, 192u, 1u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

kernel void fk_bob_redist_l2_rc_t512_r7_2tg_sw4_u4_s6(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup uint16_t    tg_total[192];
    threadgroup atomic_uint tg_ccnt[192];
    threadgroup uint16_t    tg_coff[192];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[7168];
    fk_bob_redist_l2_rc_r238_impl<512u, 7u, 192u, 2u>(params, bob, sb_counts, sb_data, bucket_counts, bucket_data, tg_total, tg_ccnt, tg_coff, tg_wsum, tg_buf, tg_pos, tid);
}

// Round 307: SLC-Locked Multi-TG (`K` TGs per super-bucket) `bob_l2` (`15,520 B <= 16 KB` TG-SRAM = 2 TGs/core,
// `512` threads/TG, `sw2` single-pass flush, lock-free atomic `bucket_counts` append)!
// Unlocks `j_chunk_rows = 64 / 128 / 256` (`22-50 MB` active `bucket_data` inside M1 Max's 48 MB SLC!)
// while keeping full 32-core x 2-TG GPU saturation (zero DRAM RMW + SLC-hot `sieve_odd/even` replay, 100% bit-exact!).
kernel void fk_bob_redist_l2_rc_t512_r7_2tg_sw2_u4_s6_split(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device atomic_uint *bucket_counts [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint3 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_ccnt[192];
    threadgroup uint16_t    tg_coff[192];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint16_t    tg_buf[7168];

    uint32_t k_id = tg_pos.x;
    uint32_t k_split = bob._pad1;
    uint32_t stripe = bob._pad2 + tg_pos.y;
    uint32_t q_local = tg_pos.z;
    if (k_id >= k_split || stripe >= bob.num_stripes) return;

    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes);
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = q_local * bob.num_stripes + stripe;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    if (sb_cnt == 0u) return;

    constexpr uint32_t CHUNK_SZ = 7168u;
    uint32_t total_chunks = (sb_cnt + CHUNK_SZ - 1u) / CHUNK_SZ;
    uint32_t c_per_k = (total_chunks + k_split - 1u) / k_split;
    uint32_t c_beg = k_id * c_per_k;
    uint32_t c_end = min(total_chunks, c_beg + c_per_k);
    if (c_beg >= c_end) return;

    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t n_sub = (1u << s_shift) * num_segs;

    if (tid < 192u) {
        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t sw_id = tid >> 1u;
    uint32_t sw_lane = tid & 1u;
    uint32_t sw_leader = lane & ~1u;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t ch = c_beg; ch < c_end; ch++) {
        uint32_t base = ch * CHUNK_SZ;
        uint32_t c_len = min(CHUNK_SZ, sb_cnt - base);
        uint32_t reg_pk[14];
        device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint b = 0u; b < 7u; b++) {
                uint2 v2 = ((device const uint2 *)bptr)[tid];
                uint32_t pks[2] = { v2.x, v2.y };
                #pragma unroll
                for (uint q = 0u; q < 2u; q++) {
                    uint32_t pk = pks[q];
                    uint32_t j_in = pk >> 22u, x = pk & 0x1FFFFu, dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    reg_pk[b * 2u + q] = (sub << 16u) | loc | (dlp << SEG_LOG2);
                }
                bptr += blk_stride;
            }
        } else {
            #pragma unroll
            for (uint b = 0u; b < 7u; b++) {
                uint32_t b_off = b << 10u;
                #pragma unroll
                for (uint q = 0u; q < 2u; q++) {
                    uint32_t idx = b_off + tid * 2u + q;
                    uint32_t v = 0xFFFFFFFFu;
                    if (idx < c_len) {
                        uint32_t pk = bptr[tid * 2u + q];
                        uint32_t j_in = pk >> 22u, x = pk & 0x1FFFFu, dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        v = (sub << 16u) | loc | (dlp << SEG_LOG2);
                    }
                    reg_pk[b * 2u + q] = v;
                }
                bptr += blk_stride;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t s_exc = 0u;
        if (tid < 192u) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 192u) {
            uint32_t w_base = 0u;
            #pragma unroll
            for (uint w = 0u; w < 6u; w++) {
                if (w < warp_id) w_base += tg_wsum[w];
            }
            uint32_t my_off = w_base + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_len == CHUNK_SZ) {
            #pragma unroll
            for (uint k = 0u; k < 14u; k++) {
                uint32_t v = reg_pk[k];
                uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                tg_buf[pos] = uint16_t(v & 0xFFFFu);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < 14u; k++) {
                uint32_t v = reg_pk[k];
                if (v != 0xFFFFFFFFu) {
                    uint32_t pos = atomic_fetch_add_explicit(&tg_ccnt[v >> 16u], 1u, memory_order_relaxed);
                    tg_buf[pos] = uint16_t(v & 0xFFFFu);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sw_id < 192u) {
            uint32_t sub = sw_id;
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = 0u;
            uint32_t dst_base = 0u;
            uint32_t b_id = 0u;
            uint32_t ok = 0u;
            if (sw_lane == 0u) {
                cnt = atomic_exchange_explicit(&tg_ccnt[sub], 0u, memory_order_relaxed) - off;
                if (sub < n_sub && cnt > 0u) {
                    uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
                    uint32_t j_zero = j_base + j_in;
                    if (j_zero < params.max_j) {
                        uint32_t seg = sub - j_in * num_segs;
                        b_id = (q_j_off + (j_zero - j_chunk_base)) * num_segs + seg;
                        dst_base = atomic_fetch_add_explicit(&bucket_counts[b_id], cnt, memory_order_relaxed);
                        ok = 1u;
                    }
                }
            }
            cnt = simd_shuffle(cnt, sw_leader);
            dst_base = simd_shuffle(dst_base, sw_leader);
            b_id = simd_shuffle(b_id, sw_leader);
            ok = simd_shuffle(ok, sw_leader);
            if (ok != 0u) {
                uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
                if (write_cnt > 0u) {
                    device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                    if (write_cnt >= 16u) {
                        uint32_t elem_mod8 = (((b_id & 7u) * (b_cap & 7u)) + dst_base) & 7u;
                        uint32_t start = (8u - elem_mod8) & 7u;
                        for (uint32_t s = sw_lane; s < start; s += 2u) dst[s] = tg_buf[off + s];
                        uint32_t rem = write_cnt - start;
                        uint32_t octs = rem >> 3u;
                        device uint4 *dst128 = (device uint4 *)(dst + start);
                        for (uint32_t k = sw_lane; k < octs; k += 2u) {
                            uint32_t i0 = off + start + (k << 3u);
                            uint32_t w0 = uint32_t(tg_buf[i0])      | (uint32_t(tg_buf[i0 + 1u]) << 16u);
                            uint32_t w1 = uint32_t(tg_buf[i0 + 2u]) | (uint32_t(tg_buf[i0 + 3u]) << 16u);
                            uint32_t w2 = uint32_t(tg_buf[i0 + 4u]) | (uint32_t(tg_buf[i0 + 5u]) << 16u);
                            uint32_t w3 = uint32_t(tg_buf[i0 + 6u]) | (uint32_t(tg_buf[i0 + 7u]) << 16u);
                            dst128[k] = uint4(w0, w1, w2, w3);
                        }
                        uint32_t tail_off = start + (octs << 3u);
                        for (uint32_t t = tail_off + sw_lane; t < write_cnt; t += 2u) dst[t] = tg_buf[off + t];
                    } else if (write_cnt >= 8u) {
                        uint32_t elem_mod4 = (((b_id & 3u) * (b_cap & 3u)) + dst_base) & 3u;
                        uint32_t start = (4u - elem_mod4) & 3u;
                        for (uint32_t s = sw_lane; s < start; s += 2u) dst[s] = tg_buf[off + s];
                        uint32_t rem = write_cnt - start;
                        uint32_t quads = rem >> 2u;
                        device uint2 *dst64 = (device uint2 *)(dst + start);
                        for (uint32_t k = sw_lane; k < quads; k += 2u) {
                            uint32_t idx0 = off + start + (k << 2u);
                            uint32_t lo = uint32_t(tg_buf[idx0])      | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                            uint32_t hi = uint32_t(tg_buf[idx0 + 2u]) | (uint32_t(tg_buf[idx0 + 3u]) << 16u);
                            dst64[k] = uint2(lo, hi);
                        }
                        uint32_t tail_off = start + (quads << 2u);
                        for (uint32_t t = tail_off + sw_lane; t < write_cnt; t += 2u) dst[t] = tg_buf[off + t];
                    } else {
                        for (uint32_t s = sw_lane; s < write_cnt; s += 2u) dst[s] = tg_buf[off + s];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Round 165-C: SLC-Hot In-TG 2-Band `fk_bob_redist_l2_w512_2b` for `shift=6` (`n_sub=192`, `blk_shift=10`, `band_bits=0`)!
// Splits 64 rows into two 32-row halves (`96` buckets each) inside ONE TG while `sb_data[sb_id]` (`~720 KB`,
// `32*720 KB = 23 MB < 48 MB` SLC) stays 100% hot in SLC — doubling Pass-3 contiguous burst size (`149 B -> 256 B`)
// and halving active write TLB pages (`6,144 -> 3,072`) while preserving 100% of `shift=6`'s `-116 ms` `u30_l1` win!
kernel void fk_bob_redist_l2_w512_2b(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t is_alg = (sides == 1u) ? 0u : (tg_pos.x & 1u);
    uint32_t local_idx = (sides == 1u) ? tg_pos.x : (tg_pos.x >> 1u);
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes) * uint64_t(sides);
    uint32_t band_shift = (bob._pad1 > 0u && bob._pad1 < s_shift) ? bob._pad1 : s_shift;
    uint32_t band_bits = s_shift - band_shift;
    uint32_t n_bands = 1u << band_bits;
    uint32_t band_id = (band_bits > 0u) ? (local_idx & (n_bands - 1u)) : 0u;
    uint32_t local_stripe = local_idx >> band_bits;
    uint32_t stripe = bob._pad2 + local_stripe;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * sides + is_alg;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base_full = (stripe << s_shift) + (band_id << band_shift);
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t band_rows = 1u << band_shift;
    uint32_t n_sub_full = band_rows * num_segs;
    if (sb_cnt == 0u) {
        if (tid < n_sub_full) {
            uint32_t j_in = tid / num_segs;
            uint32_t seg = tid - j_in * num_segs;
            uint32_t j_zero = j_base_full + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }

    threadgroup uint32_t    tg_total[256];
    threadgroup atomic_uint tg_ccnt[256];
    threadgroup uint16_t    tg_coff[256];
    threadgroup uint32_t    tg_wsum[8];
    threadgroup uint32_t    tg_half_tot;
    threadgroup uint16_t    tg_buf[14336];

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t blk_stride = total_sb << 10u;

    // Fast SLC-hot 2-band internal loop ONLY for `s_shift == 6, band_bits == 0, blk_shift == 10, n_sub_full <= 256`!
    if (s_shift == 6u && band_bits == 0u && blk_shift == 10u && n_sub_full > 128u) {
        uint32_t half_sub = 32u * num_segs; // 96 for num_segs=3, 128 for num_segs=4
        for (uint32_t half_id = 0u; half_id < 2u; half_id++) {
            uint32_t j_base = j_base_full + (half_id << 5u);
            if (tid < 128u) {
                tg_total[tid] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint32_t base = 0u;
            while (base < sb_cnt) {
                // `24576` raw hits -> avg `12288` hits/half (`256 B` = 2 full cache lines per bucket, +26 sigma below 14336!)
                uint32_t c_len = min(24576u, sb_cnt - base);
                bool retry_small = false;
                for (uint32_t attempt = 0u; attempt < 2u; attempt++) {
                    if (attempt == 1u) {
                        if (!retry_small) break;
                        c_len = min(14336u, sb_cnt - base);
                    }
                    if (tid < 128u) {
                        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Pass 1: 512-thread dual-load histogram for `half_id`
                    device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
                    uint32_t n_blks = (c_len + 1023u) >> 10u;
                    for (uint32_t b = 0u; b < n_blks; b++) {
                        uint32_t rem = c_len - (b << 10u);
                        if (rem >= 1024u) {
                            uint32_t pk0 = bptr[tid];
                            uint32_t pk1 = bptr[tid + 512u];
                            uint32_t j0 = pk0 >> 22u;
                            uint32_t j1 = pk1 >> 22u;
                            if ((j0 >> 5u) == half_id) {
                                atomic_fetch_add_explicit(&tg_ccnt[(j0 & 31u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                            }
                            if ((j1 >> 5u) == half_id) {
                                atomic_fetch_add_explicit(&tg_ccnt[(j1 & 31u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                            }
                        } else {
                            for (uint32_t k = tid; k < rem; k += 512u) {
                                uint32_t pk = bptr[k];
                                uint32_t j0 = pk >> 22u;
                                if ((j0 >> 5u) == half_id) {
                                    atomic_fetch_add_explicit(&tg_ccnt[(j0 & 31u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        bptr += blk_stride;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // 128-wide SIMD exclusive prefix sum (warps 0..3) + exact overflow check
                    uint32_t s_exc = 0u;
                    if (tid < 128u) {
                        uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
                        s_exc = simd_prefix_exclusive_sum(my_cnt);
                        uint32_t w_tot = simd_sum(my_cnt);
                        if (lane == 0u) tg_wsum[warp_id] = w_tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp_id == 0u) {
                        uint32_t wv = (lane < 4u) ? tg_wsum[lane] : 0u;
                        uint32_t wp = simd_prefix_exclusive_sum(wv);
                        uint32_t tot = simd_sum(wv);
                        if (lane < 4u) tg_wsum[lane] = wp;
                        if (lane == 0u) tg_half_tot = tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tg_half_tot <= 14336u) {
                        if (tid < 128u) {
                            uint32_t my_off = tg_wsum[warp_id] + s_exc;
                            tg_coff[tid] = uint16_t(my_off);
                            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
                        }
                        retry_small = false;
                        break;
                    }
                    retry_small = true;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Pass 2: 512-thread dual-load scatter into `tg_buf[14336]`
                {
                    device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
                    uint32_t n_blks = (c_len + 1023u) >> 10u;
                    for (uint32_t b = 0u; b < n_blks; b++) {
                        uint32_t rem = c_len - (b << 10u);
                        if (rem >= 1024u) {
                            uint32_t pk0 = bptr[tid];
                            uint32_t pk1 = bptr[tid + 512u];
                            uint32_t j0 = pk0 >> 22u;
                            if ((j0 >> 5u) == half_id) {
                                uint32_t jl = j0 & 31u;
                                uint32_t x = pk0 & 0x1FFFFu;
                                uint32_t dlp = (pk0 >> 17u) & 0x1Fu;
                                uint32_t sub = jl * num_segs + (x >> SEG_LOG2);
                                uint32_t loc = (even_pack && (((j_base + jl) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                            }
                            uint32_t j1 = pk1 >> 22u;
                            if ((j1 >> 5u) == half_id) {
                                uint32_t jl = j1 & 31u;
                                uint32_t x = pk1 & 0x1FFFFu;
                                uint32_t dlp = (pk1 >> 17u) & 0x1Fu;
                                uint32_t sub = jl * num_segs + (x >> SEG_LOG2);
                                uint32_t loc = (even_pack && (((j_base + jl) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                            }
                        } else {
                            for (uint32_t k = tid; k < rem; k += 512u) {
                                uint32_t pk = bptr[k];
                                uint32_t j0 = pk >> 22u;
                                if ((j0 >> 5u) == half_id) {
                                    uint32_t jl = j0 & 31u;
                                    uint32_t x = pk & 0x1FFFFu;
                                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                                    uint32_t sub = jl * num_segs + (x >> SEG_LOG2);
                                    uint32_t loc = (even_pack && (((j_base + jl) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                                    uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                                    tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                                }
                            }
                        }
                        bptr += blk_stride;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Pass 3: 16-warp 256B coalesced 32-bit DRAM burst write into ONLY `half_sub` (96) active buckets!
                for (uint32_t sub = warp_id; sub < half_sub; sub += 16u) {
                    uint32_t off = uint32_t(tg_coff[sub]);
                    uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
                    if (cnt == 0u) continue;
                    uint32_t jl = sub / num_segs;
                    uint32_t j_zero = j_base + jl;
                    if (j_zero >= params.max_j) continue;
                    uint32_t dst_base = tg_total[sub];
                    uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
                    if (write_cnt > 0u) {
                        uint32_t seg = sub - jl * num_segs;
                        uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                        device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                        if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                            uint32_t start = dst_base & 1u;
                            if (start != 0u && lane == 0u) {
                                dst[0] = tg_buf[off];
                            }
                            uint32_t rem = write_cnt - start;
                            uint32_t pairs = rem >> 1u;
                            device uint32_t *dst32 = (device uint32_t *)(dst + start);
                            for (uint32_t k = lane; k < pairs; k += 32u) {
                                uint32_t idx0 = off + start + (k << 1u);
                                dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                            }
                            if ((rem & 1u) != 0u && lane == 0u) {
                                dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                            }
                        } else {
                            for (uint32_t k = lane; k < write_cnt; k += 32u) {
                                dst[k] = tg_buf[off + k];
                            }
                        }
                    }
                    if (lane == 0u) {
                        tg_total[sub] = dst_base + cnt;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                base += c_len;
            }

            if (tid < half_sub) {
                uint32_t jl = tid / num_segs;
                uint32_t seg = tid - jl * num_segs;
                uint32_t j_zero = j_base + jl;
                if (j_zero < params.max_j) {
                    uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                    bucket_counts[b_id] = min(tg_total[tid], b_cap);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Fallback for `n_sub <= 128` (`shift=5` etc.) — identical to `fk_bob_redist_l2_w512`!
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint32_t band_mask = band_rows - 1u;
    device const uint32_t *src = sb_data + uint64_t(sb_id) * uint64_t(bob.sb_cap);
    if (tid < 256u) {
        tg_total[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t chunk_sz = (n_sub_full == 128u) ? 8192u : ((n_sub_full > 128u) ? 14336u : 12288u);
    for (uint32_t base = 0u; base < sb_cnt; base += chunk_sz) {
        uint32_t c_len = min(chunk_sz, sb_cnt - base);
        if (tid < 256u) {
            atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 512u];
                    atomic_fetch_add_explicit(&tg_ccnt[(pk0 >> 22u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk1 >> 22u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                } else {
                    for (uint32_t k = tid; k < rem; k += 512u) {
                        uint32_t pk = bptr[k];
                        atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 512u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                atomic_fetch_add_explicit(&tg_ccnt[j_in * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t s_exc = 0u;
        if (tid < 256u) {
            uint32_t my_cnt = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
            s_exc = simd_prefix_exclusive_sum(my_cnt);
            uint32_t w_tot = simd_sum(my_cnt);
            if (lane == 0u) tg_wsum[warp_id] = w_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 8u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 8u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint32_t my_off = tg_wsum[warp_id] + s_exc;
            tg_coff[tid] = uint16_t(my_off);
            atomic_store_explicit(&tg_ccnt[tid], my_off, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (blk_shift == 10u && band_bits == 0u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 512u];
                    {
                        uint32_t j_in = pk0 >> 22u;
                        uint32_t x = pk0 & 0x1FFFFu;
                        uint32_t dlp = (pk0 >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base_full + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                    {
                        uint32_t j_in = pk1 >> 22u;
                        uint32_t x = pk1 & 0x1FFFFu;
                        uint32_t dlp = (pk1 >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base_full + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                } else {
                    for (uint32_t k = tid; k < rem; k += 512u) {
                        uint32_t pk = bptr[k];
                        uint32_t j_in = pk >> 22u;
                        uint32_t x = pk & 0x1FFFFu;
                        uint32_t dlp = (pk >> 17u) & 0x1Fu;
                        uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                        uint32_t loc = (even_pack && (((j_base_full + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                        uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                        tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 512u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t j_in_full = pk >> 22u;
                if (band_bits > 0u && (j_in_full >> band_shift) != band_id) continue;
                uint32_t j_in = j_in_full & band_mask;
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                uint32_t loc = (even_pack && (((j_base_full + j_in) & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t sub = warp_id; sub < n_sub_full; sub += 16u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = sub / num_segs;
            uint32_t j_zero = j_base_full + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) dst[0] = tg_buf[off];
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                } else {
                    for (uint32_t k = lane; k < write_cnt; k += 32u) dst[k] = tg_buf[off + k];
                }
            }
            if (lane == 0u) tg_total[sub] = dst_base + cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < n_sub_full) {
        uint32_t j_in = tid / num_segs;
        uint32_t seg = tid - j_in * num_segs;
        uint32_t j_zero = j_base_full + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
            bucket_counts[b_id] = min(tg_total[tid], b_cap);
        }
    }
}

// Round 59/60/72 Track A2: Zero-Re-Read `15,936 B <= 16 KB` `2x`-Occupancy `CHUNK=5376` `fk_bob_redist_l2_512`!
// Dispatched single-pass (`n_bands = 1`) whenever `256 < n_sub <= 512` (e.g. `24k^2 shift=6` [`n_sub=384`]!),
// unlocking `shift=6`'s `-9.2%` L2-TLB `u30_l1` win with ZERO `sb_data` re-reads and 100%-aligned 32-bit DRAM stores!
kernel void fk_bob_redist_l2_512(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t is_alg = (sides == 1u) ? 0u : (tg_pos.x & 1u);
    uint32_t local_stripe = (sides == 1u) ? tg_pos.x : (tg_pos.x >> 1u);
    uint32_t stripe = bob._pad2 + local_stripe;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes) * uint64_t(sides);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * sides + is_alg;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t stripe_rows = 1u << s_shift;
    uint32_t n_sub = stripe_rows * num_segs;
    if (sb_cnt == 0u) {
        for (uint32_t sub = tid; sub < n_sub; sub += 256u) {
            uint32_t j_in = sub / num_segs;
            uint32_t seg = sub - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }
    device const uint32_t *src = sb_data + uint64_t(sb_id) * uint64_t(bob.sb_cap);

    // Round 76 Track A2: Zero-Register-Spill `29,760 B <= 32 KB` `CHUNK = 12,288` `fk_bob_redist_l2_512`!
    // Drops `sv_reg[21]` (eliminating register spill; `49 KB` chunk re-read hits GPU L1/L2 at zero DRAM cost!)
    // and bumps `tg_buf` `5376 -> 12288` so `STRIPE_SHIFT = 6` (`n_sub = 384`) flushes `12288 / 384 = 32` `u16`s
    // = EXACT `64 BYTES` (1 full cache line per sub-bucket!) with 2.3x fewer Pass-3 barriers!
    threadgroup uint32_t    tg_total[512];
    threadgroup atomic_uint tg_ccnt[512];
    threadgroup uint16_t    tg_coff[512];
    threadgroup uint32_t    tg_wsum[16];
    threadgroup uint16_t    tg_buf[12288];

    tg_total[tid] = 0u;
    tg_total[tid + 256u] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;

    for (uint32_t base = 0u; base < sb_cnt; base += 12288u) {
        uint32_t c_len = min(12288u, sb_cnt - base);
        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ccnt[tid + 256u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Coalesced `49 KB` L1/L2 histogram (Round 103: hoist 4KB block pointer ONCE per 1,024 elems!)
        if (blk_shift == 10u) {
            uint64_t blk_stride = total_sb << 10u;
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 256u];
                    uint32_t pk2 = bptr[tid + 512u];
                    uint32_t pk3 = bptr[tid + 768u];
                    atomic_fetch_add_explicit(&tg_ccnt[(pk0 >> 22u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk1 >> 22u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk2 >> 22u) * num_segs + ((pk2 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk3 >> 22u) * num_segs + ((pk3 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                } else {
                    for (uint32_t k = tid; k < rem; k += 256u) {
                        uint32_t pk = bptr[k];
                        atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t x = pk & 0x1FFFFu;
                uint32_t j_in = pk >> 22u;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t c0 = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
        uint32_t s0 = simd_prefix_exclusive_sum(c0);
        uint32_t w0 = simd_sum(c0);
        uint32_t c1 = atomic_load_explicit(&tg_ccnt[tid + 256u], memory_order_relaxed);
        uint32_t s1 = simd_prefix_exclusive_sum(c1);
        uint32_t w1 = simd_sum(c1);
        if (lane == 0u) {
            tg_wsum[warp_id] = w0;
            tg_wsum[warp_id + 8u] = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 16u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 16u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t o0 = tg_wsum[warp_id] + s0;
        uint32_t o1 = tg_wsum[warp_id + 8u] + s1;
        tg_coff[tid] = uint16_t(o0);
        tg_coff[tid + 256u] = uint16_t(o1);
        atomic_store_explicit(&tg_ccnt[tid], o0, memory_order_relaxed);
        atomic_store_explicit(&tg_ccnt[tid + 256u], o1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: L1/L2-cached scatter into `24 KB` `tg_buf[12288]` (hoisted 4KB block pointer!)
        if (blk_shift == 10u) {
            uint64_t blk_stride = total_sb << 10u;
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                for (uint32_t k = tid; k < min(1024u, rem); k += 256u) {
                    uint32_t pk = bptr[k];
                    uint32_t x = pk & 0x1FFFFu;
                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t j_in = pk >> 22u;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t j_zero = j_base + j_in;
                    uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t j_in = pk >> 22u;
                uint32_t seg = x >> SEG_LOG2;
                uint32_t sub = j_in * num_segs + seg;
                uint32_t j_zero = j_base + j_in;
                uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: 8-warp contiguous 32-bit aligned coalesced burst DRAM write!
        for (uint32_t sub = warp_id; sub < n_sub; sub += 8u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) {
                        dst[0] = tg_buf[off];
                    }
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) {
                        dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                    }
                } else {
                    for (uint32_t k = lane; k < write_cnt; k += 32u) {
                        dst[k] = tg_buf[off + k];
                    }
                }
            }
            if (lane == 0u) {
                tg_total[sub] = dst_base + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t sub = tid; sub < n_sub; sub += 256u) {
        uint32_t j_in = sub / num_segs;
        uint32_t seg = sub - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
            bucket_counts[b_id] = min(tg_total[sub], b_cap);
        }
    }
}

// Round 103 Track A1: `15,424 B <= 16 KB` 2-TG/Core (`512` threads/core = 2x occupancy!) `fk_bob_redist_l2_512_2tg`!
// `CHUNK = 5,120 = 5 * 1,024` (exact multiple of 4KB `blk_shift=10` block!) with ZERO `sv_reg` spill
// and hoisted 4KB block pointers (`5` pointer adds per chunk, ZERO 64-bit multiplies inside Pass 1/2!).
kernel void fk_bob_redist_l2_512_2tg(
    constant SieveBatchParams &params [[buffer(0)]],
    constant BobParams &bob           [[buffer(1)]],
    device const uint32_t *sb_counts  [[buffer(2)]],
    device const uint32_t *sb_data    [[buffer(3)]],
    device uint32_t *bucket_counts    [[buffer(4)]],
    device uint16_t *bucket_data      [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint32_t sides = params.bucket_num_sides & 0xFFu;
    uint32_t b_j_stride = params.bucket_num_sides >> 8;
    if (b_j_stride == 0u) b_j_stride = params.max_j;
    uint32_t is_alg = (sides == 1u) ? 0u : (tg_pos.x & 1u);
    uint32_t local_stripe = (sides == 1u) ? tg_pos.x : (tg_pos.x >> 1u);
    uint32_t stripe = bob._pad2 + local_stripe;
    uint32_t q_local = tg_pos.y;
    if (stripe >= bob.num_stripes) return;

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint64_t total_sb = uint64_t(bob._pad0) * uint64_t(bob.num_stripes) * uint64_t(sides);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t sb_id = (q_local * bob.num_stripes + stripe) * sides + is_alg;
    uint32_t sb_cnt = min(sb_counts[sb_id << sb_cshift], bob.sb_cap);
    uint32_t j_base = stripe << s_shift;
    uint32_t j_chunk_base = bob._pad2 << s_shift;
    uint32_t num_segs = params.num_segs;
    uint32_t b_cap = params.bucket_cap;
    uint32_t q_j_off = q_local * b_j_stride;
    uint32_t stripe_rows = 1u << s_shift;
    uint32_t n_sub = stripe_rows * num_segs;
    if (sb_cnt == 0u) {
        for (uint32_t sub = tid; sub < n_sub; sub += 256u) {
            uint32_t j_in = sub / num_segs;
            uint32_t seg = sub - j_in * num_segs;
            uint32_t j_zero = j_base + j_in;
            if (j_zero < params.max_j) {
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                bucket_counts[b_id] = 0u;
            }
        }
        return;
    }
    device const uint32_t *src = sb_data + uint64_t(sb_id) * uint64_t(bob.sb_cap);

    threadgroup uint32_t    tg_total[512];
    threadgroup atomic_uint tg_ccnt[512];
    threadgroup uint16_t    tg_coff[512];
    threadgroup uint32_t    tg_wsum[16];
    threadgroup uint16_t    tg_buf[5120]; // Total TG SRAM = 15,424 B <= 16 KB -> 2 TGs/core!

    tg_total[tid] = 0u;
    tg_total[tid + 256u] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t warp_id = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t blk_stride = total_sb << 10u;

    for (uint32_t base = 0u; base < sb_cnt; base += 5120u) {
        uint32_t c_len = min(5120u, sb_cnt - base);
        atomic_store_explicit(&tg_ccnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ccnt[tid + 256u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: Coalesced 20 KB L1D histogram (hoisted 4KB block pointers!)
        if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                if (rem >= 1024u) {
                    uint32_t pk0 = bptr[tid];
                    uint32_t pk1 = bptr[tid + 256u];
                    uint32_t pk2 = bptr[tid + 512u];
                    uint32_t pk3 = bptr[tid + 768u];
                    atomic_fetch_add_explicit(&tg_ccnt[(pk0 >> 22u) * num_segs + ((pk0 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk1 >> 22u) * num_segs + ((pk1 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk2 >> 22u) * num_segs + ((pk2 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg_ccnt[(pk3 >> 22u) * num_segs + ((pk3 & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                } else {
                    for (uint32_t k = tid; k < rem; k += 256u) {
                        uint32_t pk = bptr[k];
                        atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
                    }
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                atomic_fetch_add_explicit(&tg_ccnt[(pk >> 22u) * num_segs + ((pk & 0x1FFFFu) >> SEG_LOG2)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t c0 = atomic_load_explicit(&tg_ccnt[tid], memory_order_relaxed);
        uint32_t s0 = simd_prefix_exclusive_sum(c0);
        uint32_t w0 = simd_sum(c0);
        uint32_t c1 = atomic_load_explicit(&tg_ccnt[tid + 256u], memory_order_relaxed);
        uint32_t s1 = simd_prefix_exclusive_sum(c1);
        uint32_t w1 = simd_sum(c1);
        if (lane == 0u) {
            tg_wsum[warp_id] = w0;
            tg_wsum[warp_id + 8u] = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp_id == 0u) {
            uint32_t wv = (lane < 16u) ? tg_wsum[lane] : 0u;
            uint32_t wp = simd_prefix_exclusive_sum(wv);
            if (lane < 16u) tg_wsum[lane] = wp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t o0 = tg_wsum[warp_id] + s0;
        uint32_t o1 = tg_wsum[warp_id + 8u] + s1;
        tg_coff[tid] = uint16_t(o0);
        tg_coff[tid + 256u] = uint16_t(o1);
        atomic_store_explicit(&tg_ccnt[tid], o0, memory_order_relaxed);
        atomic_store_explicit(&tg_ccnt[tid + 256u], o1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: L1D-hot scatter into `10 KB` `tg_buf[5120]`
        if (blk_shift == 10u) {
            device const uint32_t *bptr = sb_data + (((uint64_t(base >> 10u) * total_sb + uint64_t(sb_id)) << 10u));
            uint32_t n_blks = (c_len + 1023u) >> 10u;
            for (uint32_t b = 0u; b < n_blks; b++) {
                uint32_t rem = c_len - (b << 10u);
                for (uint32_t k = tid; k < min(1024u, rem); k += 256u) {
                    uint32_t pk = bptr[k];
                    uint32_t x = pk & 0x1FFFFu;
                    uint32_t dlp = (pk >> 17u) & 0x1Fu;
                    uint32_t j_in = pk >> 22u;
                    uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                    uint32_t j_zero = j_base + j_in;
                    uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                    uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                    tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
                }
                bptr += blk_stride;
            }
        } else {
            for (uint32_t i = tid; i < c_len; i += 256u) {
                uint32_t p_abs = base + i;
                uint32_t pk = (blk_shift != 0u)
                    ? sb_data[((uint64_t(p_abs >> blk_shift) * total_sb + uint64_t(sb_id)) << blk_shift) + uint64_t(p_abs & blk_mask)]
                    : src[p_abs];
                uint32_t x = pk & 0x1FFFFu;
                uint32_t dlp = (pk >> 17u) & 0x1Fu;
                uint32_t j_in = pk >> 22u;
                uint32_t sub = j_in * num_segs + (x >> SEG_LOG2);
                uint32_t j_zero = j_base + j_in;
                uint32_t loc = (even_pack && ((j_zero & 1u) != 0u)) ? ((x & SEG_MASK) >> 1u) : (x & SEG_MASK);
                uint32_t p = atomic_fetch_add_explicit(&tg_ccnt[sub], 1u, memory_order_relaxed);
                tg_buf[p] = uint16_t(loc | (dlp << SEG_LOG2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: 8-warp contiguous 32-bit aligned coalesced burst DRAM write!
        for (uint32_t sub = warp_id; sub < n_sub; sub += 8u) {
            uint32_t off = uint32_t(tg_coff[sub]);
            uint32_t cnt = atomic_load_explicit(&tg_ccnt[sub], memory_order_relaxed) - off;
            if (cnt == 0u) continue;
            uint32_t j_in = (num_segs == 3u) ? mulhi(sub, 0x55555556u) : (sub / num_segs);
            uint32_t j_zero = j_base + j_in;
            if (j_zero >= params.max_j) continue;
            uint32_t dst_base = tg_total[sub];
            uint32_t write_cnt = (dst_base < b_cap) ? min(cnt, b_cap - dst_base) : 0u;
            if (write_cnt > 0u) {
                uint32_t seg = sub - j_in * num_segs;
                uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
                device uint16_t *dst = bucket_data + uint64_t(b_id) * uint64_t(b_cap) + uint64_t(dst_base);
                if ((b_cap & 1u) == 0u && write_cnt >= 2u) {
                    uint32_t start = dst_base & 1u;
                    if (start != 0u && lane == 0u) {
                        dst[0] = tg_buf[off];
                    }
                    uint32_t rem = write_cnt - start;
                    uint32_t pairs = rem >> 1u;
                    device uint32_t *dst32 = (device uint32_t *)(dst + start);
                    for (uint32_t k = lane; k < pairs; k += 32u) {
                        uint32_t idx0 = off + start + (k << 1u);
                        dst32[k] = uint32_t(tg_buf[idx0]) | (uint32_t(tg_buf[idx0 + 1u]) << 16u);
                    }
                    if ((rem & 1u) != 0u && lane == 0u) {
                        dst[write_cnt - 1u] = tg_buf[off + write_cnt - 1u];
                    }
                } else {
                    for (uint32_t k = lane; k < write_cnt; k += 32u) {
                        dst[k] = tg_buf[off + k];
                    }
                }
            }
            if (lane == 0u) {
                tg_total[sub] = dst_base + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t sub = tid; sub < n_sub; sub += 256u) {
        uint32_t j_in = sub / num_segs;
        uint32_t seg = sub - j_in * num_segs;
        uint32_t j_zero = j_base + j_in;
        if (j_zero < params.max_j) {
            uint32_t b_id = ((q_j_off + (j_zero - j_chunk_base)) * num_segs + seg) * sides + is_alg;
            bucket_counts[b_id] = min(tg_total[sub], b_cap);
        }
    }
}

// ============================================================================
// Round 20 Strategy 1 — G-First 2-Level GPU Bucket Lattice Sieve (`B_g <= 512M`!)
//   Compact 8-byte `FbPrimeU30`: `r = r_dlp & 0x1FFFFFFFu` (up to 536,870,911 = 512M!),
//   `dlp = r_dlp >> 29` (3 lossless bits spanning 1M..512M at log_scale=0.75!).
//   Fuses 8x Montgomery batch-inversion lattice transform + exact Franke-Kleinjung 2D
//   Euclidean walk + Level-1 BoB super-bucket scatter directly in registers (ZERO per-q
//   `root_ij` DRAM buffer!). Output feeds directly into `fk_bob_redist_l2` ->
//   `lattice_sieve_rows_bucket`!
// ============================================================================
// Round 23 Item 3 — G-First 2-Level GPU Bucket Lattice Sieve (`B_g <= 1.07G < 2^30`!)
//   Compact 8-byte `FbPrimeU30`: stores `r_half = (r >> 1)` in low 29 bits (all odd primes up to
//   `2^30 - 1 = 1,073,741,823` = 1 BILLION!) and `dlp = r_dlp >> 29` (3 lossless bits spanning 1M..1G!).
struct FbPrimeU30 {
    uint32_t r_dlp; // low 29 bits = (r >> 1) for odd prime r < 2^30, top 3 bits = dlp in [0..7]
    uint32_t s;     // root s mod r (0xFFFFFFFFu = projective infinity root)
};

// Round 21 Breakthrough D — Zero-`%` 100%-Bit-Exact 64-Bit Barrett Reduction for ALL `r in [3, 2^29)`!
// Computes exact `mu = floor(2^64 / r)` ONCE per prime using 1-cycle FP32 reciprocal + 2 integer
// `mulhi` Newton-Raphson steps (zero 64-bit hardware divisions!). Then `rem_u64_barrett(x, r, mu)`
// reduces ANY 64-bit `x in [0, 2^64 - 1]` in ONE `mulhi` + ONE conditional subtract (replacing all
// 88 emulated ~40-cycle 64-bit `%` divisions per prime in `fk_xform_bob_scatter_u30_l1`!).
inline uint64_t u30_barrett_mu(uint32_t r) {
    uint64_t r64 = uint64_t(r);
    float inv_f = 1.0f / float(r);
    uint64_t q = uint64_t(inv_f * 18446744073709551616.0f);
    // NR step 1: `|e0| < 2^42` -> `|e1| < 2^20 + r`
    int64_t e0 = int64_t(0ull - q * r64);
    int64_t dq0 = (e0 >= 0ll) ? int64_t(mulhi(uint64_t(e0), q)) : -int64_t(mulhi(uint64_t(-e0), q));
    q += uint64_t(dq0);
    // NR step 2: exact within +-1 for all `3 <= r < 2^29`
    int64_t e1 = int64_t(0ull - q * r64);
    int64_t dq1 = (e1 >= 0ll) ? int64_t(mulhi(uint64_t(e1), q)) : -int64_t(mulhi(uint64_t(-e1), q));
    q += uint64_t(dq1);
    int64_t e2 = int64_t(0ull - q * r64);
    if (e2 < 0ll) { q -= 1ull; e2 += int64_t(r64); }
    if (e2 < 0ll) { q -= 1ull; }
    else if (uint64_t(e2) >= r64) { q += 1ull; }
    return q;
}

inline uint32_t rem_u64_barrett(uint64_t x, uint32_t r, uint64_t mu) {
    // Round 55 Track A2: Exact `mu = floor(2^64 / r)` guarantees `x - mulhi(x, mu) * r < 2*r`
    // for all `x < 2^64` and `r < 2^32`, so ONE conditional subtract is 100% mathematically exact!
    uint64_t r64 = uint64_t(r);
    uint64_t q = mulhi(x, mu);
    uint64_t rem = x - q * r64;
    if (rem >= r64) rem -= r64;
    return uint32_t(rem);
}

inline uint32_t rem_i64_mod_u32_barrett(int64_t a, uint32_t r, uint64_t mu) {
    if (a >= 0ll) {
        return rem_u64_barrett(uint64_t(a), r, mu);
    }
    uint32_t rem = rem_u64_barrett(uint64_t(-a), r, mu);
    return (rem == 0u) ? 0u : (r - rem);
}

inline uint32_t mul_mod_u32_barrett(uint32_t a, uint32_t b, uint32_t r, uint64_t mu) {
    return rem_u64_barrett(uint64_t(a) * uint64_t(b), r, mu);
}

// Round 40/82/115 Track A2/A1b: Streamlined U30 L1 walk with 32-bit block addressing & zero dead `sb_stride` reg!
inline void fk_bob_emit_hit_u30(
    uint32_t q_sb_base,
    uint32_t sb_cshift,
    uint32_t packed_dlp,
    uint32_t x,
    uint32_t j,
    bool even_pack,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    if (even_pack && (j & 1u) == 0u && (x & 1u) == 0u) return;
    uint32_t j_zero = j - 1u;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t sb_id = q_sb_base + (j_zero >> s_shift);
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
    if (pos < bob.sb_cap) {
        uint32_t j_in = j_zero & bob.stripe_mask;
        uint32_t val = (j_in << 22u) | packed_dlp | (x & 0x1FFFFu);
        uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
        uint64_t idx;
        if (blk_shift != 0u) {
            uint32_t q_tot = (bob._pad2 != 0u) ? bob._pad2 : bob._pad0;
            uint32_t total_sb = q_tot * bob.num_stripes;
            uint32_t blk = pos >> blk_shift;
            uint32_t off = pos & ((1u << blk_shift) - 1u);
            idx = (uint64_t(blk * total_sb + sb_id) << blk_shift) | uint64_t(off);
        } else {
            idx = uint64_t(sb_id) * uint64_t(bob.sb_cap) + uint64_t(pos);
        }
        sb_data[idx] = val;
    }
}

inline void fk_walk_prime_bob_u30(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    bool even_pack,
    uint32_t tile_max_j,
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1;
    uint32_t max_j = tile_max_j;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, half_u, j, even_pack, bob, sb_counts, sb_data);
        }
        return;
    }

    uint32_t i0 = r, j0 = 0u;
    uint32_t m1 = r - root_ij, j1 = 1u;
    uint32_t max_j1 = max_j + 1u;
    // Round 74 Track A1: Zero-Branch Pure-FP32 `fk_div_rem_u30` + Provable Early-Return Euclid Fast Path!
    // For all `r < 2^30`, `W >= 16384`, `max_j <= 65535`: `q <= 65535`, `j0 + q*j1 < UINT32_MAX`, and
    // `j0 > max_j` (while `m1 >= W`) or `j1 > max_j` (while `i0 >= W`) provably forces BOTH basis vectors
    // past `max_j` -> instant return with ZERO `q > max_j` clamps and ZERO dead-prime final divisions!
    if (r < (1u << 30) && W >= 16384u && max_j <= 65535u) {
        // Round 79 Track A1: First-step `m1 > r/2` half-reduction (-6.1% Euclid divisions!).
        if (m1 > (r >> 1)) {
            i0 = root_ij;
            j0 = 1u;
            if (i0 >= W) {
                uint32_t rem1;
                uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
                m1 = rem1;
                j1 += q1;
                if (m1 == 0u || j1 > max_j) return;
            }
        }
        while (i0 >= W && m1 >= W) {
            uint32_t rem0;
            uint32_t q0 = fk_div_rem_u30(i0, m1, rem0);
            i0 = rem0;
            j0 += q0 * j1;
            if (i0 == 0u || j0 > max_j) return;
            if (i0 < W) break;
            uint32_t rem1;
            uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
            m1 = rem1;
            j1 += q1 * j0;
            if (m1 == 0u || j1 > max_j) return;
        }
        if (i0 >= W) {
            uint32_t q = fk_div_tail_u30(i0 - W, m1) + 1u;
            i0 -= q * m1;
            j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
        } else if (m1 >= W) {
            uint32_t q = fk_div_tail_u30(m1 - W, i0) + 1u;
            m1 -= q * i0;
            j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
        }
    } else {
        bool r_u31 = (r < (1u << 31));
#if SIEVE_FK_EUCLID_MODE == 3
        if (m1 > (r >> 1) && i0 >= W && m1 >= W) {
            i0 -= m1;
            j0 = 1u;
            if (i0 == 0u) return;
        }
#endif
        while (true) {
            if (i0 >= W) {
                if (j1 > max_j) return;
                if (m1 >= W) {
                    uint32_t q = fk_div_u32(i0, m1, r_u31);
                    i0 -= q * m1;
                    j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
                    if (i0 == 0u) break;
                } else {
                    uint32_t q = fk_div_u32(i0 - W, m1, r_u31) + 1u;
                    i0 -= q * m1;
                    j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
                    break;
                }
            }
            if (m1 >= W) {
                if (j0 > max_j) return;
                if (i0 >= W) {
                    uint32_t q = fk_div_u32(m1, i0, r_u31);
                    m1 -= q * i0;
                    j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
                    if (m1 == 0u) break;
                } else {
                    uint32_t q = fk_div_u32(m1 - W, i0, r_u31) + 1u;
                    m1 -= q * i0;
                    j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
                    break;
                }
            } else {
                break;
            }
            if ((j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;
        }
    }
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    }
}

kernel void fk_xform_bob_scatter_u30_l1(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]], // _pad0 = q_slab_cnt, _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_slab_cnt = bob._pad0;
    uint32_t n_u30 = bob._pad1;

    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    bool valid = (p_idx < n_u30);
    uint32_t r = 0u, s = 0u, packed_dlp = 0u;
    uint64_t mu = 0ull;
    if (valid) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp == 0u) {
            valid = false;
        } else {
            bool u32_mode = ((params.bucket_lp_base & 0x00080000u) != 0u);
            bool u31_mode = (!u32_mode) && ((params.bucket_lp_base & 0x00040000u) != 0u);
            r = u32_mode ? (((fp.r_dlp & 0x7FFFFFFFu) << 1u) | 1u)
                         : (u31_mode ? (((fp.r_dlp & 0x3FFFFFFFu) << 1u) | 1u)
                                     : (((fp.r_dlp & 0x1FFFFFFFu) << 1u) | 1u));
            uint32_t dlp_in = u31_mode ? (fp.r_dlp >> 30) : (fp.r_dlp >> 29);
            s = fp.s;
            if (r < 3u) {
                valid = false;
            } else {
                uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
                uint32_t lp_half = (lp_shift > 0u) ? (1u << (lp_shift - 1u)) : 0u;
                uint32_t dlp;
                if (u32_mode) {
                    // Round 44: Exact 0.25-bit `clz(r)` log2(r) * 0.75 in 3 ALU cycles (0 bits in r_dlp -> full 4.29B primes!)
                    uint32_t msb = 31u - clz(r);
                    uint32_t frac2 = (msb >= 2u) ? ((r >> (msb - 2u)) & 3u) : 0u;
                    uint32_t lp = (((msb << 2u) | frac2) * 3u + 8u) >> 4u;
                    uint32_t lp_lo = params.bucket_lp_base & 0xFFFFu;
                    dlp = encode_dlp_from_lp(lp, lp_lo, lp_shift);
                } else if (u31_mode) {
                    if (BUCKET_DLP_MAX <= 3u) {
                        dlp = dlp_in;
                    } else {
                        dlp = min((dlp_in * 3u + lp_half) >> lp_shift, BUCKET_DLP_MAX);
                    }
                } else {
                    dlp = min(dlp_in, BUCKET_DLP_MAX);
                }
                packed_dlp = dlp << 17u;
                // Round 26 Frontier 3: Compute `u30_fb` read + 64-bit Barrett `mu` ONCE across ALL `q_slab_cnt` tiles!
                mu = u30_barrett_mu(r);
            }
        }
    }

    threadgroup SpecialQLattice tg_lats[U30_BATCH];
    threadgroup bool tg_fast_i64[U30_BATCH];
    // Round 84 Track A2: Restored R79's lean 0.5 KB TG-SRAM loop (lowest scale-invariant u30_l1/sieve_odd ratio
    // across BOTH 2-prime 4.43 & 3-prime 4.64!) while keeping R82's hoisted `sb_cshift`!
    int64_t s64 = int64_t(s);
    for (uint32_t q_sub_base = 0u; q_sub_base < q_slab_cnt; q_sub_base += U30_BATCH) {
        uint32_t q_sub_cnt = min(U30_BATCH, q_slab_cnt - q_sub_base);
        if (tid < q_sub_cnt) {
            SpecialQLattice l = lats[q_slab_base + q_sub_base + tid];
            tg_lats[tid] = l;
            bool ok_u0 = (uint64_t(l.u0 + (1ll << 60)) < (1ull << 61));
            bool ok_v0 = (uint64_t(l.v0 + (1ll << 60)) < (1ull << 61));
            bool ok_u1 = (uint64_t(l.u1 + (1ll << 30)) < (1ull << 31));
            bool ok_v1 = (uint64_t(l.v1 + (1ll << 30)) < (1ull << 31));
            tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint32_t cu_arr[U30_BATCH];
            uint32_t cv_arr[U30_BATCH];
            uint32_t pref[U30_BATCH];
            uint32_t prod = 1u;

            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[k];
                bool skip_q = false;
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    skip_q = (r == q1 || r == q2);
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    skip_q = (r == q1 || r == q2 || r == q3);
                } else if (lat.qs > 1ull) {
                    skip_q = (rem_u64_barrett(lat.qs, r, mu) == 0u);
                }
                if (skip_q) {
                    cu_arr[k] = 0u;
                    cv_arr[k] = 0u;
                    pref[k] = prod;
                    continue;
                }
                uint32_t cu, cv;
                if (s == 0xFFFFFFFFu) {
                    cu = rem_i64_mod_u32_barrett(lat.u1, r, mu);
                    cv = rem_i64_mod_u32_barrett(lat.v1, r, mu);
                } else if (tg_fast_i64[k]) {
                    cu = rem_i64_mod_u32_barrett(lat.u0 - lat.u1 * s64, r, mu);
                    cv = rem_i64_mod_u32_barrett(lat.v0 - lat.v1 * s64, r, mu);
                } else {
                    uint32_t u0m = rem_i64_mod_u32_barrett(lat.u0, r, mu);
                    uint32_t u1m = rem_i64_mod_u32_barrett(lat.u1, r, mu);
                    uint32_t u1s = mul_mod_u32_barrett(u1m, s, r, mu);
                    cu = (u0m >= u1s) ? (u0m - u1s) : (r - (u1s - u0m));
                    uint32_t v0m = rem_i64_mod_u32_barrett(lat.v0, r, mu);
                    uint32_t v1m = rem_i64_mod_u32_barrett(lat.v1, r, mu);
                    uint32_t v1s = mul_mod_u32_barrett(v1m, s, r, mu);
                    cv = (v0m >= v1s) ? (v0m - v1s) : (r - (v1s - v0m));
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = (prod == 1u) ? cu : mul_mod_u32_barrett(prod, cu, r, mu);
                }
            }

            uint32_t inv_all = mod_inv_u32(prod, r);
            if (inv_all != 0xFFFFFFFFu) {
                uint32_t run_inv = inv_all;
                if ((bob.q_off_flags & 0x10000000u) == 0u) {
                    for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                        uint32_t cu = cu_arr[k];
                        if (cu != 0u) {
                            uint32_t cu_inv = (pref[k] == 1u) ? run_inv : mul_mod_u32_barrett(run_inv, pref[k], r, mu);
                            if (k > 0) {
                                run_inv = mul_mod_u32_barrett(run_inv, cu, r, mu);
                            }
                            uint32_t cv = cv_arr[k];
                            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                            cv_arr[k] = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu);
                        }
                    }
                    uint32_t k_off = (q_sub_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % q_sub_cnt);
                    for (uint t = 0u; t < q_sub_cnt; t++) {
                        uint k = t + k_off;
                        if (k >= q_sub_cnt) k -= q_sub_cnt;
                        if (cu_arr[k] != 0u) {
                            uint32_t tj = (tg_lats[k]._pad > 0u) ? min(tg_lats[k]._pad, params.max_j) : params.max_j;
                            fk_walk_prime_bob_u30(q_sub_base + k, r, cv_arr[k], packed_dlp, even_pack, tj, params, bob, sb_counts, sb_data);
                        }
                    }
                } else {
                    for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                        uint32_t cu = cu_arr[k];
                        if (cu != 0u) {
                            uint32_t cu_inv = (pref[k] == 1u) ? run_inv : mul_mod_u32_barrett(run_inv, pref[k], r, mu);
                            if (k > 0) {
                                run_inv = mul_mod_u32_barrett(run_inv, cu, r, mu);
                            }
                            uint32_t cv = cv_arr[k];
                            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                            uint32_t root_ij = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu);
                            uint32_t tj = (tg_lats[k]._pad > 0u) ? min(tg_lats[k]._pad, params.max_j) : params.max_j;
                            fk_walk_prime_bob_u30(q_sub_base + uint(k), r, root_ij, packed_dlp, even_pack, tj, params, bob, sb_counts, sb_data);
                        }
                    }
                }
            } else {
                for (uint k = 0u; k < q_sub_cnt; k++) {
                    uint32_t cu_inv = mod_inv_u32(cu_arr[k], r);
                    if (cu_inv != 0xFFFFFFFFu) {
                        uint32_t cv = cv_arr[k];
                        uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                        uint32_t root_ij = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu);
                        uint32_t tj = (tg_lats[k]._pad > 0u) ? min(tg_lats[k]._pad, params.max_j) : params.max_j;
                        fk_walk_prime_bob_u30(q_sub_base + k, r, root_ij, packed_dlp, even_pack, tj, params, bob, sb_counts, sb_data);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Round 90/115 Track A1/A2: Lean `r < 2^32, W >= 16384, max_j <= 65535` FK walk with exact pre-division
// `j0 + j1 > max_j` early exit + zero-`fk_div_tail_u30` tail skip (provably 100.000% bit-exact!).
inline void fk_walk_prime_bob_u30_fast(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    bool even_pack,
    bool fast_exit,
    uint32_t max_j,
    uint32_t half_u,
    uint32_t sb_cshift,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t W = half_u << 1;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, half_u, j, even_pack, bob, sb_counts, sb_data);
        }
        return;
    }

    uint32_t i0 = r, j0 = 0u;
    uint32_t m1 = r - root_ij, j1 = 1u;
    uint32_t max_j1 = max_j + 1u;
    if (m1 > (r >> 1)) {
        i0 = root_ij;
        j0 = 1u;
        if (i0 >= W) {
            uint32_t rem1;
            uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
            m1 = rem1;
            j1 += q1;
            if (m1 == 0u || j1 > max_j) return;
        }
    }
    // Round 122 Track C3: Zero-Division Terminal `q=1` Euclid Early-Exit (`j0 + 2*j1 > max_j` & `j1 + 2*j0 > max_j`)!
    // Subsumes `j0 + j1 > max_j` at ZERO extra instructions on non-terminal steps; when `j0 + 2*j1 > max_j` (`i0 > m1 >= W`),
    // any `q0 >= 2` forces `j0_new > max_j` (DEAD), and `q0 == 1` survives ONLY if `i0 - m1 < half_u` -> deletes BOTH the
    // final `fk_div_rem_u30` AND `fk_div_tail_u30` on ~50% of all dead/1-hit walks with 0 extra registers (100% bit-exact!).
    while (i0 >= W && m1 >= W) {
        if (fast_exit && j0 + (j1 << 1u) > max_j) {
            if (j0 + j1 > max_j || i0 - m1 >= half_u) return;
            i0 -= m1;
            j0 += j1;
            break;
        }
        uint32_t rem0;
        uint32_t q0 = fk_div_rem_u30(i0, m1, rem0);
        i0 = rem0;
        j0 += q0 * j1;
        if (i0 == 0u || j0 > max_j) return;
        if (i0 < W) break;
        if (fast_exit && j1 + (j0 << 1u) > max_j) {
            if (j0 + j1 > max_j || m1 - i0 > half_u) return;
            m1 -= i0;
            j1 += j0;
            break;
        }
        uint32_t rem1;
        uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
        m1 = rem1;
        j1 += q1 * j0;
        if (m1 == 0u || j1 > max_j) return;
    }
    if (i0 >= W) {
        if (fast_exit && j0 + j1 > max_j) {
            if (m1 > half_u) return;
            i0 = W - m1;
            j0 = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30(i0 - W, m1) + 1u;
            i0 -= q * m1;
            j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
        }
    } else if (m1 >= W) {
        if (fast_exit && j0 + j1 > max_j) {
            if (i0 >= half_u) return;
            m1 = W - i0;
            j1 = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30(m1 - W, i0) + 1u;
            m1 -= q * i0;
            j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
        }
    }
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    }
}

// Round 165-B3: Unified 1-Step Swap Zero-Divider Franke-Kleinjung Walk (`fk_walk_prime_bob_u30_v1_nodiv`)!
// Unifies even/odd Euclid steps into ONE `fk_div_rem_u30` call site (eliminating even/odd warp split and
// halving I-cache footprint) + uses `fk_div_tail_u30_nodiv` (ZERO 32-bit software dividers in kernel!).
// Verified 0 diffs across 33.5M random walks (`-11.4 ms/batch` at `max_j=6144`, `-8.4 ms/batch` at `max_j=23324`)!
inline void fk_walk_prime_bob_u30_v1_nodiv(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    bool even_pack,
    uint32_t max_j,
    uint32_t half_u,
    uint32_t sb_cshift,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t W = half_u << 1;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, half_u, j, even_pack, bob, sb_counts, sb_data);
        }
        return;
    }

    uint32_t m1_init = r - root_ij;
    uint32_t a, ja, b, jb;
    bool sw;
    if (m1_init > (r >> 1u)) {
        a = m1_init; ja = 1u;
        b = root_ij; jb = 1u;
        sw = true;
    } else {
        a = r;       ja = 0u;
        b = m1_init; jb = 1u;
        sw = false;
    }
    uint32_t max_j1 = max_j + 1u;
    // Round 185-B + 185-H2: Exact `ja + jb > max_j` 1-step-earlier exit (`1.03x-1.20x` pure Euclid)
    // + Cached `float fa, fb` across steps (`1.05x` stacked on top; 100.000% bit-exact, `diffs = 0`, `maxTG = 1024`)!
    if (a >= W && b >= W) {
        float fa = float(a);
        float fb = float(b);
        while (true) {
            uint32_t q0 = uint32_t(fast::divide(fa * 0.9999985f, fb));
            uint32_t rem0 = a - q0 * b;
            bool ge0 = (rem0 >= b);
            q0 += uint32_t(ge0);
            rem0 -= ge0 ? b : 0u;
            ja += q0 * jb;
            a = rem0;
            if (a < W || ja + jb > max_j) break;
            fa = float(a);
            uint32_t q1 = uint32_t(fast::divide(fb * 0.9999985f, fa));
            uint32_t rem1 = b - q1 * a;
            bool ge1 = (rem1 >= a);
            q1 += uint32_t(ge1);
            rem1 -= ge1 ? a : 0u;
            jb += q1 * ja;
            b = rem1;
            if (b < W || ja + jb > max_j) break;
            fb = float(b);
        }
        if (a < W) {
            if (a == 0u || ja > max_j) return;
            uint32_t ta = a; a = b; b = ta;
            uint32_t tj = ja; ja = jb; jb = tj;
            sw = !sw;
        } else if (b < W) {
            if (b == 0u || jb > max_j) return;
        } else {
            return;
        }
    }
    if (a >= W) {
        if (ja + jb > max_j) {
            if (b >= half_u + uint32_t(!sw)) return;
            a = W - b;
            ja = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
            a -= q * b;
            ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
        }
    }
    uint32_t i0 = sw ? b : a;
    uint32_t j0 = sw ? jb : ja;
    uint32_t m1 = sw ? a : b;
    uint32_t j1 = sw ? ja : jb;
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    }
}

// Round 169-A: 2-Step Zero-Swap Ping-Pong Zero-Divider FK Walk + Constant-Folded First-Hit Peel (`1h`) + `min(j0,j1)` 1-Hit Early Return!
// Eliminates 100% of swap registers (`a,b,ja,jb,sw`), cuts loop overhead in half, skips `while(true)` on ~94% of walks (`0` or `1` hit),
// and achieves 1.124x over `tgp_2tg_kal` @ `max_j=23324` and 1.753x over `tgp_kal` @ `max_j=6144` (diff=0 across 256M walks)!
inline void fk_walk_prime_bob_u30_v2_nodiv(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    bool even_pack,
    uint32_t max_j,
    uint32_t half_u,
    uint32_t sb_cshift,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t W = half_u << 1u;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, half_u, j, even_pack, bob, sb_counts, sb_data);
        }
        return;
    }

    uint32_t i0 = r, j0 = 0u;
    uint32_t m1 = r - root_ij, j1 = 1u;
    uint32_t max_j1 = max_j + 1u;
    if (m1 > (r >> 1u)) {
        i0 = root_ij;
        j0 = 1u;
        if (i0 >= W) {
            uint32_t rem1;
            uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
            m1 = rem1;
            j1 += q1;
            if (m1 == 0u || j1 > max_j) return;
        }
    }
    while (i0 >= W && m1 >= W) {
        if (j0 + (j1 << 1u) > max_j) {
            if (j0 + j1 > max_j || i0 - m1 >= half_u) return;
            i0 -= m1;
            j0 += j1;
            break;
        }
        uint32_t rem0;
        uint32_t q0 = fk_div_rem_u30(i0, m1, rem0);
        i0 = rem0;
        j0 += q0 * j1;
        if (i0 == 0u || j0 > max_j) return;
        if (i0 < W) break;
        if (j1 + (j0 << 1u) > max_j) {
            if (j0 + j1 > max_j || m1 - i0 > half_u) return;
            m1 -= i0;
            j1 += j0;
            break;
        }
        uint32_t rem1;
        uint32_t q1 = fk_div_rem_u30(m1, i0, rem1);
        m1 = rem1;
        j1 += q1 * j0;
        if (m1 == 0u || j1 > max_j) return;
    }
    if (i0 >= W) {
        if (j0 + j1 > max_j) {
            if (m1 > half_u) return;
            i0 = W - m1;
            j0 = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(i0 - W, m1) + 1u;
            i0 -= q * m1;
            j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
        }
    } else if (m1 >= W) {
        if (j0 + j1 > max_j) {
            if (i0 >= half_u) return;
            m1 = W - i0;
            j1 = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(m1 - W, i0) + 1u;
            m1 -= q * i0;
            j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
        }
    }
    if (i0 == 0u || m1 == 0u) return;
    uint32_t x, j;
    if (i0 < half_u) {
        x = half_u + i0;
        j = j0;
    } else if (m1 <= half_u) {
        x = half_u - m1;
        j = j1;
    } else {
        x = (half_u + i0) - m1;
        j = j0 + j1;
    }
    if (j > max_j) return;
    fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    if (j + min(j0, j1) > max_j) return;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    }
}

// Round 107/113 Track A2/E: Exact 8-byte `u30` (`r < 2^30`), `u31` (`r < 2^31`), + `u32` (`r < 2^32 = 4.29B`!)
// decoder for zero-`mulhi64` Montgomery `u30_l1` & `fk_u30_med_l1` kernels (100% bit-exact with legacy Barrett!).
inline void decode_u30_u31_r_dlp(
    uint32_t r_dlp,
    constant SieveBatchParams &params,
    thread uint32_t &r_out,
    thread uint32_t &packed_dlp_out
) {
    if ((params.bucket_lp_base & 0x00080000u) != 0u) {
        r_out = ((r_dlp & 0x7FFFFFFFu) << 1u) | 1u;
        uint32_t msb = 31u - clz(r_out);
        uint32_t frac2 = (msb >= 2u) ? ((r_out >> (msb - 2u)) & 3u) : 0u;
        uint32_t lp = (((msb << 2u) | frac2) * 3u + 8u) >> 4u;
        uint32_t lp_lo = params.bucket_lp_base & 0xFFFFu;
        uint32_t lp_shift = (params.bucket_lp_base >> 16u) & 0x3u;
        uint32_t dlp = encode_dlp_from_lp(lp, lp_lo, lp_shift);
        packed_dlp_out = dlp << 17u;
    } else if ((params.bucket_lp_base & 0x00040000u) != 0u) {
        r_out = ((r_dlp & 0x3FFFFFFFu) << 1u) | 1u;
        uint32_t dlp_in = r_dlp >> 30u;
        uint32_t dlp;
        if (BUCKET_DLP_MAX <= 3u) {
            dlp = dlp_in;
        } else {
            uint32_t lp_shift = (params.bucket_lp_base >> 16u) & 0x3u;
            uint32_t lp_half = (lp_shift > 0u) ? (1u << (lp_shift - 1u)) : 0u;
            dlp = min((dlp_in * 3u + lp_half) >> lp_shift, BUCKET_DLP_MAX);
        }
        packed_dlp_out = dlp << 17u;
    } else {
        r_out = ((r_dlp & 0x1FFFFFFFu) << 1u) | 1u;
        packed_dlp_out = min(r_dlp >> 29u, BUCKET_DLP_MAX) << 17u;
    }
}

// Round 90/107 Track A1/A2: Dedicated Zero-`mulhi64` 32-Bit Montgomery + Single-Slab Zero-Spill `u30/u31_l1`!
// Host guarantees: `b_g < 2^30`, `W >= 16384`, `max_j <= 65535`, `q_slab_cnt <= U30_BATCH`,
// `|u0|, |v0| < 2^32`, `|u1|, |v1| < 2^31`, and staggered-walk mode (`(q_off_flags & 0x10000000u) == 0`).
// Key algorithmic + microarchitectural wins over `fk_xform_bob_scatter_u30_l1`:
//   1. Replaces `u30_barrett_mu(r)` + ALL 45 emulated 64-bit `mulhi(u64, u64)` reductions per prime
//      with 4-step 32-bit `mont_inv32_u30(r)` + zero-conversion Montgomery-space batch inversion
//      (common `R^{-1}` cancels identically in `(-cv * R^{-1}) / (cu * R^{-1}) = (-cv) / cu mod r`!).
//   2. Eliminates the outer `q_sub_base` loop and replaces `cu_arr[8]` across the walk with the
//      `cv_arr[k] = 0xFFFFFFFFu` skip sentinel (`cu_arr[8]`, `pref[8]`, `s`, `s64`, `r_inv32` are all
//      100% dead before `fk_walk_prime_bob_u30_fast` starts — `-15` live registers!).
//   3. Single inlined `fk_walk_prime_bob_u30_fast` call site + `mod_inv_u32_u30` (zero `while` loops!).
kernel void fk_xform_bob_scatter_u30_l1_mont(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]], // _pad0 = q_slab_cnt <= U30_BATCH, _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    uint32_t k_off = (q_sub_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % q_sub_cnt);
    threadgroup SpecialQLattice tg_lats[U30_BATCH];
    threadgroup int32_t tg_u0[U30_BATCH];
    threadgroup int32_t tg_u1[U30_BATCH];
    threadgroup int32_t tg_v0[U30_BATCH];
    threadgroup int32_t tg_v1[U30_BATCH];
    threadgroup uint32_t tg_tj[U30_BATCH];
    threadgroup uint32_t tg_q_orig[U30_BATCH];
    threadgroup bool tg_bias_ok[U30_BATCH];
    threadgroup uint32_t tg_max_q_fac;
    threadgroup bool tg_all_fast_bias;
    if (tid < 32u) {
        uint32_t qm = 0u;
        bool bok = true;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : ((tid + k_off) % q_sub_cnt);
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg_lats[tid] = l;
            tg_u0[tid] = int32_t(l.u0);
            tg_u1[tid] = int32_t(l.u1);
            tg_v0[tid] = int32_t(l.v0);
            tg_v1[tid] = int32_t(l.v1);
            tg_tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg_q_orig[tid] = q_orig;
            bok = (uint64_t(l.u0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.u1 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v1 + (1ll << 29)) < (1ull << 30));
            tg_bias_ok[tid] = bok;
            qm = (l.is_rat_q == 2u) ? uint32_t(l.qs_lim64)
               : ((l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32)
                                     : ((l.qs > 1ull) ? 0xFFFFFFFFu : 0u));
        }
        uint32_t max_qm = simd_max(qm);
        bool all_bok = simd_all(bok);
        if (tid == 0u) {
            tg_max_q_fac = max_qm;
            tg_all_fast_bias = all_bok;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool r115_opt = (params.bucket_lp_base & 0x10000000u) != 0u;
    bool u31_fast = r115_opt && ((params.bucket_lp_base & 0x00080000u) == 0u);

    uint32_t cu_arr[U30_BATCH];
    uint32_t cv_arr[U30_BATCH];
    uint32_t pref[U30_BATCH];
    uint32_t prod = 1u;

    if (r > tg_max_q_fac && tg_all_fast_bias && s != 0xFFFFFFFFu) {
        if (u31_fast) {
            int32_t s32 = int32_t(s);
            for (uint k = 0u; k < q_sub_cnt; k++) {
                uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg_u0[k]) - int64_t(tg_u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg_v0[k]) - int64_t(tg_v1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mont_mul_u31(prod, cu, r, r_inv32);
                }
            }
        } else {
            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[k];
                uint32_t cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                uint32_t cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mont_mul_u30(prod, cu, r, r_inv32);
                }
            }
        }
    } else {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            SpecialQLattice lat = tg_lats[k];
            bool skip_q = false;
            if (lat.is_rat_q == 2u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                skip_q = (r == q1 || r == q2);
            } else if (lat.is_rat_q == 3u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                uint32_t q3 = uint32_t(lat.qs_lim64);
                skip_q = (r == q1 || r == q2 || r == q3);
            } else if (lat.qs > 1ull) {
                skip_q = (mont_red_u64_u30(lat.qs, r, r_inv32) == 0u);
            }
            if (skip_q) {
                cu_arr[k] = 0u;
                cv_arr[k] = 0u;
                pref[k] = prod;
                continue;
            }
            uint32_t cu, cv;
            if (tg_bias_ok[k]) {
                if (s == 0xFFFFFFFFu) {
                    cu = mont_red_u64_u30(uint64_t(lat.u1 + r_bias), r, r_inv32);
                    cv = mont_red_u64_u30(uint64_t(lat.v1 + r_bias), r, r_inv32);
                } else {
                    cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                    cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                }
            } else if (s == 0xFFFFFFFFu) {
                cu = mont_red_i64_u30(lat.u1, r, r_inv32);
                cv = mont_red_i64_u30(lat.v1, r, r_inv32);
            } else {
                cu = mont_red_i64_u30(lat.u0 - lat.u1 * s64, r, r_inv32);
                cv = mont_red_i64_u30(lat.v0 - lat.v1 * s64, r, r_inv32);
            }
            cu_arr[k] = cu;
            cv_arr[k] = cv;
            pref[k] = prod;
            if (cu != 0u) {
                prod = mont_mul_u30(prod, cu, r, r_inv32);
            }
        }
    }

    // One extra `R^{-1}` reduction aligns the backward Montgomery product directly to standard form!
    // Every `r` in `u30_fb` is an odd prime and only nonzero `cu < r` enters `prod` -> `inv_all` always exists!
    uint32_t inv_all = mod_inv_u32_u30(mont_red32_u30(prod, r, r_inv32), r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    if (u31_fast) {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u31(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cv_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cv_arr[k] = 0xFFFFFFFFu;
            }
        }
    } else {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u30(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u30(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cv_arr[k] = mont_mul_u30(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cv_arr[k] = 0xFFFFFFFFu;
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = cv_arr[k];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_fast(tg_q_orig[k], r, root_ij, packed_dlp, even_pack, r115_opt, tg_tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
        }
    }
}

// Round 94 Track A2: 2-TG-per-Core Occupancy-Capped (`12 KB` TG SRAM -> `<= 512` threads/core!) Montgomery `u30_l1`!
kernel void fk_xform_bob_scatter_u30_l1_mont_2tg(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    uint32_t k_off = (q_sub_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % q_sub_cnt);
    threadgroup SpecialQLattice tg_lats[U30_BATCH];
    threadgroup int32_t tg_u0[U30_BATCH];
    threadgroup int32_t tg_u1[U30_BATCH];
    threadgroup int32_t tg_v0[U30_BATCH];
    threadgroup int32_t tg_v1[U30_BATCH];
    threadgroup uint32_t tg_tj[U30_BATCH];
    threadgroup uint32_t tg_q_orig[U30_BATCH];
    threadgroup bool tg_bias_ok[U30_BATCH];
    threadgroup uint32_t tg_max_q_fac;
    threadgroup bool tg_all_fast_bias;
    threadgroup uint32_t tg_occ_cap[3072]; // 12 KB -> strictly caps Apple7 core occupancy to 2 TGs (512 threads)!
    if (tid < 32u) {
        uint32_t qm = 0u;
        bool bok = true;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : ((tid + k_off) % q_sub_cnt);
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg_lats[tid] = l;
            tg_u0[tid] = int32_t(l.u0);
            tg_u1[tid] = int32_t(l.u1);
            tg_v0[tid] = int32_t(l.v0);
            tg_v1[tid] = int32_t(l.v1);
            tg_tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg_q_orig[tid] = q_orig;
            bok = (uint64_t(l.u0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.u1 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v1 + (1ll << 29)) < (1ull << 30));
            tg_bias_ok[tid] = bok;
            qm = (l.is_rat_q == 2u) ? uint32_t(l.qs_lim64)
               : ((l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32)
                                     : ((l.qs > 1ull) ? 0xFFFFFFFFu : 0u));
        }
        uint32_t max_qm = simd_max(qm);
        bool all_bok = simd_all(bok);
        if (tid == 0u) {
            tg_max_q_fac = max_qm;
            tg_all_fast_bias = all_bok;
        }
    }
    if (bob._pad1 == 0xFFFFFFFFu) {
        tg_occ_cap[tid] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (n_u30 == 0xFFFFFFFFu) r ^= tg_occ_cap[tid & 255u];
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool r115_opt = (params.bucket_lp_base & 0x10000000u) != 0u;
    bool u31_fast = r115_opt && ((params.bucket_lp_base & 0x00080000u) == 0u);

    uint32_t cu_arr[U30_BATCH];
    uint32_t cv_arr[U30_BATCH];
    uint32_t pref[U30_BATCH];
    uint32_t prod = 1u;

    if (r > tg_max_q_fac && tg_all_fast_bias && s != 0xFFFFFFFFu) {
        if (u31_fast) {
            int32_t s32 = int32_t(s);
            for (uint k = 0u; k < q_sub_cnt; k++) {
                uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg_u0[k]) - int64_t(tg_u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg_v0[k]) - int64_t(tg_v1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mont_mul_u31(prod, cu, r, r_inv32);
                }
            }
        } else {
            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[k];
                uint32_t cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                uint32_t cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mont_mul_u30(prod, cu, r, r_inv32);
                }
            }
        }
    } else {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            SpecialQLattice lat = tg_lats[k];
            bool skip_q = false;
            if (lat.is_rat_q == 2u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                skip_q = (r == q1 || r == q2);
            } else if (lat.is_rat_q == 3u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                uint32_t q3 = uint32_t(lat.qs_lim64);
                skip_q = (r == q1 || r == q2 || r == q3);
            } else if (lat.qs > 1ull) {
                skip_q = (mont_red_u64_u30(lat.qs, r, r_inv32) == 0u);
            }
            if (skip_q) {
                cu_arr[k] = 0u;
                cv_arr[k] = 0u;
                pref[k] = prod;
                continue;
            }
            uint32_t cu, cv;
            if (tg_bias_ok[k]) {
                if (s == 0xFFFFFFFFu) {
                    cu = mont_red_u64_u30(uint64_t(lat.u1 + r_bias), r, r_inv32);
                    cv = mont_red_u64_u30(uint64_t(lat.v1 + r_bias), r, r_inv32);
                } else {
                    cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                    cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                }
            } else if (s == 0xFFFFFFFFu) {
                cu = mont_red_i64_u30(lat.u1, r, r_inv32);
                cv = mont_red_i64_u30(lat.v1, r, r_inv32);
            } else {
                cu = mont_red_i64_u30(lat.u0 - lat.u1 * s64, r, r_inv32);
                cv = mont_red_i64_u30(lat.v0 - lat.v1 * s64, r, r_inv32);
            }
            cu_arr[k] = cu;
            cv_arr[k] = cv;
            pref[k] = prod;
            if (cu != 0u) {
                prod = mont_mul_u30(prod, cu, r, r_inv32);
            }
        }
    }

    uint32_t inv_all = mod_inv_u32_u30(mont_red32_u30(prod, r, r_inv32), r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    if (u31_fast) {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u31(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cv_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cv_arr[k] = 0xFFFFFFFFu;
            }
        }
    } else {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u30(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u30(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = cv_arr[k];
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cv_arr[k] = mont_mul_u30(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cv_arr[k] = 0xFFFFFFFFu;
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = cv_arr[k];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_fast(tg_q_orig[k], r, root_ij, packed_dlp, even_pack, r115_opt, tg_tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
        }
    }
}

// Round 143-A: Dedicated Ultra-Lean Zero-`cv_arr` `u31` Montgomery `u30_big` Kernel (`-8` peak live regs,
// zero `SpecialQLattice tg_lats[8]`, zero `u30`/`s64` fallback bloat, hoisted `s != 0xFFFFFFFFu`!).
struct U31LeanTg {
    int32_t u0[U30_BATCH];
    int32_t u1[U30_BATCH];
    int32_t v0[U30_BATCH];
    int32_t v1[U30_BATCH];
    uint32_t q1[U30_BATCH];
    uint32_t q2[U30_BATCH];
    uint32_t q3[U30_BATCH];
    uint32_t tj[U30_BATCH];
    uint32_t q_orig[U30_BATCH];
    uint32_t max_q_fac;
};

inline void fk_xform_bob_scatter_u31_lean_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    uint2 tg_pos,
    uint tid,
    uint32_t occ_xor
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    uint32_t k_off = (q_sub_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % q_sub_cnt);
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : ((tid + k_off) % q_sub_cnt);
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    r ^= occ_xor;
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t r_bias = int64_t(uint64_t(r) << 30);

    // Zero-`cv_arr[8]`: only `cu_arr` & `pref` live across `mod_inv_u32_u30` (`-8` peak registers!).
    uint32_t cu_arr[U30_BATCH];
    uint32_t pref[U30_BATCH];
    uint32_t prod = 1u;
    int32_t s32 = int32_t(s);

    if (r > tg.max_q_fac && s != 0xFFFFFFFFu) {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
            cu_arr[k] = cu;
            pref[k] = prod;
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    } else {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = 0u;
            if (r != tg.q1[k] && r != tg.q2[k] && r != tg.q3[k]) {
                int64_t num = (s == 0xFFFFFFFFu)
                    ? (int64_t(tg.u1[k]) + r_bias)
                    : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias);
                cu = mont_red_u64_u31(uint64_t(num), r, r_inv32);
            }
            cu_arr[k] = cu;
            pref[k] = prod;
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    }

    uint32_t inv_all = mod_inv_u32_u30(mont_red32_u30(prod, r, r_inv32), r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    if (s != 0xFFFFFFFFu) {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u31(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg.v0[k]) - int64_t(tg.v1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cu_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cu_arr[k] = 0xFFFFFFFFu;
            }
        }
    } else {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint32_t cu = cu_arr[k];
            if (cu != 0u) {
                uint32_t cu_inv_r = mont_mul_u31(run_inv, pref[k], r, r_inv32);
                if (k > 0) {
                    run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = mont_red_u64_u31(uint64_t(int64_t(tg.v1[k]) + r_bias), r, r_inv32);
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                cu_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
            } else {
                cu_arr[k] = 0xFFFFFFFFu;
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = cu_arr[k];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_fast(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, true, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    fk_xform_bob_scatter_u31_lean_impl(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pos, tid, 0u);
}

kernel void fk_xform_bob_scatter_u31_lean_2tg(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_occ_cap[3072];
    if (bob._pad1 == 0xFFFFFFFFu) {
        tg_occ_cap[tid] = tid;
    }
    uint32_t occ_xor = (bob._pad1 == 0xFFFFFFFFu) ? tg_occ_cap[tid & 255u] : 0u;
    fk_xform_bob_scatter_u31_lean_impl(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pos, tid, occ_xor);
}

// Round 146-D: Clean ROLLED bank-conflict-free TG-SRAM `tg_pref[7][256]` (`7,168 B` + `292 B` = `7,460 B <= 8 KB` 4TG!)
// Identical rolled control flow & I-cache footprint to proven `u31_lean` (zero `#pragma unroll`!),
// cutting `-10` live registers across `mod_inv_u32_u30` (`pref[0..7]` + `r_bias`!) for all `1 <= q_sub_cnt <= 8`!
template <bool USE_KALISKI>
inline void fk_xform_bob_scatter_u31_lean_tgp_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&tg_pref)[7][256],
    uint2 tg_pos,
    uint tid,
    uint32_t occ_xor
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    if (q_sub_cnt == 0u) return;
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : tid;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    r ^= occ_xor;
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);

    uint32_t cu_arr[U30_BATCH];
    uint32_t prod = 1u;
    int32_t s32 = int32_t(s);

    if (r > tg.max_q_fac && s != 0xFFFFFFFFu) {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
            cu_arr[k] = cu;
            if (k > 0u) {
                tg_pref[k - 1u][tid] = prod;
            }
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    } else {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = 0u;
            if (r != tg.q1[k] && r != tg.q2[k] && r != tg.q3[k]) {
                int64_t num = (s == 0xFFFFFFFFu)
                    ? (int64_t(tg.u1[k]) + r_bias)
                    : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias);
                cu = mont_red_u64_u31(uint64_t(num), r, r_inv32);
            }
            cu_arr[k] = cu;
            if (k > 0u) {
                tg_pref[k - 1u][tid] = prod;
            }
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    }

    uint32_t prod_red = mont_red32_u30(prod, r, r_inv32);
    uint32_t inv_all = USE_KALISKI ? kaliski_mod_inv_u31(prod_red, r, r_inv32) : mod_inv_u32_u30(prod_red, r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        if (s != 0xFFFFFFFFu) {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = cu_arr[k];
                if (cu != 0u) {
                    uint32_t cu_inv_r = (k > 0) ? mont_mul_u31(run_inv, tg_pref[k - 1][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg.v0[k]) - int64_t(tg.v1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    cu_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    cu_arr[k] = 0xFFFFFFFFu;
                }
            }
        } else {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = cu_arr[k];
                if (cu != 0u) {
                    uint32_t cu_inv_r = (k > 0) ? mont_mul_u31(run_inv, tg_pref[k - 1][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = mont_red_u64_u31(uint64_t(int64_t(tg.v1[k]) + r_bias), r, r_inv32);
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    cu_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    cu_arr[k] = 0xFFFFFFFFu;
                }
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = cu_arr[k];
        if (root_ij != 0xFFFFFFFFu) {
            if (USE_KALISKI) {
                fk_walk_prime_bob_u30_v1_nodiv(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            } else {
                fk_walk_prime_bob_u30_fast(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, true, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            }
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean_tgp(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_impl<false>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_kal(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_impl<true>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

// Round 148-B: Zero-Spill Bank-Conflict-Free `tg_pref[7][256] + tg_cu[8][256]` (`15,652 B <= 16 KB` exact `2TG/core`!)
// Replaces `tg_occ_cap[2048]`'s `8,192 B` unused padding on `2TG` (`B0..B2`) with live `tg_cu[8][256]`,
// eliminating 100% of dynamic-indexed local-array stack spills (`cu_arr[8]`) across `mod_inv_u32_u30` + scatter loops!
template <uint WALK_MODE>
inline void fk_xform_bob_scatter_u31_lean_tgp2_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&tg_pref)[7][256],
    threadgroup uint32_t (&tg_cu)[8][256],
    uint2 tg_pos,
    uint tid
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    if (q_sub_cnt == 0u) return;
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : tid;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);

    uint32_t prod = 1u;
    int32_t s32 = int32_t(s);

    if (r > tg.max_q_fac && s != 0xFFFFFFFFu) {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
            tg_cu[k][tid] = cu;
            if (k > 0u) {
                tg_pref[k - 1u][tid] = prod;
            }
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    } else {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t cu = 0u;
            if (r != tg.q1[k] && r != tg.q2[k] && r != tg.q3[k]) {
                int64_t num = (s == 0xFFFFFFFFu)
                    ? (int64_t(tg.u1[k]) + r_bias)
                    : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * int64_t(s32)) + r_bias);
                cu = mont_red_u64_u31(uint64_t(num), r, r_inv32);
            }
            tg_cu[k][tid] = cu;
            if (k > 0u) {
                tg_pref[k - 1u][tid] = prod;
            }
            if (cu != 0u) {
                prod = mont_mul_u31(prod, cu, r, r_inv32);
            }
        }
    }

    uint32_t prod_red = mont_red32_u30(prod, r, r_inv32);
    uint32_t inv_all = (WALK_MODE >= 1u) ? kaliski_mod_inv_u31(prod_red, r, r_inv32) : mod_inv_u32_u30(prod_red, r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        if (s != 0xFFFFFFFFu) {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = tg_cu[k][tid];
                if (cu != 0u) {
                    uint32_t cu_inv_r = (k > 0) ? mont_mul_u31(run_inv, tg_pref[k - 1][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg.v0[k]) - int64_t(tg.v1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    tg_cu[k][tid] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    tg_cu[k][tid] = 0xFFFFFFFFu;
                }
            }
        } else {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = tg_cu[k][tid];
                if (cu != 0u) {
                    uint32_t cu_inv_r = (k > 0) ? mont_mul_u31(run_inv, tg_pref[k - 1][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = mont_red_u64_u31(uint64_t(int64_t(tg.v1[k]) + r_bias), r, r_inv32);
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    tg_cu[k][tid] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    tg_cu[k][tid] = 0xFFFFFFFFu;
                }
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = tg_cu[k][tid];
        if (root_ij != 0xFFFFFFFFu) {
            if (WALK_MODE == 2u) {
                fk_walk_prime_bob_u30_v2_nodiv(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            } else if (WALK_MODE == 1u) {
                fk_walk_prime_bob_u30_v1_nodiv(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            } else {
                fk_walk_prime_bob_u30_fast(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, true, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            }
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_2tg(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    threadgroup uint32_t tg_cu[8][256];
    fk_xform_bob_scatter_u31_lean_tgp2_impl<0u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_cu, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_2tg_kal(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    threadgroup uint32_t tg_cu[8][256];
    fk_xform_bob_scatter_u31_lean_tgp2_impl<1u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_cu, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_2tg_2s(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    threadgroup uint32_t tg_cu[8][256];
    fk_xform_bob_scatter_u31_lean_tgp2_impl<2u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_cu, tg_pos, tid);
}

// Round 165-A/B: Zero-Spill `4TG/core` (`7,460 B <= 8 KB`) `u31_lean_tgp_reg8`!
// Eliminates `cu_arr[8]` dynamic-indexed thread-local stack spills on `B3..B7` (`q_sub_cnt == 8u`) by holding
// `cu0..cu7` in 8 scalar registers across `mod_inv` and overwriting `tg_pref[0..6][tid]` in-place with `root_1..7`
// + scalar `root0`, so ALL 8 `cu` regs + `s32`/`r_inv32`/`run_inv` are dead before `fk_walk_prime_bob_u30_fast`!
// `INV_MODE`: 0 = Euclid `mod_inv_u32_u30`, 1 = `binary_mod_inv_u31`, 2 = `kaliski_mod_inv_u31`.
template <uint INV_MODE>
inline void fk_xform_bob_scatter_u31_lean_tgp_reg8_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&tg_pref)[7][256],
    uint2 tg_pos,
    uint tid,
    uint32_t occ_xor
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(U30_BATCH, bob._pad0);
    if (q_sub_cnt != 8u) {
        fk_xform_bob_scatter_u31_lean_tgp_impl<(INV_MODE >= 2u)>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, occ_xor);
        return;
    }
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 8u) {
            uint32_t q_orig = (tid + k_off) & 7u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    r ^= occ_xor;
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int32_t s32 = int32_t(s);
    uint32_t prod = 1u;
    uint32_t cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7;

    if (r > tg.max_q_fac && s != 0xFFFFFFFFu) {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
#define R165_FWD_FAST(K, CV) { \
        uint32_t _cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * int64_t(s32)) + r_bias), r, r_inv32); \
        CV = _cu; \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = prod; \
        if (_cu != 0u) prod = ((K) == 0u) ? mont_red32_u30(_cu, r, r_inv32) : mont_mul_u31(prod, _cu, r, r_inv32); \
    }
        R165_FWD_FAST(0u, cu0);
        R165_FWD_FAST(1u, cu1);
        R165_FWD_FAST(2u, cu2);
        R165_FWD_FAST(3u, cu3);
        R165_FWD_FAST(4u, cu4);
        R165_FWD_FAST(5u, cu5);
        R165_FWD_FAST(6u, cu6);
        R165_FWD_FAST(7u, cu7);
#undef R165_FWD_FAST
    } else {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
#define R165_FWD_GEN(K, CV) { \
        uint32_t _cu = 0u; \
        if (r != tg.q1[K] && r != tg.q2[K] && r != tg.q3[K]) { \
            int64_t _num = (s == 0xFFFFFFFFu) ? (int64_t(tg.u1[K]) + r_bias) : ((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * int64_t(s32)) + r_bias); \
            _cu = mont_red_u64_u31(uint64_t(_num), r, r_inv32); \
        } \
        CV = _cu; \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = prod; \
        if (_cu != 0u) prod = mont_mul_u31(prod, _cu, r, r_inv32); \
    }
        R165_FWD_GEN(0u, cu0);
        R165_FWD_GEN(1u, cu1);
        R165_FWD_GEN(2u, cu2);
        R165_FWD_GEN(3u, cu3);
        R165_FWD_GEN(4u, cu4);
        R165_FWD_GEN(5u, cu5);
        R165_FWD_GEN(6u, cu6);
        R165_FWD_GEN(7u, cu7);
#undef R165_FWD_GEN
    }

    uint32_t prod_red = mont_red32_u30(prod, r, r_inv32);
    uint32_t inv_all = (INV_MODE >= 2u)
        ? kaliski_mod_inv_u31(prod_red, r, r_inv32)
        : ((INV_MODE == 1u) ? binary_mod_inv_u31(prod_red, r, r_inv32) : mod_inv_u32_u30(prod_red, r));
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    uint32_t root0 = 0xFFFFFFFFu;
    {
        int64_t r_bias = int64_t(uint64_t(r) << 30);
        if (s != 0xFFFFFFFFu) {
#define R165_BWD_FAST(K, CV) { \
            uint32_t _cu = CV; \
            if (_cu != 0u) { \
                uint32_t _cu_inv = ((K) > 0u) ? mont_mul_u31(run_inv, tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32); \
                if ((K) > 0u) run_inv = mont_mul_u31(run_inv, _cu, r, r_inv32); \
                uint32_t _cv = mont_red_u64_u31(uint64_t((int64_t(tg.v0[K]) - int64_t(tg.v1[K]) * int64_t(s32)) + r_bias), r, r_inv32); \
                uint32_t _neg_cv = (_cv == 0u) ? 0u : (r - _cv); \
                uint32_t _rt = mont_mul_u31(_neg_cv, _cu_inv, r, r_inv32); \
                if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = _rt; else root0 = _rt; \
            } else { \
                if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = 0xFFFFFFFFu; else root0 = 0xFFFFFFFFu; \
            } \
        }
            R165_BWD_FAST(7u, cu7);
            R165_BWD_FAST(6u, cu6);
            R165_BWD_FAST(5u, cu5);
            R165_BWD_FAST(4u, cu4);
            R165_BWD_FAST(3u, cu3);
            R165_BWD_FAST(2u, cu2);
            R165_BWD_FAST(1u, cu1);
            R165_BWD_FAST(0u, cu0);
#undef R165_BWD_FAST
        } else {
#define R165_BWD_PROJ(K, CV) { \
            uint32_t _cu = CV; \
            if (_cu != 0u) { \
                uint32_t _cu_inv = ((K) > 0u) ? mont_mul_u31(run_inv, tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid], r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32); \
                if ((K) > 0u) run_inv = mont_mul_u31(run_inv, _cu, r, r_inv32); \
                uint32_t _cv = mont_red_u64_u31(uint64_t(int64_t(tg.v1[K]) + r_bias), r, r_inv32); \
                uint32_t _neg_cv = (_cv == 0u) ? 0u : (r - _cv); \
                uint32_t _rt = mont_mul_u31(_neg_cv, _cu_inv, r, r_inv32); \
                if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = _rt; else root0 = _rt; \
            } else { \
                if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = 0xFFFFFFFFu; else root0 = 0xFFFFFFFFu; \
            } \
        }
            R165_BWD_PROJ(7u, cu7);
            R165_BWD_PROJ(6u, cu6);
            R165_BWD_PROJ(5u, cu5);
            R165_BWD_PROJ(4u, cu4);
            R165_BWD_PROJ(3u, cu3);
            R165_BWD_PROJ(2u, cu2);
            R165_BWD_PROJ(1u, cu1);
            R165_BWD_PROJ(0u, cu0);
#undef R165_BWD_PROJ
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < 8u; k++) {
        uint32_t root_ij = (k == 0u) ? root0 : tg_pref[k - 1u][tid];
        if (root_ij != 0xFFFFFFFFu) {
            if (INV_MODE == 3u) {
                fk_walk_prime_bob_u30_v2_nodiv(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            } else if (INV_MODE == 2u) {
                fk_walk_prime_bob_u30_v1_nodiv(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            } else {
                fk_walk_prime_bob_u30_fast(tg.q_orig[k], r, root_ij, packed_dlp, even_pack, true, tg.tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
            }
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_reg8_2s(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_reg8_impl<3u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

// Round 169-A: Production Champion `fk_xform_bob_scatter_u31_lean_clean_v1_1h`!
// Zero dead `tgp_impl` fallback (ZERO `cu_arr[8]` thread-local stack frame!), single unified `FWD`/`BWD`
// loop (halves register & I-cache footprint), hoisted 4KB-block even-packed `fk_bob_emit_hit_u30_fast`,
// + lean 1-step `v1_nodiv` with constant-folded first-hit peel (`1h`) & `min(j0,j1)` 1-hit early exit!
// Host-guarded on `(num_q % 8) == 0 && slab_max == 8 && even_pack && blk_shift == 10` (100% of prod!).
// Interleaved ABABAB on real `sieve.metal`: 1.193x on B0, 1.186x on B2, 1.167x on B7 (diff=0 bit-exact!).
inline void fk_bob_emit_hit_u30_fast(
    uint32_t q_sb_base,
    uint32_t sb_cshift,
    uint32_t packed_dlp,
    uint32_t x,
    uint32_t j,
    uint32_t s_shift,
    uint32_t s_mask,
    uint32_t total_sb,
    uint32_t sb_cap,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    if (((j | x) & 1u) == 0u) return;
    uint32_t j_zero = j - 1u;
    uint32_t sb_id = q_sb_base + (j_zero >> s_shift);
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
    if (pos < sb_cap) {
        uint32_t val = ((j_zero & s_mask) << 22u) | packed_dlp | (x & 0x1FFFFu);
        uint32_t blk = pos >> 10u;
        uint32_t off = pos & 1023u;
        // Round 180-A: Exact 64-bit shifted `sb_data` index with 32-bit `blk * total_sb + sb_id` (<= 25M << 2^32)!
        // Fixes R175-A `sb_u32_idx_ok` regression that accidentally kicked B0/B1/2P/3P (`4.8B..5.5B > 2^32`) off `clean_v1_1h`!
        uint64_t idx = (uint64_t(blk * total_sb + sb_id) << 10u) | uint64_t(off);
        sb_data[idx] = val;
    }
}

inline void fk_walk_prime_bob_u30_v1_1h_fast(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    uint32_t max_j,
    uint32_t half_u,
    uint32_t sb_cshift,
    uint32_t s_shift,
    uint32_t s_mask,
    uint32_t total_sb,
    uint32_t sb_cap,
    uint32_t num_stripes,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t W = half_u << 1u;
    uint32_t q_sb_base = q_local * num_stripes;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30_fast(q_sb_base, sb_cshift, packed_dlp, half_u, j, s_shift, s_mask, total_sb, sb_cap, sb_counts, sb_data);
        }
        return;
    }
    uint32_t m1_init = r - root_ij;
    uint32_t a, ja, b, jb;
    bool sw;
    if (m1_init > (r >> 1u)) {
        a = m1_init; ja = 1u;
        b = root_ij; jb = 1u;
        sw = true;
    } else {
        a = r;       ja = 0u;
        b = m1_init; jb = 1u;
        sw = false;
    }
    uint32_t max_j1 = max_j + 1u;
    // Round 185-B + 185-H2: Exact `ja + jb > max_j` 1-step-earlier exit (`1.03x-1.20x` pure Euclid)
    // + Cached `float fa, fb` across steps (`1.05x` stacked on top; 100.000% bit-exact, `diffs = 0`, `maxTG = 1024`)!
    if (a >= W && b >= W) {
        float fa = float(a);
        float fb = float(b);
        while (true) {
            uint32_t q0 = uint32_t(fast::divide(fa * 0.9999985f, fb));
            uint32_t rem0 = a - q0 * b;
            bool ge0 = (rem0 >= b);
            q0 += uint32_t(ge0);
            rem0 -= ge0 ? b : 0u;
            ja += q0 * jb;
            a = rem0;
            if (a < W || ja + jb > max_j) break;
            fa = float(a);
            uint32_t q1 = uint32_t(fast::divide(fb * 0.9999985f, fa));
            uint32_t rem1 = b - q1 * a;
            bool ge1 = (rem1 >= a);
            q1 += uint32_t(ge1);
            rem1 -= ge1 ? a : 0u;
            jb += q1 * ja;
            b = rem1;
            if (b < W || ja + jb > max_j) break;
            fb = float(b);
        }
        if (a < W) {
            if (a == 0u || ja > max_j) return;
            uint32_t ta = a; a = b; b = ta;
            uint32_t tj = ja; ja = jb; jb = tj;
            sw = !sw;
        } else if (b < W) {
            if (b == 0u || jb > max_j) return;
        } else {
            return;
        }
    }
    if (a >= W) {
        if (ja + jb > max_j) {
            if (b >= half_u + uint32_t(!sw)) return;
            a = W - b;
            ja = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
            a -= q * b;
            ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
        }
    }
    uint32_t i0 = sw ? b : a;
    uint32_t j0 = sw ? jb : ja;
    uint32_t m1 = sw ? a : b;
    uint32_t j1 = sw ? ja : jb;
    if (i0 == 0u || m1 == 0u) return;
    uint32_t x, j;
    if (i0 < half_u) {
        x = half_u + i0;
        j = j0;
    } else if (m1 <= half_u) {
        x = half_u - m1;
        j = j1;
    } else {
        x = (half_u + i0) - m1;
        j = j0 + j1;
    }
    if (j > max_j) return;
    fk_bob_emit_hit_u30_fast(q_sb_base, sb_cshift, packed_dlp, x, j, s_shift, s_mask, total_sb, sb_cap, sb_counts, sb_data);
    if (j + min(j0, j1) > max_j) return;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30_fast(q_sb_base, sb_cshift, packed_dlp, x, j, s_shift, s_mask, total_sb, sb_cap, sb_counts, sb_data);
    }
}

// Round 170-A: Exact 1-Carry `u32` Montgomery helpers for `2.654B < r < 2^32 = 4.2949B`!
// Note: for `r <= 2,654,435,769 = ((sqrt(5)-1)/2) * 2^32`, `r^2 + 2^32 * r < 2^64` so ZERO-carry `u31`
// helpers are 100.000% exact (`FULL_U32 = false`); above `2.654B`, `FULL_U32 = true` adds 1 carry check!
inline uint32_t mont_mul_u32(uint32_t a, uint32_t b, uint32_t r, uint32_t r_inv32) {
    uint64_t ab = uint64_t(a) * uint64_t(b);
    uint32_t m = uint32_t(ab) * r_inv32;
    uint64_t t = ab + uint64_t(m) * uint64_t(r);
    bool c = (t < ab);
    uint32_t hi = uint32_t(t >> 32);
    return (c || hi >= r) ? (hi - r) : hi;
}

inline uint32_t mont_red_u64_u32(uint64_t ax, uint32_t r, uint32_t r_inv32) {
    uint32_t m = uint32_t(ax) * r_inv32;
    uint64_t t = ax + uint64_t(m) * uint64_t(r);
    bool c = (t < ax);
    uint32_t hi = uint32_t(t >> 32);
    return (c || hi >= r) ? (hi - r) : hi;
}

template <bool FULL_U32>
inline void fk_xform_bob_scatter_u31_lean_clean_v1_1h_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&tg_pref)[7][256],
    uint2 tg_pos,
    uint tid
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 8u) {
            uint32_t q_orig = (tid + k_off) & 7u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool slow_q = (r <= tg.max_q_fac) || (s == 0xFFFFFFFFu);
    uint32_t prod = 1u;
    uint32_t cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7;
#define R169_MMUL(A, B) (FULL_U32 ? mont_mul_u32((A), (B), r, r_inv32) : mont_mul_u31((A), (B), r, r_inv32))
#define R169_MRED64(AX) (FULL_U32 ? mont_red_u64_u32((AX), r, r_inv32) : mont_red_u64_u31((AX), r, r_inv32))
#define R169_CFWD(K, CV) { \
    uint32_t _cu; \
    if (!slow_q) { \
        _cu = R169_MRED64(uint64_t((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias)); \
    } else if (r == tg.q1[K] || r == tg.q2[K] || r == tg.q3[K]) { \
        _cu = 0u; \
    } else { \
        int64_t _num = (s == 0xFFFFFFFFu) ? (int64_t(tg.u1[K]) + r_bias) : ((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias); \
        _cu = R169_MRED64(uint64_t(_num)); \
    } \
    CV = _cu; \
    if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = prod; \
    if (_cu != 0u) prod = ((K) == 0u) ? mont_red32_u30(_cu, r, r_inv32) : R169_MMUL(prod, _cu); \
}
    R169_CFWD(0u, cu0);
    R169_CFWD(1u, cu1);
    R169_CFWD(2u, cu2);
    R169_CFWD(3u, cu3);
    R169_CFWD(4u, cu4);
    R169_CFWD(5u, cu5);
    R169_CFWD(6u, cu6);
    R169_CFWD(7u, cu7);
#undef R169_CFWD

    uint32_t inv_all = kaliski_mod_inv_u31(mont_red32_u30(prod, r, r_inv32), r, r_inv32);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    uint32_t root0 = 0xFFFFFFFFu;
    bool proj = (s == 0xFFFFFFFFu);
#define R169_CBWD(K, CV) { \
    uint32_t _cu = CV; \
    if (_cu != 0u) { \
        uint32_t _ci = ((K) > 0u) ? R169_MMUL(run_inv, tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid]) : mont_red32_u30(run_inv, r, r_inv32); \
        if ((K) > 0u) run_inv = R169_MMUL(run_inv, _cu); \
        int64_t _vnum = proj ? (int64_t(tg.v1[K]) + r_bias) : ((int64_t(tg.v0[K]) - int64_t(tg.v1[K]) * s64) + r_bias); \
        uint32_t _cv = R169_MRED64(uint64_t(_vnum)); \
        uint32_t _rt = R169_MMUL((_cv == 0u) ? 0u : (r - _cv), _ci); \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = _rt; else root0 = _rt; \
    } else { \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = 0xFFFFFFFFu; else root0 = 0xFFFFFFFFu; \
    } \
}
    R169_CBWD(7u, cu7);
    R169_CBWD(6u, cu6);
    R169_CBWD(5u, cu5);
    R169_CBWD(4u, cu4);
    R169_CBWD(3u, cu3);
    R169_CBWD(2u, cu2);
    R169_CBWD(1u, cu1);
    R169_CBWD(0u, cu0);
#undef R169_CBWD
#undef R169_MMUL
#undef R169_MRED64

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t num_stripes = bob.num_stripes;
    uint32_t total_sb = 8u * num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    for (uint k = 0u; k < 8u; k++) {
        uint32_t root_ij = (k == 0u) ? root0 : tg_pref[k - 1u][tid];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_v1_1h_fast(tg.q_orig[k], r, root_ij, packed_dlp, tg.tj[k], half_u, sb_cshift, s_shift, s_mask, total_sb, sb_cap, num_stripes, sb_counts, sb_data);
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean_clean_v1_1h(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_impl<false>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u32_lean_clean_v1_1h(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_impl<true>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

// ============================================================================
// Round 233-S1: Register-Slimmed `const_bob + no_fa_fb + k0_peel` `u30_big`!
// Drops `-7` live constant-parameter regs + `-2` cached `float fa, fb` regs across
// `fk_walk`, fitting `u31` into `TG_SZ = 128` (`3,876 B <= 4 KB`, 8 TGs/core!) and
// `u32` into `TG_SZ = 256` (`7,460 B <= 8 KB`, 4 TGs/core!).
// Interleaved 9-rep unclipped ABABAB: `u31` 1.071x (B0) / 1.070x (B6), `u32` 1.065x (B0),
// 100.000% bit-exact (`diffs = 0`, `maxTG = 1024`)!
// ============================================================================
inline void fk_bob_emit_hit_u30_slim(
    uint32_t q_sb_base,
    uint32_t packed_dlp,
    uint32_t x,
    uint32_t j,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    if (((j | x) & 1u) == 0u) return;
    uint32_t j_zero = j - 1u;
    uint32_t sb_id = q_sb_base + (j_zero >> (bob.stripe_shift & 0xFFu));
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
    if (pos < bob.sb_cap) {
        uint32_t val = ((j_zero & bob.stripe_mask) << 22u) | packed_dlp | (x & 0x1FFFFu);
        uint32_t blk = pos >> 10u;
        uint32_t off = pos & 1023u;
        uint32_t total_sb = 8u * bob.num_stripes;
        uint64_t idx = (uint64_t(blk * total_sb + sb_id) << 10u) | uint64_t(off);
        sb_data[idx] = val;
    }
}

inline void fk_walk_prime_bob_u30_v1_1h_slim(
    uint32_t q_local,
    uint32_t r,
    uint32_t root_ij,
    uint32_t packed_dlp,
    uint32_t max_j,
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    if (root_ij == 0u) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30_slim(q_sb_base, packed_dlp, half_u, j, bob, sb_counts, sb_data);
        }
        return;
    }
    uint32_t m1_init = r - root_ij;
    uint32_t a, ja, b, jb;
    bool sw;
    if (m1_init > (r >> 1u)) {
        a = m1_init; ja = 1u;
        b = root_ij; jb = 1u;
        sw = true;
    } else {
        a = r;       ja = 0u;
        b = m1_init; jb = 1u;
        sw = false;
    }
    if (a >= W && b >= W) {
#if R304_CACHE_FA && !R297_FAST_Q1
        // Round 304-F1: Half-step cached `float fb/fa` cuts `u32->f32` conversions in half (`4 -> 2`/iter,
        // `maxTG = 1024`, 1.034x idle / 1.338x under load in standalone ABABAB, 100.000% bit-exact!).
        float fb = float(b);
        while (true) {
            uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, fb)));
            ja += q0 * jb;
            a -= q0 * b;
            if (a < W || ja + jb > max_j) break;
            float fa = float(a);
            uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(fb * 0.9999985f, fa)));
            jb += q1 * ja;
            b -= q1 * a;
            if (b < W || ja + jb > max_j) break;
            fb = float(b);
        }
#else
        while (true) {
#if R297_FAST_Q1
            // Round 297-B: Gauss-Kuzmin `q == 1` (`41.5%` of all steps) integer SFU-bypass!
            if (a < (b << 1u)) {
                if (a >= b) { a -= b; ja += jb; }
            } else {
                uint32_t q0 = max(2u, uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                ja += q0 * jb;
                a -= q0 * b;
            }
            if (a < W || ja + jb > max_j) break;
            if (b < (a << 1u)) {
                if (b >= a) { b -= a; jb += ja; }
            } else {
                uint32_t q1 = max(2u, uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                jb += q1 * ja;
                b -= q1 * a;
            }
            if (b < W || ja + jb > max_j) break;
#else
            // Round 240-S1: Self-healing `ge0/ge1`-free fp32 Euclid (deletes 6 serial critical-path ops/iter, 100% bit-exact!).
            uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
            ja += q0 * jb;
            a -= q0 * b;
            if (a < W || ja + jb > max_j) break;
            uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
            jb += q1 * ja;
            b -= q1 * a;
            if (b < W || ja + jb > max_j) break;
#endif
        }
#endif
        if (a < W) {
            if (a == 0u || ja > max_j) return;
            uint32_t ta = a; a = b; b = ta;
            uint32_t tj = ja; ja = jb; jb = tj;
            sw = !sw;
        } else if (b < W) {
            if (b == 0u || jb > max_j) return;
        } else {
            return;
        }
    }
    if (a >= W) {
        uint32_t max_j1 = max_j + 1u;
        if (ja + jb > max_j) {
            if (b >= half_u + uint32_t(!sw)) return;
            a = W - b;
            ja = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
            a -= q * b;
            ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
        }
    }
    uint32_t i0 = sw ? b : a;
    uint32_t j0 = sw ? jb : ja;
    uint32_t m1 = sw ? a : b;
    uint32_t j1 = sw ? ja : jb;
    if (i0 == 0u || m1 == 0u) return;
    uint32_t x, j;
    if (i0 < half_u) {
        x = half_u + i0;
        j = j0;
    } else if (m1 <= half_u) {
        x = half_u - m1;
        j = j1;
    } else {
        x = (half_u + i0) - m1;
        j = j0 + j1;
    }
    if (j > max_j) return;
    fk_bob_emit_hit_u30_slim(q_sb_base, packed_dlp, x, j, bob, sb_counts, sb_data);
    if (j + min(j0, j1) > max_j) return;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30_slim(q_sb_base, packed_dlp, x, j, bob, sb_counts, sb_data);
    }
}

template <bool FULL_U32, uint TG_SZ>
inline void fk_xform_bob_scatter_u31_lean_clean_v1_1h_slim_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&tg_pref)[7][TG_SZ],
    uint2 tg_pos,
    uint tid
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 8u) {
            uint32_t q_orig = (tid + k_off) & 7u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh;
        if (TG_SZ == 128u && il_mode == 1u) {
            // Preserve 16,384-prime interleaving period on tall batches (`B0`: 1.071x) and 8,192 on short (`B6`: 1.070x)!
            sh = (params.max_j > 12288u) ? 7u : 6u;
        } else {
            sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        }
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + (TG_SZ - 1u)) / TG_SZ;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * TG_SZ + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool slow_q = (r <= tg.max_q_fac) || (s == 0xFFFFFFFFu);
    uint32_t prod = 1u;
    uint32_t cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7;
#define R233_MMUL(A, B) (FULL_U32 ? mont_mul_u32((A), (B), r, r_inv32) : mont_mul_u31((A), (B), r, r_inv32))
#define R233_MRED64(AX) (FULL_U32 ? mont_red_u64_u32((AX), r, r_inv32) : mont_red_u64_u31((AX), r, r_inv32))
#define R233_CFWD(K, CV) { \
    uint32_t _cu; \
    if (!slow_q) { \
        _cu = R233_MRED64(uint64_t((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias)); \
    } else if (r == tg.q1[K] || r == tg.q2[K] || r == tg.q3[K]) { \
        _cu = 0u; \
    } else { \
        int64_t _num = (s == 0xFFFFFFFFu) ? (int64_t(tg.u1[K]) + r_bias) : ((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias); \
        _cu = R233_MRED64(uint64_t(_num)); \
    } \
    CV = _cu; \
    if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = prod; \
    if (_cu != 0u) prod = ((K) == 0u) ? mont_red32_u30(_cu, r, r_inv32) : R233_MMUL(prod, _cu); \
}
    R233_CFWD(0u, cu0);
    R233_CFWD(1u, cu1);
    R233_CFWD(2u, cu2);
    R233_CFWD(3u, cu3);
    R233_CFWD(4u, cu4);
    R233_CFWD(5u, cu5);
    R233_CFWD(6u, cu6);
    R233_CFWD(7u, cu7);
#undef R233_CFWD

    uint32_t inv_all = kaliski_mod_inv_u31(mont_red32_u30(prod, r, r_inv32), r, r_inv32);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    uint32_t root0 = 0xFFFFFFFFu;
    bool proj = (s == 0xFFFFFFFFu);
#define R233_CBWD(K, CV) { \
    uint32_t _cu = CV; \
    if (_cu != 0u) { \
        uint32_t _ci = ((K) > 0u) ? R233_MMUL(run_inv, tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid]) : mont_red32_u30(run_inv, r, r_inv32); \
        if ((K) > 0u) run_inv = R233_MMUL(run_inv, _cu); \
        int64_t _vnum = proj ? (int64_t(tg.v1[K]) + r_bias) : ((int64_t(tg.v0[K]) - int64_t(tg.v1[K]) * s64) + r_bias); \
        uint32_t _cv = R233_MRED64(uint64_t(_vnum)); \
        uint32_t _rt = R233_MMUL((_cv == 0u) ? 0u : (r - _cv), _ci); \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = _rt; else root0 = _rt; \
    } else { \
        if ((K) > 0u) tg_pref[((K) > 0u) ? ((K) - 1u) : 0u][tid] = 0xFFFFFFFFu; else root0 = 0xFFFFFFFFu; \
    } \
}
    R233_CBWD(7u, cu7);
    R233_CBWD(6u, cu6);
    R233_CBWD(5u, cu5);
    R233_CBWD(4u, cu4);
    R233_CBWD(3u, cu3);
    R233_CBWD(2u, cu2);
    R233_CBWD(1u, cu1);
    R233_CBWD(0u, cu0);
#undef R233_CBWD
#undef R233_MMUL
#undef R233_MRED64

    if (root0 != 0xFFFFFFFFu) {
        fk_walk_prime_bob_u30_v1_1h_slim(tg.q_orig[0], r, root0, packed_dlp, tg.tj[0], params, bob, sb_counts, sb_data);
    }
    for (uint k = 1u; k < 8u; k++) {
        uint32_t root_ij = tg_pref[k - 1u][tid];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_v1_1h_slim(tg.q_orig[k], r, root_ij, packed_dlp, tg.tj[k], params, bob, sb_counts, sb_data);
        }
    }
}

kernel void fk_xform_bob_scatter_u31_slim_t128(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][128];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_slim_impl<false, 128u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u32_slim_t128(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][128];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_slim_impl<true, 128u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u32_slim_t256(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_slim_impl<true, 256u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

// ============================================================================
// Round 182-A: Universal Zero-Stack 16-Way `clean_v1_1h_16q` (`u31_lean` + `u32_lean`)!
// Amortizes `u30_fb` DRAM load, `decode_u30`, `mont_inv32`, & `kaliski_mod_inv_u31` over 16 tiles
// in `14,916 B <= 16,384 B` TG-SRAM (EXACT 2 TGs/core!) with ZERO stack spill (`cu_nz_mask` + 4-op `_cu`
// recompute in CBWD) + `R172-A` 2-step swap-free Euclid + `R180-A` 64-bit shifted `sb_data` emit!
// ============================================================================
struct U31LeanTg16 {
    int32_t u0[16];
    int32_t u1[16];
    int32_t v0[16];
    int32_t v1[16];
    uint32_t q1[16];
    uint32_t q2[16];
    uint32_t q3[16];
    uint32_t tj[16];
    uint32_t q_orig[16];
    uint32_t max_q_fac;
};

template <bool FULL_U32>
inline void fk_xform_bob_scatter_u31_lean_clean_v1_1h_16q_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg16 &tg,
    threadgroup uint32_t (&tg_pref)[14][256],
    uint2 tg_pos,
    uint tid
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t k_off = tg_pos.x & 15u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 16u) {
            uint32_t q_orig = (tid + k_off) & 15u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool slow_q = (r <= tg.max_q_fac) || (s == 0xFFFFFFFFu);
    uint32_t prod = 1u;
    uint32_t pref15 = 1u;
    uint32_t cu_nz_mask = 0u;
#define R182_MMUL(A, B) (FULL_U32 ? mont_mul_u32((A), (B), r, r_inv32) : mont_mul_u31((A), (B), r, r_inv32))
#define R182_MRED64(AX) (FULL_U32 ? mont_red_u64_u32((AX), r, r_inv32) : mont_red_u64_u31((AX), r, r_inv32))
    for (uint k = 0u; k < 16u; k++) {
        if (k >= 1u && k <= 14u) {
            tg_pref[k - 1u][tid] = prod;
        } else if (k == 15u) {
            pref15 = prod;
        }
        uint32_t _cu;
        if (!slow_q) {
            _cu = R182_MRED64(uint64_t((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * s64) + r_bias));
        } else if (r == tg.q1[k] || r == tg.q2[k] || r == tg.q3[k]) {
            _cu = 0u;
        } else {
            int64_t _num = (s == 0xFFFFFFFFu) ? (int64_t(tg.u1[k]) + r_bias) : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * s64) + r_bias);
            _cu = R182_MRED64(uint64_t(_num));
        }
        if (_cu != 0u) {
            cu_nz_mask |= (1u << k);
            prod = (k == 0u) ? mont_red32_u30(_cu, r, r_inv32) : R182_MMUL(prod, _cu);
        }
    }
    if (cu_nz_mask == 0u) return;

    uint32_t inv_all = kaliski_mod_inv_u31(mont_red32_u30(prod, r, r_inv32), r, r_inv32);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    uint32_t root0 = 0xFFFFFFFFu;
    bool proj = (s == 0xFFFFFFFFu);
    for (int ki = 15; ki >= 0; ki--) {
        uint k = uint(ki);
        uint32_t _rt = 0xFFFFFFFFu;
        if ((cu_nz_mask & (1u << k)) != 0u) {
            uint32_t _ci = (k > 0u)
                ? R182_MMUL(run_inv, (k == 15u) ? pref15 : tg_pref[k - 1u][tid])
                : mont_red32_u30(run_inv, r, r_inv32);
            if (k > 0u) {
                int64_t _unum = proj ? (int64_t(tg.u1[k]) + r_bias) : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * s64) + r_bias);
                uint32_t _cu = R182_MRED64(uint64_t(_unum));
                run_inv = R182_MMUL(run_inv, _cu);
            }
            int64_t _vnum = proj ? (int64_t(tg.v1[k]) + r_bias) : ((int64_t(tg.v0[k]) - int64_t(tg.v1[k]) * s64) + r_bias);
            uint32_t _cv = R182_MRED64(uint64_t(_vnum));
            _rt = R182_MMUL((_cv == 0u) ? 0u : (r - _cv), _ci);
        }
        if (k == 0u) {
            root0 = _rt;
        } else if (k == 15u) {
            pref15 = _rt;
        } else {
            tg_pref[k - 1u][tid] = _rt;
        }
    }
#undef R182_MMUL
#undef R182_MRED64

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t num_stripes = bob.num_stripes;
    uint32_t total_sb = 16u * num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    for (uint k = 0u; k < 16u; k++) {
        uint32_t root_ij = (k == 0u) ? root0 : ((k == 15u) ? pref15 : tg_pref[k - 1u][tid]);
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_v1_1h_fast(tg.q_orig[k], r, root_ij, packed_dlp, tg.tj[k], half_u, sb_cshift, s_shift, s_mask, total_sb, sb_cap, num_stripes, sb_counts, sb_data);
        }
    }
}

kernel void fk_xform_bob_scatter_u31_lean_clean_v1_1h_16q(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg16 tg;
    threadgroup uint32_t tg_pref[14][256];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_16q_impl<false>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u32_lean_clean_v1_1h_16q(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg16 tg;
    threadgroup uint32_t tg_pref[14][256];
    fk_xform_bob_scatter_u31_lean_clean_v1_1h_16q_impl<true>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_reg8(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_reg8_impl<0u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_reg8b(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_reg8_impl<1u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_reg8k(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    fk_xform_bob_scatter_u31_lean_tgp_reg8_impl<2u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, 0u);
}

kernel void fk_xform_bob_scatter_u31_lean_tgp_reg8_2tg(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t tg_pref[7][256];
    threadgroup uint32_t tg_occ_cap[2048];
    if (bob._pad1 == 0xFFFFFFFFu) {
        tg_occ_cap[tid] = tid;
    }
    uint32_t occ_xor = (bob._pad1 == 0xFFFFFFFFu) ? tg_occ_cap[tid & 255u] : 0u;
    fk_xform_bob_scatter_u31_lean_tgp_reg8_impl<2u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, tg_pref, tg_pos, tid, occ_xor);
}

// Round 105 Track A2: 16-Tile True 16-Way Batch-Inversion Montgomery `u30_big` (`15.4 KB` TG SRAM = 2 TGs/core!)
// Cuts `u30_fb` DRAM reads `-50%`, `mont_inv32_u30` `-50%`, AND `mod_inv_u32_u30` `-50%` across `<= 16`-tile slabs
// while using FEWER registers (`18` vs `24` array regs) via bank-conflict-free `tg_pref[14][256]` + `cu` recompute!
kernel void fk_xform_bob_scatter_u30_l1_mont_16q(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]], // _pad0 = q_slab_cnt <= 16, _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_sub_cnt = min(16u, bob._pad0);
    uint32_t k_off = (q_sub_cnt == 16u) ? (tg_pos.x & 15u)
                   : ((q_sub_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % q_sub_cnt));
    threadgroup SpecialQLattice tg_lats[16];   // 1,024 B
    threadgroup int32_t tg_u0[16];             //    64 B
    threadgroup int32_t tg_u1[16];             //    64 B
    threadgroup int32_t tg_v0[16];             //    64 B
    threadgroup int32_t tg_v1[16];             //    64 B
    threadgroup uint32_t tg_tj[16];            //    64 B
    threadgroup uint32_t tg_q_orig[16];        //    64 B
    threadgroup bool tg_bias_ok[16];           //    16 B
    threadgroup uint32_t tg_max_q_fac;
    threadgroup bool tg_all_fast_bias;
    threadgroup uint32_t tg_pref[14][256];     // 14,336 B -> total 15,768 B <= 16,384 B (exact 2 TGs/core!)
    if (tid < 32u) {
        uint32_t qm = 0u;
        bool bok = true;
        if (tid < q_sub_cnt) {
            uint32_t q_orig = (q_sub_cnt == 16u) ? ((tid + k_off) & 15u)
                            : ((q_sub_cnt == 8u) ? ((tid + k_off) & 7u) : ((tid + k_off) % q_sub_cnt));
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg_lats[tid] = l;
            tg_u0[tid] = int32_t(l.u0);
            tg_u1[tid] = int32_t(l.u1);
            tg_v0[tid] = int32_t(l.v0);
            tg_v1[tid] = int32_t(l.v1);
            tg_tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg_q_orig[tid] = q_orig;
            bok = (uint64_t(l.u0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.u1 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v1 + (1ll << 29)) < (1ull << 30));
            tg_bias_ok[tid] = bok;
            qm = (l.is_rat_q == 2u) ? uint32_t(l.qs_lim64)
               : ((l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32)
                                     : ((l.qs > 1ull) ? 0xFFFFFFFFu : 0u));
        }
        uint32_t max_qm = simd_max(qm);
        bool all_bok = simd_all(bok);
        if (tid == 0u) {
            tg_max_q_fac = max_qm;
            tg_all_fast_bias = all_bok;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool r115_opt = (params.bucket_lp_base & 0x10000000u) != 0u;
    bool u31_fast = r115_opt && ((params.bucket_lp_base & 0x00080000u) == 0u);

    // Round 164-B2: Zero-Spill In-Place `tg_pref[14][256]` + `root0`/`pref15` Overwrite!
    // Deletes `cv_arr[16]` (64 B stack spill per thread!) and defers `cv` to the backward pass!
    uint32_t pref15 = 1u;
    uint32_t cu_nz_mask = 0u;
    uint32_t prod = 1u;
    bool fast_lane = (r > tg_max_q_fac && tg_all_fast_bias && s != 0xFFFFFFFFu);

    if (fast_lane) {
        if (u31_fast) {
            int32_t s32 = int32_t(s);
            for (uint k = 0u; k < q_sub_cnt; k++) {
                if (k >= 1u && k <= 14u) {
                    tg_pref[k - 1u][tid] = prod;
                } else if (k == 15u) {
                    pref15 = prod;
                }
                uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg_u0[k]) - int64_t(tg_u1[k]) * int64_t(s32)) + r_bias), r, r_inv32);
                if (cu != 0u) {
                    cu_nz_mask |= (1u << k);
                    prod = mont_mul_u31(prod, cu, r, r_inv32);
                }
            }
        } else {
            for (uint k = 0u; k < q_sub_cnt; k++) {
                if (k >= 1u && k <= 14u) {
                    tg_pref[k - 1u][tid] = prod;
                } else if (k == 15u) {
                    pref15 = prod;
                }
                SpecialQLattice lat = tg_lats[k];
                uint32_t cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                if (cu != 0u) {
                    cu_nz_mask |= (1u << k);
                    prod = mont_mul_u30(prod, cu, r, r_inv32);
                }
            }
        }
    } else {
        for (uint k = 0u; k < q_sub_cnt; k++) {
            if (k >= 1u && k <= 14u) {
                tg_pref[k - 1u][tid] = prod;
            } else if (k == 15u) {
                pref15 = prod;
            }
            SpecialQLattice lat = tg_lats[k];
            bool skip_q = false;
            if (lat.is_rat_q == 2u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                skip_q = (r == q1 || r == q2);
            } else if (lat.is_rat_q == 3u) {
                uint32_t q1 = uint32_t(lat.qs_inv64);
                uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                uint32_t q3 = uint32_t(lat.qs_lim64);
                skip_q = (r == q1 || r == q2 || r == q3);
            } else if (lat.qs > 1ull) {
                skip_q = (mont_red_u64_u30(lat.qs, r, r_inv32) == 0u);
            }
            if (skip_q) {
                continue;
            }
            uint32_t cu;
            if (tg_bias_ok[k]) {
                cu = (s == 0xFFFFFFFFu)
                    ? mont_red_u64_u30(uint64_t(lat.u1 + r_bias), r, r_inv32)
                    : mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
            } else {
                cu = (s == 0xFFFFFFFFu)
                    ? mont_red_i64_u30(lat.u1, r, r_inv32)
                    : mont_red_i64_u30(lat.u0 - lat.u1 * s64, r, r_inv32);
            }
            if (cu != 0u) {
                cu_nz_mask |= (1u << k);
                prod = mont_mul_u30(prod, cu, r, r_inv32);
            }
        }
    }
    if (cu_nz_mask == 0u) return;

    uint32_t inv_all = mod_inv_u32_u30(mont_red32_u30(prod, r, r_inv32), r);
    if (inv_all == 0xFFFFFFFFu) return;
    uint32_t run_inv = inv_all;
    uint32_t root0 = 0xFFFFFFFFu;
    if (fast_lane && u31_fast) {
        int32_t s32 = int32_t(s);
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint uk = uint(k);
            uint32_t root_ij = 0xFFFFFFFFu;
            if ((cu_nz_mask & (1u << uk)) != 0u) {
                uint32_t cu_inv_r = (uk == 0u)
                    ? mont_red32_u30(run_inv, r, r_inv32)
                    : mont_mul_u31(run_inv, (uk == 15u) ? pref15 : tg_pref[uk - 1u][tid], r, r_inv32);
                if (uk > 0u) {
                    uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg_u0[uk]) - int64_t(tg_u1[uk]) * int64_t(s32)) + r_bias), r, r_inv32);
                    run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg_v0[uk]) - int64_t(tg_v1[uk]) * int64_t(s32)) + r_bias), r, r_inv32);
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
            }
            if (uk == 0u) {
                root0 = root_ij;
            } else if (uk == 15u) {
                pref15 = root_ij;
            } else {
                tg_pref[uk - 1u][tid] = root_ij;
            }
        }
    } else {
        for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
            uint uk = uint(k);
            uint32_t root_ij = 0xFFFFFFFFu;
            if ((cu_nz_mask & (1u << uk)) != 0u) {
                uint32_t cu_inv_r = (uk == 0u)
                    ? mont_red32_u30(run_inv, r, r_inv32)
                    : mont_mul_u30(run_inv, (uk == 15u) ? pref15 : tg_pref[uk - 1u][tid], r, r_inv32);
                SpecialQLattice lat = tg_lats[uk];
                if (uk > 0u) {
                    uint32_t cu = tg_bias_ok[uk]
                        ? ((s == 0xFFFFFFFFu)
                            ? mont_red_u64_u30(uint64_t(lat.u1 + r_bias), r, r_inv32)
                            : mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32))
                        : ((s == 0xFFFFFFFFu)
                            ? mont_red_i64_u30(lat.u1, r, r_inv32)
                            : mont_red_i64_u30(lat.u0 - lat.u1 * s64, r, r_inv32));
                    run_inv = mont_mul_u30(run_inv, cu, r, r_inv32);
                }
                uint32_t cv = tg_bias_ok[uk]
                    ? ((s == 0xFFFFFFFFu)
                        ? mont_red_u64_u30(uint64_t(lat.v1 + r_bias), r, r_inv32)
                        : mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32))
                    : ((s == 0xFFFFFFFFu)
                        ? mont_red_i64_u30(lat.v1, r, r_inv32)
                        : mont_red_i64_u30(lat.v0 - lat.v1 * s64, r, r_inv32));
                uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                root_ij = mont_mul_u30(neg_cv, cu_inv_r, r, r_inv32);
            }
            if (uk == 0u) {
                root0 = root_ij;
            } else if (uk == 15u) {
                pref15 = root_ij;
            } else {
                tg_pref[uk - 1u][tid] = root_ij;
            }
        }
    }

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    for (uint k = 0u; k < q_sub_cnt; k++) {
        uint32_t root_ij = (k == 0u) ? root0 : ((k == 15u) ? pref15 : tg_pref[k - 1u][tid]);
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30_fast(tg_q_orig[k], r, root_ij, packed_dlp, even_pack, r115_opt, tg_tj[k], half_u, sb_cshift, bob, sb_counts, sb_data);
        }
    }
}

// Round 105/118 Track A1: 16-Tile Dual-Half `2x8` Zero-Carry `u31` + Narrow-`i32` Montgomery `u30_big`!
// Shares `u30_fb` load + `decode_u30_u31_r_dlp` + `mont_inv32_u30` across two 8-tile halves (1.4 KB TG SRAM =
// full 4-TG/core occupancy!), keeping active L2-TLB scatter footprint at ONLY 8 tiles while halving `u30_fb` DRAM!
kernel void fk_xform_bob_scatter_u30_l1_mont_16q_2x8(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]], // _pad0 = q_slab_cnt <= 16, _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_tot = min(16u, bob._pad0);
    threadgroup SpecialQLattice tg_lats[16];
    threadgroup int32_t tg_u0[16];
    threadgroup int32_t tg_u1[16];
    threadgroup int32_t tg_v0[16];
    threadgroup int32_t tg_v1[16];
    threadgroup uint32_t tg_tj[16];
    threadgroup uint32_t tg_q_orig[16];
    threadgroup bool tg_bias_ok[16];
    threadgroup uint32_t tg_max_q_fac;
    threadgroup bool tg_all_fast_bias;
    if (tid < 32u) {
        uint32_t qm = 0u;
        bool bok = true;
        if (tid < q_tot) {
            uint32_t h_base = tid & ~7u;
            uint32_t h_cnt = min(8u, q_tot - h_base);
            uint32_t h_off = (h_cnt == 8u) ? (tg_pos.x & 7u) : (tg_pos.x % h_cnt);
            uint32_t local_i = tid - h_base;
            uint32_t q_orig = h_base + ((h_cnt == 8u) ? ((local_i + h_off) & 7u) : ((local_i + h_off) % h_cnt));
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg_lats[tid] = l;
            tg_u0[tid] = int32_t(l.u0);
            tg_u1[tid] = int32_t(l.u1);
            tg_v0[tid] = int32_t(l.v0);
            tg_v1[tid] = int32_t(l.v1);
            tg_tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg_q_orig[tid] = q_orig;
            bok = (uint64_t(l.u0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v0 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.u1 + (1ll << 29)) < (1ull << 30))
                && (uint64_t(l.v1 + (1ll << 29)) < (1ull << 30));
            tg_bias_ok[tid] = bok;
            qm = (l.is_rat_q == 2u) ? uint32_t(l.qs_lim64)
               : ((l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32)
                                     : ((l.qs > 1ull) ? 0xFFFFFFFFu : 0u));
        }
        uint32_t max_qm = simd_max(qm);
        bool all_bok = simd_all(bok);
        if (tid == 0u) {
            tg_max_q_fac = max_qm;
            tg_all_fast_bias = all_bok;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t tg_raw = tg_pos.x;
    uint32_t il_mode = ((bob.q_off_flags >> 29u) & 1u) | (((bob.q_off_flags >> 31u) & 1u) << 1u);
    if (il_mode != 0u) {
        uint32_t sh = (il_mode == 1u) ? 6u : ((il_mode == 2u) ? 7u : 5u);
        uint32_t mask = (1u << sh) - 1u;
        uint32_t n_tg = (n_u30 + 255u) >> 8u;
        uint32_t base_n = n_tg & ~mask;
        if (tg_raw < base_n) {
            uint32_t cols = base_n >> sh;
            tg_raw = (tg_raw & mask) * cols + (tg_raw >> sh);
        }
    }
    uint32_t p_idx = tg_raw * 256u + tid;
    if (p_idx >= n_u30) return;
    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;
    uint32_t s = fp.s;
    uint32_t r_inv32 = mont_inv32_u30(r);
    int64_t s64 = int64_t(s);
    int64_t r_bias = int64_t(uint64_t(r) << 30);
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    bool r115_opt = (params.bucket_lp_base & 0x10000000u) != 0u;
    bool u31_fast = r115_opt && ((params.bucket_lp_base & 0x00080000u) == 0u);
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    bool fast_lane = (r > tg_max_q_fac && tg_all_fast_bias && s != 0xFFFFFFFFu);

    for (uint h_base = 0u; h_base < q_tot; h_base += 8u) {
        uint q_sub_cnt = min(8u, q_tot - h_base);
        uint32_t cu_arr[8];
        uint32_t cv_arr[8];
        uint32_t pref[8];
        uint32_t prod = 1u;
        if (fast_lane) {
            if (u31_fast) {
                int32_t s32 = int32_t(s);
                for (uint k = 0u; k < q_sub_cnt; k++) {
                    uint idx = h_base + k;
                    uint32_t cu = mont_red_u64_u31(uint64_t((int64_t(tg_u0[idx]) - int64_t(tg_u1[idx]) * int64_t(s32)) + r_bias), r, r_inv32);
                    uint32_t cv = mont_red_u64_u31(uint64_t((int64_t(tg_v0[idx]) - int64_t(tg_v1[idx]) * int64_t(s32)) + r_bias), r, r_inv32);
                    cu_arr[k] = cu;
                    cv_arr[k] = cv;
                    pref[k] = prod;
                    if (cu != 0u) {
                        prod = mont_mul_u31(prod, cu, r, r_inv32);
                    }
                }
            } else {
                for (uint k = 0u; k < q_sub_cnt; k++) {
                    SpecialQLattice lat = tg_lats[h_base + k];
                    uint32_t cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                    uint32_t cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                    cu_arr[k] = cu;
                    cv_arr[k] = cv;
                    pref[k] = prod;
                    if (cu != 0u) {
                        prod = mont_mul_u30(prod, cu, r, r_inv32);
                    }
                }
            }
        } else {
            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[h_base + k];
                bool skip_q = false;
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    skip_q = (r == q1 || r == q2);
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    skip_q = (r == q1 || r == q2 || r == q3);
                } else if (lat.qs > 1ull) {
                    skip_q = (mont_red_u64_u30(lat.qs, r, r_inv32) == 0u);
                }
                if (skip_q) {
                    cu_arr[k] = 0u;
                    cv_arr[k] = 0u;
                    pref[k] = prod;
                    continue;
                }
                uint32_t cu, cv;
                if (tg_bias_ok[h_base + k]) {
                    if (s == 0xFFFFFFFFu) {
                        cu = mont_red_u64_u30(uint64_t(lat.u1 + r_bias), r, r_inv32);
                        cv = mont_red_u64_u30(uint64_t(lat.v1 + r_bias), r, r_inv32);
                    } else {
                        cu = mont_red_u64_u30(uint64_t((lat.u0 - lat.u1 * s64) + r_bias), r, r_inv32);
                        cv = mont_red_u64_u30(uint64_t((lat.v0 - lat.v1 * s64) + r_bias), r, r_inv32);
                    }
                } else if (s == 0xFFFFFFFFu) {
                    cu = mont_red_i64_u30(lat.u1, r, r_inv32);
                    cv = mont_red_i64_u30(lat.v1, r, r_inv32);
                } else {
                    cu = mont_red_i64_u30(lat.u0 - lat.u1 * s64, r, r_inv32);
                    cv = mont_red_i64_u30(lat.v0 - lat.v1 * s64, r, r_inv32);
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mont_mul_u30(prod, cu, r, r_inv32);
                }
            }
        }
        uint32_t inv_all = mod_inv_u32_u30(mont_red32_u30(prod, r, r_inv32), r);
        if (inv_all == 0xFFFFFFFFu) continue;
        uint32_t run_inv = inv_all;
        if (u31_fast) {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = cu_arr[k];
                if (cu != 0u) {
                    uint32_t cu_inv_r = mont_mul_u31(run_inv, pref[k], r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u31(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = cv_arr[k];
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    cv_arr[k] = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    cv_arr[k] = 0xFFFFFFFFu;
                }
            }
        } else {
            for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                uint32_t cu = cu_arr[k];
                if (cu != 0u) {
                    uint32_t cu_inv_r = mont_mul_u30(run_inv, pref[k], r, r_inv32);
                    if (k > 0) {
                        run_inv = mont_mul_u30(run_inv, cu, r, r_inv32);
                    }
                    uint32_t cv = cv_arr[k];
                    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                    cv_arr[k] = mont_mul_u30(neg_cv, cu_inv_r, r, r_inv32);
                } else {
                    cv_arr[k] = 0xFFFFFFFFu;
                }
            }
        }
        for (uint k = 0u; k < q_sub_cnt; k++) {
            uint32_t root_ij = cv_arr[k];
            if (root_ij != 0xFFFFFFFFu) {
                fk_walk_prime_bob_u30_fast(tg_q_orig[h_base + k], r, root_ij, packed_dlp, even_pack, r115_opt, tg_tj[h_base + k], half_u, sb_cshift, bob, sb_counts, sb_data);
            }
        }
    }
}

// Round 103 Track A1: Dedicated Medium-Prime (`r in (128k, ~4M]`) Per-Stripe 8-Hit Atomic-Coalescing
// + 1-Thread-per-`(prime, q)` Kernel (`fk_u30_med_l1`)!
//   1. `r <= 4M` (~0.75% of primes) emits ~45-50% of all `u30_l1` hits with 2..18 consecutive hits per
//      64-row stripe (`j` is strictly non-decreasing in FK walk!). Coalescing up to 8 hits per stripe
//      into ONE `atomic_fetch_add(..., cnt)` + contiguous 4KB-block burst write slashes global atomics ~33%!
//   2. Launching `(ceil(n_u30_med / 256), q_cnt)` gives each `(prime, q)` its own thread in ascending-`r`
//      LPT order, cutting worst-case thread critical path by 8x and eliminating `cu_arr[8]/pref[8]` regs!
inline void fk_bob_flush_buf_u30(
    uint32_t sb_id,
    uint32_t cnt,
    thread uint32_t *buf,
    uint32_t sb_cshift,
    uint32_t blk_shift,
    uint32_t blk_mask,
    uint32_t total_sb32,
    uint32_t sb_cap,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], cnt, memory_order_relaxed);
    if (pos >= sb_cap) return;
    uint32_t n_wr = min(cnt, sb_cap - pos);
    if (blk_shift != 0u) {
        uint32_t off = pos & blk_mask;
        if (off + n_wr <= (blk_mask + 1u)) {
            uint32_t blk = pos >> blk_shift;
            device uint32_t *dst = sb_data + ((uint64_t(blk * total_sb32 + sb_id) << blk_shift) | uint64_t(off));
            for (uint32_t i = 0u; i < n_wr; i++) {
                dst[i] = buf[i];
            }
        } else {
            for (uint32_t i = 0u; i < n_wr; i++) {
                uint32_t p = pos + i;
                uint32_t blk = p >> blk_shift;
                uint32_t o = p & blk_mask;
                sb_data[(uint64_t(blk * total_sb32 + sb_id) << blk_shift) | uint64_t(o)] = buf[i];
            }
        }
    } else {
        device uint32_t *dst = sb_data + uint64_t(sb_id) * uint64_t(sb_cap) + uint64_t(pos);
        for (uint32_t i = 0u; i < n_wr; i++) {
            dst[i] = buf[i];
        }
    }
}

// Round 126 Track D: Zero-Stack-Spill `tg_buf[8][256]` (`8 KB` TG-SRAM, zero bank conflicts, 4 TGs/core!) flush!
inline void fk_bob_flush_tg_u30(
    uint32_t sb_id,
    uint32_t cnt,
    threadgroup uint32_t tg_buf[8][256],
    uint tid,
    uint32_t sb_cshift,
    uint32_t blk_shift,
    uint32_t blk_mask,
    uint32_t total_sb32,
    uint32_t sb_cap,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], cnt, memory_order_relaxed);
    if (pos >= sb_cap) return;
    uint32_t n_wr = min(cnt, sb_cap - pos);
    if (blk_shift != 0u) {
        uint32_t off = pos & blk_mask;
        if (off + n_wr <= (blk_mask + 1u)) {
            uint32_t blk = pos >> blk_shift;
            device uint32_t *dst = sb_data + ((uint64_t(blk * total_sb32 + sb_id) << blk_shift) | uint64_t(off));
            for (uint32_t i = 0u; i < n_wr; i++) {
                dst[i] = tg_buf[i][tid];
            }
        } else {
            for (uint32_t i = 0u; i < n_wr; i++) {
                uint32_t p = pos + i;
                uint32_t blk = p >> blk_shift;
                uint32_t o = p & blk_mask;
                sb_data[(uint64_t(blk * total_sb32 + sb_id) << blk_shift) | uint64_t(o)] = tg_buf[i][tid];
            }
        }
    } else {
        device uint32_t *dst = sb_data + uint64_t(sb_id) * uint64_t(sb_cap) + uint64_t(pos);
        for (uint32_t i = 0u; i < n_wr; i++) {
            dst[i] = tg_buf[i][tid];
        }
    }
}

template <bool USE_KALISKI>
inline void fk_u30_med_l1_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup uint32_t (&tg_buf)[8][256],
    uint2 tg_pos,
    uint tid
) {
    // Round 126 Track D: Grid `(kc, med_tx)` schedules `p_blk=0` (largest-hit `65k..131k` primes) across ALL `kc`
    // tiles FIRST in true LPT order (eliminating end-of-dispatch tail stalls + 8x less `sb_counts` atomic contention!),
    // while `tg_buf[8][256]` (8 KB TG-SRAM, 0 bank conflicts) eliminates 100% of thread-local stack DRAM spills!
    uint32_t n_med = bob._pad1;
    uint32_t p_idx = tg_pos.y * 256u + tid;
    if (p_idx >= n_med) return;

    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;

    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;

    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t r_inv32 = mont_inv32_u30(r);
    if (lat.is_rat_q == 2u) {
        uint32_t q1 = uint32_t(lat.qs_inv64);
        uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
        if (r == q1 || r == q2) return;
    } else if (lat.is_rat_q == 3u) {
        uint32_t q1 = uint32_t(lat.qs_inv64);
        uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
        uint32_t q3 = uint32_t(lat.qs_lim64);
        if (r == q1 || r == q2 || r == q3) return;
    } else if (lat.qs > 1ull) {
        if (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u) return;
    }

    uint32_t s = fp.s;
    uint32_t cu, cv;
    if (s == 0xFFFFFFFFu) {
        cu = mont_red_i64_u31(lat.u1, r, r_inv32);
        cv = mont_red_i64_u31(lat.v1, r, r_inv32);
    } else {
        int64_t s64 = int64_t(s);
        cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32);
        cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32);
    }
    if (cu == 0u) return;

    // Exact standard `root_ij = (-cv) / cu mod r` with zero `mulhi64` & zero-carry `u31` Montgomery (`r <= 16M << 2^31`)!
    uint32_t cu_red = mont_red32_u30(cu, r, r_inv32);
    uint32_t cu_inv_r = USE_KALISKI ? kaliski_mod_inv_u31(cu_red, r, r_inv32) : mod_inv_u32_u30(cu_red, r);
    if (cu_inv_r == 0xFFFFFFFFu) return;
    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
    uint32_t root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);

    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t q_sb_base = k * bob.num_stripes;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t blk_shift = (bob.stripe_shift >> 8u) & 0xFu;
    uint32_t blk_mask = (blk_shift != 0u) ? ((1u << blk_shift) - 1u) : 0u;
    uint32_t total_sb32 = q_cnt * bob.num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;

    if (root_ij == 0u) {
        uint32_t bcnt = 0u;
        uint32_t cur_sb = 0xFFFFFFFFu;
        for (uint32_t j = 1u; j <= max_j; j++) {
            if (!(even_pack && (j & 1u) == 0u && (half_u & 1u) == 0u)) {
                uint32_t j_zero = j - 1u;
                uint32_t sb_id = q_sb_base + (j_zero >> s_shift);
                if (sb_id != cur_sb || bcnt == 8u) {
                    if (bcnt > 0u) {
                        fk_bob_flush_tg_u30(cur_sb, bcnt, tg_buf, tid, sb_cshift, blk_shift, blk_mask, total_sb32, sb_cap, sb_counts, sb_data);
                    }
                    cur_sb = sb_id;
                    bcnt = 0u;
                }
                tg_buf[bcnt++][tid] = ((j_zero & s_mask) << 22u) | packed_dlp | (half_u & 0x1FFFFu);
            }
        }
        if (bcnt > 0u) {
            fk_bob_flush_tg_u30(cur_sb, bcnt, tg_buf, tid, sb_cshift, blk_shift, blk_mask, total_sb32, sb_cap, sb_counts, sb_data);
        }
        return;
    }

    bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
    uint32_t m1_init = r - root_ij;
    uint32_t a, ja, b, jb;
    bool sw;
    if (m1_init > (r >> 1u)) {
        a = m1_init; ja = 1u;
        b = root_ij; jb = 1u;
        sw = true;
    } else {
        a = r;       ja = 0u;
        b = m1_init; jb = 1u;
        sw = false;
    }
    uint32_t max_j1 = max_j + 1u;
    // Round 185-B + 185-H2: Exact `ja + jb > max_j` 1-step-earlier exit + Cached `float fa, fb` in `fk_u30_med_l1`!
    if (a >= W && b >= W) {
        float fa = float(a);
        float fb = float(b);
        while (true) {
            uint32_t q0 = uint32_t(fast::divide(fa * 0.9999985f, fb));
            uint32_t rem0 = a - q0 * b;
            bool ge0 = (rem0 >= b);
            q0 += uint32_t(ge0);
            rem0 -= ge0 ? b : 0u;
            ja += q0 * jb;
            a = rem0;
            if (a < W || ja + jb > max_j) break;
            fa = float(a);
            uint32_t q1 = uint32_t(fast::divide(fb * 0.9999985f, fa));
            uint32_t rem1 = b - q1 * a;
            bool ge1 = (rem1 >= a);
            q1 += uint32_t(ge1);
            rem1 -= ge1 ? a : 0u;
            jb += q1 * ja;
            b = rem1;
            if (b < W || ja + jb > max_j) break;
            fb = float(b);
        }
        if (a < W) {
            if (a == 0u || ja > max_j) return;
            uint32_t ta = a; a = b; b = ta;
            uint32_t tj = ja; ja = jb; jb = tj;
            sw = !sw;
        } else if (b < W) {
            if (b == 0u || jb > max_j) return;
        } else {
            return;
        }
    }
    if (a >= W) {
        if (fast_exit && ja + jb > max_j) {
            if (b >= half_u + uint32_t(!sw)) return;
            a = W - b;
            ja = max_j1;
        } else {
            uint32_t q = (USE_KALISKI ? fk_div_tail_u30_nodiv(a - W, b) : fk_div_tail_u30(a - W, b)) + 1u;
            a -= q * b;
            ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
        }
    }
    uint32_t i0 = sw ? b : a;
    uint32_t j0 = sw ? jb : ja;
    uint32_t m1 = sw ? a : b;
    uint32_t j1 = sw ? ja : jb;
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t bcnt = 0u;
    uint32_t cur_sb = 0xFFFFFFFFu;
    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) {
            x += i0;
            j += j0;
        } else if (x >= m1) {
            x -= m1;
            j += j1;
        } else {
            x = (x + i0) - m1;
            j += j0 + j1;
        }
        if (j > max_j) break;
        if (!(even_pack && (j & 1u) == 0u && (x & 1u) == 0u)) {
            uint32_t j_zero = j - 1u;
            uint32_t sb_id = q_sb_base + (j_zero >> s_shift);
            if (sb_id != cur_sb || bcnt == 8u) {
                if (bcnt > 0u) {
                    fk_bob_flush_tg_u30(cur_sb, bcnt, tg_buf, tid, sb_cshift, blk_shift, blk_mask, total_sb32, sb_cap, sb_counts, sb_data);
                }
                cur_sb = sb_id;
                bcnt = 0u;
            }
            tg_buf[bcnt++][tid] = ((j_zero & s_mask) << 22u) | packed_dlp | (x & 0x1FFFFu);
        }
    }
    if (bcnt > 0u) {
        fk_bob_flush_tg_u30(cur_sb, bcnt, tg_buf, tid, sb_cshift, blk_shift, blk_mask, total_sb32, sb_cap, sb_counts, sb_data);
    }
}

kernel void fk_u30_med_l1(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[8][256];
    fk_u30_med_l1_impl<false>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_pos, tid);
}

kernel void fk_u30_med_l1_kal(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[8][256];
    fk_u30_med_l1_impl<true>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_pos, tid);
}

// ============================================================================
// Round 222-A — Compile-Time Specialized `BLK10 + EVEN_PACK` `fk_u30_med_l1_r222`!
// Host guarantees: `even_pack == true` && `blk_shift == 10` (`blk_mask == 1023`).
// Preserves full 4 TGs/core (`8 KB` `tg_buf[8][256]`), hoists `q_sb_base` out of the
// inner walk loop via `cur_str`, removes redundant `x & 0x1FFFFu` (`x < W <= 49152`),
// and unrolls the dominant `n_wr == 8u` flush burst (`1.06x–1.10x` faster, 100% bit-exact!).
// ============================================================================
inline void fk_bob_flush_tg_u30_blk10(
    uint32_t sb_id,
    uint32_t cnt,
    threadgroup uint32_t (&tg_buf)[8][256],
    uint tid,
    uint32_t sb_cshift,
    uint32_t total_sb32,
    uint32_t sb_cap,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], cnt, memory_order_relaxed);
    if (pos >= sb_cap) return;
    uint32_t n_wr = min(cnt, sb_cap - pos);
    uint32_t off = pos & 1023u;
    if (off + n_wr <= 1024u) {
        uint32_t blk = pos >> 10u;
        device uint32_t *dst = sb_data + ((uint64_t(blk * total_sb32 + sb_id) << 10u) | uint64_t(off));
        if (n_wr == 8u) {
            dst[0] = tg_buf[0][tid];
            dst[1] = tg_buf[1][tid];
            dst[2] = tg_buf[2][tid];
            dst[3] = tg_buf[3][tid];
            dst[4] = tg_buf[4][tid];
            dst[5] = tg_buf[5][tid];
            dst[6] = tg_buf[6][tid];
            dst[7] = tg_buf[7][tid];
        } else {
            for (uint32_t i = 0u; i < n_wr; i++) {
                dst[i] = tg_buf[i][tid];
            }
        }
    } else {
        for (uint32_t i = 0u; i < n_wr; i++) {
            uint32_t p = pos + i;
            uint32_t blk = p >> 10u;
            uint32_t o = p & 1023u;
            sb_data[(uint64_t(blk * total_sb32 + sb_id) << 10u) | uint64_t(o)] = tg_buf[i][tid];
        }
    }
}

kernel void fk_u30_med_l1_r222(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[8][256];
    uint32_t n_med = bob._pad1;
    uint32_t p_idx = tg_pos.y * 256u + tid;
    if (p_idx >= n_med) return;

    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;

    FbPrimeU30 fp = u30_fb[p_idx];
    if (fp.r_dlp == 0u) return;
    uint32_t r, packed_dlp;
    decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
    if (r < 3u) return;

    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t r_inv32 = mont_inv32_u30(r);
    if (lat.is_rat_q == 2u) {
        uint32_t q1 = uint32_t(lat.qs_inv64);
        uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
        if (r == q1 || r == q2) return;
    } else if (lat.is_rat_q == 3u) {
        uint32_t q1 = uint32_t(lat.qs_inv64);
        uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
        uint32_t q3 = uint32_t(lat.qs_lim64);
        if (r == q1 || r == q2 || r == q3) return;
    } else if (lat.qs > 1ull) {
        if (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u) return;
    }

    uint32_t s = fp.s;
    uint32_t cu, cv;
    if (s == 0xFFFFFFFFu) {
        cu = mont_red_i64_u31(lat.u1, r, r_inv32);
        cv = mont_red_i64_u31(lat.v1, r, r_inv32);
    } else {
        int64_t s64 = int64_t(s);
        cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32);
        cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32);
    }
    if (cu == 0u) return;

    uint32_t cu_red = mont_red32_u30(cu, r, r_inv32);
    uint32_t cu_inv_r = kaliski_mod_inv_u31(cu_red, r, r_inv32);
    if (cu_inv_r == 0xFFFFFFFFu) return;
    uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
    uint32_t root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);

    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t q_sb_base = k * bob.num_stripes;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t total_sb32 = q_cnt * bob.num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;

    if (root_ij == 0u) {
        uint32_t bcnt = 0u;
        uint32_t cur_str = 0xFFFFFFFFu;
        uint32_t base_w = packed_dlp | (half_u & 0x1FFFFu);
        for (uint32_t j = 1u; j <= max_j; j++) {
            if (((j | half_u) & 1u) != 0u) {
                uint32_t j_zero = j - 1u;
                uint32_t str_id = j_zero >> s_shift;
                if (str_id != cur_str || bcnt == 8u) {
                    if (bcnt > 0u) {
                        fk_bob_flush_tg_u30_blk10(q_sb_base + cur_str, bcnt, tg_buf, tid, sb_cshift, total_sb32, sb_cap, sb_counts, sb_data);
                    }
                    cur_str = str_id;
                    bcnt = 0u;
                }
                tg_buf[bcnt++][tid] = ((j_zero & s_mask) << 22u) | base_w;
            }
        }
        if (bcnt > 0u) {
            fk_bob_flush_tg_u30_blk10(q_sb_base + cur_str, bcnt, tg_buf, tid, sb_cshift, total_sb32, sb_cap, sb_counts, sb_data);
        }
        return;
    }

    bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
    uint32_t m1_init = r - root_ij;
    uint32_t a, ja, b, jb;
    bool sw;
    if (m1_init > (r >> 1u)) {
        a = m1_init; ja = 1u;
        b = root_ij; jb = 1u;
        sw = true;
    } else {
        a = r;       ja = 0u;
        b = m1_init; jb = 1u;
        sw = false;
    }
    uint32_t max_j1 = max_j + 1u;
    if (a >= W && b >= W) {
        float fa = float(a);
        float fb = float(b);
        while (true) {
            uint32_t q0 = uint32_t(fast::divide(fa * 0.9999985f, fb));
            uint32_t rem0 = a - q0 * b;
            bool ge0 = (rem0 >= b);
            q0 += uint32_t(ge0);
            rem0 -= ge0 ? b : 0u;
            ja += q0 * jb;
            a = rem0;
            if (a < W || ja + jb > max_j) break;
            fa = float(a);
            uint32_t q1 = uint32_t(fast::divide(fb * 0.9999985f, fa));
            uint32_t rem1 = b - q1 * a;
            bool ge1 = (rem1 >= a);
            q1 += uint32_t(ge1);
            rem1 -= ge1 ? a : 0u;
            jb += q1 * ja;
            b = rem1;
            if (b < W || ja + jb > max_j) break;
            fb = float(b);
        }
        if (a < W) {
            if (a == 0u || ja > max_j) return;
            uint32_t ta = a; a = b; b = ta;
            uint32_t tj = ja; ja = jb; jb = tj;
            sw = !sw;
        } else if (b < W) {
            if (b == 0u || jb > max_j) return;
        } else {
            return;
        }
    }
    if (a >= W) {
        if (fast_exit && ja + jb > max_j) {
            if (b >= half_u + uint32_t(!sw)) return;
            a = W - b;
            ja = max_j1;
        } else {
            uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
            a -= q * b;
            ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
        }
    }
    uint32_t i0 = sw ? b : a;
    uint32_t j0 = sw ? jb : ja;
    uint32_t m1 = sw ? a : b;
    uint32_t j1 = sw ? ja : jb;
    if (i0 == 0u || m1 == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0 >= half_u && m1 > half_u)) return;

    uint32_t bcnt = 0u;
    uint32_t cur_str = 0xFFFFFFFFu;
    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0;
    while (true) {
        if (x < lim_add) { x += i0; j += j0; }
        else if (x >= m1) { x -= m1; j += j1; }
        else { x = (x + i0) - m1; j += j0 + j1; }
        if (j > max_j) break;
        if (((j | x) & 1u) != 0u) {
            uint32_t j_zero = j - 1u;
            uint32_t str_id = j_zero >> s_shift;
            if (str_id != cur_str || bcnt == 8u) {
                if (bcnt > 0u) {
                    fk_bob_flush_tg_u30_blk10(q_sb_base + cur_str, bcnt, tg_buf, tid, sb_cshift, total_sb32, sb_cap, sb_counts, sb_data);
                }
                cur_str = str_id;
                bcnt = 0u;
            }
            tg_buf[bcnt++][tid] = ((j_zero & s_mask) << 22u) | packed_dlp | x;
        }
    }
    if (bcnt > 0u) {
        fk_bob_flush_tg_u30_blk10(q_sb_base + cur_str, bcnt, tg_buf, tid, sb_cshift, total_sb32, sb_cap, sb_counts, sb_data);
    }
}

// ============================================================================
// Round 224-A1 — Monotonic `j`-Window `<= 8 KB` (`4-TG/core`) TG-SRAM Stripe Coalescer!
// Because `fk_walk` marches `j` monotonically upward, all 256 threads in a 1-tile TG
// (`<= 8,192 B` TG-SRAM = full 4 TGs/core = 1,024 threads/core!) march across `W_STR`
// contiguous stripes in lockstep, accumulate hits in `tg_buf[W_STR * CAP]`, issue ONE
// global `atomic_fetch_add` per stripe (`28x–480x` fewer global atomics!), and perform
// unit-stride contiguous 4KB-block writes into `sb_data` (`2.00x` on `(1M..3.5M]`,
// `1.83x` on `(3.5M..16M]`, `1.41x` on `(16M..64M]`, 100.000% bit-exact!).
// Host guarantees: `even_pack == true`, `blk_shift == 10`, `sb_u32_idx_ok`, `r < 2^31`.
// ============================================================================
template <uint W_STR, uint CAP>
inline void fk_u30_tgwin_1q_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup uint32_t *tg_buf,
    threadgroup atomic_uint *tg_cnt,
    threadgroup uint32_t *tg_gbase,
    uint2 tg_pos,
    uint tid
) {
    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;

    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t tile_stripes = (max_j == 0u) ? 0u : min(bob.num_stripes, (max_j + (1u << s_shift) - 1u) >> s_shift);
    if (tile_stripes == 0u) return;

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t max_j1 = max_j + 1u;
    uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W;
    uint32_t packed_dlp = 0u;

    uint32_t n_band = bob._pad1;
    uint32_t p_idx = tg_pos.y * 256u + tid;
    if (p_idx < n_band) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            uint32_t r;
            decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            bool ok = (r >= 3u);
            uint32_t r_inv32 = ok ? mont_inv32_u30(r) : 0u;
            if (ok) {
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    if (r == q1 || r == q2) ok = false;
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    if (r == q1 || r == q2 || r == q3) ok = false;
                } else if (lat.qs > 1ull) {
                    if (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u) ok = false;
                }
            }
            uint32_t root_ij = 0xFFFFFFFFu;
            if (ok) {
                uint32_t s = fp.s;
                uint32_t cu, cv;
                if (s == 0xFFFFFFFFu) {
                    cu = mont_red_i64_u31(lat.u1, r, r_inv32);
                    cv = mont_red_i64_u31(lat.v1, r, r_inv32);
                } else {
                    int64_t s64 = int64_t(s);
                    cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32);
                    cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32);
                }
                if (cu != 0u) {
                    uint32_t cu_red = mont_red32_u30(cu, r, r_inv32);
                    uint32_t cu_inv_r = kaliski_mod_inv_u31(cu_red, r, r_inv32);
                    if (cu_inv_r != 0xFFFFFFFFu) {
                        uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                        root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                    }
                }
            }
            if (root_ij == 0u) {
                i0 = 0u; j0 = 1u; m1 = W; j1 = 1u;
                x = half_u; j = 1u; lim_add = W;
            } else if (root_ij != 0xFFFFFFFFu) {
                bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
                uint32_t m1_init = r - root_ij;
                uint32_t a, ja, b, jb;
                bool sw;
                if (m1_init > (r >> 1u)) {
                    a = m1_init; ja = 1u;
                    b = root_ij; jb = 1u;
                    sw = true;
                } else {
                    a = r;       ja = 0u;
                    b = m1_init; jb = 1u;
                    sw = false;
                }
                bool euc_ok = true;
                if (a >= W && b >= W) {
                    float fa = float(a);
                    float fb = float(b);
                    while (true) {
                        uint32_t q0 = uint32_t(fast::divide(fa * 0.9999985f, fb));
                        uint32_t rem0 = a - q0 * b;
                        bool ge0 = (rem0 >= b);
                        q0 += uint32_t(ge0);
                        rem0 -= ge0 ? b : 0u;
                        ja += q0 * jb;
                        a = rem0;
                        if (a < W || ja + jb > max_j) break;
                        fa = float(a);
                        uint32_t q1 = uint32_t(fast::divide(fb * 0.9999985f, fa));
                        uint32_t rem1 = b - q1 * a;
                        bool ge1 = (rem1 >= a);
                        q1 += uint32_t(ge1);
                        rem1 -= ge1 ? a : 0u;
                        jb += q1 * ja;
                        b = rem1;
                        if (b < W || ja + jb > max_j) break;
                        fb = float(b);
                    }
                    if (a < W) {
                        if (a == 0u || ja > max_j) {
                            euc_ok = false;
                        } else {
                            uint32_t ta = a; a = b; b = ta;
                            uint32_t tj = ja; ja = jb; jb = tj;
                            sw = !sw;
                        }
                    } else if (b < W) {
                        if (b == 0u || jb > max_j) euc_ok = false;
                    } else {
                        euc_ok = false;
                    }
                }
                if (euc_ok && a >= W) {
                    if (fast_exit && ja + jb > max_j) {
                        if (b >= half_u + uint32_t(!sw)) {
                            euc_ok = false;
                        } else {
                            a = W - b;
                            ja = max_j1;
                        }
                    } else {
                        uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
                        a -= q * b;
                        ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                    }
                }
                if (euc_ok) {
                    uint32_t ti0 = sw ? b : a;
                    uint32_t tj0 = sw ? jb : ja;
                    uint32_t tm1 = sw ? a : b;
                    uint32_t tj1 = sw ? ja : jb;
                    if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                        i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1;
                        lim_add = W - i0;
                        if (i0 < half_u) { x = half_u + i0; j = j0; }
                        else if (m1 <= half_u) { x = half_u - m1; j = j1; }
                        else { x = (half_u + i0) - m1; j = j0 + j1; }
                    }
                }
            }
        }
    }

    uint32_t q_sb_base = k * bob.num_stripes;
    uint32_t total_sb32 = q_cnt * bob.num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    constexpr uint32_t TH_PER = 256u / W_STR;
    uint32_t my_sb = tid / TH_PER;
    uint32_t lane = tid % TH_PER;

    for (uint32_t sb0 = 0u; sb0 < tile_stripes; sb0 += W_STR) {
        if (tid < W_STR) {
            atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t j_end = min(max_j, (sb0 + W_STR) << s_shift);
        while (j <= j_end) {
            if (((j | x) & 1u) != 0u) {
                uint32_t j_zero = j - 1u;
                uint32_t loc_sb = (j_zero >> s_shift) - sb0;
                uint32_t val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
                uint32_t slot = atomic_fetch_add_explicit(&tg_cnt[loc_sb], 1u, memory_order_relaxed);
                if (slot < CAP) {
                    tg_buf[loc_sb * CAP + slot] = val;
                } else {
                    uint32_t sb_id = q_sb_base + sb0 + loc_sb;
                    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
                    if (pos < sb_cap) {
                        uint64_t idx = (uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u);
                        sb_data[idx] = val;
                    }
                }
            }
            if (x < lim_add) { x += i0; j += j0; }
            else if (x >= m1) { x -= m1; j += j1; }
            else { x = (x + i0) - m1; j += j0 + j1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < W_STR) {
            uint32_t c = min(atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed), CAP);
            uint32_t sb_id = q_sb_base + sb0 + tid;
            tg_gbase[tid] = (c > 0u && (sb0 + tid) < tile_stripes)
                ? atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], c, memory_order_relaxed)
                : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sb0 + my_sb) < tile_stripes) {
            uint32_t c = min(atomic_load_explicit(&tg_cnt[my_sb], memory_order_relaxed), CAP);
            if (c > 0u) {
                uint32_t gb = tg_gbase[my_sb];
                uint32_t sb_id = q_sb_base + sb0 + my_sb;
                uint32_t b0 = gb >> 10u;
                uint32_t b1 = (gb + c - 1u) >> 10u;
                if (b0 == b1 && gb + c <= sb_cap) {
                    device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                    threadgroup const uint32_t *src = tg_buf + my_sb * CAP;
                    for (uint32_t i = lane; i < c; i += TH_PER) {
                        dst[i] = src[i];
                    }
                } else {
                    for (uint32_t i = lane; i < c; i += TH_PER) {
                        uint32_t pos = gb + i;
                        if (pos < sb_cap) {
                            uint64_t idx = (uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u);
                            sb_data[idx] = tg_buf[my_sb * CAP + i];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4*480*4 + 32 = 7,712 B <= 8,192 B (4 TGs/core!) — target band `(1.0M .. 3.5M]` (2.00x!)
kernel void fk_u30_tgwin_1q_w4_c480(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[4 * 480];
    threadgroup atomic_uint tg_cnt[4];
    threadgroup uint32_t tg_gbase[4];
    fk_u30_tgwin_1q_impl<4u, 480u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// 16*120*4 + 128 = 7,808 B <= 8,192 B (4 TGs/core!) — target band `(3.5M .. 16M]` (1.83x!)
kernel void fk_u30_tgwin_1q_w16_c120(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[16 * 120];
    threadgroup atomic_uint tg_cnt[16];
    threadgroup uint32_t tg_gbase[16];
    fk_u30_tgwin_1q_impl<16u, 120u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// 64*28*4 + 512 = 7,680 B <= 8,192 B (4 TGs/core!) — target band `(16M .. 64M]` (1.41x!)
kernel void fk_u30_tgwin_1q_w64_c28(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[64 * 28];
    threadgroup atomic_uint tg_cnt[64];
    threadgroup uint32_t tg_gbase[64];
    fk_u30_tgwin_1q_impl<64u, 28u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// 8*240*4 + 64 = 7,744 B <= 8,192 B (4 TGs/core!) — `shift=5` (32 rows/stripe) band `(1.0M .. 3.5M]`!
kernel void fk_u30_tgwin_1q_w8_c240(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[8 * 240];
    threadgroup atomic_uint tg_cnt[8];
    threadgroup uint32_t tg_gbase[8];
    fk_u30_tgwin_1q_impl<8u, 240u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// 32*60*4 + 256 = 7,936 B <= 8,192 B (4 TGs/core!) — `shift=5` (32 rows/stripe) band `(3.5M .. 16M]`!
kernel void fk_u30_tgwin_1q_w32_c60(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[32 * 60];
    threadgroup atomic_uint tg_cnt[32];
    threadgroup uint32_t tg_gbase[32];
    fk_u30_tgwin_1q_impl<32u, 60u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// Round 232-S1: `4*960*4 + 32 = 15,392 B <= 16,384 B` (2 TGs/core!) — ZERO overflow on `(400k..1.0M]`!
kernel void fk_u30_tgwin_1q_w4_c960(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t tg_buf[4 * 960];
    threadgroup atomic_uint tg_cnt[4];
    threadgroup uint32_t tg_gbase[4];
    fk_u30_tgwin_1q_impl<4u, 960u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_gbase, tg_pos, tid);
}

// ============================================================================
// Round 235-S1 — 2-Barrier `simd_shuffle` + `atomic_exchange` Reset + `TG_SZ=128` TG-Window Coalescers!
// Eliminates `tg_gbase`, halves TG barriers per window (`4 -> 2`), and halves TG-SRAM via `TG_SZ=128`:
//   - `w4_c480_t128_2bar`: `7.68 KB` (4 TGs/core, `1.304x` on B0 & `1.132x` on B6 vs `w4_c960`!)
//   - `w4_c240_t128_2bar`: `3.84 KB` (8 TGs/core, `1.105x` on B0..B3 `(1M..3.5M]`!)
//   - `w8_c120_t128_2bar`: `3.84 KB` (8 TGs/core, `1.126x` on B4..B7 `(1M..3.5M]`!)
//   - `w32_c60_t256_2bar`: `7.81 KB` (4 TGs/core, `1.063x` on B4..B7 `(3.5M..16M]`!)
// ============================================================================
template <uint TG_SZ, uint W_STR, uint CAP>
inline void fk_u30_tgwin_1q_2bar_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup uint32_t *tg_buf,
    threadgroup atomic_uint *tg_cnt,
    uint2 tg_pos,
    uint tid,
    uint simd_lane
) {
    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t tile_stripes = (max_j == 0u) ? 0u : min(bob.num_stripes, (max_j + (1u << s_shift) - 1u) >> s_shift);
    if (tile_stripes == 0u) return;
    if (tid < W_STR) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    uint32_t half_u = uint32_t(params.half_i), W = half_u << 1u, max_j1 = max_j + 1u;
    uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W, packed_dlp = 0u;
    uint32_t p_idx = tg_pos.y * TG_SZ + tid;
    if (p_idx < bob._pad1) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            uint32_t r; decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            bool ok = (r >= 3u); uint32_t r_inv32 = ok ? mont_inv32_u30(r) : 0u;
            if (ok) {
                if (lat.is_rat_q == 2u) { if (r == uint32_t(lat.qs_inv64) || r == uint32_t(lat.qs_inv64 >> 32)) ok = false; }
                else if (lat.is_rat_q == 3u) { if (r == uint32_t(lat.qs_inv64) || r == uint32_t(lat.qs_inv64 >> 32) || r == uint32_t(lat.qs_lim64)) ok = false; }
                else if (lat.qs > 1ull) { if (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u) ok = false; }
            }
            uint32_t root_ij = 0xFFFFFFFFu;
            if (ok) {
                uint32_t s = fp.s, cu, cv;
                if (s == 0xFFFFFFFFu) { cu = mont_red_i64_u31(lat.u1, r, r_inv32); cv = mont_red_i64_u31(lat.v1, r, r_inv32); }
                else { int64_t s64 = int64_t(s); cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32); cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32); }
                if (cu != 0u) {
                    uint32_t ci = kaliski_mod_inv_u31(mont_red32_u30(cu, r, r_inv32), r, r_inv32);
                    if (ci != 0xFFFFFFFFu) root_ij = mont_mul_u31((cv == 0u) ? 0u : (r - cv), ci, r, r_inv32);
                }
            }
            if (root_ij == 0u) { x = half_u; j = 1u; }
            else if (root_ij != 0xFFFFFFFFu) {
                uint32_t m1_init = r - root_ij, a, ja, b, jb; bool sw;
                if (m1_init > (r >> 1u)) { a = m1_init; ja = 1u; b = root_ij; jb = 1u; sw = true; }
                else                     { a = r;       ja = 0u; b = m1_init; jb = 1u; sw = false; }
                bool euc_ok = true;
                if (a >= W && b >= W) {
#if R304_CACHE_FA && !R297_FAST_Q1
                    float fb = float(b);
                    while (true) {
                        uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, fb)));
                        ja += q0 * jb; a -= q0 * b;
                        if (a < W || ja + jb > max_j) break;
                        float fa = float(a);
                        uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(fb * 0.9999985f, fa)));
                        jb += q1 * ja; b -= q1 * a;
                        if (b < W || ja + jb > max_j) break;
                        fb = float(b);
                    }
#else
                    while (true) {
#if R297_FAST_Q1
                        if (a < (b << 1u)) { if (a >= b) { a -= b; ja += jb; } }
                        else { uint32_t q0 = max(2u, uint32_t(fast::divide(float(a) * 0.9999985f, float(b)))); ja += q0 * jb; a -= q0 * b; }
                        if (a < W || ja + jb > max_j) break;
                        if (b < (a << 1u)) { if (b >= a) { b -= a; jb += ja; } }
                        else { uint32_t q1 = max(2u, uint32_t(fast::divide(float(b) * 0.9999985f, float(a)))); jb += q1 * ja; b -= q1 * a; }
                        if (b < W || ja + jb > max_j) break;
#else
                        uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                        ja += q0 * jb; a -= q0 * b;
                        if (a < W || ja + jb > max_j) break;
                        uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                        jb += q1 * ja; b -= q1 * a;
                        if (b < W || ja + jb > max_j) break;
#endif
                    }
#endif
                    if (a < W) { if (a == 0u || ja > max_j) euc_ok = false; else { uint32_t ta=a; a=b; b=ta; uint32_t tj=ja; ja=jb; jb=tj; sw=!sw; } }
                    else if (b < W) { if (b == 0u || jb > max_j) euc_ok = false; }
                    else euc_ok = false;
                }
                if (euc_ok && a >= W) {
                    if ((params.bucket_lp_base & 0x10000000u) != 0u && ja + jb > max_j) {
                        if (b >= half_u + uint32_t(!sw)) euc_ok = false; else { a = W - b; ja = max_j1; }
                    } else {
                        uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u; a -= q * b;
                        ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                    }
                }
                if (euc_ok) {
                    uint32_t ti0 = sw ? b : a, tj0 = sw ? jb : ja, tm1 = sw ? a : b, tj1 = sw ? ja : jb;
                    if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                        i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1; lim_add = W - i0;
                        if (i0 < half_u) { x = half_u + i0; j = j0; } else if (m1 <= half_u) { x = half_u - m1; j = j1; } else { x = (half_u + i0) - m1; j = j0 + j1; }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint32_t TH_PER = TG_SZ / W_STR;
    constexpr uint32_t L_MASK = TH_PER - 1u;
    uint32_t my_sb = tid / TH_PER, lane = tid & L_MASK, leader = simd_lane & ~L_MASK;
    uint32_t q_sb_base = k * bob.num_stripes;
    uint32_t s_mask = bob.stripe_mask, sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t total_sb32 = q_cnt * bob.num_stripes, sb_cap = bob.sb_cap;
    for (uint32_t sb0 = 0u; sb0 < tile_stripes; sb0 += W_STR) {
        uint32_t j_end = min(max_j, (sb0 + W_STR) << s_shift);
        while (j <= j_end) {
            if (((j | x) & 1u) != 0u) {
                uint32_t j_zero = j - 1u, loc_sb = (j_zero >> s_shift) - sb0;
                uint32_t val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
                uint32_t slot = atomic_fetch_add_explicit(&tg_cnt[loc_sb], 1u, memory_order_relaxed);
                if (slot < CAP) tg_buf[loc_sb * CAP + slot] = val;
                else {
                    uint32_t sb_id = q_sb_base + sb0 + loc_sb;
                    uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
                    if (pos < sb_cap) sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = val;
                }
            }
            if (x < lim_add) { x += i0; j += j0; } else if (x >= m1) { x -= m1; j += j1; } else { x = (x + i0) - m1; j += j0 + j1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t c = 0u, gb = 0u;
        if (lane == 0u) {
            uint32_t raw_c = atomic_exchange_explicit(&tg_cnt[my_sb], 0u, memory_order_relaxed);
            if ((sb0 + my_sb) < tile_stripes) {
                c = min(raw_c, CAP);
                if (c > 0u) gb = atomic_fetch_add_explicit(&sb_counts[(q_sb_base + sb0 + my_sb) << sb_cshift], c, memory_order_relaxed);
            }
        }
        c = simd_shuffle(c, leader); gb = simd_shuffle(gb, leader);
        if (c > 0u) {
            uint32_t sb_id = q_sb_base + sb0 + my_sb;
            uint32_t b0 = gb >> 10u, b1 = (gb + c - 1u) >> 10u;
            if (b0 == b1 && gb + c <= sb_cap) {
                device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                threadgroup const uint32_t *src = tg_buf + my_sb * CAP;
                for (uint32_t i = lane; i < c; i += TH_PER) dst[i] = src[i];
            } else {
                for (uint32_t i = lane; i < c; i += TH_PER) {
                    uint32_t pos = gb + i;
                    if (pos < sb_cap) sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = tg_buf[my_sb * CAP + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fk_u30_tgwin_1q_w4_c480_t128_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[4 * 480];
    threadgroup atomic_uint tg_cnt[4];
    fk_u30_tgwin_1q_2bar_impl<128u, 4u, 480u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_pos, tid, simd_lane);
}

kernel void fk_u30_tgwin_1q_w4_c240_t128_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[4 * 240];
    threadgroup atomic_uint tg_cnt[4];
    fk_u30_tgwin_1q_2bar_impl<128u, 4u, 240u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_pos, tid, simd_lane);
}

kernel void fk_u30_tgwin_1q_w8_c120_t128_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[8 * 120];
    threadgroup atomic_uint tg_cnt[8];
    fk_u30_tgwin_1q_2bar_impl<128u, 8u, 120u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_pos, tid, simd_lane);
}

kernel void fk_u30_tgwin_1q_w32_c60_t256_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[32 * 60];
    threadgroup atomic_uint tg_cnt[32];
    fk_u30_tgwin_1q_2bar_impl<256u, 32u, 60u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_cnt, tg_pos, tid, simd_lane);
}

// ============================================================================
// Round 224-B1 — 8-Way Batch-Inversion `<= 8 KB` (`4-TG/core`) Monotonic `j`-Window Coalescer!
// Reuses `mem[1792]` (`7*256 == 64*28 == 1,792` u32s -> `7,984 B <= 8,192 B` = 4 TGs/core!):
//   Phase 1: 8-way Montgomery batch inversion (`8x` fewer Kaliski inversions vs `1q_w64_c28`!)
//   Phase 2: 8-tile rotated (`k_off = tg_pos.x & 7`) `W_STR=64, CAP=28` TG-SRAM stripe coalescer!
// Crushes `1q_w64_c28` by `~2x` on short Batches 4..7 AND matches/beats on heavy Batches 0..3 (100% bit-exact!).
// ============================================================================
// Round 228-K1: `[65k..250k]` Zero-TG-Atomic SIMD-Private Coalescer!
// `tg_buf[8][248]` + `tg_scnt[8]` + `tg_soff[8]` + `tg_gbase` = `8,004 B <= 8,192 B` (`4 TGs/core`!).
// ZERO TG atomics during walk; pure `simd_prefix_exclusive_sum` + 1 global atomic per 256-thread stripe
// (up to 1,984 hits/atomic + 32-wide contiguous 4KB-block stores -> `1.200x` faster on `[65k..250k]`!).
// ============================================================================
template <uint ROW_STEP>
inline void fk_u30_med_simd_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup uint32_t (&tg_buf)[8][248],
    threadgroup uint32_t (&tg_scnt)[8],
    threadgroup uint32_t (&tg_soff)[8],
    threadgroup uint32_t &tg_gbase,
    uint2 tg_pos,
    uint tid,
    uint simd_id,
    uint simd_lane
) {
    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;

    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    if (max_j == 0u) return;

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t max_j1 = max_j + 1u;
    uint32_t n_med = bob._pad1;
    uint32_t p_idx = tg_pos.y * 256u + tid;

    uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W;
    uint32_t packed_dlp = 0u;
    if (p_idx < n_med) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            uint32_t r = 0u;
            decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            if (r >= 3u) {
                uint32_t r_inv32 = mont_inv32_u30(r);
                bool skip_q = false;
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    skip_q = (r == q1 || r == q2);
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    skip_q = (r == q1 || r == q2 || r == q3);
                } else if (lat.qs > 1ull) {
                    skip_q = (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u);
                }
                if (!skip_q) {
                    uint32_t s = fp.s;
                    uint32_t cu, cv;
                    if (s == 0xFFFFFFFFu) {
                        cu = mont_red_i64_u31(lat.u1, r, r_inv32);
                        cv = mont_red_i64_u31(lat.v1, r, r_inv32);
                    } else {
                        int64_t s64 = int64_t(s);
                        cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32);
                        cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32);
                    }
                    if (cu != 0u) {
                        uint32_t cu_red = mont_red32_u30(cu, r, r_inv32);
                        uint32_t cu_inv_r = kaliski_mod_inv_u31(cu_red, r, r_inv32);
                        if (cu_inv_r != 0xFFFFFFFFu) {
                            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                            uint32_t root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                            if (root_ij == 0u) {
                                i0 = 0u; j0 = 1u; m1 = W; j1 = 1u;
                                x = half_u; j = 1u; lim_add = W;
                            } else {
                                uint32_t m1_init = r - root_ij;
                                uint32_t a, ja, b, jb;
                                bool sw;
                                if (m1_init > (r >> 1u)) {
                                    a = m1_init; ja = 1u; b = root_ij; jb = 1u; sw = true;
                                } else {
                                    a = r; ja = 0u; b = m1_init; jb = 1u; sw = false;
                                }
                                bool euc_ok = true;
                                if (a >= W && b >= W) {
                                    while (true) {
                                        uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                                        ja += q0 * jb;
                                        a -= q0 * b;
                                        if (a < W || ja + jb > max_j) break;
                                        uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                                        jb += q1 * ja;
                                        b -= q1 * a;
                                        if (b < W || ja + jb > max_j) break;
                                    }
                                    if (a < W) {
                                        if (a == 0u || ja > max_j) {
                                            euc_ok = false;
                                        } else {
                                            uint32_t ta = a; a = b; b = ta;
                                            uint32_t tj = ja; ja = jb; jb = tj;
                                            sw = !sw;
                                        }
                                    } else if (b < W) {
                                        if (b == 0u || jb > max_j) euc_ok = false;
                                    } else {
                                        euc_ok = false;
                                    }
                                }
                                bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
                                if (euc_ok && a >= W) {
                                    if (fast_exit && ja + jb > max_j) {
                                        if (b >= half_u + uint32_t(!sw)) {
                                            euc_ok = false;
                                        } else {
                                            a = W - b; ja = max_j1;
                                        }
                                    } else {
                                        uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
                                        a -= q * b;
                                        ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                                    }
                                }
                                if (euc_ok) {
                                    uint32_t ti0 = sw ? b : a;
                                    uint32_t tj0 = sw ? jb : ja;
                                    uint32_t tm1 = sw ? a : b;
                                    uint32_t tj1 = sw ? ja : jb;
                                    if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                                        i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1;
                                        lim_add = W - i0;
                                        if (i0 < half_u) { x = half_u + i0; j = j0; }
                                        else if (m1 <= half_u) { x = half_u - m1; j = j1; }
                                        else { x = (half_u + i0) - m1; j = j0 + j1; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t num_stripes = bob.num_stripes;
    uint32_t total_sb32 = q_cnt * num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t q_sb_base = k * num_stripes;

    for (uint32_t j_base = 0u; j_base < max_j; j_base += ROW_STEP) {
        uint32_t j_end = min(max_j, j_base + ROW_STEP);
        uint32_t sb_id = q_sb_base + (j_base >> s_shift);
        uint32_t my_cnt = 0u;
        while (simd_any(j <= j_end)) {
            bool active = (j <= j_end);
            bool hit = active && (((j | x) & 1u) != 0u);
            uint32_t val = 0u;
            if (hit) {
                uint32_t j_zero = j - 1u;
                val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
            }
            if (active) {
                if (x < lim_add) { x += i0; j += j0; }
                else if (x >= m1) { x -= m1; j += j1; }
                else { x = (x + i0) - m1; j += j0 + j1; }
            }
            uint32_t pfx = simd_prefix_exclusive_sum(uint32_t(hit));
            uint32_t tot = simd_sum(uint32_t(hit));
            if (tot > 0u) {
                if (my_cnt + tot <= 248u) {
                    if (hit) tg_buf[simd_id][my_cnt + pfx] = val;
                    my_cnt += tot;
                } else {
                    uint32_t gb = 0u;
                    if (simd_lane == 0u) {
                        gb = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], my_cnt + tot, memory_order_relaxed);
                    }
                    gb = simd_broadcast_first(gb);
                    uint32_t b0 = gb >> 10u;
                    uint32_t b1 = (gb + my_cnt + tot - 1u) >> 10u;
                    if (b0 == b1 && gb + my_cnt + tot <= sb_cap) {
                        device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                        for (uint32_t i = simd_lane; i < my_cnt; i += 32u) dst[i] = tg_buf[simd_id][i];
                        if (hit) dst[my_cnt + pfx] = val;
                    } else {
                        for (uint32_t i = simd_lane; i < my_cnt; i += 32u) {
                            uint32_t pos = gb + i;
                            if (pos < sb_cap) {
                                sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = tg_buf[simd_id][i];
                            }
                        }
                        if (hit) {
                            uint32_t pos = gb + my_cnt + pfx;
                            if (pos < sb_cap) {
                                sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = val;
                            }
                        }
                    }
                    my_cnt = 0u;
                }
            }
        }
        if (simd_lane == 0u) tg_scnt[simd_id] = my_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t acc = 0u;
            for (uint s = 0u; s < 8u; s++) {
                tg_soff[s] = acc;
                acc += tg_scnt[s];
            }
            tg_gbase = (acc > 0u)
                ? atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], acc, memory_order_relaxed)
                : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_cnt > 0u) {
            uint32_t gb = tg_gbase + tg_soff[simd_id];
            uint32_t b0 = gb >> 10u;
            uint32_t b1 = (gb + my_cnt - 1u) >> 10u;
            if (b0 == b1 && gb + my_cnt <= sb_cap) {
                device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                for (uint32_t i = simd_lane; i < my_cnt; i += 32u) dst[i] = tg_buf[simd_id][i];
            } else {
                for (uint32_t i = simd_lane; i < my_cnt; i += 32u) {
                    uint32_t pos = gb + i;
                    if (pos < sb_cap) {
                        sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = tg_buf[simd_id][i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fk_u30_med_simd_r64(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[8][248];
    threadgroup uint32_t tg_scnt[8];
    threadgroup uint32_t tg_soff[8];
    threadgroup uint32_t tg_gbase;
    fk_u30_med_simd_impl<64u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_scnt, tg_soff, tg_gbase, tg_pos, tid, simd_id, simd_lane);
}

kernel void fk_u30_med_simd_r32(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[8][248];
    threadgroup uint32_t tg_scnt[8];
    threadgroup uint32_t tg_soff[8];
    threadgroup uint32_t tg_gbase;
    fk_u30_med_simd_impl<32u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_scnt, tg_soff, tg_gbase, tg_pos, tid, simd_id, simd_lane);
}

// ============================================================================
// Round 232-S1: ZERO-TG-BARRIER `simd_ballot + popcount` SIMD-Private Coalescer!
// Eliminates all 3 TG barriers/stripe in `fk_u30_med_simd_impl` AND replaces `simd_prefix_exclusive_sum` +
// `simd_sum` with 1-cycle `simd_ballot` + `popcount`. Fits exact 8,192 B (4 TGs/core, maxTG=1024!):
//   - `fk_u30_med_nobar_t128_c512_r64`: `4 * 512 * 4 = 8,192 B` (`[65k..500k]`, `sh >= 6`, `1.394x` w/ `w4_c960`!)
//   - `fk_u30_med_nobar_t256_c256_r32`: `8 * 256 * 4 = 8,192 B` (`[65k..400k]`, `sh == 5`, `1.547x` w/ `w4_c960`!)
// ============================================================================
template <uint TG_SZ, uint ROW_STEP, uint CAP>
inline void fk_u30_med_nobar_t_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup uint32_t (&tg_buf)[TG_SZ / 32u][CAP],
    uint2 tg_pos,
    uint tid,
    uint simd_id,
    uint simd_lane
) {
    uint32_t k = bob._pad2 + tg_pos.x;
    uint32_t q_cnt = bob._pad0;
    if (k >= q_cnt) return;

    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    SpecialQLattice lat = lats[q_slab_base + k];
    uint32_t max_j = (lat._pad > 0u) ? min(lat._pad, params.max_j) : params.max_j;
    if (max_j == 0u) return;

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t max_j1 = max_j + 1u;
    uint32_t n_med = bob._pad1;
    uint32_t p_idx = tg_pos.y * TG_SZ + tid;

    uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W;
    uint32_t packed_dlp = 0u;
    if (p_idx < n_med) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            uint32_t r = 0u;
            decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            if (r >= 3u) {
                uint32_t r_inv32 = mont_inv32_u30(r);
                bool skip_q = false;
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    skip_q = (r == q1 || r == q2);
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    skip_q = (r == q1 || r == q2 || r == q3);
                } else if (lat.qs > 1ull) {
                    skip_q = (mont_red_u64_u31(lat.qs, r, r_inv32) == 0u);
                }
                if (!skip_q) {
                    uint32_t s = fp.s;
                    uint32_t cu, cv;
                    if (s == 0xFFFFFFFFu) {
                        cu = mont_red_i64_u31(lat.u1, r, r_inv32);
                        cv = mont_red_i64_u31(lat.v1, r, r_inv32);
                    } else {
                        int64_t s64 = int64_t(s);
                        cu = mont_red_i64_u31(lat.u0 - lat.u1 * s64, r, r_inv32);
                        cv = mont_red_i64_u31(lat.v0 - lat.v1 * s64, r, r_inv32);
                    }
                    if (cu != 0u) {
                        uint32_t cu_red = mont_red32_u30(cu, r, r_inv32);
                        uint32_t cu_inv_r = kaliski_mod_inv_u31(cu_red, r, r_inv32);
                        if (cu_inv_r != 0xFFFFFFFFu) {
                            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                            uint32_t root_ij = mont_mul_u31(neg_cv, cu_inv_r, r, r_inv32);
                            if (root_ij == 0u) {
                                i0 = 0u; j0 = 1u; m1 = W; j1 = 1u;
                                x = half_u; j = 1u; lim_add = W;
                            } else {
                                uint32_t m1_init = r - root_ij;
                                uint32_t a, ja, b, jb;
                                bool sw;
                                if (m1_init > (r >> 1u)) {
                                    a = m1_init; ja = 1u; b = root_ij; jb = 1u; sw = true;
                                } else {
                                    a = r; ja = 0u; b = m1_init; jb = 1u; sw = false;
                                }
                                bool euc_ok = true;
                                if (a >= W && b >= W) {
                                    while (true) {
                                        uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                                        ja += q0 * jb;
                                        a -= q0 * b;
                                        if (a < W || ja + jb > max_j) break;
                                        uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                                        jb += q1 * ja;
                                        b -= q1 * a;
                                        if (b < W || ja + jb > max_j) break;
                                    }
                                    if (a < W) {
                                        if (a == 0u || ja > max_j) {
                                            euc_ok = false;
                                        } else {
                                            uint32_t ta = a; a = b; b = ta;
                                            uint32_t tj = ja; ja = jb; jb = tj;
                                            sw = !sw;
                                        }
                                    } else if (b < W) {
                                        if (b == 0u || jb > max_j) euc_ok = false;
                                    } else {
                                        euc_ok = false;
                                    }
                                }
                                bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
                                if (euc_ok && a >= W) {
                                    if (fast_exit && ja + jb > max_j) {
                                        if (b >= half_u + uint32_t(!sw)) {
                                            euc_ok = false;
                                        } else {
                                            a = W - b; ja = max_j1;
                                        }
                                    } else {
                                        uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
                                        a -= q * b;
                                        ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                                    }
                                }
                                if (euc_ok) {
                                    uint32_t ti0 = sw ? b : a;
                                    uint32_t tj0 = sw ? jb : ja;
                                    uint32_t tm1 = sw ? a : b;
                                    uint32_t tj1 = sw ? ja : jb;
                                    if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                                        i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1;
                                        lim_add = W - i0;
                                        if (i0 < half_u) { x = half_u + i0; j = j0; }
                                        else if (m1 <= half_u) { x = half_u - m1; j = j1; }
                                        else { x = (half_u + i0) - m1; j = j0 + j1; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t num_stripes = bob.num_stripes;
    uint32_t total_sb32 = q_cnt * num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t q_sb_base = k * num_stripes;
    uint32_t lane_mask = (1u << simd_lane) - 1u;

    for (uint32_t j_base = 0u; j_base < max_j; j_base += ROW_STEP) {
        uint32_t j_end = min(max_j, j_base + ROW_STEP);
        uint32_t sb_id = q_sb_base + (j_base >> s_shift);
        uint32_t my_cnt = 0u;
        while (simd_any(j <= j_end)) {
            bool active = (j <= j_end);
            bool hit = active && (((j | x) & 1u) != 0u);
            uint32_t val = 0u;
            if (hit) {
                uint32_t j_zero = j - 1u;
                val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
            }
            if (active) {
                if (x < lim_add) { x += i0; j += j0; }
                else if (x >= m1) { x -= m1; j += j1; }
                else { x = (x + i0) - m1; j += j0 + j1; }
            }
            uint32_t bmask = uint32_t(simd_vote::vote_t(simd_ballot(hit)));
            if (bmask != 0u) {
                uint32_t tot = popcount(bmask);
                uint32_t pfx = popcount(bmask & lane_mask);
                if (my_cnt + tot <= CAP) {
                    if (hit) tg_buf[simd_id][my_cnt + pfx] = val;
                    my_cnt += tot;
                } else {
                    uint32_t gb = 0u;
                    if (simd_lane == 0u) {
                        gb = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], my_cnt + tot, memory_order_relaxed);
                    }
                    gb = simd_broadcast_first(gb);
                    uint32_t b0 = gb >> 10u;
                    uint32_t b1 = (gb + my_cnt + tot - 1u) >> 10u;
                    if (b0 == b1 && gb + my_cnt + tot <= sb_cap) {
                        device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                        for (uint32_t i = simd_lane; i < my_cnt; i += 32u) dst[i] = tg_buf[simd_id][i];
                        if (hit) dst[my_cnt + pfx] = val;
                    } else {
                        for (uint32_t i = simd_lane; i < my_cnt; i += 32u) {
                            uint32_t pos = gb + i;
                            if (pos < sb_cap) {
                                sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = tg_buf[simd_id][i];
                            }
                        }
                        if (hit) {
                            uint32_t pos = gb + my_cnt + pfx;
                            if (pos < sb_cap) {
                                sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = val;
                            }
                        }
                    }
                    my_cnt = 0u;
                }
            }
        }
        if (my_cnt > 0u) {
            uint32_t gb = 0u;
            if (simd_lane == 0u) {
                gb = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], my_cnt, memory_order_relaxed);
            }
            gb = simd_broadcast_first(gb);
            uint32_t b0 = gb >> 10u;
            uint32_t b1 = (gb + my_cnt - 1u) >> 10u;
            if (b0 == b1 && gb + my_cnt <= sb_cap) {
                device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                for (uint32_t i = simd_lane; i < my_cnt; i += 32u) dst[i] = tg_buf[simd_id][i];
            } else {
                for (uint32_t i = simd_lane; i < my_cnt; i += 32u) {
                    uint32_t pos = gb + i;
                    if (pos < sb_cap) {
                        sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = tg_buf[simd_id][i];
                    }
                }
            }
        }
    }
}

kernel void fk_u30_med_nobar_t128_c512_r64(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[4][512];
    fk_u30_med_nobar_t_impl<128u, 64u, 512u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_pos, tid, simd_id, simd_lane);
}

kernel void fk_u30_med_nobar_t256_c256_r32(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup uint32_t tg_buf[8][256];
    fk_u30_med_nobar_t_impl<256u, 32u, 256u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg_buf, tg_pos, tid, simd_id, simd_lane);
}

// ============================================================================
// Round 224-B1 + 228-K2: 8-Way Batch-Inv Monotonic `j`-Window Coalescers!
// Eliminates `tg_gbase[]` + Barrier 3 via `simd_shuffle(gb, leader)` (`-25%` barriers!):
//   - `fk_u30_tgwin_8q_w64_c28`:  `W=64,  CAP=28, L_SHIFT=2` (`7,728 B <= 8 KB` = 4 TGs/core!) for `(16M..64M]`
//   - `fk_u30_tgwin_8q_w128_c14`: `W=128, CAP=14, L_SHIFT=1` (`7,984 B <= 8 KB` = 4 TGs/core!) for `(64M..128M+]`
// Host guarantees: `clean_v1_1h_ok` (`all_u32_lean_lats`, `slab_max == 8`, `(num_q % 8) == 0`, `even_pack`, `blk10`).
// ============================================================================
template <uint W_STR, uint CAP, uint L_SHIFT>
inline void fk_u30_tgwin_8q_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t (&mem)[1792],
    threadgroup atomic_uint (&tg_cnt)[W_STR],
    uint2 tg_pos,
    uint tid,
    uint simd_lane
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 8u) {
            uint32_t q_orig = (tid + k_off) & 7u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0);
            tg.u1[tid] = int32_t(l.u1);
            tg.v0[tid] = int32_t(l.v0);
            tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64);
            tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig;
            qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm);
        if (tid == 0u) {
            tg.max_q_fac = max_qm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_u30 = bob._pad1;
    uint32_t p_idx = tg_pos.x * 256u + tid;
    uint32_t r = 3u;
    uint32_t packed_dlp = 0u;
    uint32_t root_arr[8];
    for (uint k = 0u; k < 8u; k++) root_arr[k] = 0xFFFFFFFFu;

    if (p_idx < n_u30) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            if (r >= 3u) {
                uint32_t s = fp.s;
                uint32_t r_inv32 = mont_inv32_u30(r);
                int64_t s64 = int64_t(s);
                int64_t r_bias = int64_t(uint64_t(r) << 30);
                bool slow_q = (r <= tg.max_q_fac) || (s == 0xFFFFFFFFu);
                uint32_t prod = 1u;
                uint32_t cu[8];
                for (uint k = 0u; k < 8u; k++) {
                    uint32_t _cu;
                    if (!slow_q) {
                        _cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * s64) + r_bias), r, r_inv32);
                    } else if (r == tg.q1[k] || r == tg.q2[k] || r == tg.q3[k]) {
                        _cu = 0u;
                    } else {
                        int64_t _num = (s == 0xFFFFFFFFu)
                            ? (int64_t(tg.u1[k]) + r_bias)
                            : ((int64_t(tg.u0[k]) - int64_t(tg.u1[k]) * s64) + r_bias);
                        _cu = mont_red_u64_u31(uint64_t(_num), r, r_inv32);
                    }
                    cu[k] = _cu;
                    if (k > 0u) mem[(k - 1u) * 256u + tid] = prod;
                    if (_cu != 0u) prod = (k == 0u) ? mont_red32_u30(_cu, r, r_inv32) : mont_mul_u31(prod, _cu, r, r_inv32);
                }
                uint32_t inv_all = kaliski_mod_inv_u31(mont_red32_u30(prod, r, r_inv32), r, r_inv32);
                if (inv_all != 0xFFFFFFFFu) {
                    uint32_t run_inv = inv_all;
                    bool proj = (s == 0xFFFFFFFFu);
                    for (int k = 7; k >= 0; k--) {
                        uint32_t _cu = cu[k];
                        if (_cu != 0u) {
                            uint32_t _ci = (k > 0)
                                ? mont_mul_u31(run_inv, mem[(uint(k) - 1u) * 256u + tid], r, r_inv32)
                                : mont_red32_u30(run_inv, r, r_inv32);
                            if (k > 0) run_inv = mont_mul_u31(run_inv, _cu, r, r_inv32);
                            int64_t _vnum = proj
                                ? (int64_t(tg.v1[k]) + r_bias)
                                : ((int64_t(tg.v0[k]) - int64_t(tg.v1[k]) * s64) + r_bias);
                            uint32_t _cv = mont_red_u64_u31(uint64_t(_vnum), r, r_inv32);
                            root_arr[k] = mont_mul_u31((_cv == 0u) ? 0u : (r - _cv), _ci, r, r_inv32);
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1u;
    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask;
    uint32_t num_stripes = bob.num_stripes;
    uint32_t total_sb32 = 8u * num_stripes;
    uint32_t sb_cap = bob.sb_cap;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    bool fast_exit = (params.bucket_lp_base & 0x10000000u) != 0u;
    constexpr uint32_t L_STEP = 1u << L_SHIFT;
    constexpr uint32_t L_MASK = L_STEP - 1u;
    uint32_t my_sb = tid >> L_SHIFT;
    uint32_t lane = tid & L_MASK;
    uint32_t leader = simd_lane & ~L_MASK;

    for (uint k = 0u; k < 8u; k++) {
        uint32_t max_j = tg.tj[k];
        uint32_t tile_stripes = (max_j == 0u) ? 0u : min(num_stripes, (max_j + (1u << s_shift) - 1u) >> s_shift);
        if (tile_stripes == 0u) continue;
        uint32_t q_sb_base = tg.q_orig[k] * num_stripes;
        uint32_t max_j1 = max_j + 1u;
        uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W;
        uint32_t root_ij = root_arr[k];
        if (root_ij == 0u) {
            i0 = 0u; j0 = 1u; m1 = W; j1 = 1u;
            x = half_u; j = 1u; lim_add = W;
        } else if (root_ij != 0xFFFFFFFFu) {
            uint32_t m1_init = r - root_ij;
            uint32_t a, ja, b, jb;
            bool sw;
            if (m1_init > (r >> 1u)) {
                a = m1_init; ja = 1u;
                b = root_ij; jb = 1u;
                sw = true;
            } else {
                a = r;       ja = 0u;
                b = m1_init; jb = 1u;
                sw = false;
            }
            bool euc_ok = true;
            if (a >= W && b >= W) {
#if R304_CACHE_FA
                float fb = float(b);
                while (true) {
                    uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, fb)));
                    ja += q0 * jb;
                    a -= q0 * b;
                    if (a < W || ja + jb > max_j) break;
                    float fa = float(a);
                    uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(fb * 0.9999985f, fa)));
                    jb += q1 * ja;
                    b -= q1 * a;
                    if (b < W || ja + jb > max_j) break;
                    fb = float(b);
                }
#else
                while (true) {
                    uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                    ja += q0 * jb;
                    a -= q0 * b;
                    if (a < W || ja + jb > max_j) break;
                    uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                    jb += q1 * ja;
                    b -= q1 * a;
                    if (b < W || ja + jb > max_j) break;
                }
#endif
                if (a < W) {
                    if (a == 0u || ja > max_j) {
                        euc_ok = false;
                    } else {
                        uint32_t ta = a; a = b; b = ta;
                        uint32_t tj = ja; ja = jb; jb = tj;
                        sw = !sw;
                    }
                } else if (b < W) {
                    if (b == 0u || jb > max_j) euc_ok = false;
                } else {
                    euc_ok = false;
                }
            }
            if (euc_ok && a >= W) {
                if (fast_exit && ja + jb > max_j) {
                    if (b >= half_u + uint32_t(!sw)) {
                        euc_ok = false;
                    } else {
                        a = W - b;
                        ja = max_j1;
                    }
                } else {
                    uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u;
                    a -= q * b;
                    ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                }
            }
            if (euc_ok) {
                uint32_t ti0 = sw ? b : a;
                uint32_t tj0 = sw ? jb : ja;
                uint32_t tm1 = sw ? a : b;
                uint32_t tj1 = sw ? ja : jb;
                if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                    i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1;
                    lim_add = W - i0;
                    if (i0 < half_u) { x = half_u + i0; j = j0; }
                    else if (m1 <= half_u) { x = half_u - m1; j = j1; }
                    else { x = (half_u + i0) - m1; j = j0 + j1; }
                }
            }
        }

        for (uint32_t sb0 = 0u; sb0 < tile_stripes; sb0 += W_STR) {
            if (tid < W_STR) {
                atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t j_end = min(max_j, (sb0 + W_STR) << s_shift);
            while (j <= j_end) {
                if (((j | x) & 1u) != 0u) {
                    uint32_t j_zero = j - 1u;
                    uint32_t loc_sb = (j_zero >> s_shift) - sb0;
                    uint32_t val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
                    uint32_t slot = atomic_fetch_add_explicit(&tg_cnt[loc_sb], 1u, memory_order_relaxed);
                    if (slot < CAP) {
                        mem[loc_sb * CAP + slot] = val;
                    } else {
                        uint32_t sb_id = q_sb_base + sb0 + loc_sb;
                        uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
                        if (pos < sb_cap) {
                            uint64_t idx = (uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u);
                            sb_data[idx] = val;
                        }
                    }
                }
                if (x < lim_add) { x += i0; j += j0; }
                else if (x >= m1) { x -= m1; j += j1; }
                else { x = (x + i0) - m1; j += j0 + j1; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t c = ((sb0 + my_sb) < tile_stripes)
                ? min(atomic_load_explicit(&tg_cnt[my_sb], memory_order_relaxed), CAP)
                : 0u;
            uint32_t gb = 0u;
            if (lane == 0u && c > 0u) {
                uint32_t sb_id = q_sb_base + sb0 + my_sb;
                gb = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], c, memory_order_relaxed);
            }
            gb = simd_shuffle(gb, leader);
            if (c > 0u) {
                uint32_t sb_id = q_sb_base + sb0 + my_sb;
                uint32_t b0 = gb >> 10u;
                uint32_t b1 = (gb + c - 1u) >> 10u;
                if (b0 == b1 && gb + c <= sb_cap) {
                    device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                    threadgroup const uint32_t *src = mem + my_sb * CAP;
                    for (uint32_t i = lane; i < c; i += L_STEP) dst[i] = src[i];
                } else {
                    for (uint32_t i = lane; i < c; i += L_STEP) {
                        uint32_t pos = gb + i;
                        if (pos < sb_cap) {
                            uint64_t idx = (uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u);
                            sb_data[idx] = mem[my_sb * CAP + i];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void fk_u30_tgwin_8q_w64_c28(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t mem[1792];
    threadgroup atomic_uint tg_cnt[64];
    fk_u30_tgwin_8q_impl<64u, 28u, 2u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, mem, tg_cnt, tg_pos, tid, simd_lane);
}

kernel void fk_u30_tgwin_8q_w128_c14(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t mem[1792];
    threadgroup atomic_uint tg_cnt[128];
    fk_u30_tgwin_8q_impl<128u, 14u, 1u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, mem, tg_cnt, tg_pos, tid, simd_lane);
}

// ============================================================================
// Round 235-S2 — Adaptive `8q` Wide-Window `<= 8 KB` (`4 TGs/core`) Coalescers for `(64M .. 192M]`!
// Keeps Montgomery prefix products in registers (zero Phase-1/Phase-2 barrier) and uses 2-barrier
// `atomic_exchange` flush (`1` stripe per thread for `W_STR=192` or `W_STR=256`):
//   - `fk_u30_tgwin_8q_w192_c9_2bar`: `7,952 B <= 8 KB` (ONLY 2 windows/tile on B0..B2, `1.372x` vs `u31_slim_t128`!)
//   - `fk_u30_tgwin_8q_w256_c6_2bar`: `7,440 B <= 8 KB` (`1.107x` on B3 `(64M..192M]`, `1.228x` on B4..B5 `(64M..128M]`!)
// ============================================================================
template <uint W_STR, uint CAP>
inline void fk_u30_tgwin_8q_2bar_impl(
    constant SieveBatchParams &params,
    device const SpecialQLattice *lats,
    device const FbPrimeU30 *u30_fb,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data,
    constant BobParams &bob,
    threadgroup U31LeanTg &tg,
    threadgroup uint32_t *mem,
    threadgroup atomic_uint *tg_cnt,
    uint2 tg_pos,
    uint tid
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu, k_off = tg_pos.x & 7u;
    if (tid < 32u) {
        uint32_t qm = 0u;
        if (tid < 8u) {
            uint32_t q_orig = (tid + k_off) & 7u;
            SpecialQLattice l = lats[q_slab_base + q_orig];
            tg.u0[tid] = int32_t(l.u0); tg.u1[tid] = int32_t(l.u1); tg.v0[tid] = int32_t(l.v0); tg.v1[tid] = int32_t(l.v1);
            tg.q1[tid] = uint32_t(l.qs_inv64); tg.q2[tid] = uint32_t(l.qs_inv64 >> 32);
            tg.q3[tid] = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64) : 0u;
            tg.tj[tid] = (l._pad > 0u) ? min(l._pad, params.max_j) : params.max_j;
            tg.q_orig[tid] = q_orig; qm = (l.is_rat_q == 3u) ? uint32_t(l.qs_lim64 >> 32) : uint32_t(l.qs_lim64);
        }
        uint32_t max_qm = simd_max(qm); if (tid == 0u) tg.max_q_fac = max_qm;
    }
    if (tid < W_STR) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t p_idx = tg_pos.x * 256u + tid, r = 3u, packed_dlp = 0u;
    uint32_t root_arr[8]; for (uint k = 0u; k < 8u; k++) root_arr[k] = 0xFFFFFFFFu;
    if (p_idx < bob._pad1) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp != 0u) {
            decode_u30_u31_r_dlp(fp.r_dlp, params, r, packed_dlp);
            if (r >= 3u) {
                uint32_t s = fp.s, r_inv32 = mont_inv32_u30(r);
                int64_t s64 = int64_t(s), r_bias = int64_t(uint64_t(r) << 30);
                bool slow_q = (r <= tg.max_q_fac) || (s == 0xFFFFFFFFu);
                uint32_t prod = 1u, cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7;
                uint32_t p1 = 1u, p2 = 1u, p3 = 1u, p4 = 1u, p5 = 1u, p6 = 1u, p7 = 1u;
#define R235_C_FWD(K, CV, PV) { \
    uint32_t _cu; \
    if (!slow_q) _cu = mont_red_u64_u31(uint64_t((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias), r, r_inv32); \
    else if (r == tg.q1[K] || r == tg.q2[K] || r == tg.q3[K]) _cu = 0u; \
    else _cu = mont_red_u64_u31(uint64_t((s == 0xFFFFFFFFu) ? (int64_t(tg.u1[K]) + r_bias) : ((int64_t(tg.u0[K]) - int64_t(tg.u1[K]) * s64) + r_bias)), r, r_inv32); \
    CV = _cu; if ((K) > 0u) PV = prod; \
    if (_cu != 0u) prod = ((K) == 0u) ? mont_red32_u30(_cu, r, r_inv32) : mont_mul_u31(prod, _cu, r, r_inv32); \
}
                R235_C_FWD(0u,cu0,p1); R235_C_FWD(1u,cu1,p1); R235_C_FWD(2u,cu2,p2); R235_C_FWD(3u,cu3,p3);
                R235_C_FWD(4u,cu4,p4); R235_C_FWD(5u,cu5,p5); R235_C_FWD(6u,cu6,p6); R235_C_FWD(7u,cu7,p7);
#undef R235_C_FWD
                uint32_t inv_all = kaliski_mod_inv_u31(mont_red32_u30(prod, r, r_inv32), r, r_inv32);
                if (inv_all != 0xFFFFFFFFu) {
                    uint32_t run_inv = inv_all; bool proj = (s == 0xFFFFFFFFu);
#define R235_C_BWD(K, CV, PV) { \
    uint32_t _cu = CV; \
    if (_cu != 0u) { \
        uint32_t _ci = ((K) > 0u) ? mont_mul_u31(run_inv, PV, r, r_inv32) : mont_red32_u30(run_inv, r, r_inv32); \
        if ((K) > 0u) run_inv = mont_mul_u31(run_inv, _cu, r, r_inv32); \
        uint32_t _cv = mont_red_u64_u31(uint64_t(proj ? (int64_t(tg.v1[K]) + r_bias) : ((int64_t(tg.v0[K]) - int64_t(tg.v1[K]) * s64) + r_bias)), r, r_inv32); \
        root_arr[K] = mont_mul_u31((_cv == 0u) ? 0u : (r - _cv), _ci, r, r_inv32); \
    } \
}
                    R235_C_BWD(7u,cu7,p7); R235_C_BWD(6u,cu6,p6); R235_C_BWD(5u,cu5,p5); R235_C_BWD(4u,cu4,p4);
                    R235_C_BWD(3u,cu3,p3); R235_C_BWD(2u,cu2,p2); R235_C_BWD(1u,cu1,p1); R235_C_BWD(0u,cu0,p1);
#undef R235_C_BWD
                }
            }
        }
    }

    uint32_t s_shift = bob.stripe_shift & 0xFFu;
    uint32_t s_mask = bob.stripe_mask, sb_cap = bob.sb_cap, sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    uint32_t total_sb32 = 8u * bob.num_stripes;
    uint32_t half_u = uint32_t(params.half_i), W = half_u << 1u;
    for (uint k = 0u; k < 8u; k++) {
        uint32_t max_j = tg.tj[k];
        uint32_t tile_stripes = (max_j == 0u) ? 0u : min(bob.num_stripes, (max_j + (1u << s_shift) - 1u) >> s_shift);
        if (tile_stripes == 0u) continue;
        uint32_t q_sb_base = tg.q_orig[k] * bob.num_stripes, max_j1 = max_j + 1u;
        uint32_t i0 = 0u, j0 = 1u, m1 = W, j1 = 1u, x = half_u, j = max_j1, lim_add = W;
        uint32_t root_ij = root_arr[k];
        if (root_ij == 0u) { x = half_u; j = 1u; }
        else if (root_ij != 0xFFFFFFFFu) {
            uint32_t m1_init = r - root_ij, a, ja, b, jb; bool sw;
            if (m1_init > (r >> 1u)) { a = m1_init; ja = 1u; b = root_ij; jb = 1u; sw = true; }
            else                     { a = r;       ja = 0u; b = m1_init; jb = 1u; sw = false; }
            bool euc_ok = true;
            if (a >= W && b >= W) {
#if R304_CACHE_FA
                float fb = float(b);
                while (true) {
                    uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, fb)));
                    ja += q0 * jb; a -= q0 * b;
                    if (a < W || ja + jb > max_j) break;
                    float fa = float(a);
                    uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(fb * 0.9999985f, fa)));
                    jb += q1 * ja; b -= q1 * a;
                    if (b < W || ja + jb > max_j) break;
                    fb = float(b);
                }
#else
                while (true) {
                    uint32_t q0 = max(uint32_t(a >= b), uint32_t(fast::divide(float(a) * 0.9999985f, float(b))));
                    ja += q0 * jb; a -= q0 * b;
                    if (a < W || ja + jb > max_j) break;
                    uint32_t q1 = max(uint32_t(b >= a), uint32_t(fast::divide(float(b) * 0.9999985f, float(a))));
                    jb += q1 * ja; b -= q1 * a;
                    if (b < W || ja + jb > max_j) break;
                }
#endif
                if (a < W) { if (a == 0u || ja > max_j) euc_ok = false; else { uint32_t ta=a; a=b; b=ta; uint32_t tj=ja; ja=jb; jb=tj; sw=!sw; } }
                else if (b < W) { if (b == 0u || jb > max_j) euc_ok = false; }
                else euc_ok = false;
            }
            if (euc_ok && a >= W) {
                if ((params.bucket_lp_base & 0x10000000u) != 0u && ja + jb > max_j) {
                    if (b >= half_u + uint32_t(!sw)) euc_ok = false; else { a = W - b; ja = max_j1; }
                } else {
                    uint32_t q = fk_div_tail_u30_nodiv(a - W, b) + 1u; a -= q * b;
                    ja = (jb > 0u && q > max_j) ? max_j1 : min(max_j1, ja + q * jb);
                }
            }
            if (euc_ok) {
                uint32_t ti0 = sw ? b : a, tj0 = sw ? jb : ja, tm1 = sw ? a : b, tj1 = sw ? ja : jb;
                if (ti0 != 0u && tm1 != 0u && !(tj0 > max_j && tj1 > max_j)) {
                    i0 = ti0; j0 = tj0; m1 = tm1; j1 = tj1; lim_add = W - i0;
                    if (i0 < half_u) { x = half_u + i0; j = j0; } else if (m1 <= half_u) { x = half_u - m1; j = j1; } else { x = (half_u + i0) - m1; j = j0 + j1; }
                }
            }
        }
        for (uint32_t sb0 = 0u; sb0 < tile_stripes; sb0 += W_STR) {
            uint32_t j_end = min(max_j, (sb0 + W_STR) << s_shift);
            while (j <= j_end) {
                if (((j | x) & 1u) != 0u) {
                    uint32_t j_zero = j - 1u, loc_sb = (j_zero >> s_shift) - sb0;
                    uint32_t val = ((j_zero & s_mask) << 22u) | packed_dlp | x;
                    uint32_t slot = atomic_fetch_add_explicit(&tg_cnt[loc_sb], 1u, memory_order_relaxed);
                    if (slot < CAP) mem[loc_sb * CAP + slot] = val;
                    else {
                        uint32_t sb_id = q_sb_base + sb0 + loc_sb;
                        uint32_t pos = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], 1u, memory_order_relaxed);
                        if (pos < sb_cap) sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = val;
                    }
                }
                if (x < lim_add) { x += i0; j += j0; } else if (x >= m1) { x -= m1; j += j1; } else { x = (x + i0) - m1; j += j0 + j1; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < W_STR) {
                uint32_t raw_c = atomic_exchange_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
                if ((sb0 + tid) < tile_stripes) {
                    uint32_t c = min(raw_c, CAP);
                    if (c > 0u) {
                        uint32_t sb_id = q_sb_base + sb0 + tid;
                        uint32_t gb = atomic_fetch_add_explicit(&sb_counts[sb_id << sb_cshift], c, memory_order_relaxed);
                        uint32_t b0 = gb >> 10u, b1 = (gb + c - 1u) >> 10u;
                        threadgroup const uint32_t *src = mem + tid * CAP;
                        if (b0 == b1 && gb + c <= sb_cap) {
                            device uint32_t *dst = sb_data + ((uint64_t(b0 * total_sb32 + sb_id) << 10u) | uint64_t(gb & 1023u));
                            for (uint32_t i = 0u; i < c; i++) dst[i] = src[i];
                        } else {
                            for (uint32_t i = 0u; i < c; i++) {
                                uint32_t pos = gb + i;
                                if (pos < sb_cap) sb_data[(uint64_t((pos >> 10u) * total_sb32 + sb_id) << 10u) | uint64_t(pos & 1023u)] = src[i];
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void fk_u30_tgwin_8q_w192_c9_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t mem[192 * 9];
    threadgroup atomic_uint tg_cnt[192];
    fk_u30_tgwin_8q_2bar_impl<192u, 9u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, mem, tg_cnt, tg_pos, tid);
}

kernel void fk_u30_tgwin_8q_w256_c6_2bar(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup U31LeanTg tg;
    threadgroup uint32_t mem[256 * 6];
    threadgroup atomic_uint tg_cnt[256];
    fk_u30_tgwin_8q_2bar_impl<256u, 6u>(params, lats, u30_fb, sb_counts, sb_data, bob, tg, mem, tg_cnt, tg_pos, tid);
}

// ============================================================================
// Round 73 Track A1 — Split 2-Stage L2-TLB-Resident & Low-Register `u30_l1`!
//   Stage 1A (`fk_u30_xform_8q`): Pure-ALU 8-way Montgomery batch inversion writing
//     coalesced `u30_roots_out[k * n_u30 + p_idx]` (ZERO `sb_data` scatter!).
//   Stage 1B (`fk_u30_walk_kq`): Ultra-lean (~14 reg -> 100% warp occupancy!) FK walk
//     scattering `k_cnt` tiles (`1` or `2`) at a time into `<= 768..1,536` L2-TLB-resident
//     super-buckets (`49..98 KB` active write lines -> 100% L2 cache coalescing!).
// ============================================================================
kernel void fk_u30_xform_8q(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device uint32_t *u30_roots_out     [[buffer(3)]],
    constant BobParams &bob            [[buffer(4)]], // _pad0 = q_slab_cnt, _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_slab_cnt = bob._pad0;
    uint32_t n_u30 = bob._pad1;

    uint32_t p_idx = tg_pos.x * 256u + tid;
    bool in_bounds = (p_idx < n_u30);
    bool valid = in_bounds;
    uint32_t r = 0u, s = 0u;
    uint64_t mu = 0ull;
    if (valid) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp == 0u) {
            valid = false;
        } else {
            bool u32_mode = ((params.bucket_lp_base & 0x00080000u) != 0u);
            bool u31_mode = (!u32_mode) && ((params.bucket_lp_base & 0x00040000u) != 0u);
            r = u32_mode ? (((fp.r_dlp & 0x7FFFFFFFu) << 1u) | 1u)
                         : (u31_mode ? (((fp.r_dlp & 0x3FFFFFFFu) << 1u) | 1u)
                                     : (((fp.r_dlp & 0x1FFFFFFFu) << 1u) | 1u));
            s = fp.s;
            if (r < 3u) {
                valid = false;
            } else {
                mu = u30_barrett_mu(r);
            }
        }
    }

    threadgroup SpecialQLattice tg_lats[U30_BATCH];
    threadgroup bool tg_fast_i64[U30_BATCH];
    int64_t s64 = int64_t(s);
    for (uint32_t q_sub_base = 0u; q_sub_base < q_slab_cnt; q_sub_base += U30_BATCH) {
        uint32_t q_sub_cnt = min(U30_BATCH, q_slab_cnt - q_sub_base);
        if (tid < q_sub_cnt) {
            SpecialQLattice l = lats[q_slab_base + q_sub_base + tid];
            tg_lats[tid] = l;
            bool ok_u0 = (uint64_t(l.u0 + (1ll << 60)) < (1ull << 61));
            bool ok_v0 = (uint64_t(l.v0 + (1ll << 60)) < (1ull << 61));
            bool ok_u1 = (uint64_t(l.u1 + (1ll << 30)) < (1ull << 31));
            bool ok_v1 = (uint64_t(l.v1 + (1ll << 30)) < (1ull << 31));
            tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint32_t cu_arr[U30_BATCH];
            uint32_t cv_arr[U30_BATCH];
            uint32_t pref[U30_BATCH];
            uint32_t prod = 1u;

            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[k];
                bool skip_q = false;
                if (lat.is_rat_q == 2u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    skip_q = (r == q1 || r == q2);
                } else if (lat.is_rat_q == 3u) {
                    uint32_t q1 = uint32_t(lat.qs_inv64);
                    uint32_t q2 = uint32_t(lat.qs_inv64 >> 32);
                    uint32_t q3 = uint32_t(lat.qs_lim64);
                    skip_q = (r == q1 || r == q2 || r == q3);
                } else if (lat.qs > 1ull) {
                    skip_q = (rem_u64_barrett(lat.qs, r, mu) == 0u);
                }
                if (skip_q) {
                    cu_arr[k] = 0u;
                    cv_arr[k] = 0u;
                    pref[k] = prod;
                    continue;
                }
                uint32_t cu, cv;
                if (s == 0xFFFFFFFFu) {
                    cu = rem_i64_mod_u32_barrett(lat.u1, r, mu);
                    cv = rem_i64_mod_u32_barrett(lat.v1, r, mu);
                } else if (tg_fast_i64[k]) {
                    cu = rem_i64_mod_u32_barrett(lat.u0 - lat.u1 * s64, r, mu);
                    cv = rem_i64_mod_u32_barrett(lat.v0 - lat.v1 * s64, r, mu);
                } else {
                    uint32_t u0m = rem_i64_mod_u32_barrett(lat.u0, r, mu);
                    uint32_t u1m = rem_i64_mod_u32_barrett(lat.u1, r, mu);
                    uint32_t u1s = mul_mod_u32_barrett(u1m, s, r, mu);
                    cu = (u0m >= u1s) ? (u0m - u1s) : (r - (u1s - u0m));
                    uint32_t v0m = rem_i64_mod_u32_barrett(lat.v0, r, mu);
                    uint32_t v1m = rem_i64_mod_u32_barrett(lat.v1, r, mu);
                    uint32_t v1s = mul_mod_u32_barrett(v1m, s, r, mu);
                    cv = (v0m >= v1s) ? (v0m - v1s) : (r - (v1s - v0m));
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = (prod == 1u) ? cu : mul_mod_u32_barrett(prod, cu, r, mu);
                }
            }

            uint32_t inv_all = mod_inv_u32(prod, r);
            if (inv_all != 0xFFFFFFFFu) {
                uint32_t run_inv = inv_all;
                for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                    uint32_t cu = cu_arr[k];
                    uint32_t out_r = 0xFFFFFFFFu;
                    if (cu != 0u) {
                        uint32_t cu_inv = (pref[k] == 1u) ? run_inv : mul_mod_u32_barrett(run_inv, pref[k], r, mu);
                        if (k > 0) {
                            run_inv = mul_mod_u32_barrett(run_inv, cu, r, mu);
                        }
                        uint32_t cv = cv_arr[k];
                        uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                        out_r = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu);
                    }
                    u30_roots_out[uint64_t(q_sub_base + uint(k)) * uint64_t(n_u30) + uint64_t(p_idx)] = out_r;
                }
            } else {
                for (uint k = 0u; k < q_sub_cnt; k++) {
                    uint32_t cu_inv = mod_inv_u32(cu_arr[k], r);
                    uint32_t out_r = 0xFFFFFFFFu;
                    if (cu_inv != 0xFFFFFFFFu) {
                        uint32_t cv = cv_arr[k];
                        uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                        out_r = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu);
                    }
                    u30_roots_out[uint64_t(q_sub_base + k) * uint64_t(n_u30) + uint64_t(p_idx)] = out_r;
                }
            }
        } else if (in_bounds) {
            for (uint k = 0u; k < q_sub_cnt; k++) {
                u30_roots_out[uint64_t(q_sub_base + k) * uint64_t(n_u30) + uint64_t(p_idx)] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fk_u30_walk_kq(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device const uint32_t *u30_roots   [[buffer(3)]],
    device atomic_uint *sb_counts      [[buffer(4)]],
    device uint32_t *sb_data           [[buffer(5)]],
    constant BobParams &bob            [[buffer(6)]], // _pad0 = k_lo | (k_cnt << 16), _pad1 = n_u30
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t k_lo = bob._pad0 & 0xFFFFu;
    uint32_t k_cnt = bob._pad0 >> 16u;
    uint32_t n_u30 = bob._pad1;

    threadgroup uint32_t tg_tj[8];
    if (tid < k_cnt && tid < 8u) {
        uint32_t lp_j = lats[q_slab_base + k_lo + tid]._pad;
        tg_tj[tid] = (lp_j > 0u) ? min(lp_j, params.max_j) : params.max_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t p_idx = tg_pos.x * 256u + tid;
    if (p_idx >= n_u30) return;

    uint32_t r_dlp = u30_fb[p_idx].r_dlp;
    if (r_dlp == 0u) return;
    bool u32_mode = ((params.bucket_lp_base & 0x00080000u) != 0u);
    bool u31_mode = (!u32_mode) && ((params.bucket_lp_base & 0x00040000u) != 0u);
    uint32_t r = u32_mode ? (((r_dlp & 0x7FFFFFFFu) << 1u) | 1u)
                          : (u31_mode ? (((r_dlp & 0x3FFFFFFFu) << 1u) | 1u)
                                      : (((r_dlp & 0x1FFFFFFFu) << 1u) | 1u));
    if (r < 3u) return;

    uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
    uint32_t lp_half = (lp_shift > 0u) ? (1u << (lp_shift - 1u)) : 0u;
    uint32_t dlp;
    if (u32_mode) {
        uint32_t msb = 31u - clz(r);
        uint32_t frac2 = (msb >= 2u) ? ((r >> (msb - 2u)) & 3u) : 0u;
        uint32_t lp = (((msb << 2u) | frac2) * 3u + 8u) >> 4u;
        uint32_t lp_lo = params.bucket_lp_base & 0xFFFFu;
        dlp = encode_dlp_from_lp(lp, lp_lo, lp_shift);
    } else if (u31_mode) {
        if (BUCKET_DLP_MAX <= 3u) {
            dlp = r_dlp >> 30u;
        } else {
            dlp = min(((r_dlp >> 30) * 3u + lp_half) >> lp_shift, BUCKET_DLP_MAX);
        }
    } else {
        dlp = min(r_dlp >> 29, BUCKET_DLP_MAX);
    }
    uint32_t packed_dlp = dlp << 17u;

    for (uint32_t kk = 0u; kk < k_cnt; kk++) {
        uint32_t q_local = k_lo + kk;
        uint32_t root_ij = u30_roots[uint64_t(q_local) * uint64_t(n_u30) + uint64_t(p_idx)];
        if (root_ij != 0xFFFFFFFFu) {
            fk_walk_prime_bob_u30(q_local, r, root_ij, packed_dlp, even_pack, tg_tj[kk], params, bob, sb_counts, sb_data);
        }
    }
}

// ============================================================================
// Round 45 Track A2 — Full 8-Byte `u33_mode` Bucket Scatter (`B_g` up to 8.59B < 2^33!)
//   For every odd prime `r in (2^32, 2^33)` (`4,294,967,297 .. 8,589,934,591`), BOTH bit 32
//   AND bit 0 of `r` are implicitly 1 -> ONLY 31 variable bits! Packing `(r >> 1) & 0x7FFFFFFF`
//   in low 31 bits of `r_dlp`, `s >> 32` in bit 31 of `r_dlp`, and `s & 0xFFFFFFFF` in `s` fits
//   ALL 8.59 BILLION primes in the EXACT SAME 8 bytes/prime (`FbPrimeU30`)!
// ============================================================================
inline uint64_t u33_barrett_mu(uint64_t r64) {
    float inv_f = 1.0f / float(r64);
    uint64_t q = uint64_t(inv_f * 18446744073709551616.0f);
    int64_t e0 = int64_t(0ull - q * r64);
    int64_t dq0 = (e0 >= 0ll) ? int64_t(mulhi(uint64_t(e0), q)) : -int64_t(mulhi(uint64_t(-e0), q));
    q += uint64_t(dq0);
    int64_t e1 = int64_t(0ull - q * r64);
    int64_t dq1 = (e1 >= 0ll) ? int64_t(mulhi(uint64_t(e1), q)) : -int64_t(mulhi(uint64_t(-e1), q));
    q += uint64_t(dq1);
    int64_t e2 = int64_t(0ull - q * r64);
    if (e2 < 0ll) { q -= 1ull; e2 += int64_t(r64); }
    if (e2 < 0ll) { q -= 1ull; }
    else if (uint64_t(e2) >= r64) { q += 1ull; }
    return q;
}

inline uint64_t rem_u64_barrett64(uint64_t x, uint64_t r64, uint64_t mu) {
    uint64_t q = mulhi(x, mu);
    uint64_t rem = x - q * r64;
    if (rem >= r64) rem -= r64;
    if (rem >= r64) rem -= r64;
    return rem;
}

inline uint64_t rem_i64_mod_u64_barrett64(int64_t a, uint64_t r64, uint64_t mu) {
    if (a >= 0ll) {
        return rem_u64_barrett64(uint64_t(a), r64, mu);
    }
    uint64_t rem = rem_u64_barrett64(uint64_t(-a), r64, mu);
    return (rem == 0ull) ? 0ull : (r64 - rem);
}

// Exact `(a * b) mod r64` for ALL `0 <= a, b < r64 < 2^33` (`hi = mulhi(a, b) < 4`, zero 128-bit div!)
inline uint64_t mul_mod_u64_barrett64(uint64_t a, uint64_t b, uint64_t r64, uint64_t mu, uint64_t rem_2p64) {
    uint64_t lo = a * b;
    uint64_t hi = mulhi(a, b);
    uint64_t rlo = rem_u64_barrett64(lo, r64, mu);
    uint64_t t = rlo + hi * rem_2p64;
    uint64_t r2 = r64 << 1;
    if (t >= r2) t -= r2;
    if (t >= r64) t -= r64;
    if (t >= r64) t -= r64;
    return t;
}

// Round 46 Track A1: Hybrid 32-Bit Tail `mod_inv_u64` for `m < 2^33`!
// After Step 0 (`r1 >= 2^32 => q = 1` with ZERO division!) + at most ONE 64-bit division,
// BOTH remainders drop strictly below 2^32 and the entire ~18-20 iteration Euclid loop runs
// in native 32-bit `uint32_t` hardware division (`~15-20x` fewer 64-bit emulated divisions!).
inline uint64_t mod_inv_u64(uint64_t a, uint64_t m) {
    if (a == 0ull || m <= 1ull) return 0xFFFFFFFFFFFFFFFFull;
    uint64_t r0 = m;
    uint64_t r1 = (a >= m) ? (a % m) : a;
    if (r1 == 0ull) return 0xFFFFFFFFFFFFFFFFull;
    uint64_t t0 = 0ull;
    uint64_t t1 = 1ull;
    bool neg = true;
    if (r0 >= 0x100000000ull && r1 >= 0x100000000ull && r0 < 0x200000000ull) {
        uint64_t r2 = r0 - r1;
        r0 = r1;
        r1 = r2;
        t0 = 1ull;
        t1 = 1ull;
        neg = false;
    }
    while (r0 >= 0x100000000ull && r1 != 0ull) {
        uint64_t q = r0 / r1;
        uint64_t r2 = r0 - q * r1;
        uint64_t t2 = t0 + q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    uint32_t a0 = uint32_t(r0);
    uint32_t a1 = uint32_t(r1);
    while (a1 != 0u) {
        uint32_t q = a0 / a1;
        uint32_t a2 = a0 - q * a1;
        uint64_t t2 = t0 + uint64_t(q) * t1;
        a0 = a1;
        a1 = a2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    if (a0 != 1u) return 0xFFFFFFFFFFFFFFFFull;
    return neg ? (m - t0) : t0;
}

inline void fk_walk_prime_bob_u33(
    uint32_t q_local,
    uint64_t r64,
    uint64_t root_ij,
    uint32_t packed_dlp,
    bool even_pack,
    uint32_t tile_max_j,
    constant SieveBatchParams &params,
    constant BobParams &bob,
    device atomic_uint *sb_counts,
    device uint32_t *sb_data
) {
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t W = half_u << 1;
    uint64_t W64 = uint64_t(W);
    uint32_t max_j = tile_max_j;
    uint32_t q_sb_base = q_local * bob.num_stripes;
    uint32_t sb_cshift = (bob.q_off_flags >> 24u) & 0xFu;
    if (root_ij == 0ull) {
        for (uint32_t j = 1u; j <= max_j; j++) {
            fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, half_u, j, even_pack, bob, sb_counts, sb_data);
        }
        return;
    }

    // Round 46 Track A1: Hybrid 32-Bit Tail Franke-Kleinjung for `r64 in (2^32, 2^33)`!
    // At most ONE 64-bit division reduces BOTH `i0, m1 < 2^32`; all remaining Euclid steps use native 32-bit `/`!
    uint64_t i0 = r64, m1 = r64 - root_ij;
    uint32_t j0 = 0u, j1 = 1u;
    if (m1 >= 0x100000000ull) {
        // `r64 < 2^33 <= 2 * m1` => `q = 1` exact (zero division!), `i0` drops `< 2^32`!
        i0 -= m1;
        j0 = 1u;
        if (i0 == 0ull) return;
        if (i0 >= W64) {
            uint64_t q = m1 / i0;
            m1 -= q * i0;
            uint64_t j1n = uint64_t(j1) + q * uint64_t(j0);
            j1 = (j1n > uint64_t(max_j)) ? (max_j + 1u) : uint32_t(j1n);
            if (m1 == 0ull) return;
        } else {
            uint64_t q = (m1 - W64) / i0 + 1ull;
            m1 -= q * i0;
            uint64_t j1n = uint64_t(j1) + q * uint64_t(j0);
            j1 = (j1n > uint64_t(max_j)) ? (max_j + 1u) : uint32_t(j1n);
        }
    } else {
        if (m1 >= W64) {
            uint64_t q = i0 / m1;
            i0 -= q * m1;
            uint64_t j0n = uint64_t(j0) + q * uint64_t(j1);
            j0 = (j0n > uint64_t(max_j)) ? (max_j + 1u) : uint32_t(j0n);
            if (i0 == 0ull) return;
        } else {
            uint64_t q = (i0 - W64) / m1 + 1ull;
            i0 -= q * m1;
            uint64_t j0n = uint64_t(j0) + q * uint64_t(j1);
            j0 = (j0n > uint64_t(max_j)) ? (max_j + 1u) : uint32_t(j0n);
        }
    }
    if (j0 > max_j && j1 > max_j) return;

    uint32_t i0_u = uint32_t(i0);
    uint32_t m1_u = uint32_t(m1);
    uint32_t max_j1 = max_j + 1u;
    while (true) {
        if (i0_u >= W) {
            if (j1 > max_j) return;
            if (m1_u >= W) {
                uint32_t q = i0_u / m1_u;
                i0_u -= q * m1_u;
                j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
                if (i0_u == 0u) break;
            } else {
                uint32_t q = (i0_u - W) / m1_u + 1u;
                i0_u -= q * m1_u;
                j0 = (q > max_j) ? max_j1 : min(max_j1, j0 + q * j1);
                break;
            }
        }
        if (m1_u >= W) {
            if (j0 > max_j) return;
            if (i0_u >= W) {
                uint32_t q = m1_u / i0_u;
                m1_u -= q * i0_u;
                j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
                if (m1_u == 0u) break;
            } else {
                uint32_t q = (m1_u - W) / i0_u + 1u;
                m1_u -= q * i0_u;
                j1 = (j0 > 0u && q > max_j) ? max_j1 : min(max_j1, j1 + q * j0);
                break;
            }
        } else {
            break;
        }
        if ((j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0_u >= half_u && m1_u > half_u)) return;
    }
    if (i0_u == 0u || m1_u == 0u || (j0 > max_j && j1 > max_j) || (j0 + j1 > max_j && i0_u >= half_u && m1_u > half_u)) return;

    uint32_t x = half_u;
    uint32_t j = 0u;
    uint32_t lim_add = W - i0_u;
    while (true) {
        if (x < lim_add) {
            x += i0_u;
            j += j0;
        } else if (x >= m1_u) {
            x -= m1_u;
            j += j1;
        } else {
            x = (x + i0_u) - m1_u;
            j += j0 + j1;
        }
        if (j > max_j) break;
        fk_bob_emit_hit_u30(q_sb_base, sb_cshift, packed_dlp, x, j, even_pack, bob, sb_counts, sb_data);
    }
}

kernel void fk_xform_bob_scatter_u33_l1(
    constant SieveBatchParams &params  [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u33_fb    [[buffer(2)]],
    device atomic_uint *sb_counts      [[buffer(3)]],
    device uint32_t *sb_data           [[buffer(4)]],
    constant BobParams &bob            [[buffer(5)]], // _pad0 = q_slab_cnt, _pad1 = n_u33
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    bool even_pack = (bob.q_off_flags & 0x40000000u) != 0u;
    uint32_t q_slab_base = bob.q_off_flags & 0x00FFFFFFu;
    uint32_t q_slab_cnt = bob._pad0;
    uint32_t n_u33 = bob._pad1;

    uint32_t p_idx = tg_pos.x * 256u + tid;
    bool valid = (p_idx < n_u33);
    uint64_t r64 = 0ull, s64 = 0ull, mu = 0ull, rem_2p64 = 0ull;
    uint32_t packed_dlp = 0u;
    if (valid) {
        FbPrimeU30 fp = u33_fb[p_idx];
        r64 = (1ull << 32) | (uint64_t(fp.r_dlp & 0x7FFFFFFFu) << 1u) | 1ull;
        s64 = (uint64_t(fp.r_dlp >> 31u) << 32u) | uint64_t(fp.s);
        uint32_t lp_lo = params.bucket_lp_base & 0xFFFFu;
        uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
        uint32_t lp = (r64 >= 6100000000ull) ? 25u : 24u;
        uint32_t dlp = encode_dlp_from_lp(lp, lp_lo, lp_shift);
        packed_dlp = dlp << 17u;
        mu = u33_barrett_mu(r64);
        rem_2p64 = 0ull - mu * r64;
    }

    threadgroup SpecialQLattice tg_lats[U30_BATCH];
    threadgroup bool tg_fast_i64[U30_BATCH];
    int64_t s64_i = int64_t(s64);
    for (uint32_t q_sub_base = 0u; q_sub_base < q_slab_cnt; q_sub_base += U30_BATCH) {
        uint32_t q_sub_cnt = min(U30_BATCH, q_slab_cnt - q_sub_base);
        if (tid < q_sub_cnt) {
            SpecialQLattice l = lats[q_slab_base + q_sub_base + tid];
            tg_lats[tid] = l;
            // Round 46 Track A1: Exact overflow guard for fused `u0 - u1*s64` with `s64 < 2^33`:
            // `|u0|, |v0| < 2^60, |u1|, |v1| < 2^29` => `|u1 * s64| < 2^62` => `|u0 - u1 * s64| < 5*2^60 < INT64_MAX`!
            bool ok_u0 = (uint64_t(l.u0 + (1ll << 60)) < (1ull << 61));
            bool ok_v0 = (uint64_t(l.v0 + (1ll << 60)) < (1ull << 61));
            bool ok_u1 = (uint64_t(l.u1 + (1ll << 29)) < (1ull << 30));
            bool ok_v1 = (uint64_t(l.v1 + (1ll << 29)) < (1ull << 30));
            tg_fast_i64[tid] = ok_u0 && ok_v0 && ok_u1 && ok_v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint64_t cu_arr[U30_BATCH];
            uint64_t cv_arr[U30_BATCH];
            uint64_t pref[U30_BATCH];
            uint64_t prod = 1ull;

            for (uint k = 0u; k < q_sub_cnt; k++) {
                SpecialQLattice lat = tg_lats[k];
                bool skip_q = false;
                if (lat.is_rat_q >= 2u) {
                    // 2/3-prime special-q primes q1, q2, q3 < 2^32 < r64 -> guaranteed coprime!
                    skip_q = false;
                } else if (lat.qs > 1ull) {
                    skip_q = (rem_u64_barrett64(lat.qs, r64, mu) == 0ull);
                }
                if (skip_q) {
                    cu_arr[k] = 0ull;
                    cv_arr[k] = 0ull;
                    pref[k] = prod;
                    continue;
                }
                uint64_t cu, cv;
                if (tg_fast_i64[k]) {
                    cu = rem_i64_mod_u64_barrett64(lat.u0 - lat.u1 * s64_i, r64, mu);
                    cv = rem_i64_mod_u64_barrett64(lat.v0 - lat.v1 * s64_i, r64, mu);
                } else {
                    uint64_t u0m = rem_i64_mod_u64_barrett64(lat.u0, r64, mu);
                    uint64_t u1m = rem_i64_mod_u64_barrett64(lat.u1, r64, mu);
                    uint64_t u1s = mul_mod_u64_barrett64(u1m, s64, r64, mu, rem_2p64);
                    cu = (u0m >= u1s) ? (u0m - u1s) : (r64 - (u1s - u0m));
                    uint64_t v0m = rem_i64_mod_u64_barrett64(lat.v0, r64, mu);
                    uint64_t v1m = rem_i64_mod_u64_barrett64(lat.v1, r64, mu);
                    uint64_t v1s = mul_mod_u64_barrett64(v1m, s64, r64, mu, rem_2p64);
                    cv = (v0m >= v1s) ? (v0m - v1s) : (r64 - (v1s - v0m));
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0ull) {
                    prod = (prod == 1ull) ? cu : mul_mod_u64_barrett64(prod, cu, r64, mu, rem_2p64);
                }
            }

            uint64_t inv_all = mod_inv_u64(prod, r64);
            if (inv_all != 0xFFFFFFFFFFFFFFFFull) {
                uint64_t run_inv = inv_all;
                for (int k = int(q_sub_cnt) - 1; k >= 0; k--) {
                    uint64_t cu = cu_arr[k];
                    if (cu != 0ull) {
                        uint64_t cu_inv = (pref[k] == 1ull) ? run_inv : mul_mod_u64_barrett64(run_inv, pref[k], r64, mu, rem_2p64);
                        if (k > 0) {
                            run_inv = mul_mod_u64_barrett64(run_inv, cu, r64, mu, rem_2p64);
                        }
                        uint64_t cv = cv_arr[k];
                        uint64_t neg_cv = (cv == 0ull) ? 0ull : (r64 - cv);
                        uint64_t root_ij = mul_mod_u64_barrett64(neg_cv, cu_inv, r64, mu, rem_2p64);
                        uint32_t tj = (tg_lats[k]._pad > 0u) ? min(tg_lats[k]._pad, params.max_j) : params.max_j;
                        fk_walk_prime_bob_u33(q_sub_base + uint(k), r64, root_ij, packed_dlp, even_pack, tj, params, bob, sb_counts, sb_data);
                    }
                }
            } else {
                for (uint k = 0u; k < q_sub_cnt; k++) {
                    uint64_t cu_inv = mod_inv_u64(cu_arr[k], r64);
                    if (cu_inv != 0xFFFFFFFFFFFFFFFFull) {
                        uint64_t cv = cv_arr[k];
                        uint64_t neg_cv = (cv == 0ull) ? 0ull : (r64 - cv);
                        uint64_t root_ij = mul_mod_u64_barrett64(neg_cv, cu_inv, r64, mu, rem_2p64);
                        uint32_t tj = (tg_lats[k]._pad > 0u) ? min(tg_lats[k]._pad, params.max_j) : params.max_j;
                        fk_walk_prime_bob_u33(q_sub_base + k, r64, root_ij, packed_dlp, even_pack, tj, params, bob, sb_counts, sb_data);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Round 120 Track A: 128-bit `uint4` (8-hit/load) Coalesced Phase B2 Bucket Replay!
// `bucket_cap` is 64-element (128-byte) aligned on all production paths -> 4x fewer DRAM load
// instructions & 8-way pipelined TG-SRAM atomics + parallel tail! 100.000% bit-exact!
template<uint TG_SZ = uint(SIEVE_TG_SIZE)>
inline void replay_bucket_hits_u16(
    device const uint16_t *b_ptr,
    uint32_t cnt,
    uint32_t b_cap,
    uint32_t row_off,
    uint32_t lp_base,
    uint32_t lp_step,
    uint tid,
    threadgroup atomic_uint *sieve_buf
) {
    if ((b_cap & 7u) == 0u) {
        device const uint4 *b_ptr8 = (device const uint4 *)b_ptr;
        uint32_t quads = cnt >> 3u;
        for (uint idx = tid; idx < quads; idx += TG_SZ) {
            uint4 qv = b_ptr8[idx];
            uint32_t w0 = qv.x;
            uint32_t h0 = w0 & 0xFFFFu;
            uint32_t pos0 = h0 & SEG_MASK;
            uint32_t lp0 = lp_base + (h0 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos0 >> 2)], lp0 << ((pos0 & 3u) * 8u), memory_order_relaxed);
            uint32_t h1 = w0 >> 16u;
            uint32_t pos1 = h1 & SEG_MASK;
            uint32_t lp1 = lp_base + (h1 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos1 >> 2)], lp1 << ((pos1 & 3u) * 8u), memory_order_relaxed);
            uint32_t w1 = qv.y;
            uint32_t h2 = w1 & 0xFFFFu;
            uint32_t pos2 = h2 & SEG_MASK;
            uint32_t lp2 = lp_base + (h2 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos2 >> 2)], lp2 << ((pos2 & 3u) * 8u), memory_order_relaxed);
            uint32_t h3 = w1 >> 16u;
            uint32_t pos3 = h3 & SEG_MASK;
            uint32_t lp3 = lp_base + (h3 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos3 >> 2)], lp3 << ((pos3 & 3u) * 8u), memory_order_relaxed);
            uint32_t w2 = qv.z;
            uint32_t h4 = w2 & 0xFFFFu;
            uint32_t pos4 = h4 & SEG_MASK;
            uint32_t lp4 = lp_base + (h4 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos4 >> 2)], lp4 << ((pos4 & 3u) * 8u), memory_order_relaxed);
            uint32_t h5 = w2 >> 16u;
            uint32_t pos5 = h5 & SEG_MASK;
            uint32_t lp5 = lp_base + (h5 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos5 >> 2)], lp5 << ((pos5 & 3u) * 8u), memory_order_relaxed);
            uint32_t w3 = qv.w;
            uint32_t h6 = w3 & 0xFFFFu;
            uint32_t pos6 = h6 & SEG_MASK;
            uint32_t lp6 = lp_base + (h6 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos6 >> 2)], lp6 << ((pos6 & 3u) * 8u), memory_order_relaxed);
            uint32_t h7 = w3 >> 16u;
            uint32_t pos7 = h7 & SEG_MASK;
            uint32_t lp7 = lp_base + (h7 >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos7 >> 2)], lp7 << ((pos7 & 3u) * 8u), memory_order_relaxed);
        }
        uint32_t tail_idx = (quads << 3u) + tid;
        if (tail_idx < cnt) {
            uint32_t h = uint32_t(b_ptr[tail_idx]);
            uint32_t pos = h & SEG_MASK;
            uint32_t lp = lp_base + (h >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
        }
    } else {
        for (uint idx = tid; idx < cnt; idx += TG_SZ) {
            uint32_t h = uint32_t(b_ptr[idx]);
            uint32_t pos = h & SEG_MASK;
            uint32_t lp = lp_base + (h >> SEG_LOG2) * lp_step;
            atomic_fetch_add_explicit(&sieve_buf[row_off + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
        }
    }
}

// Kernel 2: Multi-Row Single-Buffer Register-Mask On-Chip SRAM Lattice Sieve!
// Uses 4-byte per-q `root_ij` + L2-resident shared 8-byte `FbStatic` (3.0x less SLC/DRAM traffic!)
// and compile-time `SIEVE_SEG_W` ({8192, 16384, 32768}) x `SIEVE_ROWS_TG` ({4, 2, 1}) = 32 KB SRAM!
template<bool USE_BUCKETS, uint ROW_STEP, bool HAS_ALG = true>
inline void lattice_sieve_rows_impl(
    constant SieveBatchParams &params,
    device const uint32_t *rat_roots,
    device const uint32_t *alg_roots,
    device const FbStatic *rat_static,
    device const FbStatic *alg_static,
    device const uchar2 *thresholds,
    device atomic_uint *cand_count,
    device GpuCand *cand_out,
    device const uint32_t *bucket_counts,
    device const uint16_t *bucket_data,
    uint32_t q_off,
    threadgroup atomic_uint *sieve_buf,
    uint2 tg_pos,
    uint tid
) {
    // L2-Broadcast Grid Transpose (bit 31 of q_off): tg_pos.x = j_blk, tg_pos.y = q_local so all
    // 32 Apple7 cores lockstep-share ONE 224KB root_ij[q_idx] + 447KB FbStatic inside GPU L2!
    // Round 57 Track A1: bits 0..14 = q_base, bits 15..29 = j_chunk_base >> 4 (j-stripe bucket reuse!).
    bool tgrid = (q_off & 0x80000000u) != 0u;
    uint q_local = tgrid ? tg_pos.y : tg_pos.x;
    uint q_base = q_off & 0x7FFFu;
    uint j_chunk_base = ((q_off >> 15u) & 0x7FFFu) << 4u;
    uint q_idx = USE_BUCKETS ? (q_base + q_local) : q_local;
    uint32_t num_bands_hdr = ((params.bucket_lp_base >> 20) & 0xFu) + 1u;
    uint32_t b_j_stride = (USE_BUCKETS && num_bands_hdr == 1u && (params.bucket_num_sides >> 8) > 0u)
        ? (params.bucket_num_sides >> 8)
        : params.max_j;
    uint32_t j_lim_eff = min(params.max_j, j_chunk_base + b_j_stride);
    uint j_blk = tgrid ? tg_pos.x : tg_pos.y;
    uint j_base_zero = j_chunk_base + j_blk * (uint(SIEVE_ROWS_TG) * ROW_STEP);
    if (q_idx >= params.num_q || j_base_zero >= j_lim_eff) return;
    uint32_t j_first = j_base_zero + 1u;
    uint n_rows = (ROW_STEP == 1u)
        ? min(uint(SIEVE_ROWS_TG), j_lim_eff - j_base_zero)
        : min(uint(SIEVE_ROWS_TG), ((j_lim_eff - j_first) >> 1) + 1u);

    // Round 12 Breakthrough #1: Per-special-q adaptive J_q fast-exit (`thresholds[...].x == 255u` sentinel)
    uint32_t th_row_stride = params.num_segs * 16u;
    uint active_rows = 0u;
    for (uint r_i = 0u; r_i < n_rows; r_i++) {
        uint32_t j0_r = j_base_zero + r_i * ROW_STEP;
        uint32_t t_idx = (q_idx * params.max_j + j0_r) * th_row_stride;
        if (thresholds[t_idx].x == 255u) break;
        active_rows++;
    }
    if (active_rows == 0u) return;
    n_rows = active_rows;

    device const uint32_t *rat_q = rat_roots + q_idx * params.n_rat;
    device const uint32_t *alg_q = alg_roots + q_idx * params.n_alg;

    uint32_t slice_start = tid * SIEVE_SLICE_B;
    uint32_t word_base = tid * SIEVE_SLICE_W;
    uint32_t half_u = uint32_t(params.half_i);
    uint32_t rat_sram_end = params.bucket_rat_start;
    uint32_t alg_sram_end = params.bucket_alg_start;

    for (uint seg = 0u; seg < params.num_segs; seg++) {
        uint32_t seg_off = seg * SEG_W;
        uint32_t slice_abs = seg_off + slice_start;

        // =================================================================
        // PASS 1: RATIONAL SIDE (SIEVE_ROWS_TG consecutive j rows at once!)
        // =================================================================
        uint32_t rw[SIEVE_ROWS_TG][SIEVE_SLICE_W];
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] = 0u;
        }
        bool a2_fast = (slice_abs <= half_u);
        uint32_t a2_bias = a2_fast ? (half_u - slice_abs) : 0u;
        // Round 163-D: Zero-Spill Generic Branchless Register Loop (`r < reg_end`, compile-time `w` recurrence `k -= 4 mod r`!)
        // + Snake-Folded 32-Lane Warp (`reg_end .. small_end`) + Warp-Reversed 4-Lane Sub-Warp (`small_end .. warp_end`)
        // + Warp-Rotated Snake-Folded Phase B1a (`warp_end .. rat_mid_end`)!
        uint32_t small_end = params.small_rat_end & 0xFFFFu;
        uint32_t reg_tag = params.small_rat_end >> 16u;
        uint32_t reg_end = (reg_tag != 0u) ? min(reg_tag - 1u, small_end) : small_end;
        // Round 230-S2: Promote `r = 4` into register loop on `odd_bucket_gonly` (eliminates 4096 atomics/seg, 0 Barretts!)
        uint32_t reg4_end = reg_end;
        if (!HAS_ALG && ROW_STEP == 2u && SIEVE_ROWS_TG == 1) {
            while (reg4_end < small_end && (rat_static[reg4_end].r_lp & 0x00FFFFFFu) == 4u) reg4_end++;
        }
        for (uint idx_a = 0u; idx_a < reg4_end; idx_a++) {
            uint32_t step_j = rat_q[idx_a];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = rat_static[idx_a];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            uint32_t lp = st.r_lp >> 24;
            if (r == 2u) {
                if (step_j == 0xFFFFFFFEu || step_j == 0xFFFFFFFCu) continue;
                if (step_j == 0xFFFFFFFDu) {
                    uint32_t addw = lp * 0x01010101u;
                    #pragma unroll
                    for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                        #pragma unroll
                        for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] += addw;
                    }
                    continue;
                }
                uint32_t loc = (j_first * step_j + half_u - slice_abs) & 1u;
                uint32_t w0 = lp * 0x00010001u;
                uint32_t w1 = lp * 0x01000100u;
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t addw = (loc == 0u) ? w0 : w1;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] += addw;
                    if (ROW_STEP == 1u) loc ^= step_j;
                }
                continue;
            }
            if (step_j == 0xFFFFFFFCu) continue;
            if (r == 3u) {
                uint32_t loc = a2_fast
                    ? barrett_mod_u32(j_first * step_j + a2_bias, 3u, st.recip)
                    : single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, 3u, st.recip);
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= 3u) step_j -= 3u; }
                uint32_t m0 = lp * 0x01000001u; // bytes 0, 3
                uint32_t m1 = lp * 0x00010000u; // byte 2
                uint32_t m2 = lp * 0x00000100u; // byte 1
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t a0 = (loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1);
                    uint32_t a1 = (loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2);
                    uint32_t a2 = (loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        uint32_t wm = (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                        rw[r_i][w] += wm;
                    }
                    if (SIEVE_ROWS_TG > 1) {
                        loc += step_j;
                        if (loc >= 3u) loc -= 3u;
                    }
                }
                continue;
            }
            if (!HAS_ALG && ROW_STEP == 2u && SIEVE_ROWS_TG == 1 && r == 4u) {
                uint32_t loc = (j_first * step_j + half_u - slice_abs) & 3u;
                uint32_t addw = lp << (loc << 3u);
                #pragma unroll
                for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[0][w] += addw;
                continue;
            }
            // Generic zero-spill register sieve for ANY r >= 4 (at most 1 byte hit per 4-byte word!).
            uint32_t loc = a2_fast
                ? barrett_mod_u32(j_first * step_j + a2_bias, r, st.recip)
                : single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, r, st.recip);
            uint32_t rm4 = r - 4u;
            if (SIEVE_ROWS_TG == 1) {
                uint32_t k = loc;
                #pragma unroll
                for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                    if (k < 4u) rw[0][w] += (lp << (k * 8u));
                    k = (k < 4u) ? (k + rm4) : (k - 4u);
                }
            } else {
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t k = loc;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        if (k < 4u) rw[r_i][w] += (lp << (k * 8u));
                        k = (k < 4u) ? (k + rm4) : (k - 4u);
                    }
                    loc += step_j;
                    if (loc >= r) loc -= r;
                }
            }
        }
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            uint32_t row_off = r_i * SEG_WORDS + word_base;
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off + w], rw[r_i][w], memory_order_relaxed);
            }
        }
        // Round 217-Lite: Apply `cu == 0` (`0xFFFFFFFCu`) for `r = 2, 3` (`idx < reg_end`, <= 6 L1-cached entries)
        // AFTER `rw[2][8]` is dead (0 register spill -> `maxTG=1024`, 0 atomics since `tid` owns `word_base..+SLICE_W`!)
        for (uint idx_a = 0u; idx_a < reg_end; idx_a++) {
            if (rat_q[idx_a] != 0xFFFFFFFCu) continue;
            uint32_t r_lp = rat_static[idx_a].r_lp;
            uint32_t r = r_lp & 0x00FFFFFFu;
            if (r == 2u && ROW_STEP == 2u) continue;
            uint32_t addw = (r_lp >> 24) * 0x01010101u;
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                uint32_t j_cur = j_first + r_i * ROW_STEP;
                bool hit = (r == 2u) ? ((j_cur & 1u) == 0u) : ((j_cur % 3u) == 0u);
                if (hit) {
                    uint32_t row_off = r_i * SEG_WORDS + word_base;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        uint32_t cur = atomic_load_explicit(&sieve_buf[row_off + w], memory_order_relaxed);
                        atomic_store_explicit(&sieve_buf[row_off + w], cur + addw, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Round 163-D: Snake-Folded 32-Lane Warp (`reg_end .. small_end`) + Warp-Reversed 4-Lane Sub-Warp (`small_end .. warp_end`)!
        uint32_t warp_end = max(small_end, params.med_rat_end);
        uint warp = tid >> 5u;
        uint lane = tid & 31u;
        uint n_warps = uint(SIEVE_TG_SIZE) >> 5u;
        {
            bool wa_fast_pos = (seg_off <= half_u);
            uint32_t wa_bias = wa_fast_pos ? (half_u - seg_off) : 0u;
            uint32_t w_rnd = 0u;
            for (uint base = reg4_end; base < small_end; base += n_warps, w_rnd++) {
                uint w_slot = ((w_rnd & 1u) == 0u) ? warp : (n_warps - 1u - warp);
                uint idx = base + w_slot;
                uint32_t step_j = 0xFFFFFFFFu, r = 0u, lp = 0u, pos = 0u;
                if (lane == 0u && idx < small_end) {
                    step_j = rat_q[idx];
                    if (step_j != 0xFFFFFFFFu) {
                        FbStatic st = rat_static[idx];
                        r = st.r_lp & 0x00FFFFFFu;
                        lp = st.r_lp >> 24;
                        pos = wa_fast_pos
                            ? barrett_mod_u32(j_first * step_j + wa_bias, r, st.recip)
                            : single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
                        if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    }
                }
                step_j = simd_broadcast_first(step_j);
                if (step_j == 0xFFFFFFFFu) continue;
                r   = simd_broadcast_first(r);
                lp  = simd_broadcast_first(lp);
                pos = simd_broadcast_first(pos);
                uint32_t stride32 = r << 5u;
                uint32_t stride128 = stride32 << 2u;
                uint32_t lane_off = lane * r;
                if (SIEVE_ROWS_TG == 1) {
                    uint32_t p = pos + lane_off;
                    while (p + stride128 - stride32 < SEG_W) {
                        uint32_t p1 = p + stride32, p2 = p1 + stride32, p3 = p2 + stride32;
                        atomic_fetch_add_explicit(&sieve_buf[p  >> 2], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p1 >> 2], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p2 >> 2], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p3 >> 2], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += stride128;
                    }
                    for (; p < SEG_W; p += stride32) {
                        atomic_fetch_add_explicit(&sieve_buf[p >> 2], lp << ((p & 3u) * 8u), memory_order_relaxed);
                    }
                } else {
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        uint32_t row_off = r_i * SEG_WORDS;
                        uint32_t p = pos + lane_off;
                        while (p + stride128 - stride32 < SEG_W) {
                            uint32_t p1 = p + stride32, p2 = p1 + stride32, p3 = p2 + stride32;
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                            p += stride128;
                        }
                        for (; p < SEG_W; p += stride32) {
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
            // Warp-Reversed Snake-Folded 4-Lane Sub-Warp (`small_end .. warp_end`): Warp 7 takes heaviest round!
            uint sub_lane = lane & 3u;
            uint sub_root = lane & ~3u;
            uint sub_in_w = lane >> 2u;
            uint n_sub = uint(SIEVE_TG_SIZE) >> 2u;
            uint32_t s_rnd = 0u;
            for (uint base = small_end; base < warp_end; base += n_sub, s_rnd++) {
                uint w_slot = ((s_rnd & 1u) == 0u) ? (n_warps - 1u - warp) : warp;
                uint idx = base + (w_slot << 3u) + sub_in_w;
                uint32_t step_j = 0xFFFFFFFFu, r = 0u, lp = 0u, pos = 0u;
                if (sub_lane == 0u && idx < warp_end) {
                    step_j = rat_q[idx];
                    if (step_j != 0xFFFFFFFFu) {
                        FbStatic st = rat_static[idx];
                        r = st.r_lp & 0x00FFFFFFu;
                        lp = st.r_lp >> 24;
                        pos = wa_fast_pos
                            ? barrett_mod_u32(j_first * step_j + wa_bias, r, st.recip)
                            : single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
                        if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    }
                }
                step_j = simd_shuffle(step_j, sub_root);
                r   = simd_shuffle(r, sub_root);
                lp  = simd_shuffle(lp, sub_root);
                pos = simd_shuffle(pos, sub_root);
                if (step_j == 0xFFFFFFFFu) continue;
                uint32_t stride4 = r << 2u;
                uint32_t stride16 = r << 4u;
                uint32_t lane_off = sub_lane * r;
                if (SIEVE_ROWS_TG == 1) {
                    uint32_t p = pos + lane_off;
                    while (p + stride16 - stride4 < SEG_W) {
                        uint32_t p1 = p + stride4, p2 = p1 + stride4, p3 = p2 + stride4;
                        atomic_fetch_add_explicit(&sieve_buf[p  >> 2], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p1 >> 2], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p2 >> 2], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[p3 >> 2], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += stride16;
                    }
                    for (; p < SEG_W; p += stride4) {
                        atomic_fetch_add_explicit(&sieve_buf[p >> 2], lp << ((p & 3u) * 8u), memory_order_relaxed);
                    }
                } else {
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        uint32_t row_off = r_i * SEG_WORDS;
                        uint32_t p = pos + lane_off;
                        while (p + stride16 - stride4 < SEG_W) {
                            uint32_t p1 = p + stride4, p2 = p1 + stride4, p3 = p2 + stride4;
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                            p += stride16;
                        }
                        for (; p < SEG_W; p += stride4) {
                            atomic_fetch_add_explicit(&sieve_buf[row_off + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
        }

        // Phase B1a (Rational, warp_end <= idx < rat_mid_end): Warp-Rotated Snake-Folded + R230-S2 `b1a_fast_neg`!
        uint32_t rat_mid_end = max(min(params.seg_w_rat_start, rat_sram_end), warp_end);
        bool b1a_fast_pos = (seg_off <= half_u);
        uint32_t b1a_bias = b1a_fast_pos ? (half_u - seg_off) : 0u;
        uint32_t b1a_sub = b1a_fast_pos ? 0u : (seg_off - half_u);
        uint warp_rot = (warp + (n_warps >> 1u)) & (n_warps - 1u);
        uint32_t b_rnd = 0u;
        for (uint base = warp_end; base < rat_mid_end; base += uint(SIEVE_TG_SIZE), b_rnd++) {
            uint w_slot = ((b_rnd & 1u) == 0u) ? warp_rot : (n_warps - 1u - warp_rot);
            uint idx = base + (w_slot << 5u) + lane;
            if (idx >= rat_mid_end) continue;
            uint32_t step_j = rat_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = rat_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            uint32_t lp = st.r_lp >> 24;
            uint32_t pos = b1a_fast_pos
                ? barrett_mod_u32(j_first * step_j + b1a_bias, r, st.recip)
                : ((b1a_sub < r)
                    ? barrett_mod_u32(j_first * step_j + (r - b1a_sub), r, st.recip)
                    : single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip));
            if (SIEVE_ROWS_TG == 1) {
                uint32_t p = pos;
                uint32_t r4 = r << 2u;
                while (p + r4 - r < SEG_W) {
                    uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                    atomic_fetch_add_explicit(&sieve_buf[p  >> 2], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p1 >> 2], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p2 >> 2], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p3 >> 2], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                    p += r4;
                }
                for (; p < SEG_W; p += r) {
                    atomic_fetch_add_explicit(
                        &sieve_buf[p >> 2],
                        lp << ((p & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
            } else {
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                uint32_t r4 = r << 2u;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t row_off = r_i * SEG_WORDS;
                    uint32_t p = pos;
                    while (p + r4 - r < SEG_W) {
                        uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += r4;
                    }
                    for (; p < SEG_W; p += r) {
                        atomic_fetch_add_explicit(
                            &sieve_buf[row_off + (p >> 2)],
                            lp << ((p & 3u) * 8u),
                            memory_order_relaxed
                        );
                    }
                    pos += step_j;
                    if (pos >= r) pos -= r;
                }
            }
        }
        // Phase B1b (Rational, r >= SEG_W):
        // Pure-SRAM (`!USE_BUCKETS`) hoists segment mode outside the loop + 4x lockstep prefetch!
        // `USE_BUCKETS` keeps lean 1x single-Barrett so Phase B2 stays below Apple7's reg cliff!
        {
            bool b1b_fast_pos = (seg_off <= half_u);
            bool b1b_fast_neg = (!b1b_fast_pos) && ((seg_off - half_u) <= SEG_W);
            uint32_t b1b_bias = b1b_fast_pos ? (half_u - seg_off) : 0u;
            uint32_t b1b_sub = b1b_fast_neg ? (seg_off - half_u) : 0u;
            if (!USE_BUCKETS || !HAS_ALG) {
                if (b1b_fast_pos) {
                    b1b_sram_loop_2x<0, ROW_STEP>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else if (b1b_fast_neg) {
                    b1b_sram_loop_2x<1, ROW_STEP>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else {
                    b1b_sram_loop_2x<2, ROW_STEP>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                }
            } else if (b1b_fast_pos) {
                // Round 31: Hoisted `b1b_fast_pos` (100% of segments at SEG_W=16384!) avoids
                // `single_barrett_sub_mod` subtraction/branch on every `G_SRAM` prime!
                for (uint idx = rat_mid_end + tid; idx < rat_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = rat_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = rat_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(j_first * step_j + b1b_bias, r, st.recip);
                    if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            } else {
                for (uint idx = rat_mid_end + tid; idx < rat_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = rat_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = rat_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
                    if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
        }

        // Phase B2 (Rational SLC-Locked 16-bit FK-Bucket Replay): Band-Major 4-Band L2-Lossless OR 1-Band!
        if (USE_BUCKETS && params.bucket_cap > 0u) {
            uint32_t sides = params.bucket_num_sides & 0xFFu;
            uint32_t num_bands = ((params.bucket_lp_base >> 20) & 0xFu) + 1u;
            uint32_t lp_min = params.bucket_lp_base & 0xFFFFu;
            uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
            uint32_t lp_step = (lp_shift == 3u) ? 3u : (1u << lp_shift);
            if (num_bands > 1u && sides == 1u) {
                uint32_t band_step = (params.bucket_lp_base >> 24) & 0xFu;
                uint32_t q_slab = params.bucket_num_sides >> 8;
                uint32_t band_stride = q_slab * params.max_j * params.num_segs;
                uint32_t b_stride = params.num_segs * ROW_STEP;
                uint32_t b_base = (q_local * params.max_j + j_base_zero) * params.num_segs + seg;
                for (uint band = 0u; band < num_bands; band++) {
                    uint32_t lp_base = lp_min + band * band_step;
                    uint32_t b_id = band * band_stride + b_base;
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                        device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                        replay_bucket_hits_u16(b_ptr, cnt, params.bucket_cap, r_i * SEG_WORDS, lp_base, lp_step, tid, sieve_buf);
                        b_id += b_stride;
                    }
                }
            } else {
                uint32_t b_stride = params.num_segs * sides * ROW_STEP;
                uint32_t b_id = ((q_local * b_j_stride + (j_base_zero - j_chunk_base)) * params.num_segs + seg) * sides;
                uint32_t lp_base = lp_min;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                    device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                    replay_bucket_hits_u16(b_ptr, cnt, params.bucket_cap, r_i * SEG_WORDS, lp_base, lp_step, tid, sieve_buf);
                    b_id += b_stride;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C1: Branchless 4-byte SWAR threshold pack into register bitmasks `rmask[SIEVE_ROWS_TG]`!
        uint32_t rmask[SIEVE_ROWS_TG];
        #if SIEVE_SLICE_64
        uint32_t rmask_hi[SIEVE_ROWS_TG];
        #endif
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            uint32_t mask = 0u;
            #if SIEVE_SLICE_64
            uint32_t mask_hi = 0u;
            #endif
            if (r_i < n_rows) {
                uint sub = (tid * 16u) / uint(SIEVE_TG_SIZE);
                uint th_idx = ((q_idx * params.max_j + (j_base_zero + r_i * ROW_STEP)) * params.num_segs + seg) * 16u + sub;
                uint32_t r_th = uint32_t(thresholds[th_idx].x);
                if (r_th == 0u) {
                    mask = (SIEVE_SLICE_B >= 32u) ? 0xFFFFFFFFu : ((1u << (SIEVE_SLICE_B & 31u)) - 1u);
                    #if SIEVE_SLICE_64
                    mask_hi = 0xFFFFFFFFu;
                    #endif
                } else {
                    uint32_t row_off = r_i * SEG_WORDS + word_base;
                    if (r_th <= 128u) {
                        uint32_t c_add = (128u - r_th) * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                            uint32_t rword = atomic_load_explicit(&sieve_buf[row_off + w], memory_order_relaxed);
                            uint32_t hit4 = (rword | ((rword & 0x7F7F7F7Fu) + c_add)) & 0x80808080u;
                            uint32_t nib = ((hit4 >> 7) * 0x01020408u) >> 24;
                            #if SIEVE_SLICE_64
                            if (w < 8u) mask |= (nib << (w * 4u));
                            else mask_hi |= (nib << ((w - 8u) * 4u));
                            #else
                            mask |= (nib << (w * 4u));
                            #endif
                        }
                    } else {
                        uint32_t c_add = (256u - r_th) * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                            uint32_t rword = atomic_load_explicit(&sieve_buf[row_off + w], memory_order_relaxed);
                            uint32_t hit4 = (rword & ((rword & 0x7F7F7F7Fu) + c_add)) & 0x80808080u;
                            uint32_t nib = ((hit4 >> 7) * 0x01020408u) >> 24;
                            #if SIEVE_SLICE_64
                            if (w < 8u) mask |= (nib << (w * 4u));
                            else mask_hi |= (nib << ((w - 8u) * 4u));
                            #else
                            mask |= (nib << (w * 4u));
                            #endif
                        }
                    }
                }
            }
            rmask[r_i] = mask;
            #if SIEVE_SLICE_64
            rmask_hi[r_i] = mask_hi;
            #endif
        }
        // Single-Side G-Only Fast Path (S1-Bern2St + Round 75 `HAS_ALG=false` specialized kernel!):
        // When `!HAS_ALG || params.n_alg == 0`, skip Pass 2 & its pre-Pass-2 barrier completely!
        int32_t seg_start = -params.half_i + int32_t(seg * SEG_W);
        if (!HAS_ALG || params.n_alg == 0u) {
            uint32_t vmask[SIEVE_ROWS_TG];
            #if SIEVE_SLICE_64
            uint32_t vmask_hi[SIEVE_ROWS_TG];
            #endif
            uint32_t my_cnt = 0u;
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                uint32_t m = rmask[r_i];
                uint32_t vm = 0u;
                uint32_t j = j_base_zero + r_i * ROW_STEP + 1u;
                while (m != 0u) {
                    uint32_t bit = ctz(m);
                    m &= (m - 1u);
                    int32_t i_val = seg_start + int32_t(slice_start + bit);
                    uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                    if (gcd_u32(i_abs, j) == 1u) {
                        vm |= (1u << bit);
                        my_cnt++;
                    }
                }
                vmask[r_i] = vm;
                #if SIEVE_SLICE_64
                uint32_t mh = rmask_hi[r_i];
                uint32_t vmh = 0u;
                while (mh != 0u) {
                    uint32_t bit = ctz(mh);
                    mh &= (mh - 1u);
                    int32_t i_val = seg_start + int32_t(slice_start + 32u + bit);
                    uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                    if (gcd_u32(i_abs, j) == 1u) {
                        vmh |= (1u << bit);
                        my_cnt++;
                    }
                }
                vmask_hi[r_i] = vmh;
                #endif
            }
            uint32_t base = warp_atomic_alloc(cand_count, my_cnt);
            if (my_cnt != 0u) {
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t vm = vmask[r_i];
                    uint32_t j = j_base_zero + r_i * ROW_STEP + 1u;
                    while (vm != 0u) {
                        uint32_t bit = ctz(vm);
                        vm &= (vm - 1u);
                        if (base < params.max_cands) {
                            int32_t i_val = seg_start + int32_t(slice_start + bit);
                            uint32_t gword = atomic_load_explicit(&sieve_buf[r_i * SEG_WORDS + word_base + (bit >> 2)], memory_order_relaxed);
                            uint32_t acc_g = (gword >> ((bit & 3u) * 8u)) & 0xFFu;
                            cand_out[base] = GpuCand{ q_idx, i_val, j, acc_g };
                        }
                        base++;
                    }
                    #if SIEVE_SLICE_64
                    uint32_t vmh = vmask_hi[r_i];
                    while (vmh != 0u) {
                        uint32_t bit = ctz(vmh);
                        vmh &= (vmh - 1u);
                        if (base < params.max_cands) {
                            int32_t i_val = seg_start + int32_t(slice_start + 32u + bit);
                            uint32_t b2 = 32u + bit;
                            uint32_t gword = atomic_load_explicit(&sieve_buf[r_i * SEG_WORDS + word_base + (b2 >> 2)], memory_order_relaxed);
                            uint32_t acc_g = (gword >> ((b2 & 3u) * 8u)) & 0xFFu;
                            cand_out[base] = GpuCand{ q_idx, i_val, j, acc_g };
                        }
                        base++;
                    }
                    #endif
                }
            }
            // Round 82 Track A1c: No barrier needed before next seg — Phase C1 & next Phase A only access tid's own disjoint words!
            continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Round 20B + Round 69 Track A2: Active-Row-Mask `row_g_mask` & Single-Active-Row `r_only` Pass-2 (`F` SRAM)!
        // Skips Pass 2 completely when `row_g_mask == 0`, and sieves ONLY the 1 active row `r_only` (`~85%` of active odd segs!)
        uint32_t row_g_mask = (1u << n_rows) - 1u;
        if (USE_BUCKETS && (params.bucket_num_sides & 0xFFu) == 1u) {
            if (tid == 0u) atomic_store_explicit(&sieve_buf[0], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t w_rm = 0u;
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                uint32_t m_r = rmask[r_i];
                #if SIEVE_SLICE_64
                m_r |= rmask_hi[r_i];
                #endif
                if (simd_any(m_r != 0u)) {
                    w_rm |= (1u << r_i);
                }
            }
            if (w_rm != 0u && ((tid & 31u) == 0u)) {
                atomic_fetch_or_explicit(&sieve_buf[0], w_rm, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            row_g_mask = atomic_load_explicit(&sieve_buf[0], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_g_mask == 0u) {
                continue;
            }
        }

        // =================================================================
        // PASS 2: ALGEBRAIC SIDE (reusing the EXACT same 32 KB SRAM buffer!)
        // =================================================================
        if (USE_BUCKETS && (params.bucket_num_sides & 0xFFu) == 1u && ((row_g_mask & (row_g_mask - 1u)) == 0u)) {
            uint r_only = ctz(row_g_mask);
            uint32_t j_only = j_first + r_only * ROW_STEP;
            uint32_t row_off_only = r_only * SEG_WORDS;
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[0][w] = 0u;
            for (uint idx = 0u; idx < params.small_alg_end; idx++) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                uint32_t lp = st.r_lp >> 24;
                if (r == 2u) {
                    if (step_j == 0xFFFFFFFEu) continue;
                    if (step_j == 0xFFFFFFFDu) {
                        uint32_t addw = lp * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[0][w] += addw;
                        continue;
                    }
                    uint32_t loc = (j_only * step_j + half_u - slice_abs) & 1u;
                    uint32_t addw = (loc == 0u) ? (lp * 0x00010001u) : (lp * 0x01000100u);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[0][w] += addw;
                    continue;
                }
                if (r == 3u) {
                    uint32_t loc = single_barrett_sub_mod(j_only * step_j + half_u, slice_abs, 3u, st.recip);
                    uint32_t m0 = lp * 0x01000001u;
                    uint32_t m1 = lp * 0x00010000u;
                    uint32_t m2 = lp * 0x00000100u;
                    uint32_t a0 = (loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1);
                    uint32_t a1 = (loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2);
                    uint32_t a2 = (loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        rw[0][w] += (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                    }
                    continue;
                }
                if (r == 4u) {
                    uint32_t loc = (j_only * step_j + half_u - slice_abs) & 3u;
                    uint32_t addw = lp << (loc * 8u);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[0][w] += addw;
                    continue;
                }
                if (r == 8u) {
                    uint32_t loc = (j_only * step_j + half_u - slice_abs) & 7u;
                    uint32_t addw = lp << ((loc & 3u) * 8u);
                    uint32_t off = loc >> 2;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w += 2u) rw[0][off + w] += addw;
                    continue;
                }
                uint32_t loc = single_barrett_sub_mod(j_only * step_j + half_u, slice_abs, r, st.recip);
                for (uint32_t p = loc; p < SIEVE_SLICE_B; p += r) {
                    rw[0][p >> 2] += lp << ((p & 3u) * 8u);
                }
            }
            for (uint idx = params.small_alg_end; idx < params.med_alg_end; idx++) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                uint32_t lp = st.r_lp >> 24;
                uint32_t loc = a2_fast
                    ? barrett_mod_u32(j_only * step_j + a2_bias, r, st.recip)
                    : single_barrett_sub_mod(j_only * step_j + half_u, slice_abs, r, st.recip);
                if (loc < SIEVE_SLICE_B) {
                    rw[0][loc >> 2] += lp << ((loc & 3u) * 8u);
                }
            }
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off_only + word_base + w], rw[0][w], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint32_t alg_mid_end = max(min(params.seg_w_alg_start, alg_sram_end), params.med_alg_end);
            for (uint idx = params.med_alg_end + tid; idx < alg_mid_end; idx += uint(SIEVE_TG_SIZE)) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                uint32_t lp = st.r_lp >> 24;
                uint32_t pos = single_barrett_sub_mod(j_only * step_j + half_u, seg_off, r, st.recip);
                for (uint32_t p = pos; p < SEG_W; p += r) {
                    atomic_fetch_add_explicit(&sieve_buf[row_off_only + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                }
            }
            bool b1b_fast_pos = (seg_off <= half_u);
            uint32_t b1b_bias = b1b_fast_pos ? (half_u - seg_off) : 0u;
            if (b1b_fast_pos) {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(j_only * step_j + b1b_bias, r, st.recip);
                    if (pos < SEG_W) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off_only + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
                    }
                }
            } else {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(j_only * step_j + half_u, seg_off, r, st.recip);
                    if (pos < SEG_W) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off_only + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] = 0u;
        }
        for (uint idx = 0u; idx < params.small_alg_end; idx++) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            uint32_t lp = st.r_lp >> 24;
            if (r == 2u) {
                if (step_j == 0xFFFFFFFEu) continue;
                if (step_j == 0xFFFFFFFDu) {
                    uint32_t addw = lp * 0x01010101u;
                    #pragma unroll
                    for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                        #pragma unroll
                        for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] += addw;
                    }
                    continue;
                }
                uint32_t loc = (j_first * step_j + half_u - slice_abs) & 1u;
                uint32_t w0 = lp * 0x00010001u;
                uint32_t w1 = lp * 0x01000100u;
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t addw = (loc == 0u) ? w0 : w1;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] += addw;
                    if (ROW_STEP == 1u) loc ^= step_j;
                }
                continue;
            }
            if (r == 3u) {
                uint32_t loc = single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, 3u, st.recip);
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= 3u) step_j -= 3u; }
                uint32_t m0 = lp * 0x01000001u; // bytes 0, 3
                uint32_t m1 = lp * 0x00010000u; // byte 2
                uint32_t m2 = lp * 0x00000100u; // byte 1
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t a0 = (loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1);
                    uint32_t a1 = (loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2);
                    uint32_t a2 = (loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        uint32_t wm = (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                        rw[r_i][w] += wm;
                    }
                    if (SIEVE_ROWS_TG > 1) {
                        loc += step_j;
                        if (loc >= 3u) loc -= 3u;
                    }
                }
                continue;
            }
            if (r == 4u) {
                uint32_t loc = (j_first * step_j + half_u - slice_abs) & 3u;
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t addw = lp << (loc * 8u);
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) rw[r_i][w] += addw;
                    loc = (loc + step_j * ROW_STEP) & 3u;
                }
                continue;
            }
            if (!USE_BUCKETS && r == 5u) {
                uint32_t loc = single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, 5u, st.recip);
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= 5u) step_j -= 5u; }
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                        uint32_t k = loc + (w % 5u);
                        if (k >= 5u) k -= 5u;
                        if (k < 4u) rw[r_i][w] += (lp << (k * 8u));
                    }
                    if (SIEVE_ROWS_TG > 1) {
                        loc += step_j;
                        if (loc >= 5u) loc -= 5u;
                    }
                }
                continue;
            }
            if (r == 8u) {
                uint32_t loc = (j_first * step_j + half_u - slice_abs) & 7u;
                #pragma unroll
                for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                    uint32_t addw = lp << ((loc & 3u) * 8u);
                    uint32_t off = loc >> 2;
                    #pragma unroll
                    for (uint w = 0u; w < SIEVE_SLICE_W; w += 2u) {
                        rw[r_i][off + w] += addw;
                    }
                    loc = (loc + step_j * ROW_STEP) & 7u;
                }
                continue;
            }
            uint32_t loc = single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, r, st.recip);
            if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                for (uint32_t p = loc; p < SIEVE_SLICE_B; p += r) {
                    rw[r_i][p >> 2] += lp << ((p & 3u) * 8u);
                }
                if (SIEVE_ROWS_TG > 1) {
                    loc += step_j;
                    if (loc >= r) loc -= r;
                }
            }
        }
        // Phase A2 (Algebraic): lean 1x lock-free 1-hit register sieve (stays strictly below Apple7 reg cliff!)
        for (uint idx = params.small_alg_end; idx < params.med_alg_end; idx++) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            uint32_t lp = st.r_lp >> 24;
            uint32_t loc = a2_fast
                ? barrett_mod_u32(j_first * step_j + a2_bias, r, st.recip)
                : single_barrett_sub_mod(j_first * step_j + half_u, slice_abs, r, st.recip);
            if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                if (loc < SIEVE_SLICE_B) {
                    rw[r_i][loc >> 2] += lp << ((loc & 3u) * 8u);
                }
                if (SIEVE_ROWS_TG > 1) {
                    loc += step_j;
                    if (loc >= r) loc -= r;
                }
            }
        }
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            uint32_t row_off = r_i * SEG_WORDS + word_base;
            #pragma unroll
            for (uint w = 0u; w < SIEVE_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off + w], rw[r_i][w], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B1a (Algebraic, cutoff < r < SEG_W): general multi-hit loop
        uint32_t alg_mid_end = max(min(params.seg_w_alg_start, alg_sram_end), params.med_alg_end);
        for (uint idx = params.med_alg_end + tid; idx < alg_mid_end; idx += uint(SIEVE_TG_SIZE)) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            uint32_t lp = st.r_lp >> 24;
            uint32_t pos = single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
            if (SIEVE_ROWS_TG == 1) {
                uint32_t p = pos;
                uint32_t r4 = r << 2u;
                while (p + r4 - r < SEG_W) {
                    uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                    atomic_fetch_add_explicit(&sieve_buf[p  >> 2], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p1 >> 2], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p2 >> 2], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[p3 >> 2], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                    p += r4;
                }
                for (; p < SEG_W; p += r) {
                    atomic_fetch_add_explicit(
                        &sieve_buf[p >> 2],
                        lp << ((p & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
            } else {
                if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                uint32_t r4 = r << 2u;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t row_off = r_i * SEG_WORDS;
                    uint32_t p = pos;
                    while (p + r4 - r < SEG_W) {
                        uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += r4;
                    }
                    for (; p < SEG_W; p += r) {
                        atomic_fetch_add_explicit(
                            &sieve_buf[row_off + (p >> 2)],
                            lp << ((p & 3u) * 8u),
                            memory_order_relaxed
                        );
                    }
                    pos += step_j;
                    if (pos >= r) pos -= r;
                }
            }
        }
        // Phase B1b (Algebraic, r >= SEG_W): hoisted mode + 4x lockstep prefetch for Pure SRAM, lean 1x for FK-Bucket!
        {
            bool b1b_fast_pos = (seg_off <= half_u);
            bool b1b_fast_neg = (!b1b_fast_pos) && ((seg_off - half_u) <= SEG_W);
            uint32_t b1b_bias = b1b_fast_pos ? (half_u - seg_off) : 0u;
            uint32_t b1b_sub = b1b_fast_neg ? (seg_off - half_u) : 0u;
            if (!USE_BUCKETS) {
                if (b1b_fast_pos) {
                    b1b_sram_loop_2x<0, ROW_STEP>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else if (b1b_fast_neg) {
                    b1b_sram_loop_2x<1, ROW_STEP>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else {
                    b1b_sram_loop_2x<2, ROW_STEP>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, j_first, half_u, seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                }
            } else if (b1b_fast_pos) {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(j_first * step_j + b1b_bias, r, st.recip);
                    if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            } else {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(j_first * step_j + half_u, seg_off, r, st.recip);
                    if (ROW_STEP == 2u) { step_j += step_j; if (step_j >= r) step_j -= r; }
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
        }

        // Phase B2 (Algebraic SLC-Locked 16-bit FK-Bucket Replay): 32-bit paired 2x load (0 extra regs, 2x fewer loads!)
        if (USE_BUCKETS && params.bucket_cap > 0u && (params.bucket_num_sides & 0xFFu) >= 2u) {
            uint32_t sides = params.bucket_num_sides & 0xFFu;
            uint32_t b_stride = params.num_segs * sides * ROW_STEP;
            uint32_t b_id = ((q_local * b_j_stride + (j_base_zero - j_chunk_base)) * params.num_segs + seg) * sides + 1u;
            uint32_t lp_base = params.bucket_lp_base & 0xFFFFu;
            uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
            uint32_t lp_step = (lp_shift == 3u) ? 3u : (1u << lp_shift);
            for (uint r_i = 0u; r_i < n_rows; r_i++) {
                uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                device const uint32_t *b_ptr2 = (device const uint32_t *)b_ptr;
                uint32_t row_off = r_i * SEG_WORDS;
                uint32_t pairs = cnt >> 1;
                for (uint idx = tid; idx < pairs; idx += uint(SIEVE_TG_SIZE)) {
                    uint32_t pair = b_ptr2[idx];
                    uint32_t h0 = pair & 0xFFFFu;
                    uint32_t pos0 = h0 & SEG_MASK;
                    uint32_t lp0 = lp_base + (h0 >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(
                        &sieve_buf[row_off + (pos0 >> 2)],
                        lp0 << ((pos0 & 3u) * 8u),
                        memory_order_relaxed
                    );
                    uint32_t h1 = pair >> 16;
                    uint32_t pos1 = h1 & SEG_MASK;
                    uint32_t lp1 = lp_base + (h1 >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(
                        &sieve_buf[row_off + (pos1 >> 2)],
                        lp1 << ((pos1 & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
                if ((cnt & 1u) != 0u && tid == 0u) {
                    uint32_t h = uint32_t(b_ptr[cnt - 1u]);
                    uint32_t pos = h & SEG_MASK;
                    uint32_t lp = lp_base + (h >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(
                        &sieve_buf[row_off + (pos >> 2)],
                        lp << ((pos & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
                b_id += b_stride;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase C2: Sparse hardware `ctz(rmask)` algebraic threshold + gcd(|i|, j) == 1 + warp-aggregated emit!
        uint32_t vmask[SIEVE_ROWS_TG];
        #if SIEVE_SLICE_64
        uint32_t vmask_hi[SIEVE_ROWS_TG];
        #endif
        uint32_t my_cnt = 0u;
        #pragma unroll
        for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
            uint32_t m = rmask[r_i];
            uint32_t vm = 0u;
            #if SIEVE_SLICE_64
            uint32_t mh = rmask_hi[r_i];
            uint32_t vmh = 0u;
            #endif
            #if SIEVE_SLICE_64
            if ((m | mh) != 0u) {
            #else
            if (m != 0u) {
            #endif
                uint32_t j_zero = j_base_zero + r_i * ROW_STEP;
                uint32_t j = j_zero + 1u;
                uint sub = (tid * 16u) / uint(SIEVE_TG_SIZE);
                uint th_idx = ((q_idx * params.max_j + j_zero) * params.num_segs + seg) * 16u + sub;
                uint32_t a_th = uint32_t(thresholds[th_idx].y);
                uint32_t row_off = r_i * SEG_WORDS + word_base;
                while (m != 0u) {
                    uint32_t bit = ctz(m);
                    m &= (m - 1u);
                    uint32_t aword = atomic_load_explicit(&sieve_buf[row_off + (bit >> 2)], memory_order_relaxed);
                    uint32_t ab = (aword >> ((bit & 3u) * 8u)) & 0xFFu;
                    if (ab >= a_th) {
                        int32_t i_val = seg_start + int32_t(slice_start + bit);
                        uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                        if (gcd_u32(i_abs, j) == 1u) {
                            vm |= (1u << bit);
                            my_cnt++;
                        }
                    }
                }
                #if SIEVE_SLICE_64
                while (mh != 0u) {
                    uint32_t bit = ctz(mh);
                    mh &= (mh - 1u);
                    uint32_t off_b = 32u + bit;
                    uint32_t aword = atomic_load_explicit(&sieve_buf[row_off + (off_b >> 2)], memory_order_relaxed);
                    uint32_t ab = (aword >> ((off_b & 3u) * 8u)) & 0xFFu;
                    if (ab >= a_th) {
                        int32_t i_val = seg_start + int32_t(slice_start + off_b);
                        uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                        if (gcd_u32(i_abs, j) == 1u) {
                            vmh |= (1u << bit);
                            my_cnt++;
                        }
                    }
                }
                #endif
            }
            vmask[r_i] = vm;
            #if SIEVE_SLICE_64
            vmask_hi[r_i] = vmh;
            #endif
        }
        uint32_t base = warp_atomic_alloc(cand_count, my_cnt);
        if (my_cnt != 0u) {
            #pragma unroll
            for (uint r_i = 0u; r_i < SIEVE_ROWS_TG; r_i++) {
                uint32_t vm = vmask[r_i];
                uint32_t j = j_base_zero + r_i * ROW_STEP + 1u;
                while (vm != 0u) {
                    uint32_t bit = ctz(vm);
                    vm &= (vm - 1u);
                    if (base < params.max_cands) {
                        int32_t i_val = seg_start + int32_t(slice_start + bit);
                        cand_out[base] = GpuCand{ q_idx, i_val, j, 0u };
                    }
                    base++;
                }
                #if SIEVE_SLICE_64
                uint32_t vmh = vmask_hi[r_i];
                while (vmh != 0u) {
                    uint32_t bit = ctz(vmh);
                    vmh &= (vmh - 1u);
                    if (base < params.max_cands) {
                        int32_t i_val = seg_start + int32_t(slice_start + 32u + bit);
                        cand_out[base] = GpuCand{ q_idx, i_val, j, 0u };
                    }
                    base++;
                }
                #endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if SIEVE_SEG_W <= 16384 && ((SIEVE_SEG_W / EVEN_TG_SIZE) >= 8)
// Track #4: Even-j Odd-i Half-Row Packed On-Chip SRAM Lattice Sieve (`gcd(i, j) = 1` mod-2 elimination!)
// Packs ONLY odd `i = seg_start + 2*k + 1` across `EVEN_ROWS_TG = 2 * SIEVE_ROWS_TG` even rows
// (`j = 2, 4, 6, ...`) in the EXACT same 32 KB TG SRAM & EXACT same 16 `rw` registers!
// Skips ALL even primes/prime-powers (`r = 2, 4, 8, ...`), cuts even-row work 2x, and cuts total TGs -25%!
template<bool USE_BUCKETS, bool HAS_ALG = true>
inline void lattice_sieve_rows_even_impl(
    constant SieveBatchParams &params,
    device const uint32_t *rat_roots,
    device const uint32_t *alg_roots,
    device const FbStatic *rat_static,
    device const FbStatic *alg_static,
    device const uchar2 *thresholds,
    device atomic_uint *cand_count,
    device GpuCand *cand_out,
    device const uint32_t *bucket_counts,
    device const uint16_t *bucket_data,
    uint32_t q_off,
    threadgroup atomic_uint *sieve_buf,
    uint2 tg_pos,
    uint tid
) {
    bool tgrid = (q_off & 0x80000000u) != 0u;
    uint q_local = tgrid ? tg_pos.y : tg_pos.x;
    uint q_base = q_off & 0x7FFFu;
    uint j_chunk_base = ((q_off >> 15u) & 0x7FFFu) << 4u;
    uint q_idx = USE_BUCKETS ? (q_base + q_local) : q_local;
    uint32_t num_bands_hdr = ((params.bucket_lp_base >> 20) & 0xFu) + 1u;
    uint32_t b_j_stride = (USE_BUCKETS && num_bands_hdr == 1u && (params.bucket_num_sides >> 8) > 0u)
        ? (params.bucket_num_sides >> 8)
        : params.max_j;
    uint32_t j_lim_eff = min(params.max_j, j_chunk_base + b_j_stride);
    uint j_blk = tgrid ? tg_pos.x : tg_pos.y;
    uint j_base_zero = j_chunk_base + j_blk * (2u * uint(EVEN_ROWS_TG)) + 1u;
    if (q_idx >= params.num_q || j_base_zero >= j_lim_eff) return;
    uint32_t j_first = j_base_zero + 1u; // even: 2, 10, 18, ...
    uint32_t m_first = j_first >> 1;     // 1, 5, 9, ...
    uint n_rows = min(uint(EVEN_ROWS_TG), ((j_lim_eff - j_first) >> 1) + 1u);

    // Round 12 Breakthrough #1: Per-special-q adaptive J_q fast-exit (`thresholds[...].x == 255u` sentinel)
    uint32_t th_row_stride = params.num_segs * 16u;
    uint active_rows = 0u;
    for (uint r_i = 0u; r_i < n_rows; r_i++) {
        uint32_t j0_r = j_base_zero + r_i * 2u;
        uint32_t t_idx = (q_idx * params.max_j + j0_r) * th_row_stride;
        if (thresholds[t_idx].x == 255u) break;
        active_rows++;
    }
    if (active_rows == 0u) return;
    n_rows = active_rows;

    device const uint32_t *rat_q = rat_roots + q_idx * params.n_rat;
    device const uint32_t *alg_q = alg_roots + q_idx * params.n_alg;

    uint32_t k_slice_start = tid * EVEN_SLICE_B;
    uint32_t word_base = tid * EVEN_SLICE_W;
    uint32_t half_k = uint32_t(params.half_i) >> 1;
    uint32_t rat_sram_end = params.bucket_rat_start;
    uint32_t alg_sram_end = params.bucket_alg_start;

    for (uint seg = 0u; seg < params.num_segs; seg++) {
        uint32_t k_seg_off = seg * HALF_SEG_W;
        uint32_t k_slice_abs = k_seg_off + k_slice_start;

        // PASS 1: RATIONAL SIDE (EVEN_ROWS_TG even rows, packed odd-i width HALF_SEG_W!)
        // Round 163-E: Single-Row `rw[EVEN_SLICE_W]` (8 regs instead of 16!) scoped per row `r_i`:
        // Halves peak register pressure -> restores full `even_gonly = 1024` (4 TG/core)!
        bool a2_fast = (k_slice_abs <= half_k);
        uint32_t a2_bias = a2_fast ? (half_k - k_slice_abs) : 0u;
        uint32_t small_end = params.small_rat_end & 0xFFFFu;
        uint32_t reg_tag = params.small_rat_end >> 16u;
        uint32_t reg_end = (reg_tag != 0u) ? min(reg_tag - 1u, small_end) : small_end;
        for (uint r_i = 0u; r_i < n_rows; r_i++) {
            uint32_t rw[EVEN_SLICE_W];
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[w] = 0u;
            uint32_t m_cur = m_first + r_i;
            for (uint idx_a = 0u; idx_a < reg_end; idx_a++) {
                uint32_t step_j = rat_q[idx_a];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = rat_static[idx_a];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                uint32_t lp = st.r_lp >> 24;
                if (r == 2u) {
                    // Round 217-Lite: `cu == 0 mod 2` (`2 | j`) hits ALL odd `i` on every even `j` row in registers (0 atomics!)
                    if (step_j == 0xFFFFFFFCu) {
                        uint32_t addw = lp * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[w] += addw;
                    }
                    continue;
                }
                if ((r & 1u) == 0u) continue;
                if (r == 3u) {
                    bool is_cu0 = (step_j == 0xFFFFFFFCu);
                    uint32_t loc = is_cu0
                        ? (m_cur % 3u)
                        : (a2_fast
                            ? barrett_mod_u32(m_cur * step_j + a2_bias + 1u, 3u, st.recip)
                            : single_barrett_sub_mod(m_cur * step_j + half_k + 1u, k_slice_abs, 3u, st.recip));
                    uint32_t m0 = lp * 0x01000001u;
                    uint32_t m1 = lp * 0x00010000u;
                    uint32_t m2 = lp * 0x00000100u;
                    uint32_t a0 = is_cu0 ? ((loc == 0u) ? (m0 | m1 | m2) : 0u) : ((loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1));
                    uint32_t a1 = is_cu0 ? a0 : ((loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2));
                    uint32_t a2 = is_cu0 ? a0 : ((loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0));
                    #pragma unroll
                    for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                        rw[w] += (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                    }
                    continue;
                }
                uint32_t r_half = r >> 1;
                uint32_t loc = a2_fast
                    ? barrett_mod_u32(m_cur * step_j + a2_bias + r_half, r, st.recip)
                    : single_barrett_sub_mod(m_cur * step_j + half_k + r_half, k_slice_abs, r, st.recip);
                uint32_t rm4 = r - 4u;
                uint32_t k = loc;
                #pragma unroll
                for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                    if (k < 4u) rw[w] += (lp << (k * 8u));
                    k = (k < 4u) ? (k + rm4) : (k - 4u);
                }
            }
            uint32_t row_off = r_i * HALF_SEG_WORDS + word_base;
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off + w], rw[w], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Round 163-D: Snake-Folded 32-Lane Warp (`reg_end .. small_end`) + Warp-Reversed 4-Lane Sub-Warp (`small_end .. warp_end`)!
        uint32_t warp_end = max(small_end, params.med_rat_end);
        uint warp = tid >> 5u;
        uint lane = tid & 31u;
        uint n_warps = uint(EVEN_TG_SIZE) >> 5u;
        {
            bool wa_fast_pos = (k_seg_off <= half_k);
            uint32_t wa_bias = wa_fast_pos ? (half_k - k_seg_off) : 0u;
            uint32_t w_rnd = 0u;
            for (uint base = reg_end; base < small_end; base += n_warps, w_rnd++) {
                uint w_slot = ((w_rnd & 1u) == 0u) ? warp : (n_warps - 1u - warp);
                uint idx = base + w_slot;
                uint32_t step_j = 0xFFFFFFFFu, r = 0u, lp = 0u, pos = 0u;
                if (lane == 0u && idx < small_end) {
                    step_j = rat_q[idx];
                    if (step_j != 0xFFFFFFFFu) {
                        FbStatic st = rat_static[idx];
                        r = st.r_lp & 0x00FFFFFFu;
                        if ((r & 1u) == 0u) {
                            step_j = 0xFFFFFFFFu;
                        } else {
                            lp = st.r_lp >> 24;
                            uint32_t r_half = r >> 1;
                            pos = wa_fast_pos
                                ? barrett_mod_u32(m_first * step_j + wa_bias + r_half, r, st.recip)
                                : single_barrett_sub_mod(m_first * step_j + half_k + r_half, k_seg_off, r, st.recip);
                        }
                    }
                }
                step_j = simd_broadcast_first(step_j);
                if (step_j == 0xFFFFFFFFu) continue;
                r   = simd_broadcast_first(r);
                lp  = simd_broadcast_first(lp);
                pos = simd_broadcast_first(pos);
                uint32_t stride32 = r << 5u;
                uint32_t stride128 = stride32 << 2u;
                uint32_t lane_off = lane * r;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t row_off = r_i * HALF_SEG_WORDS;
                    uint32_t p = pos + lane_off;
                    while (p + stride128 - stride32 < HALF_SEG_W) {
                        uint32_t p1 = p + stride32, p2 = p1 + stride32, p3 = p2 + stride32;
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += stride128;
                    }
                    for (; p < HALF_SEG_W; p += stride32) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                    }
                    pos += step_j;
                    if (pos >= r) pos -= r;
                }
            }
            uint sub_lane = lane & 3u;
            uint sub_root = lane & ~3u;
            uint sub_in_w = lane >> 2u;
            uint n_sub = uint(EVEN_TG_SIZE) >> 2u;
            uint32_t s_rnd = 0u;
            for (uint base = small_end; base < warp_end; base += n_sub, s_rnd++) {
                uint w_slot = ((s_rnd & 1u) == 0u) ? (n_warps - 1u - warp) : warp;
                uint idx = base + (w_slot << 3u) + sub_in_w;
                uint32_t step_j = 0xFFFFFFFFu, r = 0u, lp = 0u, pos = 0u;
                if (sub_lane == 0u && idx < warp_end) {
                    step_j = rat_q[idx];
                    if (step_j != 0xFFFFFFFFu) {
                        FbStatic st = rat_static[idx];
                        r = st.r_lp & 0x00FFFFFFu;
                        if ((r & 1u) == 0u) {
                            step_j = 0xFFFFFFFFu;
                        } else {
                            lp = st.r_lp >> 24;
                            uint32_t r_half = r >> 1;
                            pos = wa_fast_pos
                                ? barrett_mod_u32(m_first * step_j + wa_bias + r_half, r, st.recip)
                                : single_barrett_sub_mod(m_first * step_j + half_k + r_half, k_seg_off, r, st.recip);
                        }
                    }
                }
                step_j = simd_shuffle(step_j, sub_root);
                r   = simd_shuffle(r, sub_root);
                lp  = simd_shuffle(lp, sub_root);
                pos = simd_shuffle(pos, sub_root);
                if (step_j == 0xFFFFFFFFu) continue;
                uint32_t stride4 = r << 2u;
                uint32_t stride16 = r << 4u;
                uint32_t lane_off = sub_lane * r;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t row_off = r_i * HALF_SEG_WORDS;
                    uint32_t p = pos + lane_off;
                    while (p + stride16 - stride4 < HALF_SEG_W) {
                        uint32_t p1 = p + stride4, p2 = p1 + stride4, p3 = p2 + stride4;
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                        p += stride16;
                    }
                    for (; p < HALF_SEG_W; p += stride4) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                    }
                    pos += step_j;
                    if (pos >= r) pos -= r;
                }
            }
        }

        // Phase B1a (Rational, warp_end <= idx < rat_mid_end, packed HALF_SEG_W!):
        // Round 230-S1: Route `r >= HALF_SEG_W (8192)` directly to 2x lockstep `B1b` + single-Barrett `b1a_fast_neg`!
        uint32_t mid_cut = (!HAS_ALG && params.seg_w_alg_start > 0u) ? params.seg_w_alg_start : params.seg_w_rat_start;
        uint32_t rat_mid_end = max(min(mid_cut, rat_sram_end), warp_end);
        bool b1a_fast_pos = (k_seg_off <= half_k);
        uint32_t b1a_bias = b1a_fast_pos ? (half_k - k_seg_off) : 0u;
        uint32_t b1a_sub = b1a_fast_pos ? 0u : (k_seg_off - half_k);
        uint warp_rot = (warp + (n_warps >> 1u)) & (n_warps - 1u);
        uint32_t b_rnd = 0u;
        for (uint base = warp_end; base < rat_mid_end; base += uint(EVEN_TG_SIZE), b_rnd++) {
            uint w_slot = ((b_rnd & 1u) == 0u) ? warp_rot : (n_warps - 1u - warp_rot);
            uint idx = base + (w_slot << 5u) + lane;
            if (idx >= rat_mid_end) continue;
            uint32_t step_j = rat_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = rat_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            if ((r & 1u) == 0u) continue;
            uint32_t lp = st.r_lp >> 24;
            uint32_t pos = b1a_fast_pos
                ? barrett_mod_u32(m_first * step_j + b1a_bias + (r >> 1), r, st.recip)
                : ((b1a_sub < r)
                    ? barrett_mod_u32(m_first * step_j + (r - b1a_sub) + (r >> 1), r, st.recip)
                    : single_barrett_sub_mod(m_first * step_j + half_k + (r >> 1), k_seg_off, r, st.recip));
            uint32_t r4 = r << 2u;
            for (uint r_i = 0u; r_i < n_rows; r_i++) {
                uint32_t row_off = r_i * HALF_SEG_WORDS;
                uint32_t p = pos;
                while (p + r4 - r < HALF_SEG_W) {
                    uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                    p += r4;
                }
                for (; p < HALF_SEG_W; p += r) {
                    atomic_fetch_add_explicit(
                        &sieve_buf[row_off + (p >> 2)],
                        lp << ((p & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
                pos += step_j;
                if (pos >= r) pos -= r;
            }
        }
        // Phase B1b (Rational, r >= SEG_W > HALF_SEG_W): hoisted 2x lockstep prefetch!
        {
            bool b1b_fast_pos = (k_seg_off <= half_k);
            bool b1b_fast_neg = (!b1b_fast_pos) && ((k_seg_off - half_k) <= HALF_SEG_W);
            uint32_t b1b_bias = b1b_fast_pos ? (half_k - k_seg_off) : 0u;
            uint32_t b1b_sub = b1b_fast_neg ? (k_seg_off - half_k) : 0u;
            if (!USE_BUCKETS || !HAS_ALG) {
                if (b1b_fast_pos) {
                    b1b_even_sram_loop_2x<0>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else if (b1b_fast_neg) {
                    b1b_even_sram_loop_2x<1>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else {
                    b1b_even_sram_loop_2x<2>(rat_q, rat_static, rat_mid_end, rat_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                }
            } else if (b1b_fast_pos) {
                for (uint idx = rat_mid_end + tid; idx < rat_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = rat_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = rat_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(m_first * step_j + b1b_bias + (r >> 1), r, st.recip);
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < HALF_SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * HALF_SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            } else {
                for (uint idx = rat_mid_end + tid; idx < rat_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = rat_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = rat_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(m_first * step_j + half_k + (r >> 1), k_seg_off, r, st.recip);
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < HALF_SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * HALF_SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
        }
        // Phase B2 (Rational Even-Row FK-Bucket Replay: Band-Major 4-Band L2-Lossless OR 1-Band!)
        if (USE_BUCKETS && params.bucket_cap > 0u) {
            uint32_t sides = params.bucket_num_sides & 0xFFu;
            uint32_t num_bands = ((params.bucket_lp_base >> 20) & 0xFu) + 1u;
            uint32_t lp_min = params.bucket_lp_base & 0xFFFFu;
            uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
            uint32_t lp_step = (lp_shift == 3u) ? 3u : (1u << lp_shift);
            if (num_bands > 1u && sides == 1u) {
                uint32_t band_step = (params.bucket_lp_base >> 24) & 0xFu;
                uint32_t q_slab = params.bucket_num_sides >> 8;
                uint32_t band_stride = q_slab * params.max_j * params.num_segs;
                uint32_t b_stride = params.num_segs * 2u;
                uint32_t b_base = (q_local * params.max_j + j_base_zero) * params.num_segs + seg;
                for (uint band = 0u; band < num_bands; band++) {
                    uint32_t lp_base = lp_min + band * band_step;
                    uint32_t b_id = band * band_stride + b_base;
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                        device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                        replay_bucket_hits_u16<uint(EVEN_TG_SIZE)>(b_ptr, cnt, params.bucket_cap, r_i * HALF_SEG_WORDS, lp_base, lp_step, tid, sieve_buf);
                        b_id += b_stride;
                    }
                }
            } else {
                uint32_t b_stride = params.num_segs * sides * 2u;
                uint32_t b_id = ((q_local * b_j_stride + (j_base_zero - j_chunk_base)) * params.num_segs + seg) * sides;
                uint32_t lp_base = lp_min;
                for (uint r_i = 0u; r_i < n_rows; r_i++) {
                    uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                    device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                    replay_bucket_hits_u16<uint(EVEN_TG_SIZE)>(b_ptr, cnt, params.bucket_cap, r_i * HALF_SEG_WORDS, lp_base, lp_step, tid, sieve_buf);
                    b_id += b_stride;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C1: SWAR threshold pack into `uint32_t rmask[EVEN_ROWS_TG]` (supports up to 32B even slice @ 16k/256!)
        uint32_t rmask[EVEN_ROWS_TG];
        #pragma unroll
        for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
            uint32_t mask = 0u;
            if (r_i < n_rows) {
                uint sub = (tid * 16u) / uint(EVEN_TG_SIZE);
                uint th_idx = ((q_idx * params.max_j + (j_base_zero + r_i * 2u)) * params.num_segs + seg) * 16u + sub;
                uint32_t r_th = uint32_t(thresholds[th_idx].x);
                if (r_th == 0u) {
                    mask = (EVEN_SLICE_B >= 32u) ? 0xFFFFFFFFu : ((1u << (EVEN_SLICE_B & 31u)) - 1u);
                } else {
                    uint32_t row_off = r_i * HALF_SEG_WORDS + word_base;
                    if (r_th <= 128u) {
                        uint32_t c_add = (128u - r_th) * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                            uint32_t rword = atomic_load_explicit(&sieve_buf[row_off + w], memory_order_relaxed);
                            uint32_t hit4 = (rword | ((rword & 0x7F7F7F7Fu) + c_add)) & 0x80808080u;
                            uint32_t nib = ((hit4 >> 7) * 0x01020408u) >> 24;
                            mask |= (nib << (w * 4u));
                        }
                    } else {
                        uint32_t c_add = (256u - r_th) * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                            uint32_t rword = atomic_load_explicit(&sieve_buf[row_off + w], memory_order_relaxed);
                            uint32_t hit4 = (rword & ((rword & 0x7F7F7F7Fu) + c_add)) & 0x80808080u;
                            uint32_t nib = ((hit4 >> 7) * 0x01020408u) >> 24;
                            mask |= (nib << (w * 4u));
                        }
                    }
                }
            }
            rmask[r_i] = mask;
        }
        int32_t seg_start = -params.half_i + int32_t(seg * SEG_W);
        if (!HAS_ALG || params.n_alg == 0u) {
            uint32_t vmask[EVEN_ROWS_TG];
            uint32_t my_cnt = 0u;
            #pragma unroll
            for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                uint32_t m = rmask[r_i];
                uint32_t vm = 0u;
                uint32_t j = j_base_zero + r_i * 2u + 1u;
                while (m != 0u) {
                    uint32_t bit = ctz(m);
                    m &= (m - 1u);
                    int32_t i_val = seg_start + int32_t(((k_slice_start + bit) << 1) + 1u);
                    uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                    if (gcd_u32(i_abs, j) == 1u) {
                        vm |= (1u << bit);
                        my_cnt++;
                    }
                }
                vmask[r_i] = vm;
            }
            uint32_t base = warp_atomic_alloc(cand_count, my_cnt);
            if (my_cnt != 0u) {
                #pragma unroll
                for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                    uint32_t vm = vmask[r_i];
                    uint32_t j = j_base_zero + r_i * 2u + 1u;
                    while (vm != 0u) {
                        uint32_t bit = ctz(vm);
                        vm &= (vm - 1u);
                        if (base < params.max_cands) {
                            int32_t i_val = seg_start + int32_t(((k_slice_start + bit) << 1) + 1u);
                            uint32_t gword = atomic_load_explicit(&sieve_buf[r_i * HALF_SEG_WORDS + word_base + (bit >> 2)], memory_order_relaxed);
                            uint32_t acc_g = (gword >> ((bit & 3u) * 8u)) & 0xFFu;
                            cand_out[base] = GpuCand{ q_idx, i_val, j, acc_g };
                        }
                        base++;
                    }
                }
            }
            // Round 82 Track A1c: No barrier needed before next seg — Phase C1 & next Phase A only access tid's own disjoint words!
            continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t row_g_mask = (1u << n_rows) - 1u;
        if (USE_BUCKETS && (params.bucket_num_sides & 0xFFu) == 1u) {
            if (tid == 0u) atomic_store_explicit(&sieve_buf[0], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t w_rm = 0u;
            #pragma unroll
            for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                if (simd_any(rmask[r_i] != 0u)) {
                    w_rm |= (1u << r_i);
                }
            }
            if (w_rm != 0u && ((tid & 31u) == 0u)) {
                atomic_fetch_or_explicit(&sieve_buf[0], w_rm, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            row_g_mask = atomic_load_explicit(&sieve_buf[0], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_g_mask == 0u) {
                continue;
            }
        }

        // PASS 2: ALGEBRAIC SIDE (EVEN_ROWS_TG even rows, HALF_SEG_W packed!)
        uint32_t rw[EVEN_ROWS_TG][EVEN_SLICE_W];
        if (USE_BUCKETS && (params.bucket_num_sides & 0xFFu) == 1u && ((row_g_mask & (row_g_mask - 1u)) == 0u)) {
            uint r_only = ctz(row_g_mask);
            uint32_t m_only = m_first + r_only;
            uint32_t row_off_only = r_only * HALF_SEG_WORDS;
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[0][w] = 0u;
            for (uint idx = 0u; idx < params.small_alg_end; idx++) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                if (r == 2u) {
                    if (step_j == 0xFFFFFFFEu || step_j == 0xFFFFFFFDu) {
                        uint32_t addw = (st.r_lp >> 24) * 0x01010101u;
                        #pragma unroll
                        for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[0][w] += addw;
                    }
                    continue;
                }
                if ((r & 1u) == 0u) continue;
                uint32_t lp = st.r_lp >> 24;
                if (r == 3u) {
                    uint32_t loc = single_barrett_sub_mod(m_only * step_j + half_k + 1u, k_slice_abs, 3u, st.recip);
                    uint32_t m0 = lp * 0x01000001u;
                    uint32_t m1 = lp * 0x00010000u;
                    uint32_t m2 = lp * 0x00000100u;
                    uint32_t a0 = (loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1);
                    uint32_t a1 = (loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2);
                    uint32_t a2 = (loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0);
                    #pragma unroll
                    for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                        rw[0][w] += (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                    }
                    continue;
                }
                uint32_t loc = single_barrett_sub_mod(m_only * step_j + half_k + (r >> 1), k_slice_abs, r, st.recip);
                for (uint32_t p = loc; p < EVEN_SLICE_B; p += r) {
                    rw[0][p >> 2] += lp << ((p & 3u) * 8u);
                }
            }
            for (uint idx = params.small_alg_end; idx < params.med_alg_end; idx++) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                if ((r & 1u) == 0u) continue;
                uint32_t lp = st.r_lp >> 24;
                uint32_t r_half = r >> 1;
                uint32_t loc = a2_fast
                    ? barrett_mod_u32(m_only * step_j + a2_bias + r_half, r, st.recip)
                    : single_barrett_sub_mod(m_only * step_j + half_k + r_half, k_slice_abs, r, st.recip);
                if (loc < EVEN_SLICE_B) {
                    rw[0][loc >> 2] += lp << ((loc & 3u) * 8u);
                }
            }
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off_only + word_base + w], rw[0][w], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint32_t alg_mid_end = max(min(params.seg_w_alg_start, alg_sram_end), params.med_alg_end);
            for (uint idx = params.med_alg_end + tid; idx < alg_mid_end; idx += uint(EVEN_TG_SIZE)) {
                uint32_t step_j = alg_q[idx];
                if (step_j == 0xFFFFFFFFu) continue;
                FbStatic st = alg_static[idx];
                uint32_t r = st.r_lp & 0x00FFFFFFu;
                if ((r & 1u) == 0u) continue;
                uint32_t lp = st.r_lp >> 24;
                uint32_t pos = single_barrett_sub_mod(m_only * step_j + half_k + (r >> 1), k_seg_off, r, st.recip);
                for (uint32_t p = pos; p < HALF_SEG_W; p += r) {
                    atomic_fetch_add_explicit(&sieve_buf[row_off_only + (p >> 2)], lp << ((p & 3u) * 8u), memory_order_relaxed);
                }
            }
            bool b1b_fast_pos = (k_seg_off <= half_k);
            uint32_t b1b_bias = b1b_fast_pos ? (half_k - k_seg_off) : 0u;
            if (b1b_fast_pos) {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(m_only * step_j + b1b_bias + (r >> 1), r, st.recip);
                    if (pos < HALF_SEG_W) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off_only + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
                    }
                }
            } else {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(m_only * step_j + half_k + (r >> 1), k_seg_off, r, st.recip);
                    if (pos < HALF_SEG_W) {
                        atomic_fetch_add_explicit(&sieve_buf[row_off_only + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
        #pragma unroll
        for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[r_i][w] = 0u;
        }
        for (uint idx = 0u; idx < params.small_alg_end; idx++) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            if (r == 2u) {
                if (step_j == 0xFFFFFFFEu || step_j == 0xFFFFFFFDu) {
                    uint32_t addw = (st.r_lp >> 24) * 0x01010101u;
                    #pragma unroll
                    for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                        #pragma unroll
                        for (uint w = 0u; w < EVEN_SLICE_W; w++) rw[r_i][w] += addw;
                    }
                }
                continue;
            }
            if ((r & 1u) == 0u) continue;
            uint32_t lp = st.r_lp >> 24;
            if (r == 3u) {
                uint32_t loc = single_barrett_sub_mod(m_first * step_j + half_k + 1u, k_slice_abs, 3u, st.recip);
                uint32_t m0 = lp * 0x01000001u;
                uint32_t m1 = lp * 0x00010000u;
                uint32_t m2 = lp * 0x00000100u;
                #pragma unroll
                for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                    uint32_t a0 = (loc == 0u) ? m0 : ((loc == 1u) ? m2 : m1);
                    uint32_t a1 = (loc == 0u) ? m1 : ((loc == 1u) ? m0 : m2);
                    uint32_t a2 = (loc == 0u) ? m2 : ((loc == 1u) ? m1 : m0);
                    #pragma unroll
                    for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                        uint32_t wm = (w % 3u == 0u) ? a0 : ((w % 3u == 1u) ? a1 : a2);
                        rw[r_i][w] += wm;
                    }
                    loc += step_j;
                    if (loc >= 3u) loc -= 3u;
                }
                continue;
            }
            if (!USE_BUCKETS && r == 5u) {
                uint32_t loc = single_barrett_sub_mod(m_first * step_j + half_k + 2u, k_slice_abs, 5u, st.recip);
                #pragma unroll
                for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                    #pragma unroll
                    for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                        uint32_t k = loc + (w % 5u);
                        if (k >= 5u) k -= 5u;
                        if (k < 4u) rw[r_i][w] += (lp << (k * 8u));
                    }
                    loc += step_j;
                    if (loc >= 5u) loc -= 5u;
                }
                continue;
            }
            uint32_t loc = single_barrett_sub_mod(m_first * step_j + half_k + (r >> 1), k_slice_abs, r, st.recip);
            #pragma unroll
            for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                for (uint32_t p = loc; p < EVEN_SLICE_B; p += r) {
                    rw[r_i][p >> 2] += lp << ((p & 3u) * 8u);
                }
                loc += step_j;
                if (loc >= r) loc -= r;
            }
        }
        for (uint idx = params.small_alg_end; idx < params.med_alg_end; idx++) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            if ((r & 1u) == 0u) continue;
            uint32_t lp = st.r_lp >> 24;
            uint32_t r_half = r >> 1;
            uint32_t loc = a2_fast
                ? barrett_mod_u32(m_first * step_j + a2_bias + r_half, r, st.recip)
                : single_barrett_sub_mod(m_first * step_j + half_k + r_half, k_slice_abs, r, st.recip);
            #pragma unroll
            for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                if (loc < EVEN_SLICE_B) {
                    rw[r_i][loc >> 2] += lp << ((loc & 3u) * 8u);
                }
                loc += step_j;
                if (loc >= r) loc -= r;
            }
        }
        #pragma unroll
        for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
            uint32_t row_off = r_i * HALF_SEG_WORDS + word_base;
            #pragma unroll
            for (uint w = 0u; w < EVEN_SLICE_W; w++) {
                atomic_store_explicit(&sieve_buf[row_off + w], rw[r_i][w], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t alg_mid_end = max(min(params.seg_w_alg_start, alg_sram_end), params.med_alg_end);
        for (uint idx = params.med_alg_end + tid; idx < alg_mid_end; idx += uint(EVEN_TG_SIZE)) {
            uint32_t step_j = alg_q[idx];
            if (step_j == 0xFFFFFFFFu) continue;
            FbStatic st = alg_static[idx];
            uint32_t r = st.r_lp & 0x00FFFFFFu;
            if ((r & 1u) == 0u) continue;
            uint32_t lp = st.r_lp >> 24;
            uint32_t pos = single_barrett_sub_mod(m_first * step_j + half_k + (r >> 1), k_seg_off, r, st.recip);
            uint32_t r4 = r << 2u;
            for (uint r_i = 0u; r_i < n_rows; r_i++) {
                uint32_t row_off = r_i * HALF_SEG_WORDS;
                uint32_t p = pos;
                while (p + r4 - r < HALF_SEG_W) {
                    uint32_t p1 = p + r, p2 = p1 + r, p3 = p2 + r;
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p  >> 2)], lp << ((p  & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p1 >> 2)], lp << ((p1 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p2 >> 2)], lp << ((p2 & 3u) * 8u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (p3 >> 2)], lp << ((p3 & 3u) * 8u), memory_order_relaxed);
                    p += r4;
                }
                for (; p < HALF_SEG_W; p += r) {
                    atomic_fetch_add_explicit(
                        &sieve_buf[row_off + (p >> 2)],
                        lp << ((p & 3u) * 8u),
                        memory_order_relaxed
                    );
                }
                pos += step_j;
                if (pos >= r) pos -= r;
            }
        }
        {
            bool b1b_fast_pos = (k_seg_off <= half_k);
            bool b1b_fast_neg = (!b1b_fast_pos) && ((k_seg_off - half_k) <= HALF_SEG_W);
            uint32_t b1b_bias = b1b_fast_pos ? (half_k - k_seg_off) : 0u;
            uint32_t b1b_sub = b1b_fast_neg ? (k_seg_off - half_k) : 0u;
            if (!USE_BUCKETS) {
                if (b1b_fast_pos) {
                    b1b_even_sram_loop_2x<0>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else if (b1b_fast_neg) {
                    b1b_even_sram_loop_2x<1>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                } else {
                    b1b_even_sram_loop_2x<2>(alg_q, alg_static, alg_mid_end, alg_sram_end, tid, m_first, half_k, k_seg_off, n_rows, b1b_bias, b1b_sub, sieve_buf);
                }
            } else if (b1b_fast_pos) {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = barrett_mod_u32(m_first * step_j + b1b_bias + (r >> 1), r, st.recip);
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < HALF_SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * HALF_SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            } else {
                for (uint idx = alg_mid_end + tid; idx < alg_sram_end; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t step_j = alg_q[idx];
                    if (step_j == 0xFFFFFFFFu) continue;
                    FbStatic st = alg_static[idx];
                    uint32_t r = st.r_lp & 0x00FFFFFFu;
                    if ((r & 1u) == 0u) continue;
                    uint32_t lp = st.r_lp >> 24;
                    uint32_t pos = single_barrett_sub_mod(m_first * step_j + half_k + (r >> 1), k_seg_off, r, st.recip);
                    for (uint r_i = 0u; r_i < n_rows; r_i++) {
                        if (pos < HALF_SEG_W) {
                            atomic_fetch_add_explicit(
                                &sieve_buf[r_i * HALF_SEG_WORDS + (pos >> 2)],
                                lp << ((pos & 3u) * 8u),
                                memory_order_relaxed
                            );
                        }
                        pos += step_j;
                        if (pos >= r) pos -= r;
                    }
                }
            }
        }
        if (USE_BUCKETS && params.bucket_cap > 0u && (params.bucket_num_sides & 0xFFu) >= 2u) {
            uint32_t sides = params.bucket_num_sides & 0xFFu;
            uint32_t b_stride = params.num_segs * sides * 2u;
            uint32_t b_id = ((q_local * b_j_stride + (j_base_zero - j_chunk_base)) * params.num_segs + seg) * sides + 1u;
            uint32_t lp_base = params.bucket_lp_base & 0xFFFFu;
            uint32_t lp_shift = (params.bucket_lp_base >> 16) & 0x3u;
            uint32_t lp_step = (lp_shift == 3u) ? 3u : (1u << lp_shift);
            for (uint r_i = 0u; r_i < n_rows; r_i++) {
                uint32_t cnt = min(bucket_counts[b_id], params.bucket_cap);
                device const uint16_t *b_ptr = bucket_data + uint64_t(b_id) * uint64_t(params.bucket_cap);
                device const uint32_t *b_ptr2 = (device const uint32_t *)b_ptr;
                uint32_t row_off = r_i * HALF_SEG_WORDS;
                uint32_t pairs = cnt >> 1;
                for (uint idx = tid; idx < pairs; idx += uint(EVEN_TG_SIZE)) {
                    uint32_t pair = b_ptr2[idx];
                    uint32_t h0 = pair & 0xFFFFu;
                    uint32_t pos0 = h0 & SEG_MASK;
                    uint32_t lp0 = lp_base + (h0 >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (pos0 >> 2)], lp0 << ((pos0 & 3u) * 8u), memory_order_relaxed);
                    uint32_t h1 = pair >> 16;
                    uint32_t pos1 = h1 & SEG_MASK;
                    uint32_t lp1 = lp_base + (h1 >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (pos1 >> 2)], lp1 << ((pos1 & 3u) * 8u), memory_order_relaxed);
                }
                if ((cnt & 1u) != 0u && tid == 0u) {
                    uint32_t h = uint32_t(b_ptr[cnt - 1u]);
                    uint32_t pos = h & SEG_MASK;
                    uint32_t lp = lp_base + (h >> SEG_LOG2) * lp_step;
                    atomic_fetch_add_explicit(&sieve_buf[row_off + (pos >> 2)], lp << ((pos & 3u) * 8u), memory_order_relaxed);
                }
                b_id += b_stride;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint32_t vmask[EVEN_ROWS_TG];
        uint32_t my_cnt = 0u;
        #pragma unroll
        for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
            uint32_t m = rmask[r_i];
            uint32_t vm = 0u;
            if (m != 0u) {
                uint32_t j_zero = j_base_zero + r_i * 2u;
                uint32_t j = j_zero + 1u;
                uint sub = (tid * 16u) / uint(EVEN_TG_SIZE);
                uint th_idx = ((q_idx * params.max_j + j_zero) * params.num_segs + seg) * 16u + sub;
                uint32_t a_th = uint32_t(thresholds[th_idx].y);
                uint32_t row_off = r_i * HALF_SEG_WORDS + word_base;
                while (m != 0u) {
                    uint32_t bit = ctz(m);
                    m &= (m - 1u);
                    uint32_t aword = atomic_load_explicit(&sieve_buf[row_off + (bit >> 2)], memory_order_relaxed);
                    uint32_t ab = (aword >> ((bit & 3u) * 8u)) & 0xFFu;
                    if (ab >= a_th) {
                        int32_t i_val = seg_start + int32_t(((k_slice_start + bit) << 1) + 1u);
                        uint32_t i_abs = uint32_t(i_val < 0 ? -i_val : i_val);
                        if (gcd_u32(i_abs, j) == 1u) {
                            vm |= (1u << bit);
                            my_cnt++;
                        }
                    }
                }
            }
            vmask[r_i] = vm;
        }
        uint32_t base = warp_atomic_alloc(cand_count, my_cnt);
        if (my_cnt != 0u) {
            #pragma unroll
            for (uint r_i = 0u; r_i < EVEN_ROWS_TG; r_i++) {
                uint32_t vm = vmask[r_i];
                uint32_t j = j_base_zero + r_i * 2u + 1u;
                while (vm != 0u) {
                    uint32_t bit = ctz(vm);
                    vm &= (vm - 1u);
                    if (base < params.max_cands) {
                        int32_t i_val = seg_start + int32_t(((k_slice_start + bit) << 1) + 1u);
                        cand_out[base] = GpuCand{ q_idx, i_val, j, 0u };
                    }
                    base++;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

kernel void lattice_sieve_rows(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[SIEVE_ROWS_TG * SEG_WORDS];
    lattice_sieve_rows_impl<false, 1u>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
}

kernel void lattice_sieve_rows_bucket(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[SIEVE_ROWS_TG * SEG_WORDS];
    lattice_sieve_rows_impl<true, 1u>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
}

kernel void lattice_sieve_rows_odd(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[SIEVE_ROWS_TG * SEG_WORDS];
    lattice_sieve_rows_impl<false, 2u>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
}

kernel void lattice_sieve_rows_odd_bucket(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[SIEVE_ROWS_TG * SEG_WORDS];
    lattice_sieve_rows_impl<true, 2u>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
}

kernel void lattice_sieve_rows_even(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 16 KB TG SRAM (EVEN_ROWS_TG * HALF_SEG_WORDS) -> 2x Apple7 TG occupancy (1024 threads/core)!
    threadgroup atomic_uint sieve_buf[EVEN_ROWS_TG * HALF_SEG_WORDS];
#if SIEVE_SEG_W <= 16384 && ((SIEVE_SEG_W / EVEN_TG_SIZE) >= 8)
    lattice_sieve_rows_even_impl<false>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
#else
    (void)sieve_buf; (void)params; (void)rat_roots; (void)alg_roots; (void)thresholds;
    (void)cand_count; (void)cand_out; (void)bucket_counts; (void)bucket_data;
    (void)q_off; (void)rat_static; (void)alg_static; (void)tg_pos; (void)tid;
#endif
}

kernel void lattice_sieve_rows_even_bucket(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 16 KB TG SRAM (EVEN_ROWS_TG * HALF_SEG_WORDS) -> 2x Apple7 TG occupancy (1024 threads/core)!
    threadgroup atomic_uint sieve_buf[EVEN_ROWS_TG * HALF_SEG_WORDS];
#if SIEVE_SEG_W <= 16384 && ((SIEVE_SEG_W / EVEN_TG_SIZE) >= 8)
    lattice_sieve_rows_even_impl<true>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
#else
    (void)sieve_buf; (void)params; (void)rat_roots; (void)alg_roots; (void)thresholds;
    (void)cand_count; (void)cand_out; (void)bucket_counts; (void)bucket_data;
    (void)q_off; (void)rat_static; (void)alg_static; (void)tg_pos; (void)tid;
#endif
}

// Round 75 Track A2: Dedicated Zero-Pass-2 G-Only Bucket Sieve Kernels (`HAS_ALG = false`)!
// Dead-code-eliminates all 450 lines of Pass 2 (`alg_q`, `alg_static`, `row_g_mask`), drops 1 barrier/seg,
// and unlocks 2x lockstep `b1b_sram_loop_2x` / `b1b_even_sram_loop_2x` prefetch without register spill!
kernel void lattice_sieve_rows_odd_bucket_gonly(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[SIEVE_ROWS_TG * SEG_WORDS];
    lattice_sieve_rows_impl<true, 2u, false>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
}

kernel void lattice_sieve_rows_even_bucket_gonly(
    constant SieveBatchParams &params [[buffer(0)]],
    device const uint32_t *rat_roots [[buffer(1)]],
    device const uint32_t *alg_roots [[buffer(2)]],
    device const uchar2 *thresholds [[buffer(3)]],
    device atomic_uint *cand_count [[buffer(4)]],
    device GpuCand *cand_out [[buffer(5)]],
    device const uint32_t *bucket_counts [[buffer(6)]],
    device const uint16_t *bucket_data [[buffer(7)]],
    constant uint32_t &q_off [[buffer(8)]],
    device const FbStatic *rat_static [[buffer(9)]],
    device const FbStatic *alg_static [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sieve_buf[EVEN_ROWS_TG * HALF_SEG_WORDS];
#if SIEVE_SEG_W <= 16384 && ((SIEVE_SEG_W / EVEN_TG_SIZE) >= 8)
    lattice_sieve_rows_even_impl<true, false>(
        params, rat_roots, alg_roots, rat_static, alg_static, thresholds, cand_count, cand_out,
        bucket_counts, bucket_data, q_off, sieve_buf, tg_pos, tid
    );
#else
    (void)sieve_buf; (void)params; (void)rat_roots; (void)alg_roots; (void)thresholds;
    (void)cand_count; (void)cand_out; (void)bucket_counts; (void)bucket_data;
    (void)q_off; (void)rat_static; (void)alg_static; (void)tg_pos; (void)tid;
#endif
}

// Tiny 1-thread kernel computing exact Metal indirect threadgroup grid = {ceil(min(count, max)/256), 1, 1}
kernel void prep_indirect_dispatch(
    device const uint32_t *count_ptr [[buffer(0)]],
    constant uint32_t &max_count [[buffer(1)]],
    device uint32_t *indirect_args [[buffer(2)]]
) {
    uint32_t c = min(count_ptr[0], max_count);
    indirect_args[0] = (c + 255u) >> 8;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
}

// =========================================================================
// Templated Multi-Width (`NORM_W = 3` [192b], `6` [384b], `8` [512b])
// Unsigned + Signed Arithmetic & Zero-Division Granlund-Montgomery
// Divisibility for Dual-Side (Rational + Algebraic) GPU Pre-Filtering!
// Scales seamlessly all the way to 1024-bit NFS-DL norms!
// =========================================================================
struct FilterParams {
    uint64_t m_w[4];         // rational c_0 = m (up to 256 bits; covers 1024-bit d=5!)
    uint64_t rat_c1;         // rational leading coeff c_1 low 64 bits (g0(x) = rat_c1 * x - m)
    uint64_t rat_c1_hi;      // rational leading coeff c_1 high 64 bits (128-bit Kleinjung!)
    uint64_t lp_bound;
    uint64_t max_cof_lo;     // 128-bit max cofactor bound (lp^2 for 2-LP, bound^3 for descent)
    uint64_t max_cof_hi;
    uint64_t f_w[6][4];      // |c_k| up to 256 bits each for Side-1 f(x) = sum_{k=0}^{f_deg} c_k x^k
    uint64_t g0_w[6][4];     // |c_k| up to 256 bits each for Side-0 poly (Joux-Lercier g0_deg >= 2)
    uint32_t f_neg[6];       // 1 if Side-1 c_k < 0 else 0
    uint32_t g0_neg[6];      // 1 if Side-0 c_k < 0 else 0
    uint32_t f_deg;
    uint32_t g0_deg;         // 1 = classical linear rat_c1*x - m; >= 2 = Joux-Lercier Side-0 poly!
    uint32_t f_fits_gpu;     // 1 if all |c_k| < 2^256 and f_deg <= 5
    uint32_t m_fits_gpu;     // 1 if Side-0 fits GPU filter
    uint32_t n_rat_odd;
    uint32_t n_alg_odd;
    uint32_t max_out;
    uint32_t do_gpu_cof;     // 0=off, 2=2-LP, 3=3-LP GPU cofactorizer
};

struct GmPrime {
    uint64_t inv64; // r^{-1} mod 2^64
    uint64_t lim64; // floor(UINT64_MAX / r)
    uint32_t r;     // exact odd prime r
    uint32_t _pad;
};

template<int W>
struct BigU {
    uint64_t w[W];
};

// Exact 64x32 high-word multiply `(uint128(a) * uint128(b)) >> 64` using ONLY two 32x32->64 muls
// (halves Apple7 GPU ALU cost vs full 64x64 `mulhi` for 32-bit FB primes!).
// Overflow proof: hi <= (2^32 - 1)^2 = 2^64 - 2^33 + 1; lo >> 32 <= 2^32 - 2 => sum < 2^64.
inline uint64_t mulhi_u64_u32(uint64_t a, uint32_t b) {
    uint64_t lo = uint64_t(uint32_t(a)) * uint64_t(b);
    uint64_t hi = uint64_t(uint32_t(a >> 32)) * uint64_t(b);
    return (hi + (lo >> 32)) >> 32;
}

template<int W>
inline BigU<W> bigu_zero() {
    BigU<W> r;
    #pragma unroll
    for (int i = 0; i < W; i++) r.w[i] = 0ull;
    return r;
}

template<int W>
inline BigU<W> bigu_from_u64(uint64_t x) {
    BigU<W> r = bigu_zero<W>();
    r.w[0] = x;
    return r;
}

template<int W>
inline BigU<W> bigu_from_4(constant uint64_t *src) {
    BigU<W> r = bigu_zero<W>();
    #pragma unroll
    for (int i = 0; i < (W < 4 ? W : 4); i++) {
        r.w[i] = src[i];
    }
    return r;
}

template<int W>
inline bool bigu_is_zero(BigU<W> a) {
    uint64_t acc = 0ull;
    #pragma unroll
    for (int i = 0; i < W; i++) acc |= a.w[i];
    return acc == 0ull;
}

template<int W>
inline bool bigu_hi_zero(BigU<W> a) {
    uint64_t acc = 0ull;
    #pragma unroll
    for (int i = 2; i < W; i++) acc |= a.w[i];
    return acc == 0ull;
}

template<int W>
inline bool bigu_ge(BigU<W> a, BigU<W> b) {
    #pragma unroll
    for (int i = W - 1; i >= 0; i--) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

template<int W>
inline BigU<W> bigu_add(BigU<W> a, BigU<W> b, thread bool &ovf) {
    BigU<W> out;
    uint64_t c = 0ull;
    #pragma unroll
    for (int i = 0; i < W; i++) {
        uint64_t t = a.w[i] + b.w[i];
        uint64_t c1 = (t < a.w[i]) ? 1ull : 0ull;
        uint64_t s = t + c;
        uint64_t c2 = (s < t) ? 1ull : 0ull;
        out.w[i] = s;
        c = c1 + c2;
    }
    if (c != 0ull) ovf = true;
    return out;
}

template<int W>
inline BigU<W> bigu_sub(BigU<W> a, BigU<W> b) {
    BigU<W> out;
    uint64_t bor = 0ull;
    #pragma unroll
    for (int i = 0; i < W; i++) {
        uint64_t t = a.w[i] - b.w[i];
        uint64_t b1 = (a.w[i] < b.w[i]) ? 1ull : 0ull;
        uint64_t d = t - bor;
        uint64_t b2 = (t < bor) ? 1ull : 0ull;
        out.w[i] = d;
        bor = b1 + b2;
    }
    return out;
}

template<int W>
inline BigU<W> bigu_mul_u64(BigU<W> a, uint64_t x, thread bool &ovf) {
    BigU<W> out;
    uint64_t carry = 0ull;
    #pragma unroll
    for (int i = 0; i < W; i++) {
        uint64_t lo = a.w[i] * x;
        uint64_t hi = mulhi(a.w[i], x);
        uint64_t s = lo + carry;
        uint64_t c = (s < lo) ? 1ull : 0ull;
        out.w[i] = s;
        carry = hi + c;
    }
    if (carry != 0ull) ovf = true;
    return out;
}

template<int W>
inline void sbigu_add(
    thread BigU<W> &acc,
    thread bool &acc_neg,
    BigU<W> term,
    bool term_neg,
    thread bool &ovf
) {
    if (bigu_is_zero<W>(term)) return;
    if (bigu_is_zero<W>(acc)) {
        acc = term;
        acc_neg = term_neg;
        return;
    }
    if (acc_neg == term_neg) {
        acc = bigu_add<W>(acc, term, ovf);
    } else if (bigu_ge<W>(acc, term)) {
        acc = bigu_sub<W>(acc, term);
    } else {
        acc = bigu_sub<W>(term, acc);
        acc_neg = term_neg;
    }
}

template<int W>
inline BigU<W> bigu_strip2(BigU<W> v) {
    // Shift out whole zero 64-bit limbs first
    while (v.w[0] == 0ull) {
        bool any = false;
        #pragma unroll
        for (int i = 0; i < W - 1; i++) {
            v.w[i] = v.w[i + 1];
            if (v.w[i] != 0ull) any = true;
        }
        v.w[W - 1] = 0ull;
        if (!any) return v;
    }
    uint32_t s = uint32_t(ctz(v.w[0]));
    if (s != 0u) {
        uint32_t rs = 64u - s;
        #pragma unroll
        for (int i = 0; i < W - 1; i++) {
            v.w[i] = (v.w[i] >> s) | (v.w[i + 1] << rs);
        }
        v.w[W - 1] >>= s;
    }
    return v;
}

// Fast 4-limb sub-path when W >= 6 and upper limbs w[4..W-1] are all zero
template<int W>
inline bool bigu_try_div_mid4(thread BigU<W> &v, uint64_t r, uint64_t inv64, uint64_t lim64, thread bool &handled) {
    handled = false;
    return false;
}

template<>
inline bool bigu_try_div_mid4<6>(thread BigU<6> &v, uint64_t r, uint64_t inv64, uint64_t lim64, thread bool &handled) {
    if ((v.w[4] | v.w[5]) != 0ull) {
        handled = false;
        return false;
    }
    handled = true;
    uint32_t r32 = uint32_t(r);
    bool is32 = ((r >> 32) == 0ull);
    uint64_t q0 = v.w[0] * inv64;
    uint64_t c = is32 ? mulhi_u64_u32(q0, r32) : mulhi(q0, r);
    uint64_t d1 = v.w[1] - c;
    uint64_t b1 = (v.w[1] < c) ? 1ull : 0ull;
    uint64_t q1 = d1 * inv64;
    c = (is32 ? mulhi_u64_u32(q1, r32) : mulhi(q1, r)) + b1;
    uint64_t d2 = v.w[2] - c;
    uint64_t b2 = (v.w[2] < c) ? 1ull : 0ull;
    uint64_t q2 = d2 * inv64;
    c = (is32 ? mulhi_u64_u32(q2, r32) : mulhi(q2, r)) + b2;
    if (v.w[3] < c) return false;
    uint64_t q3 = (v.w[3] - c) * inv64;
    if (q3 <= lim64) {
        v.w[0] = q0;
        v.w[1] = q1;
        v.w[2] = q2;
        v.w[3] = q3;
        return true;
    }
    return false;
}

template<>
inline bool bigu_try_div_mid4<8>(thread BigU<8> &v, uint64_t r, uint64_t inv64, uint64_t lim64, thread bool &handled) {
    if ((v.w[4] | v.w[5] | v.w[6] | v.w[7]) != 0ull) {
        handled = false;
        return false;
    }
    handled = true;
    uint32_t r32 = uint32_t(r);
    bool is32 = ((r >> 32) == 0ull);
    uint64_t q0 = v.w[0] * inv64;
    uint64_t c = is32 ? mulhi_u64_u32(q0, r32) : mulhi(q0, r);
    uint64_t d1 = v.w[1] - c;
    uint64_t b1 = (v.w[1] < c) ? 1ull : 0ull;
    uint64_t q1 = d1 * inv64;
    c = (is32 ? mulhi_u64_u32(q1, r32) : mulhi(q1, r)) + b1;
    uint64_t d2 = v.w[2] - c;
    uint64_t b2 = (v.w[2] < c) ? 1ull : 0ull;
    uint64_t q2 = d2 * inv64;
    c = (is32 ? mulhi_u64_u32(q2, r32) : mulhi(q2, r)) + b2;
    if (v.w[3] < c) return false;
    uint64_t q3 = (v.w[3] - c) * inv64;
    if (q3 <= lim64) {
        v.w[0] = q0;
        v.w[1] = q1;
        v.w[2] = q2;
        v.w[3] = q3;
        return true;
    }
    return false;
}

// Exact zero-division multi-width Hensel/Granlund-Montgomery test & divide!
// Uses 2-mul 64x32 `mulhi_u64_u32` for all 32-bit FB primes and automatic shrinking paths!
template<int W>
inline bool bigu_try_div_odd(thread BigU<W> &v, uint64_t r, uint64_t inv64, uint64_t lim64) {
    uint32_t r32 = uint32_t(r);
    bool is32 = ((r >> 32) == 0ull);
    if (bigu_hi_zero<W>(v)) {
        if (v.w[1] == 0ull) {
            uint64_t q0 = v.w[0] * inv64;
            if (q0 <= lim64) {
                v.w[0] = q0;
                return true;
            }
            return false;
        }
        uint64_t q0 = v.w[0] * inv64;
        uint64_t c0 = is32 ? mulhi_u64_u32(q0, r32) : mulhi(q0, r);
        if (v.w[1] < c0) return false;
        uint64_t q1 = (v.w[1] - c0) * inv64;
        if (q1 <= lim64) {
            v.w[0] = q0;
            v.w[1] = q1;
            return true;
        }
        return false;
    }
    bool handled = false;
    bool res4 = bigu_try_div_mid4<W>(v, r, inv64, lim64, handled);
    if (handled) return res4;
    uint64_t q[W];
    uint64_t c = 0ull;
    #pragma unroll
    for (int i = 0; i < W - 1; i++) {
        uint64_t vi = v.w[i];
        uint64_t d = vi - c;
        uint64_t bor = (vi < c) ? 1ull : 0ull;
        uint64_t qi = d * inv64;
        q[i] = qi;
        c = (is32 ? mulhi_u64_u32(qi, r32) : mulhi(qi, r)) + bor;
    }
    uint64_t vlast = v.w[W - 1];
    if (vlast < c) return false;
    uint64_t qlast = (vlast - c) * inv64;
    if (qlast <= lim64) {
        #pragma unroll
        for (int i = 0; i < W - 1; i++) v.w[i] = q[i];
        v.w[W - 1] = qlast;
        return true;
    }
    return false;
}

inline uint64_t mont_inv64_odd(uint64_t n) {
    uint64_t inv = 1ull;
    #pragma unroll
    for (int i = 0; i < 6; i++) inv *= (2ull - n * inv);
    return 0ull - inv;
}

inline uint64_t mont_mul64_odd(uint64_t a, uint64_t b, uint64_t n, uint64_t n_inv) {
    uint64_t lo = a * b;
    uint64_t hi = mulhi(a, b);
    uint64_t m = lo * n_inv;
    uint64_t t_lo = m * n;
    uint64_t t_hi = mulhi(m, n);
    uint64_t carry = ((lo + t_lo) < lo) ? 1ull : 0ull;
    uint64_t res = hi + t_hi + carry;
    // Handle possible 64-bit carry-out from hi + t_hi + carry when n >= 2^63
    if (res < hi || (res == hi && (t_hi | carry) != 0ull) || res >= n) {
        res -= n;
    }
    return res;
}

inline uint64_t add_mod64_fast(uint64_t a, uint64_t b, uint64_t n) {
    uint64_t s = a + b;
    if (s < a || s >= n) s -= n;
    return s;
}

inline bool is_strong_prp_base2(uint64_t n) {
    if (n < 2ull) return false;
    if (n == 2ull || n == 3ull) return true;
    if ((n & 1ull) == 0ull) return false;
    uint64_t d = n - 1ull;
    uint32_t s = uint32_t(ctz(d));
    d >>= s;

    uint64_t n_inv = mont_inv64_odd(n);
    uint64_t one_m = (0ull - n) % n;
    uint64_t neg_one_m = n - one_m;
    uint64_t base_m = one_m + one_m;
    if (base_m >= n) base_m -= n;

    uint64_t x = one_m;
    uint64_t cur = base_m;
    while (d != 0ull) {
        if ((d & 1ull) != 0ull) {
            x = mont_mul64_odd(x, cur, n, n_inv);
        }
        d >>= 1;
        if (d != 0ull) {
            cur = mont_mul64_odd(cur, cur, n, n_inv);
        }
    }
    if (x == one_m || x == neg_one_m) return true;
    for (uint32_t r = 1u; r < s; r++) {
        x = mont_mul64_odd(x, x, n, n_inv);
        if (x == neg_one_m) return true;
    }
    return false;
}

// Fast GPU Stage-1 Pollard P-1 pre-pass (B1 = 37, tiny fixed-cost exponentiation: ZERO warp divergence!)
inline uint64_t gpu_pm1_tiny_u64(uint64_t n, uint64_t n_inv, uint64_t one_m) {
    uint64_t a = add_mod64_fast(one_m, one_m, n); // 2 in Montgomery form
    // Raise a to 2^5 * 3^3 * 5^2 * 7 * 11 * 13 * 17 * 19 * 23 * 29 * 31 * 37
    // Packed into two fixed exponents (exact uniform control flow across all 32 SIMD lanes!)
    const uint64_t E1 = 5342931457063200ull; // lcm(1..37) / 37
    uint64_t acc = one_m;
    uint64_t cur = a;
    uint64_t e = E1;
    while (e != 0ull) {
        if ((e & 1ull) != 0ull) acc = mont_mul64_odd(acc, cur, n, n_inv);
        e >>= 1;
        if (e != 0ull) cur = mont_mul64_odd(cur, cur, n, n_inv);
    }
    uint64_t diff = (acc >= one_m) ? (acc - one_m) : (acc + n - one_m);
    uint64_t g = gcd_u64(diff, n);
    return (g > 1ull && g < n) ? g : 1ull;
}

// Exact Stage-5 GPU 64-bit P-1 + Montgomery Brent Pollard's Rho for 2-LP AND 3-LP cofactor filtering!
// Guaranteed ZERO false rejects: if budget is exceeded without splitting, conservatively returns true!
inline bool gpu_check_lp_u64(uint64_t n, uint64_t lp_bound, uint32_t max_lps) {
    if (n <= lp_bound) return true;
    if (n >= (1ull << 62)) return true; // conservatively pass to CPU
    uint64_t n_inv = mont_inv64_odd(n);
    uint64_t one_m = (0ull - n) % n; // 2^64 mod n
    uint64_t two_m = add_mod64_fast(one_m, one_m, n);

    uint64_t found_g = gpu_pm1_tiny_u64(n, n_inv, one_m);
    if (found_g == 1ull) {
        for (uint32_t c = 1u; c <= 2u && found_g == 1ull; c++) {
            uint64_t cm = (c == 1u) ? one_m : two_m;
            uint64_t y = two_m;
            uint64_t x = y;
            uint64_t ys = y;
            uint64_t q = one_m;
            uint64_t g = 1ull;
            uint32_t r = 1u;
            uint32_t iters = 0u;
            const uint32_t MAX_ITERS = 768u;
            const uint32_t M = 64u;

            while (g == 1ull && iters < MAX_ITERS) {
                x = y;
                for (uint32_t i = 0u; i < r; i++) {
                    y = add_mod64_fast(mont_mul64_odd(y, y, n, n_inv), cm, n);
                }
                uint32_t k = 0u;
                while (k < r && g == 1ull) {
                    ys = y;
                    uint32_t lim = min(M, r - k);
                    for (uint32_t i = 0u; i < lim; i++) {
                        y = add_mod64_fast(mont_mul64_odd(y, y, n, n_inv), cm, n);
                        uint64_t diff = (x > y) ? (x - y) : (y - x);
                        q = mont_mul64_odd(q, diff, n, n_inv);
                    }
                    g = gcd_u64(q, n);
                    k += M;
                    iters += lim;
                }
                r <<= 1;
            }
            if (g == n) {
                uint32_t safety = 0u;
                while (safety < M + 4u) {
                    ys = add_mod64_fast(mont_mul64_odd(ys, ys, n, n_inv), cm, n);
                    uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                    g = gcd_u64(diff, n);
                    if (g > 1ull) break;
                    safety++;
                }
            }
            if (g > 1ull && g < n) {
                found_g = g;
            }
        }
    }

    if (found_g > 1ull && found_g < n) {
        uint64_t d = found_g;
        uint64_t e = n / found_g;
        if (max_lps <= 2u) {
            if (d > lp_bound || e > lp_bound) return false;
            if (!is_strong_prp_base2(d) || !is_strong_prp_base2(e)) return false;
            return true;
        }
        // max_lps == 3 exact zero-false-reject filter!
        bool d_pr = is_strong_prp_base2(d);
        bool e_pr = is_strong_prp_base2(e);
        if ((d_pr && d > lp_bound) || (e_pr && e > lp_bound)) return false;
        if (!d_pr && !e_pr) return false; // >= 4 prime factors!
        if (d > lp_bound && e > lp_bound) return false; // >= 4 prime factors or oversized prime!
        return true;
    }
    return true; // budget reached without finding a split -> conservatively pass to CPU!
}

template<int W>
inline bool bigu_filter_cofactor(
    BigU<W> v,
    constant FilterParams &fp,
    device const GmPrime *gm_primes,
    uint32_t n_primes,
    thread uint64_t &out_cof
) {
    out_cof = 0ull;
    if (bigu_is_zero<W>(v)) return false;
    v = bigu_strip2<W>(v);
    uint32_t idx = 0u;
    bool active = !(bigu_hi_zero<W>(v) && v.w[1] == 0ull && v.w[0] <= fp.lp_bound);
    bool reject = false;

    // Phase 1A (Lockstep Multi-Limb >= 3 limbs -> fast 16-prime exit check once warp fits in 128 bits!):
    for (; idx < n_primes; idx++) {
        GmPrime gp = gm_primes[idx];
        if ((idx & 15u) == 0u) {
            if (active && bigu_hi_zero<W>(v) && v.w[1] == 0ull) {
                uint64_t r64 = uint64_t(gp.r);
                if (v.w[0] <= fp.lp_bound) {
                    active = false;
                } else if (r64 * r64 > v.w[0]) {
                    active = false;
                    reject = true;
                }
            }
            if (!simd_any(active)) {
                break;
            }
            if (simd_all(!active || bigu_hi_zero<W>(v))) {
                break;
            }
        }
        if (active) {
            uint64_t r64 = uint64_t(gp.r);
            if (bigu_try_div_odd<W>(v, r64, gp.inv64, gp.lim64)) {
                while (bigu_try_div_odd<W>(v, r64, gp.inv64, gp.lim64)) {}
                if (bigu_hi_zero<W>(v) && v.w[1] == 0ull && v.w[0] <= fp.lp_bound) {
                    active = false;
                }
            }
        }
    }

    // Phase 1B (Lean 1x Lockstep Pure 2-Limb u128 using 2-mul 64x32 `mulhi_u64_u32`!):
    // Kept lean 1x (N39: 2x ILP 64-bit u128 adds +16 u32 regs and trips Apple7's occupancy cliff!),
    // exiting to ultra-fast 2x ILP 32-bit Phase 1C as soon as all active lanes shrink below 2^96!
    if (idx < n_primes && simd_any(active) && !simd_all(!active || (v.w[1] >> 32) == 0ull)) {
        uint64_t v0 = v.w[0];
        uint64_t v1 = v.w[1];
        for (; idx < n_primes; idx++) {
            GmPrime gp = gm_primes[idx];
            if ((idx & 31u) == 0u) {
                if (active && v1 == 0ull) {
                    uint64_t r64 = uint64_t(gp.r);
                    if (v0 <= fp.lp_bound) {
                        active = false;
                    } else if (r64 * r64 > v0) {
                        active = false;
                        reject = true;
                    }
                }
                if (!simd_any(active)) {
                    break;
                }
                if (simd_all(!active || (v1 >> 32) == 0ull)) {
                    break;
                }
            }
            if (active) {
                uint64_t inv64 = gp.inv64;
                uint64_t q0 = v0 * inv64;
                uint64_t c0 = mulhi_u64_u32(q0, gp.r);
                if (v1 >= c0) {
                    uint64_t q1 = (v1 - c0) * inv64;
                    if (q1 <= gp.lim64) {
                        v0 = q0;
                        v1 = q1;
                        while (true) {
                            uint64_t qq0 = v0 * inv64;
                            uint64_t cc0 = mulhi_u64_u32(qq0, gp.r);
                            if (v1 < cc0) break;
                            uint64_t qq1 = (v1 - cc0) * inv64;
                            if (qq1 > gp.lim64) break;
                            v0 = qq0;
                            v1 = qq1;
                        }
                        if (v1 == 0ull && v0 <= fp.lp_bound) {
                            active = false;
                        }
                    }
                }
            }
        }
        v.w[0] = v0;
        v.w[1] = v1;
    }

    // Phase 1C (2x ILP Speculative Lockstep Pure 32-Bit 3-Limb <= 96-bit Hensel GM):
    // Tests TWO consecutive primes in parallel (2x independent 32-bit mulhi chains -> hides Apple7
    // mulhi latency + 2x fewer loop branches!), committing sequentially ONLY on <1% hits!
    if (idx < n_primes && simd_any(active) && !simd_all(!active || v.w[1] == 0ull)) {
        uint32_t w0 = uint32_t(v.w[0]);
        uint32_t w1 = uint32_t(v.w[0] >> 32);
        uint32_t w2 = uint32_t(v.w[1]);
        // Align idx to even so `(idx & 31u) == 0u` periodic exit check fires cleanly!
        if ((idx & 1u) != 0u && idx < n_primes) {
            if (active) {
                GmPrime gp = gm_primes[idx];
                uint32_t inv32 = uint32_t(gp.inv64);
                uint32_t r32 = gp.r;
                uint32_t q0 = w0 * inv32;
                uint32_t c0 = mulhi(q0, r32);
                uint32_t d1 = w1 - c0;
                uint32_t b1 = (w1 < c0) ? 1u : 0u;
                uint32_t q1 = d1 * inv32;
                uint32_t c1 = mulhi(q1, r32) + b1;
                if (w2 >= c1) {
                    uint32_t q2 = (w2 - c1) * inv32;
                    uint32_t lim32 = uint32_t(gp.lim64 >> 32);
                    if (q2 <= lim32) {
                        w0 = q0; w1 = q1; w2 = q2;
                        while (true) {
                            uint32_t qq0 = w0 * inv32;
                            uint32_t cc0 = mulhi(qq0, r32);
                            uint32_t dd1 = w1 - cc0;
                            uint32_t bb1 = (w1 < cc0) ? 1u : 0u;
                            uint32_t qq1 = dd1 * inv32;
                            uint32_t cc1 = mulhi(qq1, r32) + bb1;
                            if (w2 < cc1) break;
                            uint32_t qq2 = (w2 - cc1) * inv32;
                            if (qq2 > lim32) break;
                            w0 = qq0; w1 = qq1; w2 = qq2;
                        }
                        if (w2 == 0u) {
                            uint64_t v0 = uint64_t(w0) | (uint64_t(w1) << 32);
                            if (v0 <= fp.lp_bound) {
                                active = false;
                            }
                        }
                    }
                }
            }
            idx++;
        }
        for (; idx + 1u < n_primes; idx += 2u) {
            GmPrime gp0 = gm_primes[idx];
            if ((idx & 31u) == 0u) {
                if (active && w2 == 0u) {
                    uint64_t v0 = uint64_t(w0) | (uint64_t(w1) << 32);
                    uint64_t r64 = uint64_t(gp0.r);
                    if (v0 <= fp.lp_bound) {
                        active = false;
                    } else if (r64 * r64 > v0) {
                        active = false;
                        reject = true;
                    }
                }
                if (!simd_any(active)) {
                    break;
                }
                if (simd_all(!active || w2 == 0u)) {
                    break;
                }
            }
            if (active) {
                GmPrime gp1 = gm_primes[idx + 1u];
                uint32_t inv0 = uint32_t(gp0.inv64);
                uint32_t inv1 = uint32_t(gp1.inv64);
                uint32_t r0 = gp0.r;
                uint32_t r1 = gp1.r;
                uint32_t q0a = w0 * inv0;
                uint32_t q0b = w0 * inv1;
                uint32_t c0a = mulhi(q0a, r0);
                uint32_t c0b = mulhi(q0b, r1);
                uint32_t d1a = w1 - c0a;
                uint32_t d1b = w1 - c0b;
                uint32_t b1a = (w1 < c0a) ? 1u : 0u;
                uint32_t b1b = (w1 < c0b) ? 1u : 0u;
                uint32_t q1a = d1a * inv0;
                uint32_t q1b = d1b * inv1;
                uint32_t c1a = mulhi(q1a, r0) + b1a;
                uint32_t c1b = mulhi(q1b, r1) + b1b;
                uint32_t q2a = (w2 - c1a) * inv0;
                uint32_t q2b = (w2 - c1b) * inv1;
                uint32_t lim0 = uint32_t(gp0.lim64 >> 32);
                uint32_t lim1 = uint32_t(gp1.lim64 >> 32);
                bool hit0 = (w2 >= c1a) && (q2a <= lim0);
                bool hit1 = (w2 >= c1b) && (q2b <= lim1);
                if (hit0 || hit1) {
                    if (hit0) {
                        w0 = q0a; w1 = q1a; w2 = q2a;
                        while (true) {
                            uint32_t qq0 = w0 * inv0;
                            uint32_t cc0 = mulhi(qq0, r0);
                            uint32_t dd1 = w1 - cc0;
                            uint32_t bb1 = (w1 < cc0) ? 1u : 0u;
                            uint32_t qq1 = dd1 * inv0;
                            uint32_t cc1 = mulhi(qq1, r0) + bb1;
                            if (w2 < cc1) break;
                            uint32_t qq2 = (w2 - cc1) * inv0;
                            if (qq2 > lim0) break;
                            w0 = qq0; w1 = qq1; w2 = qq2;
                        }
                        if (w2 == 0u) {
                            uint64_t v0 = uint64_t(w0) | (uint64_t(w1) << 32);
                            if (v0 <= fp.lp_bound) {
                                active = false;
                            }
                        }
                        if (active && hit1) {
                            // Re-divide updated (w0,w1,w2) by gp1 (r0 and r1 are coprime so r1 | updated w!)
                            while (true) {
                                uint32_t qq0 = w0 * inv1;
                                uint32_t cc0 = mulhi(qq0, r1);
                                uint32_t dd1 = w1 - cc0;
                                uint32_t bb1 = (w1 < cc0) ? 1u : 0u;
                                uint32_t qq1 = dd1 * inv1;
                                uint32_t cc1 = mulhi(qq1, r1) + bb1;
                                if (w2 < cc1) break;
                                uint32_t qq2 = (w2 - cc1) * inv1;
                                if (qq2 > lim1) break;
                                w0 = qq0; w1 = qq1; w2 = qq2;
                            }
                            if (w2 == 0u) {
                                uint64_t v0 = uint64_t(w0) | (uint64_t(w1) << 32);
                                if (v0 <= fp.lp_bound) {
                                    active = false;
                                }
                            }
                        }
                    } else {
                        w0 = q0b; w1 = q1b; w2 = q2b;
                        while (true) {
                            uint32_t qq0 = w0 * inv1;
                            uint32_t cc0 = mulhi(qq0, r1);
                            uint32_t dd1 = w1 - cc0;
                            uint32_t bb1 = (w1 < cc0) ? 1u : 0u;
                            uint32_t qq1 = dd1 * inv1;
                            uint32_t cc1 = mulhi(qq1, r1) + bb1;
                            if (w2 < cc1) break;
                            uint32_t qq2 = (w2 - cc1) * inv1;
                            if (qq2 > lim1) break;
                            w0 = qq0; w1 = qq1; w2 = qq2;
                        }
                        if (w2 == 0u) {
                            uint64_t v0 = uint64_t(w0) | (uint64_t(w1) << 32);
                            if (v0 <= fp.lp_bound) {
                                active = false;
                            }
                        }
                    }
                }
            }
        }
        v.w[0] = uint64_t(w0) | (uint64_t(w1) << 32);
        v.w[1] = uint64_t(w2);
    }

    // Phase 2 (4x ILP-Unrolled Speculative Lockstep Pure uint64_t + Periodic r^2 > v0 Exit!):
    // All 4 `v0 * g_k.inv64` products have ZERO inter-dependency (full ALU ILP + 4x fewer branches!),
    // falling back to sequential exact division ONLY on the <0.1% of iterations where a hit occurs!
    if (idx < n_primes && simd_any(active)) {
        uint64_t v0 = v.w[0];
        bool lane_p2 = active;
        for (; idx + 3u < n_primes; idx += 4u) {
            if ((idx & 63u) == 0u) {
                uint64_t r64 = uint64_t(gm_primes[idx].r);
                if (active && (r64 * r64) > v0) {
                    active = false;
                    reject = true;
                }
                if (!simd_any(active)) {
                    break;
                }
            }
            if (active) {
                GmPrime g0 = gm_primes[idx];
                GmPrime g1 = gm_primes[idx + 1u];
                GmPrime g2 = gm_primes[idx + 2u];
                GmPrime g3 = gm_primes[idx + 3u];
                uint64_t q0 = v0 * g0.inv64;
                uint64_t q1 = v0 * g1.inv64;
                uint64_t q2 = v0 * g2.inv64;
                uint64_t q3 = v0 * g3.inv64;
                if (q0 <= g0.lim64 || q1 <= g1.lim64 || q2 <= g2.lim64 || q3 <= g3.lim64) {
                    if (q0 <= g0.lim64) {
                        v0 = q0;
                        while ((q0 = v0 * g0.inv64) <= g0.lim64) v0 = q0;
                    }
                    if ((q1 = v0 * g1.inv64) <= g1.lim64) {
                        v0 = q1;
                        while ((q1 = v0 * g1.inv64) <= g1.lim64) v0 = q1;
                    }
                    if ((q2 = v0 * g2.inv64) <= g2.lim64) {
                        v0 = q2;
                        while ((q2 = v0 * g2.inv64) <= g2.lim64) v0 = q2;
                    }
                    if ((q3 = v0 * g3.inv64) <= g3.lim64) {
                        v0 = q3;
                        while ((q3 = v0 * g3.inv64) <= g3.lim64) v0 = q3;
                    }
                    if (v0 <= fp.lp_bound) {
                        active = false;
                    }
                }
            }
        }
        for (; idx < n_primes && simd_any(active); idx++) {
            GmPrime gp = gm_primes[idx];
            if (active) {
                uint64_t q0 = v0 * gp.inv64;
                if (q0 <= gp.lim64) {
                    v0 = q0;
                    while ((q0 = v0 * gp.inv64) <= gp.lim64) v0 = q0;
                    if (v0 <= fp.lp_bound) active = false;
                }
            }
        }
        if (lane_p2) {
            v.w[0] = v0;
        }
    }
    if (reject) return false;

    if (!bigu_hi_zero<W>(v)) return false;
    if (v.w[1] > fp.max_cof_hi || (v.w[1] == fp.max_cof_hi && v.w[0] > fp.max_cof_lo)) {
        return false;
    }
    if (v.w[1] == 0ull) {
        if (v.w[0] > fp.lp_bound && v.w[0] < (1ull << 62)) {
            if (is_strong_prp_base2(v.w[0])) {
                return false;
            }
            out_cof = v.w[0];
        } else if (v.w[0] <= fp.lp_bound) {
            out_cof = v.w[0]; // exact 1 (smooth) or exact <= lp_bound cofactor!
        }
    }
    return true;
}

// Exact homogeneous polynomial magnitude |P(a, b)| in multi-width BigU<W> (shared by Side 0 JL & Side 1!)
template<int W>
inline BigU<W> eval_homog_bigu(
    constant uint64_t (&c_w)[6][4],
    constant uint32_t (&c_neg)[6],
    uint32_t deg,
    uint64_t a_abs,
    bool a_neg,
    uint64_t bu,
    thread bool &ovf
) {
    BigU<W> acc = bigu_from_4<W>(c_w[deg]);
    bool acc_neg = (c_neg[deg] != 0u);
    for (int k = int(deg) - 1; k >= 0 && !ovf; k--) {
        acc = bigu_mul_u64<W>(acc, a_abs, ovf);
        if (a_neg && !bigu_is_zero<W>(acc)) {
            acc_neg = !acc_neg;
        }
        BigU<W> term = bigu_from_4<W>(c_w[k]);
        bool term_neg = (c_neg[k] != 0u);
        if (!bigu_is_zero<W>(term)) {
            uint32_t b_exp = deg - uint32_t(k);
            for (uint32_t e = 0u; e < b_exp && !ovf; e++) {
                term = bigu_mul_u64<W>(term, bu, ovf);
            }
            sbigu_add<W>(acc, acc_neg, term, term_neg, ovf);
        }
    }
    return acc;
}

// Kernel 3A: Exact L1-Broadcast Independent-Width (`NORM_W0`) GPU Granlund-Montgomery Side-0 Pre-Filter!
// Supports classical linear `|c_1 * a - m * b|` (64-bit & 128-bit `c_1`) AND Joux-Lercier degree >= 2 `|F(a, b)|`!
kernel void filter_rat_candidates(
    constant FilterParams &fp [[buffer(0)]],
    device const SpecialQLattice *lattices [[buffer(1)]],
    device const GmPrime *gm_rat [[buffer(2)]],
    device const uint32_t *in_count_ptr [[buffer(3)]],
    device const GpuCand *in_cands [[buffer(4)]],
    device atomic_uint *out_count [[buffer(5)]],
    device GpuFiltCand *out_cands [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint32_t total = min(in_count_ptr[0], fp.max_out);
    bool pass = false;
    GpuCand cand = GpuCand{ 0u, 0, 0u, 0u };
    uint64_t rat_cof = 0ull;

    if (gid < total) {
        cand = in_cands[gid];
        SpecialQLattice lat = lattices[cand.q_local];

        int64_t a = int64_t(cand.i_val) * lat.u0 + int64_t(cand.j_val) * lat.v0;
        int64_t b = int64_t(cand.i_val) * lat.u1 + int64_t(cand.j_val) * lat.v1;
        if (b != 0) {
            if (b < 0) {
                a = -a;
                b = -b;
            }
            uint64_t bu = uint64_t(b);
            uint64_t a_abs = uint64_t(a < 0 ? -a : a);
            bool a_neg = (a < 0);

            pass = true;
            if (fp.m_fits_gpu != 0u) {
                bool ovf = false;
                BigU<NORM_W0> v_rat;
                if (fp.g0_deg >= 2u && fp.g0_deg <= 5u) {
                    v_rat = eval_homog_bigu<NORM_W0>(fp.g0_w, fp.g0_neg, fp.g0_deg, a_abs, a_neg, bu, ovf);
                } else {
                    BigU<NORM_W0> bm = bigu_mul_u64<NORM_W0>(bigu_from_4<NORM_W0>(fp.m_w), bu, ovf);
                    BigU<NORM_W0> av;
                    if (fp.rat_c1_hi == 0ull) {
                        av = (fp.rat_c1 <= 1ull)
                            ? bigu_from_u64<NORM_W0>(a_abs)
                            : bigu_mul_u64<NORM_W0>(bigu_from_u64<NORM_W0>(a_abs), fp.rat_c1, ovf);
                    } else {
                        BigU<NORM_W0> c1_big = bigu_zero<NORM_W0>();
                        c1_big.w[0] = fp.rat_c1;
                        c1_big.w[1] = fp.rat_c1_hi;
                        av = bigu_mul_u64<NORM_W0>(c1_big, a_abs, ovf);
                    }
                    if (a >= 0) {
                        v_rat = bigu_ge<NORM_W0>(av, bm) ? bigu_sub<NORM_W0>(av, bm) : bigu_sub<NORM_W0>(bm, av);
                    } else {
                        v_rat = bigu_add<NORM_W0>(bm, av, ovf);
                    }
                }
                if (!ovf) {
                    if (bigu_is_zero<NORM_W0>(v_rat)) {
                        pass = false;
                    } else {
                        if (lat.is_rat_q != 0u && lat.qs > 2ull) {
                            while (bigu_try_div_odd<NORM_W0>(v_rat, lat.qs, lat.qs_inv64, lat.qs_lim64)) {}
                        }
                        pass = bigu_filter_cofactor<NORM_W0>(v_rat, fp, gm_rat, fp.n_rat_odd, rat_cof);
                    }
                }
            }
        }
    }

    uint32_t slot = warp_atomic_alloc(out_count, pass ? 1u : 0u);
    if (pass && slot < fp.max_out) {
        out_cands[slot] = GpuFiltCand{ cand.q_local, cand.i_val, cand.j_val, 0u, rat_cof, 0ull };
    }
}

// Kernel 3B: Exact L1-Broadcast Independent-Width (`NORM_W1`) GPU Homogeneous Side-1 Pre-Filter!
kernel void filter_alg_candidates(
    constant FilterParams &fp [[buffer(0)]],
    device const SpecialQLattice *lattices [[buffer(1)]],
    device const GmPrime *gm_alg [[buffer(2)]],
    device const uint32_t *in_count_ptr [[buffer(3)]],
    device const GpuFiltCand *in_cands [[buffer(4)]],
    device atomic_uint *out_count [[buffer(5)]],
    device GpuFiltCand *out_cands [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint32_t total = min(in_count_ptr[0], fp.max_out);
    bool pass = false;
    GpuFiltCand cand = GpuFiltCand{ 0u, 0, 0u, 0u, 0ull, 0ull };
    uint64_t alg_cof = 0ull;

    if (gid < total) {
        cand = in_cands[gid];
        SpecialQLattice lat = lattices[cand.q_local];

        int64_t a = int64_t(cand.i_val) * lat.u0 + int64_t(cand.j_val) * lat.v0;
        int64_t b = int64_t(cand.i_val) * lat.u1 + int64_t(cand.j_val) * lat.v1;
        if (b != 0) {
            if (b < 0) {
                a = -a;
                b = -b;
            }
            uint64_t bu = uint64_t(b);
            uint64_t a_abs = uint64_t(a < 0 ? -a : a);
            bool a_neg = (a < 0);

            pass = true;
            if (fp.f_fits_gpu != 0u && fp.f_deg <= 5u) {
                bool ovf = false;
                BigU<NORM_W1> acc = eval_homog_bigu<NORM_W1>(fp.f_w, fp.f_neg, fp.f_deg, a_abs, a_neg, bu, ovf);
                if (!ovf) {
                    if (bigu_is_zero<NORM_W1>(acc)) {
                        pass = false;
                    } else {
                        if (lat.is_rat_q == 0u && lat.qs > 2ull) {
                            while (bigu_try_div_odd<NORM_W1>(acc, lat.qs, lat.qs_inv64, lat.qs_lim64)) {}
                        }
                        pass = bigu_filter_cofactor<NORM_W1>(acc, fp, gm_alg, fp.n_alg_odd, alg_cof);
                    }
                }
            }
        }
    }

    uint32_t slot = warp_atomic_alloc(out_count, pass ? 1u : 0u);
    if (pass && slot < fp.max_out) {
        cand.alg_cof = alg_cof;
        out_cands[slot] = cand;
    }
}

// Kernel 5: Stage-5 GPU Batched 2-LP/3-LP Montgomery Brent Pollard's Rho Cofactorizer!
// Runs ONLY on the tiny compacted survivor stream of `filter_alg_candidates`, eliminating ~85-90% of
// rough composite cofactors ON THE 32-CORE GPU and passing exact `(rat_cof, alg_cof)` to CPU!
kernel void filter_cofactors_gpu(
    constant FilterParams &fp [[buffer(0)]],
    device const uint32_t *in_count_ptr [[buffer(1)]],
    device const GpuFiltCand *in_cands [[buffer(2)]],
    device atomic_uint *out_count [[buffer(3)]],
    device GpuFiltCand *out_cands [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint32_t total = min(in_count_ptr[0], fp.max_out);
    bool pass = false;
    GpuFiltCand cand = GpuFiltCand{ 0u, 0, 0u, 0u, 0ull, 0ull };

    if (gid < total) {
        cand = in_cands[gid];
        pass = true;
        if (fp.do_gpu_cof >= 2u) {
            if (cand.rat_cof > fp.lp_bound && !gpu_check_lp_u64(cand.rat_cof, fp.lp_bound, fp.do_gpu_cof)) {
                pass = false;
            }
            if (pass && cand.alg_cof > fp.lp_bound && !gpu_check_lp_u64(cand.alg_cof, fp.lp_bound, fp.do_gpu_cof)) {
                pass = false;
            }
        }
    }

    uint32_t slot = warp_atomic_alloc(out_count, pass ? 1u : 0u);
    if (pass && slot < fp.max_out) {
        out_cands[slot] = cand;
    }
}

// ============================================================================
// Round 24 Frontier 5 — Zero-RAM GPU `[2, 1G]` `G`-Side Targeted Hit-Replay!
//   Reuses `buf_sram_fb` (<= 1M) & `buf_u30_fb` ((1M, 1G], 50.77M odd-packed ideals ALREADY on GPU!)
//   against the tiny `3k..10k` joint survivor stream grouped by `tile_idx`, emitting exact
//   `(surv_idx, prime_r)` divisor hits using 4-cycle pure 32-bit `mu32 = uint32_t(mu64 >> 12)`
//   (`(j * root_ij - i) mod r == 0`) — eliminating `2.8-3.7s` CPU `Bg_strip` AND `185 MB` RAM!
// ============================================================================
struct GReplayParams {
    uint32_t n_primes;
    uint32_t num_tiles;
    uint32_t max_hits;
    uint32_t _pad0;
};

struct GReplaySurv {
    int16_t  i_val;
    uint16_t j_val;
    uint32_t surv_idx;
};

struct GReplayHit {
    uint32_t surv_idx;
    uint32_t prime_r;
};

kernel void g_hit_replay_sram(
    constant GReplayParams &rp         [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeIn *sram_fb    [[buffer(2)]],
    device const uint32_t *tile_off    [[buffer(3)]], // [num_tiles + 1]
    device const GReplaySurv *survs    [[buffer(4)]],
    device atomic_uint *hit_cnt        [[buffer(5)]],
    device GReplayHit *hits_out        [[buffer(6)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t p_idx = tg_pos.x * 256u + tid;
    bool active = (p_idx < rp.n_primes);
    uint32_t r = 3u;
    uint32_t s = 0u;
    uint64_t mu64 = 0ull;
    if (active) {
        FbPrimeIn fp = sram_fb[p_idx];
        r = fp.r;
        s = fp.s;
        if (r < 3u) {
            active = false;
        } else {
            mu64 = u30_barrett_mu(r);
        }
    }

    threadgroup SpecialQLattice tg_lats[8];
    threadgroup uint32_t tg_off[9];
    threadgroup GReplaySurv tg_sv[256];

    for (uint32_t q_base = 0u; q_base < rp.num_tiles; q_base += 8u) {
        uint32_t q_cnt = min(8u, rp.num_tiles - q_base);
        if (tid < q_cnt) {
            tg_lats[tid] = lats[q_base + tid];
        }
        if (tid <= q_cnt) {
            tg_off[tid] = tile_off[q_base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_off[0] == tg_off[q_cnt]) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        uint32_t cu_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t cv_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        bool ok_k[8] = {false, false, false, false, false, false, false, false};

        if (active) {
            for (uint k = 0u; k < q_cnt; k++) {
                if (tg_off[k] == tg_off[k + 1u]) continue;
                SpecialQLattice lat = tg_lats[k];
                if (lat.qs > 1ull && rem_u64_barrett(lat.qs, r, mu64) == 0u) continue;
                uint32_t cu, cv;
                if (s == 0xFFFFFFFFu) {
                    cu = rem_i64_mod_u32_barrett(lat.u1, r, mu64);
                    cv = rem_i64_mod_u32_barrett(lat.v1, r, mu64);
                } else {
                    uint32_t u0m = rem_i64_mod_u32_barrett(lat.u0, r, mu64);
                    uint32_t u1m = rem_i64_mod_u32_barrett(lat.u1, r, mu64);
                    uint32_t u1s = mul_mod_u32_barrett(u1m, s, r, mu64);
                    cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
                    uint32_t v0m = rem_i64_mod_u32_barrett(lat.v0, r, mu64);
                    uint32_t v1m = rem_i64_mod_u32_barrett(lat.v1, r, mu64);
                    uint32_t v1s = mul_mod_u32_barrett(v1m, s, r, mu64);
                    cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                ok_k[k] = true;
            }
        }

        for (uint k = 0u; k < q_cnt; k++) {
            uint32_t s_lo = tg_off[k];
            uint32_t s_hi = tg_off[k + 1u];
            if (s_lo >= s_hi) continue;
            for (uint32_t base = s_lo; base < s_hi; base += 256u) {
                uint32_t clen = min(256u, s_hi - base);
                if (tid < clen) {
                    tg_sv[tid] = survs[base + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && ok_k[k]) {
                    int64_t cu64 = int64_t(cu_arr[k]);
                    int64_t cv64 = int64_t(cv_arr[k]);
                    for (uint32_t c = 0u; c < clen; c++) {
                        GReplaySurv sv = tg_sv[c];
                        int64_t lin = int64_t(sv.i_val) * cu64 + int64_t(sv.j_val) * cv64;
                        if (rem_i64_mod_u32_barrett(lin, r, mu64) == 0u) {
                            uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                            if (pos < rp.max_hits) {
                                hits_out[pos] = GReplayHit { sv.surv_idx, r };
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void g_hit_replay_u30(
    constant GReplayParams &rp         [[buffer(0)]],
    device const SpecialQLattice *lats [[buffer(1)]],
    device const FbPrimeU30 *u30_fb    [[buffer(2)]],
    device const uint32_t *tile_off    [[buffer(3)]], // [num_tiles + 1]
    device const GReplaySurv *survs    [[buffer(4)]],
    device atomic_uint *hit_cnt        [[buffer(5)]],
    device GReplayHit *hits_out        [[buffer(6)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint32_t p_idx = tg_pos.x * 256u + tid;
    bool active = (p_idx < rp.n_primes);
    uint32_t r = 3u;
    uint32_t s = 0u;
    uint64_t mu64 = 0ull;
    uint32_t mu32 = 0u;
    bool fast32 = false;
    if (active) {
        FbPrimeU30 fp = u30_fb[p_idx];
        if (fp.r_dlp == 0u) {
            active = false;
        } else {
            bool u32_mode = (rp._pad0 == 2u);
            bool u31_mode = (rp._pad0 == 1u);
            r = u32_mode ? (((fp.r_dlp & 0x7FFFFFFFu) << 1u) | 1u)
                         : (u31_mode ? (((fp.r_dlp & 0x3FFFFFFFu) << 1u) | 1u)
                                     : (((fp.r_dlp & 0x1FFFFFFFu) << 1u) | 1u));
            s = fp.s;
            if (r < 3u) {
                active = false;
            } else {
                mu64 = u30_barrett_mu(r);
                fast32 = (r > 1100000u && r < (1u << 30));
                mu32 = fast32 ? uint32_t(mu64 >> 12) : 0u;
            }
        }
    }
    uint32_t r2 = r << 1;

    threadgroup SpecialQLattice tg_lats[8];
    threadgroup uint32_t tg_off[9];
    threadgroup uint32_t tg_ij[256]; // packed: low16 = int16 i_val, high16 = uint16 j_val

    for (uint32_t q_base = 0u; q_base < rp.num_tiles; q_base += 8u) {
        uint32_t q_cnt = min(8u, rp.num_tiles - q_base);
        if (tid < q_cnt) {
            tg_lats[tid] = lats[q_base + tid];
        }
        if (tid <= q_cnt) {
            tg_off[tid] = tile_off[q_base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_off[0] == tg_off[q_cnt]) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        uint32_t rij_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint8_t mode_k[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; // 0=skip, 1=normal rij, 2=cu==0 check r|j

        if (active) {
            uint32_t cu_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t cv_arr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t pref[8];
            uint32_t prod = 1u;
            for (uint k = 0u; k < q_cnt; k++) {
                if (tg_off[k] == tg_off[k + 1u]) {
                    pref[k] = prod;
                    continue;
                }
                SpecialQLattice lat = tg_lats[k];
                if (lat.qs > 1ull && rem_u64_barrett(lat.qs, r, mu64) == 0u) {
                    pref[k] = prod;
                    continue;
                }
                uint32_t cu, cv;
                if (s == 0xFFFFFFFFu) {
                    cu = rem_i64_mod_u32_barrett(lat.u1, r, mu64);
                    cv = rem_i64_mod_u32_barrett(lat.v1, r, mu64);
                } else {
                    uint32_t u0m = rem_i64_mod_u32_barrett(lat.u0, r, mu64);
                    uint32_t u1m = rem_i64_mod_u32_barrett(lat.u1, r, mu64);
                    uint32_t u1s = mul_mod_u32_barrett(u1m, s, r, mu64);
                    cu = (u0m >= u1s) ? (u0m - u1s) : (u0m + r - u1s);
                    uint32_t v0m = rem_i64_mod_u32_barrett(lat.v0, r, mu64);
                    uint32_t v1m = rem_i64_mod_u32_barrett(lat.v1, r, mu64);
                    uint32_t v1s = mul_mod_u32_barrett(v1m, s, r, mu64);
                    cv = (v0m >= v1s) ? (v0m - v1s) : (v0m + r - v1s);
                }
                cu_arr[k] = cu;
                cv_arr[k] = cv;
                pref[k] = prod;
                if (cu != 0u) {
                    prod = mul_mod_u32_barrett(prod, cu, r, mu64);
                } else if (!fast32 && r <= 65535u) {
                    mode_k[k] = 2u;
                }
            }
            uint32_t inv_all = mod_inv_u32(prod, r);
            if (inv_all != 0xFFFFFFFFu) {
                uint32_t run_inv = inv_all;
                for (int k = int(q_cnt) - 1; k >= 0; k--) {
                    uint32_t cu = cu_arr[k];
                    if (cu != 0u) {
                        uint32_t cu_inv = mul_mod_u32_barrett(run_inv, pref[k], r, mu64);
                        run_inv = mul_mod_u32_barrett(run_inv, cu, r, mu64);
                        uint32_t cv = cv_arr[k];
                        uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                        rij_arr[k] = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu64);
                        mode_k[k] = 1u;
                    }
                }
            } else {
                for (uint k = 0u; k < q_cnt; k++) {
                    uint32_t cu = cu_arr[k];
                    if (cu != 0u) {
                        uint32_t cu_inv = mod_inv_u32(cu, r);
                        if (cu_inv != 0xFFFFFFFFu) {
                            uint32_t cv = cv_arr[k];
                            uint32_t neg_cv = (cv == 0u) ? 0u : (r - cv);
                            rij_arr[k] = mul_mod_u32_barrett(neg_cv, cu_inv, r, mu64);
                            mode_k[k] = 1u;
                        }
                    }
                }
            }
        }

        for (uint k = 0u; k < q_cnt; k++) {
            uint32_t s_lo = tg_off[k];
            uint32_t s_hi = tg_off[k + 1u];
            if (s_lo >= s_hi) continue;
            uint32_t rij = rij_arr[k];
            uint8_t mk = mode_k[k];
            for (uint32_t base = s_lo; base < s_hi; base += 256u) {
                uint32_t clen = min(256u, s_hi - base);
                if (tid < clen) {
                    GReplaySurv sv = survs[base + tid];
                    tg_ij[tid] = (uint32_t(sv.j_val) << 16u) | uint32_t(uint16_t(sv.i_val));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && mk == 1u) {
                    if (fast32) {
                        uint32_t c = 0u;
                        for (; c + 3u < clen; c += 4u) {
                            uint32_t pk0 = tg_ij[c];
                            uint32_t pk1 = tg_ij[c + 1u];
                            uint32_t pk2 = tg_ij[c + 2u];
                            uint32_t pk3 = tg_ij[c + 3u];

                            uint32_t j0 = pk0 >> 16u;
                            uint32_t i0 = uint32_t(int32_t(int16_t(pk0 & 0xFFFFu)));
                            uint32_t lo0 = j0 * rij;
                            uint32_t hi0 = mulhi(j0, rij);
                            uint32_t q0 = mulhi((hi0 << 12u) | (lo0 >> 20u), mu32);
                            uint32_t d0 = (lo0 - q0 * r) - i0;
                            d0 = (d0 >= r2) ? (d0 - r2) : d0;

                            uint32_t j1 = pk1 >> 16u;
                            uint32_t i1 = uint32_t(int32_t(int16_t(pk1 & 0xFFFFu)));
                            uint32_t lo1 = j1 * rij;
                            uint32_t hi1 = mulhi(j1, rij);
                            uint32_t q1 = mulhi((hi1 << 12u) | (lo1 >> 20u), mu32);
                            uint32_t d1 = (lo1 - q1 * r) - i1;
                            d1 = (d1 >= r2) ? (d1 - r2) : d1;

                            uint32_t j2 = pk2 >> 16u;
                            uint32_t i2 = uint32_t(int32_t(int16_t(pk2 & 0xFFFFu)));
                            uint32_t lo2 = j2 * rij;
                            uint32_t hi2 = mulhi(j2, rij);
                            uint32_t q2 = mulhi((hi2 << 12u) | (lo2 >> 20u), mu32);
                            uint32_t d2 = (lo2 - q2 * r) - i2;
                            d2 = (d2 >= r2) ? (d2 - r2) : d2;

                            uint32_t j3 = pk3 >> 16u;
                            uint32_t i3 = uint32_t(int32_t(int16_t(pk3 & 0xFFFFu)));
                            uint32_t lo3 = j3 * rij;
                            uint32_t hi3 = mulhi(j3, rij);
                            uint32_t q3 = mulhi((hi3 << 12u) | (lo3 >> 20u), mu32);
                            uint32_t d3 = (lo3 - q3 * r) - i3;
                            d3 = (d3 >= r2) ? (d3 - r2) : d3;

                            if (d0 == 0u || d0 == r) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c].surv_idx, r };
                            }
                            if (d1 == 0u || d1 == r) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c + 1u].surv_idx, r };
                            }
                            if (d2 == 0u || d2 == r) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c + 2u].surv_idx, r };
                            }
                            if (d3 == 0u || d3 == r) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c + 3u].surv_idx, r };
                            }
                        }
                        for (; c < clen; c++) {
                            uint32_t pk = tg_ij[c];
                            uint32_t jv = pk >> 16u;
                            uint32_t iv = uint32_t(int32_t(int16_t(pk & 0xFFFFu)));
                            uint32_t lo = jv * rij;
                            uint32_t hi = mulhi(jv, rij);
                            uint32_t qv = mulhi((hi << 12u) | (lo >> 20u), mu32);
                            uint32_t d = (lo - qv * r) - iv;
                            d = (d >= r2) ? (d - r2) : d;
                            if (d == 0u || d == r) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c].surv_idx, r };
                            }
                        }
                    } else {
                        uint64_t rij64 = uint64_t(rij);
                        for (uint32_t c = 0u; c < clen; c++) {
                            uint32_t pk = tg_ij[c];
                            uint32_t jv = pk >> 16u;
                            int64_t iv = int64_t(int16_t(pk & 0xFFFFu));
                            uint32_t neg_i = rem_i64_mod_u32_barrett(-iv, r, mu64);
                            uint64_t val = uint64_t(jv) * rij64 + uint64_t(neg_i);
                            if (rem_u64_barrett(val, r, mu64) == 0u) {
                                uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                                if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c].surv_idx, r };
                            }
                        }
                    }
                } else if (active && mk == 2u) {
                    for (uint32_t c = 0u; c < clen; c++) {
                        uint32_t jv = tg_ij[c] >> 16u;
                        if (rem_u64_barrett(uint64_t(jv), r, mu64) == 0u) {
                            uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                            if (pos < rp.max_hits) hits_out[pos] = GReplayHit { survs[base + c].surv_idx, r };
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
