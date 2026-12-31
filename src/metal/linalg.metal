#include <metal_stdlib>
using namespace metal;

struct LinalgParams {
    uint32_t q[16];     // prime modulus q in little-endian 32-bit limbs (up to 512 bits)
    uint32_t q_inv32;   // (-q[0]^{-1}) mod 2^32
    uint32_t n;         // matrix dimension n x n
    uint32_t num_tg;    // number of threadgroups = ceil(n / 128)
    uint32_t _pad;
};

constant uint LA_TG_SIZE = 128;

#ifdef LINALG_U16_COLS
typedef uint16_t ColIdx;
#else
typedef uint32_t ColIdx;
#endif

#if defined(LINALG_RADIX27) && (LINALG_L == 5)
#define X_STRIDE 6u
#else
#define X_STRIDE LINALG_L
#endif

// Optional Hybrid u16-Hot (< 65536) / u32-Cold (>= 65536) CSR bindings for N > 65536,
// PLUS optional 3-Tier u8-SuperHot (< 256, 1B!) / u16-Warm (< 65536, 2B) / u32-Cold (>= 65536, 4B)
// cutting N=200M, nnz=40B CSR RAM from 160 GB -> ~94 GB (fits completely in 2x M1 Max 106 GB RAM!).
#if defined(LINALG_TIER3_COLS)
#define HYBRID_CSR_PARAMS                                                               \
    , device const uint32_t *pos1_cold_off [[buffer(17)]]                               \
    , device const uint32_t *pos1_cold_col [[buffer(18)]]                               \
    , device const uint32_t *neg1_cold_off [[buffer(19)]]                               \
    , device const uint32_t *neg1_cold_col [[buffer(20)]]                               \
    , device const uint32_t *pos1_hot8_off [[buffer(21)]]                               \
    , device const uint8_t  *pos1_hot8_col [[buffer(22)]]                               \
    , device const uint32_t *neg1_hot8_off [[buffer(23)]]                               \
    , device const uint8_t  *neg1_hot8_col [[buffer(24)]]
#define HYBRID_CSR_FN_PARAMS                                                            \
    , device const uint32_t *pos1_cold_off                                              \
    , device const uint32_t *pos1_cold_col                                              \
    , device const uint32_t *neg1_cold_off                                              \
    , device const uint32_t *neg1_cold_col                                              \
    , device const uint32_t *pos1_hot8_off                                              \
    , device const uint8_t  *pos1_hot8_col                                              \
    , device const uint32_t *neg1_hot8_off                                              \
    , device const uint8_t  *neg1_hot8_col
#define HYBRID_CSR_ARGS                                                                 \
    , pos1_cold_off, pos1_cold_col, neg1_cold_off, neg1_cold_col                        \
    , pos1_hot8_off, pos1_hot8_col, neg1_hot8_off, neg1_hot8_col
#elif defined(LINALG_HYBRID_COLS)
#define HYBRID_CSR_PARAMS                                                               \
    , device const uint32_t *pos1_cold_off [[buffer(17)]]                               \
    , device const uint32_t *pos1_cold_col [[buffer(18)]]                               \
    , device const uint32_t *neg1_cold_off [[buffer(19)]]                               \
    , device const uint32_t *neg1_cold_col [[buffer(20)]]
#define HYBRID_CSR_FN_PARAMS                                                            \
    , device const uint32_t *pos1_cold_off                                              \
    , device const uint32_t *pos1_cold_col                                              \
    , device const uint32_t *neg1_cold_off                                              \
    , device const uint32_t *neg1_cold_col
#define HYBRID_CSR_ARGS , pos1_cold_off, pos1_cold_col, neg1_cold_off, neg1_cold_col
#else
#define HYBRID_CSR_PARAMS
#define HYBRID_CSR_FN_PARAMS
#define HYBRID_CSR_ARGS
#endif

template<uint L>
inline void fq_zero(thread uint32_t *a) {
    #pragma unroll
    for (uint j = 0; j < L; j++) a[j] = 0u;
}

template<uint L>
inline bool fq_is_zero(thread const uint32_t *a) {
    uint32_t acc = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) acc |= a[j];
    return acc == 0u;
}

template<uint L>
inline void fq_load_dev(thread uint32_t *dst, device const uint32_t *src) {
    #pragma unroll
    for (uint j = 0; j < L; j++) dst[j] = src[j];
}

template<uint L>
inline void fq_store_dev(device uint32_t *dst, thread const uint32_t *src) {
    #pragma unroll
    for (uint j = 0; j < L; j++) dst[j] = src[j];
}

// Exact modular addition: a = (a + b) mod q
template<uint L>
inline void fq_add_inplace(thread uint32_t *a, thread const uint32_t *b, constant uint32_t *q) {
    uint32_t s[L];
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t sum = uint64_t(a[j]) + uint64_t(b[j]) + uint64_t(c);
        s[j] = uint32_t(sum);
        c = uint32_t(sum >> 32);
    }
    uint32_t d[L];
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(s[j]) - uint64_t(q[j]) - uint64_t(borrow);
        d[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (c != 0u) || (borrow == 0u);
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        a[j] = use_sub ? d[j] : s[j];
    }
}

// Exact modular subtraction: a = (a - b) mod q
template<uint L>
inline void fq_sub_inplace(thread uint32_t *a, thread const uint32_t *b, constant uint32_t *q) {
    uint32_t d[L];
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(a[j]) - uint64_t(b[j]) - uint64_t(borrow);
        d[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    if (borrow != 0u) {
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t sum = uint64_t(d[j]) + uint64_t(q[j]) + uint64_t(c);
            a[j] = uint32_t(sum);
            c = uint32_t(sum >> 32);
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < L; j++) a[j] = d[j];
    }
}

// Exact modular doubling: a = (2 * a) mod q (zero 64-bit adds!)
template<uint L>
inline void fq_double_inplace(thread uint32_t *a, constant uint32_t *q) {
    uint32_t s[L];
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint32_t v = a[j];
        s[j] = (v << 1) | c;
        c = v >> 31;
    }
    uint32_t d[L];
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(s[j]) - uint64_t(q[j]) - uint64_t(borrow);
        d[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (c != 0u) || (borrow == 0u);
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        a[j] = use_sub ? d[j] : s[j];
    }
}

// Exact modular addition directly from device memory (saves registers!)
template<uint L>
inline void fq_add_dev_inplace(thread uint32_t *a, device const uint32_t *b, constant uint32_t *q) {
    uint32_t s[L];
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t sum = uint64_t(a[j]) + uint64_t(b[j]) + uint64_t(c);
        s[j] = uint32_t(sum);
        c = uint32_t(sum >> 32);
    }
    uint32_t d[L];
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(s[j]) - uint64_t(q[j]) - uint64_t(borrow);
        d[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (c != 0u) || (borrow == 0u);
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        a[j] = use_sub ? d[j] : s[j];
    }
}

// Exact modular subtraction directly from device memory: a = (a - b) mod q
template<uint L>
inline void fq_sub_dev_inplace(thread uint32_t *a, device const uint32_t *b, constant uint32_t *q) {
    uint32_t d[L];
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(a[j]) - uint64_t(b[j]) - uint64_t(borrow);
        d[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    if (borrow != 0u) {
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t sum = uint64_t(d[j]) + uint64_t(q[j]) + uint64_t(c);
            a[j] = uint32_t(sum);
            c = uint32_t(sum >> 32);
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < L; j++) a[j] = d[j];
    }
}

// Lazy unsigned accumulation directly from device memory (pure 32-bit carry, ZERO uint64_t casts!)
template<uint L>
inline void fq_lazy_add_dev(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *xp
) {
    uint32_t a0 = acc[0];
    uint32_t s0 = a0 + xp[0];
    uint32_t c = (s0 < a0) ? 1u : 0u;
    acc[0] = s0;
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint32_t aj = acc[j];
        uint32_t s1 = aj + xp[j];
        uint32_t c1 = (s1 < aj) ? 1u : 0u;
        uint32_t s2 = s1 + c;
        c = c1 + ((s2 < s1) ? 1u : 0u);
        acc[j] = s2;
    }
    acc_hi += c;
}

// Lazy unsigned accumulation from thread registers (used after 2-way MLP prefetching)
template<uint L>
inline void fq_lazy_add_reg(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    thread const uint32_t *xreg
) {
    uint32_t a0 = acc[0];
    uint32_t s0 = a0 + xreg[0];
    uint32_t c = (s0 < a0) ? 1u : 0u;
    acc[0] = s0;
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint32_t aj = acc[j];
        uint32_t s1 = aj + xreg[j];
        uint32_t c1 = (s1 < aj) ? 1u : 0u;
        uint32_t s2 = s1 + c;
        c = c1 + ((s2 < s1) ? 1u : 0u);
        acc[j] = s2;
    }
    acc_hi += c;
}

// Lazy unsigned small-integer multiply-accumulate: acc += mag * xp (ZERO modular reductions!)
template<uint L>
inline void fq_lazy_madd_dev(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *xp,
    uint32_t mag
) {
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t prod = uint64_t(xp[j]) * uint64_t(mag) + uint64_t(acc[j]) + uint64_t(c);
        acc[j] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    acc_hi += c;
}

// Lazy unsigned small-integer multiply-accumulate from registers: acc += mag * xreg
template<uint L>
inline void fq_lazy_madd_reg(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    thread const uint32_t *xreg,
    uint32_t mag
) {
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t prod = uint64_t(xreg[j]) * uint64_t(mag) + uint64_t(acc[j]) + uint64_t(c);
        acc[j] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    acc_hi += c;
}

#if (LINALG_L == 5)
// =========================================================================
// Redundant Radix-2^27 Carry-Free 6-Limb Arithmetic for 160-bit q (L = 5)!
//   Representation: 6 x u32 = 24 bytes (strictly 8-byte aligned -> 3 x uint2!)
//   r[0..4] in [0, 2^27), r[5] in [0, 2^25) => 5*27 + 25 = 160 bits exact.
//   5 free slack bits per limb allow up to 31 carry-free adds before flush:
//     32 * (2^27 - 1) + 31 = 2^32 - 1 (provably zero overflow!).
//   Eliminates the 23-op / 16-cycle serial carry chain in `fq_lazy_add_dev<5>`!
// =========================================================================
inline void r27_unpack_dev_to_u32x5(thread uint32_t *u, device const uint32_t *xp) {
    uint2 v0 = *(device const uint2 *)(xp);
    uint2 v1 = *(device const uint2 *)(xp + 2u);
    uint2 v2 = *(device const uint2 *)(xp + 4u);
    u[0] = v0.x | (v0.y << 27);
    u[1] = (v0.y >> 5) | (v1.x << 22);
    u[2] = (v1.x >> 10) | (v1.y << 17);
    u[3] = (v1.y >> 15) | (v2.x << 12);
    u[4] = (v2.x >> 20) | (v2.y << 7);
}

inline void r27_pack_u32x5_to_dev(device uint32_t *xp, thread const uint32_t *u) {
    uint32_t r0 = u[0] & 0x07FFFFFFu;
    uint32_t r1 = ((u[0] >> 27) | (u[1] << 5)) & 0x07FFFFFFu;
    uint32_t r2 = ((u[1] >> 22) | (u[2] << 10)) & 0x07FFFFFFu;
    uint32_t r3 = ((u[2] >> 17) | (u[3] << 15)) & 0x07FFFFFFu;
    uint32_t r4 = ((u[3] >> 12) | (u[4] << 20)) & 0x07FFFFFFu;
    uint32_t r5 = u[4] >> 7;
    *(device uint2 *)(xp)      = uint2(r0, r1);
    *(device uint2 *)(xp + 2u) = uint2(r2, r3);
    *(device uint2 *)(xp + 4u) = uint2(r4, r5);
}

inline void r27_add_dev(thread uint32_t *racc, device const uint32_t *xp) {
    uint2 v0 = *(device const uint2 *)(xp);
    uint2 v1 = *(device const uint2 *)(xp + 2u);
    uint2 v2 = *(device const uint2 *)(xp + 4u);
    racc[0] += v0.x;
    racc[1] += v0.y;
    racc[2] += v1.x;
    racc[3] += v1.y;
    racc[4] += v2.x;
    racc[5] += v2.y;
}

inline void r27_add2_dev(
    thread uint32_t *racc,
    device const uint32_t *xp0,
    device const uint32_t *xp1
) {
    uint2 a0 = *(device const uint2 *)(xp0);
    uint2 a1 = *(device const uint2 *)(xp0 + 2u);
    uint2 a2 = *(device const uint2 *)(xp0 + 4u);
    uint2 b0 = *(device const uint2 *)(xp1);
    uint2 b1 = *(device const uint2 *)(xp1 + 2u);
    uint2 b2 = *(device const uint2 *)(xp1 + 4u);
    racc[0] += a0.x + b0.x;
    racc[1] += a0.y + b0.y;
    racc[2] += a1.x + b1.x;
    racc[3] += a1.y + b1.y;
    racc[4] += a2.x + b2.x;
    racc[5] += a2.y + b2.y;
}

inline void r27_flush(thread uint32_t *racc, thread uint32_t &r5_hi) {
    uint32_t c = racc[0] >> 27;
    racc[0] &= 0x07FFFFFFu;
    racc[1] += c;
    c = racc[1] >> 27;
    racc[1] &= 0x07FFFFFFu;
    racc[2] += c;
    c = racc[2] >> 27;
    racc[2] &= 0x07FFFFFFu;
    racc[3] += c;
    c = racc[3] >> 27;
    racc[3] &= 0x07FFFFFFu;
    racc[4] += c;
    c = racc[4] >> 27;
    racc[4] &= 0x07FFFFFFu;
    racc[5] += c;
    r5_hi += racc[5] >> 25;
    racc[5] &= 0x01FFFFFFu;
}

inline void r27_to_lazy5(
    thread uint32_t *lazy_acc,
    thread uint32_t &lazy_hi,
    thread const uint32_t *racc,
    uint32_t r5_hi
) {
    lazy_acc[0] = racc[0] | (racc[1] << 27);
    lazy_acc[1] = (racc[1] >> 5) | (racc[2] << 22);
    lazy_acc[2] = (racc[2] >> 10) | (racc[3] << 17);
    lazy_acc[3] = (racc[3] >> 15) | (racc[4] << 12);
    lazy_acc[4] = (racc[4] >> 20) | (racc[5] << 7);
    lazy_hi = r5_hi;
}
#endif

template<uint L>
inline void xvec_load_u32(thread uint32_t *dst, device const uint32_t *src) {
#if defined(LINALG_RADIX27) && (LINALG_L == 5)
    r27_unpack_dev_to_u32x5(dst, src);
#else
    fq_load_dev<L>(dst, src);
#endif
}

template<uint L>
inline void xvec_store_u32(device uint32_t *dst, thread const uint32_t *src) {
#if defined(LINALG_RADIX27) && (LINALG_L == 5)
    r27_pack_u32x5_to_dev(dst, src);
#else
    fq_store_dev<L>(dst, src);
#endif
}

// Round 12 #6c: Row-SoA 20B (`x[(row * L + limb) * B + col]`) unit-stride coalesced helpers!
// For B=16, L=5: all 16 lanes access ONE exact 64B cache line per limb (5 x 64B = 320B/row,
// -16.7% DRAM/SLC traffic & -16.7% vector RAM vs 24B R27, and 100% unit-stride vs stride-20B AoS!).
template<uint L, uint B>
inline void xvec_load_rc(thread uint32_t *dst, device const uint32_t *base, uint row, uint col) {
#if defined(LINALG_SOA_VEC)
    #pragma unroll
    for (uint j = 0u; j < L; j++) dst[j] = base[(row * L + j) * B + col];
#else
    xvec_load_u32<L>(dst, base + (row * B + col) * X_STRIDE);
#endif
}

template<uint L, uint B>
inline void xvec_store_rc(device uint32_t *base, uint row, uint col, thread const uint32_t *src) {
#if defined(LINALG_SOA_VEC)
    #pragma unroll
    for (uint j = 0u; j < L; j++) base[(row * L + j) * B + col] = src[j];
#else
    xvec_store_u32<L>(base + (row * B + col) * X_STRIDE, src);
#endif
}

template<uint L, uint B>
inline void fq_lazy_add_rc(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *base,
    uint row,
    uint col
) {
#if defined(LINALG_SOA_VEC)
    uint32_t a0 = acc[0];
    uint32_t s0 = a0 + base[(row * L) * B + col];
    uint32_t c = (s0 < a0) ? 1u : 0u;
    acc[0] = s0;
    #pragma unroll
    for (uint j = 1u; j < L; j++) {
        uint32_t aj = acc[j];
        uint32_t s1 = aj + base[(row * L + j) * B + col];
        uint32_t c1 = (s1 < aj) ? 1u : 0u;
        uint32_t s2 = s1 + c;
        c = c1 + ((s2 < s1) ? 1u : 0u);
        acc[j] = s2;
    }
    acc_hi += c;
#else
    fq_lazy_add_dev<L>(acc, acc_hi, base + (row * B + col) * L);
#endif
}

template<uint L, uint B>
inline void fq_lazy_madd_rc(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *base,
    uint row,
    uint col,
    uint32_t mag
) {
#if defined(LINALG_SOA_VEC)
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0u; j < L; j++) {
        uint64_t prod = uint64_t(base[(row * L + j) * B + col]) * uint64_t(mag) + uint64_t(acc[j]) + uint64_t(c);
        acc[j] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    acc_hi += c;
#else
    fq_lazy_madd_dev<L>(acc, acc_hi, base + (row * B + col) * L, mag);
#endif
}

#if (LINALG_L == 5)
template<uint B>
inline void r27_add_soa20_rc(
    thread uint32_t *racc,
    device const uint32_t *base,
    uint row,
    uint col
) {
    uint r5 = row * 5u;
    uint32_t u0 = base[(r5 + 0u) * B + col];
    uint32_t u1 = base[(r5 + 1u) * B + col];
    uint32_t u2 = base[(r5 + 2u) * B + col];
    uint32_t u3 = base[(r5 + 3u) * B + col];
    uint32_t u4 = base[(r5 + 4u) * B + col];
    racc[0] += u0 & 0x07FFFFFFu;
    racc[1] += ((u0 >> 27) | (u1 << 5)) & 0x07FFFFFFu;
    racc[2] += ((u1 >> 22) | (u2 << 10)) & 0x07FFFFFFu;
    racc[3] += ((u2 >> 17) | (u3 << 15)) & 0x07FFFFFFu;
    racc[4] += ((u3 >> 12) | (u4 << 20)) & 0x07FFFFFFu;
    racc[5] += u4 >> 7;
}
#endif

// Single-limb Montgomery REDC: reduces unreduced (L+1)-limb accumulator `acc < 2^32 * q`
// into exact `out = acc * 2^{-32} mod q` in `[0, q)` using ONLY L 32-bit multiplies ONCE per row!
template<uint L>
inline void fq_redc1(
    thread uint32_t *out,
    thread const uint32_t *acc,
    uint32_t acc_hi,
    constant uint32_t *q,
    uint32_t q_inv32
) {
    uint32_t m = acc[0] * q_inv32;
    uint64_t p0 = uint64_t(m) * uint64_t(q[0]) + uint64_t(acc[0]);
    uint32_t c = uint32_t(p0 >> 32);
    uint32_t t[L];
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint64_t prod = uint64_t(m) * uint64_t(q[j]) + uint64_t(acc[j]) + uint64_t(c);
        t[j - 1] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    uint64_t top = uint64_t(acc_hi) + uint64_t(c);
    t[L - 1] = uint32_t(top);
    uint32_t hi = uint32_t(top >> 32);

    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q[j]) - uint64_t(borrow);
        out[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (hi != 0u) || (borrow == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

// Exact 32-bit CIOS Montgomery multiplication from registers: out = a * b * R^{-1} mod q
template<uint L>
inline void fq_mul_cios_reg(
    thread uint32_t *out,
    thread const uint32_t *a,
    thread const uint32_t *b,
    constant uint32_t *q,
    uint32_t q_inv32
) {
    uint32_t t[L + 2];
    #pragma unroll
    for (uint j = 0; j < L + 2; j++) t[j] = 0u;

    #pragma unroll
    for (uint i = 0; i < L; i++) {
        uint32_t ai = a[i];
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t prod = uint64_t(ai) * uint64_t(b[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top1 = uint64_t(t[L]) + uint64_t(c);
        t[L] = uint32_t(top1);
        t[L + 1] = uint32_t(top1 >> 32);

        uint32_t m = t[0] * q_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(q[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1; j < L; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(q[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[L]) + uint64_t(c);
        t[L - 1] = uint32_t(top2);
        t[L] = t[L + 1] + uint32_t(top2 >> 32);
    }

    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q[j]) - uint64_t(borrow);
        out[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (borrow == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

// Exact 32-bit CIOS Montgomery multiplication: out = a * b * R^{-1} mod q
template<uint L>
inline void fq_mul_cios(
    thread uint32_t *out,
    thread const uint32_t *a,
    device const uint32_t *b,
    constant uint32_t *q,
    uint32_t q_inv32
) {
    uint32_t t[L + 2];
    #pragma unroll
    for (uint j = 0; j < L + 2; j++) t[j] = 0u;

    #pragma unroll
    for (uint i = 0; i < L; i++) {
        uint32_t ai = a[i];
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t prod = uint64_t(ai) * uint64_t(b[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top1 = uint64_t(t[L]) + uint64_t(c);
        t[L] = uint32_t(top1);
        t[L + 1] = uint32_t(top1 >> 32);

        uint32_t m = t[0] * q_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(q[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1; j < L; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(q[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[L]) + uint64_t(c);
        t[L - 1] = uint32_t(top2);
        t[L] = t[L + 1] + uint32_t(top2 >> 32);
    }

    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q[j]) - uint64_t(borrow);
        out[j] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (borrow == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

// Generic single-column SpMV core for stride `B` (B=1 scalar/Horner, B=4 Block-4, B=8 Block-8)!
// Uses lazy unreduced accumulation for ALL `±1` and `±2..±127` entries (ZERO per-entry mod reductions!),
// reducing ONCE per row via 1-limb Montgomery REDC (`* 2^{-32}`), canceled identically by `diag` (`* 2^{+32}`)!
template<uint L, uint B>
inline void spmv_row_strided_acc(
    uint r,
    uint col,
    constant LinalgParams &params,
    device const uint32_t *pos1_off,
    device const ColIdx *pos1_col,
    device const uint32_t *neg1_off,
    device const ColIdx *neg1_col,
    device const uint32_t *small_off,
    device const uint32_t *small_ent,
    device const uint32_t *oth_off,
    device const uint32_t *oth_col,
    device const uint32_t *oth_val,
    device const uint32_t *diag,
    device const uint32_t *x_in,
    thread uint32_t *res_out
    HYBRID_CSR_FN_PARAMS
) {
#if defined(LINALG_RADIX27) && (LINALG_L == 5)
    // Carry-free Radix-2^27 6-limb SpMV: 6 independent 32-bit adds + 3 x uint2 loads per entry,
    // flushed once every 30 entries (3.8x fewer ALU ops, 32x shorter dependency chain)!
    uint32_t racc[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t r5_hi = 0u;

#ifdef LINALG_TIER3_COLS
    uint p8_start = pos1_hot8_off[r];
    uint p8_end = pos1_hot8_off[r + 1];
    for (uint cs = p8_start; cs < p8_end; cs += 30u) {
        uint ce = min(cs + 30u, p8_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = uint(pos1_hot8_col[idx]);
            uint c1 = uint(pos1_hot8_col[idx + 1u]);
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = uint(pos1_hot8_col[idx]);
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#endif
    uint p_start = pos1_off[r];
    uint p_end = pos1_off[r + 1];
    for (uint cs = p_start; cs < p_end; cs += 30u) {
        uint ce = min(cs + 30u, p_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = uint(pos1_col[idx]);
            uint c1 = uint(pos1_col[idx + 1u]);
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = uint(pos1_col[idx]);
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#ifdef LINALG_HYBRID_COLS
    uint pc_start = pos1_cold_off[r];
    uint pc_end = pos1_cold_off[r + 1];
    for (uint cs = pc_start; cs < pc_end; cs += 30u) {
        uint ce = min(cs + 30u, pc_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = pos1_cold_col[idx];
            uint c1 = pos1_cold_col[idx + 1u];
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = pos1_cold_col[idx];
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#endif
    uint32_t lazy_acc[L];
    uint32_t lazy_hi;
    r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);

    uint s_start = small_off[r];
    uint s_end = small_off[r + 1];
    for (uint idx = s_start; idx < s_end; idx++) {
        uint packed = small_ent[idx];
        int sv = int(int8_t(packed & 0xFFu));
        if (sv > 0) {
            uint c = packed >> 8;
            uint32_t xreg[L];
            r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
            fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, xreg, uint32_t(sv));
        }
    }
    uint32_t acc[L];
    fq_redc1<L>(acc, lazy_acc, lazy_hi, params.q, params.q_inv32);

    #pragma unroll
    for (uint j = 0; j < 6u; j++) racc[j] = 0u;
    r5_hi = 0u;
#ifdef LINALG_TIER3_COLS
    uint n8_start = neg1_hot8_off[r];
    uint n8_end = neg1_hot8_off[r + 1];
    for (uint cs = n8_start; cs < n8_end; cs += 30u) {
        uint ce = min(cs + 30u, n8_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = uint(neg1_hot8_col[idx]);
            uint c1 = uint(neg1_hot8_col[idx + 1u]);
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = uint(neg1_hot8_col[idx]);
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#endif
    uint n_start = neg1_off[r];
    uint n_end = neg1_off[r + 1];
    for (uint cs = n_start; cs < n_end; cs += 30u) {
        uint ce = min(cs + 30u, n_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = uint(neg1_col[idx]);
            uint c1 = uint(neg1_col[idx + 1u]);
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = uint(neg1_col[idx]);
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#ifdef LINALG_HYBRID_COLS
    uint nc_start = neg1_cold_off[r];
    uint nc_end = neg1_cold_off[r + 1];
    for (uint cs = nc_start; cs < nc_end; cs += 30u) {
        uint ce = min(cs + 30u, nc_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = neg1_cold_col[idx];
            uint c1 = neg1_cold_col[idx + 1u];
            r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
        }
        if (idx < ce) {
            uint c = neg1_cold_col[idx];
            r27_add_dev(racc, x_in + (c * B + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
#endif
    r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    for (uint idx = s_start; idx < s_end; idx++) {
        uint packed = small_ent[idx];
        int sv = int(int8_t(packed & 0xFFu));
        if (sv < 0) {
            uint c = packed >> 8;
            uint32_t xreg[L];
            r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
            fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, xreg, uint32_t(-sv));
        }
    }
    uint32_t neg_red[L];
    fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
    fq_sub_inplace<L>(acc, neg_red, params.q);

    uint o_start = oth_off[r];
    uint o_end = oth_off[r + 1];
    for (uint idx = o_start; idx < o_end; idx++) {
        uint c = oth_col[idx];
        uint32_t val[L];
        uint32_t xreg[L];
        uint32_t prod[L];
        fq_load_dev<L>(val, oth_val + idx * L);
        r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
        fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
        fq_add_inplace<L>(acc, prod, params.q);
    }

    fq_mul_cios<L>(res_out, acc, diag + r * L, params.q, params.q_inv32);
#else
    // Native 32-bit sequential single-accumulator lazy SpMV (Apple Silicon GPU ALUs are 32-bit;
    // reusing ONE `uint32_t lazy_acc[L] + lazy_hi` halves register pressure vs dual accumulators!)
    uint32_t lazy_acc[L];
    uint32_t lazy_hi = 0u;
    fq_zero<L>(lazy_acc);

#ifdef LINALG_TIER3_COLS
    uint idx_p8 = pos1_hot8_off[r];
    uint p8_end = pos1_hot8_off[r + 1];
    for (; idx_p8 + 1u < p8_end; idx_p8 += 2u) {
        uint c0 = uint(pos1_hot8_col[idx_p8]);
        uint c1 = uint(pos1_hot8_col[idx_p8 + 1u]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c0 * B + col) * L);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c1 * B + col) * L);
    }
    if (idx_p8 < p8_end) {
        uint c = uint(pos1_hot8_col[idx_p8]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#endif
    uint p_start = pos1_off[r];
    uint p_end = pos1_off[r + 1];
    uint idx_p = p_start;
    for (; idx_p + 1u < p_end; idx_p += 2u) {
        uint c0 = uint(pos1_col[idx_p]);
        uint c1 = uint(pos1_col[idx_p + 1u]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c0 * B + col) * L);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c1 * B + col) * L);
    }
    if (idx_p < p_end) {
        uint c = uint(pos1_col[idx_p]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#ifdef LINALG_HYBRID_COLS
    uint pc_start = pos1_cold_off[r];
    uint pc_end = pos1_cold_off[r + 1];
    for (uint idx = pc_start; idx < pc_end; idx++) {
        uint c = pos1_cold_col[idx];
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#endif
    uint s_start = small_off[r];
    uint s_end = small_off[r + 1];
    for (uint idx = s_start; idx < s_end; idx++) {
        uint packed = small_ent[idx];
        int sv = int(int8_t(packed & 0xFFu));
        if (sv > 0) {
            uint c = packed >> 8;
            fq_lazy_madd_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L, uint32_t(sv));
        }
    }
    uint32_t acc[L];
    fq_redc1<L>(acc, lazy_acc, lazy_hi, params.q, params.q_inv32);

    fq_zero<L>(lazy_acc);
    lazy_hi = 0u;
#ifdef LINALG_TIER3_COLS
    uint idx_n8 = neg1_hot8_off[r];
    uint n8_end = neg1_hot8_off[r + 1];
    for (; idx_n8 + 1u < n8_end; idx_n8 += 2u) {
        uint c0 = uint(neg1_hot8_col[idx_n8]);
        uint c1 = uint(neg1_hot8_col[idx_n8 + 1u]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c0 * B + col) * L);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c1 * B + col) * L);
    }
    if (idx_n8 < n8_end) {
        uint c = uint(neg1_hot8_col[idx_n8]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#endif
    uint n_start = neg1_off[r];
    uint n_end = neg1_off[r + 1];
    uint idx_n = n_start;
    for (; idx_n + 1u < n_end; idx_n += 2u) {
        uint c0 = uint(neg1_col[idx_n]);
        uint c1 = uint(neg1_col[idx_n + 1u]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c0 * B + col) * L);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c1 * B + col) * L);
    }
    if (idx_n < n_end) {
        uint c = uint(neg1_col[idx_n]);
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#ifdef LINALG_HYBRID_COLS
    uint nc_start = neg1_cold_off[r];
    uint nc_end = neg1_cold_off[r + 1];
    for (uint idx = nc_start; idx < nc_end; idx++) {
        uint c = neg1_cold_col[idx];
        fq_lazy_add_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L);
    }
#endif
    for (uint idx = s_start; idx < s_end; idx++) {
        uint packed = small_ent[idx];
        int sv = int(int8_t(packed & 0xFFu));
        if (sv < 0) {
            uint c = packed >> 8;
            fq_lazy_madd_dev<L>(lazy_acc, lazy_hi, x_in + (c * B + col) * L, uint32_t(-sv));
        }
    }
    uint32_t neg_red[L];
    fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
    fq_sub_inplace<L>(acc, neg_red, params.q);

    // General entries (pre-scaled by `2^{-32} * R_gpu mod q` so CIOS result matches `acc`!)
    uint o_start = oth_off[r];
    uint o_end = oth_off[r + 1];
    for (uint idx = o_start; idx < o_end; idx++) {
        uint c = oth_col[idx];
        uint32_t val[L];
        uint32_t xreg[L];
        uint32_t prod[L];
        fq_load_dev<L>(val, oth_val + idx * L);
        fq_load_dev<L>(xreg, x_in + (c * B + col) * L);
        fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
        fq_add_inplace<L>(acc, prod, params.q);
    }

    // `diag` is pre-scaled by `2^{+32} * R_gpu mod q`, canceling `2^{-32}` identically!
    fq_mul_cios<L>(res_out, acc, diag + r * L, params.q, params.q_inv32);
#endif
}

#ifdef LINALG_TILED_STRIPE2D
// =========================================================================
// 2D Vertical-Stripe SLC-Locked Cache-Tiled u8/u16 SpMV Core (with Fused 2-Stripe)!
//   Supports single-stripe (`stripe_b == 0xFFFFu`, including DCSR active-row compaction)
//   AND fused 2-stripe (`stripe_b < 0xFFFFu`, `41.9 MB < 48 MB` SLC on M1 Max, cutting `x_out`
//   DRAM read-modify-write traffic by -57% and halving `fq_redc1` calls with ZERO extra CSR RAM!).
//   pass_mode bits: 1 = IS_FIRST (init acc=0), 2 = DO_EXTRA (hot8+small+other), 4 = IS_LAST (* diag)
// =========================================================================
template<uint L, uint B>
inline void spmv_row_tiled_stripe_pass(
    uint r,
    uint col,
    uint stripe_a,
    uint stripe_b,
    uint stripe_w,
    uint pass_mode,
    constant LinalgParams &params,
    device const uint32_t *stripe_pos1_off,
    device const uint16_t *pos1_col,
    device const uint32_t *stripe_neg1_off,
    device const uint16_t *neg1_col,
    device const uint32_t *pos1_hot8_off,
    device const uint8_t  *pos1_hot8_col,
    device const uint32_t *neg1_hot8_off,
    device const uint8_t  *neg1_hot8_col,
    device const uint32_t *small_off,
    device const uint32_t *small_ent,
    device const uint32_t *oth_off,
    device const uint32_t *oth_col,
    device const uint32_t *oth_val,
    device const uint32_t *diag,
    device const uint32_t *x_in,
    device uint32_t *x_out
) {
    uint stride_n = params.n + 1u;
    uint off_a = stripe_a * stride_n;
    uint pa_start = stripe_pos1_off[off_a + r];
    uint pa_end   = stripe_pos1_off[off_a + r + 1u];
    uint na_start = stripe_neg1_off[off_a + r];
    uint na_end   = stripe_neg1_off[off_a + r + 1u];

    bool has_b = (stripe_b != 0xFFFFu);
    uint pb_start = 0u, pb_end = 0u, nb_start = 0u, nb_end = 0u;
    if (has_b) {
        uint off_b = stripe_b * stride_n;
        pb_start = stripe_pos1_off[off_b + r];
        pb_end   = stripe_pos1_off[off_b + r + 1u];
        nb_start = stripe_neg1_off[off_b + r];
        nb_end   = stripe_neg1_off[off_b + r + 1u];
    }
    bool has_pos = (pa_start < pa_end) || (pb_start < pb_end);
    bool has_neg = (na_start < na_end) || (nb_start < nb_end);
    bool has_stripe = has_pos || has_neg;
    bool do_extra = (pass_mode & 2u) != 0u;
    if (!has_stripe && pass_mode == 0u) {
        return;
    }

    device const uint32_t *x_sa = x_in + (ulong(stripe_a) * ulong(stripe_w) * ulong(B)) * ulong(X_STRIDE);
    device const uint32_t *x_sb = has_b ? (x_in + (ulong(stripe_b) * ulong(stripe_w) * ulong(B)) * ulong(X_STRIDE)) : x_sa;
    uint32_t delta[L];

    if (has_stripe || do_extra) {
#if defined(LINALG_RADIX27) && (LINALG_L == 5)
        uint32_t racc[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t r5_hi = 0u;

        if (do_extra) {
            uint p8_start = pos1_hot8_off[r];
            uint p8_end = pos1_hot8_off[r + 1];
            for (uint cs = p8_start; cs < p8_end; cs += 30u) {
                uint ce = min(cs + 30u, p8_end);
                uint idx = cs;
                for (; idx + 1u < ce; idx += 2u) {
                    uint c0 = uint(pos1_hot8_col[idx]);
                    uint c1 = uint(pos1_hot8_col[idx + 1u]);
                    r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
                }
                if (idx < ce) {
                    uint c = uint(pos1_hot8_col[idx]);
                    r27_add_dev(racc, x_in + (c * B + col) * 6u);
                }
                r27_flush(racc, r5_hi);
            }
        }
        for (uint cs = pa_start; cs < pa_end; cs += 30u) {
            uint ce = min(cs + 30u, pa_end);
            uint idx = cs;
            for (; idx + 1u < ce; idx += 2u) {
                uint c0 = uint(pos1_col[idx]);
                uint c1 = uint(pos1_col[idx + 1u]);
                r27_add2_dev(racc, x_sa + (c0 * B + col) * 6u, x_sa + (c1 * B + col) * 6u);
            }
            if (idx < ce) {
                uint c_loc = uint(pos1_col[idx]);
                r27_add_dev(racc, x_sa + (c_loc * B + col) * 6u);
            }
            r27_flush(racc, r5_hi);
        }
        for (uint cs = pb_start; cs < pb_end; cs += 30u) {
            uint ce = min(cs + 30u, pb_end);
            uint idx = cs;
            for (; idx + 1u < ce; idx += 2u) {
                uint c0 = uint(pos1_col[idx]);
                uint c1 = uint(pos1_col[idx + 1u]);
                r27_add2_dev(racc, x_sb + (c0 * B + col) * 6u, x_sb + (c1 * B + col) * 6u);
            }
            if (idx < ce) {
                uint c_loc = uint(pos1_col[idx]);
                r27_add_dev(racc, x_sb + (c_loc * B + col) * 6u);
            }
            r27_flush(racc, r5_hi);
        }
        uint32_t lazy_acc[L];
        uint32_t lazy_hi;
        r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
        if (do_extra) {
            uint s_start = small_off[r];
            uint s_end = small_off[r + 1];
            for (uint idx = s_start; idx < s_end; idx++) {
                uint packed = small_ent[idx];
                int sv = int(int8_t(packed & 0xFFu));
                if (sv > 0) {
                    uint c = packed >> 8;
                    uint32_t xreg[L];
                    r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
                    fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, xreg, uint32_t(sv));
                }
            }
        }
        fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);

        #pragma unroll
        for (uint j = 0; j < 6u; j++) racc[j] = 0u;
        r5_hi = 0u;
        if (do_extra) {
            uint n8_start = neg1_hot8_off[r];
            uint n8_end = neg1_hot8_off[r + 1];
            for (uint cs = n8_start; cs < n8_end; cs += 30u) {
                uint ce = min(cs + 30u, n8_end);
                uint idx = cs;
                for (; idx + 1u < ce; idx += 2u) {
                    uint c0 = uint(neg1_hot8_col[idx]);
                    uint c1 = uint(neg1_hot8_col[idx + 1u]);
                    r27_add2_dev(racc, x_in + (c0 * B + col) * 6u, x_in + (c1 * B + col) * 6u);
                }
                if (idx < ce) {
                    uint c = uint(neg1_hot8_col[idx]);
                    r27_add_dev(racc, x_in + (c * B + col) * 6u);
                }
                r27_flush(racc, r5_hi);
            }
        }
        for (uint cs = na_start; cs < na_end; cs += 30u) {
            uint ce = min(cs + 30u, na_end);
            uint idx = cs;
            for (; idx + 1u < ce; idx += 2u) {
                uint c0 = uint(neg1_col[idx]);
                uint c1 = uint(neg1_col[idx + 1u]);
                r27_add2_dev(racc, x_sa + (c0 * B + col) * 6u, x_sa + (c1 * B + col) * 6u);
            }
            if (idx < ce) {
                uint c_loc = uint(neg1_col[idx]);
                r27_add_dev(racc, x_sa + (c_loc * B + col) * 6u);
            }
            r27_flush(racc, r5_hi);
        }
        for (uint cs = nb_start; cs < nb_end; cs += 30u) {
            uint ce = min(cs + 30u, nb_end);
            uint idx = cs;
            for (; idx + 1u < ce; idx += 2u) {
                uint c0 = uint(neg1_col[idx]);
                uint c1 = uint(neg1_col[idx + 1u]);
                r27_add2_dev(racc, x_sb + (c0 * B + col) * 6u, x_sb + (c1 * B + col) * 6u);
            }
            if (idx < ce) {
                uint c_loc = uint(neg1_col[idx]);
                r27_add_dev(racc, x_sb + (c_loc * B + col) * 6u);
            }
            r27_flush(racc, r5_hi);
        }
        r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
        if (do_extra) {
            uint s_start = small_off[r];
            uint s_end = small_off[r + 1];
            for (uint idx = s_start; idx < s_end; idx++) {
                uint packed = small_ent[idx];
                int sv = int(int8_t(packed & 0xFFu));
                if (sv < 0) {
                    uint c = packed >> 8;
                    uint32_t xreg[L];
                    r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
                    fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, xreg, uint32_t(-sv));
                }
            }
        }
        uint32_t neg_red[L];
        fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
        fq_sub_inplace<L>(delta, neg_red, params.q);

        if (do_extra) {
            uint o_start = oth_off[r];
            uint o_end = oth_off[r + 1];
            for (uint idx = o_start; idx < o_end; idx++) {
                uint c = oth_col[idx];
                uint32_t val[L];
                uint32_t xreg[L];
                uint32_t prod[L];
                fq_load_dev<L>(val, oth_val + idx * L);
                r27_unpack_dev_to_u32x5(xreg, x_in + (c * B + col) * 6u);
                fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
                fq_add_inplace<L>(delta, prod, params.q);
            }
        }
#elif defined(LINALG_SOA_R27) && (LINALG_L == 5)
        // Round 12 #6c: Row-SoA 20B (5 x 64B unit-stride coalesced) -> Register-Unpack Radix-2^27!
        if (has_pos || do_extra) {
            uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
            uint32_t r5_hi = 0u;
            if (do_extra) {
                uint p8_s = pos1_hot8_off[r], p8_e = pos1_hot8_off[r + 1];
                for (uint cs = p8_s; cs < p8_e; cs += 30u) {
                    uint ce = min(cs + 30u, p8_e);
                    for (uint idx = cs; idx < ce; idx++) {
                        r27_add_soa20_rc<B>(racc, x_in, uint(pos1_hot8_col[idx]), col);
                    }
                    r27_flush(racc, r5_hi);
                }
            }
            for (uint cs = pa_start; cs < pa_end; cs += 30u) {
                uint ce = min(cs + 30u, pa_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sa, uint(pos1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
            for (uint cs = pb_start; cs < pb_end; cs += 30u) {
                uint ce = min(cs + 30u, pb_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sb, uint(pos1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
            uint32_t lazy_acc[L];
            uint32_t lazy_hi;
            r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
            if (do_extra) {
                uint s_start = small_off[r], s_end = small_off[r + 1];
                for (uint idx = s_start; idx < s_end; idx++) {
                    uint packed = small_ent[idx];
                    int sv = int(int8_t(packed & 0xFFu));
                    if (sv > 0) {
                        fq_lazy_madd_rc<L, B>(lazy_acc, lazy_hi, x_in, packed >> 8, col, uint32_t(sv));
                    }
                }
            }
            fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);
        } else {
            fq_zero<L>(delta);
        }
        if (has_neg || do_extra) {
            uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
            uint32_t r5_hi = 0u;
            if (do_extra) {
                uint n8_s = neg1_hot8_off[r], n8_e = neg1_hot8_off[r + 1];
                for (uint cs = n8_s; cs < n8_e; cs += 30u) {
                    uint ce = min(cs + 30u, n8_e);
                    for (uint idx = cs; idx < ce; idx++) {
                        r27_add_soa20_rc<B>(racc, x_in, uint(neg1_hot8_col[idx]), col);
                    }
                    r27_flush(racc, r5_hi);
                }
            }
            for (uint cs = na_start; cs < na_end; cs += 30u) {
                uint ce = min(cs + 30u, na_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sa, uint(neg1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
            for (uint cs = nb_start; cs < nb_end; cs += 30u) {
                uint ce = min(cs + 30u, nb_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sb, uint(neg1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
            uint32_t lazy_acc[L];
            uint32_t lazy_hi;
            r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
            if (do_extra) {
                uint s_start = small_off[r], s_end = small_off[r + 1];
                for (uint idx = s_start; idx < s_end; idx++) {
                    uint packed = small_ent[idx];
                    int sv = int(int8_t(packed & 0xFFu));
                    if (sv < 0) {
                        fq_lazy_madd_rc<L, B>(lazy_acc, lazy_hi, x_in, packed >> 8, col, uint32_t(-sv));
                    }
                }
            }
            uint32_t neg_red[L];
            fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
            fq_sub_inplace<L>(delta, neg_red, params.q);
        }
        if (do_extra) {
            uint o_start = oth_off[r], o_end = oth_off[r + 1];
            for (uint idx = o_start; idx < o_end; idx++) {
                uint c = oth_col[idx];
                uint32_t val[L], xreg[L], prod[L];
                fq_load_dev<L>(val, oth_val + idx * L);
                xvec_load_rc<L, B>(xreg, x_in, c, col);
                fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
                fq_add_inplace<L>(delta, prod, params.q);
            }
        }
#else
        // Native 32-bit sequential single-accumulator lazy SpMV with fused 2-stripe & empty-side REDC skip!
        if (has_pos || do_extra) {
            uint32_t lazy_acc[L];
            uint32_t lazy_hi = 0u;
            fq_zero<L>(lazy_acc);

            if (do_extra) {
                uint idx = pos1_hot8_off[r];
                uint p8_end = pos1_hot8_off[r + 1];
                for (; idx + 1u < p8_end; idx += 2u) {
                    uint c0 = uint(pos1_hot8_col[idx]);
                    uint c1 = uint(pos1_hot8_col[idx + 1u]);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c0, col);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c1, col);
                }
                if (idx < p8_end) {
                    uint c = uint(pos1_hot8_col[idx]);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c, col);
                }
            }
            uint idx_p = pa_start;
            for (; idx_p + 1u < pa_end; idx_p += 2u) {
                uint c0 = uint(pos1_col[idx_p]);
                uint c1 = uint(pos1_col[idx_p + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c1, col);
            }
            if (idx_p < pa_end) {
                uint c_loc = uint(pos1_col[idx_p]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c_loc, col);
            }
            uint idx_pb = pb_start;
            for (; idx_pb + 1u < pb_end; idx_pb += 2u) {
                uint c0 = uint(pos1_col[idx_pb]);
                uint c1 = uint(pos1_col[idx_pb + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c1, col);
            }
            if (idx_pb < pb_end) {
                uint c_loc = uint(pos1_col[idx_pb]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c_loc, col);
            }
            if (do_extra) {
                uint s_start = small_off[r];
                uint s_end = small_off[r + 1];
                for (uint idx = s_start; idx < s_end; idx++) {
                    uint packed = small_ent[idx];
                    int sv = int(int8_t(packed & 0xFFu));
                    if (sv > 0) {
                        uint c = packed >> 8;
                        fq_lazy_madd_rc<L, B>(lazy_acc, lazy_hi, x_in, c, col, uint32_t(sv));
                    }
                }
            }
            fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);
        } else {
            fq_zero<L>(delta);
        }

        if (has_neg || do_extra) {
            uint32_t lazy_acc[L];
            uint32_t lazy_hi = 0u;
            fq_zero<L>(lazy_acc);
            if (do_extra) {
                uint idx = neg1_hot8_off[r];
                uint n8_end = neg1_hot8_off[r + 1];
                for (; idx + 1u < n8_end; idx += 2u) {
                    uint c0 = uint(neg1_hot8_col[idx]);
                    uint c1 = uint(neg1_hot8_col[idx + 1u]);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c0, col);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c1, col);
                }
                if (idx < n8_end) {
                    uint c = uint(neg1_hot8_col[idx]);
                    fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_in, c, col);
                }
            }
            uint idx_n = na_start;
            for (; idx_n + 1u < na_end; idx_n += 2u) {
                uint c0 = uint(neg1_col[idx_n]);
                uint c1 = uint(neg1_col[idx_n + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c1, col);
            }
            if (idx_n < na_end) {
                uint c_loc = uint(neg1_col[idx_n]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c_loc, col);
            }
            uint idx_nb = nb_start;
            for (; idx_nb + 1u < nb_end; idx_nb += 2u) {
                uint c0 = uint(neg1_col[idx_nb]);
                uint c1 = uint(neg1_col[idx_nb + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c1, col);
            }
            if (idx_nb < nb_end) {
                uint c_loc = uint(neg1_col[idx_nb]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c_loc, col);
            }
            if (do_extra) {
                uint s_start = small_off[r];
                uint s_end = small_off[r + 1];
                for (uint idx = s_start; idx < s_end; idx++) {
                    uint packed = small_ent[idx];
                    int sv = int(int8_t(packed & 0xFFu));
                    if (sv < 0) {
                        uint c = packed >> 8;
                        fq_lazy_madd_rc<L, B>(lazy_acc, lazy_hi, x_in, c, col, uint32_t(-sv));
                    }
                }
            }
            uint32_t neg_red[L];
            fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
            fq_sub_inplace<L>(delta, neg_red, params.q);
        }

        if (do_extra) {
            uint o_start = oth_off[r];
            uint o_end = oth_off[r + 1];
            for (uint idx = o_start; idx < o_end; idx++) {
                uint c = oth_col[idx];
                uint32_t val[L];
                uint32_t xreg[L];
                uint32_t prod[L];
                fq_load_dev<L>(val, oth_val + idx * L);
                xvec_load_rc<L, B>(xreg, x_in, c, col);
                fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
                fq_add_inplace<L>(delta, prod, params.q);
            }
        }
#endif
    } else {
        fq_zero<L>(delta);
    }

    uint32_t acc[L];
    if ((pass_mode & 1u) != 0u) {
        #pragma unroll
        for (uint j = 0; j < L; j++) acc[j] = delta[j];
    } else {
        xvec_load_rc<L, B>(acc, x_out, r, col);
        if (has_stripe || do_extra) {
            fq_add_inplace<L>(acc, delta, params.q);
        }
    }

    if ((pass_mode & 4u) != 0u) {
        uint32_t res[L];
        fq_mul_cios<L>(res, acc, diag + r * L, params.q, params.q_inv32);
        xvec_store_rc<L, B>(x_out, r, col, res);
    } else {
        xvec_store_rc<L, B>(x_out, r, col, acc);
    }
}

// =========================================================================
// Lean Zero-CIOS Interior-Stripe Metal SpMV Core (pass_mode == 0 ONLY!):
//   Eliminates hot8, small, other CIOS (~22 regs), diag CIOS (~18 regs), and
//   U^T sampling CIOS (~22 regs) from interior stripes (50% of 262k, 99.9% of 1024b!)
//   to cut Apple7 register pressure and boost SIMD occupancy hiding DRAM latency!
// =========================================================================
template<uint L, uint B, bool ALLOW_FUSE2>
inline void spmv_row_tiled_interior_pass(
    uint r,
    uint col,
    uint stripe_a,
    uint stripe_b,
    uint stripe_w,
    constant LinalgParams &params,
    device const uint32_t *stripe_pos1_off,
    device const uint16_t *pos1_col,
    device const uint32_t *stripe_neg1_off,
    device const uint16_t *neg1_col,
    device const uint32_t *x_in,
    device uint32_t *x_out
) {
    uint stride_n = params.n + 1u;
    uint off_a = stripe_a * stride_n;
    uint pa_start = stripe_pos1_off[off_a + r];
    uint pa_end   = stripe_pos1_off[off_a + r + 1u];
    uint na_start = stripe_neg1_off[off_a + r];
    uint na_end   = stripe_neg1_off[off_a + r + 1u];

    bool has_b = ALLOW_FUSE2 && (stripe_b != 0xFFFFu);
    uint pb_start = 0u, pb_end = 0u, nb_start = 0u, nb_end = 0u;
    if (has_b) {
        uint off_b = stripe_b * stride_n;
        pb_start = stripe_pos1_off[off_b + r];
        pb_end   = stripe_pos1_off[off_b + r + 1u];
        nb_start = stripe_neg1_off[off_b + r];
        nb_end   = stripe_neg1_off[off_b + r + 1u];
    }
    bool has_pos = (pa_start < pa_end) || (ALLOW_FUSE2 && (pb_start < pb_end));
    bool has_neg = (na_start < na_end) || (ALLOW_FUSE2 && (nb_start < nb_end));
    if (!has_pos && !has_neg) {
        return;
    }

    device const uint32_t *x_sa = x_in + (ulong(stripe_a) * ulong(stripe_w) * ulong(B)) * ulong(X_STRIDE);
    device const uint32_t *x_sb = has_b ? (x_in + (ulong(stripe_b) * ulong(stripe_w) * ulong(B)) * ulong(X_STRIDE)) : x_sa;

    // Defer `xvec_load(y_ptr)` until AFTER `pos1`/`neg1` accumulation -> frees 5 live registers
    // during `pos1` while keeping compact 6-reg `lazy_acc[L] + lazy_hi` for peak Apple7 occupancy!
    uint32_t delta[L];
#if defined(LINALG_SOA_R27) && (LINALG_L == 5)
    if (has_pos) {
        uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
        uint32_t r5_hi = 0u;
        for (uint cs = pa_start; cs < pa_end; cs += 30u) {
            uint ce = min(cs + 30u, pa_end);
            for (uint idx = cs; idx < ce; idx++) {
                r27_add_soa20_rc<B>(racc, x_sa, uint(pos1_col[idx]), col);
            }
            r27_flush(racc, r5_hi);
        }
        if (ALLOW_FUSE2) {
            for (uint cs = pb_start; cs < pb_end; cs += 30u) {
                uint ce = min(cs + 30u, pb_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sb, uint(pos1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
        }
        uint32_t lazy_acc[L];
        uint32_t lazy_hi;
        r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
        fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);
    } else {
        fq_zero<L>(delta);
    }
    if (has_neg) {
        uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
        uint32_t r5_hi = 0u;
        for (uint cs = na_start; cs < na_end; cs += 30u) {
            uint ce = min(cs + 30u, na_end);
            for (uint idx = cs; idx < ce; idx++) {
                r27_add_soa20_rc<B>(racc, x_sa, uint(neg1_col[idx]), col);
            }
            r27_flush(racc, r5_hi);
        }
        if (ALLOW_FUSE2) {
            for (uint cs = nb_start; cs < nb_end; cs += 30u) {
                uint ce = min(cs + 30u, nb_end);
                for (uint idx = cs; idx < ce; idx++) {
                    r27_add_soa20_rc<B>(racc, x_sb, uint(neg1_col[idx]), col);
                }
                r27_flush(racc, r5_hi);
            }
        }
        uint32_t lazy_acc[L];
        uint32_t lazy_hi;
        uint32_t neg_red[L];
        r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
        fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
        fq_sub_inplace<L>(delta, neg_red, params.q);
    }
#else
    if (has_pos) {
        uint32_t lazy_acc[L];
        uint32_t lazy_hi = 0u;
        fq_zero<L>(lazy_acc);
        uint idx_p = pa_start;
        for (; idx_p + 1u < pa_end; idx_p += 2u) {
            uint c0 = uint(pos1_col[idx_p]);
            uint c1 = uint(pos1_col[idx_p + 1u]);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c0, col);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c1, col);
        }
        if (idx_p < pa_end) {
            uint c_loc = uint(pos1_col[idx_p]);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c_loc, col);
        }
        if (ALLOW_FUSE2) {
            uint idx_pb = pb_start;
            for (; idx_pb + 1u < pb_end; idx_pb += 2u) {
                uint c0 = uint(pos1_col[idx_pb]);
                uint c1 = uint(pos1_col[idx_pb + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c1, col);
            }
            if (idx_pb < pb_end) {
                uint c_loc = uint(pos1_col[idx_pb]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c_loc, col);
            }
        }
        fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);
    } else {
        fq_zero<L>(delta);
    }

    if (has_neg) {
        uint32_t lazy_acc[L];
        uint32_t lazy_hi = 0u;
        fq_zero<L>(lazy_acc);
        uint idx_n = na_start;
        for (; idx_n + 1u < na_end; idx_n += 2u) {
            uint c0 = uint(neg1_col[idx_n]);
            uint c1 = uint(neg1_col[idx_n + 1u]);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c0, col);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c1, col);
        }
        if (idx_n < na_end) {
            uint c_loc = uint(neg1_col[idx_n]);
            fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sa, c_loc, col);
        }
        if (ALLOW_FUSE2) {
            uint idx_nb = nb_start;
            for (; idx_nb + 1u < nb_end; idx_nb += 2u) {
                uint c0 = uint(neg1_col[idx_nb]);
                uint c1 = uint(neg1_col[idx_nb + 1u]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c0, col);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c1, col);
            }
            if (idx_nb < nb_end) {
                uint c_loc = uint(neg1_col[idx_nb]);
                fq_lazy_add_rc<L, B>(lazy_acc, lazy_hi, x_sb, c_loc, col);
            }
        }
        uint32_t neg_red[L];
        fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
        fq_sub_inplace<L>(delta, neg_red, params.q);
    }
#endif

    uint32_t acc[L];
    xvec_load_rc<L, B>(acc, x_out, r, col);
    fq_add_inplace<L>(acc, delta, params.q);
    xvec_store_rc<L, B>(x_out, r, col, acc);
}
#endif

#ifdef LINALG_MODE_SCALAR
#define DEFINE_LINALG_KERNELS_IMPL(L)                                                   \
kernel void spmv_dot_##L(                                                               \
    constant LinalgParams &params [[buffer(0)]],                                        \
    device const uint32_t *pos1_off [[buffer(1)]],                                      \
    device const ColIdx *pos1_col [[buffer(2)]],                                        \
    device const uint32_t *neg1_off [[buffer(3)]],                                      \
    device const ColIdx *neg1_col [[buffer(4)]],                                        \
    device const uint32_t *small_off [[buffer(5)]],                                     \
    device const uint32_t *small_ent [[buffer(6)]],                                     \
    device const uint32_t *oth_off [[buffer(7)]],                                       \
    device const uint32_t *oth_col [[buffer(8)]],                                       \
    device const uint32_t *oth_val [[buffer(9)]],                                       \
    device const uint32_t *diag [[buffer(10)]],                                         \
    device const uint32_t *u_vec [[buffer(11)]],                                        \
    device const uint32_t *x_in [[buffer(12)]],                                         \
    device uint32_t *x_out [[buffer(13)]],                                              \
    device uint32_t *partial_dots [[buffer(14)]],                                       \
    constant uint2 &flags [[buffer(15)]]                                                \
    HYBRID_CSR_PARAMS,                                                                  \
    uint tg_id [[threadgroup_position_in_grid]],                                        \
    uint tid [[thread_index_in_threadgroup]]                                            \
) {                                                                                     \
    threadgroup uint32_t tg_dot[LA_TG_SIZE][L];                                         \
    uint r = tg_id * LA_TG_SIZE + tid;                                                  \
    uint32_t dot[L];                                                                    \
    if (r < params.n) {                                                                 \
        uint32_t ur[L];                                                                 \
        fq_load_dev<L>(ur, u_vec + r * L);                                              \
        fq_mul_cios<L>(dot, ur, x_in + r * L, params.q, params.q_inv32);                \
        if (flags.y != 0u) {                                                            \
            uint32_t res[L];                                                            \
            spmv_row_strided_acc<L, 1u>(                                                \
                r, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,                  \
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res        \
                HYBRID_CSR_ARGS                                                         \
            );                                                                          \
            fq_store_dev<L>(x_out + r * L, res);                                        \
        }                                                                               \
    } else {                                                                            \
        fq_zero<L>(dot);                                                                \
    }                                                                                   \
    for (uint j = 0; j < L; j++) tg_dot[tid][j] = dot[j];                               \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    for (uint stride = LA_TG_SIZE / 2; stride > 0; stride >>= 1) {                      \
        if (tid < stride) {                                                             \
            uint32_t a[L], b[L];                                                        \
            for (uint j = 0; j < L; j++) {                                              \
                a[j] = tg_dot[tid][j];                                                  \
                b[j] = tg_dot[tid + stride][j];                                         \
            }                                                                           \
            fq_add_inplace<L>(a, b, params.q);                                          \
            for (uint j = 0; j < L; j++) tg_dot[tid][j] = a[j];                         \
        }                                                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                \
    }                                                                                   \
    if (tid == 0) {                                                                     \
        device uint32_t *dst = partial_dots + (flags.x * params.num_tg + tg_id) * L;    \
        for (uint j = 0; j < L; j++) dst[j] = tg_dot[0][j];                             \
    }                                                                                   \
}                                                                                       \
                                                                                        \
kernel void dot_reduce_##L(                                                             \
    constant LinalgParams &params [[buffer(0)]],                                        \
    device const uint32_t *partial_dots [[buffer(1)]],                                  \
    device uint32_t *seq_out [[buffer(2)]],                                             \
    constant uint2 &red_info [[buffer(3)]],                                             \
    uint s [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]]                                            \
) {                                                                                     \
    if (s >= red_info.y) return;                                                        \
    threadgroup uint32_t tg_red[64][L];                                                 \
    device const uint32_t *p_step = partial_dots + (s * params.num_tg) * L;             \
    uint32_t acc[L];                                                                    \
    fq_zero<L>(acc);                                                                    \
    for (uint idx = tid; idx < params.num_tg; idx += 64u) {                             \
        fq_add_dev_inplace<L>(acc, p_step + idx * L, params.q);                         \
    }                                                                                   \
    for (uint j = 0; j < L; j++) tg_red[tid][j] = acc[j];                               \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    for (uint stride = 32; stride > 0; stride >>= 1) {                                  \
        if (tid < stride) {                                                             \
            uint32_t a[L], b[L];                                                        \
            for (uint j = 0; j < L; j++) {                                              \
                a[j] = tg_red[tid][j];                                                  \
                b[j] = tg_red[tid + stride][j];                                         \
            }                                                                           \
            fq_add_inplace<L>(a, b, params.q);                                          \
            for (uint j = 0; j < L; j++) tg_red[tid][j] = a[j];                         \
        }                                                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                \
    }                                                                                   \
    if (tid == 0) {                                                                     \
        uint step_idx = red_info.x + s;                                                 \
        device uint32_t *dst = seq_out + step_idx * L;                                  \
        for (uint j = 0; j < L; j++) dst[j] = tg_red[0][j];                             \
    }                                                                                   \
}                                                                                       \
                                                                                        \
kernel void polyeval_step_##L(                                                          \
    constant LinalgParams &params [[buffer(0)]],                                        \
    device const uint32_t *pos1_off [[buffer(1)]],                                      \
    device const ColIdx *pos1_col [[buffer(2)]],                                        \
    device const uint32_t *neg1_off [[buffer(3)]],                                      \
    device const ColIdx *neg1_col [[buffer(4)]],                                        \
    device const uint32_t *small_off [[buffer(5)]],                                     \
    device const uint32_t *small_ent [[buffer(6)]],                                     \
    device const uint32_t *oth_off [[buffer(7)]],                                       \
    device const uint32_t *oth_col [[buffer(8)]],                                       \
    device const uint32_t *oth_val [[buffer(9)]],                                       \
    device const uint32_t *diag [[buffer(10)]],                                         \
    device const uint32_t *g_coeffs [[buffer(11)]],                                     \
    device uint32_t *z_vec [[buffer(12)]],                                              \
    device const uint32_t *x_in [[buffer(13)]],                                         \
    device uint32_t *x_out [[buffer(14)]],                                              \
    constant uint2 &flags [[buffer(15)]]                                                \
    HYBRID_CSR_PARAMS,                                                                  \
    uint gid [[thread_position_in_grid]]                                                \
) {                                                                                     \
    if (gid >= params.n) return;                                                        \
    uint32_t gk[L];                                                                     \
    fq_load_dev<L>(gk, g_coeffs + flags.x * L);                                         \
    if (!fq_is_zero<L>(gk)) {                                                           \
        uint32_t prod[L];                                                               \
        uint32_t zr[L];                                                                 \
        fq_mul_cios<L>(prod, gk, x_in + gid * L, params.q, params.q_inv32);             \
        fq_load_dev<L>(zr, z_vec + gid * L);                                            \
        fq_add_inplace<L>(zr, prod, params.q);                                          \
        fq_store_dev<L>(z_vec + gid * L, zr);                                           \
    }                                                                                   \
    if (flags.y != 0u) {                                                                \
        uint32_t res[L];                                                                \
        spmv_row_strided_acc<L, 1u>(                                                    \
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,                    \
            small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res            \
            HYBRID_CSR_ARGS                                                             \
        );                                                                              \
        fq_store_dev<L>(x_out + gid * L, res);                                          \
    }                                                                                   \
}

#define DEFINE_LINALG_KERNELS(L) DEFINE_LINALG_KERNELS_IMPL(L)
DEFINE_LINALG_KERNELS(LINALG_L)
#endif

// =========================================================================
// Block Wiedemann (B = 4) Kernels!
// =========================================================================
#ifdef LINALG_MODE_BLOCK4
kernel void block4_spmv_sample(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],  // 4 * 32 row indices
    device const uint32_t *u_vals [[buffer(12)]],  // 4 * 32 * L Montgomery values
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],       // total_steps * (sample_u_rows * 4) * L
    constant uint4 &flags [[buffer(16)]]           // x=step_k, y=do_spmv, z=num_spmv_tg, w=sample_u_rows (0|4|8)
    HYBRID_CSR_PARAMS,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags.z) {
        if (flags.y == 0u) return;
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r = gid >> 2;
        uint col = gid & 3u;
        if (r < params.n) {
            uint32_t res[LINALG_L];
            spmv_row_strided_acc<LINALG_L, 4u>(
                r, col, params, pos1_off, pos1_col, neg1_off, neg1_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res
                HYBRID_CSR_ARGS
            );
            xvec_store_u32<LINALG_L>(x_out + (r * 4u + col) * X_STRIDE, res);
        }
    } else if (flags.w != 0u) {
        bool pm1_u = (flags.w & 0x80000000u) != 0u;
        uint m_u = flags.w & 0x7FFFFFFFu;
        uint total_elems = m_u * 4u;
        uint s_idx = (tg_id - flags.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_elems) {
                uint a = s_idx >> 2;
                uint b = s_idx & 3u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_u32<LINALG_L>(acc, x_in + (u_rows[a * 4u + 0u] * 4u + b) * X_STRIDE);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 1u] * 4u + b) * X_STRIDE);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 2u] * 4u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 3u] * 4u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_elems + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_elems; idx += LA_TG_SIZE) {
                uint a = idx >> 2;
                uint b = idx & 3u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_u32<LINALG_L>(xreg, x_in + (row_idx * 4u + b) * X_STRIDE);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_elems + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block4_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],   // n * 4 * L
    device const uint32_t *f_seq [[buffer(12)]],   // (L+1) * 4 * L
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint2 &flags [[buffer(15)]]           // x=step_d, y=do_spmv (d > 0)
    HYBRID_CSR_PARAMS,
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n) return;
    uint32_t acc[LINALG_L];
    if (flags.y != 0u) {
        spmv_row_strided_acc<LINALG_L, 1u>(
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, acc
            HYBRID_CSR_ARGS
        );
    } else {
        fq_zero<LINALG_L>(acc);
    }

    device const uint32_t *f_d = f_seq + flags.x * (4u * LINALG_L);
    device const uint32_t *v_r = v_mat + gid * (4u * LINALG_L);
    for (uint b = 0u; b < 4u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + gid * X_STRIDE, acc);
}
#endif

// =========================================================================
// Block Wiedemann (B = 8) Kernels!
//   1. block8_spmv_sample: 8 contiguous SIMD lanes share every CSR row load
//      (2x CSR bandwidth amortization over B=4, 8x over scalar!) while 1 dedicated
//      threadgroup (tid < 64) samples all 8x8 = 64 entries of S_k in parallel!
//   2. block8_horner_step: Evaluates w_out = (d > 0 ? A*w_in : 0) + V_8 * f_8[d]
//      in ONLY ceil(N / 8) single-vector SpMV steps!
// =========================================================================
#ifdef LINALG_MODE_BLOCK8
kernel void block8_spmv_sample(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],  // 8 * 32 row indices
    device const uint32_t *u_vals [[buffer(12)]],  // 8 * 32 * L Montgomery values
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],       // total_steps * (sample_u_rows * 8) * L
    constant uint4 &flags [[buffer(16)]]           // x=step_k, y=do_spmv, z=num_spmv_tg, w=sample_u_rows (0|8|16)
    HYBRID_CSR_PARAMS,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags.z) {
        if (flags.y == 0u) return;
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r = gid >> 3;
        uint col = gid & 7u;
        if (r < params.n) {
            uint32_t res[LINALG_L];
            spmv_row_strided_acc<LINALG_L, 8u>(
                r, col, params, pos1_off, pos1_col, neg1_off, neg1_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res
                HYBRID_CSR_ARGS
            );
            xvec_store_u32<LINALG_L>(x_out + (r * 8u + col) * X_STRIDE, res);
        }
    } else if (flags.w != 0u) {
        bool pm1_u = (flags.w & 0x80000000u) != 0u;
        uint m_u = flags.w & 0x7FFFFFFFu;
        uint total_elems = m_u * 8u;
        uint s_idx = (tg_id - flags.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_elems) {
                uint a = s_idx >> 3;
                uint b = s_idx & 7u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_u32<LINALG_L>(acc, x_in + (u_rows[a * 4u + 0u] * 8u + b) * X_STRIDE);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 1u] * 8u + b) * X_STRIDE);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 2u] * 8u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 3u] * 8u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_elems + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_elems; idx += LA_TG_SIZE) {
                uint a = idx >> 3;
                uint b = idx & 7u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_u32<LINALG_L>(xreg, x_in + (row_idx * 8u + b) * X_STRIDE);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_elems + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block8_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],   // n * 8 * L
    device const uint32_t *f_seq [[buffer(12)]],   // (L+1) * 8 * L
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint2 &flags [[buffer(15)]]           // x=step_d, y=do_spmv (d > 0)
    HYBRID_CSR_PARAMS,
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n) return;
    uint32_t acc[LINALG_L];
    if (flags.y != 0u) {
        spmv_row_strided_acc<LINALG_L, 1u>(
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, acc
            HYBRID_CSR_ARGS
        );
    } else {
        fq_zero<LINALG_L>(acc);
    }

    device const uint32_t *f_d = f_seq + flags.x * (8u * LINALG_L);
    device const uint32_t *v_r = v_mat + gid * (8u * LINALG_L);
    for (uint b = 0u; b < 8u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + gid * X_STRIDE, acc);
}
#endif

// =========================================================================
// Block Wiedemann (B = 16) Kernels!
//   1. block16_spmv_sample: 16 contiguous SIMD lanes share every CSR row load
//      (exact 5.0 x 64B cache lines per x[c] row for L=5 160-bit q, 16x CSR
//      amortization, 2x less warp divergence than B=8!), while 1 dedicated TG
//      samples all 16x16 = 256 entries of S_k in 2 lockstep passes!
//   2. block16_horner_step: Evaluates w_out = (d > 0 ? A*w_in : 0) + V_16 * f_16[d]
//      in ONLY ceil(N / 16) single-vector SpMV steps!
// =========================================================================
#ifdef LINALG_MODE_BLOCK16
kernel void block16_spmv_sample(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],  // sample_u_rows * 32 row indices
    device const uint32_t *u_vals [[buffer(12)]],  // sample_u_rows * 32 * L Montgomery values
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],       // total_steps * (sample_u_rows * 16) * L
    constant uint4 &flags [[buffer(16)]]           // x=step_k, y=do_spmv, z=num_spmv_tg, w=sample_u_rows (0|16|32)
    HYBRID_CSR_PARAMS,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags.z) {
        if (flags.y == 0u) return;
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r = gid >> 4;
        uint col = gid & 15u;
        if (r < params.n) {
            uint32_t res[LINALG_L];
            spmv_row_strided_acc<LINALG_L, 16u>(
                r, col, params, pos1_off, pos1_col, neg1_off, neg1_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res
                HYBRID_CSR_ARGS
            );
            xvec_store_u32<LINALG_L>(x_out + (r * 16u + col) * X_STRIDE, res);
        }
    } else if (flags.w != 0u) {
        bool pm1_u = (flags.w & 0x80000000u) != 0u;
        uint m_u = flags.w & 0x7FFFFFFFu;
        uint total_entries = m_u * 16u;
        uint s_idx = (tg_id - flags.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_entries) {
                uint a = s_idx >> 4;
                uint b = s_idx & 15u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_u32<LINALG_L>(acc, x_in + (u_rows[a * 4u + 0u] * 16u + b) * X_STRIDE);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 1u] * 16u + b) * X_STRIDE);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 2u] * 16u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 3u] * 16u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_entries + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_entries; idx += LA_TG_SIZE) {
                uint a = idx >> 4;
                uint b = idx & 15u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_u32<LINALG_L>(xreg, x_in + (row_idx * 16u + b) * X_STRIDE);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_entries + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block16_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],   // n * 16 * L
    device const uint32_t *f_seq [[buffer(12)]],   // (L+1) * 16 * L
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint2 &flags [[buffer(15)]]           // x=step_d, y=do_spmv (d > 0)
    HYBRID_CSR_PARAMS,
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n) return;
    uint32_t acc[LINALG_L];
    if (flags.y != 0u) {
        spmv_row_strided_acc<LINALG_L, 1u>(
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, acc
            HYBRID_CSR_ARGS
        );
    } else {
        fq_zero<LINALG_L>(acc);
    }

    device const uint32_t *f_d = f_seq + flags.x * (16u * LINALG_L);
    device const uint32_t *v_r = v_mat + gid * (16u * LINALG_L);
    for (uint b = 0u; b < 16u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + gid * X_STRIDE, acc);
}
#ifdef LINALG_TILED_STRIPE2D
kernel void block16_tiled_stripe_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],
    device const uint32_t *u_vals [[buffer(12)]],
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],
    constant uint4 &flags0 [[buffer(16)]],         // x=row_start (or dcsr_base), y=row_count (or active_cnt), z=stripe_idx, w=col_base
    constant uint4 &flags1 [[buffer(17)]],         // x=pass_mode (bit 3 = USE_DCSR), y=step_k, z=num_tile_tg, w=sample_u_rows
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    device const uint32_t *pos1_hot8_off [[buffer(21)]],
    device const uint8_t  *pos1_hot8_col [[buffer(22)]],
    device const uint32_t *neg1_hot8_off [[buffer(23)]],
    device const uint8_t  *neg1_hot8_col [[buffer(24)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags1.z) {
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r_loc = gid >> 4;
        uint col = gid & 15u;
        if (r_loc < flags0.y) {
            uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + r_loc] : (flags0.x + r_loc);
            uint sa = flags0.z & 0xFFFFu;
            uint sb = flags0.z >> 16;
            spmv_row_tiled_stripe_pass<LINALG_L, 16u>(
                r, col, sa, sb, flags0.w, flags1.x & 7u, params,
                stripe_pos1_off, pos1_col,
                stripe_neg1_off, neg1_col,
                pos1_hot8_off, pos1_hot8_col,
                neg1_hot8_off, neg1_hot8_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, x_out
            );
        }
    } else if (flags1.w != 0u) {
        bool pm1_u = (flags1.w & 0x80000000u) != 0u;
        uint m_u = flags1.w & 0x7FFFFFFFu;
        uint total_entries = m_u * 16u;
        uint s_idx = (tg_id - flags1.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_entries) {
                uint a = s_idx >> 4;
                uint b = s_idx & 15u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_rc<LINALG_L, 16u>(acc, x_in, u_rows[a * 4u + 0u], b);
                xvec_load_rc<LINALG_L, 16u>(tmp, x_in, u_rows[a * 4u + 1u], b);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_rc<LINALG_L, 16u>(tmp, x_in, u_rows[a * 4u + 2u], b);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_rc<LINALG_L, 16u>(tmp, x_in, u_rows[a * 4u + 3u], b);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags1.y * total_entries + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_entries; idx += LA_TG_SIZE) {
                uint a = idx >> 4;
                uint b = idx & 15u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_rc<LINALG_L, 16u>(xreg, x_in, row_idx, b);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags1.y * total_entries + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block16_tiled_interior_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    constant uint4 &flags0 [[buffer(16)]],
    constant uint4 &flags1 [[buffer(17)]],
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gid = tg_id * LA_TG_SIZE + tid;
    uint r_loc = gid >> 4;
    uint col = gid & 15u;
    if (r_loc < flags0.y) {
        uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + r_loc] : (flags0.x + r_loc);
        uint sa = flags0.z & 0xFFFFu;
        spmv_row_tiled_interior_pass<LINALG_L, 16u, false>(
            r, col, sa, 0xFFFFu, flags0.w, params,
            stripe_pos1_off, pos1_col, stripe_neg1_off, neg1_col, x_in, x_out
        );
    }
}

kernel void block16_tiled_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],
    device const uint32_t *f_seq [[buffer(12)]],
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint4 &flags0 [[buffer(16)]],         // x=row_start (or dcsr_base), y=row_count (or active_cnt), z=stripe_idx, w=col_base
    constant uint4 &flags1 [[buffer(17)]],         // x=pass_mode (bit 3 = USE_DCSR), y=step_d, z=do_spmv, w=_pad
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    device const uint32_t *pos1_hot8_off [[buffer(21)]],
    device const uint8_t  *pos1_hot8_col [[buffer(22)]],
    device const uint32_t *neg1_hot8_off [[buffer(23)]],
    device const uint8_t  *neg1_hot8_col [[buffer(24)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= flags0.y) return;
    uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + gid] : (flags0.x + gid);
    if (flags1.z != 0u) {
        uint sa = flags0.z & 0xFFFFu;
        uint sb = flags0.z >> 16;
        spmv_row_tiled_stripe_pass<LINALG_L, 1u>(
            r, 0u, sa, sb, flags0.w, flags1.x & 7u, params,
            stripe_pos1_off, pos1_col,
            stripe_neg1_off, neg1_col,
            pos1_hot8_off, pos1_hot8_col,
            neg1_hot8_off, neg1_hot8_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, w_out
        );
        if ((flags1.x & 4u) == 0u) {
            return;
        }
    }
    uint32_t acc[LINALG_L];
    if (flags1.z != 0u) {
        xvec_load_u32<LINALG_L>(acc, w_out + r * X_STRIDE);
    } else {
        fq_zero<LINALG_L>(acc);
    }
    device const uint32_t *f_d = f_seq + flags1.y * (16u * LINALG_L);
    device const uint32_t *v_r = v_mat + r * (16u * LINALG_L);
    for (uint b = 0u; b < 16u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + r * X_STRIDE, acc);
}
#endif
#endif

// =========================================================================
// Block Wiedemann (B = 32) Full-Warp Zero-Divergence Kernels!
//   1. block32_spmv_sample: 1 ENTIRE 32-thread Apple Silicon SIMD group owns
//      1 matrix row -> ZERO intra-warp divergence, 32x CSR amortization, and
//      exact 128-byte coalesced Apple GPU cache-line loads/stores per limb!
//   2. block32_horner_step: Evaluates w_out = (d > 0 ? A*w_in : 0) + V_32 * f_32[d]
//      in ONLY ceil(N / 32) single-vector SpMV steps!
// =========================================================================
#ifdef LINALG_MODE_BLOCK32
kernel void block32_spmv_sample(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],  // sample_u_rows * 32 row indices
    device const uint32_t *u_vals [[buffer(12)]],  // sample_u_rows * 32 * L Montgomery values
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],       // total_steps * (sample_u_rows * 32) * L
    constant uint4 &flags [[buffer(16)]]           // x=step_k, y=do_spmv, z=num_spmv_tg, w=sample_u_rows (0|32)
    HYBRID_CSR_PARAMS,
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags.z) {
        if (flags.y == 0u) return;
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r = gid >> 5;
        uint col = gid & 31u;
        if (r < params.n) {
            uint32_t res[LINALG_L];
            spmv_row_strided_acc<LINALG_L, 32u>(
                r, col, params, pos1_off, pos1_col, neg1_off, neg1_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, res
                HYBRID_CSR_ARGS
            );
            xvec_store_u32<LINALG_L>(x_out + (r * 32u + col) * X_STRIDE, res);
        }
    } else if (flags.w != 0u) {
        bool pm1_u = (flags.w & 0x80000000u) != 0u;
        uint m_u = flags.w & 0x7FFFFFFFu;
        uint total_entries = m_u * 32u;
        uint s_idx = (tg_id - flags.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_entries) {
                uint a = s_idx >> 5;
                uint b = s_idx & 31u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_u32<LINALG_L>(acc, x_in + (u_rows[a * 4u + 0u] * 32u + b) * X_STRIDE);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 1u] * 32u + b) * X_STRIDE);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 2u] * 32u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_u32<LINALG_L>(tmp, x_in + (u_rows[a * 4u + 3u] * 32u + b) * X_STRIDE);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_entries + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_entries; idx += LA_TG_SIZE) {
                uint a = idx >> 5;
                uint b = idx & 31u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_u32<LINALG_L>(xreg, x_in + (row_idx * 32u + b) * X_STRIDE);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags.x * total_entries + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block32_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],   // n * 32 * L
    device const uint32_t *f_seq [[buffer(12)]],   // (L+1) * 32 * L
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint2 &flags [[buffer(15)]]           // x=step_d, y=do_spmv (d > 0)
    HYBRID_CSR_PARAMS,
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n) return;
    uint32_t acc[LINALG_L];
    if (flags.y != 0u) {
        spmv_row_strided_acc<LINALG_L, 1u>(
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, acc
            HYBRID_CSR_ARGS
        );
    } else {
        fq_zero<LINALG_L>(acc);
    }

    device const uint32_t *f_d = f_seq + flags.x * (32u * LINALG_L);
    device const uint32_t *v_r = v_mat + gid * (32u * LINALG_L);
    for (uint b = 0u; b < 32u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + gid * X_STRIDE, acc);
}
#ifdef LINALG_TILED_STRIPE2D
kernel void block32_tiled_stripe_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *u_rows [[buffer(11)]],
    device const uint32_t *u_vals [[buffer(12)]],
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    device uint32_t *seq_out [[buffer(15)]],
    constant uint4 &flags0 [[buffer(16)]],         // x=row_start (or dcsr_base), y=row_count (or active_cnt), z=stripe_idx, w=col_base
    constant uint4 &flags1 [[buffer(17)]],         // x=pass_mode (bit 3 = USE_DCSR), y=step_k, z=num_tile_tg, w=sample_u_rows
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    device const uint32_t *pos1_hot8_off [[buffer(21)]],
    device const uint8_t  *pos1_hot8_col [[buffer(22)]],
    device const uint32_t *neg1_hot8_off [[buffer(23)]],
    device const uint8_t  *neg1_hot8_col [[buffer(24)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_id < flags1.z) {
        uint gid = tg_id * LA_TG_SIZE + tid;
        uint r_loc = gid >> 5;
        uint col = gid & 31u;
        if (r_loc < flags0.y) {
            uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + r_loc] : (flags0.x + r_loc);
            uint sa = flags0.z & 0xFFFFu;
            uint sb = flags0.z >> 16;
            spmv_row_tiled_stripe_pass<LINALG_L, 32u>(
                r, col, sa, sb, flags0.w, flags1.x & 7u, params,
                stripe_pos1_off, pos1_col,
                stripe_neg1_off, neg1_col,
                pos1_hot8_off, pos1_hot8_col,
                neg1_hot8_off, neg1_hot8_col,
                small_off, small_ent, oth_off, oth_col, oth_val, diag, x_in, x_out
            );
        }
    } else if (flags1.w != 0u) {
        bool pm1_u = (flags1.w & 0x80000000u) != 0u;
        uint m_u = flags1.w & 0x7FFFFFFFu;
        uint total_entries = m_u * 32u;
        uint s_idx = (tg_id - flags1.z) * LA_TG_SIZE + tid;
        if (pm1_u) {
            if (s_idx < total_entries) {
                uint a = s_idx >> 5;
                uint b = s_idx & 31u;
                uint32_t acc[LINALG_L];
                uint32_t tmp[LINALG_L];
                xvec_load_rc<LINALG_L, 32u>(acc, x_in, u_rows[a * 4u + 0u], b);
                xvec_load_rc<LINALG_L, 32u>(tmp, x_in, u_rows[a * 4u + 1u], b);
                fq_add_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_rc<LINALG_L, 32u>(tmp, x_in, u_rows[a * 4u + 2u], b);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                xvec_load_rc<LINALG_L, 32u>(tmp, x_in, u_rows[a * 4u + 3u], b);
                fq_sub_inplace<LINALG_L>(acc, tmp, params.q);
                fq_store_dev<LINALG_L>(seq_out + (flags1.y * total_entries + s_idx) * LINALG_L, acc);
            }
        } else {
            for (uint idx = s_idx; idx < total_entries; idx += LA_TG_SIZE) {
                uint a = idx >> 5;
                uint b = idx & 31u;
                uint32_t acc[LINALG_L];
                fq_zero<LINALG_L>(acc);
                for (uint t = 0u; t < 32u; t++) {
                    uint row_idx = u_rows[a * 32u + t];
                    uint32_t uv[LINALG_L];
                    uint32_t xreg[LINALG_L];
                    uint32_t prod[LINALG_L];
                    fq_load_dev<LINALG_L>(uv, u_vals + (a * 32u + t) * LINALG_L);
                    xvec_load_rc<LINALG_L, 32u>(xreg, x_in, row_idx, b);
                    fq_mul_cios_reg<LINALG_L>(prod, uv, xreg, params.q, params.q_inv32);
                    fq_add_inplace<LINALG_L>(acc, prod, params.q);
                }
                fq_store_dev<LINALG_L>(seq_out + (flags1.y * total_entries + idx) * LINALG_L, acc);
            }
        }
    }
}

kernel void block32_tiled_interior_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *x_in [[buffer(13)]],
    device uint32_t *x_out [[buffer(14)]],
    constant uint4 &flags0 [[buffer(16)]],
    constant uint4 &flags1 [[buffer(17)]],
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gid = tg_id * LA_TG_SIZE + tid;
    uint r_loc = gid >> 5;
    uint col = gid & 31u;
    if (r_loc < flags0.y) {
        uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + r_loc] : (flags0.x + r_loc);
        uint sa = flags0.z & 0xFFFFu;
        uint sb = flags0.z >> 16;
        spmv_row_tiled_interior_pass<LINALG_L, 32u, true>(
            r, col, sa, sb, flags0.w, params,
            stripe_pos1_off, pos1_col, stripe_neg1_off, neg1_col, x_in, x_out
        );
    }
}

kernel void block32_tiled_horner_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *v_mat [[buffer(11)]],
    device const uint32_t *f_seq [[buffer(12)]],
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint4 &flags0 [[buffer(16)]],         // x=row_start (or dcsr_base), y=row_count (or active_cnt), z=stripe_idx, w=col_base
    constant uint4 &flags1 [[buffer(17)]],         // x=pass_mode (bit 3 = USE_DCSR), y=step_d, z=do_spmv, w=_pad
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    device const uint32_t *pos1_hot8_off [[buffer(21)]],
    device const uint8_t  *pos1_hot8_col [[buffer(22)]],
    device const uint32_t *neg1_hot8_off [[buffer(23)]],
    device const uint8_t  *neg1_hot8_col [[buffer(24)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= flags0.y) return;
    uint r = ((flags1.x & 8u) != 0u) ? dcsr_active_rows[flags0.x + gid] : (flags0.x + gid);
    if (flags1.z != 0u) {
        uint sa = flags0.z & 0xFFFFu;
        uint sb = flags0.z >> 16;
        spmv_row_tiled_stripe_pass<LINALG_L, 1u>(
            r, 0u, sa, sb, flags0.w, flags1.x & 7u, params,
            stripe_pos1_off, pos1_col,
            stripe_neg1_off, neg1_col,
            pos1_hot8_off, pos1_hot8_col,
            neg1_hot8_off, neg1_hot8_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, w_out
        );
        if ((flags1.x & 4u) == 0u) {
            return;
        }
    }
    uint32_t acc[LINALG_L];
    if (flags1.z != 0u) {
        xvec_load_u32<LINALG_L>(acc, w_out + r * X_STRIDE);
    } else {
        fq_zero<LINALG_L>(acc);
    }
    device const uint32_t *f_d = f_seq + flags1.y * (32u * LINALG_L);
    device const uint32_t *v_r = v_mat + r * (32u * LINALG_L);
    for (uint b = 0u; b < 32u; b++) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_d + b * LINALG_L);
        if (!fq_is_zero<LINALG_L>(fb)) {
            uint32_t prod[LINALG_L];
            fq_mul_cios<LINALG_L>(prod, fb, v_r + b * LINALG_L, params.q, params.q_inv32);
            fq_add_inplace<LINALG_L>(acc, prod, params.q);
        }
    }
    xvec_store_u32<LINALG_L>(w_out + r * X_STRIDE, acc);
}
#endif
#endif

// =========================================================================
// Round 7 Breakthrough: Ultra-Sparse-V + Multi-Stripe Fused (up to 8x)
// Zero-CIOS Lean 5-Limb B=1 Horner Evaluation Kernels!
//   1. Eliminates dense `v_mat` (64 GB @ 200M / 84 MB @ 262k) + `B*N` CIOS muls/step!
//   2. Untiled path fuses 1-byte `v_col_of_row[gid]` directly into 1 dispatch/step!
//   3. Tiled path fuses up to 8 column stripes per pass (10.5 MB w_in << 48 MB SLC ->
//      1 pass @ 262k, 8x fewer w_out RMWs & REDCs @ 200M) with zero-CIOS lean interior PSO!
// =========================================================================
#ifndef LINALG_TILED_STRIPE2D
kernel void horner_b1_spmv_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const ColIdx *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const ColIdx *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint8_t  *v_col_of_row [[buffer(11)]], // 0..B-1 if row in sparse V, else 0xFF
    device const uint32_t *f_seq [[buffer(12)]],        // total * B * L (CPU-Mont, zero scale!)
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint4 &flags [[buffer(15)]]                // x=step_d, y=b_width, z=do_spmv (d > 0), w=0
    HYBRID_CSR_PARAMS,
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n) return;
    uint32_t acc[LINALG_L];
    if (flags.z != 0u) {
        spmv_row_strided_acc<LINALG_L, 1u>(
            gid, 0u, params, pos1_off, pos1_col, neg1_off, neg1_col,
            small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, acc
            HYBRID_CSR_ARGS
        );
    } else {
        fq_zero<LINALG_L>(acc);
    }
    uint vc = uint(v_col_of_row[gid]);
    if (vc < flags.y) {
        uint32_t fb[LINALG_L];
        fq_load_dev<LINALG_L>(fb, f_seq + (flags.x * flags.y + vc) * LINALG_L);
        fq_add_inplace<LINALG_L>(acc, fb, params.q);
    }
    xvec_store_u32<LINALG_L>(w_out + gid * X_STRIDE, acc);
}
#endif

#ifdef LINALG_TILED_STRIPE2D
kernel void horner_zero_w(
    device uint32_t *w_buf [[buffer(14)]],
    constant uint32_t &total_words [[buffer(15)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < total_words) {
        w_buf[gid] = 0u;
    }
}

#ifdef HORNER_ALIGN32
#define HORNER_W_STRIDE 8u
template<uint L>
inline void horner_load_w(thread uint32_t *dst, device const uint32_t *src) {
    if (L == 5u) {
        uint4 v = *(device const uint4 *)src;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
        dst[4] = src[4];
    } else {
        fq_load_dev<L>(dst, src);
    }
}
template<uint L>
inline void horner_store_w(device uint32_t *dst, thread const uint32_t *src) {
    if (L == 5u) {
        *(device uint4 *)dst = uint4(src[0], src[1], src[2], src[3]);
        dst[4] = src[4];
    } else {
        fq_store_dev<L>(dst, src);
    }
}
#else
#define HORNER_W_STRIDE LINALG_L
template<uint L>
inline void horner_load_w(thread uint32_t *dst, device const uint32_t *src) {
    fq_load_dev<L>(dst, src);
}
template<uint L>
inline void horner_store_w(device uint32_t *dst, thread const uint32_t *src) {
    fq_store_dev<L>(dst, src);
}
#endif

// 2-way register-prefetched lazy add: fires BOTH independent random SLC/DRAM gathers
// into registers BEFORE running either carry chain, doubling memory-level parallelism!
template<uint L>
inline void fq_lazy_add2_horner(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *xp0,
    device const uint32_t *xp1
) {
    uint32_t x0[L];
    uint32_t x1[L];
    horner_load_w<L>(x0, xp0);
    horner_load_w<L>(x1, xp1);
    fq_lazy_add_reg<L>(acc, acc_hi, x0);
    fq_lazy_add_reg<L>(acc, acc_hi, x1);
}

// 1-TG scatter: `w_out[v_rows[i]] += f_seq[step_d * B + (i / k_per_col)] mod q`
// All `B * k_per_col` rows are strictly distinct -> zero write conflicts, zero CIOS muls!
// Uses non-overlapping slots (0, 11, 12, 14, 15) so CSR bindings (1..10, 17..24) stay untouched!
kernel void horner_sparse_v_add(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *v_rows [[buffer(11)]],
    device const uint32_t *f_seq [[buffer(12)]],
    device uint32_t *w_out [[buffer(14)]],
    constant uint4 &flags [[buffer(15)]], // x=step_d, y=b_width, z=k_per_col, w=total_entries
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= flags.w) return;
    uint b = gid / flags.z;
    uint r = v_rows[gid];
    uint32_t fb[LINALG_L];
    fq_load_dev<LINALG_L>(fb, f_seq + (flags.x * flags.y + b) * LINALG_L);
    if (!fq_is_zero<LINALG_L>(fb)) {
        device uint32_t *wp = w_out + r * HORNER_W_STRIDE;
        uint32_t wr[LINALG_L];
        horner_load_w<LINALG_L>(wr, wp);
        fq_add_inplace<LINALG_L>(wr, fb, params.q);
        horner_store_w<LINALG_L>(wp, wr);
    }
}

struct HornerTileCfg {
    uint32_t row_start;      // row start or DCSR base
    uint32_t row_count;      // row count or active count
    uint32_t stripe_w;
    uint32_t pass_mode;      // bit0=FIRST, bit1=DO_EXTRA, bit2=LAST(*diag), bit3=USE_DCSR
    uint32_t n_stripes_pass; // 1..16 stripes fused in ONE pass (21 MB w_in << 48 MB SLC)!
    uint32_t stripes[16];
};

template<uint L, bool IS_INTERIOR>
inline void horner_b1_kstripe_5l(
    uint r,
    constant HornerTileCfg &cfg,
    constant LinalgParams &params,
    device const uint32_t *stripe_pos1_off,
    device const uint16_t *pos1_col,
    device const uint32_t *stripe_neg1_off,
    device const uint16_t *neg1_col,
    device const uint32_t *pos1_hot8_off,
    device const uint8_t  *pos1_hot8_col,
    device const uint32_t *neg1_hot8_off,
    device const uint8_t  *neg1_hot8_col,
    device const uint32_t *small_off,
    device const uint32_t *small_ent,
    device const uint32_t *oth_off,
    device const uint32_t *oth_col,
    device const uint32_t *oth_val,
    device const uint32_t *diag,
    device const uint32_t *x_in,
    device uint32_t *x_out
) {
    uint stride_n = params.n + 1u;
    bool do_extra = !IS_INTERIOR && ((cfg.pass_mode & 2u) != 0u);

    // Sequential single-accumulator lazy SpMV: reuses ONE 6-reg (lazy_acc[L], lazy_hi) across pos then neg!
    uint32_t lazy_acc[L];
    uint32_t lazy_hi = 0u;
    fq_zero<L>(lazy_acc);
    bool any_pos = do_extra;

    if (do_extra) {
        uint idx = pos1_hot8_off[r];
        uint p8_end = pos1_hot8_off[r + 1];
        for (; idx + 3u < p8_end; idx += 4u) {
            uint c0 = uint(pos1_hot8_col[idx]);
            uint c1 = uint(pos1_hot8_col[idx + 1u]);
            uint c2 = uint(pos1_hot8_col[idx + 2u]);
            uint c3 = uint(pos1_hot8_col[idx + 3u]);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c0 * HORNER_W_STRIDE, x_in + c1 * HORNER_W_STRIDE);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c2 * HORNER_W_STRIDE, x_in + c3 * HORNER_W_STRIDE);
        }
        for (; idx + 1u < p8_end; idx += 2u) {
            uint c0 = uint(pos1_hot8_col[idx]);
            uint c1 = uint(pos1_hot8_col[idx + 1u]);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c0 * HORNER_W_STRIDE, x_in + c1 * HORNER_W_STRIDE);
        }
        if (idx < p8_end) {
            uint32_t x0[L];
            horner_load_w<L>(x0, x_in + uint(pos1_hot8_col[idx]) * HORNER_W_STRIDE);
            fq_lazy_add_reg<L>(lazy_acc, lazy_hi, x0);
        }
    }
    for (uint si = 0u; si < cfg.n_stripes_pass; si++) {
        uint s = cfg.stripes[si];
        uint off_s = s * stride_n;
        uint ps = stripe_pos1_off[off_s + r];
        uint pe = stripe_pos1_off[off_s + r + 1u];
        if (ps < pe) {
            any_pos = true;
            device const uint32_t *x_s = x_in + (s * cfg.stripe_w) * HORNER_W_STRIDE;
            uint idx = ps;
            for (; idx + 3u < pe; idx += 4u) {
                uint c0 = uint(pos1_col[idx]);
                uint c1 = uint(pos1_col[idx + 1u]);
                uint c2 = uint(pos1_col[idx + 2u]);
                uint c3 = uint(pos1_col[idx + 3u]);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c0 * HORNER_W_STRIDE, x_s + c1 * HORNER_W_STRIDE);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c2 * HORNER_W_STRIDE, x_s + c3 * HORNER_W_STRIDE);
            }
            for (; idx + 1u < pe; idx += 2u) {
                uint c0 = uint(pos1_col[idx]);
                uint c1 = uint(pos1_col[idx + 1u]);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c0 * HORNER_W_STRIDE, x_s + c1 * HORNER_W_STRIDE);
            }
            if (idx < pe) {
                uint32_t x0[L];
                horner_load_w<L>(x0, x_s + uint(pos1_col[idx]) * HORNER_W_STRIDE);
                fq_lazy_add_reg<L>(lazy_acc, lazy_hi, x0);
            }
        }
    }
    if (do_extra) {
        uint s_start = small_off[r];
        uint s_end = small_off[r + 1];
        for (uint idx = s_start; idx < s_end; idx++) {
            uint packed = small_ent[idx];
            int sv = int(int8_t(packed & 0xFFu));
            if (sv > 0) {
                uint32_t x0[L];
                horner_load_w<L>(x0, x_in + (packed >> 8) * HORNER_W_STRIDE);
                fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, x0, uint32_t(sv));
            }
        }
    }

    uint32_t delta[L];
    if (any_pos) {
        fq_redc1<L>(delta, lazy_acc, lazy_hi, params.q, params.q_inv32);
    } else {
        fq_zero<L>(delta);
    }

    fq_zero<L>(lazy_acc);
    lazy_hi = 0u;
    bool any_neg = do_extra;

    if (do_extra) {
        uint idx = neg1_hot8_off[r];
        uint n8_end = neg1_hot8_off[r + 1];
        for (; idx + 3u < n8_end; idx += 4u) {
            uint c0 = uint(neg1_hot8_col[idx]);
            uint c1 = uint(neg1_hot8_col[idx + 1u]);
            uint c2 = uint(neg1_hot8_col[idx + 2u]);
            uint c3 = uint(neg1_hot8_col[idx + 3u]);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c0 * HORNER_W_STRIDE, x_in + c1 * HORNER_W_STRIDE);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c2 * HORNER_W_STRIDE, x_in + c3 * HORNER_W_STRIDE);
        }
        for (; idx + 1u < n8_end; idx += 2u) {
            uint c0 = uint(neg1_hot8_col[idx]);
            uint c1 = uint(neg1_hot8_col[idx + 1u]);
            fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_in + c0 * HORNER_W_STRIDE, x_in + c1 * HORNER_W_STRIDE);
        }
        if (idx < n8_end) {
            uint32_t x0[L];
            horner_load_w<L>(x0, x_in + uint(neg1_hot8_col[idx]) * HORNER_W_STRIDE);
            fq_lazy_add_reg<L>(lazy_acc, lazy_hi, x0);
        }
    }
    for (uint si = 0u; si < cfg.n_stripes_pass; si++) {
        uint s = cfg.stripes[si];
        uint off_s = s * stride_n;
        uint ns = stripe_neg1_off[off_s + r];
        uint ne = stripe_neg1_off[off_s + r + 1u];
        if (ns < ne) {
            any_neg = true;
            device const uint32_t *x_s = x_in + (s * cfg.stripe_w) * HORNER_W_STRIDE;
            uint idx = ns;
            for (; idx + 3u < ne; idx += 4u) {
                uint c0 = uint(neg1_col[idx]);
                uint c1 = uint(neg1_col[idx + 1u]);
                uint c2 = uint(neg1_col[idx + 2u]);
                uint c3 = uint(neg1_col[idx + 3u]);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c0 * HORNER_W_STRIDE, x_s + c1 * HORNER_W_STRIDE);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c2 * HORNER_W_STRIDE, x_s + c3 * HORNER_W_STRIDE);
            }
            for (; idx + 1u < ne; idx += 2u) {
                uint c0 = uint(neg1_col[idx]);
                uint c1 = uint(neg1_col[idx + 1u]);
                fq_lazy_add2_horner<L>(lazy_acc, lazy_hi, x_s + c0 * HORNER_W_STRIDE, x_s + c1 * HORNER_W_STRIDE);
            }
            if (idx < ne) {
                uint32_t x0[L];
                horner_load_w<L>(x0, x_s + uint(neg1_col[idx]) * HORNER_W_STRIDE);
                fq_lazy_add_reg<L>(lazy_acc, lazy_hi, x0);
            }
        }
    }
    if (do_extra) {
        uint s_start = small_off[r];
        uint s_end = small_off[r + 1];
        for (uint idx = s_start; idx < s_end; idx++) {
            uint packed = small_ent[idx];
            int sv = int(int8_t(packed & 0xFFu));
            if (sv < 0) {
                uint32_t x0[L];
                horner_load_w<L>(x0, x_in + (packed >> 8) * HORNER_W_STRIDE);
                fq_lazy_madd_reg<L>(lazy_acc, lazy_hi, x0, uint32_t(-sv));
            }
        }
    }

    if (IS_INTERIOR && !any_pos && !any_neg) {
        return;
    }

    if (any_neg) {
        uint32_t neg_red[L];
        fq_redc1<L>(neg_red, lazy_acc, lazy_hi, params.q, params.q_inv32);
        fq_sub_inplace<L>(delta, neg_red, params.q);
    }
    if (do_extra) {
        uint o_start = oth_off[r];
        uint o_end = oth_off[r + 1];
        for (uint idx = o_start; idx < o_end; idx++) {
            uint c = oth_col[idx];
            uint32_t val[L], xreg[L], prod[L];
            fq_load_dev<L>(val, oth_val + idx * L);
            horner_load_w<L>(xreg, x_in + c * HORNER_W_STRIDE);
            fq_mul_cios_reg<L>(prod, val, xreg, params.q, params.q_inv32);
            fq_add_inplace<L>(delta, prod, params.q);
        }
    }

    device uint32_t *y_ptr = x_out + r * HORNER_W_STRIDE;
    uint32_t acc[L];
    if (!IS_INTERIOR && ((cfg.pass_mode & 1u) != 0u)) {
        #pragma unroll
        for (uint j = 0; j < L; j++) acc[j] = delta[j];
    } else {
        horner_load_w<L>(acc, y_ptr);
        if (any_pos || any_neg) {
            fq_add_inplace<L>(acc, delta, params.q);
        }
    }
    if (!IS_INTERIOR && ((cfg.pass_mode & 4u) != 0u)) {
        uint32_t res[L];
        fq_mul_cios<L>(res, acc, diag + r * L, params.q, params.q_inv32);
        horner_store_w<L>(y_ptr, res);
    } else {
        horner_store_w<L>(y_ptr, acc);
    }
}

kernel void horner_tiled_kstripe_step(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *small_off [[buffer(5)]],
    device const uint32_t *small_ent [[buffer(6)]],
    device const uint32_t *oth_off [[buffer(7)]],
    device const uint32_t *oth_col [[buffer(8)]],
    device const uint32_t *oth_val [[buffer(9)]],
    device const uint32_t *diag [[buffer(10)]],
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant HornerTileCfg &cfg [[buffer(16)]],
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    device const uint32_t *pos1_hot8_off [[buffer(21)]],
    device const uint8_t  *pos1_hot8_col [[buffer(22)]],
    device const uint32_t *neg1_hot8_off [[buffer(23)]],
    device const uint8_t  *neg1_hot8_col [[buffer(24)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.row_count) return;
    uint r = ((cfg.pass_mode & 8u) != 0u) ? dcsr_active_rows[cfg.row_start + gid] : (cfg.row_start + gid);
    horner_b1_kstripe_5l<LINALG_L, false>(
        r, cfg, params, stripe_pos1_off, pos1_col, stripe_neg1_off, neg1_col,
        pos1_hot8_off, pos1_hot8_col, neg1_hot8_off, neg1_hot8_col,
        small_off, small_ent, oth_off, oth_col, oth_val, diag, w_in, w_out
    );
}

kernel void horner_tiled_kstripe_interior(
    constant LinalgParams &params [[buffer(0)]],
    device const uint32_t *stripe_pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *stripe_neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *w_in [[buffer(13)]],
    device uint32_t *w_out [[buffer(14)]],
    constant HornerTileCfg &cfg [[buffer(16)]],
    device const uint32_t *dcsr_active_rows [[buffer(18)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.row_count) return;
    uint r = ((cfg.pass_mode & 8u) != 0u) ? dcsr_active_rows[cfg.row_start + gid] : (cfg.row_start + gid);
    horner_b1_kstripe_5l<LINALG_L, true>(
        r, cfg, params, stripe_pos1_off, pos1_col, stripe_neg1_off, neg1_col,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, w_in, w_out
    );
}
#endif

// =========================================================================
// Track #1: Metal GPU Implicit Schur-Complement / Factored SGE (`Block-16`, Radix-2^27, L=5)
// Evaluates `S * v = A11 * v - A12 * (L22^{-1} * (A21 * v)) mod q` across
// depth-bounded (`delta <= 32`) parallel `L22` wavefronts inside ONE MTLCommandBuffer!
// =========================================================================
#if defined(LINALG_MODE_SCHUR16) && defined(LINALG_RADIX27) && (LINALG_L == 5)
struct SchurBlockParams {
    uint32_t q[8];
    uint32_t r_32_mont[8]; // (2^32 * 2^160) mod q: exact inverse of fq_redc1's 2^{-32} factor!
    uint32_t q_inv32;
    uint32_t n_rows;
    uint32_t w_start;
    uint32_t w_end;
};

inline void schur_row_eval_r27_b16(
    uint r,
    uint col,
    constant SchurBlockParams &prm,
    device const uint32_t *pos1_off,
    device const uint32_t *pos1_col,
    device const uint32_t *neg1_off,
    device const uint32_t *neg1_col,
    device const uint32_t *oth_off,
    device const uint32_t *oth_col,
    device const uint32_t *oth_val,
    device const uint32_t *x_in,
    thread uint32_t *res
) {
    uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t r5_hi = 0u;
    uint p_start = pos1_off[r];
    uint p_end = pos1_off[r + 1u];
    for (uint cs = p_start; cs < p_end; cs += 30u) {
        uint ce = min(cs + 30u, p_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = pos1_col[idx];
            uint c1 = pos1_col[idx + 1u];
            r27_add2_dev(racc, x_in + (c0 * 16u + col) * 6u, x_in + (c1 * 16u + col) * 6u);
        }
        if (idx < ce) {
            uint c = pos1_col[idx];
            r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    uint32_t pos_acc[5];
    fq_redc1<5>(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    #pragma unroll
    for (uint j = 0u; j < 6u; j++) racc[j] = 0u;
    r5_hi = 0u;
    uint n_start = neg1_off[r];
    uint n_end = neg1_off[r + 1u];
    for (uint cs = n_start; cs < n_end; cs += 30u) {
        uint ce = min(cs + 30u, n_end);
        uint idx = cs;
        for (; idx + 1u < ce; idx += 2u) {
            uint c0 = neg1_col[idx];
            uint c1 = neg1_col[idx + 1u];
            r27_add2_dev(racc, x_in + (c0 * 16u + col) * 6u, x_in + (c1 * 16u + col) * 6u);
        }
        if (idx < ce) {
            uint c = neg1_col[idx];
            r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        r27_flush(racc, r5_hi);
    }
    r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    uint32_t neg_acc[5];
    fq_redc1<5>(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    fq_sub_inplace<5>(pos_acc, neg_acc, prm.q);
    uint32_t r32m[5];
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) r32m[j] = prm.r_32_mont[j];
    fq_mul_cios_reg<5>(res, pos_acc, r32m, prm.q, prm.q_inv32);

    uint o_start = oth_off[r];
    uint o_end = oth_off[r + 1u];
    for (uint idx = o_start; idx < o_end; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        r27_unpack_dev_to_u32x5(xreg, x_in + (c * 16u + col) * 6u);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(res, prod, prm.q);
    }
}

kernel void block16_schur_spmv_set(
    constant SchurBlockParams &prm  [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint32_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint32_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint32_t *x_in     [[buffer(8)]],
    device uint32_t *x_out          [[buffer(9)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;
    uint32_t res[5];
    schur_row_eval_r27_b16(
        r, col, prm, pos1_off, pos1_col, neg1_off, neg1_col,
        oth_off, oth_col, oth_val, x_in, res
    );
    r27_pack_u32x5_to_dev(x_out + (r * 16u + col) * 6u, res);
}

kernel void block16_schur_l22_wave(
    constant SchurBlockParams &prm  [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint32_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint32_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint8_t  *diag_kind [[buffer(8)]], // 0=+1, 1=-1, 2=general diag_inv
    device uint32_t *u_buf          [[buffer(9)]],
    device const uint32_t *diag_inv [[buffer(10)]], // [k * 5] Montgomery-encoded inv * R mod q
    uint gid                        [[thread_position_in_grid]]
) {
    uint local_r = gid >> 4;
    uint col = gid & 15u;
    uint r = prm.w_start + local_r;
    if (r >= prm.w_end) return;

    uint32_t t_val[5];
    r27_unpack_dev_to_u32x5(t_val, u_buf + (r * 16u + col) * 6u);
    uint32_t sub[5];
    schur_row_eval_r27_b16(
        r, col, prm, pos1_off, pos1_col, neg1_off, neg1_col,
        oth_off, oth_col, oth_val, u_buf, sub
    );
    fq_sub_inplace<5>(t_val, sub, prm.q);
    uint8_t dk = diag_kind[r];
    if (dk == 1u && !fq_is_zero<5>(t_val)) {
        uint32_t q_reg[5];
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) q_reg[j] = prm.q[j];
        fq_sub_inplace<5>(q_reg, t_val, prm.q);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = q_reg[j];
    } else if (dk == 2u && !fq_is_zero<5>(t_val)) {
        uint32_t prod[5];
        fq_mul_cios<5>(prod, t_val, diag_inv + r * 5u, prm.q, prm.q_inv32);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = prod[j];
    }
    r27_pack_u32x5_to_dev(u_buf + (r * 16u + col) * 6u, t_val);
}

kernel void block16_schur_sub_a12(
    constant SchurBlockParams &prm  [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint32_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint32_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint32_t *u_buf    [[buffer(8)]],
    device uint32_t *y_buf          [[buffer(9)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;
    uint32_t y_val[5];
    r27_unpack_dev_to_u32x5(y_val, y_buf + (r * 16u + col) * 6u);
    uint32_t sub[5];
    schur_row_eval_r27_b16(
        r, col, prm, pos1_off, pos1_col, neg1_off, neg1_col,
        oth_off, oth_col, oth_val, u_buf, sub
    );
    fq_sub_inplace<5>(y_val, sub, prm.q);
    r27_pack_u32x5_to_dev(y_buf + (r * 16u + col) * 6u, y_val);
}

// Round 11 #5+#3a Fused Kernel 1: Build shared Four Russians (k=5, 121 sign-symmetric entries/group)
// lookup table ONCE per Krylov step from `v_in[0..5*num_groups]` (shared by BOTH A11 and A21!).
kernel void block16_schur_fr_build(
    constant SchurBlockParams &prm [[buffer(0)]], // w_start = num_groups
    device const uint32_t *x_in    [[buffer(1)]],
    device uint32_t *fr_table      [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    uint num_groups = prm.w_start;
    uint total = num_groups * 121u * 16u;
    if (gid >= total) return;
    uint col = gid & 15u;
    uint gc = gid >> 4;
    uint g = gc / 121u;
    uint code = gc - g * 121u;
    uint idx = code + 122u;

    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint col_base = g * 5u;
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint digit = idx % 3u;
        idx /= 3u;
        if (digit != 1u) {
            uint32_t xv[5];
            r27_unpack_dev_to_u32x5(xv, x_in + ((col_base + i) * 16u + col) * 6u);
            if (digit == 2u) {
                fq_add_inplace<5>(acc, xv, prm.q);
            } else {
                fq_sub_inplace<5>(acc, xv, prm.q);
            }
        }
    }
    r27_pack_u32x5_to_dev(fr_table + gid * 6u, acc);
}

// Round 11 #5+#3a Fused Kernel 2: Single-pass Four Russians dense-head + sparse-tail SpMV!
// Eliminates redundant dense hub gathers on BOTH `A21 * v` and `A11 * v` with ZERO extra passes!
kernel void block16_schur_fr_spmv_set(
    constant SchurBlockParams &prm  [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint32_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint32_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint32_t *x_in     [[buffer(8)]],
    device uint32_t *x_out          [[buffer(9)]],
    device const uint32_t *fr_off   [[buffer(10)]],
    device const uint16_t *fr_ent   [[buffer(11)]],
    device const uint32_t *fr_tab   [[buffer(12)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t pos_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u, neg_hi = 0u;
    uint pos_cnt = 0u, neg_cnt = 0u;

    // 1. Dense hub head via L2-resident Four Russians k=5 table (`0` bytes TG-SRAM!)
    uint fs = fr_off[r];
    uint fe = fr_off[r + 1u];
    for (uint i = fs; i < fe; i++) {
        uint16_t packed = fr_ent[i];
        uint g = uint(packed >> 8);
        uint code = uint(packed & 0x7Fu);
        device const uint32_t *tp = fr_tab + (((g * 121u + code) * 16u + col) * 6u);
        if ((packed & 0x80u) == 0u) {
            r27_add_dev(pos_racc, tp);
            if (++pos_cnt == 30u) { r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
        } else {
            r27_add_dev(neg_racc, tp);
            if (++neg_cnt == 30u) { r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
        }
    }
    // 2. Sparse tail (+1 and -1) directly into the SAME Radix-2^27 accumulators!
    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    for (uint idx = ps; idx < pe; idx++) {
        r27_add_dev(pos_racc, x_in + (pos1_col[idx] * 16u + col) * 6u);
        if (++pos_cnt == 30u) { r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
    }
    if (pos_cnt > 0u) r27_flush(pos_racc, pos_hi);

    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    for (uint idx = ns; idx < ne; idx++) {
        r27_add_dev(neg_racc, x_in + (neg1_col[idx] * 16u + col) * 6u);
        if (++neg_cnt == 30u) { r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
    }
    if (neg_cnt > 0u) r27_flush(neg_racc, neg_hi);

    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    uint32_t neg_acc[5];
    r27_to_lazy5(lazy_acc, lazy_hi, pos_racc, pos_hi);
    fq_redc1<5>(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);
    r27_to_lazy5(lazy_acc, lazy_hi, neg_racc, neg_hi);
    fq_redc1<5>(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    fq_sub_inplace<5>(pos_acc, neg_acc, prm.q);
    uint32_t r32m[5];
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) r32m[j] = prm.r_32_mont[j];
    uint32_t res[5];
    fq_mul_cios_reg<5>(res, pos_acc, r32m, prm.q, prm.q_inv32);

    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        r27_unpack_dev_to_u32x5(xreg, x_in + (c * 16u + col) * 6u);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(res, prod, prm.q);
    }
    r27_pack_u32x5_to_dev(x_out + (r * 16u + col) * 6u, res);
}

// Round 12 Breakthrough #5: Indirect-Row DAG Wavefront Kernel for Exact Sparse-LU (`M22 = L22 * U22`)!
// Handles BOTH forward `L22` waves (unit diagonal, `diag_kind == 0`) AND backward `U22` waves
// (`+1`, `-1`, or general `diag_inv[r]`) IN-PLACE inside ONE single `u_buf` buffer!
kernel void block16_schur_lu_wave(
    constant SchurBlockParams &prm   [[buffer(0)]],
    device const uint32_t *pos1_off  [[buffer(1)]],
    device const uint32_t *pos1_col  [[buffer(2)]],
    device const uint32_t *neg1_off  [[buffer(3)]],
    device const uint32_t *neg1_col  [[buffer(4)]],
    device const uint32_t *oth_off   [[buffer(5)]],
    device const uint32_t *oth_col   [[buffer(6)]],
    device const uint32_t *oth_val   [[buffer(7)]],
    device const uint8_t  *diag_kind [[buffer(8)]],  // 0=+1, 1=-1, 2=general diag_inv
    device uint32_t *u_buf           [[buffer(9)]],
    device const uint32_t *diag_inv  [[buffer(10)]], // [k * 5] Montgomery-encoded inv * R mod q
    device const uint32_t *wave_rows [[buffer(11)]], // indirect row indices in wave order
    uint gid                         [[thread_position_in_grid]]
) {
    uint local_r = gid >> 4;
    uint col = gid & 15u;
    uint w_idx = prm.w_start + local_r;
    if (w_idx >= prm.w_end) return;
    uint r = wave_rows[w_idx];

    uint32_t t_val[5];
    r27_unpack_dev_to_u32x5(t_val, u_buf + (r * 16u + col) * 6u);
    uint32_t sub[5];
    schur_row_eval_r27_b16(
        r, col, prm, pos1_off, pos1_col, neg1_off, neg1_col,
        oth_off, oth_col, oth_val, u_buf, sub
    );
    fq_sub_inplace<5>(t_val, sub, prm.q);
    uint8_t dk = diag_kind[r];
    if (dk == 1u && !fq_is_zero<5>(t_val)) {
        uint32_t q_reg[5];
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) q_reg[j] = prm.q[j];
        fq_sub_inplace<5>(q_reg, t_val, prm.q);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = q_reg[j];
    } else if (dk == 2u && !fq_is_zero<5>(t_val)) {
        uint32_t prod[5];
        fq_mul_cios<5>(prod, t_val, diag_inv + r * 5u, prm.q, prm.q_inv32);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = prod[j];
    }
    r27_pack_u32x5_to_dev(u_buf + (r * 16u + col) * 6u, t_val);
}

// ============================================================================
// Round 13 Step 5B: Unified Production Row-SoA `20B` + `1-Byte` Fixed-Stride FR5
// + `u16` 2D-Snake Column-Stripe Implicit Schur GPU Engine!
//   - Vectors & shared FR5 table stored in 20-byte Row-SoA `[N * 5 * 16]` u32
//     (-16.7% RAM & DRAM traffic, 100% 64B cache-line coalesced across all 16 lanes!)
//   - Dense hub head (`cols 0..5*num_groups`) stored as 1-byte fixed-stride `fr_dense`
//     (-50% dense-head traffic, ZERO `fr_off` indirection!)
//   - Sparse tails (`A11`, `A21`, `A12`) stored as `u16` 65,536-col stripes (-50% index bytes,
//     20 MB/stripe 100% SLC-resident on M1 Max!) traversed in 2D-Snake fused-2-stripe order!
// ============================================================================

#ifndef SCHUR_B
#define SCHUR_B 16u
#endif
#if (SCHUR_B == 32u)
#define SCHUR_B_LOG2 5u
#define SCHUR_B_MASK 31u
#ifndef SCHUR_STRIPE_COLS
#define SCHUR_STRIPE_COLS 32768ul
#endif
#elif (SCHUR_B == 8u)
#define SCHUR_B_LOG2 3u
#define SCHUR_B_MASK 7u
#ifndef SCHUR_STRIPE_COLS
#define SCHUR_STRIPE_COLS 65536ul
#endif
#else
#define SCHUR_B_LOG2 4u
#define SCHUR_B_MASK 15u
#ifndef SCHUR_STRIPE_COLS
#define SCHUR_STRIPE_COLS 65536ul
#endif
#endif
#define SCHUR_ROW_W (5ul * ulong(SCHUR_B))

struct SchurStripeParams {
    uint32_t row_start;
    uint32_t row_end;
    uint32_t stripe_a;
    uint32_t stripe_b; // 0xFFFFFFFFu = unused
    uint32_t stride_n; // n_rows + 1
    uint32_t sign_neg; // 0 => y += delta, 1 => y -= delta
    uint32_t stripe_c; // 0xFFFFFFFFu = unused (SCHUR_B==8 3/4-stripe fuse!)
    uint32_t stripe_d; // 0xFFFFFFFFu = unused (SCHUR_B==8 4-stripe fuse!)
};

inline void soa20_load_b16(thread uint32_t *u, device const uint32_t *base, uint row, uint col) {
    device const uint32_t *p = base + ulong(row) * SCHUR_ROW_W + ulong(col);
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        u[j] = p[j * SCHUR_B];
    }
}

inline void soa20_store_b16(device uint32_t *base, uint row, uint col, thread const uint32_t *u) {
    device uint32_t *p = base + ulong(row) * SCHUR_ROW_W + ulong(col);
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        p[j * SCHUR_B] = u[j];
    }
}

// Native 5-limb Row-SoA 20B lazy addition (beats bit-unpacking r27 on Apple7 GPU, ZERO flush branches!)
inline void fq_lazy_add_soa20_b16(
    thread uint32_t *acc,
    thread uint32_t &acc_hi,
    device const uint32_t *base,
    uint row,
    uint col
) {
    device const uint32_t *p = base + ulong(row) * SCHUR_ROW_W + ulong(col);
    uint32_t a0 = acc[0];
    uint32_t s0 = a0 + p[0u];
    uint32_t c = (s0 < a0) ? 1u : 0u;
    acc[0] = s0;
    #pragma unroll
    for (uint j = 1u; j < 5u; j++) {
        uint32_t aj = acc[j];
        uint32_t s1 = aj + p[j * SCHUR_B];
        uint32_t c1 = (s1 < aj) ? 1u : 0u;
        uint32_t s2 = s1 + c;
        c = c1 + ((s2 < s1) ? 1u : 0u);
        acc[j] = s2;
    }
    acc_hi += c;
}

#ifdef LINALG_SCHUR_FOLD160
inline bool fq_lt5_const(thread const uint32_t *a, constant uint32_t *q) {
    if (a[4] != q[4]) return a[4] < q[4];
    if (a[3] != q[3]) return a[3] < q[3];
    if (a[2] != q[2]) return a[2] < q[2];
    if (a[1] != q[1]) return a[1] < q[1];
    return a[0] < q[0];
}

// Round 16 Step 4: Zero-Extra-Register Direct 5-Mul Exact Barrett Fold `(acc + acc_hi * 2^160) mod q`!
// Completely eliminates `2x fq_redc1` + `25-mul fq_mul_cios_reg(r32m)` + `5` live `r32m` registers!
// Exact for ALL 5-limb moduli `q` (`q[4] > 0`, `129..160` bits) and ALL `m <= 65,535` row nonzeros!
inline void fq_fold160_q_inplace(
    thread uint32_t *acc,
    uint32_t acc_hi,
    constant uint32_t *q,
    uint32_t q_mu32,
    uint32_t q_lz
) {
    if (acc_hi == 0u && q_lz == 0u) {
        if (!fq_lt5_const(acc, q)) {
            uint32_t borrow = 0u;
            #pragma unroll
            for (uint j = 0u; j < 5u; j++) {
                uint32_t aj = acc[j];
                uint32_t qj = q[j];
                uint32_t t = aj - qj;
                uint32_t b1 = (aj < qj) ? 1u : 0u;
                uint32_t t2 = t - borrow;
                borrow = b1 + ((t < borrow) ? 1u : 0u);
                acc[j] = t2;
            }
        }
        return;
    }
    uint64_t s_top = (uint64_t(acc_hi) << 32) | uint64_t(acc[4]);
    if (q_lz != 0u) {
        s_top = (s_top << q_lz) | uint64_t(acc[3] >> (32u - q_lz));
    }
    uint32_t k = uint32_t((uint64_t(uint32_t(s_top >> 31u)) * uint64_t(q_mu32)) >> 32u);
    uint32_t rem_hi = acc_hi;
    if (k != 0u) {
        uint64_t borrow = 0ul;
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) {
            uint64_t sub = uint64_t(k) * uint64_t(q[j]) + borrow;
            uint32_t sub_lo = uint32_t(sub);
            uint64_t next_b = sub >> 32;
            uint32_t aj = acc[j];
            acc[j] = aj - sub_lo;
            borrow = next_b + ((aj < sub_lo) ? 1ul : 0ul);
        }
        rem_hi -= uint32_t(borrow);
    }
    // Guaranteed 0 <= (acc + rem_hi * 2^160) < 3 * q -> at most 2 in-place subtracts of q!
    for (uint iter = 0u; iter < 3u; iter++) {
        if (rem_hi == 0u && fq_lt5_const(acc, q)) break;
        uint32_t borrow = 0u;
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) {
            uint32_t aj = acc[j];
            uint32_t qj = q[j];
            uint32_t t = aj - qj;
            uint32_t b1 = (aj < qj) ? 1u : 0u;
            uint32_t t2 = t - borrow;
            borrow = b1 + ((t < borrow) ? 1u : 0u);
            acc[j] = t2;
        }
        rem_hi -= borrow;
    }
}
#endif

inline void fq_finalize_lazy_single_5(
    thread uint32_t *acc,
    uint32_t hi,
    constant SchurBlockParams &prm
) {
#ifdef LINALG_SCHUR_FOLD160
    fq_fold160_q_inplace(acc, hi, prm.q, prm.q[5], prm.q[6]);
#else
    uint32_t tmp[5];
    fq_redc1<5>(tmp, acc, hi, prm.q, prm.q_inv32);
    uint32_t r32m[5];
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) r32m[j] = prm.r_32_mont[j];
    fq_mul_cios_reg<5>(acc, tmp, r32m, prm.q, prm.q_inv32);
#endif
}

inline void fq_finalize_lazy_diff_5_inplace(
    thread uint32_t *pos_lazy,
    uint32_t pos_hi,
    thread uint32_t *neg_lazy,
    uint32_t neg_hi,
    constant SchurBlockParams &prm
) {
#ifdef LINALG_SCHUR_FOLD160
    fq_fold160_q_inplace(pos_lazy, pos_hi, prm.q, prm.q[5], prm.q[6]);
    fq_fold160_q_inplace(neg_lazy, neg_hi, prm.q, prm.q[5], prm.q[6]);
    fq_sub_inplace<5>(pos_lazy, neg_lazy, prm.q);
#else
    uint32_t pos_acc[5];
    uint32_t neg_acc[5];
    fq_redc1<5>(pos_acc, pos_lazy, pos_hi, prm.q, prm.q_inv32);
    fq_redc1<5>(neg_acc, neg_lazy, neg_hi, prm.q, prm.q_inv32);
    fq_sub_inplace<5>(pos_acc, neg_acc, prm.q);
    uint32_t r32m[5];
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) r32m[j] = prm.r_32_mont[j];
    fq_mul_cios_reg<5>(pos_lazy, pos_acc, r32m, prm.q, prm.q_inv32);
#endif
}

// Kernel U1: Build shared Four Russians (k=5, 121 entries/group) lookup table in Row-SoA 20B!
kernel void block16_schur_soa20_fr_build(
    constant SchurBlockParams &prm [[buffer(0)]], // w_start = num_groups
    device const uint32_t *x_in    [[buffer(1)]], // [N * 5 * SCHUR_B] Row-SoA 20B
    device uint32_t *fr_table      [[buffer(2)]], // [num_groups * 121 * 5 * SCHUR_B] Row-SoA 20B
    uint gid                       [[thread_position_in_grid]]
) {
    uint num_groups = prm.w_start;
    uint total = num_groups * 121u * SCHUR_B;
    if (gid >= total) return;
    uint col = gid & SCHUR_B_MASK;
    uint entry = gid >> SCHUR_B_LOG2;
    uint g = entry / 121u;
    uint code = entry - g * 121u;
    uint idx = code + 122u;

    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint col_base = g * 5u;
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint digit = idx % 3u;
        idx /= 3u;
        if (digit != 1u) {
            uint32_t xv[5];
            soa20_load_b16(xv, x_in, col_base + i, col);
            if (digit == 2u) {
                fq_add_inplace<5>(acc, xv, prm.q);
            } else {
                fq_sub_inplace<5>(acc, xv, prm.q);
            }
        }
    }
    soa20_store_b16(fr_table, entry, col, acc);
}

// Round 15 Step 5 — Kernel U1b: Build shared Tier-2 Four Russians (k=3, 13 entries/group) lookup table
// in Row-SoA 20B covering warm Zipfian hub columns `[col_start .. col_start + 3 * ng3)`!
kernel void block16_schur_soa20_fr3_build(
    constant SchurBlockParams &prm [[buffer(0)]], // w_start = ng3, w_end = col_start (= 5 * ng5)
    device const uint32_t *x_in    [[buffer(1)]], // [N * 5 * SCHUR_B] Row-SoA 20B
    device uint32_t *fr3_table     [[buffer(2)]], // [ng3 * 13 * 5 * SCHUR_B] Row-SoA 20B
    uint gid                       [[thread_position_in_grid]]
) {
    uint ng3 = prm.w_start;
    uint col_start = prm.w_end;
    uint total = ng3 * 13u * SCHUR_B;
    if (gid >= total) return;
    uint col = gid & SCHUR_B_MASK;
    uint entry = gid >> SCHUR_B_LOG2;
    uint g = entry / 13u;
    uint code = entry - g * 13u;
    uint idx = code + 14u;

    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint col_base = col_start + g * 3u;
    #pragma unroll
    for (uint i = 0u; i < 3u; i++) {
        uint digit = idx % 3u;
        idx /= 3u;
        if (digit != 1u) {
            uint32_t xv[5];
            soa20_load_b16(xv, x_in, col_base + i, col);
            if (digit == 2u) {
                fq_add_inplace<5>(acc, xv, prm.q);
            } else {
                fq_sub_inplace<5>(acc, xv, prm.q);
            }
        }
    }
    soa20_store_b16(fr3_table, entry, col, acc);
}

// Round 17 Step 4 — Kernel U1c: Append `num_cse` Column-Pair CSE entries `x[c_a] +- x[c_b]` directly
// at `fr3_table[base_entry + p]` in Native Row-SoA 20B (ZERO extra buffers or loops in SpMV!).
kernel void block16_schur_soa20_cse_build(
    constant SchurBlockParams &prm [[buffer(0)]], // w_start = num_cse, w_end = base_entry (= ng3 * 13)
    device const uint32_t *x_in    [[buffer(1)]], // [N * 5 * SCHUR_B] Row-SoA 20B
    device const uint2 *cse_pairs  [[buffer(2)]], // [num_cse]: .x = col_a, .y = (is_sub << 31) | col_b
    device uint32_t *fr3_table     [[buffer(3)]], // [(ng3*13 + num_cse) * 5 * SCHUR_B] Row-SoA 20B
    uint gid                       [[thread_position_in_grid]]
) {
    uint num_cse = prm.w_start;
    if (gid >= num_cse * SCHUR_B) return;
    uint col = gid & SCHUR_B_MASK;
    uint p = gid >> SCHUR_B_LOG2;
    uint2 pair = cse_pairs[p];
    uint ca = pair.x;
    uint cb = pair.y & 0x7FFFFFFFu;
    uint32_t va[5], vb[5];
    soa20_load_b16(va, x_in, ca, col);
    soa20_load_b16(vb, x_in, cb, col);
    if ((pair.y & 0x80000000u) == 0u) {
        fq_add_inplace<5>(va, vb, prm.q);
    } else {
        fq_sub_inplace<5>(va, vb, prm.q);
    }
    soa20_store_b16(fr3_table, prm.w_end + p, col, va);
}

// Kernel U2: Single-pass 1-Byte Fixed-Stride FR5 + Sparse-u16 FR3 + Stripe-0 `u16` sparse + `oth` in Native Row-SoA 20B!
kernel void block16_schur_soa20_fr1b_spmv_set(
    constant SchurBlockParams &prm  [[buffer(0)]], // w_start = ng5 | (add_mode<<31), w_end = ng3
    device const uint32_t *pos1_off [[buffer(1)]], // stripe 0 offsets [n_rows + 1]
    device const uint16_t *pos1_col [[buffer(2)]], // stripe 0 u16 cols
    device const uint32_t *neg1_off [[buffer(3)]], // stripe 0 offsets [n_rows + 1]
    device const uint16_t *neg1_col [[buffer(4)]], // stripe 0 u16 cols
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint32_t *x_in     [[buffer(8)]], // [N_cols * 5 * SCHUR_B] Row-SoA 20B
    device uint32_t *x_out          [[buffer(9)]], // [n_rows * 5 * SCHUR_B] Row-SoA 20B
    device const uint8_t  *fr_dense [[buffer(10)]], // [n_rows * ng5]
    device const uint32_t *fr_tab   [[buffer(11)]], // [ng5 * 121 * 5 * SCHUR_B]
    device const uint32_t *fr3_off  [[buffer(12)]], // [n_rows + 1]
    device const uint16_t *fr3_tok  [[buffer(13)]], // [(g3 << 5) | (sign << 4) | code]
    device const uint32_t *fr3_tab  [[buffer(14)]], // [ng3 * 13 * 5 * SCHUR_B]
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    if (r >= prm.n_rows) return;

    uint32_t pos_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u, neg_hi = 0u;

    uint ng = prm.w_start & 0x7FFFFFFFu;
    bool add_mode = (prm.w_start & 0x80000000u) != 0u;
    if (ng > 0u) {
        device const uint8_t *row_p = fr_dense + ulong(r) * ulong(ng);
        for (uint g = 0u; g < ng; g++) {
            uint8_t b = row_p[g];
            if (b == 0xFFu) continue;
            uint entry = g * 121u + uint(b & 0x7Fu);
            if ((b & 0x80u) == 0u) {
                fq_lazy_add_soa20_b16(pos_lazy, pos_hi, fr_tab, entry, col);
            } else {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, fr_tab, entry, col);
            }
        }
    }

    if (prm.w_end > 0u) {
        uint f3s = fr3_off[r];
        uint f3e = fr3_off[r + 1u];
        for (uint idx = f3s; idx < f3e; idx++) {
            uint16_t tok = fr3_tok[idx];
            uint entry = uint(tok & 0x7FFFu);
            if ((tok & 0x8000u) == 0u) {
                fq_lazy_add_soa20_b16(pos_lazy, pos_hi, fr3_tab, entry, col);
            } else {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, fr3_tab, entry, col);
            }
        }
    }

    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    for (uint idx = ps; idx < pe; idx++) {
        fq_lazy_add_soa20_b16(pos_lazy, pos_hi, x_in, uint(pos1_col[idx]), col);
    }

    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    for (uint idx = ns; idx < ne; idx++) {
        fq_lazy_add_soa20_b16(neg_lazy, neg_hi, x_in, uint(neg1_col[idx]), col);
    }

    fq_finalize_lazy_diff_5_inplace(pos_lazy, pos_hi, neg_lazy, neg_hi, prm);

    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        soa20_load_b16(xreg, x_in, c, col);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(pos_lazy, prod, prm.q);
    }
    if (add_mode) {
        uint32_t y_val[5];
        soa20_load_b16(y_val, x_out, r, col);
        fq_add_inplace<5>(pos_lazy, y_val, prm.q);
    }
    soa20_store_b16(x_out, r, col, pos_lazy);
}

// Kernel U3: 2D-Snake Fused-2-Stripe `u16` Native Row-SoA 20B Accumulator (`y_out +=/-= (S_a + S_b) * x_in`)!
kernel void block16_schur_soa20_stripe_add(
    constant SchurBlockParams &prm   [[buffer(0)]],
    device const uint32_t *pos1_off  [[buffer(1)]], // [num_stripes * (n_rows + 1)]
    device const uint16_t *pos1_col  [[buffer(2)]],
    device const uint32_t *neg1_off  [[buffer(3)]], // [num_stripes * (n_rows + 1)]
    device const uint16_t *neg1_col  [[buffer(4)]],
    device const uint32_t *x_in      [[buffer(5)]], // Row-SoA 20B
    device uint32_t *y_out           [[buffer(6)]], // Row-SoA 20B
    constant SchurStripeParams &sp   [[buffer(7)]],
    uint gid                         [[thread_position_in_grid]]
) {
    uint local_r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint r = sp.row_start + local_r;
    if (r >= sp.row_end) return;

    uint off_a = sp.stripe_a * sp.stride_n;
    uint pa_s = pos1_off[off_a + r];
    uint pa_e = pos1_off[off_a + r + 1u];
    uint na_s = neg1_off[off_a + r];
    uint na_e = neg1_off[off_a + r + 1u];

    bool has_b = (sp.stripe_b != 0xFFFFFFFFu);
    uint pb_s = 0u, pb_e = 0u, nb_s = 0u, nb_e = 0u;
    if (has_b) {
        uint off_b = sp.stripe_b * sp.stride_n;
        pb_s = pos1_off[off_b + r];
        pb_e = pos1_off[off_b + r + 1u];
        nb_s = neg1_off[off_b + r];
        nb_e = neg1_off[off_b + r + 1u];
    }
#if (SCHUR_B == 8u)
    bool has_c = (sp.stripe_c != 0xFFFFFFFFu);
    uint pc_s = 0u, pc_e = 0u, nc_s = 0u, nc_e = 0u;
    if (has_c) {
        uint off_c = sp.stripe_c * sp.stride_n;
        pc_s = pos1_off[off_c + r];
        pc_e = pos1_off[off_c + r + 1u];
        nc_s = neg1_off[off_c + r];
        nc_e = neg1_off[off_c + r + 1u];
    }
    bool has_d = (sp.stripe_d != 0xFFFFFFFFu);
    uint pd_s = 0u, pd_e = 0u, nd_s = 0u, nd_e = 0u;
    if (has_d) {
        uint off_d = sp.stripe_d * sp.stride_n;
        pd_s = pos1_off[off_d + r];
        pd_e = pos1_off[off_d + r + 1u];
        nd_s = neg1_off[off_d + r];
        nd_e = neg1_off[off_d + r + 1u];
    }
    bool has_pos = (pa_s < pa_e) || (has_b && (pb_s < pb_e)) || (has_c && (pc_s < pc_e)) || (has_d && (pd_s < pd_e));
    bool has_neg = (na_s < na_e) || (has_b && (nb_s < nb_e)) || (has_c && (nc_s < nc_e)) || (has_d && (nd_s < nd_e));
#else
    bool has_pos = (pa_s < pa_e) || (has_b && (pb_s < pb_e));
    bool has_neg = (na_s < na_e) || (has_b && (nb_s < nb_e));
#endif
    if (!has_pos && !has_neg) return;

    device const uint32_t *x_sa = x_in + (ulong(sp.stripe_a) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W;
    device const uint32_t *x_sb = has_b ? (x_in + (ulong(sp.stripe_b) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W) : x_sa;
#if (SCHUR_B == 8u)
    device const uint32_t *x_sc = has_c ? (x_in + (ulong(sp.stripe_c) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W) : x_sa;
    device const uint32_t *x_sd = has_d ? (x_in + (ulong(sp.stripe_d) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W) : x_sa;
#endif

    uint32_t delta[5];
    if (has_pos) {
        fq_zero<5>(delta);
        uint32_t acc_hi = 0u;
        for (uint idx = pa_s; idx < pa_e; idx++) {
            fq_lazy_add_soa20_b16(delta, acc_hi, x_sa, uint(pos1_col[idx]), col);
        }
        if (has_b) {
            for (uint idx = pb_s; idx < pb_e; idx++) {
                fq_lazy_add_soa20_b16(delta, acc_hi, x_sb, uint(pos1_col[idx]), col);
            }
        }
#if (SCHUR_B == 8u)
        if (has_c) {
            for (uint idx = pc_s; idx < pc_e; idx++) {
                fq_lazy_add_soa20_b16(delta, acc_hi, x_sc, uint(pos1_col[idx]), col);
            }
        }
        if (has_d) {
            for (uint idx = pd_s; idx < pd_e; idx++) {
                fq_lazy_add_soa20_b16(delta, acc_hi, x_sd, uint(pos1_col[idx]), col);
            }
        }
#endif
        fq_finalize_lazy_single_5(delta, acc_hi, prm);
    } else {
        fq_zero<5>(delta);
    }
    if (has_neg) {
        uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t acc_hi = 0u;
        for (uint idx = na_s; idx < na_e; idx++) {
            fq_lazy_add_soa20_b16(acc, acc_hi, x_sa, uint(neg1_col[idx]), col);
        }
        if (has_b) {
            for (uint idx = nb_s; idx < nb_e; idx++) {
                fq_lazy_add_soa20_b16(acc, acc_hi, x_sb, uint(neg1_col[idx]), col);
            }
        }
#if (SCHUR_B == 8u)
        if (has_c) {
            for (uint idx = nc_s; idx < nc_e; idx++) {
                fq_lazy_add_soa20_b16(acc, acc_hi, x_sc, uint(neg1_col[idx]), col);
            }
        }
        if (has_d) {
            for (uint idx = nd_s; idx < nd_e; idx++) {
                fq_lazy_add_soa20_b16(acc, acc_hi, x_sd, uint(neg1_col[idx]), col);
            }
        }
#endif
        fq_finalize_lazy_single_5(acc, acc_hi, prm);
        fq_sub_inplace<5>(delta, acc, prm.q);
    }

    uint32_t y_val[5];
    soa20_load_b16(y_val, y_out, r, col);
    if (sp.sign_neg == 0u) {
        fq_add_inplace<5>(y_val, delta, prm.q);
    } else {
        fq_sub_inplace<5>(y_val, delta, prm.q);
    }
    soa20_store_b16(y_out, r, col, y_val);
}

// Round 18 Item 3 — Kernel U3b: DCSR Active-Row 3-Stripe Fused Native Row-SoA 20B Accumulator!
// Eliminates empty-row thread launches, empty-row offset reads, AND dense [S x n1] RAM bomb at S=365!
struct SchurDcsr3Row {
    uint32_t row;
    uint32_t p_off;
    uint32_t n_off;
    uint16_t p_cnt_a;
    uint16_t p_cnt_b;
    uint16_t n_cnt_a;
    uint16_t n_cnt_b;
};

kernel void block16_schur_soa20_stripe_dcsr3(
    constant SchurBlockParams &prm       [[buffer(0)]],
    device const SchurDcsr3Row *d_rows   [[buffer(1)]],
    device const uint16_t *d_pcol        [[buffer(2)]],
    device const uint16_t *d_ncol        [[buffer(3)]],
    device const uint32_t *x_in          [[buffer(4)]],
    device uint32_t *y_out               [[buffer(5)]],
    constant SchurStripeParams &sp       [[buffer(6)]],
    uint gid                             [[thread_position_in_grid]]
) {
    uint local_i = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint idx = sp.row_start + local_i;
    if (idx >= sp.row_end) return;

    SchurDcsr3Row dr = d_rows[idx];
    SchurDcsr3Row dn = d_rows[idx + 1u];
    uint r = dr.row;
    uint ps = dr.p_off;
    uint pe = dn.p_off;
    uint ns = dr.n_off;
    uint ne = dn.n_off;

    device const uint32_t *x_sa = x_in + (ulong(sp.stripe_a) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W;
    bool has_b = (sp.stripe_b != 0xFFFFFFFFu);
    bool has_c = (sp.stripe_c != 0xFFFFFFFFu);
    device const uint32_t *x_sb = has_b ? (x_in + (ulong(sp.stripe_b) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W) : x_sa;
    device const uint32_t *x_sc = has_c ? (x_in + (ulong(sp.stripe_c) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W) : x_sa;

    uint32_t delta[5];
    if (ps < pe) {
        fq_zero<5>(delta);
        uint32_t acc_hi = 0u;
        uint p_mid1 = ps + uint(dr.p_cnt_a);
        uint p_mid2 = p_mid1 + uint(dr.p_cnt_b);
        for (uint k = ps; k < p_mid1; k++) {
            fq_lazy_add_soa20_b16(delta, acc_hi, x_sa, uint(d_pcol[k]), col);
        }
        if (has_b) {
            for (uint k = p_mid1; k < p_mid2; k++) {
                fq_lazy_add_soa20_b16(delta, acc_hi, x_sb, uint(d_pcol[k]), col);
            }
        }
        if (has_c) {
            for (uint k = p_mid2; k < pe; k++) {
                fq_lazy_add_soa20_b16(delta, acc_hi, x_sc, uint(d_pcol[k]), col);
            }
        }
        fq_finalize_lazy_single_5(delta, acc_hi, prm);
    } else {
        fq_zero<5>(delta);
    }
    if (ns < ne) {
        uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t acc_hi = 0u;
        uint n_mid1 = ns + uint(dr.n_cnt_a);
        uint n_mid2 = n_mid1 + uint(dr.n_cnt_b);
        for (uint k = ns; k < n_mid1; k++) {
            fq_lazy_add_soa20_b16(acc, acc_hi, x_sa, uint(d_ncol[k]), col);
        }
        if (has_b) {
            for (uint k = n_mid1; k < n_mid2; k++) {
                fq_lazy_add_soa20_b16(acc, acc_hi, x_sb, uint(d_ncol[k]), col);
            }
        }
        if (has_c) {
            for (uint k = n_mid2; k < ne; k++) {
                fq_lazy_add_soa20_b16(acc, acc_hi, x_sc, uint(d_ncol[k]), col);
            }
        }
        fq_finalize_lazy_single_5(acc, acc_hi, prm);
        fq_sub_inplace<5>(delta, acc, prm.q);
    }

    uint32_t y_val[5];
    soa20_load_b16(y_val, y_out, r, col);
    if (sp.sign_neg == 0u) {
        fq_add_inplace<5>(y_val, delta, prm.q);
    } else {
        fq_sub_inplace<5>(y_val, delta, prm.q);
    }
    soa20_store_b16(y_out, r, col, y_val);
}

#ifdef SCHUR_LU_U16_COL
typedef uint16_t schur_lu_col_t;
#else
typedef uint32_t schur_lu_col_t;
#endif

// Kernel U4: Native Row-SoA 20B L22 Parallel DAG Wavefront (with zero-work skip & empty-side fold skip!)
kernel void block16_schur_soa20_l22_wave(
    constant SchurBlockParams &prm       [[buffer(0)]],
    device const uint32_t *pos1_off      [[buffer(1)]],
    device const schur_lu_col_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off      [[buffer(3)]],
    device const schur_lu_col_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off       [[buffer(5)]],
    device const uint32_t *oth_col       [[buffer(6)]],
    device const uint32_t *oth_val       [[buffer(7)]],
    device const uint8_t  *diag_kind     [[buffer(8)]],
    device uint32_t *u_buf               [[buffer(9)]], // [k * 5 * SCHUR_B] Row-SoA 20B
    device const uint32_t *diag_inv      [[buffer(10)]],
    uint gid                             [[thread_position_in_grid]]
) {
    uint local_r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint r = prm.w_start + local_r;
    if (r >= prm.w_end) return;

    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    uint8_t dk = diag_kind[r];
    bool has_pm1 = (ps < pe) || (ns < ne);
    if (!has_pm1 && os == oe && dk == 0u) return;

    uint32_t sub[5];
    if (has_pm1) {
        if (ps < pe) {
            fq_zero<5>(sub);
            uint32_t pos_hi = 0u;
            for (uint idx = ps; idx < pe; idx++) {
                fq_lazy_add_soa20_b16(sub, pos_hi, u_buf, uint(pos1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(sub, pos_hi, prm);
        } else {
            fq_zero<5>(sub);
        }
        if (ns < ne) {
            uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
            uint32_t neg_hi = 0u;
            for (uint idx = ns; idx < ne; idx++) {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, u_buf, uint(neg1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(neg_lazy, neg_hi, prm);
            fq_sub_inplace<5>(sub, neg_lazy, prm.q);
        }
    } else {
        fq_zero<5>(sub);
    }

    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        soa20_load_b16(xreg, u_buf, c, col);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(sub, prod, prm.q);
    }

    uint32_t t_val[5];
    soa20_load_b16(t_val, u_buf, r, col);
    if (has_pm1 || os < oe) {
        fq_sub_inplace<5>(t_val, sub, prm.q);
    }
    if (dk == 1u && !fq_is_zero<5>(t_val)) {
        uint32_t q_reg[5];
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) q_reg[j] = prm.q[j];
        fq_sub_inplace<5>(q_reg, t_val, prm.q);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = q_reg[j];
    } else if (dk == 2u && !fq_is_zero<5>(t_val)) {
        uint32_t prod[5];
        fq_mul_cios<5>(prod, t_val, diag_inv + r * 5u, prm.q, prm.q_inv32);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = prod[j];
    }
    soa20_store_b16(u_buf, r, col, t_val);
}

// Round 16 Step 5 — Kernel U4c: Direct-Index Wave-Contiguous Unit-Diagonal L22 Forward Wavefront!
// ZERO `wave_rows` indirection, ZERO `diag_kind`/`diag_inv` reads, 100% coalesced `u_buf[ws..we]` writes!
kernel void block16_schur_soa20_l22_unit_wave(
    constant SchurBlockParams &prm       [[buffer(0)]],
    device const uint32_t *pos1_off      [[buffer(1)]],
    device const schur_lu_col_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off      [[buffer(3)]],
    device const schur_lu_col_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off       [[buffer(5)]],
    device const uint32_t *oth_col       [[buffer(6)]],
    device const uint32_t *oth_val       [[buffer(7)]],
    device uint32_t *u_buf               [[buffer(8)]], // [k * 5 * SCHUR_B] Row-SoA 20B (wave-contiguous!)
    uint gid                             [[thread_position_in_grid]]
) {
    uint local_r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint r = prm.w_start + local_r;
    if (r >= prm.w_end) return;

    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    bool has_pm1 = (ps < pe) || (ns < ne);
    if (!has_pm1 && os == oe) return;

    uint32_t sub[5];
    if (has_pm1) {
        if (ps < pe) {
            fq_zero<5>(sub);
            uint32_t pos_hi = 0u;
            for (uint idx = ps; idx < pe; idx++) {
                fq_lazy_add_soa20_b16(sub, pos_hi, u_buf, uint(pos1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(sub, pos_hi, prm);
        } else {
            fq_zero<5>(sub);
        }
        if (ns < ne) {
            uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
            uint32_t neg_hi = 0u;
            for (uint idx = ns; idx < ne; idx++) {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, u_buf, uint(neg1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(neg_lazy, neg_hi, prm);
            fq_sub_inplace<5>(sub, neg_lazy, prm.q);
        }
    } else {
        fq_zero<5>(sub);
    }

    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        soa20_load_b16(xreg, u_buf, c, col);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(sub, prod, prm.q);
    }

    uint32_t t_val[5];
    soa20_load_b16(t_val, u_buf, r, col);
    fq_sub_inplace<5>(t_val, sub, prm.q);
    soa20_store_b16(u_buf, r, col, t_val);
}

// Round 14 Step 2 — Kernel U4b: Native Row-SoA 20B Indirect-Row DAG Wavefront for Sparse-LU (`L22 * U22`)!
// Handles BOTH forward `L22` waves (legacy mode) AND backward `U22` waves IN-PLACE in `u_buf`!
kernel void block16_schur_soa20_lu_wave(
    constant SchurBlockParams &prm       [[buffer(0)]],
    device const uint32_t *pos1_off      [[buffer(1)]],
    device const schur_lu_col_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off      [[buffer(3)]],
    device const schur_lu_col_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off       [[buffer(5)]],
    device const uint32_t *oth_col       [[buffer(6)]],
    device const uint32_t *oth_val       [[buffer(7)]],
    device const uint8_t  *diag_kind     [[buffer(8)]],
    device uint32_t *u_buf               [[buffer(9)]],
    device const uint32_t *diag_inv      [[buffer(10)]],
    device const uint32_t *wave_rows     [[buffer(11)]],
    uint gid                             [[thread_position_in_grid]]
) {
    uint local_r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint w_idx = prm.w_start + local_r;
    if (w_idx >= prm.w_end) return;
    uint r = wave_rows[w_idx];

    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    uint8_t dk = diag_kind[r];
    bool has_pm1 = (ps < pe) || (ns < ne);
    if (!has_pm1 && os == oe && dk == 0u) return;

    uint32_t sub[5];
    if (has_pm1) {
        if (ps < pe) {
            fq_zero<5>(sub);
            uint32_t pos_hi = 0u;
            for (uint idx = ps; idx < pe; idx++) {
                fq_lazy_add_soa20_b16(sub, pos_hi, u_buf, uint(pos1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(sub, pos_hi, prm);
        } else {
            fq_zero<5>(sub);
        }
        if (ns < ne) {
            uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
            uint32_t neg_hi = 0u;
            for (uint idx = ns; idx < ne; idx++) {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, u_buf, uint(neg1_col[idx]), col);
            }
            fq_finalize_lazy_single_5(neg_lazy, neg_hi, prm);
            fq_sub_inplace<5>(sub, neg_lazy, prm.q);
        }
    } else {
        fq_zero<5>(sub);
    }

    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        soa20_load_b16(xreg, u_buf, c, col);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(sub, prod, prm.q);
    }

    uint32_t t_val[5];
    soa20_load_b16(t_val, u_buf, r, col);
    if (has_pm1 || os < oe) {
        fq_sub_inplace<5>(t_val, sub, prm.q);
    }
    if (dk == 1u && !fq_is_zero<5>(t_val)) {
        uint32_t q_reg[5];
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) q_reg[j] = prm.q[j];
        fq_sub_inplace<5>(q_reg, t_val, prm.q);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = q_reg[j];
    } else if (dk == 2u && !fq_is_zero<5>(t_val)) {
        uint32_t prod[5];
        fq_mul_cios<5>(prod, t_val, diag_inv + r * 5u, prm.q, prm.q_inv32);
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) t_val[j] = prod[j];
    }
    soa20_store_b16(u_buf, r, col, t_val);
}

// Kernel U5: Native Row-SoA 20B `y_buf -= A12_stripe0 * u_buf` (`u16` stripe-0 + `oth`)!
kernel void block16_schur_soa20_sub_a12_u16(
    constant SchurBlockParams &prm  [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *oth_off  [[buffer(5)]],
    device const uint32_t *oth_col  [[buffer(6)]],
    device const uint32_t *oth_val  [[buffer(7)]],
    device const uint32_t *u_buf    [[buffer(8)]], // Row-SoA 20B
    device uint32_t *y_buf          [[buffer(9)]], // Row-SoA 20B
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    if (r >= prm.n_rows) return;

    uint32_t sub[5];
    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    if (ps < pe) {
        fq_zero<5>(sub);
        uint32_t pos_hi = 0u;
        for (uint idx = ps; idx < pe; idx++) {
            fq_lazy_add_soa20_b16(sub, pos_hi, u_buf, uint(pos1_col[idx]), col);
        }
        fq_finalize_lazy_single_5(sub, pos_hi, prm);
    } else {
        fq_zero<5>(sub);
    }

    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    if (ns < ne) {
        uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t neg_hi = 0u;
        for (uint idx = ns; idx < ne; idx++) {
            fq_lazy_add_soa20_b16(neg_lazy, neg_hi, u_buf, uint(neg1_col[idx]), col);
        }
        fq_finalize_lazy_single_5(neg_lazy, neg_hi, prm);
        fq_sub_inplace<5>(sub, neg_lazy, prm.q);
    }

    uint os = oth_off[r];
    uint oe = oth_off[r + 1u];
    for (uint idx = os; idx < oe; idx++) {
        uint c = oth_col[idx];
        uint32_t xreg[5];
        uint32_t prod[5];
        soa20_load_b16(xreg, u_buf, c, col);
        fq_mul_cios<5>(prod, xreg, oth_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(sub, prod, prm.q);
    }

    uint32_t y_val[5];
    if (prm.w_start != 0u) {
        if (fq_is_zero<5>(sub)) {
            fq_zero<5>(y_val);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 5u; j++) y_val[j] = prm.q[j];
            fq_sub_inplace<5>(y_val, sub, prm.q);
        }
    } else {
        soa20_load_b16(y_val, y_buf, r, col);
        fq_sub_inplace<5>(y_val, sub, prm.q);
    }
    soa20_store_b16(y_buf, r, col, y_val);
}

// Round 14 Step 2 — Kernel U6: Fused `v_out = (A11_1B_FR5 + A11_FR3 + A11_s0 + A11_oth)*v_in - (A12_s0 + A12_oth)*u_buf`!
kernel void block16_schur_soa20_a11_sub_a12(
    constant SchurBlockParams &prm     [[buffer(0)]], // n_rows=n1, w_start=ng5, w_end=(has_k?1:0)|(has_fr3?2:0)
    device const uint32_t *a11_p_off   [[buffer(1)]],
    device const uint16_t *a11_p_col   [[buffer(2)]],
    device const uint32_t *a11_n_off   [[buffer(3)]],
    device const uint16_t *a11_n_col   [[buffer(4)]],
    device const uint32_t *a11_o_off   [[buffer(5)]],
    device const uint32_t *a11_o_col   [[buffer(6)]],
    device const uint32_t *a11_o_val   [[buffer(7)]],
    device const uint8_t  *a11_fr_den  [[buffer(8)]],
    device const uint32_t *fr_tab      [[buffer(9)]],
    device const uint32_t *a12_p_off   [[buffer(10)]],
    device const uint16_t *a12_p_col   [[buffer(11)]],
    device const uint32_t *a12_n_off   [[buffer(12)]],
    device const uint16_t *a12_n_col   [[buffer(13)]],
    device const uint32_t *a12_o_off   [[buffer(14)]],
    device const uint32_t *a12_o_col   [[buffer(15)]],
    device const uint32_t *a12_o_val   [[buffer(16)]],
    device const uint32_t *v_in        [[buffer(17)]],
    device const uint32_t *u_buf       [[buffer(18)]],
    device uint32_t *v_out             [[buffer(19)]],
    device const uint32_t *a11_f3_off  [[buffer(20)]],
    device const uint16_t *a11_f3_tok  [[buffer(21)]],
    device const uint32_t *fr3_tab     [[buffer(22)]],
    uint gid                           [[thread_position_in_grid]]
) {
    uint r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    if (r >= prm.n_rows) return;

    uint32_t pos_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u, neg_hi = 0u;

    uint ng = prm.w_start;
    if (ng > 0u) {
        device const uint8_t *row_p = a11_fr_den + ulong(r) * ulong(ng);
        for (uint g = 0u; g < ng; g++) {
            uint8_t b = row_p[g];
            if (b == 0xFFu) continue;
            uint entry = g * 121u + uint(b & 0x7Fu);
            if ((b & 0x80u) == 0u) {
                fq_lazy_add_soa20_b16(pos_lazy, pos_hi, fr_tab, entry, col);
            } else {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, fr_tab, entry, col);
            }
        }
    }

    if ((prm.w_end & 2u) != 0u) {
        uint f3s = a11_f3_off[r];
        uint f3e = a11_f3_off[r + 1u];
        for (uint idx = f3s; idx < f3e; idx++) {
            uint16_t tok = a11_f3_tok[idx];
            uint entry = uint(tok & 0x7FFFu);
            if ((tok & 0x8000u) == 0u) {
                fq_lazy_add_soa20_b16(pos_lazy, pos_hi, fr3_tab, entry, col);
            } else {
                fq_lazy_add_soa20_b16(neg_lazy, neg_hi, fr3_tab, entry, col);
            }
        }
    }

    // +A11_s0 * v_in
    uint ps11 = a11_p_off[r], pe11 = a11_p_off[r + 1u];
    for (uint idx = ps11; idx < pe11; idx++) {
        fq_lazy_add_soa20_b16(pos_lazy, pos_hi, v_in, uint(a11_p_col[idx]), col);
    }
    uint ns11 = a11_n_off[r], ne11 = a11_n_off[r + 1u];
    for (uint idx = ns11; idx < ne11; idx++) {
        fq_lazy_add_soa20_b16(neg_lazy, neg_hi, v_in, uint(a11_n_col[idx]), col);
    }

    // -A12_s0 * u_buf (note sign flip: -(-1)*u -> pos_lazy, -(+1)*u -> neg_lazy!)
    bool has_k = (prm.w_end & 1u) != 0u;
    if (has_k) {
        uint ns12 = a12_n_off[r], ne12 = a12_n_off[r + 1u];
        for (uint idx = ns12; idx < ne12; idx++) {
            fq_lazy_add_soa20_b16(pos_lazy, pos_hi, u_buf, uint(a12_n_col[idx]), col);
        }
        uint ps12 = a12_p_off[r], pe12 = a12_p_off[r + 1u];
        for (uint idx = ps12; idx < pe12; idx++) {
            fq_lazy_add_soa20_b16(neg_lazy, neg_hi, u_buf, uint(a12_p_col[idx]), col);
        }
    }

    fq_finalize_lazy_diff_5_inplace(pos_lazy, pos_hi, neg_lazy, neg_hi, prm);

    uint os11 = a11_o_off[r], oe11 = a11_o_off[r + 1u];
    for (uint idx = os11; idx < oe11; idx++) {
        uint c = a11_o_col[idx];
        uint32_t xreg[5], prod[5];
        soa20_load_b16(xreg, v_in, c, col);
        fq_mul_cios<5>(prod, xreg, a11_o_val + idx * 5u, prm.q, prm.q_inv32);
        fq_add_inplace<5>(pos_lazy, prod, prm.q);
    }
    if (has_k) {
        uint os12 = a12_o_off[r], oe12 = a12_o_off[r + 1u];
        for (uint idx = os12; idx < oe12; idx++) {
            uint c = a12_o_col[idx];
            uint32_t xreg[5], prod[5];
            soa20_load_b16(xreg, u_buf, c, col);
            fq_mul_cios<5>(prod, xreg, a12_o_val + idx * 5u, prm.q, prm.q_inv32);
            fq_sub_inplace<5>(pos_lazy, prod, prm.q);
        }
    }
    soa20_store_b16(v_out, r, col, pos_lazy);
}

// Round 14 Step 2 — Kernel U7: Cross-Matrix Dual-Stripe Accumulator `v_out += A11[sa]*v_in[sa] - A12[sb]*u_buf[sb]`!
kernel void block16_schur_soa20_stripe_dual_sub(
    constant SchurBlockParams &prm     [[buffer(0)]],
    device const uint32_t *a11_p_off   [[buffer(1)]],
    device const uint16_t *a11_p_col   [[buffer(2)]],
    device const uint32_t *a11_n_off   [[buffer(3)]],
    device const uint16_t *a11_n_col   [[buffer(4)]],
    device const uint32_t *a12_p_off   [[buffer(5)]],
    device const uint16_t *a12_p_col   [[buffer(6)]],
    device const uint32_t *a12_n_off   [[buffer(7)]],
    device const uint16_t *a12_n_col   [[buffer(8)]],
    device const uint32_t *v_in        [[buffer(9)]],
    device const uint32_t *u_buf       [[buffer(10)]],
    device uint32_t *v_out             [[buffer(11)]],
    constant SchurStripeParams &sp     [[buffer(12)]], // stripe_a = A11 stripe, stripe_b = A12 stripe
    uint gid                           [[thread_position_in_grid]]
) {
    uint local_r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    uint r = sp.row_start + local_r;
    if (r >= sp.row_end) return;

    uint off_a = sp.stripe_a * sp.stride_n;
    uint off_b = sp.stripe_b * sp.stride_n;
    uint pa_s = a11_p_off[off_a + r], pa_e = a11_p_off[off_a + r + 1u];
    uint na_s = a11_n_off[off_a + r], na_e = a11_n_off[off_a + r + 1u];
    uint pb_s = a12_p_off[off_b + r], pb_e = a12_p_off[off_b + r + 1u];
    uint nb_s = a12_n_off[off_b + r], nb_e = a12_n_off[off_b + r + 1u];

    bool has_pos = (pa_s < pa_e) || (nb_s < nb_e);
    bool has_neg = (na_s < na_e) || (pb_s < pb_e);
    if (!has_pos && !has_neg) return;

    device const uint32_t *v_sa = v_in  + (ulong(sp.stripe_a) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W;
    device const uint32_t *u_sb = u_buf + (ulong(sp.stripe_b) * SCHUR_STRIPE_COLS) * SCHUR_ROW_W;

    uint32_t delta[5];
    if (has_pos) {
        fq_zero<5>(delta);
        uint32_t acc_hi = 0u;
        for (uint idx = pa_s; idx < pa_e; idx++) {
            fq_lazy_add_soa20_b16(delta, acc_hi, v_sa, uint(a11_p_col[idx]), col);
        }
        for (uint idx = nb_s; idx < nb_e; idx++) {
            fq_lazy_add_soa20_b16(delta, acc_hi, u_sb, uint(a12_n_col[idx]), col);
        }
        fq_finalize_lazy_single_5(delta, acc_hi, prm);
    } else {
        fq_zero<5>(delta);
    }
    if (has_neg) {
        uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t acc_hi = 0u;
        for (uint idx = na_s; idx < na_e; idx++) {
            fq_lazy_add_soa20_b16(acc, acc_hi, v_sa, uint(a11_n_col[idx]), col);
        }
        for (uint idx = pb_s; idx < pb_e; idx++) {
            fq_lazy_add_soa20_b16(acc, acc_hi, u_sb, uint(a12_p_col[idx]), col);
        }
        fq_finalize_lazy_single_5(acc, acc_hi, prm);
        fq_sub_inplace<5>(delta, acc, prm.q);
    }

    uint32_t y_val[5];
    soa20_load_b16(y_val, v_out, r, col);
    fq_add_inplace<5>(y_val, delta, prm.q);
    soa20_store_b16(v_out, r, col, y_val);
}

// Round 17 Step 7 — Kernel U8: In-place Diagonal Preconditioner `v_buf[r, col] *= diag_mont[r] (mod q)`
// in Native Row-SoA 20B (`diag_mont` pre-encoded in R=2^160 Montgomery domain; preserves ±1 sparsity!).
kernel void block16_schur_soa20_diag_scale(
    constant SchurBlockParams &prm    [[buffer(0)]], // n_rows = n1
    device const uint32_t *diag_mont  [[buffer(1)]], // [n1 * 5] u32 in R=2^160
    device uint32_t *v_buf            [[buffer(2)]], // [n1 * 5 * SCHUR_B] Row-SoA 20B
    uint gid                          [[thread_position_in_grid]]
) {
    uint r = gid >> SCHUR_B_LOG2;
    uint col = gid & SCHUR_B_MASK;
    if (r >= prm.n_rows) return;
    uint32_t x[5], out[5];
    soa20_load_b16(x, v_buf, r, col);
    fq_mul_cios<5>(out, x, diag_mont + ulong(r) * 5ul, prm.q, prm.q_inv32);
    soa20_store_b16(v_buf, r, col, out);
}

// Round 17 Step 7 — Kernel U9: Sparse `U^T * v_cur` Krylov Projection in Native Row-SoA 20B!
// Computes `seq_out[step, a, b] = sum_{t=0..u_k-1} u_vals[a, t] * v_cur[u_rows[a, t], b] (mod q)`.
kernel void block16_schur_soa20_sample_u(
    constant SchurBlockParams &prm  [[buffer(0)]], // w_start = step_idx, w_end = u_k
    device const uint32_t *u_rows   [[buffer(1)]], // [SCHUR_B * u_k]
    device const uint32_t *u_vals   [[buffer(2)]], // [SCHUR_B * u_k * 5] u32 in R=2^160
    device const uint32_t *v_cur    [[buffer(3)]], // [n1 * 5 * SCHUR_B] Row-SoA 20B
    device uint32_t *seq_out        [[buffer(4)]], // [seq_len * SCHUR_B * SCHUR_B * 5]
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= SCHUR_B * SCHUR_B) return;
    uint a = gid >> SCHUR_B_LOG2;
    uint b = gid & SCHUR_B_MASK;
    uint u_k = prm.w_end;
    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint base_u = a * u_k;
    for (uint t = 0u; t < u_k; t++) {
        uint r = u_rows[base_u + t];
        uint32_t xv[5], prod[5];
        soa20_load_b16(xv, v_cur, r, b);
        fq_mul_cios<5>(prod, xv, u_vals + ulong(base_u + t) * 5ul, prm.q, prm.q_inv32);
        fq_add_inplace<5>(acc, prod, prm.q);
    }
    device uint32_t *dst = seq_out + (ulong(prm.w_start) * ulong(SCHUR_B * SCHUR_B) + ulong(gid)) * 5ul;
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        dst[j] = acc[j];
    }
}

// Round 18 Item 4 — Kernel U9b: Zero-CIOS Coppersmith Asymmetric `M > B` `±1` Sparse `U^T * v_cur`!
// Each row `a in 0..m_rows` computes `v[r0] + v[r1] - v[r2] - v[r3] (mod q)` across all `SCHUR_B` lanes!
kernel void block16_schur_soa20_sample_u_asym_pm1(
    constant SchurBlockParams &prm  [[buffer(0)]], // w_start = step_idx, w_end = m_rows
    device const uint32_t *u_rows4  [[buffer(1)]], // [m_rows * 4]
    device const uint32_t *v_cur    [[buffer(2)]], // [n1 * 5 * SCHUR_B] Row-SoA 20B
    device uint32_t *seq_out        [[buffer(3)]], // [seq_len * m_rows * SCHUR_B * 5]
    uint gid                        [[thread_position_in_grid]]
) {
    uint m_rows = prm.w_end;
    uint a = gid >> SCHUR_B_LOG2;
    uint b = gid & SCHUR_B_MASK;
    if (a >= m_rows) return;
    uint base = a * 4u;
    uint32_t v0[5], v1[5], v2[5], v3[5];
    soa20_load_b16(v0, v_cur, u_rows4[base], b);
    soa20_load_b16(v1, v_cur, u_rows4[base + 1u], b);
    soa20_load_b16(v2, v_cur, u_rows4[base + 2u], b);
    soa20_load_b16(v3, v_cur, u_rows4[base + 3u], b);
    fq_add_inplace<5>(v0, v1, prm.q);
    fq_sub_inplace<5>(v0, v2, prm.q);
    fq_sub_inplace<5>(v0, v3, prm.q);
    device uint32_t *dst = seq_out
        + ((ulong(prm.w_start) * ulong(m_rows) + ulong(a)) * ulong(SCHUR_B) + ulong(b)) * 5ul;
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        dst[j] = v0[j];
    }
}

// Round 17 Step 7 + Round 18 Item 4 — Kernel U10: Zero-CIOS Multi-Candidate Sparse-`V` Horner Update!
// Evaluates ALL `SCHUR_B` candidate polynomials simultaneously across lanes `0..SCHUR_B-1` for arbitrary
// `b_tot` (`prm.n_rows`, supporting both single-node `b_tot == SCHUR_B` AND 2/4-shard DSABW4 `b_tot = 16/32/64`!):
// `v_cur[v_rows[b * k_v + t], col] += f_all[step_d, col, b] (mod q)` (all `v_rows` distinct -> zero races!).
kernel void block16_schur_soa20_horner_add_v(
    constant SchurBlockParams &prm  [[buffer(0)]], // n_rows = b_tot (0 => SCHUR_B), w_start = step_d, w_end = k_v
    device const uint32_t *v_rows   [[buffer(1)]], // [b_tot * k_v] distinct row indices
    device const uint32_t *f_all    [[buffer(2)]], // [total_steps * SCHUR_B * b_tot * 5]
    device uint32_t *v_cur          [[buffer(3)]], // [n1 * 5 * SCHUR_B] Row-SoA 20B
    uint gid                        [[thread_position_in_grid]]
) {
    uint k_v = prm.w_end;
    uint b_tot = (prm.n_rows > 0u) ? prm.n_rows : SCHUR_B;
    uint total = b_tot * k_v * SCHUR_B;
    if (gid >= total) return;
    uint col = gid & SCHUR_B_MASK;
    uint idx = gid >> SCHUR_B_LOG2;
    uint b = idx / k_v;
    uint r = v_rows[idx];
    device const uint32_t *fp = f_all
        + ((ulong(prm.w_start) * ulong(SCHUR_B) + ulong(col)) * ulong(b_tot) + ulong(b)) * 5ul;
    uint32_t fv[5];
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        fv[j] = fp[j];
    }
    uint32_t xv[5];
    soa20_load_b16(xv, v_cur, r, col);
    fq_add_inplace<5>(xv, fv, prm.q);
    soa20_store_b16(v_cur, r, col, xv);
}

// Round 19 Item 5A — Kernel U11: Dense Checkpointed Horner Update!
// Evaluates Chunk 1 (`k = t_ckpt..=L`) starting from free Krylov checkpoint `V_ckpt = (D*S)^{t_ckpt} * V`:
// `v_cur[r, col] += sum_{b=0}^{b_tot-1} mont_mul160(V_ckpt[r, b], f_all_gpu[step_d, col, b]) (mod q)`.
// `V_ckpt` is stored in `Mont(R=2^192)` and `f_all_gpu` in `Mont(R=2^160)`, so `fq_mul_cios<5>`
// yields exact `Mont(R=2^192)` matching `block16_schur_soa20_horner_add_v` bit for bit!
kernel void block16_schur_soa20_horner_add_dense_v(
    constant SchurBlockParams &prm  [[buffer(0)]], // n_rows = b_tot, w_start = step_d, w_end = n1
    device const uint32_t *v_ckpt   [[buffer(1)]], // [n1 * b_tot * 5] Mont(R=2^192)
    device const uint32_t *f_all    [[buffer(2)]], // [total_steps * SCHUR_B * b_tot * 5] Mont(R=2^160)
    device uint32_t *v_cur          [[buffer(3)]], // [n1 * 5 * SCHUR_B] Row-SoA 20B Mont(R=2^192)
    uint gid                        [[thread_position_in_grid]]
) {
    uint n1 = prm.w_end;
    uint total = n1 * SCHUR_B;
    if (gid >= total) return;
    uint col = gid & SCHUR_B_MASK;
    uint r = gid >> SCHUR_B_LOG2;
    uint b_tot = (prm.n_rows > 0u) ? prm.n_rows : SCHUR_B;
    uint32_t xv[5];
    soa20_load_b16(xv, v_cur, r, col);
    device const uint32_t *v_row = v_ckpt + (ulong(r) * ulong(b_tot)) * 5ul;
    device const uint32_t *f_base = f_all
        + ((ulong(prm.w_start) * ulong(SCHUR_B) + ulong(col)) * ulong(b_tot)) * 5ul;
    for (uint b = 0u; b < b_tot; b++) {
        device const uint32_t *fp = f_base + ulong(b) * 5ul;
        uint32_t fv[5];
        uint32_t nz = 0u;
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) {
            uint32_t w = fp[j];
            fv[j] = w;
            nz |= w;
        }
        if (nz == 0u) continue;
        uint32_t prod[5];
        fq_mul_cios<5>(prod, fv, v_row + ulong(b) * 5ul, prm.q, prm.q_inv32);
        fq_add_inplace<5>(xv, prod, prm.q);
    }
    soa20_store_b16(v_cur, r, col, xv);
}
#endif
