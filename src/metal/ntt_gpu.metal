#include <metal_stdlib>
using namespace metal;

// 3-Prime Parallel 2D-Grid Shoup RNS-NTT + On-GPU Garner CRT for Apple Silicon!
// All 3 independent 31-bit NTT primes execute SIMULTANEOUSLY along grid Y (pi in {0, 1, 2}),
// cutting GPU dispatches/barriers by 3x and saturating all 32 M1 Max cores even at N=32K,
// followed by a single on-GPU division-free 91-bit Garner CRT kernel in the SAME command buffer!

struct Ntt3PrimeParams {
    uint32_t n;
    uint32_t log_n;
    uint32_t half_len;
    uint32_t stage_shift;
    uint32_t out_len;
    uint32_t src_stride; // 0 for shared forward input, n for 3-prime inverse input
    uint32_t primes[4];
    uint32_t inv_ns[4];
    uint32_t inv_n_shoups[4];
    uint64_t mu_barretts[4];
    uint64_t garner_consts[4]; // [inv_p0_m1, inv_p0_m1_shoup, inv_p0p1_m2, inv_p0p1_m2_shoup]
    uint64_t barrett_m_p2;
    uint32_t tw_stride;
    uint32_t _pad_end;
};

struct GarnerWord {
    uint64_t lo;
    uint32_t hi;
    uint32_t _pad;
};

inline uint add_mod(uint a, uint b, uint p) {
    uint s = a + b;
    return (s >= p) ? (s - p) : s;
}

inline uint sub_mod(uint a, uint b, uint p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

// Exact 32-bit Shoup modular multiplication for p < 2^31, x < p, w < p, w_shoup = floor(w * 2^32 / p).
inline uint mul_shoup(uint x, uint w, uint w_shoup, uint p) {
    uint q = mulhi(x, w_shoup);
    uint r = x * w - q * p;
    return (r >= p) ? (r - p) : r;
}

// Exact Barrett modular multiplication for dynamic inputs a, b < p < 2^31.
inline uint mul_barrett(uint a, uint b, uint p, ulong mu) {
    ulong prod = (ulong)a * (ulong)b;
    ulong q = mulhi(prod, mu);
    uint r = (uint)(prod - q * (ulong)p);
    return (r >= p) ? (r - p) : r;
}

// Fused 3-Prime Parallel bit-reversal load + 10 Cooley-Tukey DIT stages (sub-block size 1024)
// completely inside 4 KB of on-chip Apple Silicon threadgroup SRAM!
kernel void ntt_bitrev_small1024_3p(
    constant Ntt3PrimeParams& prm [[buffer(0)]],
    device const uint* src        [[buffer(1)]],
    device uint* dst              [[buffer(2)]],
    device const uint2* twiddles  [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]]
) {
    uint pi = tg_pos.y;
    if (pi >= 3u) return;

    threadgroup uint sdata[1024];
    uint n = prm.n;
    uint p = prm.primes[pi];
    device const uint* src_p = src + pi * prm.src_stride;
    device uint* dst_p = dst + pi * n;
    device const uint2* tw_p = twiddles + pi * prm.tw_stride;

    uint base = tg_pos.x * 1024u;
    uint rshift = 32u - prm.log_n;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        uint g_idx = base + loc;
        sdata[loc] = src_p[reverse_bits(g_idx) >> rshift];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < 10u; ++s) {
        uint half_l = 1u << s;
        #pragma unroll
        for (uint k = 0u; k < 2u; k++) {
            uint b_id = tid + k * 256u;
            uint j = b_id & (half_l - 1u);
            uint blk = (b_id >> s) << (s + 1u);
            uint a_i = blk + j;
            uint b_i = a_i + half_l;
            uint2 tw = tw_p[half_l + j];
            uint u = sdata[a_i];
            uint v = mul_shoup(sdata[b_i], tw.x, tw.y, p);
            sdata[a_i] = add_mod(u, v, p);
            sdata[b_i] = sub_mod(u, v, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        dst_p[base + loc] = sdata[loc];
    }
}

// Fused 3-Prime Parallel Radix-4 Global DIT Butterfly (TWO consecutive stages s, s+1 in ONE pass!).
kernel void ntt_stage_radix4_3p(
    constant Ntt3PrimeParams& prm [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint pi = gid.y;
    uint quarter_total = prm.n >> 2u;
    if (gid.x >= quarter_total || pi >= 3u) return;

    uint n = prm.n;
    uint p = prm.primes[pi];
    device uint* d_p = data + pi * n;
    device const uint2* tw_p = twiddles + pi * prm.tw_stride;

    uint quarter = prm.half_len;      // 1 << s
    uint half_l = quarter << 1u;      // 1 << (s + 1)
    uint s = prm.stage_shift;
    uint j = gid.x & (quarter - 1u);
    uint blk = (gid.x >> s) << (s + 2u);
    uint i0 = blk + j;
    uint i1 = i0 + quarter;
    uint i2 = i1 + quarter;
    uint i3 = i2 + quarter;

    uint2 tw_s = tw_p[quarter + j];
    uint2 tw_a = tw_p[half_l + j];
    uint2 tw_b = tw_p[half_l + j + quarter];

    uint x0 = d_p[i0];
    uint x1 = d_p[i1];
    uint x2 = d_p[i2];
    uint x3 = d_p[i3];

    uint v1 = mul_shoup(x1, tw_s.x, tw_s.y, p);
    uint t0 = add_mod(x0, v1, p);
    uint t1 = sub_mod(x0, v1, p);

    uint v3s = mul_shoup(x3, tw_s.x, tw_s.y, p);
    uint t2 = add_mod(x2, v3s, p);
    uint t3 = sub_mod(x2, v3s, p);

    uint va = mul_shoup(t2, tw_a.x, tw_a.y, p);
    uint vb = mul_shoup(t3, tw_b.x, tw_b.y, p);

    d_p[i0] = add_mod(t0, va, p);
    d_p[i2] = sub_mod(t0, va, p);
    d_p[i1] = add_mod(t1, vb, p);
    d_p[i3] = sub_mod(t1, vb, p);
}

// 3-Prime Parallel Global coalesced Cooley-Tukey DIT butterfly (handles odd trailing stage).
kernel void ntt_stage_global_3p(
    constant Ntt3PrimeParams& prm [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint pi = gid.y;
    uint half_total = prm.n >> 1u;
    if (gid.x >= half_total || pi >= 3u) return;

    uint n = prm.n;
    uint p = prm.primes[pi];
    device uint* d_p = data + pi * n;
    device const uint2* tw_p = twiddles + pi * prm.tw_stride;

    uint half_l = prm.half_len;
    uint s = prm.stage_shift;
    uint j = gid.x & (half_l - 1u);
    uint blk = (gid.x >> s) << (s + 1u);
    uint a_i = blk + j;
    uint b_i = a_i + half_l;

    uint2 tw = tw_p[half_l + j];
    uint u = d_p[a_i];
    uint v = mul_shoup(d_p[b_i], tw.x, tw.y, p);
    d_p[a_i] = add_mod(u, v, p);
    d_p[b_i] = sub_mod(u, v, p);
}

// Fused 3-Prime Parallel Pointwise modular multiplication + inv_n scale!
kernel void ntt_pointwise_mul_3p(
    constant Ntt3PrimeParams& prm [[buffer(0)]],
    device uint* a                [[buffer(1)]],
    device const uint* b          [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint pi = gid.y;
    if (gid.x >= prm.n || pi >= 3u) return;

    uint idx = pi * prm.n + gid.x;
    uint p = prm.primes[pi];
    uint prod = mul_barrett(a[idx], b[idx], p, prm.mu_barretts[pi]);
    a[idx] = mul_shoup(prod, prm.inv_ns[pi], prm.inv_n_shoups[pi], p);
}

// On-GPU Exact Division-Free 91-bit 3-Prime Garner CRT!
// Converts (c_0[i], c_1[i], c_2[i]) -> exact 96-bit GarnerWord{lo, hi} completely on GPU,
// leaving only trivial O(N) linear carry propagation for CPU!
kernel void ntt_garner3_crt(
    constant Ntt3PrimeParams& prm [[buffer(0)]],
    device const uint* c_out      [[buffer(1)]],
    device GarnerWord* out_words  [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= prm.out_len) return;

    uint n = prm.n;
    ulong a0 = (ulong)c_out[gid];
    ulong a1 = (ulong)c_out[n + gid];
    ulong a2 = (ulong)c_out[2u * n + gid];

    ulong p0 = (ulong)prm.primes[0];
    ulong p1 = (ulong)prm.primes[1];
    ulong p2 = (ulong)prm.primes[2];
    ulong p0p1 = p0 * p1; // < 2^62 exact

    ulong inv_p0_m1 = prm.garner_consts[0];
    ulong inv_p0_m1_shoup = prm.garner_consts[1];
    ulong inv_p0p1_m2 = prm.garner_consts[2];
    ulong inv_p0p1_m2_shoup = prm.garner_consts[3];
    ulong barrett_m_p2 = prm.barrett_m_p2;

    // Step 1: t1 = (a1 - a0) * inv(p0, p1) mod p1 (zero division: p0 < 2*p1!)
    ulong a0_m1 = (a0 >= p1) ? (a0 - p1) : a0;
    ulong d1 = (a1 >= a0_m1) ? (a1 - a0_m1) : (a1 + p1 - a0_m1);
    ulong q1 = mulhi(d1, inv_p0_m1_shoup);
    ulong r1 = d1 * inv_p0_m1 - q1 * p1;
    ulong t1 = (r1 >= p1) ? (r1 - p1) : r1;
    ulong x01 = a0 + p0 * t1; // exact < p0 * p1 < 2^62

    // Step 2: t2 = (a2 - x01) * inv(p0*p1, p2) mod p2 (zero division Barrett!)
    ulong q2 = mulhi(x01, barrett_m_p2);
    ulong rem2 = x01 - q2 * p2;
    ulong x01_m2 = (rem2 >= p2) ? (rem2 - p2) : rem2;
    ulong d2 = (a2 >= x01_m2) ? (a2 - x01_m2) : (a2 + p2 - x01_m2);
    ulong q3 = mulhi(d2, inv_p0p1_m2_shoup);
    ulong r2 = d2 * inv_p0p1_m2 - q3 * p2;
    ulong t2 = (r2 >= p2) ? (r2 - p2) : r2;

    // Step 3: Exact 96-bit sum = x01 + p0p1 * t2
    ulong prod_lo = p0p1 * t2;
    ulong prod_hi = mulhi(p0p1, t2);
    ulong sum_lo = prod_lo + x01;
    ulong carry = (sum_lo < prod_lo) ? 1UL : 0UL;
    uint sum_hi = (uint)(prod_hi + carry);

    out_words[gid] = GarnerWord{ sum_lo, sum_hi, 0u };
}

// ============================================================================================
// Batched Multi-Prime Metal GPU PM-Basis Polynomial Matrix Multiply over 160..192-bit F_q (Q=3)
// ============================================================================================
// Streams 12..14 exact 31-bit NTT primes inside ONE MTLCommandBuffer with ZERO CPU syncs,
// fusing Uint<3>->mod p_i unpack into 10-stage SRAM bitrev NTT, 2x2 register-tiled pointwise
// GEMM mod p_i, and streaming Q8.56 fixed-point + 4-limb CRT accumulation -> single 1-limb REDC!

struct PmNttParams {
    uint32_t n;
    uint32_t log_n;
    uint32_t half_len;
    uint32_t stage_shift;
    uint32_t r_rows;
    uint32_t k_inner;
    uint32_t c_cols;
    uint32_t num_polys;
    uint32_t src_len;
    uint32_t out_lo;
    uint32_t actual_out;
    uint32_t prime_idx;
    uint32_t p;
    uint32_t pow64_mod_p;
    uint32_t pow128_mod_p;
    uint32_t scale_final;
    uint32_t scale_shoup;
    uint32_t tw_offset;
    uint64_t mu_barrett;
    uint64_t inv_p_87;
    uint64_t crt_w[4];     // W_i = ((P / p_i) * 2^64 * R^{-1}) mod q (3 limbs + pad)
    uint64_t q_limbs[4];   // q (3 limbs + pad)
    uint64_t q16_limbs[4]; // 16 * q (exact 4 limbs)
    uint64_t p_mod_q[4];   // P_q = (P * 2^64 * R^{-1}) mod q (3 limbs + pad)
    uint64_t q_inv64;      // -q^{-1} mod 2^64
    uint64_t _pad_tail;
};

inline uint reduce64_modp(ulong x, uint p, ulong mu) {
    ulong q = mulhi(x, mu);
    uint r = (uint)(x - q * (ulong)p);
    return (r >= p) ? (r - p) : r;
}

inline ulong addc_u64(ulong a, ulong b, thread ulong& carry) {
    ulong s1 = a + b;
    ulong c1 = (s1 < a) ? 1UL : 0UL;
    ulong s2 = s1 + carry;
    ulong c2 = (s2 < s1) ? 1UL : 0UL;
    carry = c1 + c2;
    return s2;
}

inline ulong subb_u64(ulong a, ulong b, thread ulong& borrow) {
    ulong d1 = a - b;
    ulong b1 = (a < b) ? 1UL : 0UL;
    ulong d2 = d1 - borrow;
    ulong b2 = (d1 < borrow) ? 1UL : 0UL;
    borrow = b1 + b2;
    return d2;
}

// Helper: reduce one Uint<3> coefficient mod p_i (returns 0 if idx >= src_len or all limbs 0).
inline uint unpack_q3_modp(
    device const ulong* src_p,
    uint idx,
    uint src_len,
    uint p,
    ulong mu,
    uint pow64,
    uint pow128
) {
    if (idx >= src_len) return 0u;
    ulong off = (ulong)idx * 3UL;
    ulong v0 = src_p[off];
    ulong v1 = src_p[off + 1UL];
    ulong v2 = src_p[off + 2UL];
    if ((v0 | v1 | v2) == 0UL) return 0u;
    uint r0 = reduce64_modp(v0, p, mu);
    uint r1 = reduce64_modp(v1, p, mu);
    uint r2 = reduce64_modp(v2, p, mu);
    ulong sum = (ulong)r0 + (ulong)r1 * (ulong)pow64 + (ulong)r2 * (ulong)pow128;
    return reduce64_modp(sum, p, mu);
}

// 1A. Coalesced Fused Uint<3>->mod p_i + 10-Stage DIF NTT (for N == 1024, ZERO bit-reversal!).
kernel void ntt_pm_unpack_dif1024(
    constant PmNttParams& prm     [[buffer(0)]],
    device const ulong* src_q3    [[buffer(1)]],
    device uint* dst              [[buffer(2)]],
    device const uint2* twiddles  [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]]
) {
    uint poly = tg_pos.y;
    if (poly >= prm.num_polys) return;

    threadgroup uint sdata[1024];
    uint n = prm.n;
    uint p = prm.p;
    ulong mu = prm.mu_barrett;
    uint pow64 = prm.pow64_mod_p;
    uint pow128 = prm.pow128_mod_p;
    uint src_len = prm.src_len;
    device const ulong* src_p = src_q3 + (ulong)poly * (ulong)src_len * 3UL;
    device uint* dst_p = dst + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint base = tg_pos.x * 1024u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        sdata[loc] = unpack_q3_modp(src_p, base + loc, src_len, p, mu, pow64, pow128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 9; s >= 0; --s) {
        uint su = uint(s);
        uint half_l = 1u << su;
        #pragma unroll
        for (uint k = 0u; k < 2u; k++) {
            uint b_id = tid + k * 256u;
            uint j = b_id & (half_l - 1u);
            uint blk = (b_id >> su) << (su + 1u);
            uint a_i = blk + j;
            uint b_i = a_i + half_l;
            uint2 tw = tw_p[half_l + j];
            uint u = sdata[a_i];
            uint v = sdata[b_i];
            sdata[a_i] = add_mod(u, v, p);
            sdata[b_i] = mul_shoup(sub_mod(u, v, p), tw.x, tw.y, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        dst_p[base + loc] = sdata[loc];
    }
}

// 1B. Coalesced Fused Uint<3>->mod p_i + Top Radix-2 DIF Stage (odd log_n - 10, e.g. N=32768!).
kernel void ntt_pm_unpack_dif_r2(
    constant PmNttParams& prm     [[buffer(0)]],
    device const ulong* src_q3    [[buffer(1)]],
    device uint* dst              [[buffer(2)]],
    device const uint2* twiddles  [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint poly = gid.y;
    uint half_l = prm.n >> 1u;
    if (gid.x >= half_l || poly >= prm.num_polys) return;

    uint n = prm.n;
    uint p = prm.p;
    ulong mu = prm.mu_barrett;
    uint pow64 = prm.pow64_mod_p;
    uint pow128 = prm.pow128_mod_p;
    uint src_len = prm.src_len;
    device const ulong* src_p = src_q3 + (ulong)poly * (ulong)src_len * 3UL;
    device uint* dst_p = dst + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint j = gid.x;
    uint u = unpack_q3_modp(src_p, j, src_len, p, mu, pow64, pow128);
    uint v = unpack_q3_modp(src_p, j + half_l, src_len, p, mu, pow64, pow128);
    uint2 tw = tw_p[half_l + j];
    dst_p[j] = add_mod(u, v, p);
    dst_p[j + half_l] = mul_shoup(sub_mod(u, v, p), tw.x, tw.y, p);
}

// 1C. Coalesced Fused Uint<3>->mod p_i + Top Radix-4 DIF Stage (even log_n - 10 >= 2!).
kernel void ntt_pm_unpack_dif_r4(
    constant PmNttParams& prm     [[buffer(0)]],
    device const ulong* src_q3    [[buffer(1)]],
    device uint* dst              [[buffer(2)]],
    device const uint2* twiddles  [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint poly = gid.y;
    uint quarter = prm.n >> 2u;
    if (gid.x >= quarter || poly >= prm.num_polys) return;

    uint n = prm.n;
    uint half_l = quarter << 1u;
    uint p = prm.p;
    ulong mu = prm.mu_barrett;
    uint pow64 = prm.pow64_mod_p;
    uint pow128 = prm.pow128_mod_p;
    uint src_len = prm.src_len;
    device const ulong* src_p = src_q3 + (ulong)poly * (ulong)src_len * 3UL;
    device uint* dst_p = dst + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint j = gid.x;
    uint x0 = unpack_q3_modp(src_p, j, src_len, p, mu, pow64, pow128);
    uint x1 = unpack_q3_modp(src_p, j + quarter, src_len, p, mu, pow64, pow128);
    uint x2 = unpack_q3_modp(src_p, j + half_l, src_len, p, mu, pow64, pow128);
    uint x3 = unpack_q3_modp(src_p, j + half_l + quarter, src_len, p, mu, pow64, pow128);

    uint2 tw_a = tw_p[half_l + j];
    uint2 tw_b = tw_p[half_l + j + quarter];
    uint2 tw_q = tw_p[quarter + j];

    uint t0 = add_mod(x0, x2, p);
    uint t2 = mul_shoup(sub_mod(x0, x2, p), tw_a.x, tw_a.y, p);
    uint t1 = add_mod(x1, x3, p);
    uint t3 = mul_shoup(sub_mod(x1, x3, p), tw_b.x, tw_b.y, p);

    dst_p[j] = add_mod(t0, t1, p);
    dst_p[j + quarter] = mul_shoup(sub_mod(t0, t1, p), tw_q.x, tw_q.y, p);
    dst_p[j + half_l] = add_mod(t2, t3, p);
    dst_p[j + half_l + quarter] = mul_shoup(sub_mod(t2, t3, p), tw_q.x, tw_q.y, p);
}

// 1D. In-Place Coalesced Global Radix-4 Gentleman-Sande DIF Butterfly (stages s+1 then s).
kernel void ntt_pm_stage_dif_radix4(
    constant PmNttParams& prm     [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint poly = gid.y;
    uint quarter_total = prm.n >> 2u;
    if (gid.x >= quarter_total || poly >= prm.num_polys) return;

    uint n = prm.n;
    uint p = prm.p;
    device uint* d_p = data + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint quarter = prm.half_len;      // 1 << s
    uint half_l = quarter << 1u;      // 1 << (s + 1)
    uint s = prm.stage_shift;
    uint j = gid.x & (quarter - 1u);
    uint blk = (gid.x >> s) << (s + 2u);
    uint i0 = blk + j;
    uint i1 = i0 + quarter;
    uint i2 = i1 + quarter;
    uint i3 = i2 + quarter;

    uint2 tw_a = tw_p[half_l + j];
    uint2 tw_b = tw_p[half_l + j + quarter];
    uint2 tw_q = tw_p[quarter + j];

    uint x0 = d_p[i0];
    uint x1 = d_p[i1];
    uint x2 = d_p[i2];
    uint x3 = d_p[i3];

    uint t0 = add_mod(x0, x2, p);
    uint t2 = mul_shoup(sub_mod(x0, x2, p), tw_a.x, tw_a.y, p);
    uint t1 = add_mod(x1, x3, p);
    uint t3 = mul_shoup(sub_mod(x1, x3, p), tw_b.x, tw_b.y, p);

    d_p[i0] = add_mod(t0, t1, p);
    d_p[i1] = mul_shoup(sub_mod(t0, t1, p), tw_q.x, tw_q.y, p);
    d_p[i2] = add_mod(t2, t3, p);
    d_p[i3] = mul_shoup(sub_mod(t2, t3, p), tw_q.x, tw_q.y, p);
}

// 1E. In-Place Coalesced 10-Stage DIF in 4 KB TG SRAM (s = 9 down to 0, produces bit-reversed NTT!).
kernel void ntt_pm_dif_small1024(
    constant PmNttParams& prm     [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]]
) {
    uint poly = tg_pos.y;
    if (poly >= prm.num_polys) return;

    threadgroup uint sdata[1024];
    uint n = prm.n;
    uint p = prm.p;
    device uint* d_p = data + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint base = tg_pos.x * 1024u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        sdata[loc] = d_p[base + loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 9; s >= 0; --s) {
        uint su = uint(s);
        uint half_l = 1u << su;
        #pragma unroll
        for (uint k = 0u; k < 2u; k++) {
            uint b_id = tid + k * 256u;
            uint j = b_id & (half_l - 1u);
            uint blk = (b_id >> su) << (su + 1u);
            uint a_i = blk + j;
            uint b_i = a_i + half_l;
            uint2 tw = tw_p[half_l + j];
            uint u = sdata[a_i];
            uint v = sdata[b_i];
            sdata[a_i] = add_mod(u, v, p);
            sdata[b_i] = mul_shoup(sub_mod(u, v, p), tw.x, tw.y, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        d_p[base + loc] = sdata[loc];
    }
}

// 2. Zero-Bitrev 100%-Coalesced Linear Load + 10 DIT Stages in 4 KB TG SRAM (Inverse NTT of bit-rev C!).
kernel void ntt_pm_dit_small1024(
    constant PmNttParams& prm     [[buffer(0)]],
    device const uint* src        [[buffer(1)]],
    device uint* dst              [[buffer(2)]],
    device const uint2* twiddles  [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 tg_pos                  [[threadgroup_position_in_grid]]
) {
    uint poly = tg_pos.y;
    if (poly >= prm.num_polys) return;

    threadgroup uint sdata[1024];
    uint n = prm.n;
    uint p = prm.p;
    device const uint* src_p = src + (ulong)poly * (ulong)n;
    device uint* dst_p = dst + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint base = tg_pos.x * 1024u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        sdata[loc] = src_p[base + loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < 10u; ++s) {
        uint half_l = 1u << s;
        #pragma unroll
        for (uint k = 0u; k < 2u; k++) {
            uint b_id = tid + k * 256u;
            uint j = b_id & (half_l - 1u);
            uint blk = (b_id >> s) << (s + 1u);
            uint a_i = blk + j;
            uint b_i = a_i + half_l;
            uint2 tw = tw_p[half_l + j];
            uint u = sdata[a_i];
            uint v = mul_shoup(sdata[b_i], tw.x, tw.y, p);
            sdata[a_i] = add_mod(u, v, p);
            sdata[b_i] = sub_mod(u, v, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint loc = tid + k * 256u;
        dst_p[base + loc] = sdata[loc];
    }
}

// 3. Batched Radix-4 Global DIT Butterfly (TWO consecutive stages in ONE pass across ALL polys!).
kernel void ntt_pm_stage_radix4(
    constant PmNttParams& prm     [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint poly = gid.y;
    uint quarter_total = prm.n >> 2u;
    if (gid.x >= quarter_total || poly >= prm.num_polys) return;

    uint n = prm.n;
    uint p = prm.p;
    device uint* d_p = data + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint quarter = prm.half_len;
    uint half_l = quarter << 1u;
    uint s = prm.stage_shift;
    uint j = gid.x & (quarter - 1u);
    uint blk = (gid.x >> s) << (s + 2u);
    uint i0 = blk + j;
    uint i1 = i0 + quarter;
    uint i2 = i1 + quarter;
    uint i3 = i2 + quarter;

    uint2 tw_s = tw_p[quarter + j];
    uint2 tw_a = tw_p[half_l + j];
    uint2 tw_b = tw_p[half_l + j + quarter];

    uint x0 = d_p[i0];
    uint x1 = d_p[i1];
    uint x2 = d_p[i2];
    uint x3 = d_p[i3];

    uint v1 = mul_shoup(x1, tw_s.x, tw_s.y, p);
    uint t0 = add_mod(x0, v1, p);
    uint t1 = sub_mod(x0, v1, p);

    uint v3s = mul_shoup(x3, tw_s.x, tw_s.y, p);
    uint t2 = add_mod(x2, v3s, p);
    uint t3 = sub_mod(x2, v3s, p);

    uint va = mul_shoup(t2, tw_a.x, tw_a.y, p);
    uint vb = mul_shoup(t3, tw_b.x, tw_b.y, p);

    d_p[i0] = add_mod(t0, va, p);
    d_p[i2] = sub_mod(t0, va, p);
    d_p[i1] = add_mod(t1, vb, p);
    d_p[i3] = sub_mod(t1, vb, p);
}

// 4. Batched Global Radix-2 DIT Butterfly (trailing odd stage).
kernel void ntt_pm_stage_global(
    constant PmNttParams& prm     [[buffer(0)]],
    device uint* data             [[buffer(1)]],
    device const uint2* twiddles  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint poly = gid.y;
    uint half_total = prm.n >> 1u;
    if (gid.x >= half_total || poly >= prm.num_polys) return;

    uint n = prm.n;
    uint p = prm.p;
    device uint* d_p = data + (ulong)poly * (ulong)n;
    device const uint2* tw_p = twiddles + prm.tw_offset;

    uint half_l = prm.half_len;
    uint s = prm.stage_shift;
    uint j = gid.x & (half_l - 1u);
    uint blk = (gid.x >> s) << (s + 1u);
    uint a_i = blk + j;
    uint b_i = a_i + half_l;

    uint2 tw = tw_p[half_l + j];
    uint u = d_p[a_i];
    uint v = mul_shoup(d_p[b_i], tw.x, tw.y, p);
    d_p[a_i] = add_mod(u, v, p);
    d_p[b_i] = sub_mod(u, v, p);
}

// 5. 4x4 Register-Tiled Pointwise GEMM mod p_i (2x fewer A/B DRAM reads, ZERO add_mod, 4-term Barrett flush!).
// Invariant: for all p <= 2_130_706_433, 4*(p-1)^2 + (p-1) = 1.816e19 < UINT64_MAX = 1.845e19 (exact overflow-free!).
kernel void ntt_pm_gemm_modp_4x4(
    constant PmNttParams& prm     [[buffer(0)]],
    device const uint* a_ntt      [[buffer(1)]],
    device const uint* b_ntt      [[buffer(2)]],
    device uint* c_ntt            [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint n = prm.n;
    if (t >= n) return;

    uint r_rows = prm.r_rows;
    uint k_inner = prm.k_inner;
    uint c_cols = prm.c_cols;
    uint c_tiles = (c_cols + 3u) >> 2u;
    uint r0 = (gid.y / c_tiles) << 2u;
    uint c0 = (gid.y % c_tiles) << 2u;
    if (r0 >= r_rows || c0 >= c_cols) return;

    uint p = prm.p;
    ulong mu = prm.mu_barrett;
    ulong n_ul = (ulong)n;
    ulong b_stride = (ulong)c_cols * n_ul;

    bool hr1 = (r0 + 1u < r_rows);
    bool hr2 = (r0 + 2u < r_rows);
    bool hr3 = (r0 + 3u < r_rows);
    bool hc1 = (c0 + 1u < c_cols);
    bool hc2 = (c0 + 2u < c_cols);
    bool hc3 = (c0 + 3u < c_cols);

    ulong a0_b = (ulong)(r0 * k_inner) * n_ul + (ulong)t;
    ulong a1_b = hr1 ? ((ulong)((r0 + 1u) * k_inner) * n_ul + (ulong)t) : 0UL;
    ulong a2_b = hr2 ? ((ulong)((r0 + 2u) * k_inner) * n_ul + (ulong)t) : 0UL;
    ulong a3_b = hr3 ? ((ulong)((r0 + 3u) * k_inner) * n_ul + (ulong)t) : 0UL;

    ulong m00 = 0UL, m01 = 0UL, m02 = 0UL, m03 = 0UL;
    ulong m10 = 0UL, m11 = 0UL, m12 = 0UL, m13 = 0UL;
    ulong m20 = 0UL, m21 = 0UL, m22 = 0UL, m23 = 0UL;
    ulong m30 = 0UL, m31 = 0UL, m32 = 0UL, m33 = 0UL;

    for (uint k0 = 0u; k0 < k_inner; k0 += 4u) {
        uint kend = min(k0 + 4u, k_inner);
        for (uint k = k0; k < kend; k++) {
            ulong koff = (ulong)k * n_ul;
            ulong av0 = (ulong)a_ntt[a0_b + koff];
            ulong av1 = hr1 ? (ulong)a_ntt[a1_b + koff] : 0UL;
            ulong av2 = hr2 ? (ulong)a_ntt[a2_b + koff] : 0UL;
            ulong av3 = hr3 ? (ulong)a_ntt[a3_b + koff] : 0UL;

            ulong brow = (ulong)k * b_stride + (ulong)t + (ulong)c0 * n_ul;
            ulong bv0 = (ulong)b_ntt[brow];
            ulong bv1 = hc1 ? (ulong)b_ntt[brow + n_ul] : 0UL;
            ulong bv2 = hc2 ? (ulong)b_ntt[brow + n_ul * 2UL] : 0UL;
            ulong bv3 = hc3 ? (ulong)b_ntt[brow + n_ul * 3UL] : 0UL;

            m00 += av0 * bv0; m01 += av0 * bv1; m02 += av0 * bv2; m03 += av0 * bv3;
            m10 += av1 * bv0; m11 += av1 * bv1; m12 += av1 * bv2; m13 += av1 * bv3;
            m20 += av2 * bv0; m21 += av2 * bv1; m22 += av2 * bv2; m23 += av2 * bv3;
            m30 += av3 * bv0; m31 += av3 * bv1; m32 += av3 * bv2; m33 += av3 * bv3;
        }
        m00 = (ulong)reduce64_modp(m00, p, mu);
        if (hc1) m01 = (ulong)reduce64_modp(m01, p, mu);
        if (hc2) m02 = (ulong)reduce64_modp(m02, p, mu);
        if (hc3) m03 = (ulong)reduce64_modp(m03, p, mu);
        if (hr1) {
            m10 = (ulong)reduce64_modp(m10, p, mu);
            if (hc1) m11 = (ulong)reduce64_modp(m11, p, mu);
            if (hc2) m12 = (ulong)reduce64_modp(m12, p, mu);
            if (hc3) m13 = (ulong)reduce64_modp(m13, p, mu);
        }
        if (hr2) {
            m20 = (ulong)reduce64_modp(m20, p, mu);
            if (hc1) m21 = (ulong)reduce64_modp(m21, p, mu);
            if (hc2) m22 = (ulong)reduce64_modp(m22, p, mu);
            if (hc3) m23 = (ulong)reduce64_modp(m23, p, mu);
        }
        if (hr3) {
            m30 = (ulong)reduce64_modp(m30, p, mu);
            if (hc1) m31 = (ulong)reduce64_modp(m31, p, mu);
            if (hc2) m32 = (ulong)reduce64_modp(m32, p, mu);
            if (hc3) m33 = (ulong)reduce64_modp(m33, p, mu);
        }
    }

    ulong c0_b = (ulong)(r0 * c_cols + c0) * n_ul + (ulong)t;
    c_ntt[c0_b] = (uint)m00;
    if (hc1) c_ntt[c0_b + n_ul] = (uint)m01;
    if (hc2) c_ntt[c0_b + n_ul * 2UL] = (uint)m02;
    if (hc3) c_ntt[c0_b + n_ul * 3UL] = (uint)m03;
    if (hr1) {
        ulong c1_b = c0_b + b_stride;
        c_ntt[c1_b] = (uint)m10;
        if (hc1) c_ntt[c1_b + n_ul] = (uint)m11;
        if (hc2) c_ntt[c1_b + n_ul * 2UL] = (uint)m12;
        if (hc3) c_ntt[c1_b + n_ul * 3UL] = (uint)m13;
    }
    if (hr2) {
        ulong c2_b = c0_b + b_stride * 2UL;
        c_ntt[c2_b] = (uint)m20;
        if (hc1) c_ntt[c2_b + n_ul] = (uint)m21;
        if (hc2) c_ntt[c2_b + n_ul * 2UL] = (uint)m22;
        if (hc3) c_ntt[c2_b + n_ul * 3UL] = (uint)m23;
    }
    if (hr3) {
        ulong c3_b = c0_b + b_stride * 3UL;
        c_ntt[c3_b] = (uint)m30;
        if (hc1) c_ntt[c3_b + n_ul] = (uint)m31;
        if (hc2) c_ntt[c3_b + n_ul * 2UL] = (uint)m32;
        if (hc3) c_ntt[c3_b + n_ul * 3UL] = (uint)m33;
    }
}

struct PmCrtBatchParams {
    uint32_t n;
    uint32_t total_cells;
    uint32_t out_lo;
    uint32_t actual_out;
    uint32_t batch_cnt;    // 1..6 primes accumulated in registers per pass!
    uint32_t is_first;     // 1 -> skip reading c_acc/frac_acc
    uint32_t is_last;      // 1 -> FUSE 1-limb Montgomery REDC finalize directly into out_q3!
    uint32_t _pad;
    uint32_t p[6];
    uint32_t scale_final[6];
    uint32_t scale_shoup[6];
    uint32_t _pad2[2];
    uint64_t inv_p_87[6];
    uint64_t crt_w[6][4];
    uint64_t q_limbs[4];
    uint64_t q16_limbs[4];
    uint64_t p_mod_q[4];
    uint64_t q_inv64;
    uint64_t _pad_tail;
};

// 6. Multi-Prime (up to 6x) Batched CRT Accumulator + Fused Finalize REDC!
// Cuts c_acc + frac_acc DRAM R/W up to 12.5x (only 1 write + 1 read across all 12 primes!).
kernel void ntt_pm_crt_accum_batch(
    constant PmCrtBatchParams& prm [[buffer(0)]],
    device const uint* c_inv_ring  [[buffer(1)]],
    device ulong* c_acc            [[buffer(2)]],
    device ulong* frac_acc         [[buffer(3)]],
    device ulong* out_q3           [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint cell = gid.y;
    uint actual_out = prm.actual_out;
    uint total_cells = prm.total_cells;
    if (t >= actual_out || cell >= total_cells) return;

    ulong idx = (ulong)cell * (ulong)actual_out + (ulong)t;
    ulong base4 = idx * 4UL;
    ulong a0, a1, a2, a3, f_cur;
    if (prm.is_first != 0u) {
        a0 = 0UL; a1 = 0UL; a2 = 0UL; a3 = 0UL;
        f_cur = (1UL << 55);
    } else {
        a0 = c_acc[base4];
        a1 = c_acc[base4 + 1UL];
        a2 = c_acc[base4 + 2UL];
        a3 = c_acc[base4 + 3UL];
        f_cur = frac_acc[idx];
    }

    ulong slot_stride = (ulong)total_cells * (ulong)prm.n;
    ulong coeff_off = (ulong)cell * (ulong)prm.n + (ulong)(prm.out_lo + t);
    uint bcnt = prm.batch_cnt;
    for (uint bi = 0u; bi < bcnt; bi++) {
        uint raw = c_inv_ring[(ulong)bi * slot_stride + coeff_off];
        uint yi = mul_shoup(raw, prm.scale_final[bi], prm.scale_shoup[bi], prm.p[bi]);
        ulong y64 = (ulong)yi;
        f_cur += mulhi(y64 << 33, prm.inv_p_87[bi]);
        if (y64 != 0UL) {
            ulong w0 = prm.crt_w[bi][0];
            ulong w1 = prm.crt_w[bi][1];
            ulong w2 = prm.crt_w[bi][2];
            ulong p0_lo = y64 * w0; ulong p0_hi = mulhi(y64, w0);
            ulong p1_lo = y64 * w1; ulong p1_hi = mulhi(y64, w1);
            ulong p2_lo = y64 * w2; ulong p2_hi = mulhi(y64, w2);
            ulong cy = 0UL;
            a0 = addc_u64(a0, p0_lo, cy);
            a1 = addc_u64(a1, p1_lo, cy);
            a2 = addc_u64(a2, p2_lo, cy);
            a3 = a3 + cy;
            cy = 0UL;
            a1 = addc_u64(a1, p0_hi, cy);
            a2 = addc_u64(a2, p1_hi, cy);
            a3 = a3 + p2_hi + cy;
        }
    }

    if (prm.is_last == 0u) {
        c_acc[base4] = a0;
        c_acc[base4 + 1UL] = a1;
        c_acc[base4 + 2UL] = a2;
        c_acc[base4 + 3UL] = a3;
        frac_acc[idx] = f_cur;
        return;
    }

    // Fused Final 1-Limb Montgomery REDC -> Canonical Uint<3> in [0, q) directly to out_q3!
    ulong k = f_cur >> 56;
    ulong out3 = idx * 3UL;
    if ((a0 | a1 | a2 | a3 | k) == 0UL) {
        out_q3[out3] = 0UL;
        out_q3[out3 + 1UL] = 0UL;
        out_q3[out3 + 2UL] = 0UL;
        return;
    }

    ulong cy = 0UL;
    ulong t0 = addc_u64(a0, prm.q16_limbs[0], cy);
    ulong t1 = addc_u64(a1, prm.q16_limbs[1], cy);
    ulong t2 = addc_u64(a2, prm.q16_limbs[2], cy);
    ulong t3 = a3 + prm.q16_limbs[3] + cy;

    if (k != 0UL) {
        ulong pq0 = prm.p_mod_q[0];
        ulong pq1 = prm.p_mod_q[1];
        ulong pq2 = prm.p_mod_q[2];
        ulong k0_lo = k * pq0; ulong k0_hi = mulhi(k, pq0);
        ulong k1_lo = k * pq1; ulong k1_hi = mulhi(k, pq1);
        ulong k2_lo = k * pq2; ulong k2_hi = mulhi(k, pq2);
        ulong ckp = 0UL;
        ulong kp0 = k0_lo;
        ulong kp1 = addc_u64(k1_lo, k0_hi, ckp);
        ulong kp2 = addc_u64(k2_lo, k1_hi, ckp);
        ulong kp3 = k2_hi + ckp;
        ulong bw = 0UL;
        t0 = subb_u64(t0, kp0, bw);
        t1 = subb_u64(t1, kp1, bw);
        t2 = subb_u64(t2, kp2, bw);
        t3 = t3 - kp3 - bw;
    }

    ulong q0 = prm.q_limbs[0];
    ulong q1 = prm.q_limbs[1];
    ulong q2 = prm.q_limbs[2];
    ulong m0 = t0 * prm.q_inv64;
    ulong m0_lo = m0 * q0; ulong m0_hi = mulhi(m0, q0);
    ulong m1_lo = m0 * q1; ulong m1_hi = mulhi(m0, q1);
    ulong m2_lo = m0 * q2; ulong m2_hi = mulhi(m0, q2);

    ulong s0 = t0 + m0_lo;
    ulong c_lo = (s0 < t0) ? 1UL : 0UL;
    ulong u0 = addc_u64(t1, m1_lo, c_lo);
    ulong u1 = addc_u64(t2, m2_lo, c_lo);
    ulong u2 = t3 + c_lo;
    ulong u3 = (u2 < t3) ? 1UL : 0UL;

    ulong c_hi = 0UL;
    u0 = addc_u64(u0, m0_hi, c_hi);
    u1 = addc_u64(u1, m1_hi, c_hi);
    u2 = addc_u64(u2, m2_hi, c_hi);
    u3 = u3 + c_hi;

    ulong bw2 = 0UL;
    ulong d0 = subb_u64(u0, q0, bw2);
    ulong d1 = subb_u64(u1, q1, bw2);
    ulong d2 = subb_u64(u2, q2, bw2);
    bool keep_u = (u3 == 0UL) && (bw2 != 0UL);

    out_q3[out3] = keep_u ? u0 : d0;
    out_q3[out3 + 1UL] = keep_u ? u1 : d1;
    out_q3[out3 + 2UL] = keep_u ? u2 : d2;
}

// 5B. Fallback 2x2 Register-Tiled Pointwise GEMM mod p_i (for tiny R < 4 or C < 4).
kernel void ntt_pm_gemm_modp(
    constant PmNttParams& prm     [[buffer(0)]],
    device const uint* a_ntt      [[buffer(1)]],
    device const uint* b_ntt      [[buffer(2)]],
    device uint* c_ntt            [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint n = prm.n;
    if (t >= n) return;

    uint r_rows = prm.r_rows;
    uint k_inner = prm.k_inner;
    uint c_cols = prm.c_cols;
    uint c_tiles = (c_cols + 1u) >> 1u;
    uint r0 = (gid.y / c_tiles) << 1u;
    uint c0 = (gid.y % c_tiles) << 1u;
    if (r0 >= r_rows || c0 >= c_cols) return;
    uint r1 = r0 + 1u;
    uint c1 = c0 + 1u;
    bool has_r1 = (r1 < r_rows);
    bool has_c1 = (c1 < c_cols);

    uint p = prm.p;
    ulong mu = prm.mu_barrett;
    ulong n_ul = (ulong)n;
    ulong a0_base = (ulong)(r0 * k_inner) * n_ul + (ulong)t;
    ulong a1_base = has_r1 ? ((ulong)(r1 * k_inner) * n_ul + (ulong)t) : 0UL;
    ulong b_stride = (ulong)c_cols * n_ul;

    uint s00 = 0u, s01 = 0u, s10 = 0u, s11 = 0u;
    for (uint k0 = 0u; k0 < k_inner; k0 += 4u) {
        uint kend = min(k0 + 4u, k_inner);
        ulong acc00 = 0UL, acc01 = 0UL, acc10 = 0UL, acc11 = 0UL;
        for (uint k = k0; k < kend; k++) {
            uint av0 = a_ntt[a0_base + (ulong)k * n_ul];
            uint av1 = has_r1 ? a_ntt[a1_base + (ulong)k * n_ul] : 0u;
            ulong b_row = (ulong)k * b_stride + (ulong)t;
            uint bv0 = b_ntt[b_row + (ulong)c0 * n_ul];
            uint bv1 = has_c1 ? b_ntt[b_row + (ulong)c1 * n_ul] : 0u;
            acc00 += (ulong)av0 * (ulong)bv0;
            if (has_c1) acc01 += (ulong)av0 * (ulong)bv1;
            if (has_r1) acc10 += (ulong)av1 * (ulong)bv0;
            if (has_r1 && has_c1) acc11 += (ulong)av1 * (ulong)bv1;
        }
        s00 = add_mod(s00, reduce64_modp(acc00, p, mu), p);
        if (has_c1) s01 = add_mod(s01, reduce64_modp(acc01, p, mu), p);
        if (has_r1) s10 = add_mod(s10, reduce64_modp(acc10, p, mu), p);
        if (has_r1 && has_c1) s11 = add_mod(s11, reduce64_modp(acc11, p, mu), p);
    }

    c_ntt[(ulong)(r0 * c_cols + c0) * n_ul + (ulong)t] = s00;
    if (has_c1) c_ntt[(ulong)(r0 * c_cols + c1) * n_ul + (ulong)t] = s01;
    if (has_r1) c_ntt[(ulong)(r1 * c_cols + c0) * n_ul + (ulong)t] = s10;
    if (has_r1 && has_c1) c_ntt[(ulong)(r1 * c_cols + c1) * n_ul + (ulong)t] = s11;
}

// 6. Streaming Per-Prime CRT Accumulator (fuses inv_n * P_i^{-1} scale + Q8.56 quotient + 4-limb sum!).
kernel void ntt_pm_crt_accum(
    constant PmNttParams& prm     [[buffer(0)]],
    device const uint* c_inv      [[buffer(1)]],
    device ulong* c_acc           [[buffer(2)]],
    device ulong* frac_acc        [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint cell = gid.y;
    uint actual_out = prm.actual_out;
    uint total_cells = prm.r_rows * prm.c_cols;
    if (t >= actual_out || cell >= total_cells) return;

    uint raw = c_inv[(ulong)cell * (ulong)prm.n + (ulong)(prm.out_lo + t)];
    uint yi = mul_shoup(raw, prm.scale_final, prm.scale_shoup, prm.p);
    ulong y64 = (ulong)yi;

    ulong idx = (ulong)cell * (ulong)actual_out + (ulong)t;
    ulong term_q56 = mulhi(y64 << 33, prm.inv_p_87);

    ulong a0, a1, a2, a3, f_cur;
    if (prm.prime_idx == 0u) {
        a0 = 0UL; a1 = 0UL; a2 = 0UL; a3 = 0UL;
        f_cur = (1UL << 55) + term_q56;
    } else {
        ulong base4 = idx * 4UL;
        a0 = c_acc[base4];
        a1 = c_acc[base4 + 1UL];
        a2 = c_acc[base4 + 2UL];
        a3 = c_acc[base4 + 3UL];
        f_cur = frac_acc[idx] + term_q56;
    }

    if (y64 != 0UL) {
        ulong w0 = prm.crt_w[0];
        ulong w1 = prm.crt_w[1];
        ulong w2 = prm.crt_w[2];
        ulong p0_lo = y64 * w0; ulong p0_hi = mulhi(y64, w0);
        ulong p1_lo = y64 * w1; ulong p1_hi = mulhi(y64, w1);
        ulong p2_lo = y64 * w2; ulong p2_hi = mulhi(y64, w2);
        ulong cy = 0UL;
        a0 = addc_u64(a0, p0_lo, cy);
        a1 = addc_u64(a1, p1_lo, cy);
        a2 = addc_u64(a2, p2_lo, cy);
        a3 = a3 + cy;
        cy = 0UL;
        a1 = addc_u64(a1, p0_hi, cy);
        a2 = addc_u64(a2, p1_hi, cy);
        a3 = a3 + p2_hi + cy;
    }

    ulong base4 = idx * 4UL;
    c_acc[base4] = a0;
    c_acc[base4 + 1UL] = a1;
    c_acc[base4 + 2UL] = a2;
    c_acc[base4 + 3UL] = a3;
    frac_acc[idx] = f_cur;
}

// 7. Exact Final CRT Reduction mod q via Single 1-Limb Montgomery REDC -> Canonical Uint<3> in [0, q)!
kernel void ntt_pm_crt_finalize(
    constant PmNttParams& prm     [[buffer(0)]],
    device const ulong* c_acc     [[buffer(1)]],
    device const ulong* frac_acc  [[buffer(2)]],
    device ulong* out_q3          [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint cell = gid.y;
    uint actual_out = prm.actual_out;
    uint total_cells = prm.r_rows * prm.c_cols;
    if (t >= actual_out || cell >= total_cells) return;

    ulong idx = (ulong)cell * (ulong)actual_out + (ulong)t;
    ulong base4 = idx * 4UL;
    ulong a0 = c_acc[base4];
    ulong a1 = c_acc[base4 + 1UL];
    ulong a2 = c_acc[base4 + 2UL];
    ulong a3 = c_acc[base4 + 3UL];

    // Fast path: exact zero
    ulong k = frac_acc[idx] >> 56;
    if ((a0 | a1 | a2 | a3 | k) == 0UL) {
        ulong out3 = idx * 3UL;
        out_q3[out3] = 0UL;
        out_q3[out3 + 1UL] = 0UL;
        out_q3[out3 + 2UL] = 0UL;
        return;
    }

    // T = c_acc + 16*q - k * P_q (guaranteed non-negative & < 2^36 * q < 2^228!)
    ulong cy = 0UL;
    ulong t0 = addc_u64(a0, prm.q16_limbs[0], cy);
    ulong t1 = addc_u64(a1, prm.q16_limbs[1], cy);
    ulong t2 = addc_u64(a2, prm.q16_limbs[2], cy);
    ulong t3 = a3 + prm.q16_limbs[3] + cy;

    if (k != 0UL) {
        ulong pq0 = prm.p_mod_q[0];
        ulong pq1 = prm.p_mod_q[1];
        ulong pq2 = prm.p_mod_q[2];
        ulong k0_lo = k * pq0; ulong k0_hi = mulhi(k, pq0);
        ulong k1_lo = k * pq1; ulong k1_hi = mulhi(k, pq1);
        ulong k2_lo = k * pq2; ulong k2_hi = mulhi(k, pq2);
        ulong ckp = 0UL;
        ulong kp0 = k0_lo;
        ulong kp1 = addc_u64(k1_lo, k0_hi, ckp);
        ulong kp2 = addc_u64(k2_lo, k1_hi, ckp);
        ulong kp3 = k2_hi + ckp;
        ulong bw = 0UL;
        t0 = subb_u64(t0, kp0, bw);
        t1 = subb_u64(t1, kp1, bw);
        t2 = subb_u64(t2, kp2, bw);
        t3 = t3 - kp3 - bw;
    }

    // Single 1-limb Montgomery REDC: U = (T + m0 * q) >> 64 (exact < 2 * q!)
    ulong q0 = prm.q_limbs[0];
    ulong q1 = prm.q_limbs[1];
    ulong q2 = prm.q_limbs[2];
    ulong m0 = t0 * prm.q_inv64;
    ulong m0_lo = m0 * q0; ulong m0_hi = mulhi(m0, q0);
    ulong m1_lo = m0 * q1; ulong m1_hi = mulhi(m0, q1);
    ulong m2_lo = m0 * q2; ulong m2_hi = mulhi(m0, q2);

    ulong s0 = t0 + m0_lo;
    ulong c_lo = (s0 < t0) ? 1UL : 0UL;
    ulong u0 = addc_u64(t1, m1_lo, c_lo);
    ulong u1 = addc_u64(t2, m2_lo, c_lo);
    ulong u2 = t3 + c_lo;
    ulong u3 = (u2 < t3) ? 1UL : 0UL;

    ulong c_hi = 0UL;
    u0 = addc_u64(u0, m0_hi, c_hi);
    u1 = addc_u64(u1, m1_hi, c_hi);
    u2 = addc_u64(u2, m2_hi, c_hi);
    u3 = u3 + c_hi;

    // Canonical branchless conditional subtract of q
    ulong bw2 = 0UL;
    ulong d0 = subb_u64(u0, q0, bw2);
    ulong d1 = subb_u64(u1, q1, bw2);
    ulong d2 = subb_u64(u2, q2, bw2);
    bool keep_u = (u3 == 0UL) && (bw2 != 0UL);

    ulong out3 = idx * 3UL;
    out_q3[out3] = keep_u ? u0 : d0;
    out_q3[out3 + 1UL] = keep_u ? u1 : d1;
    out_q3[out3 + 2UL] = keep_u ? u2 : d2;
}
