#include <metal_stdlib>
using namespace metal;

// Apple Silicon Metal GPU 4D/5D LLL Root-Sieve Accelerator for 1024-bit Joux-Lercier Polyselect!
// Batches up to ~100 skewed LLL bases simultaneously:
//   - Loads each basis's (b_eval, step_inv, b_der, gram) table (~13.3 KB) ONCE into 1-cycle TG SRAM
//   - 64 threads/TG each sieve one 1D slice `(a0, a1, a2, a3, v in [-v_max, v_max])` across 25 primes <= 97
//     using division-free 32-bit Barrett modular reduction and transposed bank-conflict-free `tg_scores`
//   - Emits deterministic top-4 `(v, net)` hits per slice with zero atomics -> ~1B+ candidates/s on M1 Max!

constant uint POLY_TG_SIZE = 64u;
constant uint POLY_MAX_EVAL = 1152u; // Per-tile TG SRAM budget: 1152 slots (~30.7 KB total < 32 KB TG SRAM!)
constant uint POLY_MAX_MODS = 112u;  // Round 20: up to 112 moduli (all 97 primes <= 509 + {4,8,16,9,27,25,49} = 104!)
constant uint POLY_MAX_TILES = 28u;  // Multi-tile streaming over TG SRAM (1 tile <=97, 6 tiles <=257, 21 tiles <=509!)
constant uint POLY_MAX_DER = 24u;    // sum_{p<=7}  (p + 1) = 21 <= 24
constant uint POLY_MAX_VLEN = 129u;  // v_max <= 64 => 2*v_max + 1 <= 129

struct PolySieveParams {
    uint32_t num_bases;
    uint32_t num_slices;
    uint32_t k_use;
    uint32_t n_p;
    uint32_t v_max;
    uint32_t v_len;
    uint32_t eval_stride;
    uint32_t der_stride;
    uint32_t num_tiles;
    uint32_t tile_p_start[POLY_MAX_TILES];
    uint32_t tile_p_end[POLY_MAX_TILES];
    uint32_t tile_eval_start[POLY_MAX_TILES];
    uint32_t tile_eval_len[POLY_MAX_TILES];
    uint32_t primes[POLY_MAX_MODS];
    uint32_t pts_cnt[POLY_MAX_MODS];    // #P^1(Z/qZ) = (q/p)*(p+1) (p+1 for primes, 6/12/12/30 for 4/8/9/25)
    uint32_t eval_off[POLY_MAX_MODS];
    uint32_t der_off[POLY_MAX_MODS];
    uint32_t use_der[POLY_MAX_MODS];    // 1 iff derivative check enabled for this modulus
    int32_t  bonus[POLY_MAX_MODS];
    int32_t  sing_pen[POLY_MAX_MODS];
    uint32_t neg_vmax_mod[POLY_MAX_MODS];
    uint32_t recip[POLY_MAX_MODS];
};

struct SliceHit {
    int32_t net;
    int16_t v;
    int16_t _pad;
};

inline uint32_t poly_barrett_mod(uint32_t x, uint32_t r, uint32_t recip) {
    uint32_t q = mulhi(x, recip);
    uint32_t rem = x - q * r;
    if (rem >= r) rem -= r;
    if (rem >= r) rem -= r;
    return rem;
}

inline uint32_t poly_rem_euclid(int32_t a, uint32_t r, uint32_t recip) {
    if (a >= 0) return poly_barrett_mod(uint32_t(a), r, recip);
    uint32_t rem = poly_barrett_mod(uint32_t(-a), r, recip);
    return (rem == 0u) ? 0u : (r - rem);
}

inline uint32_t poly_gcd_u32(uint32_t a, uint32_t b) {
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

kernel void jl_root_sieve_batch(
    constant PolySieveParams &params [[buffer(0)]],
    device const uint16_t *b_eval_all [[buffer(1)]],   // [num_bases * 5 * eval_stride]
    device const uint16_t *step_inv_all [[buffer(2)]], // [num_bases * eval_stride]
    device const uint16_t *b_der_all [[buffer(3)]],    // [num_bases * 5 * der_stride]
    device const float *gram_all [[buffer(4)]],        // [num_bases * 25]
    device const short4 *slices [[buffer(5)]],         // [num_slices]
    device SliceHit *out_hits [[buffer(6)]],           // [num_bases * num_slices * 4]
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    if (b_idx >= params.num_bases) return;

    threadgroup uint16_t tg_eval[5u * POLY_MAX_EVAL];
    threadgroup uint16_t tg_sinv[POLY_MAX_EVAL];
    threadgroup uint16_t tg_der[5u * POLY_MAX_DER];
    threadgroup float tg_gram[25u];
    threadgroup int16_t tg_scores[POLY_MAX_VLEN * POLY_TG_SIZE];

    uint eval_stride = params.eval_stride;
    uint der_stride = params.der_stride;
    uint k_use = params.k_use;
    uint step_idx = k_use - 1u;

    // Collaborative 1-cycle TG SRAM load of derivative & Gram tables ONCE per basis
    device const uint16_t *eval_src = b_eval_all + b_idx * (5u * eval_stride);
    device const uint16_t *sinv_src = step_inv_all + b_idx * eval_stride;
    device const uint16_t *der_src = b_der_all + b_idx * (5u * der_stride);
    device const float *gram_src = gram_all + b_idx * 25u;

    uint total_der = k_use * der_stride;
    for (uint i = tid; i < total_der; i += POLY_TG_SIZE) {
        tg_der[i] = der_src[i];
    }
    if (tid < 25u) {
        tg_gram[tid] = gram_src[tid];
    }

    uint slice_idx = tg_pos.x * POLY_TG_SIZE + tid;
    bool active = (slice_idx < params.num_slices);

    short4 sl = active ? slices[slice_idx] : short4(0, 0, 0, 0);
    int32_t a0 = int32_t(sl.x);
    int32_t a1 = int32_t(sl.y);
    int32_t a2 = int32_t(sl.z);
    int32_t a3 = int32_t(sl.w);

    uint v_len = params.v_len;
    int32_t v_max_i = int32_t(params.v_max);

    // Zero transposed bank-conflict-free score slice
    if (active) {
        for (uint idx = 0u; idx < v_len; idx++) {
            tg_scores[idx * POLY_TG_SIZE + tid] = 0;
        }
    }

    // Multi-tile streaming over TG SRAM (1 tile for p<=97, 6 tiles for p<=257 + {4,8,9,25}!)
    // ALL 64 threads participate in collaborative tile loads & barriers before `if (!active) return;`!
    for (uint tile = 0u; tile < params.num_tiles; tile++) {
        uint t_start = params.tile_eval_start[tile];
        uint t_len = params.tile_eval_len[tile];
        for (uint k = 0u; k < k_use; k++) {
            device const uint16_t *src_k = eval_src + k * eval_stride + t_start;
            threadgroup uint16_t *dst_k = tg_eval + k * t_len;
            for (uint i = tid; i < t_len; i += POLY_TG_SIZE) {
                dst_k[i] = src_k[i];
            }
        }
        device const uint16_t *s_src = sinv_src + t_start;
        for (uint i = tid; i < t_len; i += POLY_TG_SIZE) {
            tg_sinv[i] = s_src[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint p_start = params.tile_p_start[tile];
            uint p_end = params.tile_p_end[tile];
            for (uint pi = p_start; pi < p_end; pi++) {
                uint32_t r = params.primes[pi];
                uint32_t n_pts = params.pts_cnt[pi];
                uint32_t recip = params.recip[pi];
                int32_t b_sc = params.bonus[pi];
                int32_t s_pen = params.sing_pen[pi];
                uint32_t neg_vm = params.neg_vmax_mod[pi];
                uint32_t e_off = params.eval_off[pi] - t_start;
                uint32_t d_off = params.der_off[pi];
                bool check_der = (params.use_der[pi] != 0u);

                uint32_t a0m = poly_rem_euclid(a0, r, recip);
                uint32_t a1m = poly_rem_euclid(a1, r, recip);
                uint32_t a2m = (k_use >= 4u) ? poly_rem_euclid(a2, r, recip) : 0u;
                uint32_t a3m = (k_use >= 5u) ? poly_rem_euclid(a3, r, recip) : 0u;

                threadgroup const uint16_t *e0 = tg_eval + e_off;
                threadgroup const uint16_t *e1 = tg_eval + t_len + e_off;
                threadgroup const uint16_t *e2 = tg_eval + 2u * t_len + e_off;
                threadgroup const uint16_t *e3 = tg_eval + 3u * t_len + e_off;
                threadgroup const uint16_t *sinv = tg_sinv + e_off;

                for (uint32_t x = 0u; x < n_pts; x++) {
                    uint32_t bx = a0m * uint32_t(e0[x]) + a1m * uint32_t(e1[x]);
                    if (k_use >= 4u) bx += a2m * uint32_t(e2[x]);
                    if (k_use >= 5u) bx += a3m * uint32_t(e3[x]);
                    bx = poly_barrett_mod(bx, r, recip);

                    uint16_t si = sinv[x];
                    if (si < 0x8000u) {
                        // Fast path: gcd(sv, r) == 1 (all primes up to 32767 & coprime prime-power slots)
                        uint32_t neg_bx = (bx == 0u) ? 0u : (r - bx);
                        uint32_t v_mod = poly_barrett_mod(neg_bx * uint32_t(si), r, recip);
                        uint32_t idx = (v_mod >= neg_vm) ? (v_mod - neg_vm) : (v_mod + r - neg_vm);
                        int32_t delta = b_sc;
                        if (check_der) {
                            uint32_t d0 = uint32_t(tg_der[d_off + x]);
                            uint32_t d1 = uint32_t(tg_der[der_stride + d_off + x]);
                            uint32_t d2 = (k_use >= 4u) ? uint32_t(tg_der[2u * der_stride + d_off + x]) : 0u;
                            uint32_t d3 = (k_use >= 5u) ? uint32_t(tg_der[3u * der_stride + d_off + x]) : 0u;
                            uint32_t ds = uint32_t(tg_der[step_idx * der_stride + d_off + x]);
                            uint32_t dval = poly_barrett_mod(a0m * d0 + a1m * d1 + a2m * d2 + a3m * d3 + v_mod * ds, r, recip);
                            delta = (dval != 0u) ? b_sc : -s_pen;
                        }
                        for (; idx < v_len; idx += r) {
                            int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + delta;
                            tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                        }
                    } else if (si == 0xFFFFu) {
                        // sv == 0 (mod r): all v hit iff bx == 0
                        if (bx == 0u) {
                            if (check_der) {
                                uint32_t d0 = uint32_t(tg_der[d_off + x]);
                                uint32_t d1 = uint32_t(tg_der[der_stride + d_off + x]);
                                uint32_t d2 = (k_use >= 4u) ? uint32_t(tg_der[2u * der_stride + d_off + x]) : 0u;
                                uint32_t d3 = (k_use >= 5u) ? uint32_t(tg_der[3u * der_stride + d_off + x]) : 0u;
                                uint32_t ds = uint32_t(tg_der[step_idx * der_stride + d_off + x]);
                                uint32_t base_d = poly_barrett_mod(a0m * d0 + a1m * d1 + a2m * d2 + a3m * d3, r, recip);
                                for (uint idx = 0u; idx < v_len; idx++) {
                                    uint32_t vm = poly_barrett_mod(idx + neg_vm, r, recip);
                                    uint32_t dval = poly_barrett_mod(base_d + vm * ds, r, recip);
                                    int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]);
                                    cur += (dval != 0u) ? b_sc : -s_pen;
                                    tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                                }
                            } else {
                                for (uint idx = 0u; idx < v_len; idx++) {
                                    int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + b_sc;
                                    tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                                }
                            }
                        }
                    } else {
                        // Prime-power non-coprime divisor: 1 < g = gcd(sv, r) < r, encoded as 0x8000 | (g << 8) | inv(sv/g, r/g)
                        uint32_t g = (uint32_t(si) & 0x7FFFu) >> 8;
                        uint32_t si_red = uint32_t(si) & 0xFFu;
                        if ((bx % g) == 0u) {
                            uint32_t q_red = r / g;
                            uint32_t bx_red = bx / g;
                            uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                            uint32_t v_mod = (neg_bx * si_red) % q_red;
                            uint32_t neg_vm_red = neg_vm % q_red;
                            uint32_t idx = (v_mod >= neg_vm_red) ? (v_mod - neg_vm_red) : (v_mod + q_red - neg_vm_red);
                            for (; idx < v_len; idx += q_red) {
                                int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + b_sc;
                                tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                            }
                        }
                    }
                }
            }
        }
        if (tile + 1u < params.num_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active) return;

    // Precompute exact Gram norm quadratic coefficients and slice base GCD once!
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = (k_use >= 4u) ? float(a2) : 0.0f;
    float f3 = (k_use >= 5u) ? float(a3) : 0.0f;

    float base_norm_sq = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[6] + 2.0f * f0 * f1 * tg_gram[1];
    if (k_use >= 4u) {
        base_norm_sq += f2 * f2 * tg_gram[12] + 2.0f * f0 * f2 * tg_gram[2] + 2.0f * f1 * f2 * tg_gram[7];
    }
    if (k_use >= 5u) {
        base_norm_sq += f3 * f3 * tg_gram[18] + 2.0f * f0 * f3 * tg_gram[3]
                      + 2.0f * f1 * f3 * tg_gram[8] + 2.0f * f2 * f3 * tg_gram[13];
    }
    float cross_v = 2.0f * (
        f0 * tg_gram[step_idx]
        + f1 * tg_gram[5u + step_idx]
        + ((k_use >= 4u) ? (f2 * tg_gram[10u + step_idx]) : 0.0f)
        + ((k_use >= 5u) ? (f3 * tg_gram[15u + step_idx]) : 0.0f)
    );
    float w_step = tg_gram[step_idx * 5u + step_idx];

    uint32_t g_base = poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1)));
    if (k_use >= 4u) g_base = poly_gcd_u32(g_base, uint32_t(abs(a2)));
    if (k_use >= 5u) g_base = poly_gcd_u32(g_base, uint32_t(abs(a3)));

    // Keep exact top-4 primitive `(v, net)` hits in registers (zero atomics, 100% deterministic!)
    int32_t top_net[4] = { -2147483647, -2147483647, -2147483647, -2147483647 };
    int16_t top_v[4] = { 0, 0, 0, 0 };

    for (uint idx = 0u; idx < v_len; idx++) {
        int32_t v = int32_t(idx) - v_max_i;
        float fv = float(v);
        float raw_ns = base_norm_sq + fv * cross_v + fv * fv * w_step;
        if (!isfinite(raw_ns)) continue;
        float norm_sq = max(raw_ns, 1e-12f);
        int32_t pen = clamp(int32_t(rint(0.5f * log(norm_sq) * 1024.0f)), -30000, 100000);
        int32_t net = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) - pen;
        if (net <= top_net[3]) continue;
        if (g_base != 1u && poly_gcd_u32(g_base, uint32_t(abs(v))) != 1u) continue;

        // Insertion sort into 4-element register top-K
        int32_t cur_net = net;
        int16_t cur_v = int16_t(v);
        #pragma unroll
        for (uint slot = 0u; slot < 4u; slot++) {
            if (cur_net > top_net[slot]) {
                int32_t tn = top_net[slot];
                int16_t tv = top_v[slot];
                top_net[slot] = cur_net;
                top_v[slot] = cur_v;
                cur_net = tn;
                cur_v = tv;
            }
        }
    }

    uint out_base = (b_idx * params.num_slices + slice_idx) * 4u;
    #pragma unroll
    for (uint slot = 0u; slot < 4u; slot++) {
        out_hits[out_base + slot] = SliceHit{ top_net[slot], top_v[slot], 0 };
    }
}

// ============================================================================
// Round 12 Breakthrough #3: 4D/5D LLL Sublattice CRT-Prefiltered GPU Root-Sieve!
//   Each threadgroup loads one basis's 6-tile p<=257 + {4,8,9,25} tables into 1-cycle TG SRAM.
//   Each thread sieves a per-basis CRT-prefiltered slice:
//     a_tuple(k) = (a0, a1, [a2], [a3], a_step_base + k * crt_step),  k in [-v_max, +v_max]
//   where `crt_step` is 6 (all-split mod 2,3) or 30 (all-split mod 2,3,5) -> 63,000x search
//   compression into the deep alpha(g) = -6.5..-8.0 regime!
// ============================================================================
struct CrtSlice {
    int16_t  a0;
    int16_t  a1;
    int16_t  a2;
    int16_t  a3;
    int16_t  a_step_base;
    uint16_t crt_step;
    uint16_t _pad0;
    uint16_t _pad1;
};

inline uint32_t poly_mod_inv_u32(uint32_t a, uint32_t m) {
    if (m <= 1u) return 0u;
    int32_t t = 0, newt = 1;
    int32_t r = int32_t(m), newr = int32_t(a % m);
    while (newr != 0) {
        int32_t q = r / newr;
        int32_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int32_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0u;
    return uint32_t((t < 0) ? (t + int32_t(m)) : t);
}

kernel void jl_crt_root_sieve_batch(
    constant PolySieveParams &params [[buffer(0)]],
    device const uint16_t *b_eval_all [[buffer(1)]],   // [num_bases * 5 * eval_stride]
    device const uint16_t *step_inv_all [[buffer(2)]], // [num_bases * eval_stride]
    device const uint16_t *b_der_all [[buffer(3)]],    // [num_bases * 5 * der_stride]
    device const float *gram_all [[buffer(4)]],        // [num_bases * 25]
    device const CrtSlice *slices_all [[buffer(5)]],   // [num_bases * num_slices]
    device SliceHit *out_hits [[buffer(6)]],           // [num_bases * num_slices * 4]
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    if (b_idx >= params.num_bases) return;

    threadgroup uint16_t tg_eval[5u * POLY_MAX_EVAL];
    threadgroup uint16_t tg_sinv[POLY_MAX_EVAL];
    threadgroup uint16_t tg_der[5u * POLY_MAX_DER];
    threadgroup float tg_gram[25u];
    threadgroup int16_t tg_scores[POLY_MAX_VLEN * POLY_TG_SIZE];

    uint eval_stride = params.eval_stride;
    uint der_stride = params.der_stride;
    uint k_use = params.k_use;
    uint step_idx = k_use - 1u;

    device const uint16_t *eval_src = b_eval_all + b_idx * (5u * eval_stride);
    device const uint16_t *sinv_src = step_inv_all + b_idx * eval_stride;
    device const uint16_t *der_src = b_der_all + b_idx * (5u * der_stride);
    device const float *gram_src = gram_all + b_idx * 25u;

    uint total_der = k_use * der_stride;
    for (uint i = tid; i < total_der; i += POLY_TG_SIZE) {
        tg_der[i] = der_src[i];
    }
    if (tid < 25u) {
        tg_gram[tid] = gram_src[tid];
    }

    uint slice_idx = tg_pos.x * POLY_TG_SIZE + tid;
    bool active = (slice_idx < params.num_slices);
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a_sb = 0;
    uint32_t crt_step = 1u;
    if (active) {
        CrtSlice sl = slices_all[b_idx * params.num_slices + slice_idx];
        a0 = int32_t(sl.a0);
        a1 = int32_t(sl.a1);
        a2 = int32_t(sl.a2);
        a3 = int32_t(sl.a3);
        a_sb = int32_t(sl.a_step_base);
        crt_step = uint32_t(sl.crt_step);
        if (crt_step == 0u) active = false;
    }

    uint v_len = params.v_len;
    int32_t v_max_i = int32_t(params.v_max);
    for (uint i = 0u; i < v_len; i++) {
        tg_scores[i * POLY_TG_SIZE + tid] = 0;
    }

    for (uint tile = 0u; tile < params.num_tiles; tile++) {
        uint t_e_start = params.tile_eval_start[tile];
        uint t_e_len = params.tile_eval_len[tile];
        for (uint k = 0u; k < k_use; k++) {
            device const uint16_t *src_k = eval_src + k * eval_stride + t_e_start;
            threadgroup uint16_t *dst_k = tg_eval + k * POLY_MAX_EVAL;
            for (uint i = tid; i < t_e_len; i += POLY_TG_SIZE) {
                dst_k[i] = src_k[i];
            }
        }
        for (uint i = tid; i < t_e_len; i += POLY_TG_SIZE) {
            tg_sinv[i] = sinv_src[t_e_start + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint p_s = params.tile_p_start[tile];
            uint p_e = params.tile_p_end[tile];
            for (uint pi = p_s; pi < p_e; pi++) {
                uint32_t r = params.primes[pi];
                uint32_t rec = params.recip[pi];
                int32_t b_sc = params.bonus[pi];
                uint32_t neg_vm = params.neg_vmax_mod[pi];
                uint32_t e_off = params.eval_off[pi] - t_e_start;
                uint32_t n_pts = params.pts_cnt[pi];

                uint32_t a0m = poly_rem_euclid(a0, r, rec);
                uint32_t a1m = poly_rem_euclid(a1, r, rec);
                uint32_t a2m = (k_use >= 4u) ? poly_rem_euclid(a2, r, rec) : 0u;
                uint32_t a3m = (k_use >= 5u) ? poly_rem_euclid(a3, r, rec) : 0u;
                uint32_t asbm = poly_rem_euclid(a_sb, r, rec);
                uint32_t csm = poly_barrett_mod(crt_step, r, rec);
                uint32_t g_cs = poly_gcd_u32(csm, r);
                uint32_t cs_inv = (g_cs == 1u) ? poly_mod_inv_u32(csm, r) : 0u;

                threadgroup const uint16_t *e0 = tg_eval + e_off;
                threadgroup const uint16_t *e1 = tg_eval + POLY_MAX_EVAL + e_off;
                threadgroup const uint16_t *e2 = tg_eval + 2u * POLY_MAX_EVAL + e_off;
                threadgroup const uint16_t *e3 = tg_eval + 3u * POLY_MAX_EVAL + e_off;
                threadgroup const uint16_t *es = tg_eval + step_idx * POLY_MAX_EVAL + e_off;
                threadgroup const uint16_t *sinv = tg_sinv + e_off;

                for (uint x = 0u; x < n_pts; x++) {
                    uint32_t bx = a0m * uint32_t(e0[x]) + a1m * uint32_t(e1[x]);
                    if (k_use >= 4u) bx += a2m * uint32_t(e2[x]);
                    if (k_use >= 5u) bx += a3m * uint32_t(e3[x]);
                    uint32_t esx = uint32_t(es[x]);
                    bx += asbm * esx;
                    bx = poly_barrett_mod(bx, r, rec);

                    uint16_t si = sinv[x];
                    if (g_cs == 1u && si < 0x8000u) {
                        // Fast path: both crt_step and es[x] coprime to r (all primes r > 5!)
                        uint32_t neg_bx = (bx == 0u) ? 0u : (r - bx);
                        uint32_t t_mod = poly_barrett_mod(neg_bx * uint32_t(si), r, rec);
                        uint32_t k_mod = poly_barrett_mod(t_mod * cs_inv, r, rec);
                        uint32_t idx = (k_mod >= neg_vm) ? (k_mod - neg_vm) : (k_mod + r - neg_vm);
                        for (; idx < v_len; idx += r) {
                            int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + b_sc;
                            tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                        }
                    } else {
                        uint32_t sv = poly_barrett_mod(csm * esx, r, rec);
                        if (sv == 0u) {
                            if (bx == 0u) {
                                for (uint idx = 0u; idx < v_len; idx++) {
                                    int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + b_sc;
                                    tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                                }
                            }
                        } else {
                            uint32_t g = poly_gcd_u32(sv, r);
                            if ((bx % g) == 0u) {
                                uint32_t q_red = r / g;
                                uint32_t bx_red = bx / g;
                                uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                uint32_t inv_red = poly_mod_inv_u32(sv / g, q_red);
                                uint32_t k_mod = (neg_bx * inv_red) % q_red;
                                uint32_t neg_vm_red = neg_vm % q_red;
                                uint32_t idx = (k_mod >= neg_vm_red) ? (k_mod - neg_vm_red) : (k_mod + q_red - neg_vm_red);
                                for (; idx < v_len; idx += q_red) {
                                    int32_t cur = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) + b_sc;
                                    tg_scores[idx * POLY_TG_SIZE + tid] = int16_t(clamp(cur, -30000, 30000));
                                }
                            }
                        }
                    }
                }
            }
        }
        if (tile + 1u < params.num_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active) return;

    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = (k_use >= 4u) ? float(a2) : 0.0f;
    float f3 = (k_use >= 5u) ? float(a3) : 0.0f;

    float base_norm_sq = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[6] + 2.0f * f0 * f1 * tg_gram[1];
    if (k_use >= 4u) {
        base_norm_sq += f2 * f2 * tg_gram[12] + 2.0f * f0 * f2 * tg_gram[2] + 2.0f * f1 * f2 * tg_gram[7];
    }
    if (k_use >= 5u) {
        base_norm_sq += f3 * f3 * tg_gram[18] + 2.0f * f0 * f3 * tg_gram[3]
                      + 2.0f * f1 * f3 * tg_gram[8] + 2.0f * f2 * f3 * tg_gram[13];
    }
    float cross_v = 2.0f * (
        f0 * tg_gram[step_idx]
        + f1 * tg_gram[5u + step_idx]
        + ((k_use >= 4u) ? (f2 * tg_gram[10u + step_idx]) : 0.0f)
        + ((k_use >= 5u) ? (f3 * tg_gram[15u + step_idx]) : 0.0f)
    );
    float w_step = tg_gram[step_idx * 5u + step_idx];

    uint32_t g_base = poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1)));
    if (k_use >= 4u) g_base = poly_gcd_u32(g_base, uint32_t(abs(a2)));
    if (k_use >= 5u) g_base = poly_gcd_u32(g_base, uint32_t(abs(a3)));

    int32_t top_net[4] = { -2147483647, -2147483647, -2147483647, -2147483647 };
    int16_t top_v[4] = { 0, 0, 0, 0 };

    for (uint idx = 0u; idx < v_len; idx++) {
        int32_t k = int32_t(idx) - v_max_i;
        int32_t v_actual = a_sb + k * int32_t(crt_step);
        float fv = float(v_actual);
        float raw_ns = base_norm_sq + fv * cross_v + fv * fv * w_step;
        if (!isfinite(raw_ns)) continue;
        float norm_sq = max(raw_ns, 1e-12f);
        int32_t pen = clamp(int32_t(rint(0.5f * log(norm_sq) * 1024.0f)), -30000, 100000);
        int32_t net = int32_t(tg_scores[idx * POLY_TG_SIZE + tid]) - pen;
        if (net <= top_net[3]) continue;
        if (g_base != 1u && poly_gcd_u32(g_base, uint32_t(abs(v_actual))) != 1u) continue;

        int32_t cur_net = net;
        int16_t cur_v = int16_t(v_actual);
        #pragma unroll
        for (uint slot = 0u; slot < 4u; slot++) {
            if (cur_net > top_net[slot]) {
                int32_t tn = top_net[slot];
                int16_t tv = top_v[slot];
                top_net[slot] = cur_net;
                top_v[slot] = cur_v;
                cur_net = tn;
                cur_v = tv;
            }
        }
    }

    uint out_base = (b_idx * params.num_slices + slice_idx) * 4u;
    #pragma unroll
    for (uint slot = 0u; slot < 4u; slot++) {
        out_hits[out_base + slot] = SliceHit{ top_net[slot], top_v[slot], 0 };
    }
}

// ============================================================================
// Round 24 Frontier 2 — True 2D `64 x 128` (`8,192` tuples/TG!) TG-SRAM Line-Sieve!
//   Fixes `(a0, a1)` + tile origin `(u0, v0)` per Threadgroup (`64` threads).
//   1. Collaboratively precomputes `(v_start_0, dv_per_u)` ONCE for all `<= 1024` slots
//      (`p <= 73 + {4,8,16,9,27,25,49}` = 28 moduli, 905 slots -> 1 single pass, ZERO tiling!).
//   2. Thread `tid in [0..63]` owns row `u = u0 + tid`, `v in [v0..v0+127]` in bank-conflict-free
//      transposed `tg_grid[128 * 64]` (16 KB TG-SRAM) with ZERO atomics & ZERO inner barriers:
//      `v_idx = (c0 + tid * du) % r; for (; vi < 128; vi += r) tg_grid[vi*64 + tid] += bonus;`
//      (~35x fewer ops/candidate than 21-tile 1D `p<=509` -> screens 500M+ `g` polys/min!)
//   3. Emits deterministic TG-wide Top-8 primitive `(u, v, net)` winners per `8,192`-tuple tile!
// ============================================================================
constant uint POLY_2D_MAX_SLOTS = 1024u;
constant uint POLY_2D_MAX_MODS = 32u;

struct Poly2DLineParams {
    uint32_t num_bases;
    uint32_t num_tiles;
    uint32_t n_mods;
    uint32_t n_slots;       // <= 1024
    uint32_t primes[POLY_2D_MAX_MODS];
    uint32_t slot_start[POLY_2D_MAX_MODS];
    uint32_t slot_end[POLY_2D_MAX_MODS];
    uint32_t recip[POLY_2D_MAX_MODS];
    int32_t  bonus[POLY_2D_MAX_MODS];
    uint32_t slot_mod_idx[POLY_2D_MAX_SLOTS]; // modulus index `pi` for each slot `0..n_slots`
    float    pen_scale;     // Round 155-D: `1024.0f * pen_w` (default `1024.0f`, Auto-Q tunable!)
    uint32_t _pad_ps0;
    uint32_t _pad_ps1;
    uint32_t _pad_ps2;
};

struct Tile2DSpec {
    int16_t a0;
    int16_t a1;
    int16_t u0;
    int16_t v0;
};

struct Tile2DHit {
    int32_t net;
    int16_t u;
    int16_t v;
};

kernel void jl_root_sieve_2d_line_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uint16_t *b_eval_all  [[buffer(1)]], // [num_bases * 4 * n_slots]
    device const uint16_t *sinv_all    [[buffer(2)]], // [num_bases * n_slots]
    device const float *gram_all       [[buffer(3)]], // [num_bases * 16]
    device const Tile2DSpec *tiles     [[buffer(4)]], // [num_tiles]
    device Tile2DHit *out_hits         [[buffer(5)]], // [num_bases * num_tiles * 8]
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    uint t_idx = tg_pos.x;
    if (b_idx >= params.num_bases || t_idx >= params.num_tiles) return;

    threadgroup int16_t  tg_grid[128u * 64u];        // 16 KB (transposed `[vi * 64 + tid]`)
    threadgroup uint16_t tg_c0[POLY_2D_MAX_SLOTS];   // 2 KB
    threadgroup uint16_t tg_du[POLY_2D_MAX_SLOTS];   // 2 KB
    threadgroup uint16_t tg_sinv[POLY_2D_MAX_SLOTS]; // 2 KB
    threadgroup float    tg_gram[16u];               // 64 B
    threadgroup int32_t  tg_best_net[64u];           // 256 B
    threadgroup int16_t  tg_best_u[64u];             // 128 B
    threadgroup int16_t  tg_best_v[64u];             // 128 B

    Tile2DSpec spec = tiles[t_idx];
    int32_t a0 = int32_t(spec.a0);
    int32_t a1 = int32_t(spec.a1);
    int32_t u0 = int32_t(spec.u0);
    int32_t v0 = int32_t(spec.v0);

    uint n_slots = params.n_slots;
    device const uint16_t *e0_src = b_eval_all + (b_idx * 4u + 0u) * n_slots;
    device const uint16_t *e1_src = b_eval_all + (b_idx * 4u + 1u) * n_slots;
    device const uint16_t *e2_src = b_eval_all + (b_idx * 4u + 2u) * n_slots;
    device const uint16_t *e3_src = b_eval_all + (b_idx * 4u + 3u) * n_slots;
    device const uint16_t *si_src = sinv_all + b_idx * n_slots;

    if (tid < 16u) {
        tg_gram[tid] = gram_all[b_idx * 16u + tid];
    }

    // 1. Collaborative 2D line setup ONCE per 8,192-tuple tile!
    for (uint s = tid; s < n_slots; s += 64u) {
        uint pi = params.slot_mod_idx[s];
        uint32_t r = params.primes[pi];
        uint32_t recip = params.recip[pi];
        uint16_t si = si_src[s];
        uint32_t e0 = uint32_t(e0_src[s]);
        uint32_t e1 = uint32_t(e1_src[s]);
        uint32_t e2 = uint32_t(e2_src[s]);
        uint32_t e3 = uint32_t(e3_src[s]);
        uint32_t a0m = poly_rem_euclid(a0, r, recip);
        uint32_t a1m = poly_rem_euclid(a1, r, recip);
        uint32_t u0m = poly_rem_euclid(u0, r, recip);
        uint32_t v0m = poly_rem_euclid(v0, r, recip);
        uint32_t base0 = poly_barrett_mod(a0m * e0 + a1m * e1 + u0m * e2 + v0m * e3, r, recip);
        tg_sinv[s] = si;
        if (si < 0x8000u) {
            uint32_t neg_b0 = (base0 == 0u) ? 0u : (r - base0);
            uint32_t neg_e2 = (e2 == 0u) ? 0u : (r - e2);
            tg_c0[s] = uint16_t(poly_barrett_mod(neg_b0 * uint32_t(si), r, recip));
            tg_du[s] = uint16_t(poly_barrett_mod(neg_e2 * uint32_t(si), r, recip));
        } else {
            tg_c0[s] = uint16_t(base0);
            tg_du[s] = uint16_t(e2);
        }
    }

    // Zero thread's private 128-cell row (bank-conflict-free!)
    for (uint vi = 0u; vi < 128u; vi++) {
        tg_grid[vi * 64u + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Zero-atomic 2D line sieve: thread `tid` owns row `u = u0 + tid` across ALL `v in [v0..v0+127]`!
    uint n_mods = params.n_mods;
    for (uint pi = 0u; pi < n_mods; pi++) {
        uint32_t r = params.primes[pi];
        uint32_t recip = params.recip[pi];
        int32_t b_sc = params.bonus[pi];
        uint s0 = params.slot_start[pi];
        uint s1 = params.slot_end[pi];
        for (uint s = s0; s < s1; s++) {
            uint16_t si = tg_sinv[s];
            uint32_t c0 = uint32_t(tg_c0[s]);
            uint32_t du = uint32_t(tg_du[s]);
            if (si < 0x8000u) {
                uint32_t vi = poly_barrett_mod(c0 + tid * du, r, recip);
                for (; vi < 128u; vi += r) {
                    int32_t cur = int32_t(tg_grid[vi * 64u + tid]) + b_sc;
                    tg_grid[vi * 64u + tid] = int16_t(min(cur, 30000));
                }
            } else if (si == 0xFFFFu) {
                if (poly_barrett_mod(c0 + tid * du, r, recip) == 0u) {
                    for (uint vi = 0u; vi < 128u; vi++) {
                        int32_t cur = int32_t(tg_grid[vi * 64u + tid]) + b_sc;
                        tg_grid[vi * 64u + tid] = int16_t(min(cur, 30000));
                    }
                }
            } else {
                uint32_t g = (uint32_t(si) & 0x7FFFu) >> 8;
                uint32_t si_red = uint32_t(si) & 0xFFu;
                uint32_t bx = poly_barrett_mod(c0 + tid * du, r, recip);
                if ((bx % g) == 0u) {
                    uint32_t q_red = r / g;
                    uint32_t bx_red = bx / g;
                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                    uint32_t vi = (neg_bx * si_red) % q_red;
                    for (; vi < 128u; vi += q_red) {
                        int32_t cur = int32_t(tg_grid[vi * 64u + tid]) + b_sc;
                        tg_grid[vi * 64u + tid] = int16_t(min(cur, 30000));
                    }
                }
            }
        }
    }

    // 3. Exact 4D skewed-Gram norm penalty + primitive GCD per row -> emit Top-1 per row into TG-SRAM
    int32_t u_val = u0 + int32_t(tid);
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = float(u_val);
    float base_ns = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[5] + f2 * f2 * tg_gram[10]
                  + 2.0f * (f0 * f1 * tg_gram[1] + f0 * f2 * tg_gram[2] + f1 * f2 * tg_gram[6]);
    float cross_v = 2.0f * (f0 * tg_gram[3] + f1 * tg_gram[7] + f2 * tg_gram[11]);
    float w_v = tg_gram[15];
    uint32_t g_base = poly_gcd_u32(poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1))), uint32_t(abs(u_val)));

    // Round 66 Track A1: Exact analytic row minimum of quadratic `raw_ns(v) = base_ns + v*cross_v + v^2*w_v`
    // over `[v0, v0+127]` gives a rigorous lower bound `min_pen <= pen(v)` -> skips ~95% of `log(ns)` calls bit-exact!
    int32_t min_pen = -30000;
    if (w_v > 1e-30f && isfinite(base_ns) && isfinite(cross_v) && isfinite(w_v)) {
        float fv_lo = float(v0);
        float fv_hi = float(v0 + 127);
        float fv_opt = clamp(-cross_v / (2.0f * w_v), fv_lo, fv_hi);
        float ns_min = base_ns + fv_opt * cross_v + fv_opt * fv_opt * w_v;
        if (isfinite(ns_min)) {
            float ns_safe = max(ns_min * 0.999f, 1e-12f);
            min_pen = clamp(int32_t(floor(0.5f * log(ns_safe) * params.pen_scale)) - 2, -30000, 150000);
        }
    }

    int32_t best_net = -2147483647;
    int16_t best_v = 0;
    for (uint vi = 0u; vi < 128u; vi++) {
        int32_t sc = int32_t(tg_grid[vi * 64u + tid]);
        if (sc - min_pen <= best_net) continue;
        int32_t v_val = v0 + int32_t(vi);
        float fv = float(v_val);
        float raw_ns = base_ns + fv * cross_v + fv * fv * w_v;
        if (!isfinite(raw_ns)) continue;
        float ns = max(raw_ns, 1e-12f);
        int32_t pen = clamp(int32_t(rint(0.5f * log(ns) * params.pen_scale)), -30000, 150000);
        int32_t net = sc - pen;
        if (net > best_net) {
            if (g_base == 1u || poly_gcd_u32(g_base, uint32_t(abs(v_val))) == 1u) {
                best_net = net;
                best_v = int16_t(v_val);
            }
        }
    }
    tg_best_net[tid] = best_net;
    tg_best_u[tid] = int16_t(u_val);
    tg_best_v[tid] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Deterministic TG-wide Top-8 selection across the 64 row winners (zero global atomics!)
    if (tid == 0u) {
        int32_t top_n[8] = { -2147483647, -2147483647, -2147483647, -2147483647,
                             -2147483647, -2147483647, -2147483647, -2147483647 };
        int16_t top_u[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int16_t top_v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint i = 0u; i < 64u; i++) {
            int32_t cn = tg_best_net[i];
            if (cn <= top_n[7]) continue;
            int16_t cu = tg_best_u[i];
            int16_t cv = tg_best_v[i];
            for (uint s = 0u; s < 8u; s++) {
                if (cn > top_n[s]) {
                    int32_t tn = top_n[s]; int16_t tu = top_u[s]; int16_t tv = top_v[s];
                    top_n[s] = cn; top_u[s] = cu; top_v[s] = cv;
                    cn = tn; cu = tu; cv = tv;
                }
            }
        }
        uint out_base = (b_idx * params.num_tiles + t_idx) * 8u;
        for (uint s = 0u; s < 8u; s++) {
            out_hits[out_base + s] = Tile2DHit{ top_n[s], top_u[s], top_v[s] };
        }
    }
}

// ============================================================================
// Round 67 Track A2 — 12.5 KB 2x-Occupancy `uint8_t` 2D Line-Sieve Kernel!
//   Compresses `tg_grid` (`16 KB -> 8 KB`) + `tg_c0`/`tg_du` (`4 KB -> 2 KB`, exact since all `r <= 73 < 255`)
//   to total `12.56 KB <= 16 KB` TG-SRAM, unlocking 2x threadgroup occupancy per M1 Max GPU core!
//   Quantizes `bonus_u8 = max(1, (bonus + 16) >> 5)` (`0.045`-bit resolution, saturates at `-11.5` bits alpha).
// ============================================================================
kernel void jl_root_sieve_2d_line_u8_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uint16_t *b_eval_all  [[buffer(1)]],
    device const uint16_t *sinv_all    [[buffer(2)]],
    device const float *gram_all       [[buffer(3)]],
    device const Tile2DSpec *tiles     [[buffer(4)]],
    device Tile2DHit *out_hits         [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    uint t_idx = tg_pos.x;
    if (b_idx >= params.num_bases || t_idx >= params.num_tiles) return;

    threadgroup uint8_t  tg_grid[128u * 64u];        // 8 KB (2x occupancy!)
    threadgroup uint8_t  tg_c0[POLY_2D_MAX_SLOTS];   // 1 KB
    threadgroup uint8_t  tg_du[POLY_2D_MAX_SLOTS];   // 1 KB
    threadgroup uint16_t tg_sinv[POLY_2D_MAX_SLOTS]; // 2 KB
    threadgroup float    tg_gram[16u];               // 64 B
    threadgroup int32_t  tg_best_net[64u];           // 256 B
    threadgroup int16_t  tg_best_u[64u];             // 128 B
    threadgroup int16_t  tg_best_v[64u];             // 128 B

    Tile2DSpec spec = tiles[t_idx];
    int32_t a0 = int32_t(spec.a0);
    int32_t a1 = int32_t(spec.a1);
    int32_t u0 = int32_t(spec.u0);
    int32_t v0 = int32_t(spec.v0);

    uint n_slots = params.n_slots;
    device const uint16_t *e0_src = b_eval_all + (b_idx * 4u + 0u) * n_slots;
    device const uint16_t *e1_src = b_eval_all + (b_idx * 4u + 1u) * n_slots;
    device const uint16_t *e2_src = b_eval_all + (b_idx * 4u + 2u) * n_slots;
    device const uint16_t *e3_src = b_eval_all + (b_idx * 4u + 3u) * n_slots;
    device const uint16_t *si_src = sinv_all + b_idx * n_slots;

    if (tid < 16u) {
        tg_gram[tid] = gram_all[b_idx * 16u + tid];
    }

    for (uint s = tid; s < n_slots; s += 64u) {
        uint pi = params.slot_mod_idx[s];
        uint32_t r = params.primes[pi];
        uint32_t recip = params.recip[pi];
        uint16_t si = si_src[s];
        uint32_t e0 = uint32_t(e0_src[s]);
        uint32_t e1 = uint32_t(e1_src[s]);
        uint32_t e2 = uint32_t(e2_src[s]);
        uint32_t e3 = uint32_t(e3_src[s]);
        uint32_t a0m = poly_rem_euclid(a0, r, recip);
        uint32_t a1m = poly_rem_euclid(a1, r, recip);
        uint32_t u0m = poly_rem_euclid(u0, r, recip);
        uint32_t v0m = poly_rem_euclid(v0, r, recip);
        uint32_t base0 = poly_barrett_mod(a0m * e0 + a1m * e1 + u0m * e2 + v0m * e3, r, recip);
        tg_sinv[s] = si;
        if (si < 0x8000u) {
            uint32_t neg_b0 = (base0 == 0u) ? 0u : (r - base0);
            uint32_t neg_e2 = (e2 == 0u) ? 0u : (r - e2);
            tg_c0[s] = uint8_t(poly_barrett_mod(neg_b0 * uint32_t(si), r, recip));
            tg_du[s] = uint8_t(poly_barrett_mod(neg_e2 * uint32_t(si), r, recip));
        } else {
            tg_c0[s] = uint8_t(base0);
            tg_du[s] = uint8_t(e2);
        }
    }

    for (uint vi = 0u; vi < 128u; vi++) {
        tg_grid[vi * 64u + tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_mods = params.n_mods;
    for (uint pi = 0u; pi < n_mods; pi++) {
        uint32_t r = params.primes[pi];
        uint32_t recip = params.recip[pi];
        uint32_t b_u8 = max(1u, uint32_t(params.bonus[pi] + 16) >> 5u);
        uint s0 = params.slot_start[pi];
        uint s1 = params.slot_end[pi];
        for (uint s = s0; s < s1; s++) {
            uint16_t si = tg_sinv[s];
            uint32_t c0 = uint32_t(tg_c0[s]);
            uint32_t du = uint32_t(tg_du[s]);
            if (si < 0x8000u) {
                uint32_t vi = poly_barrett_mod(c0 + tid * du, r, recip);
                for (; vi < 128u; vi += r) {
                    uint32_t cur = uint32_t(tg_grid[vi * 64u + tid]) + b_u8;
                    tg_grid[vi * 64u + tid] = uint8_t(min(cur, 255u));
                }
            } else if (si == 0xFFFFu) {
                if (poly_barrett_mod(c0 + tid * du, r, recip) == 0u) {
                    for (uint vi = 0u; vi < 128u; vi++) {
                        uint32_t cur = uint32_t(tg_grid[vi * 64u + tid]) + b_u8;
                        tg_grid[vi * 64u + tid] = uint8_t(min(cur, 255u));
                    }
                }
            } else {
                uint32_t g = (uint32_t(si) & 0x7FFFu) >> 8;
                uint32_t si_red = uint32_t(si) & 0xFFu;
                uint32_t bx = poly_barrett_mod(c0 + tid * du, r, recip);
                if ((bx % g) == 0u) {
                    uint32_t q_red = r / g;
                    uint32_t bx_red = bx / g;
                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                    uint32_t vi = (neg_bx * si_red) % q_red;
                    for (; vi < 128u; vi += q_red) {
                        uint32_t cur = uint32_t(tg_grid[vi * 64u + tid]) + b_u8;
                        tg_grid[vi * 64u + tid] = uint8_t(min(cur, 255u));
                    }
                }
            }
        }
    }

    int32_t u_val = u0 + int32_t(tid);
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = float(u_val);
    float base_ns = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[5] + f2 * f2 * tg_gram[10]
                  + 2.0f * (f0 * f1 * tg_gram[1] + f0 * f2 * tg_gram[2] + f1 * f2 * tg_gram[6]);
    float cross_v = 2.0f * (f0 * tg_gram[3] + f1 * tg_gram[7] + f2 * tg_gram[11]);
    float w_v = tg_gram[15];
    uint32_t g_base = poly_gcd_u32(poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1))), uint32_t(abs(u_val)));

    int32_t min_pen = -30000;
    if (w_v > 1e-30f && isfinite(base_ns) && isfinite(cross_v) && isfinite(w_v)) {
        float fv_lo = float(v0);
        float fv_hi = float(v0 + 127);
        float fv_opt = clamp(-cross_v / (2.0f * w_v), fv_lo, fv_hi);
        float ns_min = base_ns + fv_opt * cross_v + fv_opt * fv_opt * w_v;
        if (isfinite(ns_min)) {
            float ns_safe = max(ns_min * 0.999f, 1e-12f);
            min_pen = clamp(int32_t(floor(0.5f * log(ns_safe) * params.pen_scale)) - 2, -30000, 150000);
        }
    }

    int32_t best_net = -2147483647;
    int16_t best_v = 0;
    for (uint vi = 0u; vi < 128u; vi++) {
        int32_t sc = int32_t(tg_grid[vi * 64u + tid]) << 5;
        if (sc - min_pen <= best_net) continue;
        int32_t v_val = v0 + int32_t(vi);
        float fv = float(v_val);
        float raw_ns = base_ns + fv * cross_v + fv * fv * w_v;
        if (!isfinite(raw_ns)) continue;
        float ns = max(raw_ns, 1e-12f);
        int32_t pen = clamp(int32_t(rint(0.5f * log(ns) * params.pen_scale)), -30000, 150000);
        int32_t net = sc - pen;
        if (net > best_net) {
            if (g_base == 1u || poly_gcd_u32(g_base, uint32_t(abs(v_val))) == 1u) {
                best_net = net;
                best_v = int16_t(v_val);
            }
        }
    }
    tg_best_net[tid] = best_net;
    tg_best_u[tid] = int16_t(u_val);
    tg_best_v[tid] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int32_t top_n[8] = { -2147483647, -2147483647, -2147483647, -2147483647,
                             -2147483647, -2147483647, -2147483647, -2147483647 };
        int16_t top_u[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int16_t top_v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint i = 0u; i < 64u; i++) {
            int32_t cn = tg_best_net[i];
            if (cn <= top_n[7]) continue;
            int16_t cu = tg_best_u[i];
            int16_t cv = tg_best_v[i];
            for (uint s = 0u; s < 8u; s++) {
                if (cn > top_n[s]) {
                    int32_t tn = top_n[s]; int16_t tu = top_u[s]; int16_t tv = top_v[s];
                    top_n[s] = cn; top_u[s] = cu; top_v[s] = cv;
                    cn = tn; cu = tu; cv = tv;
                }
            }
        }
        uint out_base = (b_idx * params.num_tiles + t_idx) * 8u;
        for (uint s = 0u; s < 8u; s++) {
            out_hits[out_base + s] = Tile2DHit{ top_n[s], top_u[s], top_v[s] };
        }
    }
}

// ============================================================================
// Round 100 Track A1 — Bank-Conflict-Free `uchar4` SWAR `uint32_t` 2D Line-Sieve Kernel (`v2`)!
//   1. Replaces 4-way bank-conflicted `tg_grid[vi * 64 + tid]` with `uchar4 tg_grid_v[32][64]`
//      (exact same 8 KB, word addr = 64*w + tid -> bank = tid & 31 = ZERO bank conflicts for ALL `vi`!).
//   2. Packs `(c0, du, si)` into ONE `uint32_t tg_slot[POLY_2D_MAX_SLOTS]` (`3x` fewer TG-SRAM loads!)
//      and hoists 4 tile-mod Barrett reductions from 760 slots -> 24 moduli (`32x` fewer setup Barretts!).
//   3. Native `addsat` + 4-byte `uchar4` SWAR for `r in {2, 4, 8}` and `si == 0xFFFF`, plus 4-element
//      vectorized `uchar4` Phase-3 max early-skip (100.000% bit-identical to `jl_root_sieve_2d_line_u8_batch`!).
// ============================================================================
// Round 120 Track C: True Zero-Bank-Conflict Transposed `uchar4` Byte-Add Helper!
// Word index of `g[vi >> 2][tid]` is `(vi >> 2) * 64 + tid` (or `* 128 + tid`), so bank = `tid & 31`
// REGARDLESS of random `vi` across all 32 SIMD lanes (eliminates ~3.2-way TG-SRAM bank conflicts!).
inline void poly2d_addsat_u8_64(threadgroup uchar4 (&g)[32u][64u], uint tid, uint32_t vi, uchar b_uc) {
    threadgroup uchar *p = ((threadgroup uchar *)&g[vi >> 2u][tid]) + (vi & 3u);
    *p = addsat(*p, b_uc);
}

inline void poly2d_addsat_u8_128(threadgroup uchar4 (&g)[16u][128u], uint tid, uint32_t vi, uchar b_uc) {
    threadgroup uchar *p = ((threadgroup uchar *)&g[vi >> 2u][tid]) + (vi & 3u);
    *p = addsat(*p, b_uc);
}

kernel void jl_root_sieve_2d_line_u8_v2_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uchar4 *b_eval4_all   [[buffer(1)]],
    device const uint16_t *sinv_all    [[buffer(2)]],
    device const float *gram_all       [[buffer(3)]],
    device const Tile2DSpec *tiles     [[buffer(4)]],
    device Tile2DHit *out_hits         [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    uint t_idx = tg_pos.x;
    if (b_idx >= params.num_bases || t_idx >= params.num_tiles) return;

    // 9,408 B total TG-SRAM (<= 10 KB -> 3 TGs per 32 KB CU):
    // - `tg_grid4[32][64]` = 8,192 B (EXACT 8 KB transposed -> ZERO bank conflicts for ALL random `vi`!)
    // - `tg_slot[256]`     = 1,024 B (4 chunks covering all 905 slots; reused for `tg_best_*` + `top_n/uv`!)
    // - `tg_tmod[32 * 4]`  =   128 B
    // - `tg_gram[16]`      =    64 B
    threadgroup uchar4   tg_grid4[32u][64u];           // 8,192 B
    threadgroup uint32_t tg_slot[256u];                // 1,024 B
    threadgroup uint8_t  tg_tmod[32u * 4u];            //   128 B
    threadgroup float    tg_gram[16u];                 //    64 B

    Tile2DSpec spec = tiles[t_idx];
    int32_t a0 = int32_t(spec.a0);
    int32_t a1 = int32_t(spec.a1);
    int32_t u0 = int32_t(spec.u0);
    int32_t v0 = int32_t(spec.v0);

    uint n_mods = params.n_mods;
    uint n_slots = params.n_slots;
    if (tid < n_mods) {
        uint32_t r = params.primes[tid];
        uint32_t recip = params.recip[tid];
        tg_tmod[tid * 4u + 0u] = uint8_t(poly_rem_euclid(a0, r, recip));
        tg_tmod[tid * 4u + 1u] = uint8_t(poly_rem_euclid(a1, r, recip));
        tg_tmod[tid * 4u + 2u] = uint8_t(poly_rem_euclid(u0, r, recip));
        tg_tmod[tid * 4u + 3u] = uint8_t(poly_rem_euclid(v0, r, recip));
    }
    if (tid < 16u) {
        tg_gram[tid] = gram_all[b_idx * 16u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar4 *e4_src = b_eval4_all + b_idx * n_slots;
    device const uint16_t *si_src = sinv_all + b_idx * n_slots;

    uint pi_cur = 0u;
    bool grid_inited = false;
    while (pi_cur < n_mods) {
        uint pi_start = pi_cur;
        uint s_base = params.slot_start[pi_start];
        uint s_lim = s_base;
        while (pi_cur < n_mods && (params.slot_end[pi_cur] - s_base) <= 256u) {
            s_lim = params.slot_end[pi_cur];
            pi_cur++;
        }
        uint chunk_len = s_lim - s_base;
        for (uint k = tid; k < chunk_len; k += 64u) {
            uint s = s_base + k;
            uint pi = params.slot_mod_idx[s];
            uint32_t r = params.primes[pi];
            uint32_t recip1 = params.recip[pi] + 1u;
            uint32_t si = uint32_t(si_src[s]);
            uchar4 ev = e4_src[s];
            uint32_t e0 = uint32_t(ev.x);
            uint32_t e1 = uint32_t(ev.y);
            uint32_t e2 = uint32_t(ev.z);
            uint32_t e3 = uint32_t(ev.w);
            uint32_t a0m = uint32_t(tg_tmod[pi * 4u + 0u]);
            uint32_t a1m = uint32_t(tg_tmod[pi * 4u + 1u]);
            uint32_t u0m = uint32_t(tg_tmod[pi * 4u + 2u]);
            uint32_t v0m = uint32_t(tg_tmod[pi * 4u + 3u]);
            uint32_t sum0 = a0m * e0 + a1m * e1 + u0m * e2 + v0m * e3;
            uint32_t base0 = sum0 - mulhi(sum0, recip1) * r;
            uint32_t c0_v, du_v;
            if (si < 0x8000u) {
                uint32_t neg_b0 = (base0 == 0u) ? 0u : (r - base0);
                uint32_t neg_e2 = (e2 == 0u) ? 0u : (r - e2);
                uint32_t p0 = neg_b0 * si;
                uint32_t p1 = neg_e2 * si;
                c0_v = p0 - mulhi(p0, recip1) * r;
                du_v = p1 - mulhi(p1, recip1) * r;
            } else {
                c0_v = base0;
                du_v = e2;
            }
            tg_slot[k] = c0_v | (du_v << 8u) | (si << 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!grid_inited) {
            {
                uchar4 q0 = uchar4(0u), q1 = uchar4(0u), q2 = uchar4(0u), q3 = uchar4(0u);
                for (uint pi = pi_start; pi < pi_cur; pi++) {
                    uint32_t r = params.primes[pi];
                    if (r != 2u && r != 4u && r != 8u && r != 16u) continue;
                    uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
                    uint k0 = params.slot_start[pi] - s_base;
                    uint k1 = params.slot_end[pi] - s_base;
                    if (r == 2u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t vi = ((pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu)) & 1u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else if (vi == 0u) {
                                uchar4 b4 = uchar4(b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    } else if (r == 4u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu)) & 3u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uchar4 b4 = uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else if ((bx & 1u) == 0u) {
                                uint32_t vi = ((bx >> 1u) * (si & 0xFFu)) & 1u;
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    } else if (r == 8u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu)) & 7u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uint32_t l = bx & 3u;
                                uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                if (bx < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                                else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else {
                                uint32_t g = (si & 0x7FFFu) >> 8;
                                if ((bx & (g - 1u)) == 0u) {
                                    uint32_t q_red = 8u / g;
                                    uint32_t bx_red = bx / g;
                                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                                    if (q_red == 4u) {
                                        uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    } else {
                                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    }
                                }
                            }
                        }
                    } else { // r == 16u
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu)) & 15u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uint32_t l = bx & 3u;
                                uint32_t w = bx >> 2u;
                                uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                q0 = addsat(q0, (w == 0u) ? b4 : uchar4(0u));
                                q1 = addsat(q1, (w == 1u) ? b4 : uchar4(0u));
                                q2 = addsat(q2, (w == 2u) ? b4 : uchar4(0u));
                                q3 = addsat(q3, (w == 3u) ? b4 : uchar4(0u));
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else {
                                uint32_t g = (si & 0x7FFFu) >> 8;
                                if ((bx & (g - 1u)) == 0u) {
                                    uint32_t q_red = 16u / g;
                                    uint32_t bx_red = bx / g;
                                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                                    if (q_red == 8u) {
                                        uint32_t l = vi & 3u;
                                        uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                        if (vi < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                                        else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                                    } else if (q_red == 4u) {
                                        uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    } else {
                                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    }
                                }
                            }
                        }
                    }
                }
                for (uint w = 0u; w < 32u; w += 4u) {
                    tg_grid4[w + 0u][tid] = q0;
                    tg_grid4[w + 1u][tid] = q1;
                    tg_grid4[w + 2u][tid] = q2;
                    tg_grid4[w + 3u][tid] = q3;
                }
            }
            {
                uchar4 a9_0 = uchar4(0u), a9_1 = uchar4(0u);
                uchar  a9_8 = 0u;
                uchar4 a5_0 = uchar4(0u);
                uchar  a5_4 = 0u;
                uchar4 a7_0 = uchar4(0u), a7_1 = uchar4(0u);
                for (uint pi = pi_start; pi < pi_cur; pi++) {
                    uint32_t r = params.primes[pi];
                    if (r != 3u && r != 9u && r != 5u && r != 7u) continue;
                    uint32_t recip1 = params.recip[pi] + 1u;
                    uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
                    uint k0 = params.slot_start[pi] - s_base;
                    uint k1 = params.slot_end[pi] - s_base;
                    if (r == 3u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 3u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                                a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                                if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                            } else if (vi == 0u) {
                                a9_0 = addsat(a9_0, uchar4(b_uc));
                                a9_1 = addsat(a9_1, uchar4(b_uc));
                                a9_8 = addsat(a9_8, b_uc);
                            }
                        }
                    } else if (r == 9u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu);
                            uint32_t bx = sum_v - mulhi(sum_v, recip1) * 9u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a9_0 = addsat(a9_0, uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u));
                                a9_1 = addsat(a9_1, uchar4(bx == 4u ? b_uc : 0u, bx == 5u ? b_uc : 0u, bx == 6u ? b_uc : 0u, bx == 7u ? b_uc : 0u));
                                if (bx == 8u) a9_8 = addsat(a9_8, b_uc);
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    a9_0 = addsat(a9_0, uchar4(b_uc));
                                    a9_1 = addsat(a9_1, uchar4(b_uc));
                                    a9_8 = addsat(a9_8, b_uc);
                                }
                            } else {
                                uint32_t q3v = (bx >= 6u) ? 2u : ((bx >= 3u) ? 1u : 0u);
                                if (bx == q3v * 3u) {
                                    uint32_t neg_bx = (q3v == 0u) ? 0u : (3u - q3v);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) % 3u;
                                    a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                                    a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                                    if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                                }
                            }
                        }
                    } else if (r == 5u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 5u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a5_0 = addsat(a5_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                                if (vi == 4u) a5_4 = addsat(a5_4, b_uc);
                            } else if (vi == 0u) {
                                a5_0 = addsat(a5_0, uchar4(b_uc));
                                a5_4 = addsat(a5_4, b_uc);
                            }
                        }
                    } else { // r == 7u
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + tid * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 7u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a7_0 = addsat(a7_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                                a7_1 = addsat(a7_1, uchar4(vi == 4u ? b_uc : 0u, vi == 5u ? b_uc : 0u, vi == 6u ? b_uc : 0u, 0u));
                            } else if (vi == 0u) {
                                a7_0 = addsat(a7_0, uchar4(b_uc));
                                a7_1 = addsat(a7_1, uchar4(b_uc, b_uc, b_uc, 0u));
                            }
                        }
                    }
                }
                for (uint w = 0u; w < 32u; ++w) {
                    tg_grid4[w][tid] = addsat(addsat(tg_grid4[w][tid], a9_0), addsat(a5_0, a7_0));
                    uchar4 n9_0 = a9_1;
                    uchar4 n9_1 = uchar4(a9_8, a9_0.x, a9_0.y, a9_0.z);
                    a9_8 = a9_0.w; a9_0 = n9_0; a9_1 = n9_1;
                    uchar4 n5_0 = uchar4(a5_4, a5_0.x, a5_0.y, a5_0.z);
                    a5_4 = a5_0.w; a5_0 = n5_0;
                    uchar4 n7_0 = uchar4(a7_1.x, a7_1.y, a7_1.z, a7_0.x);
                    a7_1 = uchar4(a7_0.y, a7_0.z, a7_0.w, 0u);
                    a7_0 = n7_0;
                }
            }
            grid_inited = true;
        }

        for (uint pi = pi_start; pi < pi_cur; pi++) {
            uint32_t r = params.primes[pi];
            if (r == 2u || r == 4u || r == 8u || r == 16u || r == 3u || r == 9u || r == 5u || r == 7u) {
                continue;
            }
            uint32_t recip1 = params.recip[pi] + 1u;
            uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
            uint k0 = params.slot_start[pi] - s_base;
            uint k1 = params.slot_end[pi] - s_base;
            if (r == 27u || r == 25u || r == 49u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = c0 + tid * du;
                    uint32_t bx = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        for (uint32_t vi = bx; vi < 128u; vi += r) poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                    } else if (si == 0xFFFFu) {
                        if (bx == 0u) {
                            uchar4 b4 = uchar4(b_uc);
                            for (uint w = 0u; w < 32u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                        }
                    } else {
                        uint32_t g = (si & 0x7FFFu) >> 8;
                        uint32_t si_red = si & 0xFFu;
                        if ((bx % g) == 0u) {
                            uint32_t q_red = r / g;
                            uint32_t bx_red = bx / g;
                            uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                            uint32_t vi = (neg_bx * si_red) % q_red;
                            for (; vi < 128u; vi += q_red) poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                        }
                    }
                }
            } else if (r >= 64u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = c0 + tid * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                        uint32_t vi2 = vi + r;
                        if (vi2 < 128u) poly2d_addsat_u8_64(tg_grid4, tid, vi2, b_uc);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 32u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            } else if (r >= 43u) {
                uint32_t r2 = r << 1u;
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = c0 + tid * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                        poly2d_addsat_u8_64(tg_grid4, tid, vi + r, b_uc);
                        uint32_t vi2 = vi + r2;
                        if (vi2 < 128u) poly2d_addsat_u8_64(tg_grid4, tid, vi2, b_uc);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 32u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            } else if (r >= 32u) {
                uint32_t r2 = r << 1u;
                uint32_t r3 = r2 + r;
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = c0 + tid * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                        poly2d_addsat_u8_64(tg_grid4, tid, vi + r, b_uc);
                        poly2d_addsat_u8_64(tg_grid4, tid, vi + r2, b_uc);
                        uint32_t vi3 = vi + r3;
                        if (vi3 < 128u) poly2d_addsat_u8_64(tg_grid4, tid, vi3, b_uc);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 32u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            } else {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = c0 + tid * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        for (; vi < 128u; vi += r) {
                            poly2d_addsat_u8_64(tg_grid4, tid, vi, b_uc);
                        }
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 32u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int32_t u_val = u0 + int32_t(tid);
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = float(u_val);
    float base_ns = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[5] + f2 * f2 * tg_gram[10]
                  + 2.0f * (f0 * f1 * tg_gram[1] + f0 * f2 * tg_gram[2] + f1 * f2 * tg_gram[6]);
    float cross_v = 2.0f * (f0 * tg_gram[3] + f1 * tg_gram[7] + f2 * tg_gram[11]);
    float w_v = tg_gram[15];
    uint32_t g_base = poly_gcd_u32(poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1))), uint32_t(abs(u_val)));

    int32_t min_pen = -30000;
    if (w_v > 1e-30f && isfinite(base_ns) && isfinite(cross_v) && isfinite(w_v)) {
        float fv_lo = float(v0);
        float fv_hi = float(v0 + 127);
        float fv_opt = clamp(-cross_v / (2.0f * w_v), fv_lo, fv_hi);
        float ns_min = base_ns + fv_opt * cross_v + fv_opt * fv_opt * w_v;
        if (isfinite(ns_min)) {
            float ns_safe = max(ns_min * 0.999f, 1e-12f);
            min_pen = clamp(int32_t(floor(0.5f * log(ns_safe) * params.pen_scale)) - 2, -30000, 150000);
        }
    }

    int32_t best_net = -2147483647;
    int16_t best_v = 0;
    for (uint w = 0u; w < 32u; ++w) {
        uchar4 v4 = tg_grid4[w][tid];
        uint32_t mx = uint32_t(max(max(v4.x, v4.y), max(v4.z, v4.w)));
        if ((int32_t(mx) << 5) - min_pen <= best_net) continue;
        uint32_t v_base = w << 2u;
        uchar s_arr[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            int32_t sc = int32_t(s_arr[k]) << 5;
            if (sc - min_pen <= best_net) continue;
            int32_t v_val = v0 + int32_t(v_base + k);
            float fv = float(v_val);
            float raw_ns = base_ns + fv * cross_v + fv * fv * w_v;
            if (!isfinite(raw_ns)) continue;
            float ns = max(raw_ns, 1e-12f);
            int32_t pen = clamp(int32_t(rint(0.5f * log(ns) * params.pen_scale)), -30000, 150000);
            int32_t net = sc - pen;
            if (net > best_net) {
                if (g_base == 1u || poly_gcd_u32(g_base, uint32_t(abs(v_val))) == 1u) {
                    best_net = net;
                    best_v = int16_t(v_val);
                }
            }
        }
    }
    // Reuse dead `tg_slot[0..143]` for `tg_best_net[64]`, `tg_best_uv[64]`, `top_n[8]`, `top_uv[8]` (-16 regs!)
    threadgroup int32_t  *tg_best_net = (threadgroup int32_t *)tg_slot;
    threadgroup uint32_t *tg_best_uv  = tg_slot + 64u;
    tg_best_net[tid] = best_net;
    tg_best_uv[tid]  = (uint32_t(uint16_t(int16_t(u_val))) & 0xFFFFu) | (uint32_t(uint16_t(best_v)) << 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        threadgroup int32_t  *top_n  = (threadgroup int32_t *)(tg_slot + 128u);
        threadgroup uint32_t *top_uv = tg_slot + 136u;
        for (uint s = 0u; s < 8u; s++) {
            top_n[s]  = -2147483647;
            top_uv[s] = 0u;
        }
        for (uint i = 0u; i < 64u; i++) {
            int32_t cn = tg_best_net[i];
            if (cn <= top_n[7]) continue;
            uint32_t cuv = tg_best_uv[i];
            for (uint s = 0u; s < 8u; s++) {
                if (cn > top_n[s]) {
                    int32_t tn = top_n[s]; uint32_t tuv = top_uv[s];
                    top_n[s] = cn; top_uv[s] = cuv;
                    cn = tn; cuv = tuv;
                }
            }
        }
        uint out_base = (b_idx * params.num_tiles + t_idx) * 8u;
        for (uint s = 0u; s < 8u; s++) {
            uint32_t uv = top_uv[s];
            out_hits[out_base + s] = Tile2DHit{ top_n[s], int16_t(uint16_t(uv & 0xFFFFu)), int16_t(uint16_t(uv >> 16u)) };
        }
    }
}

// ============================================================================
// Round 121 Track A: GPU-Side Poly2D Table Prep (`jl_poly_2d_prep_eval4_batch`)!
// Offloads all `471..905` x 4 cubic Horner evaluations + `sinv` lookups from CPU
// onto a ~0.08ms max-occupancy GPU pre-kernel (`512 B` TG-SRAM, 128 threads/TG,
// 7.2x smaller CPU->GPU upload `336 B/basis`, 0 CPU contention with `h_cpu`!).
// ============================================================================
struct Poly2DPrepParams {
    uint32_t num_bases;
    uint32_t n_mods;
    uint32_t n_slots;
    uint32_t _pad0;
    uint32_t primes[32];
    uint32_t recip[32];
    uint32_t inv_off[32];
    uint32_t slot_mod_idx[1024];
    uchar4   slot_pows[1024];
    uint16_t inv_tbl[1024];
};

kernel void jl_poly_2d_prep_eval4_batch(
    constant Poly2DPrepParams &prm  [[buffer(0)]],
    device const uchar4 *cm4_all    [[buffer(1)]],
    device uchar4 *b_eval4_all      [[buffer(2)]],
    device uint16_t *sinv_all       [[buffer(3)]],
    uint b_idx                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (b_idx >= prm.num_bases) return;
    uint n_mods = prm.n_mods;
    uint n_slots = prm.n_slots;
    threadgroup uchar4 tg_cm[128u];
    uint n_cm = n_mods * 4u;
    device const uchar4 *cm_src = cm4_all + b_idx * n_cm;
    if (tid < n_cm) {
        tg_cm[tid] = cm_src[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar4 *e4_dst = b_eval4_all + b_idx * n_slots;
    device uint16_t *si_dst = sinv_all + b_idx * n_slots;
    for (uint s = tid; s < n_slots; s += 128u) {
        uint pi = prm.slot_mod_idx[s];
        uint32_t r = prm.primes[pi];
        uint32_t rec1 = prm.recip[pi] + 1u;
        uchar4 pw = prm.slot_pows[s];
        uint32_t p0 = uint32_t(pw.x);
        uint32_t p1 = uint32_t(pw.y);
        uint32_t p2 = uint32_t(pw.z);
        uint32_t p3 = uint32_t(pw.w);
        uint base_k = pi * 4u;
        uchar4 c0 = tg_cm[base_k + 0u];
        uchar4 c1 = tg_cm[base_k + 1u];
        uchar4 c2 = tg_cm[base_k + 2u];
        uchar4 c3 = tg_cm[base_k + 3u];
        uint32_t v0 = uint32_t(c0.x) * p0 + uint32_t(c0.y) * p1 + uint32_t(c0.z) * p2 + uint32_t(c0.w) * p3;
        uint32_t e0 = v0 - mulhi(v0, rec1) * r;
        uint32_t v1 = uint32_t(c1.x) * p0 + uint32_t(c1.y) * p1 + uint32_t(c1.z) * p2 + uint32_t(c1.w) * p3;
        uint32_t e1 = v1 - mulhi(v1, rec1) * r;
        uint32_t v2 = uint32_t(c2.x) * p0 + uint32_t(c2.y) * p1 + uint32_t(c2.z) * p2 + uint32_t(c2.w) * p3;
        uint32_t e2 = v2 - mulhi(v2, rec1) * r;
        uint32_t v3 = uint32_t(c3.x) * p0 + uint32_t(c3.y) * p1 + uint32_t(c3.z) * p2 + uint32_t(c3.w) * p3;
        uint32_t e3 = v3 - mulhi(v3, rec1) * r;
        e4_dst[s] = uchar4(uchar(e0), uchar(e1), uchar(e2), uchar(e3));
        si_dst[s] = prm.inv_tbl[prm.inv_off[pi] + e3];
    }
}

// ============================================================================
// Round 120 Track C: 128-Thread 2x-Occupancy Zero-Bank-Conflict 2D-Line Root-Sieve (`v3`)!
//   - 128 threads/TG (`u_rel = tid & 63`, `vh = tid >> 6`): each thread owns ONLY 64 `v` entries
//     in `tg_grid4[16][128]` (EXACT 8,192 B, bank = `tid & 31` -> ZERO bank conflicts for ALL `vi`!)
//   - Total TG-SRAM = 9,408 B -> 3 TGs/CU x 128 threads = 384 threads/CU (2.0x occupancy vs v2!)
//   - 2x faster Stage 1 (`tg_slot`), 2x faster Stage 2a flush, 2x fewer Stage 2b RMWs/thread,
//     2x faster Stage 3 with tighter per-half `min_pen` bound, and 100.000% bit-identical to `v1`/`v2`!
// ============================================================================
kernel void jl_root_sieve_2d_line_u8_v3_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uchar4 *b_eval4_all   [[buffer(1)]],
    device const uint16_t *sinv_all    [[buffer(2)]],
    device const float *gram_all       [[buffer(3)]],
    device const Tile2DSpec *tiles     [[buffer(4)]],
    device Tile2DHit *out_hits         [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint b_idx = tg_pos.y;
    uint t_idx = tg_pos.x;
    if (b_idx >= params.num_bases || t_idx >= params.num_tiles) return;

    threadgroup uchar4   tg_grid4[16u][128u];          // 8,192 B (EXACT 8 KB, ZERO bank conflicts!)
    threadgroup uint32_t tg_slot[256u];                // 1,024 B
    threadgroup uint8_t  tg_tmod[32u * 4u];            //   128 B
    threadgroup float    tg_gram[16u];                 //    64 B

    uint u_rel = tid & 63u;
    uint vh = tid >> 6u;

    Tile2DSpec spec = tiles[t_idx];
    int32_t a0 = int32_t(spec.a0);
    int32_t a1 = int32_t(spec.a1);
    int32_t u0 = int32_t(spec.u0);
    int32_t v0 = int32_t(spec.v0);

    uint n_mods = params.n_mods;
    uint n_slots = params.n_slots;
    if (tid < n_mods) {
        uint32_t r = params.primes[tid];
        uint32_t recip = params.recip[tid];
        tg_tmod[tid * 4u + 0u] = uint8_t(poly_rem_euclid(a0, r, recip));
        tg_tmod[tid * 4u + 1u] = uint8_t(poly_rem_euclid(a1, r, recip));
        tg_tmod[tid * 4u + 2u] = uint8_t(poly_rem_euclid(u0, r, recip));
        tg_tmod[tid * 4u + 3u] = uint8_t(poly_rem_euclid(v0, r, recip));
    }
    if (tid < 16u) {
        tg_gram[tid] = gram_all[b_idx * 16u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar4 *e4_src = b_eval4_all + b_idx * n_slots;
    device const uint16_t *si_src = sinv_all + b_idx * n_slots;

    uint pi_cur = 0u;
    bool grid_inited = false;
    while (pi_cur < n_mods) {
        uint pi_start = pi_cur;
        uint s_base = params.slot_start[pi_start];
        uint s_lim = s_base;
        while (pi_cur < n_mods && (params.slot_end[pi_cur] - s_base) <= 256u) {
            s_lim = params.slot_end[pi_cur];
            pi_cur++;
        }
        uint chunk_len = s_lim - s_base;
        for (uint k = tid; k < chunk_len; k += 128u) {
            uint s = s_base + k;
            uint pi = params.slot_mod_idx[s];
            uint32_t r = params.primes[pi];
            uint32_t recip1 = params.recip[pi] + 1u;
            uint32_t si = uint32_t(si_src[s]);
            uchar4 ev = e4_src[s];
            uint32_t e0 = uint32_t(ev.x);
            uint32_t e1 = uint32_t(ev.y);
            uint32_t e2 = uint32_t(ev.z);
            uint32_t e3 = uint32_t(ev.w);
            uint32_t a0m = uint32_t(tg_tmod[pi * 4u + 0u]);
            uint32_t a1m = uint32_t(tg_tmod[pi * 4u + 1u]);
            uint32_t u0m = uint32_t(tg_tmod[pi * 4u + 2u]);
            uint32_t v0m = uint32_t(tg_tmod[pi * 4u + 3u]);
            uint32_t sum0 = a0m * e0 + a1m * e1 + u0m * e2 + v0m * e3;
            uint32_t base0 = sum0 - mulhi(sum0, recip1) * r;
            uint32_t c0_v, du_v;
            if (si < 0x8000u) {
                uint32_t neg_b0 = (base0 == 0u) ? 0u : (r - base0);
                uint32_t neg_e2 = (e2 == 0u) ? 0u : (r - e2);
                uint32_t p0 = neg_b0 * si;
                uint32_t p1 = neg_e2 * si;
                c0_v = p0 - mulhi(p0, recip1) * r;
                du_v = p1 - mulhi(p1, recip1) * r;
            } else {
                c0_v = base0;
                du_v = e2;
            }
            tg_slot[k] = c0_v | (du_v << 8u) | (si << 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!grid_inited) {
            {
                uchar4 q0 = uchar4(0u), q1 = uchar4(0u), q2 = uchar4(0u), q3 = uchar4(0u);
                for (uint pi = pi_start; pi < pi_cur; pi++) {
                    uint32_t r = params.primes[pi];
                    if (r != 2u && r != 4u && r != 8u && r != 16u) continue;
                    uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
                    uint k0 = params.slot_start[pi] - s_base;
                    uint k1 = params.slot_end[pi] - s_base;
                    if (r == 2u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t vi = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 1u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else if (vi == 0u) {
                                uchar4 b4 = uchar4(b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    } else if (r == 4u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 3u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uchar4 b4 = uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else if ((bx & 1u) == 0u) {
                                uint32_t vi = ((bx >> 1u) * (si & 0xFFu)) & 1u;
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    } else if (r == 8u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 7u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uint32_t l = bx & 3u;
                                uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                if (bx < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                                else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else {
                                uint32_t g = (si & 0x7FFFu) >> 8;
                                if ((bx & (g - 1u)) == 0u) {
                                    uint32_t q_red = 8u / g;
                                    uint32_t bx_red = bx / g;
                                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                                    if (q_red == 4u) {
                                        uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    } else {
                                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    }
                                }
                            }
                        }
                    } else { // r == 16u
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 15u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                uint32_t l = bx & 3u;
                                uint32_t w = bx >> 2u;
                                uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                q0 = addsat(q0, (w == 0u) ? b4 : uchar4(0u));
                                q1 = addsat(q1, (w == 1u) ? b4 : uchar4(0u));
                                q2 = addsat(q2, (w == 2u) ? b4 : uchar4(0u));
                                q3 = addsat(q3, (w == 3u) ? b4 : uchar4(0u));
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    uchar4 b4 = uchar4(b_uc);
                                    q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                }
                            } else {
                                uint32_t g = (si & 0x7FFFu) >> 8;
                                if ((bx & (g - 1u)) == 0u) {
                                    uint32_t q_red = 16u / g;
                                    uint32_t bx_red = bx / g;
                                    uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                                    if (q_red == 8u) {
                                        uint32_t l = vi & 3u;
                                        uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                        if (vi < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                                        else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                                    } else if (q_red == 4u) {
                                        uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    } else {
                                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                                    }
                                }
                            }
                        }
                    }
                }
                // 16 | 64 -> identical period-16 pattern for both vh=0 and vh=1!
                for (uint w = 0u; w < 16u; w += 4u) {
                    tg_grid4[w + 0u][tid] = q0;
                    tg_grid4[w + 1u][tid] = q1;
                    tg_grid4[w + 2u][tid] = q2;
                    tg_grid4[w + 3u][tid] = q3;
                }
            }
            {
                uchar4 a9_0 = uchar4(0u), a9_1 = uchar4(0u);
                uchar  a9_8 = 0u;
                uchar4 a5_0 = uchar4(0u);
                uchar  a5_4 = 0u;
                uchar4 a7_0 = uchar4(0u), a7_1 = uchar4(0u);
                for (uint pi = pi_start; pi < pi_cur; pi++) {
                    uint32_t r = params.primes[pi];
                    if (r != 3u && r != 9u && r != 5u && r != 7u) continue;
                    uint32_t recip1 = params.recip[pi] + 1u;
                    uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
                    uint k0 = params.slot_start[pi] - s_base;
                    uint k1 = params.slot_end[pi] - s_base;
                    if (r == 3u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 3u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                                a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                                if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                            } else if (vi == 0u) {
                                a9_0 = addsat(a9_0, uchar4(b_uc));
                                a9_1 = addsat(a9_1, uchar4(b_uc));
                                a9_8 = addsat(a9_8, b_uc);
                            }
                        }
                    } else if (r == 9u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                            uint32_t bx = sum_v - mulhi(sum_v, recip1) * 9u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a9_0 = addsat(a9_0, uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u));
                                a9_1 = addsat(a9_1, uchar4(bx == 4u ? b_uc : 0u, bx == 5u ? b_uc : 0u, bx == 6u ? b_uc : 0u, bx == 7u ? b_uc : 0u));
                                if (bx == 8u) a9_8 = addsat(a9_8, b_uc);
                            } else if (si == 0xFFFFu) {
                                if (bx == 0u) {
                                    a9_0 = addsat(a9_0, uchar4(b_uc));
                                    a9_1 = addsat(a9_1, uchar4(b_uc));
                                    a9_8 = addsat(a9_8, b_uc);
                                }
                            } else {
                                uint32_t q3v = (bx >= 6u) ? 2u : ((bx >= 3u) ? 1u : 0u);
                                if (bx == q3v * 3u) {
                                    uint32_t neg_bx = (q3v == 0u) ? 0u : (3u - q3v);
                                    uint32_t vi = (neg_bx * (si & 0xFFu)) % 3u;
                                    a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                                    a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                                    if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                                }
                            }
                        }
                    } else if (r == 5u) {
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 5u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a5_0 = addsat(a5_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                                if (vi == 4u) a5_4 = addsat(a5_4, b_uc);
                            } else if (vi == 0u) {
                                a5_0 = addsat(a5_0, uchar4(b_uc));
                                a5_4 = addsat(a5_4, b_uc);
                            }
                        }
                    } else { // r == 7u
                        for (uint k = k0; k < k1; k++) {
                            uint32_t pk = tg_slot[k];
                            uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                            uint32_t vi = sum_v - mulhi(sum_v, recip1) * 7u;
                            uint32_t si = pk >> 16u;
                            if (si < 0x8000u) {
                                a7_0 = addsat(a7_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                                a7_1 = addsat(a7_1, uchar4(vi == 4u ? b_uc : 0u, vi == 5u ? b_uc : 0u, vi == 6u ? b_uc : 0u, 0u));
                            } else if (vi == 0u) {
                                a7_0 = addsat(a7_0, uchar4(b_uc));
                                a7_1 = addsat(a7_1, uchar4(b_uc, b_uc, b_uc, 0u));
                            }
                        }
                    }
                }
                // Advance phase to v = 64 for vh == 1 (64%9=1, 64%5=4, 64%7=1)!
                if (vh != 0u) {
                    uchar4 t9_0 = uchar4(a9_0.y, a9_0.z, a9_0.w, a9_1.x);
                    uchar4 t9_1 = uchar4(a9_1.y, a9_1.z, a9_1.w, a9_8);
                    a9_8 = a9_0.x; a9_0 = t9_0; a9_1 = t9_1;
                    uchar4 t5_0 = uchar4(a5_4, a5_0.x, a5_0.y, a5_0.z);
                    a5_4 = a5_0.w; a5_0 = t5_0;
                    uchar4 t7_0 = uchar4(a7_0.y, a7_0.z, a7_0.w, a7_1.x);
                    a7_1 = uchar4(a7_1.y, a7_1.z, a7_0.x, 0u);
                    a7_0 = t7_0;
                }
                for (uint w = 0u; w < 16u; ++w) {
                    tg_grid4[w][tid] = addsat(addsat(tg_grid4[w][tid], a9_0), addsat(a5_0, a7_0));
                    uchar4 n9_0 = a9_1;
                    uchar4 n9_1 = uchar4(a9_8, a9_0.x, a9_0.y, a9_0.z);
                    a9_8 = a9_0.w; a9_0 = n9_0; a9_1 = n9_1;
                    uchar4 n5_0 = uchar4(a5_4, a5_0.x, a5_0.y, a5_0.z);
                    a5_4 = a5_0.w; a5_0 = n5_0;
                    uchar4 n7_0 = uchar4(a7_1.x, a7_1.y, a7_1.z, a7_0.x);
                    a7_1 = uchar4(a7_0.y, a7_0.z, a7_0.w, 0u);
                    a7_0 = n7_0;
                }
            }
            grid_inited = true;
        }

        // Round 131 Track B: Zero-extra-register hoisted `off_vh` (replaces per-slot `sub64` branch!)
        for (uint pi = pi_start; pi < pi_cur; pi++) {
            uint32_t r = params.primes[pi];
            if (r == 2u || r == 4u || r == 8u || r == 16u || r == 3u || r == 9u || r == 5u || r == 7u) {
                continue;
            }
            uint32_t recip1 = params.recip[pi] + 1u;
            uint32_t off_vh = vh ? (r - (64u - mulhi(64u, recip1) * r)) : 0u;
            uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
            uint k0 = params.slot_start[pi] - s_base;
            uint k1 = params.slot_end[pi] - s_base;
            if (r == 27u || r == 25u || r == 49u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        uint32_t sum_v = (c0 + off_vh) + u_rel * du;
                        uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                        for (; vi < 64u; vi += r) poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                    } else {
                        uint32_t sum_v = c0 + u_rel * du;
                        uint32_t bx = sum_v - mulhi(sum_v, recip1) * r;
                        if (si == 0xFFFFu) {
                            if (bx == 0u) {
                                uchar4 b4 = uchar4(b_uc);
                                for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                            }
                        } else {
                            uint32_t g = (si & 0x7FFFu) >> 8;
                            uint32_t si_red = si & 0xFFu;
                            if ((bx % g) == 0u) {
                                uint32_t q_red = r / g;
                                uint32_t bx_red = bx / g;
                                uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                                uint32_t vi = (neg_bx * si_red) % q_red;
                                if (vh != 0u) {
                                    uint32_t s64_q = 64u % q_red;
                                    vi = (vi >= s64_q) ? (vi - s64_q) : (vi + q_red - s64_q);
                                }
                                for (; vi < 64u; vi += q_red) poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                            }
                        }
                    }
                }
            } else if (r >= 64u) {
                // Pure prime r >= 64 (67, 71, 73): at most ONE hit in [0, 63]!
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = (c0 + ((si < 0x8000u) ? off_vh : 0u)) + u_rel * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        if (vi < 64u) poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            } else if (r >= 32u) {
                // Pure prime 32 <= r <= 61: 1 unconditional + 1 conditional hit in [0, 63]!
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = (c0 + ((si < 0x8000u) ? off_vh : 0u)) + u_rel * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                        uint32_t vi2 = vi + r;
                        if (vi2 < 64u) poly2d_addsat_u8_128(tg_grid4, tid, vi2, b_uc);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            } else {
                // Pure prime 11 <= r < 32
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t c0 = pk & 0xFFu;
                    uint32_t du = (pk >> 8u) & 0xFFu;
                    uint32_t si = pk >> 16u;
                    uint32_t sum_v = (c0 + ((si < 0x8000u) ? off_vh : 0u)) + u_rel * du;
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                    if (si < 0x8000u) {
                        for (; vi < 64u; vi += r) {
                            poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                        }
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int32_t u_val = u0 + int32_t(u_rel);
    int32_t v0_loc = v0 + (vh ? 64 : 0);
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = float(u_val);
    float base_ns = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[5] + f2 * f2 * tg_gram[10]
                  + 2.0f * (f0 * f1 * tg_gram[1] + f0 * f2 * tg_gram[2] + f1 * f2 * tg_gram[6]);
    float cross_v = 2.0f * (f0 * tg_gram[3] + f1 * tg_gram[7] + f2 * tg_gram[11]);
    float w_v = tg_gram[15];
    uint32_t g_base = poly_gcd_u32(poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1))), uint32_t(abs(u_val)));

    int32_t min_pen = -30000;
    uint w_seed = 0u;
    if (w_v > 1e-30f && isfinite(base_ns) && isfinite(cross_v) && isfinite(w_v)) {
        float fv_lo = float(v0_loc);
        float fv_hi = float(v0_loc + 63);
        float fv_opt = clamp(-cross_v / (2.0f * w_v), fv_lo, fv_hi);
        w_seed = uint(clamp(int32_t(fv_opt) - v0_loc, 0, 63)) >> 2u;
        float ns_min = base_ns + fv_opt * cross_v + fv_opt * fv_opt * w_v;
        if (isfinite(ns_min)) {
            float ns_safe = max(ns_min * 0.999f, 1e-12f);
            min_pen = clamp(int32_t(floor(0.5f * log(ns_safe) * params.pen_scale)) - 2, -30000, 150000);
        }
    }

    // Round 149-B: Start Stage-3 scan at `w_seed` (quadratic norm minimum) so `best_net` locks tight on iteration 0,
    // pruning ~75% of transcendental `log()` + `poly_gcd_u32` calls while keeping 100.000% bit-exact tie-breaking!
    int32_t best_net = -2147483647;
    int16_t best_v = 0;
    for (uint wi = 0u; wi < 16u; ++wi) {
        uint w = (wi + w_seed) & 15u;
        uchar4 v4 = tg_grid4[w][tid];
        uint32_t mx = uint32_t(max(max(v4.x, v4.y), max(v4.z, v4.w)));
        if ((int32_t(mx) << 5) - min_pen < best_net) continue;
        uint32_t v_base = w << 2u;
        uchar s_arr[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            int32_t sc = int32_t(s_arr[k]) << 5;
            if (sc - min_pen < best_net) continue;
            int32_t v_val = v0_loc + int32_t(v_base + k);
            float fv = float(v_val);
            float raw_ns = base_ns + fv * cross_v + fv * fv * w_v;
            if (!isfinite(raw_ns)) continue;
            float ns = max(raw_ns, 1e-12f);
            int32_t pen = clamp(int32_t(rint(0.5f * log(ns) * params.pen_scale)), -30000, 150000);
            int32_t net = sc - pen;
            if (net > best_net || (net == best_net && int16_t(v_val) < best_v)) {
                if (g_base == 1u || poly_gcd_u32(g_base, uint32_t(abs(v_val))) == 1u) {
                    best_net = net;
                    best_v = int16_t(v_val);
                }
            }
        }
    }
    // Reuse dead `tg_slot[0..255]` (`1,024 B`): `[0..127]` = `tg_best_net`, `[128..255]` = `tg_best_uv`!
    threadgroup int32_t  *tg_best_net = (threadgroup int32_t *)tg_slot;
    threadgroup uint32_t *tg_best_uv  = tg_slot + 128u;
    tg_best_net[tid] = best_net;
    tg_best_uv[tid]  = (uint32_t(uint16_t(int16_t(u_val))) & 0xFFFFu) | (uint32_t(uint16_t(best_v)) << 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact bit-identical tie-breaking merge: strict `n1 > n0` keeps lower-`v` half on tie!
    if (tid < 64u) {
        int32_t n0 = tg_best_net[tid];
        int32_t n1 = tg_best_net[tid + 64u];
        if (n1 > n0) {
            tg_best_net[tid] = n1;
            tg_best_uv[tid]  = tg_best_uv[tid + 64u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        threadgroup int32_t  *top_n  = (threadgroup int32_t *)(tg_slot + 64u);
        threadgroup uint32_t *top_uv = tg_slot + 72u;
        for (uint s = 0u; s < 8u; s++) {
            top_n[s]  = -2147483647;
            top_uv[s] = 0u;
        }
        for (uint i = 0u; i < 64u; i++) {
            int32_t cn = tg_best_net[i];
            if (cn <= top_n[7]) continue;
            uint32_t cuv = tg_best_uv[i];
            for (uint s = 0u; s < 8u; s++) {
                if (cn > top_n[s]) {
                    int32_t tn = top_n[s]; uint32_t tuv = top_uv[s];
                    top_n[s] = cn; top_uv[s] = cuv;
                    cn = tn; cuv = tuv;
                }
            }
        }
        uint out_base = (b_idx * params.num_tiles + t_idx) * 8u;
        for (uint s = 0u; s < 8u; s++) {
            uint32_t uv = top_uv[s];
            out_hits[out_base + s] = Tile2DHit{ top_n[s], int16_t(uint16_t(uv & 0xFFFFu)), int16_t(uint16_t(uv >> 16u)) };
        }
    }
}

// ============================================================================
// Round 133 Track A: 1-Chunk Zero-Div `<=256`-Slot 2D-Line Root-Sieve (`v4`)!
//   - Specialized for `n_slots <= 256` & no `{25, 27, 49}` (`{2,4,8,16,3,9,5,7,11..31}` = 225 slots,
//     retaining 95.3% of `alpha_g` variance while cutting global reads `-52%` & TG-SRAM RMWs `-48%`!)
//   - ZERO `while` chunk loop, ZERO 32-bit integer `/` or `%` (ctz-shifts for `{8,16}`, sub-3 for `9`),
//     1 single `tg_slot` load + barrier, targeting `max_tg = 1024` & ~2x faster `gpu_Poly2D`!
// ============================================================================
template<bool HAS_STAGE2B>
static inline void jl_root_sieve_2d_line_u8_v4_impl(
    constant Poly2DLineParams &params,
    device const uchar4 *b_eval4_all,
    device const uint16_t *sinv_all,
    device const float *gram_all,
    device const Tile2DSpec *tiles,
    device Tile2DHit *out_hits,
    threadgroup uchar4 (&tg_grid4)[16u][128u],
    threadgroup uint32_t *tg_slot,
    threadgroup uint32_t *tg_tmod_u32,
    threadgroup float *tg_gram,
    uint2 tg_pos,
    uint tid
) {
    uint b_idx = tg_pos.y;
    uint t_idx = tg_pos.x;
    if (b_idx >= params.num_bases || t_idx >= params.num_tiles) return;

    threadgroup uint8_t *tg_tmod = (threadgroup uint8_t *)tg_tmod_u32;

    uint u_rel = tid & 63u;
    uint vh = tid >> 6u;

    Tile2DSpec spec = tiles[t_idx];
    int32_t a0 = int32_t(spec.a0);
    int32_t a1 = int32_t(spec.a1);
    int32_t u0 = int32_t(spec.u0);
    int32_t v0 = int32_t(spec.v0);

    uint n_mods = params.n_mods;
    uint n_slots = params.n_slots;
    if (tid < n_mods) {
        uint32_t r = params.primes[tid];
        uint32_t recip = params.recip[tid];
        tg_tmod[tid * 4u + 0u] = uint8_t(poly_rem_euclid(a0, r, recip));
        tg_tmod[tid * 4u + 1u] = uint8_t(poly_rem_euclid(a1, r, recip));
        tg_tmod[tid * 4u + 2u] = uint8_t(poly_rem_euclid(u0, r, recip));
        tg_tmod[tid * 4u + 3u] = uint8_t(poly_rem_euclid(v0, r, recip));
    }
    if (tid < 16u) {
        tg_gram[tid] = gram_all[b_idx * 16u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar4 *e4_src = b_eval4_all + b_idx * n_slots;
    device const uint16_t *si_src = sinv_all + b_idx * n_slots;

    for (uint k = tid; k < n_slots; k += 128u) {
        uint pi = params.slot_mod_idx[k];
        uint32_t r = params.primes[pi];
        uint32_t recip1 = params.recip[pi] + 1u;
        uint32_t si = uint32_t(si_src[k]);
        uchar4 ev = e4_src[k];
        uint32_t e0 = uint32_t(ev.x);
        uint32_t e1 = uint32_t(ev.y);
        uint32_t e2 = uint32_t(ev.z);
        uint32_t e3 = uint32_t(ev.w);
        uint32_t a0m = uint32_t(tg_tmod[pi * 4u + 0u]);
        uint32_t a1m = uint32_t(tg_tmod[pi * 4u + 1u]);
        uint32_t u0m = uint32_t(tg_tmod[pi * 4u + 2u]);
        uint32_t v0m = uint32_t(tg_tmod[pi * 4u + 3u]);
        uint32_t sum0 = a0m * e0 + a1m * e1 + u0m * e2 + v0m * e3;
        uint32_t base0 = sum0 - mulhi(sum0, recip1) * r;
        uint32_t c0_v, du_v;
        if (si < 0x8000u) {
            uint32_t neg_b0 = (base0 == 0u) ? 0u : (r - base0);
            uint32_t neg_e2 = (e2 == 0u) ? 0u : (r - e2);
            uint32_t p0 = neg_b0 * si;
            uint32_t p1 = neg_e2 * si;
            c0_v = p0 - mulhi(p0, recip1) * r;
            du_v = p1 - mulhi(p1, recip1) * r;
        } else {
            c0_v = base0;
            du_v = e2;
        }
        tg_slot[k] = c0_v | (du_v << 8u) | (si << 16u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2a-1: Powers of 2 (`{2, 4, 8, 16}`, exact period 16 -> zero dynamic udiv!)
    {
        uchar4 q0 = uchar4(0u), q1 = uchar4(0u), q2 = uchar4(0u), q3 = uchar4(0u);
        for (uint pi = 0u; pi < n_mods; pi++) {
            uint32_t r = params.primes[pi];
            if (r != 2u && r != 4u && r != 8u && r != 16u) continue;
            uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
            uint k0 = params.slot_start[pi];
            uint k1 = params.slot_end[pi];
            if (r == 2u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t vi = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 1u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                    } else if (vi == 0u) {
                        uchar4 b4 = uchar4(b_uc);
                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                    }
                }
            } else if (r == 4u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 3u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        uchar4 b4 = uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u);
                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                    } else if (si == 0xFFFFu) {
                        if (bx == 0u) {
                            uchar4 b4 = uchar4(b_uc);
                            q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                        }
                    } else if ((bx & 1u) == 0u) {
                        uint32_t vi = ((bx >> 1u) * (si & 0xFFu)) & 1u;
                        uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                        q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                    }
                }
            } else if (r == 8u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 7u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        uint32_t l = bx & 3u;
                        uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                        if (bx < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                        else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                    } else if (si == 0xFFFFu) {
                        if (bx == 0u) {
                            uchar4 b4 = uchar4(b_uc);
                            q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                        }
                    } else {
                        uint32_t g = (si & 0x7FFFu) >> 8;
                        if ((bx & (g - 1u)) == 0u) {
                            uint32_t sh = ctz(g);
                            uint32_t q_red = 8u >> sh;
                            uint32_t bx_red = bx >> sh;
                            uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                            uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                            if (q_red == 4u) {
                                uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else {
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    }
                }
            } else { // r == 16u
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t bx = ((pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu)) & 15u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        uint32_t l = bx & 3u;
                        uint32_t w = bx >> 2u;
                        uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                        q0 = addsat(q0, (w == 0u) ? b4 : uchar4(0u));
                        q1 = addsat(q1, (w == 1u) ? b4 : uchar4(0u));
                        q2 = addsat(q2, (w == 2u) ? b4 : uchar4(0u));
                        q3 = addsat(q3, (w == 3u) ? b4 : uchar4(0u));
                    } else if (si == 0xFFFFu) {
                        if (bx == 0u) {
                            uchar4 b4 = uchar4(b_uc);
                            q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                        }
                    } else {
                        uint32_t g = (si & 0x7FFFu) >> 8;
                        if ((bx & (g - 1u)) == 0u) {
                            uint32_t sh = ctz(g);
                            uint32_t q_red = 16u >> sh;
                            uint32_t bx_red = bx >> sh;
                            uint32_t neg_bx = (bx_red == 0u) ? 0u : (q_red - bx_red);
                            uint32_t vi = (neg_bx * (si & 0xFFu)) & (q_red - 1u);
                            if (q_red == 8u) {
                                uint32_t l = vi & 3u;
                                uchar4 b4 = uchar4(l == 0u ? b_uc : 0u, l == 1u ? b_uc : 0u, l == 2u ? b_uc : 0u, l == 3u ? b_uc : 0u);
                                if (vi < 4u) { q0 = addsat(q0, b4); q2 = addsat(q2, b4); }
                                else         { q1 = addsat(q1, b4); q3 = addsat(q3, b4); }
                            } else if (q_red == 4u) {
                                uchar4 b4 = uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            } else {
                                uchar4 b4 = (vi == 0u) ? uchar4(b_uc, 0u, b_uc, 0u) : uchar4(0u, b_uc, 0u, b_uc);
                                q0 = addsat(q0, b4); q1 = addsat(q1, b4); q2 = addsat(q2, b4); q3 = addsat(q3, b4);
                            }
                        }
                    }
                }
            }
        }
        for (uint w = 0u; w < 16u; w += 4u) {
            tg_grid4[w + 0u][tid] = q0;
            tg_grid4[w + 1u][tid] = q1;
            tg_grid4[w + 2u][tid] = q2;
            tg_grid4[w + 3u][tid] = q3;
        }
    }

    // Stage 2a-2: Small odd moduli (`{3, 9, 5, 7}`) fused in registers -> 16 TG-SRAM RMWs!
    {
        uchar4 a9_0 = uchar4(0u), a9_1 = uchar4(0u);
        uchar  a9_8 = 0u;
        uchar4 a5_0 = uchar4(0u);
        uchar  a5_4 = 0u;
        uchar4 a7_0 = uchar4(0u), a7_1 = uchar4(0u);
        for (uint pi = 0u; pi < n_mods; pi++) {
            uint32_t r = params.primes[pi];
            if (r != 3u && r != 9u && r != 5u && r != 7u) continue;
            uint32_t recip1 = params.recip[pi] + 1u;
            uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
            uint k0 = params.slot_start[pi];
            uint k1 = params.slot_end[pi];
            if (r == 3u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * 3u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                        a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                        if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                    } else if (vi == 0u) {
                        a9_0 = addsat(a9_0, uchar4(b_uc));
                        a9_1 = addsat(a9_1, uchar4(b_uc));
                        a9_8 = addsat(a9_8, b_uc);
                    }
                }
            } else if (r == 9u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t bx = sum_v - mulhi(sum_v, recip1) * 9u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a9_0 = addsat(a9_0, uchar4(bx == 0u ? b_uc : 0u, bx == 1u ? b_uc : 0u, bx == 2u ? b_uc : 0u, bx == 3u ? b_uc : 0u));
                        a9_1 = addsat(a9_1, uchar4(bx == 4u ? b_uc : 0u, bx == 5u ? b_uc : 0u, bx == 6u ? b_uc : 0u, bx == 7u ? b_uc : 0u));
                        if (bx == 8u) a9_8 = addsat(a9_8, b_uc);
                    } else if (si == 0xFFFFu) {
                        if (bx == 0u) {
                            a9_0 = addsat(a9_0, uchar4(b_uc));
                            a9_1 = addsat(a9_1, uchar4(b_uc));
                            a9_8 = addsat(a9_8, b_uc);
                        }
                    } else {
                        uint32_t q3v = (bx >= 6u) ? 2u : ((bx >= 3u) ? 1u : 0u);
                        if (bx == q3v * 3u) {
                            uint32_t neg_bx = (q3v == 0u) ? 0u : (3u - q3v);
                            uint32_t prod3 = neg_bx * (si & 0xFFu);
                            uint32_t vi = (prod3 >= 3u) ? (prod3 - 3u) : prod3;
                            a9_0 = addsat(a9_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u));
                            a9_1 = addsat(a9_1, uchar4(vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u));
                            if (vi == 2u) a9_8 = addsat(a9_8, b_uc);
                        }
                    }
                }
            } else if (r == 5u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * 5u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a5_0 = addsat(a5_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                        if (vi == 4u) a5_4 = addsat(a5_4, b_uc);
                    } else if (vi == 0u) {
                        a5_0 = addsat(a5_0, uchar4(b_uc));
                        a5_4 = addsat(a5_4, b_uc);
                    }
                }
            } else { // r == 7u
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * 7u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a7_0 = addsat(a7_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                        a7_1 = addsat(a7_1, uchar4(vi == 4u ? b_uc : 0u, vi == 5u ? b_uc : 0u, vi == 6u ? b_uc : 0u, 0u));
                    } else if (vi == 0u) {
                        a7_0 = addsat(a7_0, uchar4(b_uc));
                        a7_1 = addsat(a7_1, uchar4(b_uc, b_uc, b_uc, 0u));
                    }
                }
            }
        }
        if (vh != 0u) {
            uchar4 t9_0 = uchar4(a9_0.y, a9_0.z, a9_0.w, a9_1.x);
            uchar4 t9_1 = uchar4(a9_1.y, a9_1.z, a9_1.w, a9_8);
            a9_8 = a9_0.x; a9_0 = t9_0; a9_1 = t9_1;
            uchar4 t5_0 = uchar4(a5_4, a5_0.x, a5_0.y, a5_0.z);
            a5_4 = a5_0.w; a5_0 = t5_0;
            uchar4 t7_0 = uchar4(a7_0.y, a7_0.z, a7_0.w, a7_1.x);
            a7_1 = uchar4(a7_1.y, a7_1.z, a7_0.x, 0u);
            a7_0 = t7_0;
        }
        for (uint w = 0u; w < 16u; ++w) {
            tg_grid4[w][tid] = addsat(addsat(tg_grid4[w][tid], a9_0), addsat(a5_0, a7_0));
            uchar4 n9_0 = a9_1;
            uchar4 n9_1 = uchar4(a9_8, a9_0.x, a9_0.y, a9_0.z);
            a9_8 = a9_0.w; a9_0 = n9_0; a9_1 = n9_1;
            uchar4 n5_0 = uchar4(a5_4, a5_0.x, a5_0.y, a5_0.z);
            a5_4 = a5_0.w; a5_0 = n5_0;
            uchar4 n7_0 = uchar4(a7_1.x, a7_1.y, a7_1.z, a7_0.x);
            a7_1 = uchar4(a7_0.y, a7_0.z, a7_0.w, 0u);
            a7_0 = n7_0;
        }
    }

    // Stage 2a-3: Register-fuse `{11, 13}` (`26` slots -> 16 TG-SRAM RMWs instead of 139, reusing `{3,9,5,7}` regs!)
    {
        uchar4 a11_0 = uchar4(0u), a11_1 = uchar4(0u), a11_2 = uchar4(0u);
        uchar4 a13_0 = uchar4(0u), a13_1 = uchar4(0u), a13_2 = uchar4(0u);
        uchar  a13_12 = 0u;
        for (uint pi = 0u; pi < n_mods; pi++) {
            uint32_t r = params.primes[pi];
            if (r != 11u && r != 13u) continue;
            uint32_t recip1 = params.recip[pi] + 1u;
            uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
            uint k0 = params.slot_start[pi];
            uint k1 = params.slot_end[pi];
            if (r == 11u) {
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * 11u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a11_0 = addsat(a11_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                        a11_1 = addsat(a11_1, uchar4(vi == 4u ? b_uc : 0u, vi == 5u ? b_uc : 0u, vi == 6u ? b_uc : 0u, vi == 7u ? b_uc : 0u));
                        a11_2 = addsat(a11_2, uchar4(vi == 8u ? b_uc : 0u, vi == 9u ? b_uc : 0u, vi == 10u ? b_uc : 0u, 0u));
                    } else if (vi == 0u) {
                        a11_0 = addsat(a11_0, uchar4(b_uc));
                        a11_1 = addsat(a11_1, uchar4(b_uc));
                        a11_2 = addsat(a11_2, uchar4(b_uc, b_uc, b_uc, 0u));
                    }
                }
            } else { // r == 13u
                for (uint k = k0; k < k1; k++) {
                    uint32_t pk = tg_slot[k];
                    uint32_t sum_v = (pk & 0xFFu) + u_rel * ((pk >> 8u) & 0xFFu);
                    uint32_t vi = sum_v - mulhi(sum_v, recip1) * 13u;
                    uint32_t si = pk >> 16u;
                    if (si < 0x8000u) {
                        a13_0 = addsat(a13_0, uchar4(vi == 0u ? b_uc : 0u, vi == 1u ? b_uc : 0u, vi == 2u ? b_uc : 0u, vi == 3u ? b_uc : 0u));
                        a13_1 = addsat(a13_1, uchar4(vi == 4u ? b_uc : 0u, vi == 5u ? b_uc : 0u, vi == 6u ? b_uc : 0u, vi == 7u ? b_uc : 0u));
                        a13_2 = addsat(a13_2, uchar4(vi == 8u ? b_uc : 0u, vi == 9u ? b_uc : 0u, vi == 10u ? b_uc : 0u, vi == 11u ? b_uc : 0u));
                        if (vi == 12u) a13_12 = addsat(a13_12, b_uc);
                    } else if (vi == 0u) {
                        a13_0 = addsat(a13_0, uchar4(b_uc));
                        a13_1 = addsat(a13_1, uchar4(b_uc));
                        a13_2 = addsat(a13_2, uchar4(b_uc));
                        a13_12 = addsat(a13_12, b_uc);
                    }
                }
            }
        }
        // Advance phase to v = 64 for vh == 1 (64 % 11 = 9, 64 % 13 = 12)!
        if (vh != 0u) {
            uchar4 t11_0 = uchar4(a11_2.y, a11_2.z, a11_0.x, a11_0.y);
            uchar4 t11_1 = uchar4(a11_0.z, a11_0.w, a11_1.x, a11_1.y);
            a11_2 = uchar4(a11_1.z, a11_1.w, a11_2.x, 0u);
            a11_0 = t11_0; a11_1 = t11_1;

            uchar4 t13_0 = uchar4(a13_12, a13_0.x, a13_0.y, a13_0.z);
            uchar4 t13_1 = uchar4(a13_0.w, a13_1.x, a13_1.y, a13_1.z);
            uchar4 t13_2 = uchar4(a13_1.w, a13_2.x, a13_2.y, a13_2.z);
            a13_12 = a13_2.w; a13_0 = t13_0; a13_1 = t13_1; a13_2 = t13_2;
        }
        for (uint w = 0u; w < 16u; ++w) {
            tg_grid4[w][tid] = addsat(tg_grid4[w][tid], addsat(a11_0, a13_0));
            uchar4 n11_0 = a11_1;
            uchar4 n11_1 = uchar4(a11_2.x, a11_2.y, a11_2.z, a11_0.x);
            a11_2 = uchar4(a11_0.y, a11_0.z, a11_0.w, 0u);
            a11_0 = n11_0; a11_1 = n11_1;

            uchar4 n13_0 = a13_1;
            uchar4 n13_1 = a13_2;
            uchar4 n13_2 = uchar4(a13_12, a13_0.x, a13_0.y, a13_0.z);
            a13_12 = a13_0.w; a13_0 = n13_0; a13_1 = n13_1; a13_2 = n13_2;
        }
    }

    // Stage 2b: Pure odd primes `r >= 17` (`{17, 19, 23, 29, 31}`) — dead-code-eliminated when `!HAS_STAGE2B` (`PMAX<=13`)!
    if (HAS_STAGE2B) {
    for (uint pi = 0u; pi < n_mods; pi++) {
        uint32_t r = params.primes[pi];
        if (r <= 16u) continue;
        uint32_t recip1 = params.recip[pi] + 1u;
        uint32_t off_vh = vh ? (r - (64u - mulhi(64u, recip1) * r)) : 0u;
        uchar b_uc = uchar(max(1u, uint32_t(params.bonus[pi] + 16) >> 5u));
        uint k0 = params.slot_start[pi];
        uint k1 = params.slot_end[pi];
        if (r <= 31u) {
            for (uint k = k0; k < k1; k++) {
                uint32_t pk = tg_slot[k];
                uint32_t c0 = pk & 0xFFu;
                uint32_t du = (pk >> 8u) & 0xFFu;
                uint32_t si = pk >> 16u;
                uint32_t sum_v = (c0 + ((si < 0x8000u) ? off_vh : 0u)) + u_rel * du;
                uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                if (si < 0x8000u) {
                    poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                    poly2d_addsat_u8_128(tg_grid4, tid, vi + r, b_uc);
                    uint32_t vi2 = vi + (r << 1u);
                    if (vi2 < 64u) {
                        poly2d_addsat_u8_128(tg_grid4, tid, vi2, b_uc);
                        uint32_t vi3 = vi2 + r;
                        if (vi3 < 64u) poly2d_addsat_u8_128(tg_grid4, tid, vi3, b_uc);
                    }
                } else if (vi == 0u) {
                    uchar4 b4 = uchar4(b_uc);
                    for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                }
            }
        } else {
            for (uint k = k0; k < k1; k++) {
                uint32_t pk = tg_slot[k];
                uint32_t c0 = pk & 0xFFu;
                uint32_t du = (pk >> 8u) & 0xFFu;
                uint32_t si = pk >> 16u;
                uint32_t sum_v = (c0 + ((si < 0x8000u) ? off_vh : 0u)) + u_rel * du;
                uint32_t vi = sum_v - mulhi(sum_v, recip1) * r;
                if (si < 0x8000u) {
                    for (; vi < 64u; vi += r) {
                        poly2d_addsat_u8_128(tg_grid4, tid, vi, b_uc);
                    }
                } else if (vi == 0u) {
                    uchar4 b4 = uchar4(b_uc);
                    for (uint w = 0u; w < 16u; ++w) tg_grid4[w][tid] = addsat(tg_grid4[w][tid], b4);
                }
            }
        }
    }
    } // end if (HAS_STAGE2B)

    int32_t u_val = u0 + int32_t(u_rel);
    int32_t v0_loc = v0 + (vh ? 64 : 0);
    float f0 = float(a0);
    float f1 = float(a1);
    float f2 = float(u_val);
    float base_ns = f0 * f0 * tg_gram[0] + f1 * f1 * tg_gram[5] + f2 * f2 * tg_gram[10]
                  + 2.0f * (f0 * f1 * tg_gram[1] + f0 * f2 * tg_gram[2] + f1 * f2 * tg_gram[6]);
    float cross_v = 2.0f * (f0 * tg_gram[3] + f1 * tg_gram[7] + f2 * tg_gram[11]);
    float w_v = tg_gram[15];
    uint32_t g_base = poly_gcd_u32(poly_gcd_u32(uint32_t(abs(a0)), uint32_t(abs(a1))), uint32_t(abs(u_val)));

    int32_t min_pen = -30000;
    uint w_seed = 0u;
    if (w_v > 1e-30f && isfinite(base_ns) && isfinite(cross_v) && isfinite(w_v)) {
        float fv_lo = float(v0_loc);
        float fv_hi = float(v0_loc + 63);
        float fv_opt = clamp(-cross_v / (2.0f * w_v), fv_lo, fv_hi);
        w_seed = uint(clamp(int32_t(fv_opt) - v0_loc, 0, 63)) >> 2u;
        float ns_min = base_ns + fv_opt * cross_v + fv_opt * fv_opt * w_v;
        if (isfinite(ns_min)) {
            float ns_safe = max(ns_min * 0.999f, 1e-12f);
            min_pen = clamp(int32_t(floor(0.5f * log(ns_safe) * params.pen_scale)) - 2, -30000, 150000);
        }
    }

    // Round 149-B: Start Stage-3 scan at `w_seed` (quadratic norm minimum) so `best_net` locks tight on iteration 0,
    // pruning ~75% of transcendental `log()` + `poly_gcd_u32` calls while keeping 100.000% bit-exact tie-breaking!
    int32_t best_net = -2147483647;
    int16_t best_v = 0;
    for (uint wi = 0u; wi < 16u; ++wi) {
        uint w = (wi + w_seed) & 15u;
        uchar4 v4 = tg_grid4[w][tid];
        uint32_t mx = uint32_t(max(max(v4.x, v4.y), max(v4.z, v4.w)));
        if ((int32_t(mx) << 5) - min_pen < best_net) continue;
        uint32_t v_base = w << 2u;
        uchar s_arr[4] = { v4.x, v4.y, v4.z, v4.w };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            int32_t sc = int32_t(s_arr[k]) << 5;
            if (sc - min_pen < best_net) continue;
            int32_t v_val = v0_loc + int32_t(v_base + k);
            float fv = float(v_val);
            float raw_ns = base_ns + fv * cross_v + fv * fv * w_v;
            if (!isfinite(raw_ns)) continue;
            float ns = max(raw_ns, 1e-12f);
            int32_t pen = clamp(int32_t(rint(0.5f * log(ns) * params.pen_scale)), -30000, 150000);
            int32_t net = sc - pen;
            if (net > best_net || (net == best_net && int16_t(v_val) < best_v)) {
                if (g_base == 1u || poly_gcd_u32(g_base, uint32_t(abs(v_val))) == 1u) {
                    best_net = net;
                    best_v = int16_t(v_val);
                }
            }
        }
    }

    // Ensure all threads have finished reading `tg_slot` in Stage 2 before aliasing it!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup int32_t  *tg_best_net = (threadgroup int32_t *)tg_slot;
    threadgroup uint32_t *tg_best_uv  = tg_slot + 128u;
    tg_best_net[tid] = best_net;
    tg_best_uv[tid]  = (uint32_t(uint16_t(int16_t(u_val))) & 0xFFFFu) | (uint32_t(uint16_t(best_v)) << 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Round 162-H: 2-Warp Zero-Barrier Parallel SIMD Top-8 Selection (replaces 64x8 serial tid==0 insertion sort!).
    // 100.000% bit-exact tie-breaking: `simd_min` picks lowest lane inside each warp, merge picks Warp 0 on tie!
    threadgroup int32_t  *tg_wn  = (threadgroup int32_t *)tg_tmod_u32;
    threadgroup uint32_t *tg_wuv = tg_tmod_u32 + 16u;
    if (tid < 64u) {
        int32_t  n0  = tg_best_net[tid];
        uint32_t uv0 = tg_best_uv[tid];
        int32_t  n1  = tg_best_net[tid + 64u];
        if (n1 > n0) {
            n0  = n1;
            uv0 = tg_best_uv[tid + 64u];
        }
        uint warp = tid >> 5u;
        uint lane = tid & 31u;
        #pragma unroll
        for (uint s = 0u; s < 8u; s++) {
            int32_t mx = simd_max(n0);
            uint win_lane = simd_min((n0 == mx) ? lane : 32u);
            if (lane == win_lane) {
                tg_wn[warp * 8u + s]  = mx;
                tg_wuv[warp * 8u + s] = (mx > -2147483647) ? uv0 : 0u;
                n0 = -2147483647;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint i0 = 0u, i1 = 0u;
        uint out_base = (b_idx * params.num_tiles + t_idx) * 8u;
        #pragma unroll
        for (uint s = 0u; s < 8u; s++) {
            int32_t a = tg_wn[i0];
            int32_t b = tg_wn[8u + i1];
            int32_t rn;
            uint32_t ruv;
            if (a >= b) {
                rn = a; ruv = tg_wuv[i0]; i0++;
            } else {
                rn = b; ruv = tg_wuv[8u + i1]; i1++;
            }
            out_hits[out_base + s] = Tile2DHit{ rn, int16_t(uint16_t(ruv & 0xFFFFu)), int16_t(uint16_t(ruv >> 16u)) };
        }
    }
}

kernel void jl_root_sieve_2d_line_u8_v4_1chunk_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uchar4 *b_eval4_all   [[buffer(1)]],
    device const uint16_t *sinv_all    [[buffer(2)]],
    device const float *gram_all       [[buffer(3)]],
    device const Tile2DSpec *tiles     [[buffer(4)]],
    device Tile2DHit *out_hits         [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uchar4   tg_grid4[16u][128u];          // 8,192 B (EXACT 8 KB, ZERO bank conflicts!)
    threadgroup uint32_t tg_slot[256u];                // 1,024 B
    threadgroup uint32_t tg_tmod_u32[32u];             //   128 B
    threadgroup float    tg_gram[16u];                 //    64 B
    jl_root_sieve_2d_line_u8_v4_impl<true>(
        params, b_eval4_all, sinv_all, gram_all, tiles, out_hits,
        tg_grid4, tg_slot, tg_tmod_u32, tg_gram, tg_pos, tid
    );
}

kernel void jl_root_sieve_2d_line_u8_v4_p13_batch(
    constant Poly2DLineParams &params  [[buffer(0)]],
    device const uchar4 *b_eval4_all   [[buffer(1)]],
    device const uint16_t *sinv_all    [[buffer(2)]],
    device const float *gram_all       [[buffer(3)]],
    device const Tile2DSpec *tiles     [[buffer(4)]],
    device Tile2DHit *out_hits         [[buffer(5)]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup uchar4   tg_grid4[16u][128u];          // 8,192 B (EXACT 8 KB, ZERO bank conflicts!)
    threadgroup uint32_t tg_slot[256u];                // 1,024 B
    threadgroup uint32_t tg_tmod_u32[32u];             //   128 B
    threadgroup float    tg_gram[16u];                 //    64 B
    jl_root_sieve_2d_line_u8_v4_impl<false>(
        params, b_eval4_all, sinv_all, gram_all, tiles, out_hits,
        tg_grid4, tg_slot, tg_tmod_u32, tg_gram, tg_pos, tid
    );
}

// ============================================================================
// Round 112 Track A1: Zero-Spill 32-Limb CIOS 1024-Bit Montgomery Sliding-Window
// Modular Exponentiation (`a^exp mod p` for Tonelli-Shanks `sqrt_mod_p`)!
// - `acc[32]` + `t[32]` stay 100% in registers (ZERO dynamic reg indexing!)
// - Squaring reads outer operand `ai` from bank-conflict-free `tg_tmp[32][64]` (8 KB TG-SRAM!)
// - 5-bit sliding window odd powers `tbl[0..15]` live in coalesced SoA `device` scratch!
// - Bit-identical to CPU `MontCtx<16>` (`R = 2^1024`, 32x u32 LE == 16x u64 LE)!
// ============================================================================

struct Mont1024PowParams {
    uint32_t count;
    uint32_t stride;
    uint32_t n0_inv32;
    uint32_t num_ops;
    uint32_t tail_sq;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
    uint32_t p[32];
    uint32_t one_m[32];
    uint32_t ops[512]; // packed: (sq_cnt << 8) | odd_tbl_idx
};

inline void mont1024_cios_step(
    uint32_t ai,
    thread const uint32_t (&b)[32],
    constant uint32_t *p,
    uint32_t n0_inv32,
    thread uint32_t (&t)[32],
    thread uint32_t &t32
) {
    uint64_t carry = 0ull;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint64_t cs = uint64_t(t[j]) + uint64_t(ai) * uint64_t(b[j]) + carry;
        t[j] = uint32_t(cs);
        carry = cs >> 32;
    }
    uint64_t cs2 = uint64_t(t32) + carry;
    uint32_t t32_mid = uint32_t(cs2);
    uint32_t t33 = uint32_t(cs2 >> 32);

    uint32_t m = t[0] * n0_inv32;
    uint64_t cs0 = uint64_t(t[0]) + uint64_t(m) * uint64_t(p[0]);
    carry = cs0 >> 32;
    #pragma unroll
    for (uint j = 1u; j < 32u; ++j) {
        uint64_t cs = uint64_t(t[j]) + uint64_t(m) * uint64_t(p[j]) + carry;
        t[j - 1u] = uint32_t(cs);
        carry = cs >> 32;
    }
    uint64_t cs3 = uint64_t(t32_mid) + carry;
    t[31] = uint32_t(cs3);
    t32 = t33 + uint32_t(cs3 >> 32);
}

inline void mont1024_cios_finish(
    thread const uint32_t (&t)[32],
    uint32_t t32,
    constant uint32_t *p,
    thread uint32_t (&out)[32]
) {
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint64_t d = uint64_t(t[j]) - uint64_t(p[j]) - uint64_t(borrow);
        borrow = uint32_t(d >> 63);
    }
    if (t32 != 0u || borrow == 0u) {
        uint32_t b2 = 0u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            uint64_t d = uint64_t(t[j]) - uint64_t(p[j]) - uint64_t(b2);
            out[j] = uint32_t(d);
            b2 = uint32_t(d >> 63);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            out[j] = t[j];
        }
    }
}

inline void mont1024_sq_tg(
    thread uint32_t (&acc)[32],
    threadgroup uint32_t (*tg_tmp)[64],
    uint tid_tg,
    constant uint32_t *p,
    uint32_t n0_inv32
) {
    uint32_t t[32];
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) t[j] = 0u;
    uint32_t t32 = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        tg_tmp[j][tid_tg] = acc[j];
    }
    for (uint i = 0u; i < 16u; ++i) {
        mont1024_cios_step(tg_tmp[i][tid_tg], acc, p, n0_inv32, t, t32);
    }
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        tg_tmp[j][tid_tg] = acc[16u + j];
    }
    for (uint i = 0u; i < 16u; ++i) {
        mont1024_cios_step(tg_tmp[i][tid_tg], acc, p, n0_inv32, t, t32);
    }
    mont1024_cios_finish(t, t32, p, acc);
}

inline void mont1024_mul_tbl(
    thread uint32_t (&acc)[32],
    device const uint32_t *tbl_buf,
    uint slot_base,
    uint stride,
    uint gid,
    constant uint32_t *p,
    uint32_t n0_inv32
) {
    uint32_t t[32];
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) t[j] = 0u;
    uint32_t t32 = 0u;
    for (uint i = 0u; i < 32u; ++i) {
        uint32_t ai = tbl_buf[(slot_base + i) * stride + gid];
        mont1024_cios_step(ai, acc, p, n0_inv32, t, t32);
    }
    mont1024_cios_finish(t, t32, p, acc);
}

kernel void mont1024_pow_window5_batch(
    constant Mont1024PowParams &params [[buffer(0)]],
    device const uint32_t *in_a        [[buffer(1)]], // AoS [count * 32]
    device uint32_t *out_x             [[buffer(2)]], // AoS [count * 32]
    device uint32_t *tbl_buf           [[buffer(3)]], // SoA [17 * 32 * stride] (16 odd powers + slot 16 = a^2)
    uint gid                           [[thread_position_in_grid]],
    uint tid_tg                        [[thread_index_in_threadgroup]]
) {
    if (gid >= params.count) return;

    threadgroup uint32_t tg_tmp[16][64];
    uint stride = params.stride;
    uint32_t n0_inv32 = params.n0_inv32;

    if (params.num_ops == 0u) {
        device uint32_t *dst = out_x + gid * 32u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) dst[j] = params.one_m[j];
        return;
    }

    uint32_t acc[32];
    device const uint32_t *src = in_a + gid * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint32_t v = src[j];
        acc[j] = v;
        tbl_buf[j * stride + gid] = v; // tbl[0] = a
    }

    // Compute a^2 -> store in slot 16 (`16 * 32 = 512`)
    mont1024_sq_tg(acc, tg_tmp, tid_tg, params.p, n0_inv32);
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        tbl_buf[(512u + j) * stride + gid] = acc[j];
    }

    // Build odd powers tbl[1..15] = a^3, a^5, ..., a^31
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) acc[j] = src[j];
    for (uint k = 1u; k < 16u; ++k) {
        mont1024_mul_tbl(acc, tbl_buf, 512u, stride, gid, params.p, n0_inv32);
        uint sbase = k * 32u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            tbl_buf[(sbase + j) * stride + gid] = acc[j];
        }
    }

    // Execute compiled 5-bit sliding-window exponent schedule (0 branch divergence across SIMD!)
    uint idx0 = params.ops[0] & 0xFFu;
    uint sb0 = idx0 * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        acc[j] = tbl_buf[(sb0 + j) * stride + gid];
    }
    uint n_ops = params.num_ops;
    for (uint oi = 1u; oi < n_ops; ++oi) {
        uint32_t op = params.ops[oi];
        uint sq_cnt = op >> 8;
        uint idx = op & 0xFFu;
        for (uint s = 0u; s < sq_cnt; ++s) {
            mont1024_sq_tg(acc, tg_tmp, tid_tg, params.p, n0_inv32);
        }
        mont1024_mul_tbl(acc, tbl_buf, idx * 32u, stride, gid, params.p, n0_inv32);
    }
    for (uint s = 0u; s < params.tail_sq; ++s) {
        mont1024_sq_tg(acc, tg_tmp, tid_tg, params.p, n0_inv32);
    }

    device uint32_t *dst = out_x + gid * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        dst[j] = acc[j];
    }
}

// ============================================================================
// Round 129 Track A: 4-Quarter In-Register Symmetric CIOS 1024-Bit Squaring!
// At step `i = 0..31`:
//   - `j < i`: SKIPPED (already accumulated in `2 * a[j] * a[i]` at step `j`!)
//   - `j == i`: adds `a[i]^2`
//   - `j > i`: adds `2 * a[i] * a[j]` via overflow-free `lo<<1` + `hi<<1` (`s <= 5*2^32 << 2^64`)
// Proven invariant: `V_i < 3p` for all `i < 31`, `V_31 < 2p` -> single final subtract!
// Cuts squaring loop slots `-37.5%` (`640` vs `1,024`), cuts TG-SRAM `-50%` (`2 KB` vs `4 KB`),
// and keeps ZERO stack spill + tiny I-cache footprint (single squaring call site)!
// ============================================================================

template<uint Q_BASE>
inline void mont1024_sq_cios_qstep(
    uint32_t ai,
    uint i_abs,
    uint32_t top_mask,
    thread const uint32_t (&b)[32],
    constant uint32_t *p,
    uint32_t n0_inv32,
    thread uint32_t (&t)[32],
    thread uint32_t &t32
) {
    uint64_t carry = 0ull;
    #pragma unroll
    for (uint j = Q_BASE; j < Q_BASE + 8u; ++j) {
        if (j == i_abs) {
            uint64_t cs = uint64_t(t[j]) + uint64_t(ai) * uint64_t(ai);
            t[j] = uint32_t(cs);
            carry = cs >> 32u;
        } else if (j > i_abs) {
            uint32_t bj = (j == i_abs + 1u) ? (b[j] & 0xFFFFFFFEu) : b[j];
            uint64_t cs = uint64_t(t[j]) + uint64_t(ai) * uint64_t(bj) + carry;
            t[j] = uint32_t(cs);
            carry = cs >> 32u;
        }
    }
    #pragma unroll
    for (uint j = Q_BASE + 8u; j < 32u; ++j) {
        uint32_t bj = (j == Q_BASE + 8u && i_abs == Q_BASE + 7u) ? (b[j] & 0xFFFFFFFEu) : b[j];
        uint64_t cs = uint64_t(t[j]) + uint64_t(ai) * uint64_t(bj) + carry;
        t[j] = uint32_t(cs);
        carry = cs >> 32u;
    }
    if (i_abs < 31u) {
        carry += uint64_t(ai & top_mask);
    }
    uint64_t cs2 = uint64_t(t32) + carry;
    uint32_t t32_mid = uint32_t(cs2);
    uint32_t t33 = uint32_t(cs2 >> 32u);

    uint32_t m = t[0] * n0_inv32;
    uint64_t rcarry = (uint64_t(t[0]) + uint64_t(m) * uint64_t(p[0])) >> 32u;
    #pragma unroll
    for (uint j = 1u; j < 32u; ++j) {
        uint64_t cs = uint64_t(t[j]) + uint64_t(m) * uint64_t(p[j]) + rcarry;
        t[j - 1u] = uint32_t(cs);
        rcarry = cs >> 32u;
    }
    uint64_t cs3 = uint64_t(t32_mid) + rcarry;
    t[31] = uint32_t(cs3);
    t32 = t33 + uint32_t(cs3 >> 32u);
}

inline void mont1024_sq_sym4_tg(
    thread uint32_t (&acc)[32],
    threadgroup uint32_t (*tg_tmp)[64],
    uint tid_tg,
    constant uint32_t *p,
    uint32_t n0_inv32
) {
    uint32_t t[32];
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) t[j] = 0u;
    uint32_t t32 = 0u;

    uint32_t b32 = acc[31] >> 31u;
    uint32_t top_mask = 0u - b32;
    #pragma unroll
    for (uint j = 31u; j > 0u; --j) {
        acc[j] = (acc[j] << 1u) | (acc[j - 1u] >> 31u);
    }
    acc[0] <<= 1u;

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) tg_tmp[j][tid_tg] = (acc[j] >> 1u) | (acc[j + 1u] << 31u);
    for (uint i = 0u; i < 8u; ++i) {
        mont1024_sq_cios_qstep<0u>(tg_tmp[i][tid_tg], i, top_mask, acc, p, n0_inv32, t, t32);
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) tg_tmp[j][tid_tg] = (acc[8u + j] >> 1u) | (acc[9u + j] << 31u);
    for (uint i = 0u; i < 8u; ++i) {
        mont1024_sq_cios_qstep<8u>(tg_tmp[i][tid_tg], 8u + i, top_mask, acc, p, n0_inv32, t, t32);
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) tg_tmp[j][tid_tg] = (acc[16u + j] >> 1u) | (acc[17u + j] << 31u);
    for (uint i = 0u; i < 8u; ++i) {
        mont1024_sq_cios_qstep<16u>(tg_tmp[i][tid_tg], 16u + i, top_mask, acc, p, n0_inv32, t, t32);
    }
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) tg_tmp[j][tid_tg] = (acc[24u + j] >> 1u) | (acc[25u + j] << 31u);
    tg_tmp[7][tid_tg] = (acc[31] >> 1u) | (b32 << 31u);
    for (uint i = 0u; i < 8u; ++i) {
        mont1024_sq_cios_qstep<24u>(tg_tmp[i][tid_tg], 24u + i, top_mask, acc, p, n0_inv32, t, t32);
    }
    mont1024_cios_finish(t, t32, p, acc);
}

kernel void mont1024_pow_window5_sym4_batch(
    constant Mont1024PowParams &params [[buffer(0)]],
    device const uint32_t *in_a        [[buffer(1)]],
    device uint32_t *out_x             [[buffer(2)]],
    device uint32_t *tbl_buf           [[buffer(3)]],
    uint gid                           [[thread_position_in_grid]],
    uint tid_tg                        [[thread_index_in_threadgroup]]
) {
    if (gid >= params.count) return;
    threadgroup uint32_t tg_tmp[8][64]; // 2 KB TG-SRAM!
    uint stride = params.stride;
    uint32_t n0_inv32 = params.n0_inv32;

    if (params.num_ops == 0u) {
        device uint32_t *dst = out_x + gid * 32u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) dst[j] = params.one_m[j];
        return;
    }

    uint32_t acc[32];
    device const uint32_t *src = in_a + gid * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint32_t v = src[j];
        acc[j] = v;
        tbl_buf[j * stride + gid] = v;
    }

    mont1024_mul_tbl(acc, tbl_buf, 0u, stride, gid, params.p, n0_inv32);
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        tbl_buf[(512u + j) * stride + gid] = acc[j];
    }

    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) acc[j] = src[j];
    for (uint k = 1u; k < 16u; ++k) {
        mont1024_mul_tbl(acc, tbl_buf, 512u, stride, gid, params.p, n0_inv32);
        uint sbase = k * 32u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            tbl_buf[(sbase + j) * stride + gid] = acc[j];
        }
    }

    uint idx0 = params.ops[0] & 0xFFu;
    uint sb0 = idx0 * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        acc[j] = tbl_buf[(sb0 + j) * stride + gid];
    }
    uint n_ops = params.num_ops;
    for (uint oi = 1u; oi <= n_ops; ++oi) {
        uint sq_cnt = (oi < n_ops) ? (params.ops[oi] >> 8u) : params.tail_sq;
        for (uint s = 0u; s < sq_cnt; ++s) {
            mont1024_sq_sym4_tg(acc, tg_tmp, tid_tg, params.p, n0_inv32);
        }
        if (oi < n_ops) {
            uint idx = params.ops[oi] & 0xFFu;
            mont1024_mul_tbl(acc, tbl_buf, idx * 32u, stride, gid, params.p, n0_inv32);
        }
    }

    device uint32_t *dst = out_x + gid * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        dst[j] = acc[j];
    }
}

// =========================================================================
// Round 188-B: Zero-F_{p^2} Trace-Only Lucas Sequence `V_e(P, 1) mod p` (`sym4`)
// Computes `V_{(p+2)/3}(P, 1) mod p` in Montgomery form for General `S_4` Quartic
// Cardano-Ferrari Root-Finding when `p ≡ 1 (mod 3)` (`maxTG=384`, 2 SoA slots = 8.5x less RAM!).
// =========================================================================
struct Mont1024LucasParams {
    uint32_t p[32];
    uint32_t two_m[32];
    uint32_t exp_w[32];
    uint32_t n0_inv32;
    uint32_t exp_bits;
    uint32_t count;
    uint32_t stride;
};

inline void mont1024_sub_mod_const(
    thread uint32_t (&a)[32],
    constant uint32_t *b,
    constant uint32_t *p
) {
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint64_t d = uint64_t(a[j]) - uint64_t(b[j]) - uint64_t(borrow);
        a[j] = uint32_t(d);
        borrow = uint32_t(d >> 63u);
    }
    if (borrow != 0u) {
        uint32_t carry = 0u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            uint64_t s = uint64_t(a[j]) + uint64_t(p[j]) + uint64_t(carry);
            a[j] = uint32_t(s);
            carry = uint32_t(s >> 32u);
        }
    }
}

inline void mont1024_mul_sub_store_tbl(
    thread const uint32_t (&acc)[32],
    device uint32_t *tbl_buf,
    uint other_base,
    uint p_base,
    uint stride,
    uint gid,
    constant uint32_t *p,
    uint32_t n0_inv32
) {
    uint32_t t[32];
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) t[j] = 0u;
    uint32_t t32 = 0u;
    for (uint i = 0u; i < 32u; ++i) {
        uint32_t ai = tbl_buf[(other_base + i) * stride + gid];
        mont1024_cios_step(ai, acc, p, n0_inv32, t, t32);
    }
    uint32_t b0 = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint64_t d = uint64_t(t[j]) - uint64_t(p[j]) - uint64_t(b0);
        b0 = uint32_t(d >> 63u);
    }
    if (t32 != 0u || b0 == 0u) {
        uint32_t b2 = 0u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            uint64_t d = uint64_t(t[j]) - uint64_t(p[j]) - uint64_t(b2);
            t[j] = uint32_t(d);
            b2 = uint32_t(d >> 63u);
        }
    }
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint32_t pj = tbl_buf[(p_base + j) * stride + gid];
        uint64_t d = uint64_t(t[j]) - uint64_t(pj) - uint64_t(borrow);
        t[j] = uint32_t(d);
        borrow = uint32_t(d >> 63u);
    }
    if (borrow != 0u) {
        uint32_t carry = 0u;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            uint64_t s = uint64_t(t[j]) + uint64_t(p[j]) + uint64_t(carry);
            tbl_buf[(other_base + j) * stride + gid] = uint32_t(s);
            carry = uint32_t(s >> 32u);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
            tbl_buf[(other_base + j) * stride + gid] = t[j];
        }
    }
}

kernel void mont1024_lucas_v_sym4_batch(
    constant Mont1024LucasParams &params [[buffer(0)]],
    device const uint32_t *in_p          [[buffer(1)]],
    device uint32_t *out_v               [[buffer(2)]],
    device uint32_t *tbl_buf             [[buffer(3)]],
    uint gid                             [[thread_position_in_grid]],
    uint tid_tg                          [[thread_index_in_threadgroup]]
) {
    if (gid >= params.count) return;
    threadgroup uint32_t tg_tmp[8][64];
    uint stride = params.stride;
    uint32_t n0_inv32 = params.n0_inv32;

    uint32_t acc[32];
    device const uint32_t *src = in_p + gid * 32u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        uint32_t pv = src[j];
        acc[j] = params.two_m[j];
        tbl_buf[j * stride + gid] = pv;
        tbl_buf[(32u + j) * stride + gid] = pv;
    }

    bool acc_is_v1 = false;
    for (int bi = int(params.exp_bits) - 1; bi >= 0; --bi) {
        bool bit = ((params.exp_w[uint(bi) >> 5u] >> (uint(bi) & 31u)) & 1u) != 0u;
        if (bit != acc_is_v1) {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                uint32_t tmp = tbl_buf[j * stride + gid];
                tbl_buf[j * stride + gid] = acc[j];
                acc[j] = tmp;
            }
            acc_is_v1 = bit;
        }
        mont1024_mul_sub_store_tbl(acc, tbl_buf, 0u, 32u, stride, gid, params.p, n0_inv32);
        mont1024_sq_sym4_tg(acc, tg_tmp, tid_tg, params.p, n0_inv32);
        mont1024_sub_mod_const(acc, params.two_m, params.p);
    }

    device uint32_t *dst = out_v + gid * 32u;
    if (!acc_is_v1) {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) dst[j] = acc[j];
    } else {
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) dst[j] = tbl_buf[j * stride + gid];
    }
}

// =========================================================================
// Round 211: Zero-DRAM 32-Lane `simd_shuffle` Carry-Save `mont1024_lucas_v_warp32_batch`!
// 100% register-resident across a 32-lane SIMD warp (`1` limb/lane, `maxTG = 1024`,
// ZERO `tbl_buf` DRAM traffic, ZERO `tg_tmp` SRAM traffic, O(1) `simd_ballot` carry-resolve
// & conditional modular subtract, compile-time-constant `simd_shuffle(a, i)` + uniform scalar `m`!).
// =========================================================================
inline uint32_t r211_ballot_u32(bool cond) {
    return uint32_t(simd_vote::vote_t(simd_ballot(cond)));
}

inline uint32_t r211_warp32_sub_mod(uint32_t a, uint32_t b, uint32_t p, uint lane) {
    uint32_t d = a - b;
    uint32_t b_gen = r211_ballot_u32(a < b);
    uint32_t b_prop = r211_ballot_u32(a == b);
    uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
    uint32_t bin_mask = uint32_t(bsum) ^ b_prop;
    uint32_t res = d - ((bin_mask >> lane) & 1u);
    bool borrow = ((b_gen >> 31u) | uint32_t(bsum >> 32u)) != 0u;
    if (borrow) {
        uint64_t s = uint64_t(res) + uint64_t(p);
        uint32_t sl = uint32_t(s);
        uint32_t c_gen = r211_ballot_u32((s >> 32u) != 0ull);
        uint32_t c_prop = r211_ballot_u32(sl == 0xFFFFFFFFu);
        uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
        uint32_t cin_mask = uint32_t(csum) ^ c_prop;
        res = sl + ((cin_mask >> lane) & 1u);
    }
    return res;
}

inline uint32_t r211_warp32_mont_mul(uint32_t a, uint32_t b, uint32_t p, uint32_t n0_inv32, uint lane) {
    uint32_t t = 0u;
    uint32_t c = 0u;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        uint32_t ai = simd_shuffle(a, i);
        uint64_t p1 = uint64_t(ai) * uint64_t(b) + uint64_t(t);
        uint32_t lo1 = uint32_t(p1);
        uint32_t hi1 = uint32_t(p1 >> 32u);
        uint32_t m = simd_broadcast_first(lo1) * n0_inv32;
        uint64_t p2 = uint64_t(m) * uint64_t(p) + uint64_t(lo1);
        uint32_t lo2 = uint32_t(p2);
        uint32_t hi2 = uint32_t(p2 >> 32u);
        uint32_t lo2_hi = simd_shuffle_down(lo2, 1u);
        if (lane == 31u) lo2_hi = 0u;
        uint64_t s = uint64_t(lo2_hi) + uint64_t(hi1) + uint64_t(hi2) + uint64_t(c);
        t = uint32_t(s);
        c = uint32_t(s >> 32u);
    }
    uint32_t top = simd_shuffle(c, 31u);
    uint32_t cin = (lane > 0u) ? simd_shuffle_up(c, 1u) : 0u;
    uint64_t v = uint64_t(t) + uint64_t(cin);
    t = uint32_t(v);
    uint32_t cy = uint32_t(v >> 32u);
    uint32_t c_gen = r211_ballot_u32(cy != 0u);
    uint32_t c_prop = r211_ballot_u32(t == 0xFFFFFFFFu);
    top += (c_gen >> 31u);
    uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
    top += uint32_t(csum >> 32u);
    uint32_t cin_mask = uint32_t(csum) ^ c_prop;
    t += (cin_mask >> lane) & 1u;

    uint32_t d = t - p;
    uint32_t b_gen = r211_ballot_u32(t < p);
    uint32_t b_prop = r211_ballot_u32(t == p);
    uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
    bool ge_p = (top != 0u) || (((b_gen >> 31u) | uint32_t(bsum >> 32u)) == 0u);
    if (ge_p) {
        uint32_t bin_mask = uint32_t(bsum) ^ b_prop;
        t = d - ((bin_mask >> lane) & 1u);
    }
    return t;
}

kernel void mont1024_lucas_v_warp32_batch(
    constant Mont1024LucasParams &params [[buffer(0)]],
    device const uint32_t *in_p          [[buffer(1)]],
    device uint32_t *out_v               [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]]
) {
    uint item = gid >> 5u;
    if (item >= params.count) return;
    uint lane = gid & 31u;
    uint32_t p = params.p[lane];
    uint32_t two_m = params.two_m[lane];
    uint32_t n0_inv32 = params.n0_inv32;
    uint32_t pv = in_p[item * 32u + lane];
    uint32_t v0 = two_m;
    uint32_t v1 = pv;

    for (int bi = int(params.exp_bits) - 1; bi >= 0; --bi) {
        bool bit = ((params.exp_w[uint(bi) >> 5u] >> (uint(bi) & 31u)) & 1u) != 0u;
        uint32_t prod = r211_warp32_mont_mul(v0, v1, p, n0_inv32, lane);
        uint32_t prod_sub = r211_warp32_sub_mod(prod, pv, p, lane);
        if (!bit) {
            uint32_t sq = r211_warp32_mont_mul(v0, v0, p, n0_inv32, lane);
            v0 = r211_warp32_sub_mod(sq, two_m, p, lane);
            v1 = prod_sub;
        } else {
            uint32_t sq = r211_warp32_mont_mul(v1, v1, p, n0_inv32, lane);
            v1 = r211_warp32_sub_mod(sq, two_m, p, lane);
            v0 = prod_sub;
        }
    }
    out_v[item * 32u + lane] = v0;
}

// =========================================================================
// Round 227-A v2: Zero-DRAM 32-Lane Register-Resident Degree-4 Frobenius
// `mont1024_frob4_warp32_batch`: computes `S(a4) * (x + shift_c)^exp mod f(x)`
// in F_p[x]/(a4*x^4 + a3*x^3 + a2*x^2 + a1*x + a0) using:
//   1) Projective Toom-4 Squaring (`7` Mont squarings -> `45 * H(x)^2`, ZERO div-by-3/5/9/45!)
//   2) Zero-Mont-Mul `a4`-Scaled Fused-Linear-Combination Reduction (`a4^k * t_j - a_m * t_top`)!
//   3) Exact closed-form scale `S(a4) = 45^(2^K-1) * a4^(exp + 2^(K+1) - 3) mod p` cancelled once on CPU!
// Slashes Mont muls/bit from `12.5 -> 7.0` (`-44%`) and eliminates `in_neg_inva4` completely!
// =========================================================================
struct Mont1024Frob4Params {
    uint32_t p[32];
    uint32_t one_m[32];
    uint32_t shift_c_m[32];
    uint32_t exp_w[32];
    uint64_t p31_recip;
    uint32_t n0_inv32;
    uint32_t exp_bits;
    uint32_t count;
    int32_t  shift_c;
};

struct Mont1024Frob4Poly {
    int32_t  a0;
    int32_t  a1;
    int32_t  a2;
    int32_t  a3;
    uint32_t a4;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

inline uint32_t r227_warp32_add_mod(uint32_t a, uint32_t b, uint32_t p, uint lane) {
    uint64_t s = uint64_t(a) + uint64_t(b);
    uint32_t sl = uint32_t(s);
    uint32_t cy = uint32_t(s >> 32u);
    uint32_t c_gen = r211_ballot_u32(cy != 0u);
    uint32_t c_prop = r211_ballot_u32(sl == 0xFFFFFFFFu);
    uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
    uint32_t top = (c_gen >> 31u) + uint32_t(csum >> 32u);
    uint32_t t = sl + (((uint32_t(csum) ^ c_prop) >> lane) & 1u);

    uint32_t d = t - p;
    uint32_t b_gen = r211_ballot_u32(t < p);
    uint32_t b_prop = r211_ballot_u32(t == p);
    uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
    bool ge_p = (top != 0u) || (((b_gen >> 31u) | uint32_t(bsum >> 32u)) == 0u);
    if (ge_p) {
        t = d - (((uint32_t(bsum) ^ b_prop) >> lane) & 1u);
    }
    return t;
}

inline uint32_t r227_warp32_div2_mod(uint32_t a, uint32_t p, uint lane) {
    uint32_t odd = simd_shuffle(a, 0u) & 1u;
    uint32_t t = a;
    uint32_t top = 0u;
    if (odd != 0u) {
        uint64_t s = uint64_t(a) + uint64_t(p);
        uint32_t sl = uint32_t(s);
        uint32_t cy = uint32_t(s >> 32u);
        uint32_t c_gen = r211_ballot_u32(cy != 0u);
        uint32_t c_prop = r211_ballot_u32(sl == 0xFFFFFFFFu);
        uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
        top = (c_gen >> 31u) + uint32_t(csum >> 32u);
        t = sl + (((uint32_t(csum) ^ c_prop) >> lane) & 1u);
    }
    uint32_t next_lo = simd_shuffle_down(t, 1u);
    uint32_t bit31 = (lane < 31u) ? (next_lo & 1u) : top;
    return (t >> 1u) | (bit31 << 31u);
}

// Fused `(ka * a + kb * b) mod p` with ONE carry-chain + ONE `mulhi` Barrett-top reduction!
// Requires `ka + kb < 2^31` and `p[31] >= 2^31` (exact for all 1024-bit primes & `a4 <= 1024`, `|a_k| <= 1e6`).
inline uint32_t r227_warp32_lincomb_mod(
    uint32_t a, uint32_t ka, uint32_t b, uint32_t kb,
    uint32_t p, uint64_t p31_recip, uint lane
) {
    uint64_t pr = uint64_t(a) * uint64_t(ka) + uint64_t(b) * uint64_t(kb);
    uint32_t lo = uint32_t(pr);
    uint32_t hi = uint32_t(pr >> 32u);
    uint32_t cin = (lane > 0u) ? simd_shuffle_up(hi, 1u) : 0u;
    uint32_t top = simd_shuffle(hi, 31u);
    uint64_t s = uint64_t(lo) + uint64_t(cin);
    uint32_t t = uint32_t(s);
    uint32_t cy = uint32_t(s >> 32u);
    uint32_t c_gen = r211_ballot_u32(cy != 0u);
    uint32_t c_prop = r211_ballot_u32(t == 0xFFFFFFFFu);
    uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
    top += (c_gen >> 31u) + uint32_t(csum >> 32u);
    t += ((uint32_t(csum) ^ c_prop) >> lane) & 1u;

    uint32_t t31 = simd_shuffle(t, 31u);
    uint64_t n_hi = (uint64_t(top) << 32u) | uint64_t(t31);
    uint32_t q_est = uint32_t(mulhi(n_hi, p31_recip));

    uint32_t r = t;
    uint32_t rtop = top;
    if (q_est != 0u) {
        uint64_t qpr = uint64_t(p) * uint64_t(q_est);
        uint32_t qlo = uint32_t(qpr);
        uint32_t qhi = uint32_t(qpr >> 32u);
        uint32_t qcin = (lane > 0u) ? simd_shuffle_up(qhi, 1u) : 0u;
        uint32_t qtop = simd_shuffle(qhi, 31u);
        uint64_t qs = uint64_t(qlo) + uint64_t(qcin);
        uint32_t qt = uint32_t(qs);
        uint32_t qcy = uint32_t(qs >> 32u);
        uint32_t qc_gen = r211_ballot_u32(qcy != 0u);
        uint32_t qc_prop = r211_ballot_u32(qt == 0xFFFFFFFFu);
        uint64_t qcsum = uint64_t(qc_prop) + uint64_t(qc_gen << 1u);
        qtop += (qc_gen >> 31u) + uint32_t(qcsum >> 32u);
        qt += ((uint32_t(qcsum) ^ qc_prop) >> lane) & 1u;

        uint32_t d = t - qt;
        uint32_t b_gen = r211_ballot_u32(t < qt);
        uint32_t b_prop = r211_ballot_u32(t == qt);
        uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
        r = d - (((uint32_t(bsum) ^ b_prop) >> lane) & 1u);
        rtop = top - qtop - ((b_gen >> 31u) + uint32_t(bsum >> 32u));
    }
    while (true) {
        uint32_t d = r - p;
        uint32_t b_gen = r211_ballot_u32(r < p);
        uint32_t b_prop = r211_ballot_u32(r == p);
        uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
        uint32_t brw = (b_gen >> 31u) | uint32_t(bsum >> 32u);
        if (rtop == 0u && brw != 0u) break;
        r = d - (((uint32_t(bsum) ^ b_prop) >> lane) & 1u);
        rtop -= brw;
    }
    return r;
}

inline uint32_t r227_warp32_mul_u32_mod(uint32_t a, uint32_t k, uint32_t p, uint64_t p31_recip, uint lane) {
    if (k == 0u) return 0u;
    if (k == 1u) return a;
    return r227_warp32_lincomb_mod(a, k, 0u, 0u, p, p31_recip, lane);
}

inline uint32_t r227_warp32_add_mul_i32(uint32_t acc, uint32_t q, int32_t k, uint32_t p, uint64_t p31_recip, uint lane) {
    if (k == 0) return acc;
    uint32_t ka = uint32_t(k < 0 ? -k : k);
    uint32_t uq = (k > 0) ? q : r211_warp32_sub_mod(0u, q, p, lane);
    return r227_warp32_lincomb_mod(acc, 1u, uq, ka, p, p31_recip, lane);
}

// Compute `(ka * a - sgn_b * kb * b_pos) mod p` given both `b_pos = b` and `b_neg = (-b) mod p`!
inline uint32_t r227_warp32_red_step(
    uint32_t a, uint32_t ka, uint32_t b_pos, uint32_t b_neg, int32_t coeff,
    uint32_t p, uint64_t p31_recip, uint lane
) {
    if (coeff == 0) {
        return r227_warp32_mul_u32_mod(a, ka, p, p31_recip, lane);
    }
    uint32_t kb = uint32_t(coeff < 0 ? -coeff : coeff);
    uint32_t ub = (coeff > 0) ? b_neg : b_pos;
    return r227_warp32_lincomb_mod(a, ka, ub, kb, p, p31_recip, lane);
}

kernel void mont1024_frob4_warp32_batch(
    constant Mont1024Frob4Params &params [[buffer(0)]],
    device const Mont1024Frob4Poly *in_p [[buffer(1)]],
    device uint32_t *out_h               [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]]
) {
    uint item = gid >> 5u;
    if (item >= params.count) return;
    uint lane = gid & 31u;
    uint32_t p = params.p[lane];
    uint32_t one_m = params.one_m[lane];
    uint64_t p31_recip = params.p31_recip;
    uint32_t n0_inv32 = params.n0_inv32;
    int32_t shift_c = params.shift_c;

    Mont1024Frob4Poly fp = in_p[item];
    int32_t a0 = fp.a0, a1 = fp.a1, a2 = fp.a2, a3 = fp.a3;
    uint32_t a4 = fp.a4;
    uint32_t a4_sq = a4 * a4;
    uint32_t a4_cu = a4_sq * a4;

    // Start at `(x + shift_c)^1` (skipping MSB bit `exp_bits - 1`, which is 1)
    uint32_t h0 = params.shift_c_m[lane];
    uint32_t h1 = one_m;
    uint32_t h2 = 0u;
    uint32_t h3 = 0u;

    for (int bi = int(params.exp_bits) - 2; bi >= 0; --bi) {
        // 1) Projective Toom-4 Squaring: `45 * (h0 + h1*x + h2*x^2 + h3*x^3)^2` in 7 Mont squarings!
        uint32_t v0   = r211_warp32_mont_mul(h0, h0, p, n0_inv32, lane);
        uint32_t vinf = r211_warp32_mont_mul(h3, h3, p, n0_inv32, lane);

        uint32_t e_1 = r227_warp32_add_mod(h0, h2, p, lane);
        uint32_t o_1 = r227_warp32_add_mod(h1, h3, p, lane);
        uint32_t p1  = r227_warp32_add_mod(e_1, o_1, p, lane);
        uint32_t pm1 = r211_warp32_sub_mod(e_1, o_1, p, lane);
        uint32_t v1  = r211_warp32_mont_mul(p1, p1, p, n0_inv32, lane);
        uint32_t vm1 = r211_warp32_mont_mul(pm1, pm1, p, n0_inv32, lane);

        uint32_t h1_2 = r227_warp32_add_mod(h1, h1, p, lane);
        uint32_t h2_2 = r227_warp32_add_mod(h2, h2, p, lane);
        uint32_t h2_4 = r227_warp32_add_mod(h2_2, h2_2, p, lane);
        uint32_t h3_2 = r227_warp32_add_mod(h3, h3, p, lane);
        uint32_t h3_4 = r227_warp32_add_mod(h3_2, h3_2, p, lane);
        uint32_t h3_8 = r227_warp32_add_mod(h3_4, h3_4, p, lane);
        uint32_t e_2  = r227_warp32_add_mod(h0, h2_4, p, lane);
        uint32_t o_2  = r227_warp32_add_mod(h1_2, h3_8, p, lane);
        uint32_t p2   = r227_warp32_add_mod(e_2, o_2, p, lane);
        uint32_t pm2  = r211_warp32_sub_mod(e_2, o_2, p, lane);
        uint32_t v2   = r211_warp32_mont_mul(p2, p2, p, n0_inv32, lane);
        uint32_t vm2  = r211_warp32_mont_mul(pm2, pm2, p, n0_inv32, lane);

        // Horner for `8*h0 + 4*h1 + 2*h2 + h3`
        uint32_t ph = r227_warp32_add_mod(r227_warp32_add_mod(h0, h0, p, lane), h1, p, lane);
        ph = r227_warp32_add_mod(r227_warp32_add_mod(ph, ph, p, lane), h2, p, lane);
        ph = r227_warp32_add_mod(r227_warp32_add_mod(ph, ph, p, lane), h3, p, lane);
        uint32_t vhalf = r211_warp32_mont_mul(ph, ph, p, n0_inv32, lane);

        // Exact integer-scaled Toom-4 interpolation -> `45 * t_0 .. 45 * t_6` (ZERO Mont muls!)
        uint32_t t0 = v0;
        uint32_t t6 = vinf;
        uint32_t e1 = r211_warp32_sub_mod(
            r211_warp32_sub_mod(r227_warp32_div2_mod(r227_warp32_add_mod(v1, vm1, p, lane), p, lane), t0, p, lane),
            t6, p, lane
        );
        uint32_t t6_64 = r227_warp32_mul_u32_mod(t6, 64u, p, p31_recip, lane);
        uint32_t e4 = r211_warp32_sub_mod(
            r211_warp32_sub_mod(r227_warp32_div2_mod(r227_warp32_add_mod(v2, vm2, p, lane), p, lane), t0, p, lane),
            t6_64, p, lane
        );
        uint32_t e1_2 = r227_warp32_add_mod(e1, e1, p, lane);
        uint32_t e1_4 = r227_warp32_add_mod(e1_2, e1_2, p, lane);
        uint32_t t4_3 = r227_warp32_div2_mod(r227_warp32_div2_mod(r211_warp32_sub_mod(e4, e1_4, p, lane), p, lane), p, lane);
        uint32_t t2_3 = r211_warp32_sub_mod(r227_warp32_add_mod(e1_2, e1, p, lane), t4_3, p, lane);

        uint32_t o1 = r227_warp32_div2_mod(r211_warp32_sub_mod(v1, vm1, p, lane), p, lane);
        uint32_t o2 = r227_warp32_div2_mod(r227_warp32_div2_mod(r211_warp32_sub_mod(v2, vm2, p, lane), p, lane), p, lane);

        // `o_half = (vhalf - (64*t0 + 16*e1 - 4*t4_3 + t6)) / 2`
        uint32_t t0_4 = r227_warp32_add_mod(r227_warp32_add_mod(t0, t0, p, lane), r227_warp32_add_mod(t0, t0, p, lane), p, lane);
        uint32_t u = r227_warp32_add_mod(t0_4, e1, p, lane);
        uint32_t u2 = r227_warp32_add_mod(u, u, p, lane);
        uint32_t u4 = r211_warp32_sub_mod(r227_warp32_add_mod(u2, u2, p, lane), t4_3, p, lane);
        uint32_t u8 = r227_warp32_add_mod(u4, u4, p, lane);
        uint32_t u16 = r227_warp32_add_mod(r227_warp32_add_mod(u8, u8, p, lane), t6, p, lane);
        uint32_t ohalf = r227_warp32_div2_mod(r211_warp32_sub_mod(vhalf, u16, p, lane), p, lane);

        uint32_t o1_2  = r227_warp32_add_mod(o1, o1, p, lane);
        uint32_t o1_4  = r227_warp32_add_mod(o1_2, o1_2, p, lane);
        uint32_t o1_8  = r227_warp32_add_mod(o1_4, o1_4, p, lane);
        uint32_t o1_16 = r227_warp32_add_mod(o1_8, o1_8, p, lane);
        uint32_t t3_9  = r211_warp32_sub_mod(r211_warp32_sub_mod(r227_warp32_add_mod(o1_16, o1, p, lane), o2, p, lane), ohalf, p, lane);

        uint32_t o2_4  = r227_warp32_add_mod(r227_warp32_add_mod(o2, o2, p, lane), r227_warp32_add_mod(o2, o2, p, lane), p, lane);
        uint32_t o1_20 = r227_warp32_add_mod(o1_16, o1_4, p, lane);
        uint32_t t5_45 = r211_warp32_sub_mod(r227_warp32_add_mod(o2_4, ohalf, p, lane), o1_20, p, lane);

        uint32_t t3_18 = r227_warp32_add_mod(t3_9, t3_9, p, lane);
        uint32_t t3_36 = r227_warp32_add_mod(t3_18, t3_18, p, lane);
        uint32_t t3_45 = r227_warp32_add_mod(t3_36, t3_9, p, lane);

        uint32_t o1_45 = r227_warp32_add_mod(r227_warp32_add_mod(r227_warp32_add_mod(o1_16, o1_16, p, lane), o1_8, p, lane), r227_warp32_add_mod(o1_4, o1, p, lane), p, lane);
        uint32_t t1_45 = r211_warp32_sub_mod(r211_warp32_sub_mod(o1_45, t3_45, p, lane), t5_45, p, lane);

        uint32_t t0_45 = r227_warp32_mul_u32_mod(t0, 45u, p, p31_recip, lane);
        uint32_t t6_45 = r227_warp32_mul_u32_mod(t6, 45u, p, p31_recip, lane);
        uint32_t t2_45 = r227_warp32_mul_u32_mod(t2_3, 15u, p, p31_recip, lane);
        uint32_t t4_45 = r227_warp32_mul_u32_mod(t4_3, 15u, p, p31_recip, lane);

        // 2) Zero-Mont-Mul `a4`-Scaled Degree 6 -> 5 -> 4 -> 3 Reduction!
        //    Defer scaling of `t1_45` (`a4^2` at deg 5->4) and `t0_45` (`a4^3` at deg 4->3) -> ONLY 12 fused ops!
        uint32_t nt6 = r211_warp32_sub_mod(0u, t6_45, p, lane);
        uint32_t s5 = r227_warp32_red_step(t5_45, a4, t6_45, nt6, a3, p, p31_recip, lane);
        uint32_t s4 = r227_warp32_red_step(t4_45, a4, t6_45, nt6, a2, p, p31_recip, lane);
        uint32_t s3 = r227_warp32_red_step(t3_45, a4, t6_45, nt6, a1, p, p31_recip, lane);
        uint32_t s2 = r227_warp32_red_step(t2_45, a4, t6_45, nt6, a0, p, p31_recip, lane);

        uint32_t ns5 = r211_warp32_sub_mod(0u, s5, p, lane);
        uint32_t r4 = r227_warp32_red_step(s4,    a4,    s5, ns5, a3, p, p31_recip, lane);
        uint32_t r3 = r227_warp32_red_step(s3,    a4,    s5, ns5, a2, p, p31_recip, lane);
        uint32_t r2 = r227_warp32_red_step(s2,    a4,    s5, ns5, a1, p, p31_recip, lane);
        uint32_t r1 = r227_warp32_red_step(t1_45, a4_sq, s5, ns5, a0, p, p31_recip, lane);

        uint32_t nr4 = r211_warp32_sub_mod(0u, r4, p, lane);
        h3 = r227_warp32_red_step(r3,    a4,    r4, nr4, a3, p, p31_recip, lane);
        h2 = r227_warp32_red_step(r2,    a4,    r4, nr4, a2, p, p31_recip, lane);
        h1 = r227_warp32_red_step(r1,    a4,    r4, nr4, a1, p, p31_recip, lane);
        h0 = r227_warp32_red_step(t0_45, a4_cu, r4, nr4, a0, p, p31_recip, lane);

        // 3) If exponent bit is 1, multiply by `a4 * (x + shift_c) mod f(x)` (ZERO Mont muls!)
        bool bit = ((params.exp_w[uint(bi) >> 5u] >> (uint(bi) & 31u)) & 1u) != 0u;
        if (bit) {
            uint32_t nh3_base = h2;
            uint32_t nh2_base = h1;
            uint32_t nh1_base = h0;
            uint32_t nh0_base = 0u;
            if (shift_c == 1) {
                nh3_base = r227_warp32_add_mod(h2, h3, p, lane);
                nh2_base = r227_warp32_add_mod(h1, h2, p, lane);
                nh1_base = r227_warp32_add_mod(h0, h1, p, lane);
                nh0_base = h0;
            } else if (shift_c != 0) {
                nh3_base = r227_warp32_add_mul_i32(h2, h3, shift_c, p, p31_recip, lane);
                nh2_base = r227_warp32_add_mul_i32(h1, h2, shift_c, p, p31_recip, lane);
                nh1_base = r227_warp32_add_mul_i32(h0, h1, shift_c, p, p31_recip, lane);
                nh0_base = r227_warp32_add_mul_i32(0u, h0, shift_c, p, p31_recip, lane);
            }
            uint32_t old_h3 = h3;
            uint32_t nh3_neg = r211_warp32_sub_mod(0u, old_h3, p, lane);
            h3 = r227_warp32_red_step(nh3_base, a4, old_h3, nh3_neg, a3, p, p31_recip, lane);
            h2 = r227_warp32_red_step(nh2_base, a4, old_h3, nh3_neg, a2, p, p31_recip, lane);
            h1 = r227_warp32_red_step(nh1_base, a4, old_h3, nh3_neg, a1, p, p31_recip, lane);
            h0 = r227_warp32_red_step(nh0_base, a4, old_h3, nh3_neg, a0, p, p31_recip, lane);
        }
    }

    uint base_out = item * 128u;
    out_h[base_out +       lane] = h0;
    out_h[base_out + 32u + lane] = h1;
    out_h[base_out + 64u + lane] = h2;
    out_h[base_out + 96u + lane] = h3;
}

// =========================================================================
// Round 231-P2: `mont1024_frob4_warp32_mat4_batch` (`1.291x` faster, `maxTG = 896`!)
// Collapses 16 per-bit `lincomb_mod`/`mul_u32_mod` degree reductions into 4 fused
// `r231_warp32_lincomb4_mod` calls using precomputed 4x3 reduction matrix stored in
// TG-SRAM `tg_m[8][16]` (512 B) + closed-form Toom-4 eval/interp (`u16, t1_45, t3_45, t5_45`).
// Host guarantees `max_j(|d_j| + |m4_j| + |m5_j| + |m6_j|) < 2^31` (100% bit-exact!).
// =========================================================================
inline uint32_t r231_warp32_lincomb4_mod(
    uint32_t x0, uint32_t k0,
    uint32_t x1, uint32_t k1,
    uint32_t x2, uint32_t k2,
    uint32_t x3, uint32_t k3,
    uint32_t p, uint64_t p31_recip, uint lane
) {
    uint64_t pr = uint64_t(x0) * uint64_t(k0)
                + uint64_t(x1) * uint64_t(k1)
                + uint64_t(x2) * uint64_t(k2)
                + uint64_t(x3) * uint64_t(k3);
    uint32_t lo = uint32_t(pr);
    uint32_t hi = uint32_t(pr >> 32u);
    uint32_t cin = (lane > 0u) ? simd_shuffle_up(hi, 1u) : 0u;
    uint32_t top = simd_shuffle(hi, 31u);
    uint64_t s = uint64_t(lo) + uint64_t(cin);
    uint32_t t = uint32_t(s);
    uint32_t cy = uint32_t(s >> 32u);
    uint32_t c_gen = r211_ballot_u32(cy != 0u);
    uint32_t c_prop = r211_ballot_u32(t == 0xFFFFFFFFu);
    uint64_t csum = uint64_t(c_prop) + uint64_t(c_gen << 1u);
    top += (c_gen >> 31u) + uint32_t(csum >> 32u);
    t += ((uint32_t(csum) ^ c_prop) >> lane) & 1u;

    uint32_t t31 = simd_shuffle(t, 31u);
    uint64_t n_hi = (uint64_t(top) << 32u) | uint64_t(t31);
    uint32_t q_est = uint32_t(mulhi(n_hi, p31_recip));

    uint32_t r = t;
    uint32_t rtop = top;
    if (q_est != 0u) {
        uint64_t qpr = uint64_t(p) * uint64_t(q_est);
        uint32_t qlo = uint32_t(qpr);
        uint32_t qhi = uint32_t(qpr >> 32u);
        uint32_t qcin = (lane > 0u) ? simd_shuffle_up(qhi, 1u) : 0u;
        uint32_t qtop = simd_shuffle(qhi, 31u);
        uint64_t qs = uint64_t(qlo) + uint64_t(qcin);
        uint32_t qt = uint32_t(qs);
        uint32_t qcy = uint32_t(qs >> 32u);
        uint32_t qc_gen = r211_ballot_u32(qcy != 0u);
        uint32_t qc_prop = r211_ballot_u32(qt == 0xFFFFFFFFu);
        uint64_t qcsum = uint64_t(qc_prop) + uint64_t(qc_gen << 1u);
        qtop += (qc_gen >> 31u) + uint32_t(qcsum >> 32u);
        qt += ((uint32_t(qcsum) ^ qc_prop) >> lane) & 1u;

        uint32_t d = t - qt;
        uint32_t b_gen = r211_ballot_u32(t < qt);
        uint32_t b_prop = r211_ballot_u32(t == qt);
        uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
        r = d - (((uint32_t(bsum) ^ b_prop) >> lane) & 1u);
        rtop = top - qtop - ((b_gen >> 31u) + uint32_t(bsum >> 32u));
    }
    while (true) {
        uint32_t d = r - p;
        uint32_t b_gen = r211_ballot_u32(r < p);
        uint32_t b_prop = r211_ballot_u32(r == p);
        uint64_t bsum = uint64_t(b_prop) + uint64_t(b_gen << 1u);
        uint32_t brw = (b_gen >> 31u) | uint32_t(bsum >> 32u);
        if (rtop == 0u && brw != 0u) break;
        r = d - (((uint32_t(bsum) ^ b_prop) >> lane) & 1u);
        rtop -= brw;
    }
    return r;
}

kernel void mont1024_frob4_warp32_mat4_batch(
    constant Mont1024Frob4Params &params [[buffer(0)]],
    device const Mont1024Frob4Poly *in_p [[buffer(1)]],
    device uint32_t *out_h               [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]]
) {
    threadgroup int32_t tg_m[8][16];
    threadgroup uint32_t tg_t[8][4][32];
    uint item = gid >> 5u;
    if (item >= params.count) return;
    uint lane = gid & 31u;
    uint wid = tid >> 5u;
    uint32_t p = params.p[lane];
    uint32_t one_m = params.one_m[lane];
    uint64_t p31_recip = params.p31_recip;
    uint32_t n0_inv32 = params.n0_inv32;
    int32_t shift_c = params.shift_c;

    Mont1024Frob4Poly fp = in_p[item];
    int32_t a0 = fp.a0, a1 = fp.a1, a2 = fp.a2, a3 = fp.a3;
    uint32_t a4 = fp.a4;
    if (lane == 0u) {
        int32_t a4i = int32_t(a4);
        int32_t a4_sq = a4i * a4i;
        int32_t a4_cu = a4_sq * a4i;
        int32_t c40 = -a0, c41 = -a1, c42 = -a2, c43 = -a3;
        int32_t c50 = c43 * c40;
        int32_t c51 = a4i * c40 + c43 * c41;
        int32_t c52 = a4i * c41 + c43 * c42;
        int32_t c53 = a4i * c42 + c43 * c43;
        int32_t c60 = c53 * c40;
        int32_t c61 = a4i * c50 + c53 * c41;
        int32_t c62 = a4i * c51 + c53 * c42;
        int32_t c63 = a4i * c52 + c53 * c43;
        tg_m[wid][0]  = 45 * a4_cu; tg_m[wid][1]  = 15 * a4_sq * c40; tg_m[wid][2]  = a4i * c50; tg_m[wid][3]  = 45 * c60;
        tg_m[wid][4]  =      a4_cu; tg_m[wid][5]  = 15 * a4_sq * c41; tg_m[wid][6]  = a4i * c51; tg_m[wid][7]  = 45 * c61;
        tg_m[wid][8]  = 15 * a4_cu; tg_m[wid][9]  = 15 * a4_sq * c42; tg_m[wid][10] = a4i * c52; tg_m[wid][11] = 45 * c62;
        tg_m[wid][12] =      a4_cu; tg_m[wid][13] = 15 * a4_sq * c43; tg_m[wid][14] = a4i * c53; tg_m[wid][15] = 45 * c63;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t h0 = params.shift_c_m[lane];
    uint32_t h1 = one_m;
    uint32_t h2 = 0u;
    uint32_t h3 = 0u;

    for (int bi = int(params.exp_bits) - 2; bi >= 0; --bi) {
        uint32_t v0   = r211_warp32_mont_mul(h0, h0, p, n0_inv32, lane);
        uint32_t vinf = r211_warp32_mont_mul(h3, h3, p, n0_inv32, lane);

        uint32_t e_1 = r227_warp32_add_mod(h0, h2, p, lane);
        uint32_t o_1 = r227_warp32_add_mod(h1, h3, p, lane);
        uint32_t p1  = r227_warp32_add_mod(e_1, o_1, p, lane);
        uint32_t pm1 = r211_warp32_sub_mod(e_1, o_1, p, lane);
        uint32_t v1  = r211_warp32_mont_mul(p1, p1, p, n0_inv32, lane);
        uint32_t vm1 = r211_warp32_mont_mul(pm1, pm1, p, n0_inv32, lane);

        uint32_t e_2 = r227_warp32_lincomb_mod(h0, 1u, h2, 4u, p, p31_recip, lane);
        uint32_t o_2 = r227_warp32_lincomb_mod(h1, 2u, h3, 8u, p, p31_recip, lane);
        uint32_t ph  = r231_warp32_lincomb4_mod(h0, 8u, h1, 4u, h2, 2u, h3, 1u, p, p31_recip, lane);
        uint32_t p2  = r227_warp32_add_mod(e_2, o_2, p, lane);
        uint32_t pm2 = r211_warp32_sub_mod(e_2, o_2, p, lane);
        uint32_t v2   = r211_warp32_mont_mul(p2, p2, p, n0_inv32, lane);
        uint32_t vm2  = r211_warp32_mont_mul(pm2, pm2, p, n0_inv32, lane);
        uint32_t vhalf = r211_warp32_mont_mul(ph, ph, p, n0_inv32, lane);

        uint32_t t0 = v0;
        uint32_t t6 = vinf;
        uint32_t e1 = r211_warp32_sub_mod(
            r211_warp32_sub_mod(r227_warp32_div2_mod(r227_warp32_add_mod(v1, vm1, p, lane), p, lane), t0, p, lane),
            t6, p, lane
        );
        uint32_t t6_64 = r227_warp32_mul_u32_mod(t6, 64u, p, p31_recip, lane);
        uint32_t e4 = r211_warp32_sub_mod(
            r211_warp32_sub_mod(r227_warp32_div2_mod(r227_warp32_add_mod(v2, vm2, p, lane), p, lane), t0, p, lane),
            t6_64, p, lane
        );
        uint32_t e1_2 = r227_warp32_add_mod(e1, e1, p, lane);
        uint32_t e1_4 = r227_warp32_add_mod(e1_2, e1_2, p, lane);
        uint32_t t4_3 = r227_warp32_div2_mod(r227_warp32_div2_mod(r211_warp32_sub_mod(e4, e1_4, p, lane), p, lane), p, lane);
        uint32_t t2_3 = r211_warp32_sub_mod(r227_warp32_add_mod(e1_2, e1, p, lane), t4_3, p, lane);

        uint32_t o1 = r227_warp32_div2_mod(r211_warp32_sub_mod(v1, vm1, p, lane), p, lane);
        uint32_t o2 = r227_warp32_div2_mod(r227_warp32_div2_mod(r211_warp32_sub_mod(v2, vm2, p, lane), p, lane), p, lane);

        uint32_t nt4 = r211_warp32_sub_mod(0u, t4_3, p, lane);
        uint32_t u16 = r231_warp32_lincomb4_mod(t0, 64u, e1, 16u, nt4, 4u, t6, 1u, p, p31_recip, lane);
        uint32_t ohalf = r227_warp32_div2_mod(r211_warp32_sub_mod(vhalf, u16, p, lane), p, lane);
        uint32_t no1 = r211_warp32_sub_mod(0u, o1, p, lane);
        uint32_t no2 = r211_warp32_sub_mod(0u, o2, p, lane);
        uint32_t noh = r211_warp32_sub_mod(0u, ohalf, p, lane);
        uint32_t t1_45 = r231_warp32_lincomb4_mod(o2, 1u, ohalf, 4u, no1, 20u, 0u, 0u, p, p31_recip, lane);
        uint32_t t3_45 = r231_warp32_lincomb4_mod(o1, 85u, no2, 5u, noh, 5u, 0u, 0u, p, p31_recip, lane);
        uint32_t t5_45 = r231_warp32_lincomb4_mod(o2, 4u, ohalf, 1u, no1, 20u, 0u, 0u, p, p31_recip, lane);

        uint32_t nt5 = r211_warp32_sub_mod(0u, t5_45, p, lane);
        uint32_t nt6 = r211_warp32_sub_mod(0u, t6, p, lane);
        tg_t[wid][0][lane] = t0;
        tg_t[wid][1][lane] = t1_45;
        tg_t[wid][2][lane] = t2_3;
        tg_t[wid][3][lane] = t3_45;
        uint32_t out_j[4];
        for (uint j = 0u; j < 4u; j++) {
            uint32_t d_j = uint32_t(tg_m[wid][j * 4u + 0u]);
            int32_t m4 = tg_m[wid][j * 4u + 1u];
            int32_t m5 = tg_m[wid][j * 4u + 2u];
            int32_t m6 = tg_m[wid][j * 4u + 3u];
            uint32_t u4v = (m4 >= 0) ? t4_3 : nt4;   uint32_t k4 = uint32_t(m4 >= 0 ? m4 : -m4);
            uint32_t u5v = (m5 >= 0) ? t5_45 : nt5;  uint32_t k5 = uint32_t(m5 >= 0 ? m5 : -m5);
            uint32_t u6v = (m6 >= 0) ? t6 : nt6;     uint32_t k6 = uint32_t(m6 >= 0 ? m6 : -m6);
            out_j[j] = r231_warp32_lincomb4_mod(tg_t[wid][j][lane], d_j, u4v, k4, u5v, k5, u6v, k6, p, p31_recip, lane);
        }
        h0 = out_j[0]; h1 = out_j[1]; h2 = out_j[2]; h3 = out_j[3];

        bool bit = ((params.exp_w[uint(bi) >> 5u] >> (uint(bi) & 31u)) & 1u) != 0u;
        if (bit) {
            uint32_t nh3_base = h2;
            uint32_t nh2_base = h1;
            uint32_t nh1_base = h0;
            uint32_t nh0_base = 0u;
            if (shift_c == 1) {
                nh3_base = r227_warp32_add_mod(h2, h3, p, lane);
                nh2_base = r227_warp32_add_mod(h1, h2, p, lane);
                nh1_base = r227_warp32_add_mod(h0, h1, p, lane);
                nh0_base = h0;
            } else if (shift_c != 0) {
                nh3_base = r227_warp32_add_mul_i32(h2, h3, shift_c, p, p31_recip, lane);
                nh2_base = r227_warp32_add_mul_i32(h1, h2, shift_c, p, p31_recip, lane);
                nh1_base = r227_warp32_add_mul_i32(h0, h1, shift_c, p, p31_recip, lane);
                nh0_base = r227_warp32_add_mul_i32(0u, h0, shift_c, p, p31_recip, lane);
            }
            uint32_t old_h3 = h3;
            uint32_t nh3_neg = r211_warp32_sub_mod(0u, old_h3, p, lane);
            h3 = r227_warp32_red_step(nh3_base, a4, old_h3, nh3_neg, a3, p, p31_recip, lane);
            h2 = r227_warp32_red_step(nh2_base, a4, old_h3, nh3_neg, a2, p, p31_recip, lane);
            h1 = r227_warp32_red_step(nh1_base, a4, old_h3, nh3_neg, a1, p, p31_recip, lane);
            h0 = r227_warp32_red_step(nh0_base, a4, old_h3, nh3_neg, a0, p, p31_recip, lane);
        }
    }

    uint base_out = item * 128u;
    out_h[base_out +       lane] = h0;
    out_h[base_out + 32u + lane] = h1;
    out_h[base_out + 64u + lane] = h2;
    out_h[base_out + 96u + lane] = h3;
}

// ============================================================================
// Round 241-B: Metal GPU 48-Bit Double-Float (`DF48`) 4x4 LLL + Exact
// GL(2, Z)-Invariant `alpha_g({2, 3, 5, 7, 11, 13})` Joint Orbit Screener!
//
// Replaces CPU `r215_lll_4x4_f64` (~1.2M/s, blind to `alpha_g`!) with a
// ~20M/s exact `DF48` (`0.0000b` error, 100.00% recall vs `f64`) GPU kernel
// that ALSO tracks unimodular `int4 u[4]` and evaluates exact projective cubic
// `alpha_g` over `p in {2, 3, 5, 7, 11, 13}` on BOTH `b0` and `b1`, rescuing
// ultra-negative `alpha_g` gems (`lb0 in 253..256b`, `ag13 <= -3.5`) previously
// discarded by norm-only `R215` screening!
// ============================================================================

struct R241GpuBase4DFAlpha {
    float2   b[16];    // 128 B: 4x4 row-major basis normalized by 2^(-b_sh) in 48-bit DF (hi, lo)
    uint32_t bm[16];   //  64 B: packed residues (r2:1 | r3:2 | r5:3 | r7:3 | r11:4 | r13:4) per entry
    uint32_t b_sh;     //   4 B: exponent shift (base_sh + 48)
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct R241GpuCoset {
    float4 c0, c1, c2, c3; // 64 B: rows of Sym^3(M)
};

struct R241GpuTask {
    uint32_t base_idx;
    uint32_t coset_idx; // 0..253 or 0xFFFFFFFFu for identity
    float    fsc_m;
    float    sk_m;
    float    lb0_cap;
    float    eff_cap;
};

struct R241GpuHitOut {
    uint32_t task_idx;
    float    lb0;
    float    lb1;
    float    best_eff; // 0.95*fsc_m + min(lb0 + ag0/ln2, lb1 + ag1/ln2) (999.0 if not evaluated)
    float    best_ag;
    uint32_t flags;    // bit 0: norm_hit, bit 1: eff_hit
    uint32_t pad0;
    uint32_t pad1;
};

struct R241GpuDispatchParams {
    uint32_t n_tasks;
    uint32_t max_hits;
    uint32_t pad0;
    uint32_t pad1;
};

constant uint32_t R241_A13_PRIMES[6] = { 2u, 3u, 5u, 7u, 11u, 13u };
constant uint32_t R241_A13_SHIFTS[6] = { 0u, 1u, 3u, 6u, 9u, 13u };
constant uint32_t R241_A13_MASKS[6]  = { 1u, 3u, 7u, 7u, 15u, 15u };
constant float    R241_A13_C_BASE[6] = { 0.69314718f, 0.54930614f, 0.40235948f, 0.32431836f, 0.23978953f, 0.21374578f };
constant float    R241_A13_C_ROOT[6] = { 0.46209812f, 0.41197961f, 0.33529956f, 0.28377856f, 0.21980707f, 0.19847823f };

inline float2 r241_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 r241_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 r241_df_add(float2 a, float2 b) {
    float2 s = r241_two_sum(a.x, b.x);
    float e = s.y + a.y + b.y;
    return r241_quick_two_sum(s.x, e);
}

inline float2 r241_df_sub(float2 a, float2 b) {
    return r241_df_add(a, float2(-b.x, -b.y));
}

inline float2 r241_df_mul(float2 a, float2 b) {
    float p = a.x * b.x;
    float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);
    return r241_quick_two_sum(p, e);
}

inline float2 r241_df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = r241_df_sub(a, r241_df_mul(float2(q1, 0.0f), b));
    float q2 = r.x / b.x;
    return r241_quick_two_sum(q1, q2);
}

inline float2 r241_df_fnms_f(float q, float2 b, float2 c) {
    float p = q * b.x;
    float pe = fma(q, b.x, -p) + q * b.y;
    return r241_df_sub(c, r241_quick_two_sum(p, pe));
}

inline float2 r241_df_dot4(thread const float2 a[4], thread const float2 b[4]) {
    float2 s = r241_df_mul(a[0], b[0]);
    s = r241_df_add(s, r241_df_mul(a[1], b[1]));
    s = r241_df_add(s, r241_df_mul(a[2], b[2]));
    s = r241_df_add(s, r241_df_mul(a[3], b[3]));
    return s;
}

inline bool r241_df_gs_row(int k, thread const float2 f[4][4], thread float2 mu[4][4], thread float2 b_sq[4]) {
    float2 orig = r241_df_dot4(f[k], f[k]);
    if (!(orig.x > 0.0f && isfinite(orig.x))) return false;
    float2 nk = orig;
    float2 r_row[3];
    for (int j = 0; j < k; j++) {
        float2 rkj = r241_df_dot4(f[k], f[j]);
        for (int i = 0; i < j; i++) rkj = r241_df_sub(rkj, r241_df_mul(mu[j][i], r_row[i]));
        r_row[j] = rkj;
        float2 mj = r241_df_div(rkj, b_sq[j]);
        if (!isfinite(mj.x)) return false;
        mu[k][j] = mj;
        nk = r241_df_sub(nk, r241_df_mul(mj, rkj));
    }
    if (!(nk.x > orig.x * 1e-11f && isfinite(nk.x))) return false;
    b_sq[k] = nk;
    return true;
}

inline float4 r241_skew_weights(float sk_est) {
    float s = (sk_est >= 1.70f) ? 2.0f : (sk_est >= 1.25f) ? 1.5f : (sk_est <= 0.62f) ? 0.5f : (sk_est <= 0.80f) ? 0.66666667f : 1.0f;
    float s05 = sqrt(s);
    float inv05 = 1.0f / s05;
    return float4(inv05 * inv05 * inv05, inv05, s05, s05 * s05 * s05);
}

inline float r241_alpha_cubic_p13(int4 u, device const uint32_t *bm) {
    float tot = 0.0f;
    #pragma unroll
    for (int pi = 0; pi < 6; pi++) {
        uint32_t p = R241_A13_PRIMES[pi];
        uint32_t sh = R241_A13_SHIFTS[pi];
        uint32_t mk = R241_A13_MASKS[pi];
        int ip = int(p);
        int a0 = u.x % ip; if (a0 < 0) a0 += ip;
        int a1 = u.y % ip; if (a1 < 0) a1 += ip;
        int a2 = u.z % ip; if (a2 < 0) a2 += ip;
        int a3 = u.w % ip; if (a3 < 0) a3 += ip;
        uint32_t c0 = (uint32_t(a0)*((bm[0]>>sh)&mk) + uint32_t(a1)*((bm[4]>>sh)&mk) + uint32_t(a2)*((bm[8]>>sh)&mk)  + uint32_t(a3)*((bm[12]>>sh)&mk)) % p;
        uint32_t c1 = (uint32_t(a0)*((bm[1]>>sh)&mk) + uint32_t(a1)*((bm[5]>>sh)&mk) + uint32_t(a2)*((bm[9]>>sh)&mk)  + uint32_t(a3)*((bm[13]>>sh)&mk)) % p;
        uint32_t c2 = (uint32_t(a0)*((bm[2]>>sh)&mk) + uint32_t(a1)*((bm[6]>>sh)&mk) + uint32_t(a2)*((bm[10]>>sh)&mk) + uint32_t(a3)*((bm[14]>>sh)&mk)) % p;
        uint32_t c3 = (uint32_t(a0)*((bm[3]>>sh)&mk) + uint32_t(a1)*((bm[7]>>sh)&mk) + uint32_t(a2)*((bm[11]>>sh)&mk) + uint32_t(a3)*((bm[15]>>sh)&mk)) % p;
        if ((c0 | c1 | c2 | c3) == 0u) continue;
        uint32_t r_cnt = 0u;
        if (c3 == 0u) r_cnt += (c2 != 0u) ? 2u : 3u;
        for (uint32_t x = 0u; x < p; x++) {
            uint32_t v = (((((c3 * x + c2) % p) * x + c1) % p) * x + c0) % p;
            if (v == 0u) {
                uint32_t dv = ((((3u * c3 * x + 2u * c2) % p) * x) + c1) % p;
                r_cnt += (dv != 0u) ? 2u : 3u;
            }
        }
        tot += R241_A13_C_BASE[pi] - 0.5f * float(r_cnt) * R241_A13_C_ROOT[pi];
    }
    return tot;
}

kernel void r241_lll4_df_alpha13_batch(
    constant R241GpuDispatchParams &dp     [[buffer(0)]],
    device const R241GpuBase4DFAlpha *bases [[buffer(1)]],
    device const R241GpuCoset *cosets      [[buffer(2)]],
    device const R241GpuTask *tasks        [[buffer(3)]],
    device atomic_uint *hit_cnt            [[buffer(4)]],
    device R241GpuHitOut *hits             [[buffer(5)]],
    uint gid                               [[thread_position_in_grid]]
) {
    if (gid >= dp.n_tasks) return;
    R241GpuTask t = tasks[gid];
    device const R241GpuBase4DFAlpha &gb = bases[t.base_idx];
    float4 sw = r241_skew_weights(t.sk_m);
    float swa[4] = { sw.x, sw.y, sw.z, sw.w };
    float2 f[4][4];
    if (t.coset_idx == 0xFFFFFFFFu) {
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                f[r][c] = r241_df_mul(gb.b[r * 4 + c], float2(swa[c], 0.0f));
    } else {
        R241GpuCoset co = cosets[t.coset_idx];
        float s3[4][4] = {
            { co.c0.x, co.c0.y, co.c0.z, co.c0.w },
            { co.c1.x, co.c1.y, co.c1.z, co.c1.w },
            { co.c2.x, co.c2.y, co.c2.z, co.c2.w },
            { co.c3.x, co.c3.y, co.c3.z, co.c3.w }
        };
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                float2 acc = r241_df_mul(gb.b[r * 4 + 0], float2(s3[0][c], 0.0f));
                acc = r241_df_add(acc, r241_df_mul(gb.b[r * 4 + 1], float2(s3[1][c], 0.0f)));
                acc = r241_df_add(acc, r241_df_mul(gb.b[r * 4 + 2], float2(s3[2][c], 0.0f)));
                acc = r241_df_add(acc, r241_df_mul(gb.b[r * 4 + 3], float2(s3[3][c], 0.0f)));
                f[r][c] = r241_df_mul(acc, float2(swa[c], 0.0f));
            }
        }
    }

    int4 u[4] = { int4(1, 0, 0, 0), int4(0, 1, 0, 0), int4(0, 0, 1, 0), int4(0, 0, 0, 1) };
    bool u_ok = true;
    float2 mu[4][4];
    float2 b_sq[4];
    if (!r241_df_gs_row(0, f, mu, b_sq)) return;
    int gs_valid = 0, k = 1, iters = 0;
    while (k < 4) {
        if (++iters > 96) return;
        if (k > gs_valid) {
            if (!r241_df_gs_row(k, f, mu, b_sq)) return;
            gs_valid = k;
        }
        float max_q = 0.0f;
        for (int l = k - 1; l >= 0; l--) {
            float mkl = mu[k][l].x;
            if (fabs(mkl) > 0.5f) {
                float q = rint(mkl);
                float qa = fabs(q);
                if (qa > 1e7f) return;
                if (q != 0.0f) {
                    max_q = max(max_q, qa);
                    for (int c = 0; c < 4; c++) f[k][c] = r241_df_fnms_f(q, f[l][c], f[k][c]);
                    if (u_ok) {
                        if (qa > 50000.0f) {
                            u_ok = false;
                        } else {
                            int qi = int(q);
                            int4 nu = u[k] - qi * u[l];
                            int4 au = abs(nu);
                            if (max(max(au.x, au.y), max(au.z, au.w)) > 100000000) u_ok = false;
                            else u[k] = nu;
                        }
                    }
                    mu[k][l] = r241_df_sub(mu[k][l], float2(q, 0.0f));
                    for (int i = 0; i < l; i++) mu[k][i] = r241_df_fnms_f(q, mu[l][i], mu[k][i]);
                }
            }
        }
        if (max_q > 1.0f) {
            if (!r241_df_gs_row(k, f, mu, b_sq)) return;
            gs_valid = k;
        }
        float2 mp = mu[k][k - 1];
        float2 b_old = b_sq[k - 1];
        float2 b_new = r241_df_add(b_sq[k], r241_df_mul(r241_df_mul(mp, mp), b_old));
        if (b_new.x < 0.98f * b_old.x) {
            if (!(b_new.x > 0.0f && isfinite(b_new.x))) return;
            for (int c = 0; c < 4; c++) { float2 tmp = f[k][c]; f[k][c] = f[k - 1][c]; f[k - 1][c] = tmp; }
            int4 ut = u[k]; u[k] = u[k - 1]; u[k - 1] = ut;
            if (b_new.x >= 0.25f * b_old.x) {
                float2 ratio = r241_df_div(b_old, b_new);
                float2 mu_new = r241_df_mul(mp, ratio);
                float2 bk_new = r241_df_mul(b_sq[k], ratio);
                for (int j = 0; j < k - 1; j++) {
                    float2 tmp = mu[k][j]; mu[k][j] = mu[k - 1][j]; mu[k - 1][j] = tmp;
                }
                mu[k][k - 1] = mu_new;
                b_sq[k - 1] = b_new;
                b_sq[k] = bk_new;
                if (gs_valid > k) gs_valid = k;
            } else {
                if (!r241_df_gs_row(k - 1, f, mu, b_sq)) return;
                gs_valid = k - 1;
            }
            if (k > 1) k--;
        } else {
            k++;
        }
    }

    float ns[4] = {
        r241_df_dot4(f[0], f[0]).x,
        r241_df_dot4(f[1], f[1]).x,
        r241_df_dot4(f[2], f[2]).x,
        r241_df_dot4(f[3], f[3]).x
    };
    int i0 = 0, i1 = 1;
    if (ns[1] < ns[0]) { i0 = 1; i1 = 0; }
    for (int i = 2; i < 4; i++) {
        if (ns[i] < ns[i0]) { i1 = i0; i0 = i; }
        else if (ns[i] < ns[i1]) { i1 = i; }
    }
    float m0 = ns[i0], m1 = ns[i1];
    if (!(m0 > 0.0f && isfinite(m0) && m1 > 0.0f && isfinite(m1))) return;

    float sh_f = float(gb.b_sh);
    float lb0 = 0.5f * log2(m0) + sh_f;
    if (lb0 < 235.0f || lb0 > 270.0f) return;
    float lb1 = 0.5f * log2(m1) + sh_f;

    float f_w = 0.95f * t.fsc_m;
    bool keep_norm = (lb0 <= t.lb0_cap);
    float best_eff = 999.0f;
    float best_ag = 0.0f;
    if (u_ok && (f_w + lb0) <= (t.eff_cap + 6.5f)) {
        float ag0 = r241_alpha_cubic_p13(u[i0], gb.bm);
        best_eff = f_w + lb0 + ag0 * 1.44269504f;
        best_ag = ag0;
        if ((f_w + lb1) <= (t.eff_cap + 6.5f)) {
            float ag1 = r241_alpha_cubic_p13(u[i1], gb.bm);
            float e1 = f_w + lb1 + ag1 * 1.44269504f;
            if (e1 < best_eff) {
                best_eff = e1;
                best_ag = ag1;
            }
        }
    }
    bool keep_eff = (best_eff <= t.eff_cap);
    if (keep_norm || keep_eff) {
        uint32_t pos = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
        if (pos < dp.max_hits) {
            hits[pos] = R241GpuHitOut{
                gid, lb0, lb1, best_eff, best_ag,
                (keep_norm ? 1u : 0u) | (keep_eff ? 2u : 0u), 0u, 0u
            };
        }
    }
}
