#include <metal_stdlib>
using namespace metal;

// Parameters for parallel Distinguished-Point Teske r=32 Pollard's Rho on Apple Silicon GPU.
struct RhoParams {
    uint32_t p[32];
    uint32_t p_inv32;
    uint32_t num_walks;
    uint32_t steps_per_dispatch;
    uint32_t dp_mask_lo;
    uint32_t dp_mask_hi;
    uint32_t max_dps;
    uint32_t max_trail_len;
    uint32_t _pad;
};

struct GpuDpEvent {
    uint32_t walk_id;
    uint32_t x[32];
    uint32_t hist[32];
};

// Bank-conflict-free transposed SoA threadgroup storage (TG_SIZE = 32 = 1 Apple Silicon SIMD group).
// For L = 32 (1024-bit), tg_x takes ONLY 32 * 32 * 4 = 4,096 bytes of the 32 KB on-chip SRAM,
// enabling up to 8 concurrent threadgroups per GPU core while `mults` (4 KB) and `p` (128 B)
// reside in Apple Silicon's hardware constant cache!
constant uint RHO_TG_SIZE = 32;

template<uint L>
inline void mont_mul_cios_tg(
    threadgroup uint32_t (&tg_x)[L][RHO_TG_SIZE],
    uint tid,
    constant uint32_t *b,
    constant uint32_t *p,
    uint32_t p_inv32
) {
    uint32_t t[L + 2];
    #pragma unroll
    for (uint j = 0; j < L + 2; j++) {
        t[j] = 0u;
    }

    for (uint i = 0; i < L; i++) {
        uint32_t ai = tg_x[i][tid];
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

        uint32_t m = t[0] * p_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(p[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1; j < L; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(p[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[L]) + uint64_t(c);
        t[L - 1] = uint32_t(top2);
        t[L] = t[L + 1] + uint32_t(top2 >> 32);
    }

    // Branchless conditional subtraction `t - p`
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(p[j]) - uint64_t(borrow);
        tg_x[j][tid] = uint32_t(diff);
        borrow = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (borrow == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            tg_x[j][tid] = t[j];
        }
    }
}

kernel void rho_step_1024(
    constant RhoParams &params [[buffer(0)]],
    constant uint32_t *mults [[buffer(1)]],
    device uint32_t *states [[buffer(2)]],
    device uint32_t *hists [[buffer(3)]],
    device uint32_t *trail_lens [[buffer(4)]],
    device atomic_uint *dp_count [[buffer(5)]],
    device GpuDpEvent *dp_out [[buffer(6)]],
    device uint64_t *steps_done [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= params.num_walks) return;

    uint32_t trail = trail_lens[gid];
    if (trail == 0xFFFFFFFFu) {
        steps_done[gid] = 0ull;
        return;
    }

    threadgroup uint32_t tg_x[32][RHO_TG_SIZE];
    threadgroup uint32_t tg_hist[32][RHO_TG_SIZE];
    uint state_base = gid * 32u;
    uint hist_base = gid * 32u;

    #pragma unroll
    for (uint j = 0; j < 32u; j++) {
        tg_x[j][tid] = states[state_base + j];
        tg_hist[j][tid] = 0u;
    }

    uint32_t p_inv32 = params.p_inv32;
    uint32_t dp_lo = params.dp_mask_lo;
    uint32_t dp_hi = params.dp_mask_hi;
    uint32_t max_trail = params.max_trail_len;
    uint32_t steps_target = params.steps_per_dispatch;
    uint32_t done = 0u;

    for (uint32_t step = 0u; step < steps_target; step++) {
        uint k = tg_x[2][tid] & 31u;
        tg_hist[k][tid] += 1u;

        mont_mul_cios_tg<32>(tg_x, tid, mults + k * 32u, params.p, p_inv32);
        trail += 1u;
        done += 1u;

        if (((tg_x[0][tid] & dp_lo) == 0u) && ((tg_x[1][tid] & dp_hi) == 0u)) {
            uint slot = atomic_fetch_add_explicit(dp_count, 1u, memory_order_relaxed);
            if (slot < params.max_dps) {
                dp_out[slot].walk_id = gid;
                #pragma unroll
                for (uint j = 0; j < 32u; j++) {
                    dp_out[slot].x[j] = tg_x[j][tid];
                }
                for (uint j = 0; j < 32u; j++) {
                    dp_out[slot].hist[j] = hists[hist_base + j] + tg_hist[j][tid];
                    hists[hist_base + j] = 0u;
                    tg_hist[j][tid] = 0u;
                }
                trail = 0u;
            } else {
                break;
            }
        } else if (trail >= max_trail) {
            trail = 0xFFFFFFFFu;
            break;
        }
    }

    #pragma unroll
    for (uint j = 0; j < 32u; j++) {
        states[state_base + j] = tg_x[j][tid];
        uint32_t dh = tg_hist[j][tid];
        if (dh != 0u) {
            hists[hist_base + j] += dh;
        }
    }
    trail_lens[gid] = trail;
    steps_done[gid] = uint64_t(done);
}

// Pure 1024-bit Montgomery multiply throughput microbenchmark kernel
kernel void rho_bench_1024(
    constant RhoParams &params [[buffer(0)]],
    constant uint32_t *mults [[buffer(1)]],
    device uint32_t *states [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= params.num_walks) return;

    threadgroup uint32_t tg_x[32][RHO_TG_SIZE];
    uint state_base = gid * 32u;
    #pragma unroll
    for (uint j = 0; j < 32u; j++) {
        tg_x[j][tid] = states[state_base + j];
    }
    uint32_t p_inv32 = params.p_inv32;
    uint32_t steps_target = params.steps_per_dispatch;
    for (uint32_t step = 0u; step < steps_target; step++) {
        uint k = tg_x[2][tid] & 31u;
        mont_mul_cios_tg<32>(tg_x, tid, mults + k * 32u, params.p, p_inv32);
    }
    #pragma unroll
    for (uint j = 0; j < 32u; j++) {
        states[state_base + j] = tg_x[j][tid];
    }
}
