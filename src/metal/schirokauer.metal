#include <metal_stdlib>
using namespace metal;

// Apple Silicon Metal GPU Batch Schirokauer Map Evaluator!
// Evaluates (a - b*alpha)^eps mod (f(x), q^2) for ALL relations in parallel
// (1 thread per relation, 100% SIMD lockstep across the uniform `eps` bit loop!).
//
// Optimizations (empirically verified on Apple M1 Max):
//   1. Compact L+2-limb CIOS `sc_mul` (zero register spill! Wide 2L+1-limb lazy-REDC spilled
//      regs and regressed 3x on Apple7 GPU).
//   2. Factored small-`f` reduction (`SCHIR_SMALL_F=1`): for NFS `f(x)` with `|c_j| < 2^31`,
//      multiplies ONCE by `lc(f)^{-1} * 2^32 * R mod q^2` and applies `D` ultra-fast
//      1-limb `sc_mul_u32_redc1` ops (skipping `c_j == 0`), cutting degree reduction by 3.3x!
//   3. Fast 2-step u64 REDC (`sc_mul_u64_redc2`) on every 1-bit of `eps` (5-10x faster than CIOS!).

struct SchirParams {
    uint32_t q2[20];           // q^2 in little-endian u32 limbs (up to 640 bits, covers up to 320-bit q!)
    uint32_t one_m[20];        // 1 in Montgomery form mod q^2
    uint32_t unscale[20];      // plain (2^64)^eps mod q^2 (cancels 2-step u64 REDC & R simultaneously!)
    uint32_t f_m[5 * 20];      // f[0..D] in Montgomery form mod q^2 (each padded to 20 u32s)
    uint32_t lc_inv_s[20];     // lc(f)^{-1} * 2^32 * R mod q^2 (used when SCHIR_SMALL_F == 1)
    int32_t  f_small[6];       // signed raw integer coeffs c_0..c_{D-1} (|c_j| < 2^31)
    uint32_t _pad_small[2];
    uint32_t eps[40];          // exponent eps in little-endian u32 limbs (up to 1280 bits)
    uint32_t q2_inv32;         // (-q2[0]^{-1}) mod 2^32
    uint32_t eps_bits;         // bit length of eps
    uint32_t num_rels;
    uint32_t _pad;
};

struct RelPair {
    int64_t a;
    uint64_t b;
};

template<uint L>
inline void sc_zero(thread uint32_t *x) {
    #pragma unroll
    for (uint j = 0; j < L; j++) x[j] = 0u;
}

template<uint L>
inline void sc_copy(thread uint32_t *dst, thread const uint32_t *src) {
    #pragma unroll
    for (uint j = 0; j < L; j++) dst[j] = src[j];
}

template<uint L>
inline void sc_add(thread uint32_t *out, thread const uint32_t *a, thread const uint32_t *b, constant uint32_t *q2) {
    uint32_t s[L];
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t sum = uint64_t(a[j]) + uint64_t(b[j]) + uint64_t(c);
        s[j] = uint32_t(sum);
        c = uint32_t(sum >> 32);
    }
    uint32_t d[L];
    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(s[j]) - uint64_t(q2[j]) - uint64_t(bor);
        d[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (c != 0u) || (bor == 0u);
    #pragma unroll
    for (uint j = 0; j < L; j++) out[j] = use_sub ? d[j] : s[j];
}

template<uint L>
inline void sc_sub(thread uint32_t *out, thread const uint32_t *a, thread const uint32_t *b, constant uint32_t *q2) {
    uint32_t d[L];
    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(a[j]) - uint64_t(b[j]) - uint64_t(bor);
        d[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    if (bor != 0u) {
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t sum = uint64_t(d[j]) + uint64_t(q2[j]) + uint64_t(c);
            out[j] = uint32_t(sum);
            c = uint32_t(sum >> 32);
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = d[j];
    }
}

template<uint L>
inline void sc_mul(
    thread uint32_t *out,
    thread const uint32_t *a,
    thread const uint32_t *b,
    constant uint32_t *q2,
    uint32_t q2_inv32
) {
    uint32_t t[L + 2];
    #pragma unroll
    for (uint j = 0; j < L + 2; j++) t[j] = 0u;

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

        uint32_t m = t[0] * q2_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(q2[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1; j < L; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(q2[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[L]) + uint64_t(c);
        t[L - 1] = uint32_t(top2);
        t[L] = t[L + 1] + uint32_t(top2 >> 32);
    }

    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q2[j]) - uint64_t(bor);
        out[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (bor == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

template<uint L>
inline void sc_mul_const(
    thread uint32_t *out,
    thread const uint32_t *a,
    constant uint32_t *b,
    constant uint32_t *q2,
    uint32_t q2_inv32
) {
    uint32_t t[L + 2];
    #pragma unroll
    for (uint j = 0; j < L + 2; j++) t[j] = 0u;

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

        uint32_t m = t[0] * q2_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(q2[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1; j < L; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(q2[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[L]) + uint64_t(c);
        t[L - 1] = uint32_t(top2);
        t[L] = t[L + 1] + uint32_t(top2 >> 32);
    }

    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q2[j]) - uint64_t(bor);
        out[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (bor == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

// Exact 1-limb REDC multiply by unsigned 32-bit integer: out = (a * u) * 2^{-32} mod q^2!
// Guaranteed < 2*q^2 before single conditional subtraction (ONLY 2*L muls vs 2*L^2 for CIOS!).
template<uint L>
inline void sc_mul_u32_redc1(
    thread uint32_t *out,
    thread const uint32_t *a,
    uint32_t u,
    constant uint32_t *q2,
    uint32_t q2_inv32
) {
    uint32_t t[L + 1];
    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t prod = uint64_t(a[j]) * uint64_t(u) + uint64_t(c);
        t[j] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    t[L] = c;

    uint32_t m = t[0] * q2_inv32;
    uint64_t p0 = uint64_t(m) * uint64_t(q2[0]) + uint64_t(t[0]);
    c = uint32_t(p0 >> 32);
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint64_t prod = uint64_t(m) * uint64_t(q2[j]) + uint64_t(t[j]) + uint64_t(c);
        t[j - 1] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    uint64_t top = uint64_t(t[L]) + uint64_t(c);
    t[L - 1] = uint32_t(top);
    uint32_t hi = uint32_t(top >> 32);

    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q2[j]) - uint64_t(bor);
        out[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (hi != 0u) || (bor == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

// Exact 2-limb REDC multiply by unsigned 64-bit integer: out = (a * u) * 2^{-64} mod q^2!
// Replaces full L*L CIOS (200 muls at L=10) with ONLY 2*L..4*L muls (5x-10x faster on every 1-bit of eps!).
template<uint L>
inline void sc_mul_u64_redc2(
    thread uint32_t *out,
    thread const uint32_t *a,
    uint64_t u,
    constant uint32_t *q2,
    uint32_t q2_inv32
) {
    uint32_t u_lo = uint32_t(u);
    uint32_t u_hi = uint32_t(u >> 32);
    uint32_t t[L + 2];

    uint32_t c = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t prod = uint64_t(a[j]) * uint64_t(u_lo) + uint64_t(c);
        t[j] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    t[L] = c;
    t[L + 1] = 0u;

    uint32_t m0 = t[0] * q2_inv32;
    uint64_t p0 = uint64_t(m0) * uint64_t(q2[0]) + uint64_t(t[0]);
    c = uint32_t(p0 >> 32);
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint64_t prod = uint64_t(m0) * uint64_t(q2[j]) + uint64_t(t[j]) + uint64_t(c);
        t[j - 1] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    uint64_t top0 = uint64_t(t[L]) + uint64_t(c);
    t[L - 1] = uint32_t(top0);
    t[L] = uint32_t(top0 >> 32);

    if (u_hi != 0u) {
        c = 0u;
        #pragma unroll
        for (uint j = 0; j < L; j++) {
            uint64_t prod = uint64_t(a[j]) * uint64_t(u_hi) + uint64_t(t[j]) + uint64_t(c);
            t[j] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t th = uint64_t(t[L]) + uint64_t(c);
        t[L] = uint32_t(th);
        t[L + 1] = uint32_t(th >> 32);
    }

    uint32_t m1 = t[0] * q2_inv32;
    uint64_t p1 = uint64_t(m1) * uint64_t(q2[0]) + uint64_t(t[0]);
    c = uint32_t(p1 >> 32);
    #pragma unroll
    for (uint j = 1; j < L; j++) {
        uint64_t prod = uint64_t(m1) * uint64_t(q2[j]) + uint64_t(t[j]) + uint64_t(c);
        t[j - 1] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    uint64_t top1 = uint64_t(t[L]) + uint64_t(c);
    t[L - 1] = uint32_t(top1);
    t[L] = t[L + 1] + uint32_t(top1 >> 32);

    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(t[j]) - uint64_t(q2[j]) - uint64_t(bor);
        out[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
    bool use_sub = (t[L] != 0u) || (bor == 0u);
    if (!use_sub) {
        #pragma unroll
        for (uint j = 0; j < L; j++) out[j] = t[j];
    }
}

template<uint L>
inline void sc_neg_inplace(thread uint32_t *x, constant uint32_t *q2) {
    uint32_t nz = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) nz |= x[j];
    if (nz == 0u) return;
    uint32_t bor = 0u;
    #pragma unroll
    for (uint j = 0; j < L; j++) {
        uint64_t diff = uint64_t(q2[j]) - uint64_t(x[j]) - uint64_t(bor);
        x[j] = uint32_t(diff);
        bor = (diff >> 63) ? 1u : 0u;
    }
}

template<uint L, uint D>
inline void run_schir_eval(
    constant SchirParams &params,
    device const RelPair *pairs,
    device uint32_t *out_polys, // [gid * D * L + coeff * L + limb]
    uint gid
) {
    if (gid >= params.num_rels) return;
    RelPair rp = pairs[gid];
    bool a_neg = (rp.a < 0);
    uint64_t a_abs = a_neg ? (0ull - uint64_t(rp.a)) : uint64_t(rp.a);
    uint64_t b_val = rp.b;

    uint32_t res[D][L];
    for (uint i = 0; i < D; i++) sc_zero<L>(res[i]);
    for (uint j = 0; j < L; j++) res[0][j] = params.one_m[j];

    uint32_t tmp[2 * D - 1][L];
    uint32_t prod[L];

    int bits = int(params.eps_bits);
    for (int bit_idx = bits - 1; bit_idx >= 0; bit_idx--) {
        // 1. Compact CIOS polynomial squaring (lowest register footprint on Apple7 GPU!)
        for (uint i = 0; i < 2 * D - 1; i++) sc_zero<L>(tmp[i]);

        for (uint i = 0; i < D; i++) {
            sc_mul<L>(prod, res[i], res[i], params.q2, params.q2_inv32);
            sc_add<L>(tmp[2 * i], tmp[2 * i], prod, params.q2);
            for (uint j = i + 1; j < D; j++) {
                sc_mul<L>(prod, res[i], res[j], params.q2, params.q2_inv32);
                sc_add<L>(prod, prod, prod, params.q2);
                sc_add<L>(tmp[i + j], tmp[i + j], prod, params.q2);
            }
        }

        // 2. Reduce degree (2*D - 2) down to (D - 1) mod f
        for (int k = int(2 * D - 2); k >= int(D); k--) {
            uint shift = uint(k) - D;
#if SCHIR_SMALL_F
            // Factored small-f reduction: overwrite dead tmp[k] in-place (ZERO extra registers!)
            sc_mul_const<L>(prod, tmp[k], params.lc_inv_s, params.q2, params.q2_inv32);
            sc_copy<L>(tmp[k], prod);
            for (uint j = 0; j < D; j++) {
                int32_t cj = params.f_small[j];
                if (cj == 0) continue;
                uint32_t mag = (cj > 0) ? uint32_t(cj) : uint32_t(-cj);
                sc_mul_u32_redc1<L>(prod, tmp[k], mag, params.q2, params.q2_inv32);
                if (cj > 0) {
                    sc_sub<L>(tmp[shift + j], tmp[shift + j], prod, params.q2);
                } else {
                    sc_add<L>(tmp[shift + j], tmp[shift + j], prod, params.q2);
                }
            }
#else
            for (uint j = 0; j < D; j++) {
                sc_mul_const<L>(prod, tmp[k], params.f_m + j * 20u, params.q2, params.q2_inv32);
                sc_sub<L>(tmp[shift + j], tmp[shift + j], prod, params.q2);
            }
#endif
        }
        for (uint i = 0; i < D; i++) sc_copy<L>(res[i], tmp[i]);

        // 3. Uniform bit check on `eps` -> 100% SIMD lockstep!
        // Multiply `res <- res * (a - b*x) * 2^{-64} mod f` using fast 2-limb u64 REDC!
        uint32_t word = params.eps[uint(bit_idx) >> 5];
        if (((word >> (uint(bit_idx) & 31u)) & 1u) != 0u) {
            sc_mul_u64_redc2<L>(tmp[0], res[D - 1], b_val, params.q2, params.q2_inv32);
            for (int i = int(D) - 1; i >= 1; i--) {
                sc_mul_u64_redc2<L>(prod, res[i], a_abs, params.q2, params.q2_inv32);
                if (a_neg) sc_neg_inplace<L>(prod, params.q2);
                sc_mul_u64_redc2<L>(res[i], res[i - 1], b_val, params.q2, params.q2_inv32);
                sc_sub<L>(res[i], prod, res[i], params.q2);
            }
            sc_mul_u64_redc2<L>(prod, res[0], a_abs, params.q2, params.q2_inv32);
            if (a_neg) sc_neg_inplace<L>(prod, params.q2);
            sc_copy<L>(res[0], prod);
#if SCHIR_SMALL_F
            sc_mul_const<L>(prod, tmp[0], params.lc_inv_s, params.q2, params.q2_inv32);
            sc_copy<L>(tmp[0], prod);
            for (uint j = 0; j < D; j++) {
                int32_t cj = params.f_small[j];
                if (cj == 0) continue;
                uint32_t mag = (cj > 0) ? uint32_t(cj) : uint32_t(-cj);
                sc_mul_u32_redc1<L>(prod, tmp[0], mag, params.q2, params.q2_inv32);
                if (cj > 0) {
                    sc_add<L>(res[j], res[j], prod, params.q2);
                } else {
                    sc_sub<L>(res[j], res[j], prod, params.q2);
                }
            }
#else
            for (uint j = 0; j < D; j++) {
                sc_mul_const<L>(prod, tmp[0], params.f_m + j * 20u, params.q2, params.q2_inv32);
                sc_add<L>(res[j], res[j], prod, params.q2);
            }
#endif
        }
    }

    // Simultaneously remove Montgomery R AND cancel (2^{-64})^eps by multiplying by plain (2^{64})^eps!
    device uint32_t *dst = out_polys + gid * (D * L);
    for (uint i = 0; i < D; i++) {
        uint32_t plain[L];
        sc_mul_const<L>(plain, res[i], params.unscale, params.q2, params.q2_inv32);
        for (uint j = 0; j < L; j++) {
            dst[i * L + j] = plain[j];
        }
    }
}

kernel void schir_eval_kernel(
    constant SchirParams &params [[buffer(0)]],
    device const RelPair *pairs [[buffer(1)]],
    device uint32_t *out_polys [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    run_schir_eval<SCHIR_L, SCHIR_D>(params, pairs, out_polys, gid);
}
