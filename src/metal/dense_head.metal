#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Track #3: Metal GPU Dense-Head SpMV Accelerators (160-bit F_q, Block-16, L=5)
//   3a) Method of Four Russians (`k = 5` Balanced-Ternary `3^5 = 243`, sign-symmetric
//       `121` entries = 45 KB/group L2-resident, 0 bytes TG-SRAM!)
//   3b) Apple7 `simdgroup_matrix<float, 8, 8>` Exact 11-bit Limb-Split Tensor GEMM
//       (`15` unsigned 11-bit limbs, exact in f32 mantissa up to K <= 8,192 cols!)
// ============================================================================

struct DenseHeadParams {
    uint32_t q[8];          // 5 limbs used (160-bit prime q)
    uint32_t r_32_mont[8];  // (2^192) mod q: exact inverse of fq_redc1's 2^{-32}
    uint32_t q_inv32;       // -q^{-1} mod 2^32
    uint32_t n_rows;
    uint32_t num_groups;    // for Four Russians: number of 5-col groups (H = 5 * num_groups)
    uint32_t k_dense;       // for simdgroup_matrix: dense head cols (multiple of 8, <= 256)
};

inline void dh_r27_unpack(thread uint32_t *u, device const uint32_t *xp) {
    uint2 v0 = *(device const uint2 *)(xp);
    uint2 v1 = *(device const uint2 *)(xp + 2u);
    uint2 v2 = *(device const uint2 *)(xp + 4u);
    u[0] = v0.x | (v0.y << 27);
    u[1] = (v0.y >> 5) | (v1.x << 22);
    u[2] = (v1.x >> 10) | (v1.y << 17);
    u[3] = (v1.y >> 15) | (v2.x << 12);
    u[4] = (v2.x >> 20) | (v2.y << 7);
}

inline void dh_r27_pack(device uint32_t *xp, thread const uint32_t *u) {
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

inline void dh_r27_add_dev(thread uint32_t *racc, device const uint32_t *xp) {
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

inline void dh_r27_flush(thread uint32_t *racc, thread uint32_t &r5_hi) {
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

inline void dh_r27_to_lazy5(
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

inline void dh_fq_add_inplace(thread uint32_t *a, thread const uint32_t *b, constant uint32_t *q) {
    uint64_t carry = 0ul;
    uint32_t sum[5];
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint64_t s = uint64_t(a[i]) + uint64_t(b[i]) + carry;
        sum[i] = uint32_t(s);
        carry = s >> 32;
    }
    uint32_t borrow = 0u;
    uint32_t diff[5];
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint64_t d = uint64_t(sum[i]) - uint64_t(q[i]) - uint64_t(borrow);
        diff[i] = uint32_t(d);
        borrow = (d >> 63) ? 1u : 0u;
    }
    bool use_diff = (carry != 0ul) || (borrow == 0u);
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) a[i] = use_diff ? diff[i] : sum[i];
}

inline void dh_fq_sub_inplace(thread uint32_t *a, thread const uint32_t *b, constant uint32_t *q) {
    uint32_t borrow = 0u;
    uint32_t diff[5];
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint64_t d = uint64_t(a[i]) - uint64_t(b[i]) - uint64_t(borrow);
        diff[i] = uint32_t(d);
        borrow = (d >> 63) ? 1u : 0u;
    }
    if (borrow != 0u) {
        uint64_t carry = 0ul;
        #pragma unroll
        for (uint i = 0u; i < 5u; i++) {
            uint64_t s = uint64_t(diff[i]) + uint64_t(q[i]) + carry;
            a[i] = uint32_t(s);
            carry = s >> 32;
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 5u; i++) a[i] = diff[i];
    }
}

inline void dh_fq_redc1(
    thread uint32_t *out,
    thread const uint32_t *lazy,
    uint32_t lazy_hi,
    constant uint32_t *q,
    uint32_t q_inv32
) {
    uint32_t m = lazy[0] * q_inv32;
    uint64_t p0 = uint64_t(m) * uint64_t(q[0]) + uint64_t(lazy[0]);
    uint32_t c = uint32_t(p0 >> 32);
    uint32_t t[5];
    #pragma unroll
    for (uint j = 1u; j < 5u; j++) {
        uint64_t prod = uint64_t(m) * uint64_t(q[j]) + uint64_t(lazy[j]) + uint64_t(c);
        t[j - 1u] = uint32_t(prod);
        c = uint32_t(prod >> 32);
    }
    uint64_t top = uint64_t(lazy_hi) + uint64_t(c);
    t[4] = uint32_t(top);
    uint32_t hi = uint32_t(top >> 32);

    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        uint64_t d = uint64_t(t[j]) - uint64_t(q[j]) - uint64_t(borrow);
        out[j] = uint32_t(d);
        borrow = (d >> 63) ? 1u : 0u;
    }
    if (hi == 0u && borrow != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) out[j] = t[j];
    }
}

inline void dh_fq_mul_cios_reg(
    thread uint32_t *out,
    thread const uint32_t *a,
    constant uint32_t *b,
    constant uint32_t *q,
    uint32_t q_inv32
) {
    uint32_t t[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint32_t ai = a[i];
        uint32_t c = 0u;
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) {
            uint64_t prod = uint64_t(ai) * uint64_t(b[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top1 = uint64_t(t[5]) + uint64_t(c);
        t[5] = uint32_t(top1);
        t[6] = uint32_t(top1 >> 32);

        uint32_t m = t[0] * q_inv32;
        uint64_t p0 = uint64_t(m) * uint64_t(q[0]) + uint64_t(t[0]);
        c = uint32_t(p0 >> 32);
        #pragma unroll
        for (uint j = 1u; j < 5u; j++) {
            uint64_t prod = uint64_t(m) * uint64_t(q[j]) + uint64_t(t[j]) + uint64_t(c);
            t[j - 1u] = uint32_t(prod);
            c = uint32_t(prod >> 32);
        }
        uint64_t top2 = uint64_t(t[5]) + uint64_t(c);
        t[4] = uint32_t(top2);
        t[5] = t[6] + uint32_t(top2 >> 32);
    }
    uint32_t borrow = 0u;
    #pragma unroll
    for (uint j = 0u; j < 5u; j++) {
        uint64_t d = uint64_t(t[j]) - uint64_t(q[j]) - uint64_t(borrow);
        out[j] = uint32_t(d);
        borrow = (d >> 63) ? 1u : 0u;
    }
    if (t[5] == 0u && borrow != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 5u; j++) out[j] = t[j];
    }
}

// ----------------------------------------------------------------------------
// Track #3a: Method of Four Russians (`k = 5` Balanced-Ternary, `121` entries/group)
// ----------------------------------------------------------------------------

// Build sign-symmetric `121`-entry Radix-2^27 lookup table per 5-column hub group!
// Grid: `(num_groups * 121 * 16)` threads (~0.02 ms total!).
kernel void four_russians_build_ternary5_b16(
    constant DenseHeadParams &prm [[buffer(0)]],
    device const uint32_t *x_in   [[buffer(1)]], // [N * 16 * 6] Radix-2^27
    device uint32_t *fr_table     [[buffer(2)]], // [num_groups * 121 * 16 * 6] Radix-2^27
    uint gid                      [[thread_position_in_grid]]
) {
    uint total = prm.num_groups * 121u * 16u;
    if (gid >= total) return;
    uint col = gid & 15u;
    uint gc = gid >> 4;
    uint g = gc / 121u;
    uint code = gc - g * 121u; // 0..120 -> base-3 index `idx = code + 122` in [122, 242]
    uint idx = code + 122u;

    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint col_base = g * 5u;
    #pragma unroll
    for (uint i = 0u; i < 5u; i++) {
        uint digit = idx % 3u; // 0 => -1, 1 => 0, 2 => +1
        idx /= 3u;
        if (digit != 1u) {
            uint32_t xv[5];
            dh_r27_unpack(xv, x_in + ((col_base + i) * 16u + col) * 6u);
            if (digit == 2u) {
                dh_fq_add_inplace(acc, xv, prm.q);
            } else {
                dh_fq_sub_inplace(acc, xv, prm.q);
            }
        }
    }
    dh_r27_pack(fr_table + gid * 6u, acc);
}

// Sparse-group Four Russians `Block-16` SpMV (`0` bytes TG-SRAM, L2-resident `45 KB/group` table!).
// Each non-zero 5-column group is encoded as `uint16_t`:
//   low byte  = `(sign << 7) | code` (`code in 0..120`, `sign=0 => +1, sign=1 => -1`)
//   high byte = `group_idx` (`0..255`, supporting up to `1,280` dense hub columns!)
kernel void block16_four_russians_spmv(
    constant DenseHeadParams &prm [[buffer(0)]],
    device const uint32_t *fr_off [[buffer(1)]], // [n_rows + 1]
    device const uint16_t *fr_ent [[buffer(2)]], // [total_group_hits]
    device const uint32_t *fr_tab [[buffer(3)]], // [num_groups * 121 * 16 * 6]
    device uint32_t *y_out        [[buffer(4)]], // [n_rows * 16 * 6]
    uint gid                      [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t pos_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u;
    uint32_t neg_hi = 0u;
    uint pos_cnt = 0u;
    uint neg_cnt = 0u;

    uint s = fr_off[r];
    uint e = fr_off[r + 1u];
    for (uint i = s; i < e; i++) {
        uint16_t packed = fr_ent[i];
        uint g = uint(packed >> 8);
        uint code = uint(packed & 0x7Fu);
        device const uint32_t *tp = fr_tab + (((g * 121u + code) * 16u + col) * 6u);
        if ((packed & 0x80u) == 0u) {
            dh_r27_add_dev(pos_racc, tp);
            pos_cnt++;
            if (pos_cnt == 30u) {
                dh_r27_flush(pos_racc, pos_hi);
                pos_cnt = 0u;
            }
        } else {
            dh_r27_add_dev(neg_racc, tp);
            neg_cnt++;
            if (neg_cnt == 30u) {
                dh_r27_flush(neg_racc, neg_hi);
                neg_cnt = 0u;
            }
        }
    }
    if (pos_cnt > 0u) dh_r27_flush(pos_racc, pos_hi);
    if (neg_cnt > 0u) dh_r27_flush(neg_racc, neg_hi);

    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    uint32_t neg_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, pos_racc, pos_hi);
    dh_fq_redc1(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);
    dh_r27_to_lazy5(lazy_acc, lazy_hi, neg_racc, neg_hi);
    dh_fq_redc1(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
    uint32_t res[5];
    dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
    dh_r27_pack(y_out + (r * 16u + col) * 6u, res);
}

// Round 13 Step 5A: 1-Byte Fixed-Stride Four Russians (`k = 5`) Dense-Head SpMV!
// Replaces `2B` sparse `fr_ent` + `4B/row fr_off` with dense `uint8_t fr_dense[n_rows * num_groups]`
// (`0xFF` = zero group, `0..120` = `+`, `128..248` = `-`): -50% dense-head CSR bandwidth & ZERO indirection!
kernel void block16_four_russians_dense1b_spmv(
    constant DenseHeadParams &prm  [[buffer(0)]],
    device const uint8_t *fr_dense [[buffer(1)]], // [n_rows * num_groups]
    device const uint32_t *fr_tab  [[buffer(2)]], // [num_groups * 121 * 16 * 6]
    device uint32_t *y_out         [[buffer(3)]], // [n_rows * 16 * 6]
    uint gid                       [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t pos_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u;
    uint32_t neg_hi = 0u;
    uint pos_cnt = 0u;
    uint neg_cnt = 0u;

    uint ng = prm.num_groups;
    device const uint8_t *row_p = fr_dense + r * ng;
    for (uint g = 0u; g < ng; g++) {
        uint8_t b = row_p[g];
        if (b == 0xFFu) continue;
        uint code = uint(b & 0x7Fu);
        device const uint32_t *tp = fr_tab + (((g * 121u + code) * 16u + col) * 6u);
        if ((b & 0x80u) == 0u) {
            dh_r27_add_dev(pos_racc, tp);
            if (++pos_cnt == 30u) {
                dh_r27_flush(pos_racc, pos_hi);
                pos_cnt = 0u;
            }
        } else {
            dh_r27_add_dev(neg_racc, tp);
            if (++neg_cnt == 30u) {
                dh_r27_flush(neg_racc, neg_hi);
                neg_cnt = 0u;
            }
        }
    }
    if (pos_cnt > 0u) dh_r27_flush(pos_racc, pos_hi);
    if (neg_cnt > 0u) dh_r27_flush(neg_racc, neg_hi);

    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    uint32_t neg_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, pos_racc, pos_hi);
    dh_fq_redc1(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);
    dh_r27_to_lazy5(lazy_acc, lazy_hi, neg_racc, neg_hi);
    dh_fq_redc1(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
    uint32_t res[5];
    dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
    dh_r27_pack(y_out + (r * 16u + col) * 6u, res);
}

// Baseline direct Radix-2^27 CSR dense-head SpMV (exact apples-to-apples baseline for Track #3 A/B!)
kernel void block16_dense_head_csr_ref(
    constant DenseHeadParams &prm   [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint8_t  *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint8_t  *neg1_col [[buffer(4)]],
    device const uint32_t *x_in     [[buffer(5)]],
    device uint32_t *y_out          [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t r5_hi = 0u;
    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    for (uint cs = ps; cs < pe; cs += 30u) {
        uint ce = min(cs + 30u, pe);
        for (uint idx = cs; idx < ce; idx++) {
            uint c = uint(pos1_col[idx]);
            dh_r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        dh_r27_flush(racc, r5_hi);
    }
    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    dh_fq_redc1(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    #pragma unroll
    for (uint j = 0u; j < 6u; j++) racc[j] = 0u;
    r5_hi = 0u;
    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    for (uint cs = ns; cs < ne; cs += 30u) {
        uint ce = min(cs + 30u, ne);
        for (uint idx = cs; idx < ce; idx++) {
            uint c = uint(neg1_col[idx]);
            dh_r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        dh_r27_flush(racc, r5_hi);
    }
    uint32_t neg_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    dh_fq_redc1(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
    uint32_t res[5];
    dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
    dh_r27_pack(y_out + (r * 16u + col) * 6u, res);
}

// ----------------------------------------------------------------------------
// Track #3b: Apple7 `simdgroup_matrix<float, 8, 8>` Exact 11-bit Limb-Split GEMM!
// Splits `x_in[0..k_dense, 0..16]` into `15` unsigned 11-bit limbs (`[0, 2047]`),
// multiplies dense `{-1, 0, +1}` matrix `A[n_rows x k_dense]` via hardware 8x8 FMA
// (`|C| <= k_dense * 2047 << 2^24`, 100% BIT-EXACT in f32!), and reconstructs mod q!
// ----------------------------------------------------------------------------

// Pre-split `x_in[0..k_dense, 0..16]` into `15` limb matrices `B_limbs[15][k_dense][16]` (f32)!
kernel void simd_split_x_11bit_b16(
    constant DenseHeadParams &prm [[buffer(0)]],
    device const uint32_t *x_in   [[buffer(1)]], // [N * 16 * 6] Radix-2^27
    device float *b_limbs         [[buffer(2)]], // [15 * k_dense * 16]
    uint gid                      [[thread_position_in_grid]]
) {
    uint total = prm.k_dense * 16u;
    if (gid >= total) return;
    uint k = gid >> 4;
    uint col = gid & 15u;
    uint32_t u[5];
    dh_r27_unpack(u, x_in + (k * 16u + col) * 6u);

    // Extract 15 unsigned 11-bit limbs directly from 5x32b = 160-bit integer
    uint stride = prm.k_dense * 16u;
    #pragma unroll
    for (uint l = 0u; l < 15u; l++) {
        uint bit_pos = l * 11u;
        uint w_idx = bit_pos >> 5;
        uint bit_off = bit_pos & 31u;
        uint32_t val = (w_idx < 5u) ? (u[w_idx] >> bit_off) : 0u;
        if (bit_off > 21u && (w_idx + 1u) < 5u) {
            val |= (u[w_idx + 1u] << (32u - bit_off));
        }
        b_limbs[l * stride + k * 16u + col] = float(val & 0x7FFu);
    }
}

// Hardware `simdgroup_matrix<float, 8, 8>` exact 11-bit limb GEMM!
// 1 simdgroup (32 threads) processes ONE 8-row tile across ALL 16 Block-16 lanes and ALL 15 limbs!
// `a_dense` is stored as compact `int8_t[n_rows * k_dense]` (`-1, 0, +1`) -> 1 byte/entry!
kernel void block16_simdgroup_dense_head(
    constant DenseHeadParams &prm [[buffer(0)]],
    device const int8_t *a_dense  [[buffer(1)]], // [n_rows * k_dense] in {-1, 0, +1}
    device const float *b_limbs   [[buffer(2)]], // [15 * k_dense * 16]
    device uint32_t *y_out        [[buffer(3)]], // [n_rows * 16 * 6] Radix-2^27
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    // 1 threadgroup = 1 simdgroup (32 threads) = 8 output rows x 16 lanes!
    uint row0 = tg_id * 8u;
    if (row0 >= prm.n_rows) return;
    uint k_dense = prm.k_dense;
    uint b_stride = k_dense * 16u;

    // Unpack `8 x k_dense` tile of `a_dense` ONCE into TG SRAM (`k_dense <= 128` => 4 KB!)
    // so all 15 limbs reuse the unpacked f32 tile at 1-cycle TG SRAM speed (15x less DRAM load!).
    threadgroup float tg_a[8 * 128];    // 8 x 128 f32 tile of A (4,096 B)
    threadgroup float tg_c[128];        // 8 x 16 temporary C output per limb (512 B)
    threadgroup int32_t tg_s[15 * 128]; // 15 x (8x16) exact signed sums (7,680 B) — total 12.2 KB!

    uint total_a = 8u * k_dense;
    for (uint idx = tid; idx < total_a; idx += 32u) {
        uint lr = idx / k_dense;
        uint lk = idx - lr * k_dense;
        uint gr = row0 + lr;
        tg_a[idx] = (gr < prm.n_rows) ? float(a_dense[gr * k_dense + lk]) : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint l = 0u; l < 15u; l++) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *bl = b_limbs + l * b_stride;

        for (uint k0 = 0u; k0 < k_dense; k0 += 8u) {
            simdgroup_float8x8 ma;
            simdgroup_float8x8 mb0;
            simdgroup_float8x8 mb1;
            simdgroup_load(ma, tg_a + k0, k_dense);
            simdgroup_load(mb0, bl + k0 * 16u, 16u);
            simdgroup_load(mb1, bl + k0 * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }

        simdgroup_store(acc0, tg_c, 16u);
        simdgroup_store(acc1, tg_c + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 128u; idx += 32u) {
            tg_s[l * 128u + idx] = int32_t(rint(tg_c[idx]));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Reconstruct exact 160-bit mod q for all 128 entries (8 rows x 16 lanes = 4 entries per thread!)
    for (uint idx = tid; idx < 128u; idx += 32u) {
        uint lr = idx >> 4;
        uint col = idx & 15u;
        uint gr = row0 + lr;
        if (gr >= prm.n_rows) continue;

        // Split signed sums `tg_s[l]` into non-negative `pos` and `neg` 192-bit integers (`u32[6]`),
        // then reduce BOTH via exact `dh_fq_redc1` + `r_32_mont`!
        uint64_t pos_c = 0ul;
        uint64_t neg_c = 0ul;
        uint32_t pos_11[16];
        uint32_t neg_11[16];
        #pragma unroll
        for (uint l = 0u; l < 15u; l++) {
            int32_t sv = tg_s[l * 128u + idx];
            uint64_t pv = pos_c + ((sv > 0) ? uint64_t(sv) : 0ul);
            uint64_t nv = neg_c + ((sv < 0) ? uint64_t(-sv) : 0ul);
            pos_11[l] = uint32_t(pv & 0x7FFul);
            neg_11[l] = uint32_t(nv & 0x7FFul);
            pos_c = pv >> 11;
            neg_c = nv >> 11;
        }
        pos_11[15] = uint32_t(pos_c);
        neg_11[15] = uint32_t(neg_c);

        // Repack 15x11-bit + top carry into 5x32-bit + lazy_hi (< 2^20)!
        uint32_t p_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t p_hi = 0u;
        uint32_t n_lazy[5] = { 0u, 0u, 0u, 0u, 0u };
        uint32_t n_hi = 0u;
        #pragma unroll
        for (uint l = 0u; l < 16u; l++) {
            uint bit_pos = l * 11u;
            uint w_idx = bit_pos >> 5;
            uint bit_off = bit_pos & 31u;
            uint32_t pl = pos_11[l];
            uint32_t nl = neg_11[l];
            if (w_idx < 5u) {
                p_lazy[w_idx] |= (pl << bit_off);
                n_lazy[w_idx] |= (nl << bit_off);
                if (bit_off > 21u) {
                    uint32_t p_sp = pl >> (32u - bit_off);
                    uint32_t n_sp = nl >> (32u - bit_off);
                    if (w_idx + 1u < 5u) {
                        p_lazy[w_idx + 1u] |= p_sp;
                        n_lazy[w_idx + 1u] |= n_sp;
                    } else {
                        p_hi |= p_sp;
                        n_hi |= n_sp;
                    }
                }
            } else {
                p_hi |= (pl << bit_off);
                n_hi |= (nl << bit_off);
            }
        }
        // Notice: `p_hi` and `n_hi` are strictly < 2^19 << q[4], so `dh_fq_redc1` reduces EXACTLY!
        uint32_t pos_acc[5];
        uint32_t neg_acc[5];
        dh_fq_redc1(pos_acc, p_lazy, p_hi, prm.q, prm.q_inv32);
        dh_fq_redc1(neg_acc, n_lazy, n_hi, prm.q, prm.q_inv32);
        dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
        uint32_t res[5];
        dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
        dh_r27_pack(y_out + (gr * 16u + col) * 6u, res);
    }
}

// ============================================================================
// Round 12 Breakthrough #6a/#6b: Tiered Multi-k Four Russians (`k=5` L2 + `k=3` SLC)
// + SGE Co-Occurrence Column-Pair CSE (`x[a] + x[b]`, `x[a] - x[b]`) Fused SpMV!
// ============================================================================

struct TieredFrParams {
    uint32_t q[8];
    uint32_t r_32_mont[8];
    uint32_t q_inv32;
    uint32_t n_rows;
    uint32_t num_g5;       // k=5 groups covering cols [0 .. 5*num_g5)
    uint32_t num_g3;       // k=3 groups covering cols [g3_col_base .. g3_col_base + 3*num_g3)
    uint32_t g3_col_base;  // = 5 * num_g5
    uint32_t num_cse_pairs;
};

// Build sign-symmetric `13`-entry Radix-2^27 lookup table per 3-column SLC-warm group!
// Only 4.99 KB/group -> 683 groups (2,049 cols) = 3.41 MB total, 100% SLC-resident!
kernel void four_russians_build_ternary3_b16(
    constant TieredFrParams &prm [[buffer(0)]],
    device const uint32_t *x_in  [[buffer(1)]],
    device uint32_t *fr3_table   [[buffer(2)]], // [num_g3 * 13 * 16 * 6]
    uint gid                     [[thread_position_in_grid]]
) {
    uint total = prm.num_g3 * 13u * 16u;
    if (gid >= total) return;
    uint col = gid & 15u;
    uint gc = gid >> 4;
    uint g = gc / 13u;
    uint code = gc - g * 13u; // 0..12 -> base-3 idx = code + 14 in [14, 26]
    uint idx = code + 14u;

    uint32_t acc[5] = { 0u, 0u, 0u, 0u, 0u };
    uint col_base = prm.g3_col_base + g * 3u;
    #pragma unroll
    for (uint i = 0u; i < 3u; i++) {
        uint digit = idx % 3u; // 0 => -1, 1 => 0, 2 => +1
        idx /= 3u;
        if (digit != 1u) {
            uint32_t xv[5];
            dh_r27_unpack(xv, x_in + ((col_base + i) * 16u + col) * 6u);
            if (digit == 2u) {
                dh_fq_add_inplace(acc, xv, prm.q);
            } else {
                dh_fq_sub_inplace(acc, xv, prm.q);
            }
        }
    }
    dh_r27_pack(fr3_table + gid * 6u, acc);
}

// Build `2`-entry Co-Occurrence Column-Pair CSE table: entry 0 = x[a] + x[b], entry 1 = x[a] - x[b]!
// Only 768 B/pair -> 1,024 pairs = 768 KB (100% L2-resident!)
kernel void four_russians_build_cse_pairs_b16(
    constant TieredFrParams &prm [[buffer(0)]],
    device const uint32_t *x_in  [[buffer(1)]],
    device const uint2 *pairs    [[buffer(2)]], // [num_cse_pairs]: (col_a, col_b)
    device uint32_t *cse_table   [[buffer(3)]], // [num_cse_pairs * 2 * 16 * 6]
    uint gid                     [[thread_position_in_grid]]
) {
    uint total = prm.num_cse_pairs * 2u * 16u;
    if (gid >= total) return;
    uint col = gid & 15u;
    uint pc = gid >> 4;
    uint p_idx = pc >> 1;
    uint is_diff = pc & 1u;
    uint2 ab = pairs[p_idx];

    uint32_t xa[5], xb[5];
    dh_r27_unpack(xa, x_in + (ab.x * 16u + col) * 6u);
    dh_r27_unpack(xb, x_in + (ab.y * 16u + col) * 6u);
    if (is_diff == 0u) {
        dh_fq_add_inplace(xa, xb, prm.q);
    } else {
        dh_fq_sub_inplace(xa, xb, prm.q);
    }
    dh_r27_pack(cse_table + gid * 6u, xa);
}

// Single-pass Fused Tiered Four Russians (`k=5` L2 + `k=3` SLC + Co-Occurrence CSE + Residual u16 CSR)!
// Encodings:
//   fr5_ent (u16): (g << 8) | (sign << 7) | code   [g in 0..255, code in 0..120]
//   fr3_ent (u16): (g << 5) | (sign << 4) | code   [g in 0..2047 (6,144 cols!), code in 0..12]
//   cse_ent (u32): (pair_idx << 2) | (sign << 1) | is_diff
kernel void block16_four_russians_tiered_spmv(
    constant TieredFrParams &prm    [[buffer(0)]],
    device const uint32_t *fr5_off  [[buffer(1)]],
    device const uint16_t *fr5_ent  [[buffer(2)]],
    device const uint32_t *fr5_tab  [[buffer(3)]],
    device const uint32_t *fr3_off  [[buffer(4)]],
    device const uint16_t *fr3_ent  [[buffer(5)]],
    device const uint32_t *fr3_tab  [[buffer(6)]],
    device const uint32_t *cse_off  [[buffer(7)]],
    device const uint32_t *cse_ent  [[buffer(8)]],
    device const uint32_t *cse_tab  [[buffer(9)]],
    device const uint32_t *pos1_off [[buffer(10)]],
    device const uint16_t *pos1_col [[buffer(11)]],
    device const uint32_t *neg1_off [[buffer(12)]],
    device const uint16_t *neg1_col [[buffer(13)]],
    device const uint32_t *x_in     [[buffer(14)]],
    device uint32_t *y_out          [[buffer(15)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t pos_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t neg_racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t pos_hi = 0u, neg_hi = 0u;
    uint pos_cnt = 0u, neg_cnt = 0u;

    // Tier 1: k=5 L2-hot
    uint s5 = fr5_off[r];
    uint e5 = fr5_off[r + 1u];
    for (uint i = s5; i < e5; i++) {
        uint16_t packed = fr5_ent[i];
        uint g = uint(packed >> 8);
        uint code = uint(packed & 0x7Fu);
        device const uint32_t *tp = fr5_tab + (((g * 121u + code) * 16u + col) * 6u);
        if ((packed & 0x80u) == 0u) {
            dh_r27_add_dev(pos_racc, tp);
            if (++pos_cnt == 30u) { dh_r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
        } else {
            dh_r27_add_dev(neg_racc, tp);
            if (++neg_cnt == 30u) { dh_r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
        }
    }

    // Tier 2: k=3 SLC-warm
    uint s3 = fr3_off[r];
    uint e3 = fr3_off[r + 1u];
    for (uint i = s3; i < e3; i++) {
        uint16_t packed = fr3_ent[i];
        uint g = uint(packed >> 5);
        uint code = uint(packed & 0x0Fu);
        device const uint32_t *tp = fr3_tab + (((g * 13u + code) * 16u + col) * 6u);
        if ((packed & 0x10u) == 0u) {
            dh_r27_add_dev(pos_racc, tp);
            if (++pos_cnt == 30u) { dh_r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
        } else {
            dh_r27_add_dev(neg_racc, tp);
            if (++neg_cnt == 30u) { dh_r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
        }
    }

    // Tier 3: Co-Occurrence Column-Pair CSE
    uint sc = cse_off[r];
    uint ec = cse_off[r + 1u];
    for (uint i = sc; i < ec; i++) {
        uint packed = cse_ent[i];
        uint p_idx = packed >> 2;
        uint is_diff = packed & 1u;
        device const uint32_t *tp = cse_tab + (((p_idx * 2u + is_diff) * 16u + col) * 6u);
        if ((packed & 2u) == 0u) {
            dh_r27_add_dev(pos_racc, tp);
            if (++pos_cnt == 30u) { dh_r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
        } else {
            dh_r27_add_dev(neg_racc, tp);
            if (++neg_cnt == 30u) { dh_r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
        }
    }

    // Residual u16 CSR (+1 / -1)
    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    for (uint idx = ps; idx < pe; idx++) {
        uint c = uint(pos1_col[idx]);
        dh_r27_add_dev(pos_racc, x_in + (c * 16u + col) * 6u);
        if (++pos_cnt == 30u) { dh_r27_flush(pos_racc, pos_hi); pos_cnt = 0u; }
    }
    if (pos_cnt > 0u) dh_r27_flush(pos_racc, pos_hi);

    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    for (uint idx = ns; idx < ne; idx++) {
        uint c = uint(neg1_col[idx]);
        dh_r27_add_dev(neg_racc, x_in + (c * 16u + col) * 6u);
        if (++neg_cnt == 30u) { dh_r27_flush(neg_racc, neg_hi); neg_cnt = 0u; }
    }
    if (neg_cnt > 0u) dh_r27_flush(neg_racc, neg_hi);

    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    uint32_t neg_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, pos_racc, pos_hi);
    dh_fq_redc1(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);
    dh_r27_to_lazy5(lazy_acc, lazy_hi, neg_racc, neg_hi);
    dh_fq_redc1(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
    uint32_t res[5];
    dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
    dh_r27_pack(y_out + (r * 16u + col) * 6u, res);
}

// Direct u16-CSR reference for wide Zipfian heads (`k_wide` up to 65,536 cols)
kernel void block16_wide_head_csr_ref(
    constant TieredFrParams &prm    [[buffer(0)]],
    device const uint32_t *pos1_off [[buffer(1)]],
    device const uint16_t *pos1_col [[buffer(2)]],
    device const uint32_t *neg1_off [[buffer(3)]],
    device const uint16_t *neg1_col [[buffer(4)]],
    device const uint32_t *x_in     [[buffer(5)]],
    device uint32_t *y_out          [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint r = gid >> 4;
    uint col = gid & 15u;
    if (r >= prm.n_rows) return;

    uint32_t racc[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t r5_hi = 0u;
    uint ps = pos1_off[r];
    uint pe = pos1_off[r + 1u];
    for (uint cs = ps; cs < pe; cs += 30u) {
        uint ce = min(cs + 30u, pe);
        for (uint idx = cs; idx < ce; idx++) {
            uint c = uint(pos1_col[idx]);
            dh_r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        dh_r27_flush(racc, r5_hi);
    }
    uint32_t lazy_acc[5];
    uint32_t lazy_hi;
    uint32_t pos_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    dh_fq_redc1(pos_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    #pragma unroll
    for (uint j = 0u; j < 6u; j++) racc[j] = 0u;
    r5_hi = 0u;
    uint ns = neg1_off[r];
    uint ne = neg1_off[r + 1u];
    for (uint cs = ns; cs < ne; cs += 30u) {
        uint ce = min(cs + 30u, ne);
        for (uint idx = cs; idx < ce; idx++) {
            uint c = uint(neg1_col[idx]);
            dh_r27_add_dev(racc, x_in + (c * 16u + col) * 6u);
        }
        dh_r27_flush(racc, r5_hi);
    }
    uint32_t neg_acc[5];
    dh_r27_to_lazy5(lazy_acc, lazy_hi, racc, r5_hi);
    dh_fq_redc1(neg_acc, lazy_acc, lazy_hi, prm.q, prm.q_inv32);

    dh_fq_sub_inplace(pos_acc, neg_acc, prm.q);
    uint32_t res[5];
    dh_fq_mul_cios_reg(res, pos_acc, prm.r_32_mont, prm.q, prm.q_inv32);
    dh_r27_pack(y_out + (r * 16u + col) * 6u, res);
}
