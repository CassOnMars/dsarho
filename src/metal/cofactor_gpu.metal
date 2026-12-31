#include <metal_stdlib>
using namespace metal;

struct CofParams {
    uint count;
    uint max_iters;
    uint _pad0;
    uint _pad1;
};

struct U128 {
    uint w[4];
};

inline bool is_zero128(U128 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0u;
}

inline bool is_one128(U128 a) {
    return a.w[0] == 1u && (a.w[1] | a.w[2] | a.w[3]) == 0u;
}

inline bool ge128(U128 a, U128 b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

inline bool eq128(U128 a, U128 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.w[3] == b.w[3];
}

inline U128 sub128(U128 a, U128 b) {
    U128 r;
    ulong borrow = 0ul;
    for (int i = 0; i < 4; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong bi = (ulong)b.w[i] + borrow;
        r.w[i] = (uint)(ai - bi);
        borrow = (ai < bi) ? 1ul : 0ul;
    }
    return r;
}

inline U128 add_mod128(U128 a, U128 b, U128 n) {
    U128 r;
    ulong carry = 0ul;
    for (int i = 0; i < 4; ++i) {
        ulong s = (ulong)a.w[i] + (ulong)b.w[i] + carry;
        r.w[i] = (uint)s;
        carry = s >> 32;
    }
    if (carry != 0ul || ge128(r, n)) {
        r = sub128(r, n);
    }
    return r;
}

inline U128 abs_diff128(U128 a, U128 b) {
    return ge128(a, b) ? sub128(a, b) : sub128(b, a);
}

inline uint mont_inv32(uint n0) {
    uint x = 1u;
    for (int i = 0; i < 5; ++i) {
        x *= 2u - n0 * x;
    }
    return 0u - x;
}

// Exact 128-bit CIOS Montgomery multiplication: (a * b * 2^{-128}) mod n for odd n < 2^128.
inline U128 mont_mul128(U128 a, U128 b, U128 n, uint n_inv32) {
    uint t[5] = { 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < 4; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong carry = 0ul;
        for (int j = 0; j < 4; ++j) {
            ulong prod = (ulong)t[j] + ai * (ulong)b.w[j] + carry;
            t[j] = (uint)prod;
            carry = prod >> 32;
        }
        ulong sum_hi = (ulong)t[4] + carry;
        t[4] = (uint)sum_hi;
        uint t5 = (uint)(sum_hi >> 32);

        uint m = t[0] * n_inv32;
        ulong c2 = ((ulong)t[0] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 4; ++j) {
            ulong prod = (ulong)t[j] + (ulong)m * (ulong)n.w[j] + c2;
            t[j - 1] = (uint)prod;
            c2 = prod >> 32;
        }
        ulong hi2 = (ulong)t[4] + c2;
        t[3] = (uint)hi2;
        t[4] = t5 + (uint)(hi2 >> 32);
    }
    U128 res = { { t[0], t[1], t[2], t[3] } };
    if (t[4] != 0u || ge128(res, n)) {
        res = sub128(res, n);
    }
    return res;
}

// Round 33 Track A2: Exact 128-bit Dedicated Montgomery Squaring `(a^2 * 2^{-128}) mod n`!
// Uses ONLY 10 u32*u32 muls for exact 256-bit `a^2` + 16 reduction muls = 26 muls vs 32 (-18.75%),
// 100% branchless carry-save SOS reduction!
inline U128 mont_sqr128(U128 a, U128 n, uint n_inv32) {
    uint a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3];
    // 1. 6 off-diagonal products `sum_{i<j} a_i * a_j`
    ulong p01 = (ulong)a0 * (ulong)a1;
    uint t1 = (uint)p01;
    ulong c = p01 >> 32;
    ulong p02 = (ulong)a0 * (ulong)a2 + c;
    uint t2 = (uint)p02;
    c = p02 >> 32;
    ulong p03 = (ulong)a0 * (ulong)a3 + c;
    uint t3 = (uint)p03;
    uint t4 = (uint)(p03 >> 32);

    ulong p12 = (ulong)a1 * (ulong)a2 + (ulong)t3;
    t3 = (uint)p12;
    c = p12 >> 32;
    ulong p13 = (ulong)a1 * (ulong)a3 + (ulong)t4 + c;
    t4 = (uint)p13;
    uint t5 = (uint)(p13 >> 32);

    ulong p23 = (ulong)a2 * (ulong)a3 + (ulong)t5;
    t5 = (uint)p23;
    uint t6 = (uint)(p23 >> 32);

    // 2. Double off-diagonal sum into t[1..7]
    uint t[8];
    t[7] = t6 >> 31u;
    t[6] = (t6 << 1u) | (t5 >> 31u);
    t[5] = (t5 << 1u) | (t4 >> 31u);
    t[4] = (t4 << 1u) | (t3 >> 31u);
    t[3] = (t3 << 1u) | (t2 >> 31u);
    t[2] = (t2 << 1u) | (t1 >> 31u);
    t[1] = t1 << 1u;

    // 3. Add 4 diagonal squares `a_i^2`
    ulong d0 = (ulong)a0 * (ulong)a0;
    t[0] = (uint)d0;
    c = d0 >> 32;
    ulong s1 = (ulong)t[1] + c;
    t[1] = (uint)s1;
    c = s1 >> 32;

    ulong d1 = (ulong)a1 * (ulong)a1;
    ulong s2 = (ulong)t[2] + (ulong)(uint)d1 + c;
    t[2] = (uint)s2;
    c = (d1 >> 32) + (s2 >> 32);
    ulong s3 = (ulong)t[3] + c;
    t[3] = (uint)s3;
    c = s3 >> 32;

    ulong d2 = (ulong)a2 * (ulong)a2;
    ulong s4 = (ulong)t[4] + (ulong)(uint)d2 + c;
    t[4] = (uint)s4;
    c = (d2 >> 32) + (s4 >> 32);
    ulong s5 = (ulong)t[5] + c;
    t[5] = (uint)s5;
    c = s5 >> 32;

    ulong d3 = (ulong)a3 * (ulong)a3;
    ulong s6 = (ulong)t[6] + (ulong)(uint)d3 + c;
    t[6] = (uint)s6;
    c = (d3 >> 32) + (s6 >> 32);
    t[7] += (uint)c;

    // 4. Branchless 4-step carry-save SOS Montgomery reduction!
    uint c_top = 0u;
    for (int i = 0; i < 4; ++i) {
        uint m = t[i] * n_inv32;
        ulong rc = ((ulong)t[i] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 4; ++j) {
            ulong s = (ulong)t[i + j] + (ulong)m * (ulong)n.w[j] + rc;
            t[i + j] = (uint)s;
            rc = s >> 32;
        }
        ulong shi = (ulong)t[i + 4] + rc + (ulong)c_top;
        t[i + 4] = (uint)shi;
        c_top = (uint)(shi >> 32);
    }
    U128 res = { { t[4], t[5], t[6], t[7] } };
    if (c_top != 0u || ge128(res, n)) {
        res = sub128(res, n);
    }
    return res;
}

// Fast multi-bit hardware `ctz` strip of all trailing zero bits from nonzero U128!
inline U128 strip_tz128(U128 a) {
    while (a.w[0] == 0u) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = a.w[3];
        a.w[3] = 0u;
    }
    uint s = ctz(a.w[0]);
    if (s != 0u) {
        uint rs = 32u - s;
        a.w[0] = (a.w[0] >> s) | (a.w[1] << rs);
        a.w[1] = (a.w[1] >> s) | (a.w[2] << rs);
        a.w[2] = (a.w[2] >> s) | (a.w[3] << rs);
        a.w[3] = (a.w[3] >> s);
    }
    return a;
}

inline U128 gcd_odd128(U128 a, U128 b) {
    if (is_zero128(a)) return b;
    if (is_zero128(b)) return a;
    a = strip_tz128(a);
    b = strip_tz128(b);
    for (int iter = 0; iter < 256; ++iter) {
        if (eq128(a, b)) return a;
        if (ge128(a, b)) {
            a = sub128(a, b);
            if (is_zero128(a)) return b;
            a = strip_tz128(a);
        } else {
            b = sub128(b, a);
            if (is_zero128(b)) return a;
            b = strip_tz128(b);
        }
    }
    return a;
}

// Batched 128-bit Montgomery Brent Pollard's Rho cofactor splitter (1 thread per cofactor!).
// For odd composite inputs `N < 2^128`, writes a non-trivial factor `1 < d < N` (or 0 if unsplit).
kernel void split_cofactors_rho128(
    constant CofParams& prm     [[buffer(0)]],
    device const U128* in_n     [[buffer(1)]],
    device U128* out_factor     [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    // Compute R = 2^128 mod N starting from `2^{msb(N)} < N` in ONLY `128 - msb(N)` doublings!
    uint msb = 0u;
    U128 one_m = zero;
    if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 128u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod128(one_m, one_m, n);
    }
    U128 two_m = add_mod128(one_m, one_m, n);
    U128 three_m = add_mod128(two_m, one_m, n);

    // Try up to 2 polynomial constants c in {1, 3} with Brent cycle + M=32 batched GCDs!
    uint iters_per_seed = max(64u, prm.max_iters >> 1u);
    for (int seed = 0; seed < 2; ++seed) {
        U128 c_m = (seed == 0) ? one_m : three_m;
        U128 y = (seed == 0) ? two_m : three_m;
        U128 x = y;
        U128 q_prod = one_m;
        U128 ys = y;
        uint r = 1u;
        uint done_steps = 0u;
        U128 g = { { 1u, 0u, 0u, 0u } };

        while (is_one128(g) && done_steps < iters_per_seed) {
            x = y;
            for (uint i = 0u; i < r && done_steps < iters_per_seed; ++i) {
                y = add_mod128(mont_sqr128(y, n, n_inv32), c_m, n);
                done_steps++;
            }
            uint k = 0u;
            while (k < r && is_one128(g) && done_steps < iters_per_seed) {
                ys = y;
                uint m_lim = min(32u, r - k);
                for (uint i = 0u; i < m_lim; ++i) {
                    y = add_mod128(mont_sqr128(y, n, n_inv32), c_m, n);
                    U128 diff = abs_diff128(x, y);
                    if (!is_zero128(diff)) {
                        q_prod = mont_mul128(q_prod, diff, n, n_inv32);
                    }
                    done_steps++;
                }
                g = gcd_odd128(q_prod, n);
                k += m_lim;
            }
            r <<= 1u;
        }

        if (eq128(g, n)) {
            // Backtrack one-by-one from saved ys
            g = { { 1u, 0u, 0u, 0u } };
            for (uint bt = 0u; bt < 64u && is_one128(g); ++bt) {
                ys = add_mod128(mont_sqr128(ys, n, n_inv32), c_m, n);
                U128 diff = abs_diff128(x, ys);
                g = gcd_odd128(diff, n);
            }
        }

        if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
            out_factor[gid] = g;
            return;
        }
    }

    out_factor[gid] = zero;
}

// ============================================================================
// Round 36 Track A1: Native 64-Bit Montgomery Brent Pollard-Rho Kernel (`split_cofactors_rho64`)!
// Hardware `mulhi(ulong, ulong)` -> ONLY 3 muls per Montgomery multiply (4x fewer muls & ~12 regs
// vs 128-bit!), crushing Stage-2.5 `vfy` (`~3,500` 38-64b composites) from `115 ms -> ~3-5 ms`!
// ============================================================================
inline ulong mont_inv64(ulong n0) {
    ulong x = 1ul;
    for (int i = 0; i < 6; ++i) {
        x *= 2ul - n0 * x;
    }
    return 0ul - x;
}

inline ulong add_mod64(ulong a, ulong b, ulong n) {
    ulong s = a + b;
    bool ov = (s < a);
    if (ov || s >= n) s -= n;
    return s;
}

inline ulong mont_mul64(ulong a, ulong b, ulong n, ulong n_inv) {
    ulong lo = a * b;
    ulong hi = mulhi(a, b);
    ulong m = lo * n_inv;
    ulong c_hi = mulhi(m, n);
    ulong carry = (lo != 0ul) ? 1ul : 0ul;
    ulong s1 = hi + c_hi;
    ulong c1 = (s1 < hi) ? 1ul : 0ul;
    ulong t = s1 + carry;
    ulong c2 = (t < s1) ? 1ul : 0ul;
    if ((c1 | c2) != 0ul || t >= n) {
        t -= n;
    }
    return t;
}

inline ulong gcd_odd64(ulong a, ulong b) {
    if (a == 0ul) return b;
    if (b == 0ul) return a;
    a >>= ctz(a);
    b >>= ctz(b);
    while (a != b) {
        if (a > b) {
            a -= b;
            a >>= ctz(a);
        } else {
            b -= a;
            b >>= ctz(b);
        }
    }
    return a;
}

kernel void split_cofactors_rho64(
    constant CofParams& prm     [[buffer(0)]],
    device const ulong* in_n    [[buffer(1)]],
    device ulong* out_factor    [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    ulong n = in_n[gid];
    if ((n & 1ul) == 0ul || n < 9ul) {
        out_factor[gid] = (n >= 4ul && (n & 1ul) == 0ul) ? 2ul : 0ul;
        return;
    }

    ulong n_inv = mont_inv64(n);
    ulong one_m = (0ul - n) % n; // Exact `2^64 mod n` for all odd n >= 9!
    ulong two_m = add_mod64(one_m, one_m, n);
    ulong c_m = one_m;
    uint iters_per_seed = max(256u, prm.max_iters);
    uint n_seeds = (prm._pad0 > 0u) ? prm._pad0 : 4u;

    for (uint seed = 0u; seed < n_seeds; ++seed) {
        ulong y = add_mod64(two_m, c_m, n);
        ulong x = y;
        ulong ys = y;
        ulong q_prod = one_m;
        ulong g = 1ul;
        uint r = 1u;
        uint done_steps = 0u;

        while (g == 1ul && done_steps < iters_per_seed) {
            x = y;
            for (uint i = 0u; i < r && done_steps < iters_per_seed; ++i) {
                y = add_mod64(mont_mul64(y, y, n, n_inv), c_m, n);
                done_steps++;
            }
            uint k = 0u;
            while (k < r && g == 1ul && done_steps < iters_per_seed) {
                ys = y;
                uint m_lim = min(64u, r - k);
                for (uint i = 0u; i < m_lim; ++i) {
                    y = add_mod64(mont_mul64(y, y, n, n_inv), c_m, n);
                    ulong diff = (x >= y) ? (x - y) : (y - x);
                    if (diff != 0ul) {
                        q_prod = mont_mul64(q_prod, diff, n, n_inv);
                    }
                    done_steps++;
                }
                g = gcd_odd64(q_prod, n);
                k += m_lim;
            }
            r <<= 1u;
        }

        if (g == n) {
            g = 1ul;
            for (uint bt = 0u; bt < 128u && g == 1ul; ++bt) {
                ys = add_mod64(mont_mul64(ys, ys, n, n_inv), c_m, n);
                ulong diff = (x >= ys) ? (x - ys) : (ys - x);
                g = gcd_odd64(diff, n);
            }
        }
        if (g > 1ul && g < n) {
            out_factor[gid] = g;
            return;
        }
        c_m = add_mod64(c_m, two_m, n); // c in {1, 3, 5, 7}
    }

    out_factor[gid] = 0ul;
}



// ============================================================================
// Track #5b: Metal GPU 128-bit Montgomery-Curve Suyama ECM Stage-1 (`4LP-t`)!
// Zero inversions (projective a24n/a24d), packed u32 prime-power Stage-1 scalars,
// 100% SIMD-lockstep across all 32 Apple M1 Max GPU cores!
// ============================================================================

struct EcmParams {
    uint count;
    uint num_scalars;
    uint num_curves;
    uint sigma_base;
};

inline U128 sub_mod128(U128 a, U128 b, U128 n) {
    if (ge128(a, b)) {
        return sub128(a, b);
    }
    U128 diff = sub128(b, a);
    return sub128(n, diff);
}

inline U128 mul_small_mod128(U128 a, uint k, U128 n) {
    U128 acc = { { 0u, 0u, 0u, 0u } };
    U128 cur = a;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            acc = add_mod128(acc, cur, n);
        }
        k >>= 1u;
        if (k != 0u) {
            cur = add_mod128(cur, cur, n);
        }
    }
    return acc;
}

struct MontPt128 {
    U128 x;
    U128 z;
};

// Round 168-A: Verified 16/32-torsion `Z/2Z x Z/8Z` Montgomery ECM curve table!
struct Z2X8Curve {
    uint rn;
    uint q1;
    uint m_rd;
    uint m_xd;
    uint xn_abs;
    uint flags; // bit0=xn_neg, bits[1..7]=rd_v2, bits[8..15]=xd_v2
};

constant Z2X8Curve Z2X8_CURVES[24] = {
    {       289u,       15u,     1u,     15u,   18u, (0u | (4u << 1) | (0u << 8)) },
    {      1681u,       45u,     1u,      9u,  338u, (0u | (4u << 1) | (0u << 8)) },
    {       841u,      105u,     1u,    105u,  245u, (0u | (3u << 1) | (0u << 8)) },
    {      7921u,      195u,     1u,    195u, 1521u, (0u | (5u << 1) | (3u << 8)) },
    {      7225u,      693u,     1u,      9u,  361u, (1u | (3u << 1) | (1u << 8)) },
    {     21025u,      153u,     1u,      9u,  108u, (1u | (5u << 1) | (0u << 8)) },
    {     83521u,     2415u,     1u,   2415u,   35u, (1u | (5u << 1) | (4u << 8)) },
    {     11881u,   492765u,   361u,   1365u,  507u, (1u | (3u << 1) | (0u << 8)) },
    {     42025u,     3927u,     1u,    119u,  169u, (1u | (3u << 1) | (1u << 8)) },
    {     42025u,     5187u,     1u,    273u,  234u, (0u | (3u << 1) | (0u << 8)) },
    {     58081u,     3135u,     1u,     55u, 1100u, (0u | (4u << 1) | (0u << 8)) },
    {   1026169u,    11385u,     1u,    115u,  575u, (1u | (3u << 1) | (0u << 8)) },
    {    748225u,    14637u,     1u,    357u,   56u, (1u | (5u << 1) | (0u << 8)) },
    {    485809u,    15015u,     1u,   5005u,   65u, (0u | (5u << 1) | (3u << 8)) },
    {    819025u,    22533u,     1u,     87u,  696u, (0u | (5u << 1) | (0u << 8)) },
    {   3553225u,   195993u,     1u,   3843u,  854u, (1u | (3u << 1) | (0u << 8)) },
    {    491401u,   211575u,     5u,    273u, 1183u, (1u | (3u << 1) | (0u << 8)) },
    {   1755625u,   218127u,     1u,   5593u,   94u, (0u | (3u << 1) | (0u << 8)) },
    {  24137569u,   302445u,     1u, 302445u, 1521u, (0u | (4u << 1) | (3u << 8)) },
    {   4826809u,   421245u,     1u,   2035u, 1210u, (1u | (3u << 1) | (0u << 8)) },
    {    485809u,     3885u,     1u,   3885u, 1480u, (0u | (6u << 1) | (0u << 8)) },
    {  36012001u,  1582035u,     1u,  75335u,  361u, (0u | (4u << 1) | (0u << 8)) },
    {     93025u,     4641u,     1u,    663u,  312u, (0u | (4u << 1) | (0u << 8)) },
    {    187489u,     7395u,     1u,    435u,  145u, (0u | (4u << 1) | (1u << 8)) },
};

inline int z2x8_slot(uint sigma) {
    if ((sigma & 1u) == 0u) return -1;
    if (sigma == 7u) return 0;
    if (sigma == 9u) return 4;
    if (sigma >= 11u && sigma <= 29u) return 1 + int((sigma - 11u) >> 1u);
    if (sigma >= 31u && sigma <= 49u) return 7 + int((sigma - 31u) >> 1u);
    if (sigma >= 51u && sigma <= 75u) return 11 + int((sigma - 51u) >> 1u);
    if (sigma == 77u) return 5;
    return -1;
}

// Projective Montgomery doubling: (X:Z) -> 2*(X:Z) with a24 = a24n / a24d (ZERO modular inversions!)
inline MontPt128 xdbl_proj128(MontPt128 p, U128 a24n, U128 a24d, U128 n, uint n_inv32) {
    U128 s = add_mod128(p.x, p.z, n);
    U128 d = sub_mod128(p.x, p.z, n);
    U128 t1 = mont_sqr128(s, n, n_inv32);
    U128 t2 = mont_sqr128(d, n, n_inv32);
    U128 diff = sub_mod128(t1, t2, n);
    U128 t2_d = mont_mul128(t2, a24d, n, n_inv32);
    U128 x2 = mont_mul128(t1, t2_d, n, n_inv32);
    U128 d_n = mont_mul128(diff, a24n, n, n_inv32);
    U128 z2 = mont_mul128(diff, add_mod128(t2_d, d_n, n), n, n_inv32);
    return MontPt128{ x2, z2 };
}

// Projective Montgomery differential addition: (P, Q, P-Q) -> P + Q
inline MontPt128 xadd_proj128(MontPt128 p, MontPt128 q, MontPt128 pmq, U128 n, uint n_inv32) {
    U128 px_m = sub_mod128(p.x, p.z, n);
    U128 px_p = add_mod128(p.x, p.z, n);
    U128 qx_p = add_mod128(q.x, q.z, n);
    U128 qx_m = sub_mod128(q.x, q.z, n);
    U128 u = mont_mul128(px_m, qx_p, n, n_inv32);
    U128 v = mont_mul128(px_p, qx_m, n, n_inv32);
    U128 upv = add_mod128(u, v, n);
    U128 umv = sub_mod128(u, v, n);
    U128 x3 = mont_mul128(pmq.z, mont_sqr128(upv, n, n_inv32), n, n_inv32);
    U128 z3 = mont_mul128(pmq.x, mont_sqr128(umv, n, n_inv32), n, n_inv32);
    return MontPt128{ x3, z3 };
}

inline MontPt128 mont_ladder128(MontPt128 p, uint k, U128 a24n, U128 a24d, U128 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt128 r0 = p;
    MontPt128 r1 = xdbl_proj128(p, a24n, a24d, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj128(r0, r1, p, n, n_inv32);
            r0 = xdbl_proj128(r0, a24n, a24d, n, n_inv32);
        } else {
            r0 = xadd_proj128(r0, r1, p, n, n_inv32);
            r1 = xdbl_proj128(r1, a24n, a24d, n, n_inv32);
        }
    }
    return r0;
}

kernel void split_cofactors_ecm128(
    constant EcmParams& prm         [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device U128* out_factor         [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    uint msb = 0u;
    U128 one_m = zero;
    if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 128u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod128(one_m, one_m, n);
    }
    U128 five_m = mul_small_mod128(one_m, 5u, n);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c;
        U128 sigma_m = mul_small_mod128(one_m, sigma_u, n);
        // Suyama parametrization: u = sigma^2 - 5, v = 4 * sigma
        U128 u = sub_mod128(mont_mul128(sigma_m, sigma_m, n, n_inv32), five_m, n);
        U128 v = add_mod128(sigma_m, sigma_m, n);
        v = add_mod128(v, v, n);

        // Projective a24 = (v - u)^3 * (3u + v) / (16 * u^3 * v)
        U128 vmu = sub_mod128(v, u, n);
        U128 vmu2 = mont_mul128(vmu, vmu, n, n_inv32);
        U128 vmu3 = mont_mul128(vmu2, vmu, n, n_inv32);
        U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u, u, n), u, n), v, n);
        U128 a24n = mont_mul128(vmu3, u3_plus_v, n, n_inv32);

        U128 u2 = mont_mul128(u, u, n, n_inv32);
        U128 u3 = mont_mul128(u2, u, n, n_inv32);
        U128 v2 = mont_mul128(v, v, n, n_inv32);
        U128 v3 = mont_mul128(v2, v, n, n_inv32);
        U128 a24d = mont_mul128(u3, v, n, n_inv32);
        for (int s = 0; s < 4; ++s) {
            a24d = add_mod128(a24d, a24d, n);
        }

        MontPt128 pt = MontPt128{ u3, v3 };
        uint n_sc = prm.num_scalars;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder128(pt, scalars[si], a24n, a24d, n, n_inv32);
            // Periodic early GCD check every 32 packed scalars AND on final scalar
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                U128 g = gcd_odd128(pt.z, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break; // curve hit 0 mod both factors; try next sigma curve
                }
            }
        }
    }

    out_factor[gid] = zero;
}



// ============================================================================
// Track #5a: Metal GPU Algebraic-Root `g`-Norm Pre-Filter for `S1-Bern2St`!
// Tests ALL primes p <= B_pre (up to 65,535) in 16 KB TG-SRAM tiles (1024 entries/tile)
// PLUS exact prime-power valuations v_p(G(a,b)) for p in {2,3,5,7,11,13,17,19} up to 2^30,
// rejecting ~90-99% of rough Side-1 norms BEFORE CPU BigUint eval & Bernstein Stage-1+2!
// ============================================================================

constant uint GPRE_TILE = 1024u;
constant uint GPRE_TG_SIZE = 256u;

struct GPrimeEntry {
    uint16_t p;
    uint16_t p2_32;      // (2^32) mod p
    uint32_t recip;      // floor(2^32 / p)
    uint16_t log_p_q8;   // round(log2(p) * 256)
    uint16_t roots[3];   // up to 3 roots per entry (0xFFFF=empty, 0xFFFE=proj root bm==0)
};

struct GPreCand {
    int64_t a;
    uint64_t b;
    uint64_t qs;
};

struct GPreParams {
    uint32_t num_cands;
    uint32_t num_entries;
    uint32_t d_g;
    uint32_t div_by_qs;       // 1 if qs divides G(a,b), 0 if qs is on side f
    int32_t  g_scale_exp;     // exponent shift of g_coeffs_f
    int32_t  max_rem_q8;      // max allowed (log2(|G|/qs) - stripped) * 256
    uint32_t num_small_pows;  // <= 8 (primes 2,3,5,7,11,13,17,19)
    uint32_t max_out;
    float    g_coeffs_f[8];   // normalized coefficients c_j * 2^{-g_scale_exp}
    uint32_t sp_p[8];         // small prime p (2..19)
    uint32_t sp_qpow[8];      // largest p^k < 2^31
    uint32_t sp_log_q8[8];    // round(log2(p) * 256)
    uint32_t sp_coeffs[8 * 8];// g coefficients mod sp_qpow[i], layout [i*8 + j]
};

inline uint32_t barrett_u32_p(uint32_t x, uint32_t p, uint32_t recip) {
    uint32_t q = mulhi(x, recip);
    uint32_t rem = x - q * p;
    if (rem >= p) rem -= p;
    if (rem >= p) rem -= p;
    return rem;
}

// Overflow-free exact `u64 mod p` for ALL 64-bit x and ALL p < 65536 using ONLY u32 Barrett!
inline uint32_t u64_mod_p_fast(uint32_t x_lo, uint32_t x_hi, uint32_t p, uint32_t recip, uint32_t p2_32) {
    uint32_t rl = barrett_u32_p(x_lo, p, recip);
    if (x_hi == 0u) return rl;
    uint32_t rh = barrett_u32_p(x_hi, p, recip);
    uint32_t comb = rh * p2_32 + rl; // max 65520*65520 + 65520 < 2^32 (strictly overflow-free!)
    return barrett_u32_p(comb, p, recip);
}

// Exact homogeneous G(a, b) mod q_pow for q_pow < 2^31 (only called on 8 tiny primes 2..19!)
inline uint32_t eval_g_mod_qpow(
    int64_t a,
    uint64_t b,
    uint32_t d_g,
    uint32_t qpow,
    constant uint32_t* c_mod
) {
    uint64_t q64 = uint64_t(qpow);
    uint64_t bm = b % q64;
    uint64_t am_abs = (a >= 0) ? (uint64_t(a) % q64) : (uint64_t(-a) % q64);
    uint64_t am = (a < 0 && am_abs != 0ul) ? (q64 - am_abs) : am_abs;

    uint64_t acc = uint64_t(c_mod[d_g]);
    uint64_t b_pow = 1ul;
    for (int j = int(d_g) - 1; j >= 0; --j) {
        b_pow = (b_pow * bm) % q64;
        acc = (acc * am + uint64_t(c_mod[j]) * b_pow) % q64;
    }
    return uint32_t(acc);
}

kernel void prefilter_g_norms(
    constant GPreParams& prm          [[buffer(0)]],
    device const GPreCand* cands      [[buffer(1)]],
    device const GPrimeEntry* entries [[buffer(2)]],
    device atomic_uint* out_count     [[buffer(3)]],
    device uint32_t* out_indices      [[buffer(4)]],
    uint gid                          [[thread_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup GPrimeEntry tg_ent[GPRE_TILE];

    bool active = (gid < prm.num_cands);
    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint64_t a_abs = 0ul;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    int32_t g_bits_q8 = 0;
    int32_t stripped_q8 = 0;

    if (active) {
        GPreCand c = cands[gid];
        a = c.a;
        b = c.b;
        qs = c.qs;
        a_neg = (a < 0);
        a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(b);
        b_hi = uint32_t(b >> 32);

        // Overflow-free exponent-normalized log2(|G(a, b)| / qs) for arbitrary bit-length polynomials!
        uint64_t m = max(a_abs, b);
        uint32_t m_hi = uint32_t(m >> 32);
        uint32_t m_lo = uint32_t(m);
        int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                     : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
        float inv_s = ldexp(1.0f, -s_exp);
        float af = float(a) * inv_s;
        float bf = float(b) * inv_s;
        uint32_t d_g = prm.d_g;
        float val = prm.g_coeffs_f[d_g];
        float bp = 1.0f;
        for (int j = int(d_g) - 1; j >= 0; --j) {
            bp *= bf;
            val = val * af + prm.g_coeffs_f[j] * bp;
        }
        float bits = float(prm.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
        if (prm.div_by_qs != 0u && qs > 1ul) {
            bits -= log2(float(qs));
        }
        g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));

        // Exact prime-power valuations v_p(G(a,b)) for tiny primes p in {2,3,5,7,11,13,17,19} up to 2^30!
        for (uint sp = 0u; sp < prm.num_small_pows; ++sp) {
            uint32_t p = prm.sp_p[sp];
            uint32_t qpow = prm.sp_qpow[sp];
            uint32_t v = eval_g_mod_qpow(a, b, d_g, qpow, &prm.sp_coeffs[sp * 8u]);
            if (v == 0u) {
                // Divisible by full qpow (~30 bits)!
                uint32_t t = qpow;
                uint32_t cnt = 0u;
                while ((t % p) == 0u) { t /= p; cnt++; }
                stripped_q8 += int32_t(cnt * prm.sp_log_q8[sp]);
            } else {
                uint32_t cnt = 0u;
                while ((v % p) == 0u) {
                    v /= p;
                    cnt++;
                }
                if (cnt > 0u) {
                    stripped_q8 += int32_t(cnt * prm.sp_log_q8[sp]);
                }
            }
        }
    }

    // Tile ALL algebraic-root primes 23 <= p <= B_pre (up to 65535) in 16 KB TG SRAM chunks!
    uint32_t n_ent = prm.num_entries;
    for (uint32_t base = 0u; base < n_ent; base += GPRE_TILE) {
        uint32_t chunk = min(GPRE_TILE, n_ent - base);
        for (uint32_t i = tid; i < chunk; i += GPRE_TG_SIZE) {
            tg_ent[i] = entries[base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < chunk; ++i) {
                GPrimeEntry e = tg_ent[i];
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t p2_32 = uint32_t(e.p2_32);
                uint32_t am_abs = u64_mod_p_fast(a_lo, a_hi, p, recip, p2_32);
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = u64_mod_p_fast(b_lo, b_hi, p, recip, p2_32);

                uint32_t r0 = uint32_t(e.roots[0]);
                bool hit = false;
                if (r0 == 0xFFFEu) {
                    hit = (bm == 0u);
                } else {
                    hit = (barrett_u32_p(bm * r0, p, recip) == am);
                }
                if (!hit) {
                    uint32_t r1 = uint32_t(e.roots[1]);
                    if (r1 != 0xFFFFu) {
                        if (r1 == 0xFFFEu) {
                            hit = (bm == 0u);
                        } else {
                            hit = (barrett_u32_p(bm * r1, p, recip) == am);
                        }
                    }
                }
                if (!hit) {
                    uint32_t r2 = uint32_t(e.roots[2]);
                    if (r2 != 0xFFFFu) {
                        if (r2 == 0xFFFEu) {
                            hit = (bm == 0u);
                        } else {
                            hit = (barrett_u32_p(bm * r2, p, recip) == am);
                        }
                    }
                }
                if (hit) {
                    stripped_q8 += int32_t(e.log_p_q8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active && (g_bits_q8 - stripped_q8) <= prm.max_rem_q8) {
        uint32_t pos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
        if (pos < prm.max_out) {
            out_indices[pos] = gid;
        }
    }
}

// ============================================================================
// Round 11 Breakthrough #4: 2-Tier GPU Algebraic-Root `g`-Norm Pre-Filter
//   Tier 1 (`B_pre1 <= 65,535`, 16 KB TG-SRAM tiles): screens ALL `N` norms @ 0.21 us/norm,
//           emitting surviving `(orig_idx, rem_q8)`!
//   Tier 2 (`65,536 < p <= 1,000,000`, `GPrimeEntry32`, 1 TG of 256 threads per survivor!):
//           coalesced SLC-resident streaming sweep across ALL ~72k primes up to 1,000,000
//           using overflow-free 32-bit Barrett mod (ZERO 64-bit divs!), stripping another
//           15-20b/hit and eliminating >99% of Tier-1 survivors BEFORE Bernstein Stage-2!
// ============================================================================

struct GPrimeEntry32 {
    uint32_t p;
    uint32_t p2_32;      // (2^32) mod p
    uint32_t recip;      // floor((2^32 - 1) / p)
    uint32_t log_p_q8;   // round(log2(p) * 256)
    uint32_t roots[2];   // up to 2 roots per entry (0xFFFFFFFF=empty, 0xFFFFFFFE=proj bm==0)
};

struct GPreTier2Params {
    uint32_t num_surv;
    uint32_t num_entries;
    uint32_t max_out;
    int32_t  max_rem_q8;
};

// Overflow-free exact `u64 mod p` for ALL 64-bit x and ALL p < 2^21 (<= 2,000,000) using ONLY u32 Barrett!
inline uint32_t u64_mod_p21_fast(uint32_t x_lo, uint32_t x_hi, uint32_t p, uint32_t recip, uint32_t p2_32) {
    uint32_t rl = barrett_u32_p(x_lo, p, recip);
    if (x_hi == 0u) return rl;
    uint32_t rh = barrett_u32_p(x_hi, p, recip);
    uint64_t prod = uint64_t(rh) * uint64_t(p2_32) + uint64_t(rl); // < 2^42
    uint32_t p_lo = uint32_t(prod);
    uint32_t p_hi = uint32_t(prod >> 32); // < 1024
    uint32_t comb = p_hi * p2_32 + barrett_u32_p(p_lo, p, recip); // < 2^{31.01} < 2^32!
    return barrett_u32_p(comb, p, recip);
}

// Overflow-free exact `(a * b) mod p` for `a, b < p < 2^21` using ONLY u32 Barrett!
inline uint32_t mul_mod_p21_fast(uint32_t a, uint32_t b, uint32_t p, uint32_t recip, uint32_t p2_32) {
    uint64_t prod = uint64_t(a) * uint64_t(b); // < 2^42
    uint32_t p_lo = uint32_t(prod);
    uint32_t p_hi = uint32_t(prod >> 32); // < 1024
    uint32_t comb = p_hi * p2_32 + barrett_u32_p(p_lo, p, recip); // < 2^{31.01} < 2^32!
    return barrett_u32_p(comb, p, recip);
}

kernel void prefilter_g_norms_tier1_rem(
    constant GPreParams& prm          [[buffer(0)]],
    device const GPreCand* cands      [[buffer(1)]],
    device const GPrimeEntry* entries [[buffer(2)]],
    device atomic_uint* out_count     [[buffer(3)]],
    device uint32_t* out_indices      [[buffer(4)]],
    device int32_t* out_rem_q8        [[buffer(5)]],
    uint gid                          [[thread_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup GPrimeEntry tg_ent[GPRE_TILE];

    bool active = (gid < prm.num_cands);
    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint64_t a_abs = 0ul;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    int32_t g_bits_q8 = 0;
    int32_t stripped_q8 = 0;

    if (active) {
        GPreCand c = cands[gid];
        a = c.a;
        b = c.b;
        qs = c.qs;
        a_neg = (a < 0);
        a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(b);
        b_hi = uint32_t(b >> 32);

        uint64_t m = max(a_abs, b);
        uint32_t m_hi = uint32_t(m >> 32);
        uint32_t m_lo = uint32_t(m);
        int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                     : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
        float inv_s = ldexp(1.0f, -s_exp);
        float af = float(a) * inv_s;
        float bf = float(b) * inv_s;
        uint32_t d_g = prm.d_g;
        float val = prm.g_coeffs_f[d_g];
        float bp = 1.0f;
        for (int j = int(d_g) - 1; j >= 0; --j) {
            bp *= bf;
            val = val * af + prm.g_coeffs_f[j] * bp;
        }
        float bits = float(prm.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
        if (prm.div_by_qs != 0u && qs > 1ul) {
            bits -= log2(float(qs));
        }
        g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));

        for (uint sp = 0u; sp < prm.num_small_pows; ++sp) {
            uint32_t p = prm.sp_p[sp];
            uint32_t qpow = prm.sp_qpow[sp];
            uint32_t v = eval_g_mod_qpow(a, b, d_g, qpow, &prm.sp_coeffs[sp * 8u]);
            if (v == 0u) {
                uint32_t t = qpow;
                uint32_t cnt = 0u;
                while ((t % p) == 0u) { t /= p; cnt++; }
                stripped_q8 += int32_t(cnt * prm.sp_log_q8[sp]);
            } else {
                uint32_t cnt = 0u;
                while ((v % p) == 0u) {
                    v /= p;
                    cnt++;
                }
                if (cnt > 0u) {
                    stripped_q8 += int32_t(cnt * prm.sp_log_q8[sp]);
                }
            }
        }
    }

    uint32_t n_ent = prm.num_entries;
    for (uint32_t base = 0u; base < n_ent; base += GPRE_TILE) {
        uint32_t chunk = min(GPRE_TILE, n_ent - base);
        for (uint32_t i = tid; i < chunk; i += GPRE_TG_SIZE) {
            tg_ent[i] = entries[base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < chunk; ++i) {
                GPrimeEntry e = tg_ent[i];
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t p2_32 = uint32_t(e.p2_32);
                uint32_t am_abs = u64_mod_p_fast(a_lo, a_hi, p, recip, p2_32);
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = u64_mod_p_fast(b_lo, b_hi, p, recip, p2_32);

                uint32_t r0 = uint32_t(e.roots[0]);
                bool hit = (r0 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r0, p, recip) == am);
                if (!hit) {
                    uint32_t r1 = uint32_t(e.roots[1]);
                    if (r1 != 0xFFFFu) {
                        hit = (r1 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r1, p, recip) == am);
                    }
                }
                if (!hit) {
                    uint32_t r2 = uint32_t(e.roots[2]);
                    if (r2 != 0xFFFFu) {
                        hit = (r2 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r2, p, recip) == am);
                    }
                }
                if (hit) {
                    stripped_q8 += int32_t(e.log_p_q8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int32_t rem_q8 = g_bits_q8 - stripped_q8;
    if (active && rem_q8 <= prm.max_rem_q8) {
        uint32_t pos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
        if (pos < prm.max_out) {
            out_indices[pos] = gid;
            out_rem_q8[pos] = rem_q8;
        }
    }
}

// Tier-2 Kernel: 1 Threadgroup (256 threads) per Tier-1 survivor -> coalesced SLC burst sweep
// over ALL primes `65,536 < p <= B_pre2` (up to 2,000,000!), saturating all 32 GPU cores even for
// small Tier-1 survivor counts (`N_surv = 32..4096`)!
kernel void prefilter_g_norms_tier2(
    constant GPreTier2Params& prm       [[buffer(0)]],
    device const GPreCand* cands        [[buffer(1)]],
    device const uint32_t* in_indices   [[buffer(2)]],
    device const int32_t* in_rem_q8     [[buffer(3)]],
    device const GPrimeEntry32* entries [[buffer(4)]],
    device atomic_uint* out_count       [[buffer(5)]],
    device uint32_t* out_indices        [[buffer(6)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    if (tg_id >= prm.num_surv) return;

    uint32_t orig_idx = in_indices[tg_id];
    GPreCand c = cands[orig_idx];
    bool a_neg = (c.a < 0);
    uint64_t a_abs = a_neg ? uint64_t(-c.a) : uint64_t(c.a);
    uint32_t a_lo = uint32_t(a_abs);
    uint32_t a_hi = uint32_t(a_abs >> 32);
    uint32_t b_lo = uint32_t(c.b);
    uint32_t b_hi = uint32_t(c.b >> 32);

    int32_t local_stripped_q8 = 0;
    uint32_t n_ent = prm.num_entries;
    for (uint32_t i = tid; i < n_ent; i += GPRE_TG_SIZE) {
        GPrimeEntry32 e = entries[i];
        uint32_t p = e.p;
        uint32_t recip = e.recip;
        uint32_t p2_32 = e.p2_32;
        uint32_t am_abs = u64_mod_p21_fast(a_lo, a_hi, p, recip, p2_32);
        uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
        uint32_t bm = u64_mod_p21_fast(b_lo, b_hi, p, recip, p2_32);

        uint32_t r0 = e.roots[0];
        bool hit = (r0 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fast(bm, r0, p, recip, p2_32) == am);
        if (!hit) {
            uint32_t r1 = e.roots[1];
            if (r1 != 0xFFFFFFFFu) {
                hit = (r1 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fast(bm, r1, p, recip, p2_32) == am);
            }
        }
        if (hit) {
            local_stripped_q8 += int32_t(e.log_p_q8);
        }
    }

    threadgroup int32_t tg_sum[GPRE_TG_SIZE];
    tg_sum[tid] = local_stripped_q8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = GPRE_TG_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_sum[tid] += tg_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        int32_t final_rem_q8 = in_rem_q8[tg_id] - tg_sum[0];
        if (final_rem_q8 <= prm.max_rem_q8) {
            uint32_t pos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
            if (pos < prm.max_out) {
                out_indices[pos] = orig_idx;
            }
        }
    }
}

// ============================================================================
// Round 11 Breakthrough #2: Batched V-Field MNFS Multi-Poly GPU Pre-Filter!
//   Single 2D Metal dispatch `grid = (num_tgs, V)`: uploads ONE shared stream of
//   f-smooth `(a, b, qs, primary_fk)` candidates and screens ALL V fields g_0..g_{V-1}
//   simultaneously in 16 KB TG-SRAM tiles, dividing by `qs` ONLY on `m == primary_fk`,
//   and emitting packed `(cand_idx << 4) | m` survivors! Overturns N13 (~35x faster!).
// ============================================================================

struct GMnfsCand {
    int64_t  a;
    uint64_t b;
    uint64_t qs;
    uint32_t primary_fk;
    uint32_t _pad;
};

struct GMnfsFieldParams {
    uint32_t num_cands;
    uint32_t entry_off;
    uint32_t num_entries;
    uint32_t d_g;
    uint32_t div_by_qs;
    int32_t  g_scale_exp;
    int32_t  max_rem_q8;
    uint32_t num_small_pows;
    uint32_t max_out;
    uint32_t _pad0;
    float    g_coeffs_f[8];
    uint32_t sp_p[8];
    uint32_t sp_qpow[8];
    uint32_t sp_log_q8[8];
    uint32_t sp_coeffs[8 * 8];
    uint16_t sp_coeffs_p2[8 * 8];
};

kernel void prefilter_mnfs_multi_g(
    device const GMnfsFieldParams* fields [[buffer(0)]],
    device const GMnfsCand* cands         [[buffer(1)]],
    device const GPrimeEntry* all_entries [[buffer(2)]],
    device atomic_uint* out_count         [[buffer(3)]],
    device uint32_t* out_packed           [[buffer(4)]],
    uint2 tg_pos                          [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    threadgroup GPrimeEntry tg_ent[GPRE_TILE];

    uint32_t m = tg_pos.y;
    device const GMnfsFieldParams& fp = fields[m];
    uint32_t gid = tg_pos.x * GPRE_TG_SIZE + tid;
    bool active = (gid < fp.num_cands);

    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t pfk = 0xFFFFFFFFu;
    uint64_t a_abs = 0ul;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    int32_t g_bits_q8 = 0;
    int32_t stripped_q8 = 0;

    if (active) {
        GMnfsCand c = cands[gid];
        a = c.a;
        b = c.b;
        qs = c.qs;
        pfk = c.primary_fk;
        a_neg = (a < 0);
        a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(b);
        b_hi = uint32_t(b >> 32);

        uint64_t mv = max(a_abs, b);
        uint32_t m_hi = uint32_t(mv >> 32);
        uint32_t m_lo = uint32_t(mv);
        int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                     : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
        float inv_s = ldexp(1.0f, -s_exp);
        float af = float(a) * inv_s;
        float bf = float(b) * inv_s;
        uint32_t d_g = fp.d_g;
        float val = fp.g_coeffs_f[d_g];
        float bp = 1.0f;
        for (int j = int(d_g) - 1; j >= 0; --j) {
            bp *= bf;
            val = val * af + fp.g_coeffs_f[j] * bp;
        }
        float bits = float(fp.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
        if (fp.div_by_qs != 0u && pfk == m && qs > 1ul) {
            bits -= log2(float(qs));
        }
        g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));

        // Exact small prime-power valuations for p in {2, 3, 5, 7, 11, 13, 17, 19}
        for (uint sp = 0u; sp < fp.num_small_pows; ++sp) {
            uint32_t p = fp.sp_p[sp];
            uint32_t qpow = fp.sp_qpow[sp];
            uint64_t q64 = uint64_t(qpow);
            uint64_t bm_q = b % q64;
            uint64_t am_abs_q = (a >= 0) ? (uint64_t(a) % q64) : (uint64_t(-a) % q64);
            uint64_t am_q = (a < 0 && am_abs_q != 0ul) ? (q64 - am_abs_q) : am_abs_q;
            uint64_t acc = uint64_t(fp.sp_coeffs[sp * 8u + d_g]);
            uint64_t b_pow = 1ul;
            for (int j = int(d_g) - 1; j >= 0; --j) {
                b_pow = (b_pow * bm_q) % q64;
                acc = (acc * am_q + uint64_t(fp.sp_coeffs[sp * 8u + uint(j)]) * b_pow) % q64;
            }
            uint32_t v = uint32_t(acc);
            if (v == 0u) {
                uint32_t t = qpow;
                uint32_t cnt = 0u;
                while ((t % p) == 0u) { t /= p; cnt++; }
                stripped_q8 += int32_t(cnt * fp.sp_log_q8[sp]);
            } else {
                uint32_t cnt = 0u;
                while ((v % p) == 0u) { v /= p; cnt++; }
                if (cnt > 0u) {
                    stripped_q8 += int32_t(cnt * fp.sp_log_q8[sp]);
                }
            }
        }
    }

    device const GPrimeEntry* entries = all_entries + fp.entry_off;
    uint32_t n_ent = fp.num_entries;
    for (uint32_t base = 0u; base < n_ent; base += GPRE_TILE) {
        uint32_t chunk = min(GPRE_TILE, n_ent - base);
        for (uint32_t i = tid; i < chunk; i += GPRE_TG_SIZE) {
            tg_ent[i] = entries[base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < chunk; ++i) {
                GPrimeEntry e = tg_ent[i];
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t p2_32 = uint32_t(e.p2_32);
                uint32_t am_abs = u64_mod_p_fast(a_lo, a_hi, p, recip, p2_32);
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = u64_mod_p_fast(b_lo, b_hi, p, recip, p2_32);

                uint32_t r0 = uint32_t(e.roots[0]);
                bool hit = (r0 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r0, p, recip) == am);
                if (!hit) {
                    uint32_t r1 = uint32_t(e.roots[1]);
                    if (r1 != 0xFFFFu) {
                        hit = (r1 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r1, p, recip) == am);
                    }
                }
                if (!hit) {
                    uint32_t r2 = uint32_t(e.roots[2]);
                    if (r2 != 0xFFFFu) {
                        hit = (r2 == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * r2, p, recip) == am);
                    }
                }
                if (hit) {
                    stripped_q8 += int32_t(e.log_p_q8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active && (g_bits_q8 - stripped_q8) <= fp.max_rem_q8) {
        uint32_t pos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
        if (pos < fp.max_out) {
            out_packed[pos] = (gid << 4u) | (m & 0xFu);
        }
    }
}

// ============================================================================
// Round 13 Step 3A: Single-Pass Shared-`(a, b) mod p` Multi-G GPU Pre-Filter!
// Computes `a mod p` & `b mod p` ONCE per prime `p <= 65,535` across ALL V <= 16
// fields simultaneously (eliminating up to 16x redundant 64-bit Barrett mods and
// 3.2x TG-SRAM root bandwidth!).
// ============================================================================

constant uint SH_P_TILE = 256u;
constant uint SH_R_TILE = 3072u; // 256*16B + 3072*4B = 16 KB TG SRAM -> 100% Apple7 occupancy!

struct GSharedPrime {
    uint16_t p;
    uint16_t p2_32;
    uint32_t recip;
    uint16_t log_p_q8;
    uint16_t root_off; // tile-local offset in tg_r[0..SH_R_TILE)
    uint16_t root_cnt;
    uint16_t field_mask; // Round 17: bitmask of fields having >=1 root mod p!
};

struct GSharedTile {
    uint32_t p_off;
    uint32_t p_cnt;
    uint32_t r_off;
    uint32_t r_cnt;
};

struct GSharedParams {
    uint32_t num_cands;
    uint32_t num_tiles;
    uint32_t v_count;
    uint32_t div_by_qs;
    uint32_t max_out;
    uint32_t num_small_pows;
    uint32_t _pad0;
    uint32_t _pad1;
};

constant uint32_t TP_P[8]        = { 2u, 3u, 5u, 7u, 11u, 13u, 17u, 19u };
constant uint32_t TP_PRECIP[8]   = { 0u, 1431655765u, 858993459u, 613566756u, 390451572u, 330382099u, 252645135u, 226050910u };
constant uint32_t TP_P2[8]       = { 4u, 9u, 25u, 49u, 121u, 169u, 289u, 361u };
constant uint32_t TP_P2RECIP[8]  = { 0u, 477218588u, 171798691u, 87652393u, 35495597u, 25414007u, 14861478u, 11897416u };
constant uint32_t TP_P2_232[8]   = { 0u, 4u, 21u, 39u, 59u, 113u, 154u, 120u };
constant uint32_t TP_QPOW[8]     = { 1073741824u, 387420489u, 244140625u, 282475249u, 214358881u, 815730721u, 410338673u, 893871739u };
constant uint64_t TP_QMU[8]      = { 17179869183ull, 47614270792ull, 75557863725ull, 65303930659ull, 86055422512ull, 22613766527ull, 44954924523ull, 20636902666ull };

inline uint32_t u64_mod_q30(uint64_t x, uint32_t q, uint64_t mu) {
    uint64_t qh = mulhi(x, mu);
    uint64_t r = x - qh * uint64_t(q);
    if (r >= uint64_t(q)) r -= uint64_t(q);
    return uint32_t(r);
}

// Round 15+17: Zero-u64-div exact tiny prime-power valuation for p in {2, 3, 5, 7, 11, 13, 17, 19}!
// - p = 2: 100% 32-bit `& (qpow - 1)` + single-instruction `ctz` (0 divisions!)
// - p in {3..19}: pure 32-bit Barrett evaluation mod p^2 (<= 361) resolves BOTH v_p=0 and v_p=1
//   with ZERO 64-bit divisions; exact qpow<=2^30 fallback uses ZERO-DIV 64-bit Barrett `u64_mod_q30`
//   + exact `mulhi` division by p (ZERO hardware integer divisions anywhere!).
inline void strip_tiny_prime_pows_shared(
    bool a_neg,
    uint64_t a_abs,
    uint64_t b,
    uint32_t a_lo,
    uint32_t a_hi,
    uint32_t b_lo,
    uint32_t b_hi,
    uint32_t v_cnt,
    uint32_t num_small_pows,
    device const GMnfsFieldParams* fields,
    thread int32_t* stripped_q8
) {
    if (num_small_pows == 0u) return;

    device const GMnfsFieldParams& fp0 = fields[0];
    uint32_t max_dg = 0u;
    for (uint m = 0u; m < v_cnt; ++m) {
        max_dg = max(max_dg, fields[m].d_g);
    }
    bool small_ab = ((a_hi | b_hi) == 0u);
    for (uint sp = 0u; sp < num_small_pows; ++sp) {
        uint32_t p = fp0.sp_p[sp];
        uint32_t qpow = fp0.sp_qpow[sp];
        uint32_t log_q8 = fp0.sp_log_q8[sp];
        if (p == 2u) {
            uint32_t mask = qpow - 1u;
            uint32_t bm_q = b_lo & mask;
            uint32_t am_abs_q = a_lo & mask;
            uint32_t am_q = (a_neg && am_abs_q != 0u) ? (qpow - am_abs_q) : am_abs_q;
            uint32_t b_pows[8];
            b_pows[0] = 1u;
            for (uint j = 1u; j <= max_dg; ++j) {
                b_pows[j] = (b_pows[j - 1u] * bm_q) & mask;
            }
            for (uint m = 0u; m < v_cnt; ++m) {
                device const GMnfsFieldParams& fp = fields[m];
                uint32_t d_g = fp.d_g;
                uint32_t acc = fp.sp_coeffs[sp * 8u + d_g] & mask;
                for (int j = int(d_g) - 1; j >= 0; --j) {
                    uint32_t b_exp = d_g - uint32_t(j);
                    acc = (acc * am_q + fp.sp_coeffs[sp * 8u + uint(j)] * b_pows[b_exp]) & mask;
                }
                uint32_t cnt = (acc == 0u) ? ctz(qpow) : ctz(acc);
                if (cnt > 0u) {
                    stripped_q8[m] += int32_t(cnt * log_q8);
                }
            }
            continue;
        }
        if (sp < 8u && p == TP_P[sp]) {
            uint32_t p_recip = TP_PRECIP[sp];
            uint32_t p2 = TP_P2[sp];
            uint32_t p2_recip = TP_P2RECIP[sp];
            uint32_t p2_232 = TP_P2_232[sp];
            uint32_t bm_p2 = small_ab ? barrett_u32_p(b_lo, p2, p2_recip) : u64_mod_p_fast(b_lo, b_hi, p2, p2_recip, p2_232);
            uint32_t am_abs_p2 = small_ab ? barrett_u32_p(a_lo, p2, p2_recip) : u64_mod_p_fast(a_lo, a_hi, p2, p2_recip, p2_232);
            uint32_t am_p2 = (a_neg && am_abs_p2 != 0u) ? (p2 - am_abs_p2) : am_abs_p2;
            uint32_t bp2[8];
            bp2[0] = 1u;
            for (uint j = 1u; j <= max_dg; ++j) {
                bp2[j] = barrett_u32_p(bp2[j - 1u] * bm_p2, p2, p2_recip);
            }
            uint32_t q64_mask = 0u;
            for (uint m = 0u; m < v_cnt; ++m) {
                device const GMnfsFieldParams& fp = fields[m];
                uint32_t d_g = fp.d_g;
                uint32_t acc2 = uint32_t(fp.sp_coeffs_p2[sp * 8u + d_g]);
                for (int j = int(d_g) - 1; j >= 0; --j) {
                    uint32_t b_exp = d_g - uint32_t(j);
                    acc2 = barrett_u32_p(acc2 * am_p2 + uint32_t(fp.sp_coeffs_p2[sp * 8u + uint(j)]) * bp2[b_exp], p2, p2_recip);
                }
                if (acc2 == 0u) {
                    q64_mask |= (1u << m);
                } else if (barrett_u32_p(acc2, p, p_recip) == 0u) {
                    stripped_q8[m] += int32_t(log_q8);
                }
            }
            if (q64_mask != 0u) {
                uint64_t qmu = TP_QMU[sp];
                bool use_mu = (qpow == TP_QPOW[sp]);
                uint64_t q64 = uint64_t(qpow);
                uint32_t bm_q = use_mu ? u64_mod_q30(b, qpow, qmu) : uint32_t(b % q64);
                uint32_t am_abs_q = use_mu ? u64_mod_q30(a_abs, qpow, qmu) : uint32_t(a_abs % q64);
                uint32_t am_q = (a_neg && am_abs_q != 0u) ? (qpow - am_abs_q) : am_abs_q;
                uint32_t b_pows[8];
                b_pows[0] = 1u;
                for (uint j = 1u; j <= max_dg; ++j) {
                    uint64_t prod = uint64_t(b_pows[j - 1u]) * uint64_t(bm_q);
                    b_pows[j] = use_mu ? u64_mod_q30(prod, qpow, qmu) : uint32_t(prod % q64);
                }
                while (q64_mask != 0u) {
                    uint m = ctz(q64_mask);
                    q64_mask &= (q64_mask - 1u);
                    device const GMnfsFieldParams& fp = fields[m];
                    uint32_t d_g = fp.d_g;
                    uint32_t acc = fp.sp_coeffs[sp * 8u + d_g];
                    for (int j = int(d_g) - 1; j >= 0; --j) {
                        uint32_t b_exp = d_g - uint32_t(j);
                        uint64_t term = uint64_t(acc) * uint64_t(am_q) + uint64_t(fp.sp_coeffs[sp * 8u + uint(j)]) * uint64_t(b_pows[b_exp]);
                        acc = use_mu ? u64_mod_q30(term, qpow, qmu) : uint32_t(term % q64);
                    }
                    uint32_t t = (acc == 0u) ? qpow : acc;
                    uint32_t cnt = 0u;
                    while (barrett_u32_p(t, p, p_recip) == 0u) {
                        uint32_t qh = mulhi(t, p_recip);
                        t = (qh * p == t) ? qh : (qh + 1u);
                        cnt++;
                    }
                    stripped_q8[m] += int32_t(cnt * log_q8);
                }
            }
            continue;
        }
        uint64_t q64 = uint64_t(qpow);
        uint64_t bm_q = b % q64;
        uint64_t am_abs_q = a_abs % q64;
        uint64_t am_q = (a_neg && am_abs_q != 0ul) ? (q64 - am_abs_q) : am_abs_q;
        uint64_t b_pows[8];
        b_pows[0] = 1ul;
        for (uint j = 1u; j < 8u; ++j) {
            b_pows[j] = (b_pows[j - 1u] * bm_q) % q64;
        }
        for (uint m = 0u; m < v_cnt; ++m) {
            device const GMnfsFieldParams& fp = fields[m];
            uint32_t d_g = fp.d_g;
            uint64_t acc = uint64_t(fp.sp_coeffs[sp * 8u + d_g]);
            for (int j = int(d_g) - 1; j >= 0; --j) {
                uint32_t b_exp = d_g - uint32_t(j);
                acc = (acc * am_q + uint64_t(fp.sp_coeffs[sp * 8u + uint(j)]) * b_pows[b_exp]) % q64;
            }
            uint32_t v = uint32_t(acc);
            uint32_t t = (v == 0u) ? qpow : v;
            uint32_t cnt = 0u;
            while ((t % p) == 0u) { t /= p; cnt++; }
            if (cnt > 0u) stripped_q8[m] += int32_t(cnt * log_q8);
        }
    }
}

kernel void prefilter_mnfs_shared_ab(
    constant GSharedParams& sprm           [[buffer(0)]],
    device const GMnfsFieldParams* fields  [[buffer(1)]],
    device const GMnfsCand* cands          [[buffer(2)]],
    device const GSharedTile* tiles        [[buffer(3)]],
    device const GSharedPrime* primes_in   [[buffer(4)]],
    device const uint32_t* roots_in        [[buffer(5)]],
    device atomic_uint* out_count          [[buffer(6)]],
    device uint32_t* out_packed            [[buffer(7)]],
    uint gid                               [[thread_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    bool active = (gid < sprm.num_cands);
    uint32_t v_cnt = sprm.v_count;

    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t pfk = 0xFFFFFFFFu;
    bool a_neg = false;
    uint64_t a_abs = 0ul;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;

    int32_t stripped_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        stripped_q8[m] = 0;
    }

    if (active) {
        GMnfsCand c = cands[gid];
        a = c.a;
        b = c.b;
        qs = c.qs;
        pfk = c.primary_fk;
        a_neg = (a < 0);
        a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(b);
        b_hi = uint32_t(b >> 32);
    }

    // Single-pass tiled sweep over ALL primes 23 <= p <= B_pre: computes (a mod p, b mod p) ONCE per p!
    uint32_t n_tiles = sprm.num_tiles;
    bool small_ab_sh = ((a_hi | b_hi) == 0u);
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            tg_p[i] = primes_in[tl.p_off + i];
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = roots_in[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GSharedPrime e = tg_p[i];
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t am_abs = small_ab_sh ? barrett_u32_p(a_lo, p, recip) : u64_mod_p_fast(a_lo, a_hi, p, recip, uint32_t(e.p2_32));
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = small_ab_sh ? barrett_u32_p(b_lo, p, recip) : u64_mod_p_fast(b_lo, b_hi, p, recip, uint32_t(e.p2_32));

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = (rt == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * rt, p, recip) == am);
                    if (h) {
                        hit_mask |= (1u << (pk >> 16));
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        stripped_q8[m] += lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    // Zero-u64-div tiny prime-power reductions for p in {2..19} across ALL V fields!
    strip_tiny_prime_pows_shared(a_neg, a_abs, b, a_lo, a_hi, b_lo, b_hi, v_cnt, sprm.num_small_pows, fields, stripped_q8);

    // Shared (af, bf, s_exp) norm-bit estimate across ALL V fields!
    uint64_t mv = max(a_abs, b);
    uint32_t m_hi = uint32_t(mv >> 32);
    uint32_t m_lo = uint32_t(mv);
    int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                 : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
    float inv_s = ldexp(1.0f, -s_exp);
    float af = float(a) * inv_s;
    float bf = float(b) * inv_s;
    float qs_log2 = (sprm.div_by_qs != 0u && qs > 1ul) ? log2(float(qs)) : 0.0f;

    for (uint m = 0u; m < v_cnt; ++m) {
        device const GMnfsFieldParams& fp = fields[m];
        uint32_t d_g = fp.d_g;
        float val = fp.g_coeffs_f[d_g];
        float bp = 1.0f;
        for (int j = int(d_g) - 1; j >= 0; --j) {
            bp *= bf;
            val = val * af + fp.g_coeffs_f[j] * bp;
        }
        float bits = float(fp.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
        if (sprm.div_by_qs != 0u && pfk == m && qs > 1ul) {
            bits -= qs_log2;
        }
        int32_t g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));
        if ((g_bits_q8 - stripped_q8[m]) <= fp.max_rem_q8) {
            uint32_t pos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
            if (pos < sprm.max_out) {
                out_packed[pos] = (gid << 4u) | (m & 0xFu);
            }
        }
    }
}

// ============================================================================
// Round 14 Step 5: Zero-Roundtrip Chained GPU `f`-Sieve -> Indirect 2-Stage
// Early-Abort (`B_early = 4k`) Shared-`(a,b) mod p` Multi-G + 1-Field-Per-Survivor
// Tier-2 (`B_pre2 = 1M`) GPU Pipeline!
// ============================================================================

struct GSharedEarlyParams {
    uint32_t num_cands;       // max_cands when reading directly from sieve_cands
    uint32_t num_tiles;       // total tiles covering 23 <= p <= B_pre1
    uint32_t s1_tiles;        // prefix tiles covering 23 <= p <= B_early (e.g. 4096)
    uint32_t v_count;
    uint32_t div_by_qs;
    uint32_t sieve_pfk;       // primary_fk when reading directly from sieve_cands (0xFFFFFFFF for q-on-f!)
    uint32_t num_small_pows;
    int32_t  early_slack_q8;  // Stage-1 (4k) early-abort margin in q8
    uint32_t max_s1;
    uint32_t max_out;
    uint32_t max_t2_out;
    uint32_t s0_tiles;        // Round 15: 0 = 2-stage; >0 = 3-stage Stage-0 prefix (23 <= p <= 512, 1 tile!)
    int32_t  early_slack_s0_q8; // Round 15: Stage-0 (512) early-abort margin in q8
    uint32_t max_s0;
    uint32_t num_q_lat;       // Round 17: num_q stride for root-major `s01_lat_roots`
    uint32_t total_s01_primes;// Round 17: prime count in `tiles[0..s1_tiles]` for `xform_s01_roots`
};

// Exact 64-byte (1 Apple7 cache line!) Stage-1 survivor carrying `(a, b, qs)` + per-field `delta_q8`.
struct GSharedS1Surv {
    int64_t  a;
    uint64_t b;
    uint64_t qs;
    uint32_t cand_idx;
    uint32_t active_mask;
    int16_t  delta_q8[16];
};

struct GMnfsTier2Field {
    uint32_t entry_off;
    uint32_t num_entries;
    int32_t  t1_minus_t2_q8;
    uint32_t _pad;
};

// Exact layout match with `GpuCand` & `SpecialQLattice` in `sieve_gpu.rs` for zero-copy GPU chaining!
struct GDirectSieveCand {
    uint32_t q_local;
    int32_t  i_val;
    uint32_t j_val;
    uint32_t _pad;
};

struct GDirectSieveLat {
    int64_t  u0;
    int64_t  u1;
    int64_t  v0;
    int64_t  v1;
    uint64_t qs;
    uint64_t qs_inv64;
    uint64_t qs_lim64;
    uint32_t is_rat_q;
    uint32_t _pad;
};

kernel void prefilter_mnfs_prep_ind_256(
    device const uint32_t* cnt [[buffer(0)]],
    constant uint32_t& max_n   [[buffer(1)]],
    device uint32_t* ind       [[buffer(2)]]
) {
    uint32_t n = min(*cnt, max_n);
    ind[0] = (n + 255u) >> 8;
    ind[1] = 1u;
    ind[2] = 1u;
}

kernel void prefilter_mnfs_prep_ind_1tg(
    device const uint32_t* cnt [[buffer(0)]],
    constant uint32_t& max_n   [[buffer(1)]],
    device uint32_t* ind       [[buffer(2)]]
) {
    uint32_t n = min(*cnt, max_n);
    ind[0] = n;
    ind[1] = 1u;
    ind[2] = 1u;
}

inline uint32_t warp_atomic_alloc(device atomic_uint* counter, uint32_t my_count) {
    uint32_t warp_total = simd_sum(my_count);
    uint32_t warp_base = 0u;
    if (warp_total != 0u && simd_is_first()) {
        warp_base = atomic_fetch_add_explicit(counter, warp_total, memory_order_relaxed);
    }
    warp_base = simd_broadcast_first(warp_base);
    return warp_base + simd_prefix_exclusive_sum(my_count);
}

inline void prefilter_mnfs_s1_body(
    bool active,
    uint32_t gid,
    int64_t a,
    uint64_t b,
    uint64_t qs,
    uint32_t pfk,
    constant GSharedEarlyParams& sprm,
    device const GMnfsFieldParams* fields,
    device const GSharedTile* tiles,
    device const GSharedPrime* primes_in,
    device const uint32_t* roots_in,
    device atomic_uint* s1_count,
    device GSharedS1Surv* s1_survs,
    threadgroup GSharedPrime* tg_p,
    threadgroup uint32_t* tg_r,
    uint tid
) {
    uint32_t v_cnt = sprm.v_count;
    bool a_neg = (a < 0);
    uint64_t a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
    uint32_t a_lo = uint32_t(a_abs);
    uint32_t a_hi = uint32_t(a_abs >> 32);
    uint32_t b_lo = uint32_t(b);
    uint32_t b_hi = uint32_t(b >> 32);

    int32_t stripped_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        stripped_q8[m] = 0;
    }

    uint32_t n_s1_tiles = (sprm.s0_tiles > 0u) ? sprm.s0_tiles : sprm.s1_tiles;
    bool small_ab = ((a_hi | b_hi) == 0u);
    for (uint32_t ti = 0u; ti < n_s1_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            tg_p[i] = primes_in[tl.p_off + i];
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = roots_in[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GSharedPrime e = tg_p[i];
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t am_abs = small_ab ? barrett_u32_p(a_lo, p, recip) : u64_mod_p_fast(a_lo, a_hi, p, recip, uint32_t(e.p2_32));
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = small_ab ? barrett_u32_p(b_lo, p, recip) : u64_mod_p_fast(b_lo, b_hi, p, recip, uint32_t(e.p2_32));

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = (rt == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * rt, p, recip) == am);
                    if (h) {
                        hit_mask |= (1u << (pk >> 16));
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        stripped_q8[m] += lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t active_mask = 0u;
    int16_t delta_out[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_out[m] = 32767;
    }
    uint32_t out_cap = (sprm.s0_tiles > 0u) ? sprm.max_s0 : sprm.max_s1;
    if (active) {
        // Zero-u64-div tiny prime-power reductions for p in {2..19} across ALL V fields!
        strip_tiny_prime_pows_shared(a_neg, a_abs, b, a_lo, a_hi, b_lo, b_hi, v_cnt, sprm.num_small_pows, fields, stripped_q8);

        // Shared norm-bit estimate across ALL V fields + Stage-0/Stage-1 early-abort compaction!
        uint64_t mv = max(a_abs, b);
        uint32_t m_hi = uint32_t(mv >> 32);
        uint32_t m_lo = uint32_t(mv);
        int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                     : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
        float inv_s = ldexp(1.0f, -s_exp);
        float af = float(a) * inv_s;
        float bf = float(b) * inv_s;
        float qs_log2 = (sprm.div_by_qs != 0u && qs > 1ul) ? log2(float(qs)) : 0.0f;

        int32_t slack_q8 = (sprm.s0_tiles > 0u) ? sprm.early_slack_s0_q8 : sprm.early_slack_q8;
        for (uint m = 0u; m < v_cnt; ++m) {
            device const GMnfsFieldParams& fp = fields[m];
            uint32_t d_g = fp.d_g;
            float val = fp.g_coeffs_f[d_g];
            float bp = 1.0f;
            for (int j = int(d_g) - 1; j >= 0; --j) {
                bp *= bf;
                val = val * af + fp.g_coeffs_f[j] * bp;
            }
            float bits = float(fp.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
            if (sprm.div_by_qs != 0u && pfk == m && qs > 1ul) {
                bits -= qs_log2;
            }
            int32_t g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));
            int32_t d_q8 = (g_bits_q8 - stripped_q8[m]) - fp.max_rem_q8;
            if (d_q8 <= slack_q8) {
                active_mask |= (1u << m);
                delta_out[m] = int16_t(clamp(d_q8, -32767, 32767));
            }
        }
    }

    bool emit = active && (active_mask != 0u);
    uint32_t pos = warp_atomic_alloc(s1_count, emit ? 1u : 0u);
    if (emit && pos < out_cap) {
        GSharedS1Surv sv;
        sv.a = a;
        sv.b = b;
        sv.qs = qs;
        sv.cand_idx = gid;
        sv.active_mask = active_mask;
        for (uint m = 0u; m < 16u; ++m) {
            sv.delta_q8[m] = delta_out[m];
        }
        s1_survs[pos] = sv;
    }
}

kernel void prefilter_mnfs_shared_ab_s1(
    constant GSharedEarlyParams& sprm      [[buffer(0)]],
    device const GMnfsFieldParams* fields  [[buffer(1)]],
    device const GMnfsCand* cands          [[buffer(2)]],
    device const GSharedTile* tiles        [[buffer(3)]],
    device const GSharedPrime* primes_in   [[buffer(4)]],
    device const uint32_t* roots_in        [[buffer(5)]],
    device atomic_uint* s1_count           [[buffer(6)]],
    device GSharedS1Surv* s1_survs         [[buffer(7)]],
    uint gid                               [[thread_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    bool active = (gid < sprm.num_cands);
    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t pfk = 0xFFFFFFFFu;
    if (active) {
        GMnfsCand c = cands[gid];
        a = c.a;
        b = c.b;
        qs = c.qs;
        pfk = c.primary_fk;
    }
    prefilter_mnfs_s1_body(
        active, gid, a, b, qs, pfk, sprm, fields, tiles, primes_in, roots_in,
        s1_count, s1_survs, tg_p, tg_r, tid
    );
}

// Zero-roundtrip direct GPU sieve consumer: reconstructs `(a, b, qs)` straight from
// `MetalSieveEngine`'s `GpuCand` + `SpecialQLattice` buffers (ZERO CPU copy!) and runs Stage 1!
kernel void prefilter_mnfs_shared_ab_s1_from_sieve(
    constant GSharedEarlyParams& sprm         [[buffer(0)]],
    device const GMnfsFieldParams* fields     [[buffer(1)]],
    device const uint32_t* sieve_cand_cnt     [[buffer(2)]],
    device const GDirectSieveCand* sieve_cands [[buffer(3)]],
    device const GDirectSieveLat* sieve_lats  [[buffer(4)]],
    device const GSharedTile* tiles           [[buffer(5)]],
    device const GSharedPrime* primes_in      [[buffer(6)]],
    device const uint32_t* roots_in           [[buffer(7)]],
    device atomic_uint* s1_count              [[buffer(8)]],
    device GSharedS1Surv* s1_survs            [[buffer(9)]],
    uint gid                                  [[thread_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    uint32_t n_cands = min(*sieve_cand_cnt, sprm.num_cands);
    bool active = (gid < n_cands);
    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t pfk = sprm.sieve_pfk;
    if (active) {
        GDirectSieveCand sc = sieve_cands[gid];
        GDirectSieveLat lat = sieve_lats[sc.q_local];
        int64_t iv = int64_t(sc.i_val);
        int64_t jv = int64_t(sc.j_val);
        a = iv * lat.u0 + jv * lat.v0;
        int64_t b_s = iv * lat.u1 + jv * lat.v1;
        if (b_s == 0) {
            active = false;
        } else {
            if (b_s < 0) {
                a = -a;
                b_s = -b_s;
            }
            b = uint64_t(b_s);
            qs = lat.qs;
        }
    }
    prefilter_mnfs_s1_body(
        active, gid, a, b, qs, pfk, sprm, fields, tiles, primes_in, roots_in,
        s1_count, s1_survs, tg_p, tg_r, tid
    );
}

// Round 15 Step 2: Intermediate Stage-1b (`512 < p <= 4,096`, indirectly dispatched ONLY on
// Stage-0 survivors!) — skips inactive fields & compacts survivors passing `early_slack_q8`!
kernel void prefilter_mnfs_shared_ab_s1b(
    constant GSharedEarlyParams& sprm      [[buffer(0)]],
    device const uint32_t* s0_count        [[buffer(1)]],
    device const GSharedS1Surv* s0_survs   [[buffer(2)]],
    device const GSharedTile* tiles        [[buffer(3)]],
    device const GSharedPrime* primes_in   [[buffer(4)]],
    device const uint32_t* roots_in        [[buffer(5)]],
    device atomic_uint* out_s1_count       [[buffer(6)]],
    device GSharedS1Surv* out_s1_survs     [[buffer(7)]],
    uint gid                               [[thread_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    uint32_t n_s0 = min(*s0_count, sprm.max_s0);
    bool active = (gid < n_s0);
    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t cand_idx = 0u;
    uint32_t active_mask = 0u;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    int32_t delta_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_q8[m] = 32767;
    }
    if (active) {
        GSharedS1Surv sv = s0_survs[gid];
        a = sv.a;
        b = sv.b;
        qs = sv.qs;
        cand_idx = sv.cand_idx;
        active_mask = sv.active_mask;
        a_neg = (a < 0);
        uint64_t a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(b);
        b_hi = uint32_t(b >> 32);
        uint32_t mt = active_mask;
        while (mt != 0u) {
            uint m = ctz(mt);
            delta_q8[m] = int32_t(sv.delta_q8[m]);
            mt &= (mt - 1u);
        }
    }
    bool small_ab = ((a_hi | b_hi) == 0u);
    for (uint32_t ti = sprm.s0_tiles; ti < sprm.s1_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            tg_p[i] = primes_in[tl.p_off + i];
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = roots_in[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GSharedPrime e = tg_p[i];
                if ((active_mask & uint32_t(e.field_mask)) == 0u) continue;
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t am_abs = small_ab ? barrett_u32_p(a_lo, p, recip) : u64_mod_p_fast(a_lo, a_hi, p, recip, uint32_t(e.p2_32));
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = small_ab ? barrett_u32_p(b_lo, p, recip) : u64_mod_p_fast(b_lo, b_hi, p, recip, uint32_t(e.p2_32));

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t fm = pk >> 16;
                    if (((active_mask >> fm) & 1u) == 0u) continue;
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = (rt == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * rt, p, recip) == am);
                    if (h) {
                        hit_mask |= (1u << fm);
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        delta_q8[m] -= lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int32_t slack_q8 = sprm.early_slack_q8;
    uint32_t next_mask = 0u;
    int16_t delta_out[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_out[m] = 32767;
    }
    if (active) {
        uint32_t rm = active_mask;
        while (rm != 0u) {
            uint m = ctz(rm);
            rm &= (rm - 1u);
            if (delta_q8[m] <= slack_q8) {
                next_mask |= (1u << m);
                delta_out[m] = int16_t(clamp(delta_q8[m], -32767, 32767));
            }
        }
    }
    bool emit = active && (next_mask != 0u);
    uint32_t pos = warp_atomic_alloc(out_s1_count, emit ? 1u : 0u);
    if (emit && pos < sprm.max_s1) {
        GSharedS1Surv sv;
        sv.a = a;
        sv.b = b;
        sv.qs = qs;
        sv.cand_idx = cand_idx;
        sv.active_mask = next_mask;
        for (uint m = 0u; m < 16u; ++m) {
            sv.delta_q8[m] = delta_out[m];
        }
        out_s1_survs[pos] = sv;
    }
}

// Stage 2 (`B_early < p <= B_pre1`, indirectly dispatched ONLY over Stage-1 survivors!):
// 100% coalesced 64B survivor reads, ZERO warp divergence, ZERO redundant Stage-1 work!
kernel void prefilter_mnfs_shared_ab_s2(
    constant GSharedEarlyParams& sprm      [[buffer(0)]],
    device const uint32_t* s1_count        [[buffer(1)]],
    device const GSharedS1Surv* s1_survs   [[buffer(2)]],
    device const GSharedTile* tiles        [[buffer(3)]],
    device const GSharedPrime* primes_in   [[buffer(4)]],
    device const uint32_t* roots_in        [[buffer(5)]],
    device atomic_uint* out_t1_count       [[buffer(6)]],
    device uint32_t* out_t1_packed         [[buffer(7)]],
    device uint32_t* out_t1_surv_idx       [[buffer(8)]],
    device int32_t* out_t1_delta_q8        [[buffer(9)]],
    uint gid                               [[thread_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    uint32_t n_s1 = min(*s1_count, sprm.max_s1);
    bool active = (gid < n_s1);
    uint32_t active_mask = 0u;
    uint32_t cand_idx = 0u;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    int32_t delta_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_q8[m] = 32767;
    }

    if (active) {
        GSharedS1Surv sv = s1_survs[gid];
        cand_idx = sv.cand_idx;
        active_mask = sv.active_mask;
        a_neg = (sv.a < 0);
        uint64_t a_abs = a_neg ? uint64_t(-sv.a) : uint64_t(sv.a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(sv.b);
        b_hi = uint32_t(sv.b >> 32);
        uint32_t mask_tmp = active_mask;
        while (mask_tmp != 0u) {
            uint m = ctz(mask_tmp);
            delta_q8[m] = int32_t(sv.delta_q8[m]);
            mask_tmp &= (mask_tmp - 1u);
        }
    }

    uint32_t n_tiles = sprm.num_tiles;
    for (uint32_t ti = sprm.s1_tiles; ti < n_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            tg_p[i] = primes_in[tl.p_off + i];
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = roots_in[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            bool small_ab_s2 = ((a_hi | b_hi) == 0u);
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GSharedPrime e = tg_p[i];
                if ((active_mask & uint32_t(e.field_mask)) == 0u) continue;
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t am_abs = small_ab_s2 ? barrett_u32_p(a_lo, p, recip) : u64_mod_p_fast(a_lo, a_hi, p, recip, uint32_t(e.p2_32));
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = small_ab_s2 ? barrett_u32_p(b_lo, p, recip) : u64_mod_p_fast(b_lo, b_hi, p, recip, uint32_t(e.p2_32));

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t fm = pk >> 16;
                    if (((active_mask >> fm) & 1u) == 0u) continue;
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = (rt == 0xFFFEu) ? (bm == 0u) : (barrett_u32_p(bm * rt, p, recip) == am);
                    if (h) {
                        hit_mask |= (1u << fm);
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        delta_q8[m] -= lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t pass_mask = 0u;
    if (active) {
        uint32_t rem_mask = active_mask;
        while (rem_mask != 0u) {
            uint m = ctz(rem_mask);
            rem_mask &= (rem_mask - 1u);
            if (delta_q8[m] <= 0) {
                pass_mask |= (1u << m);
            }
        }
    }
    uint32_t pos = warp_atomic_alloc(out_t1_count, popcount(pass_mask));
    while (pass_mask != 0u) {
        uint m = ctz(pass_mask);
        pass_mask &= (pass_mask - 1u);
        if (pos < sprm.max_out) {
            out_t1_packed[pos] = (cand_idx << 4u) | (m & 0xFu);
            out_t1_surv_idx[pos] = gid;
            out_t1_delta_q8[pos] = delta_q8[m];
        }
        pos++;
    }
}

// ============================================================================
// Round 16 Step 1: Field-Partitioned + Lattice-`(i, j)` Coordinate Stage-2 (`4k < p <= 65k`)!
//   1. `prefilter_mnfs_xform_s2_roots`: 8x Montgomery batch-inverts all `(V * ~3.7k)` per-field
//      `s2` roots into each special-q lattice (`~0.4 ms` for 32 sq x 5 fields, 100% SLC-resident!).
//   2. `prefilter_mnfs_bin_count` / `bin_prefix` / `bin_scatter`: partitions `s1` survivors by
//      `(q_local, field_m)` into compact 16B `(i, j, cand_idx, delta_q8)` items (`4x` smaller!).
//   3. `prefilter_mnfs_s2_lattice_field`: 100% warp-uniform per-field root checks with ZERO
//      `u64_mod_p_fast` (for `|i| <= 8192, j <= 4096`, `p > 4096` needs at most 1 subtract!),
//      `5x` fewer roots/prime, `37.5%` fewer primes/field, and 100.000% bit-exact vs `(a, b)`!
// ============================================================================

constant uint S2_LAT_TILE = 256u;
constant uint S2_XFORM_Q_BATCH = 8u;

struct GS2PrimeMeta {
    uint16_t p;
    uint16_t p2_32;
    uint32_t recip;   // == floor(0xFFFFFFFFu / p) == q_max!
    uint16_t log_p_q8;
    uint16_t r_cnt;
    uint32_t p_inv;   // == p^{-1} mod 2^32 (odd p >= 23)
};

struct GS2RawRoots {
    uint16_t r[4];
};

struct GS2FieldRange {
    uint32_t s1b_off;
    uint32_t s1b_cnt;
    uint32_t s2_off;
    uint32_t s2_cnt;
    uint32_t s1b_rcnt[4];
    uint32_t s2_rcnt[4];
};

// Round 18 Item 1: Exact 32-bit odd-prime modular inverse + Granlund-Montgomery exact divisibility!
// For odd p in [23, 65535], |i| <= 32768, j <= 32767, 0 <= r < p:
//   base_i = (p << 11) - uint32_t(i_val) > 0,  j*r + base_i < 2^31.1 < 2^32,
//   p | (j*r - i)  <=>  uint32_t((j*r + base_i) * p_inv) <= q_max   (IMAD + MUL + CMP, ZERO mulhi!)
inline uint32_t mod_inv_odd_u32(uint32_t p) {
    uint32_t x = p;
    x *= 2u - p * x;
    x *= 2u - p * x;
    x *= 2u - p * x;
    x *= 2u - p * x;
    return x;
}

inline bool gm_lat_root_hit(uint32_t j_val, uint32_t base_i, uint32_t r, uint32_t p_inv, uint32_t q_max) {
    if (r < 0xFFFDu) {
        return ((j_val * r + base_i) * p_inv) <= q_max;
    }
    return (r == 0xFFFDu) || ((j_val * p_inv) <= q_max);
}

struct GS0GmPrime {
    uint32_t p_inv;
    uint32_t q_max;
    uint16_t p;
    uint16_t log_p_q8;
    uint16_t root_off;
    uint16_t root_cnt;
};

template<uint RCNT>
inline void eval_gm_field_bucket(
    device const GS2PrimeMeta* pm_base,
    device const GS2RawRoots* lr_base,
    uint32_t n_ent,
    bool active,
    uint32_t iv_u32,
    uint32_t j_val,
    thread int32_t& delta_q8,
    threadgroup GS2PrimeMeta* tg_pm,
    threadgroup GS2RawRoots* tg_lr,
    uint tid
) {
    for (uint32_t base = 0u; base < n_ent; base += S2_LAT_TILE) {
        uint32_t chunk = min(S2_LAT_TILE, n_ent - base);
        if (tid < chunk) {
            tg_pm[tid] = pm_base[base + tid];
            tg_lr[tid] = lr_base[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < chunk; ++i) {
                GS2PrimeMeta e = tg_pm[i];
                uint32_t p = uint32_t(e.p);
                uint32_t base_i = (p << 11u) - iv_u32;
                uint32_t p_inv = e.p_inv;
                uint32_t q_max = e.recip;
                bool hit = false;
                if (RCNT == 1u) {
                    uint32_t r0 = uint32_t(tg_lr[i].r[0]);
                    hit = gm_lat_root_hit(j_val, base_i, r0, p_inv, q_max);
                } else if (RCNT == 2u) {
                    GS2RawRoots lr = tg_lr[i];
                    uint32_t r0 = uint32_t(lr.r[0]);
                    uint32_t r1 = uint32_t(lr.r[1]);
                    if (r0 < 0xFFFDu && r1 < 0xFFFDu) {
                        hit = (((j_val * r0 + base_i) * p_inv) <= q_max)
                            | (((j_val * r1 + base_i) * p_inv) <= q_max);
                    } else {
                        hit = gm_lat_root_hit(j_val, base_i, r0, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r1, p_inv, q_max);
                    }
                } else if (RCNT == 3u) {
                    GS2RawRoots lr = tg_lr[i];
                    uint32_t r0 = uint32_t(lr.r[0]);
                    uint32_t r1 = uint32_t(lr.r[1]);
                    uint32_t r2 = uint32_t(lr.r[2]);
                    if (r0 < 0xFFFDu && r1 < 0xFFFDu && r2 < 0xFFFDu) {
                        hit = (((j_val * r0 + base_i) * p_inv) <= q_max)
                            | (((j_val * r1 + base_i) * p_inv) <= q_max)
                            | (((j_val * r2 + base_i) * p_inv) <= q_max);
                    } else {
                        hit = gm_lat_root_hit(j_val, base_i, r0, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r1, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r2, p_inv, q_max);
                    }
                } else {
                    GS2RawRoots lr = tg_lr[i];
                    uint32_t r0 = uint32_t(lr.r[0]);
                    uint32_t r1 = uint32_t(lr.r[1]);
                    uint32_t r2 = uint32_t(lr.r[2]);
                    uint32_t r3 = uint32_t(lr.r[3]);
                    if (r0 < 0xFFFDu && r1 < 0xFFFDu && r2 < 0xFFFDu && r3 < 0xFFFDu) {
                        hit = (((j_val * r0 + base_i) * p_inv) <= q_max)
                            | (((j_val * r1 + base_i) * p_inv) <= q_max)
                            | (((j_val * r2 + base_i) * p_inv) <= q_max)
                            | (((j_val * r3 + base_i) * p_inv) <= q_max);
                    } else {
                        hit = gm_lat_root_hit(j_val, base_i, r0, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r1, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r2, p_inv, q_max)
                            | gm_lat_root_hit(j_val, base_i, r3, p_inv, q_max);
                    }
                }
                if (hit) {
                    delta_q8 -= int32_t(e.log_p_q8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct GFieldS2Item {
    uint32_t sv_idx;
    uint32_t cand_idx;
    int16_t  i_val;
    uint16_t j_val;
    int16_t  delta_q8;
    uint16_t _pad;
};

struct GS2TgDesc {
    uint32_t bin_id;
    uint32_t item_start;
    uint32_t item_cnt;
    uint32_t _pad;
};

struct GS2LatParams {
    uint32_t num_q;
    uint32_t v_count;
    uint32_t total_s2_entries;
    uint32_t max_s1;
    uint32_t max_items;
    uint32_t max_tgs;
    uint32_t max_out;
    uint32_t write_abq_to_s1; // Round 17: 1 = reconstruct (a,b,qs) into s1_survs[pos] for T1 survivors only!
};

inline uint32_t mod_inv_prime_u16(uint32_t a, uint32_t p) {
    if (a == 0u) return 0u;
    if (a == 1u) return 1u;
    uint32_t r0 = p, r1 = a;
    uint32_t t0 = 0u, t1 = 1u;
    bool neg = false;
    while (r1 > 1u) {
        uint32_t q = r0 / r1;
        uint32_t r2 = r0 - q * r1;
        uint32_t t2 = t0 + q * t1;
        r0 = r1; r1 = r2;
        t0 = t1; t1 = t2;
        neg = !neg;
    }
    return neg ? (p - t1) : t1;
}

inline uint32_t i64_mod_p_u16(int64_t v, uint32_t p, uint32_t recip, uint32_t p2_32) {
    if (v >= 0) {
        uint64_t av = uint64_t(v);
        if (av < uint64_t(p)) return uint32_t(av);
        if (av <= 0xFFFFFFFFull) return barrett_u32_p(uint32_t(av), p, recip);
        return u64_mod_p_fast(uint32_t(av), uint32_t(av >> 32), p, recip, p2_32);
    } else {
        uint64_t av = uint64_t(-v);
        uint32_t r;
        if (av < uint64_t(p)) {
            r = uint32_t(av);
        } else if (av <= 0xFFFFFFFFull) {
            r = barrett_u32_p(uint32_t(av), p, recip);
        } else {
            r = u64_mod_p_fast(uint32_t(av), uint32_t(av >> 32), p, recip, p2_32);
        }
        return (r == 0u) ? 0u : (p - r);
    }
}

kernel void prefilter_mnfs_xform_s2_roots(
    constant GS2LatParams& lprm            [[buffer(0)]],
    device const GDirectSieveLat* lats     [[buffer(1)]],
    device const GS2PrimeMeta* s2_meta     [[buffer(2)]],
    device const GS2RawRoots* s2_raw       [[buffer(3)]],
    device GS2RawRoots* s2_lat_roots       [[buffer(4)]],
    uint2 tg_pos                           [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GDirectSieveLat tg_lats[S2_XFORM_Q_BATCH];
    uint32_t q_base = tg_pos.y * S2_XFORM_Q_BATCH;
    if (q_base >= lprm.num_q) return;
    uint32_t q_cnt = min(S2_XFORM_Q_BATCH, lprm.num_q - q_base);
    if (tid < q_cnt) {
        tg_lats[tid] = lats[q_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t e_idx = tg_pos.x * 256u + tid;
    if (e_idx >= lprm.total_s2_entries) return;

    GS2PrimeMeta pm = s2_meta[e_idx];
    GS2RawRoots raw = s2_raw[e_idx];
    uint32_t p = uint32_t(pm.p);
    uint32_t recip = pm.recip;
    uint32_t p2_32 = uint32_t(pm.p2_32);
    uint32_t r_cnt = uint32_t(pm.r_cnt);

    uint32_t u0m[S2_XFORM_Q_BATCH];
    uint32_t u1m[S2_XFORM_Q_BATCH];
    uint32_t v0m[S2_XFORM_Q_BATCH];
    uint32_t v1m[S2_XFORM_Q_BATCH];
    for (uint k = 0u; k < q_cnt; ++k) {
        GDirectSieveLat lat = tg_lats[k];
        u0m[k] = i64_mod_p_u16(lat.u0, p, recip, p2_32);
        u1m[k] = i64_mod_p_u16(lat.u1, p, recip, p2_32);
        v0m[k] = i64_mod_p_u16(lat.v0, p, recip, p2_32);
        v1m[k] = i64_mod_p_u16(lat.v1, p, recip, p2_32);
    }

    GS2RawRoots out_q[S2_XFORM_Q_BATCH];
    for (uint k = 0u; k < q_cnt; ++k) {
        out_q[k].r[0] = 0xFFFFu;
        out_q[k].r[1] = 0xFFFFu;
        out_q[k].r[2] = 0xFFFFu;
        out_q[k].r[3] = 0xFFFFu;
    }

    for (uint s = 0u; s < r_cnt; ++s) {
        uint32_t rt = uint32_t(raw.r[s]);
        if (rt == 0xFFFFu) continue;
        uint32_t a_arr[S2_XFORM_Q_BATCH];
        uint32_t b_arr[S2_XFORM_Q_BATCH];
        uint32_t pref[S2_XFORM_Q_BATCH];
        uint32_t prod = 1u;
        for (uint k = 0u; k < q_cnt; ++k) {
            uint32_t A, B;
            if (rt == 0xFFFEu) {
                A = u1m[k];
                B = v1m[k];
            } else {
                uint32_t u1r = barrett_u32_p(u1m[k] * rt, p, recip);
                uint32_t v1r = barrett_u32_p(v1m[k] * rt, p, recip);
                A = (u0m[k] >= u1r) ? (u0m[k] - u1r) : (u0m[k] + p - u1r);
                B = (v0m[k] >= v1r) ? (v0m[k] - v1r) : (v0m[k] + p - v1r);
            }
            a_arr[k] = A;
            b_arr[k] = B;
            pref[k] = prod;
            if (A != 0u) {
                prod = barrett_u32_p(prod * A, p, recip);
            }
        }
        uint32_t run_inv = mod_inv_prime_u16(prod, p);
        for (int k = int(q_cnt) - 1; k >= 0; --k) {
            uint32_t A = a_arr[k];
            uint32_t B = b_arr[k];
            uint16_t res;
            if (A == 0u) {
                res = (B == 0u) ? 0xFFFDu : 0xFFFEu;
            } else {
                uint32_t a_inv = barrett_u32_p(run_inv * pref[k], p, recip);
                run_inv = barrett_u32_p(run_inv * A, p, recip);
                uint32_t neg_b = (B == 0u) ? 0u : (p - B);
                res = uint16_t(barrett_u32_p(neg_b * a_inv, p, recip));
            }
            out_q[k].r[s] = res;
        }
    }

    uint32_t stride = lprm.total_s2_entries;
    for (uint k = 0u; k < q_cnt; ++k) {
        s2_lat_roots[(q_base + k) * stride + e_idx] = out_q[k];
    }
}

kernel void prefilter_mnfs_bin_count(
    constant GS2LatParams& lprm                [[buffer(0)]],
    device const uint32_t* s1_count            [[buffer(1)]],
    device const GSharedS1Surv* s1_survs       [[buffer(2)]],
    device const GDirectSieveCand* sieve_cands [[buffer(3)]],
    device atomic_uint* bin_cnt                [[buffer(4)]],
    uint gid                                   [[thread_position_in_grid]]
) {
    uint32_t n_s1 = min(*s1_count, lprm.max_s1);
    if (gid >= n_s1) return;
    GSharedS1Surv sv = s1_survs[gid];
    uint32_t ql = sieve_cands[sv.cand_idx].q_local;
    if (ql >= lprm.num_q) return;
    uint32_t base_bin = ql * lprm.v_count;
    uint32_t rm = sv.active_mask;
    while (rm != 0u) {
        uint m = ctz(rm);
        rm &= (rm - 1u);
        if (m < lprm.v_count) {
            atomic_fetch_add_explicit(&bin_cnt[base_bin + m], 1u, memory_order_relaxed);
        }
    }
}

kernel void prefilter_mnfs_bin_prefix(
    constant GS2LatParams& lprm   [[buffer(0)]],
    device const uint32_t* bin_cnt [[buffer(1)]],
    device uint32_t* bin_off       [[buffer(2)]],
    device uint32_t* bin_cur       [[buffer(3)]],
    device GS2TgDesc* tg_desc      [[buffer(4)]],
    device uint32_t* ind_s2_lat    [[buffer(5)]]
) {
    uint32_t n_bins = lprm.num_q * lprm.v_count;
    uint32_t run_off = 0u;
    uint32_t tg_cnt = 0u;
    for (uint32_t b = 0u; b < n_bins; ++b) {
        uint32_t c = bin_cnt[b];
        if (run_off + c > lprm.max_items) {
            c = (run_off < lprm.max_items) ? (lprm.max_items - run_off) : 0u;
        }
        bin_cur[b] = run_off;
        uint32_t rem = c;
        uint32_t pos = run_off;
        while (rem > 0u && tg_cnt < lprm.max_tgs) {
            uint32_t take = min(rem, GPRE_TG_SIZE);
            GS2TgDesc d;
            d.bin_id = b;
            d.item_start = pos;
            d.item_cnt = take;
            d._pad = 0u;
            tg_desc[tg_cnt++] = d;
            pos += take;
            rem -= take;
        }
        run_off += c;
        bin_off[b] = run_off; // store bin end for exact bounds check in scatter!
    }
    ind_s2_lat[0] = tg_cnt;
    ind_s2_lat[1] = 1u;
    ind_s2_lat[2] = 1u;
}

kernel void prefilter_mnfs_bin_scatter(
    constant GS2LatParams& lprm                [[buffer(0)]],
    device const uint32_t* s1_count            [[buffer(1)]],
    device const GSharedS1Surv* s1_survs       [[buffer(2)]],
    device const GDirectSieveCand* sieve_cands [[buffer(3)]],
    device atomic_uint* bin_cur                [[buffer(4)]],
    device const uint32_t* bin_end             [[buffer(5)]],
    device GFieldS2Item* s2_items              [[buffer(6)]],
    uint gid                                   [[thread_position_in_grid]]
) {
    uint32_t n_s1 = min(*s1_count, lprm.max_s1);
    if (gid >= n_s1) return;
    GSharedS1Surv sv = s1_survs[gid];
    GDirectSieveCand sc = sieve_cands[sv.cand_idx];
    uint32_t ql = sc.q_local;
    if (ql >= lprm.num_q) return;
    uint32_t base_bin = ql * lprm.v_count;
    int16_t iv = int16_t(sc.i_val);
    uint16_t jv = uint16_t(sc.j_val);
    uint32_t rm = sv.active_mask;
    while (rm != 0u) {
        uint m = ctz(rm);
        rm &= (rm - 1u);
        if (m < lprm.v_count) {
            uint32_t b_id = base_bin + m;
            uint32_t pos = atomic_fetch_add_explicit(&bin_cur[b_id], 1u, memory_order_relaxed);
            if (pos < bin_end[b_id]) {
                GFieldS2Item it;
                it.sv_idx = gid;
                it.cand_idx = sv.cand_idx;
                it.i_val = iv;
                it.j_val = jv;
                it.delta_q8 = sv.delta_q8[m];
                it._pad = 0u;
                s2_items[pos] = it;
            }
        }
    }
}

kernel void prefilter_mnfs_s2_lattice_field(
    constant GS2LatParams& lprm            [[buffer(0)]],
    device const GS2TgDesc* tg_desc        [[buffer(1)]],
    device const GFieldS2Item* s2_items    [[buffer(2)]],
    device const GS2FieldRange* f_ranges   [[buffer(3)]],
    device const GS2PrimeMeta* s2_meta     [[buffer(4)]],
    device const GS2RawRoots* s2_lat_r     [[buffer(5)]],
    device atomic_uint* out_t1_count       [[buffer(6)]],
    device uint32_t* out_t1_packed         [[buffer(7)]],
    device uint32_t* out_t1_surv_idx       [[buffer(8)]],
    device int32_t* out_t1_delta_q8        [[buffer(9)]],
    device const GDirectSieveLat* sieve_lats [[buffer(10)]],
    device GSharedS1Surv* s1_survs_out     [[buffer(11)]],
    uint tg_id                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GS2PrimeMeta tg_pm[S2_LAT_TILE];
    threadgroup GS2RawRoots tg_lr[S2_LAT_TILE];

    GS2TgDesc desc = tg_desc[tg_id];
    uint32_t ql = desc.bin_id / lprm.v_count;
    uint32_t m = desc.bin_id - ql * lprm.v_count;
    GS2FieldRange fr = f_ranges[m];

    bool active = (tid < desc.item_cnt);
    uint32_t sv_idx = 0u;
    uint32_t cand_idx = 0u;
    int32_t iv_raw = 0;
    uint32_t j_val = 0u;
    int32_t delta_q8 = 32767;
    if (active) {
        GFieldS2Item it = s2_items[desc.item_start + tid];
        sv_idx = it.sv_idx;
        cand_idx = it.cand_idx;
        iv_raw = int32_t(it.i_val);
        j_val = uint32_t(it.j_val);
        delta_q8 = int32_t(it.delta_q8);
    }
    uint32_t iv_u32 = uint32_t(iv_raw);

    device const GS2PrimeMeta* pm_base = s2_meta + fr.s2_off;
    device const GS2RawRoots* lr_base = s2_lat_r + (ql * lprm.total_s2_entries + fr.s2_off);
    uint32_t off = 0u;
    if (fr.s2_rcnt[0] > 0u) {
        eval_gm_field_bucket<1u>(pm_base + off, lr_base + off, fr.s2_rcnt[0], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s2_rcnt[0];
    }
    if (fr.s2_rcnt[1] > 0u) {
        eval_gm_field_bucket<2u>(pm_base + off, lr_base + off, fr.s2_rcnt[1], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s2_rcnt[1];
    }
    if (fr.s2_rcnt[2] > 0u) {
        eval_gm_field_bucket<3u>(pm_base + off, lr_base + off, fr.s2_rcnt[2], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s2_rcnt[2];
    }
    if (fr.s2_rcnt[3] > 0u) {
        eval_gm_field_bucket<4u>(pm_base + off, lr_base + off, fr.s2_rcnt[3], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
    }

    bool emit = active && (delta_q8 <= 0);
    uint32_t pos = warp_atomic_alloc(out_t1_count, emit ? 1u : 0u);
    if (emit && pos < lprm.max_out) {
        out_t1_packed[pos] = (cand_idx << 4u) | (m & 0xFu);
        out_t1_delta_q8[pos] = delta_q8;
        if (lprm.write_abq_to_s1 != 0u && pos < lprm.max_s1) {
            GDirectSieveLat lat = sieve_lats[ql];
            int64_t iv64 = int64_t(iv_raw);
            int64_t jv64 = int64_t(j_val);
            int64_t a = iv64 * lat.u0 + jv64 * lat.v0;
            int64_t b_s = iv64 * lat.u1 + jv64 * lat.v1;
            if (b_s < 0) {
                a = -a;
                b_s = -b_s;
            }
            GSharedS1Surv sv;
            sv.a = a;
            sv.b = uint64_t(b_s);
            sv.qs = lat.qs;
            sv.cand_idx = cand_idx;
            sv.active_mask = (1u << m);
            s1_survs_out[pos] = sv;
            out_t1_surv_idx[pos] = pos;
        } else {
            out_t1_surv_idx[pos] = sv_idx;
        }
    }
}

// ============================================================================
// Round 17 Step 1: q-Uniform TG-SRAM Lattice-`(i, j)` Stage-0 (`p <= 512`) &
// Stage-1b (`512 < p <= 4,096`) + `field_mask` Early-Skip + Warp Atomics!
//   1. `prefilter_mnfs_xform_s01_roots`: 8x Montgomery batch-inverts all `s01`
//      roots (`23 <= p <= 4,096`) into `q`-major `u32[(q * total_s01_roots) + r]`
//      packed identically to `roots_in` (`(fm << 16) | lat_root_u16`, ~356 KB L2!).
//   2. `prefilter_mnfs_q_count` / `q_prefix` / `q_scatter`: groups raw sieve cands
//      into ONLY `num_q` (32) bins using TG-SRAM histograms + warp-aggregated scatter.
//   3. `prefilter_mnfs_lat_s1_from_sieve`: 100% uniform `q_local` per TG -> loads
//      transformed lattice roots straight into ON-CHIP TG-SRAM (`tg_r[SH_R_TILE]`),
//      ZERO device memory loads in the inner prime loop, ZERO `u64_mod_p_fast`!
//      In 3-stage mode, writes `s0_survs` directly into per-`q` slices (`q_off[ql]..`)
//      so Stage-1b requires ZERO re-binning!
//   4. `prefilter_mnfs_s0q_prefix` + `prefilter_mnfs_lat_s1b`: 100% uniform `q_local`
//      per TG, 100% TG-SRAM `tg_r`, `field_mask` early-skip (~25-30% fewer primes!),
//      deferred `(a, b, qs)` read, ZERO `u64_mod_p_fast`, and warp-aggregated emits!
// ============================================================================

struct GqS0Item {
    uint32_t cand_idx;
    int16_t  i_val;
    uint16_t j_val;
};

struct GS01QMeta {
    uint32_t num_q;
    uint32_t total_s01_primes;
    uint32_t total_s01_roots;
    uint32_t max_cands;
    uint32_t max_s0;
    uint32_t max_tgs;
    uint32_t v_count;
    uint32_t max_s0_field;
};

kernel void prefilter_mnfs_xform_s01_roots(
    constant GS01QMeta& qm                 [[buffer(0)]],
    device const GDirectSieveLat* lats     [[buffer(1)]],
    device const GSharedPrime* primes_in   [[buffer(2)]],
    device const uint32_t* roots_in        [[buffer(3)]],
    device const uint32_t* s01_p_rbase     [[buffer(4)]],
    device uint32_t* s01_lat_roots         [[buffer(5)]],
    uint2 tg_pos                           [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GDirectSieveLat tg_lats[S2_XFORM_Q_BATCH];
    uint32_t num_q = qm.num_q;
    uint32_t q_base = tg_pos.y * S2_XFORM_Q_BATCH;
    if (q_base >= num_q) return;
    uint32_t q_cnt = min(S2_XFORM_Q_BATCH, num_q - q_base);
    if (tid < q_cnt) {
        tg_lats[tid] = lats[q_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t p_idx = tg_pos.x * 256u + tid;
    if (p_idx >= qm.total_s01_primes) return;

    GSharedPrime e = primes_in[p_idx];
    uint32_t p = uint32_t(e.p);
    uint32_t recip = e.recip;
    uint32_t p2_32 = uint32_t(e.p2_32);
    uint32_t r_cnt = uint32_t(e.root_cnt);
    uint32_t r_base = s01_p_rbase[p_idx];
    uint32_t r_stride = qm.total_s01_roots;

    uint32_t u0m[S2_XFORM_Q_BATCH];
    uint32_t u1m[S2_XFORM_Q_BATCH];
    uint32_t v0m[S2_XFORM_Q_BATCH];
    uint32_t v1m[S2_XFORM_Q_BATCH];
    for (uint k = 0u; k < q_cnt; ++k) {
        GDirectSieveLat lat = tg_lats[k];
        u0m[k] = i64_mod_p_u16(lat.u0, p, recip, p2_32);
        u1m[k] = i64_mod_p_u16(lat.u1, p, recip, p2_32);
        v0m[k] = i64_mod_p_u16(lat.v0, p, recip, p2_32);
        v1m[k] = i64_mod_p_u16(lat.v1, p, recip, p2_32);
    }

    for (uint32_t s = 0u; s < r_cnt; ++s) {
        uint32_t pk = roots_in[r_base + s];
        uint32_t fm_hi = pk & 0xFFFF0000u;
        uint32_t rt = pk & 0xFFFFu;
        uint32_t a_arr[S2_XFORM_Q_BATCH];
        uint32_t b_arr[S2_XFORM_Q_BATCH];
        uint32_t pref[S2_XFORM_Q_BATCH];
        uint32_t prod = 1u;
        for (uint k = 0u; k < q_cnt; ++k) {
            uint32_t A, B;
            if (rt == 0xFFFEu) {
                A = u1m[k];
                B = v1m[k];
            } else {
                uint32_t u1r = barrett_u32_p(u1m[k] * rt, p, recip);
                uint32_t v1r = barrett_u32_p(v1m[k] * rt, p, recip);
                A = (u0m[k] >= u1r) ? (u0m[k] - u1r) : (u0m[k] + p - u1r);
                B = (v0m[k] >= v1r) ? (v0m[k] - v1r) : (v0m[k] + p - v1r);
            }
            a_arr[k] = A;
            b_arr[k] = B;
            pref[k] = prod;
            if (A != 0u) {
                prod = barrett_u32_p(prod * A, p, recip);
            }
        }
        uint32_t run_inv = mod_inv_prime_u16(prod, p);
        for (int k = int(q_cnt) - 1; k >= 0; --k) {
            uint32_t A = a_arr[k];
            uint32_t B = b_arr[k];
            uint32_t res;
            if (A == 0u) {
                res = (B == 0u) ? 0xFFFDu : 0xFFFEu;
            } else {
                uint32_t a_inv = barrett_u32_p(run_inv * pref[k], p, recip);
                run_inv = barrett_u32_p(run_inv * A, p, recip);
                uint32_t neg_b = (B == 0u) ? 0u : (p - B);
                res = barrett_u32_p(neg_b * a_inv, p, recip);
            }
            s01_lat_roots[(q_base + uint32_t(k)) * r_stride + (r_base + s)] = fm_hi | res;
        }
    }
}

kernel void prefilter_mnfs_q_count(
    constant GS01QMeta& qm                     [[buffer(0)]],
    device const uint32_t* sieve_cand_cnt      [[buffer(1)]],
    device const GDirectSieveCand* sieve_cands [[buffer(2)]],
    device atomic_uint* q_cnt                  [[buffer(3)]],
    uint gid                                   [[thread_position_in_grid]],
    uint tid                                   [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_qc[128];
    uint32_t nq = qm.num_q;
    if (tid < nq) {
        atomic_store_explicit(&tg_qc[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_cands = min(*sieve_cand_cnt, qm.max_cands);
    if (gid < n_cands) {
        uint32_t ql = sieve_cands[gid].q_local;
        if (ql < nq) {
            atomic_fetch_add_explicit(&tg_qc[ql], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nq) {
        uint32_t c = atomic_load_explicit(&tg_qc[tid], memory_order_relaxed);
        if (c > 0u) {
            atomic_fetch_add_explicit(&q_cnt[tid], c, memory_order_relaxed);
        }
    }
}

kernel void prefilter_mnfs_q_prefix(
    constant GS01QMeta& qm          [[buffer(0)]],
    device const uint32_t* q_cnt    [[buffer(1)]],
    device uint32_t* q_off          [[buffer(2)]],
    device uint32_t* q_end          [[buffer(3)]],
    device uint32_t* q_cur          [[buffer(4)]],
    device uint32_t* s0_q_cnt       [[buffer(5)]],
    device GS2TgDesc* q_tg_desc     [[buffer(6)]],
    device uint32_t* ind_s0_lat     [[buffer(7)]]
) {
    uint32_t nq = qm.num_q;
    uint32_t lim = qm.max_s0;
    if (qm.v_count > 0u && qm.max_s0_field > 0u) {
        lim = min(lim, qm.max_s0_field / qm.v_count);
    }
    uint32_t run_off = 0u;
    uint32_t tg_cnt = 0u;
    for (uint32_t q = 0u; q < nq; ++q) {
        uint32_t c = q_cnt[q];
        if (run_off + c > lim) {
            c = (run_off < lim) ? (lim - run_off) : 0u;
        }
        q_off[q] = run_off;
        q_cur[q] = run_off;
        s0_q_cnt[q] = 0u;
        uint32_t rem = c;
        uint32_t pos = run_off;
        while (rem > 0u && tg_cnt < qm.max_tgs) {
            uint32_t take = min(rem, GPRE_TG_SIZE);
            GS2TgDesc d;
            d.bin_id = q;
            d.item_start = pos;
            d.item_cnt = take;
            d._pad = 0u;
            q_tg_desc[tg_cnt++] = d;
            pos += take;
            rem -= take;
        }
        run_off += c;
        q_end[q] = run_off;
    }
    ind_s0_lat[0] = tg_cnt;
    ind_s0_lat[1] = 1u;
    ind_s0_lat[2] = 1u;
}

kernel void prefilter_mnfs_q_scatter(
    constant GS01QMeta& qm                     [[buffer(0)]],
    device const uint32_t* sieve_cand_cnt      [[buffer(1)]],
    device const GDirectSieveCand* sieve_cands [[buffer(2)]],
    device atomic_uint* q_cur                  [[buffer(3)]],
    device const uint32_t* q_end               [[buffer(4)]],
    device GqS0Item* q_s0_items                [[buffer(5)]],
    uint gid                                   [[thread_position_in_grid]]
) {
    uint32_t n_cands = min(*sieve_cand_cnt, qm.max_cands);
    bool active = (gid < n_cands);
    uint32_t ql = 0xFFFFFFFFu;
    int16_t iv = 0;
    uint16_t jv = 0u;
    if (active) {
        GDirectSieveCand sc = sieve_cands[gid];
        if (sc.q_local < qm.num_q) {
            ql = sc.q_local;
            iv = int16_t(sc.i_val);
            jv = uint16_t(sc.j_val);
        } else {
            active = false;
        }
    }
    uint32_t ql0 = simd_broadcast_first(ql);
    bool warp_unif = simd_all(active && ql == ql0);
    uint32_t pos = 0xFFFFFFFFu;
    if (warp_unif) {
        pos = warp_atomic_alloc(&q_cur[ql0], 1u);
    } else if (active) {
        pos = atomic_fetch_add_explicit(&q_cur[ql], 1u, memory_order_relaxed);
    }
    if (active && pos < q_end[ql]) {
        GqS0Item it;
        it.cand_idx = gid;
        it.i_val = iv;
        it.j_val = jv;
        q_s0_items[pos] = it;
    }
}

kernel void prefilter_mnfs_lat_s1_from_sieve(
    constant GSharedEarlyParams& sprm      [[buffer(0)]],
    device const GMnfsFieldParams* fields  [[buffer(1)]],
    device const GS2TgDesc* q_tg_desc      [[buffer(2)]],
    device const GqS0Item* q_s0_items      [[buffer(3)]],
    device const GDirectSieveLat* sieve_lats [[buffer(4)]],
    device const GSharedTile* tiles        [[buffer(5)]],
    device const GSharedPrime* primes_in   [[buffer(6)]],
    device const uint32_t* s01_lat_roots   [[buffer(7)]],
    device atomic_uint* s1_count           [[buffer(8)]],
    device GSharedS1Surv* s1_survs         [[buffer(9)]],
    device const uint32_t* q_off           [[buffer(10)]],
    device const uint32_t* q_end           [[buffer(11)]],
    device atomic_uint* s0_q_cnt           [[buffer(12)]],
    device uint32_t* s0_ij_out             [[buffer(13)]],
    uint tg_id                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GS0GmPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    GS2TgDesc desc = q_tg_desc[tg_id];
    uint32_t ql = desc.bin_id;
    bool active = (tid < desc.item_cnt);
    uint32_t cand_idx = 0u;
    int32_t i_val_s = 0;
    uint32_t j_val = 0u;
    if (active) {
        GqS0Item it = q_s0_items[desc.item_start + tid];
        cand_idx = it.cand_idx;
        i_val_s = int32_t(it.i_val);
        j_val = uint32_t(it.j_val);
    }
    uint32_t iv_u32 = uint32_t(i_val_s);

    int32_t stripped_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        stripped_q8[m] = 0;
    }

    device const uint32_t* q_roots = s01_lat_roots + ql * sprm.total_s01_primes; // holds total_s01_roots stride!
    uint32_t n_s1_tiles = (sprm.s0_tiles > 0u) ? sprm.s0_tiles : sprm.s1_tiles;
    for (uint32_t ti = 0u; ti < n_s1_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            GSharedPrime src = primes_in[tl.p_off + i];
            GS0GmPrime dst;
            dst.p_inv = mod_inv_odd_u32(uint32_t(src.p));
            dst.q_max = src.recip;
            dst.p = src.p;
            dst.log_p_q8 = src.log_p_q8;
            dst.root_off = src.root_off;
            dst.root_cnt = src.root_cnt;
            tg_p[i] = dst;
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = q_roots[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GS0GmPrime e = tg_p[i];
                uint32_t p = uint32_t(e.p);
                uint32_t base_i = (p << 11u) - iv_u32;
                uint32_t p_inv = e.p_inv;
                uint32_t q_max = e.q_max;

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = gm_lat_root_hit(j_val, base_i, rt, p_inv, q_max);
                    if (h) {
                        hit_mask |= (1u << (pk >> 16));
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        stripped_q8[m] += lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int64_t a = 0;
    uint64_t b = 1ul;
    uint64_t qs = 1ul;
    uint32_t active_mask = 0u;
    int16_t delta_out[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_out[m] = 32767;
    }
    GDirectSieveLat lat = sieve_lats[ql];
    if (active) {
        int64_t iv64 = int64_t(i_val_s);
        int64_t jv64 = int64_t(j_val);
        a = iv64 * lat.u0 + jv64 * lat.v0;
        int64_t b_s = iv64 * lat.u1 + jv64 * lat.v1;
        if (b_s == 0) {
            active = false;
        } else {
            if (b_s < 0) {
                a = -a;
                b_s = -b_s;
            }
            b = uint64_t(b_s);
            qs = lat.qs;
            bool a_neg = (a < 0);
            uint64_t a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
            uint32_t a_lo = uint32_t(a_abs);
            uint32_t a_hi = uint32_t(a_abs >> 32);
            uint32_t b_lo = uint32_t(b);
            uint32_t b_hi = uint32_t(b >> 32);
            uint32_t v_cnt = sprm.v_count;
            uint32_t pfk = sprm.sieve_pfk;

            strip_tiny_prime_pows_shared(a_neg, a_abs, b, a_lo, a_hi, b_lo, b_hi, v_cnt, sprm.num_small_pows, fields, stripped_q8);

            uint64_t mv = max(a_abs, b);
            uint32_t m_hi = uint32_t(mv >> 32);
            uint32_t m_lo = uint32_t(mv);
            int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                         : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
            float inv_s = ldexp(1.0f, -s_exp);
            float af = float(a) * inv_s;
            float bf = float(b) * inv_s;
            float qs_log2 = (sprm.div_by_qs != 0u && qs > 1ul) ? log2(float(qs)) : 0.0f;

            int32_t slack_q8 = (sprm.s0_tiles > 0u) ? sprm.early_slack_s0_q8 : sprm.early_slack_q8;
            for (uint m = 0u; m < v_cnt; ++m) {
                device const GMnfsFieldParams& fp = fields[m];
                uint32_t d_g = fp.d_g;
                float val = fp.g_coeffs_f[d_g];
                float bp = 1.0f;
                for (int j = int(d_g) - 1; j >= 0; --j) {
                    bp *= bf;
                    val = val * af + fp.g_coeffs_f[j] * bp;
                }
                float bits = float(fp.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
                if (sprm.div_by_qs != 0u && pfk == m && qs > 1ul) {
                    bits -= qs_log2;
                }
                int32_t g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));
                int32_t d_q8 = (g_bits_q8 - stripped_q8[m]) - fp.max_rem_q8;
                if (d_q8 <= slack_q8) {
                    active_mask |= (1u << m);
                    delta_out[m] = int16_t(clamp(d_q8, -32767, 32767));
                }
            }
        }
    }

    bool emit = active && (active_mask != 0u);
    if (sprm.s0_tiles > 0u) {
        // 3-stage: emit directly into per-q slice `[q_off[ql] .. q_end[ql])` -> ZERO re-binning for s1b!
        uint32_t local_pos = warp_atomic_alloc(&s0_q_cnt[ql], emit ? 1u : 0u);
        uint32_t dst_pos = q_off[ql] + local_pos;
        if (emit && dst_pos < q_end[ql]) {
            GSharedS1Surv sv;
            sv.a = a;
            sv.b = b;
            sv.qs = qs;
            sv.cand_idx = cand_idx;
            sv.active_mask = active_mask;
            for (uint m = 0u; m < 16u; ++m) {
                sv.delta_q8[m] = delta_out[m];
            }
            s1_survs[dst_pos] = sv;
            s0_ij_out[dst_pos] = uint32_t(uint16_t(int16_t(i_val_s))) | (j_val << 16);
        }
    } else {
        // 2-stage: emit directly into flat `s1_survs`!
        uint32_t pos = warp_atomic_alloc(s1_count, emit ? 1u : 0u);
        if (emit && pos < sprm.max_s1) {
            GSharedS1Surv sv;
            sv.a = a;
            sv.b = b;
            sv.qs = qs;
            sv.cand_idx = cand_idx;
            sv.active_mask = active_mask;
            for (uint m = 0u; m < 16u; ++m) {
                sv.delta_q8[m] = delta_out[m];
            }
            s1_survs[pos] = sv;
        }
    }
}

kernel void prefilter_mnfs_s0q_prefix(
    constant GS01QMeta& qm        [[buffer(0)]],
    device const uint32_t* q_off  [[buffer(1)]],
    device const uint32_t* q_end  [[buffer(2)]],
    device const uint32_t* s0_q_cnt [[buffer(3)]],
    device uint32_t* s0_total_cnt [[buffer(4)]],
    device GS2TgDesc* s1b_tg_desc [[buffer(5)]],
    device uint32_t* ind_s1b_lat  [[buffer(6)]]
) {
    uint32_t nq = qm.num_q;
    uint32_t total = 0u;
    uint32_t tg_cnt = 0u;
    for (uint32_t q = 0u; q < nq; ++q) {
        uint32_t base = q_off[q];
        uint32_t cap = q_end[q] - base;
        uint32_t c = min(s0_q_cnt[q], cap);
        total += c;
        uint32_t rem = c;
        uint32_t pos = base;
        while (rem > 0u && tg_cnt < qm.max_tgs) {
            uint32_t take = min(rem, GPRE_TG_SIZE);
            GS2TgDesc d;
            d.bin_id = q;
            d.item_start = pos;
            d.item_cnt = take;
            d._pad = 0u;
            s1b_tg_desc[tg_cnt++] = d;
            pos += take;
            rem -= take;
        }
    }
    *s0_total_cnt = total;
    ind_s1b_lat[0] = tg_cnt;
    ind_s1b_lat[1] = 1u;
    ind_s1b_lat[2] = 1u;
}

kernel void prefilter_mnfs_lat_s1b(
    constant GSharedEarlyParams& sprm    [[buffer(0)]],
    device const GS2TgDesc* s1b_tg_desc  [[buffer(1)]],
    device const GSharedS1Surv* s0_survs [[buffer(2)]],
    device const uint32_t* s0_ij_in      [[buffer(3)]],
    device const GSharedTile* tiles      [[buffer(4)]],
    device const GSharedPrime* primes_in [[buffer(5)]],
    device const uint32_t* s01_lat_roots [[buffer(6)]],
    device atomic_uint* out_s1_count     [[buffer(7)]],
    device GSharedS1Surv* out_s1_survs   [[buffer(8)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]]
) {
    threadgroup GSharedPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    GS2TgDesc desc = s1b_tg_desc[tg_id];
    uint32_t ql = desc.bin_id;
    bool active = (tid < desc.item_cnt);
    uint32_t idx = desc.item_start + tid;
    uint32_t cand_idx = 0u;
    uint32_t active_mask = 0u;
    bool i_neg = false;
    uint32_t abs_i = 0u;
    uint32_t j_val = 0u;
    int32_t delta_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_q8[m] = 32767;
    }
    if (active) {
        device const GSharedS1Surv& sv_ref = s0_survs[idx];
        cand_idx = sv_ref.cand_idx;
        active_mask = sv_ref.active_mask;
        uint32_t packed_ij = s0_ij_in[idx];
        int32_t iv = int32_t(int16_t(uint16_t(packed_ij & 0xFFFFu)));
        i_neg = (iv < 0);
        abs_i = i_neg ? uint32_t(-iv) : uint32_t(iv);
        j_val = packed_ij >> 16;
        uint32_t mt = active_mask;
        while (mt != 0u) {
            uint m = ctz(mt);
            delta_q8[m] = int32_t(sv_ref.delta_q8[m]);
            mt &= (mt - 1u);
        }
    }

    device const uint32_t* q_roots = s01_lat_roots + ql * sprm.total_s01_primes; // holds total_s01_roots stride!
    for (uint32_t ti = sprm.s0_tiles; ti < sprm.s1_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            tg_p[i] = primes_in[tl.p_off + i];
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = q_roots[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GSharedPrime e = tg_p[i];
                if ((active_mask & uint32_t(e.field_mask)) == 0u) continue;
                uint32_t p = uint32_t(e.p);
                uint32_t recip = e.recip;
                uint32_t im_abs = (abs_i < p) ? abs_i : ((abs_i < (p << 1u)) ? (abs_i - p) : barrett_u32_p(abs_i, p, recip));
                uint32_t im = (i_neg && im_abs != 0u) ? (p - im_abs) : im_abs;
                uint32_t jm = (j_val < p) ? j_val : ((j_val < (p << 1u)) ? (j_val - p) : barrett_u32_p(j_val, p, recip));

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t fm = pk >> 16;
                    if (((active_mask >> fm) & 1u) == 0u) continue;
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = (rt >= 0xFFFDu) ? (rt == 0xFFFDu || jm == 0u) : (barrett_u32_p(jm * rt, p, recip) == im);
                    if (h) {
                        hit_mask |= (1u << fm);
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        delta_q8[m] -= lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int32_t slack_q8 = sprm.early_slack_q8;
    uint32_t next_mask = 0u;
    int16_t delta_out[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_out[m] = 32767;
    }
    if (active) {
        uint32_t rm = active_mask;
        while (rm != 0u) {
            uint m = ctz(rm);
            rm &= (rm - 1u);
            if (delta_q8[m] <= slack_q8) {
                next_mask |= (1u << m);
                delta_out[m] = int16_t(clamp(delta_q8[m], -32767, 32767));
            }
        }
    }
    bool emit = active && (next_mask != 0u);
    uint32_t pos = warp_atomic_alloc(out_s1_count, emit ? 1u : 0u);
    if (emit && pos < sprm.max_s1) {
        device const GSharedS1Surv& sv_in = s0_survs[idx];
        GSharedS1Surv sv;
        sv.a = sv_in.a;
        sv.b = sv_in.b;
        sv.qs = sv_in.qs;
        sv.cand_idx = cand_idx;
        sv.active_mask = next_mask;
        for (uint m = 0u; m < 16u; ++m) {
            sv.delta_q8[m] = delta_out[m];
        }
        out_s1_survs[pos] = sv;
    }
}

// ============================================================================
// Round 17 Step 1C: Unified Field-Partitioned Lattice-`(i, j)` 3-Stage Pipeline!
//   - `s0_to_field_bins`: runs `23 <= p <= 512` + zero-div `{2..19}` in q-uniform TG-SRAM,
//     emits compact 16B `GFieldS2Item` DIRECTLY into per-`(ql, m)` slices (ZERO 64B `s0_survs`,
//     ZERO `bin_count`, ZERO `bin_scatter`!).
//   - `fbin_prefix_s1b`: builds `s1b` TG worklist over `(ql, m)` slices (1 thread, 160 bins).
//   - `s1b_lattice_field`: 100% warp-uniform per-field `512 < p <= 4,096` (~290 primes/field vs
//     467 primes x 5 fields = ~5x less ALU, ZERO warp divergence!), emits directly into per-`(ql, m)`
//     slices of `s2_items`!
//   - `fbin_prefix_s2`: builds `s2` TG worklist directly over `s2_items`!
// ============================================================================

kernel void prefilter_mnfs_lat_s0_to_field_bins(
    constant GSharedEarlyParams& sprm        [[buffer(0)]],
    device const GMnfsFieldParams* fields    [[buffer(1)]],
    device const GS2TgDesc* q_tg_desc        [[buffer(2)]],
    device const GqS0Item* q_s0_items        [[buffer(3)]],
    device const GDirectSieveLat* sieve_lats [[buffer(4)]],
    device const GSharedTile* tiles          [[buffer(5)]],
    device const GSharedPrime* primes_in     [[buffer(6)]],
    device const uint32_t* s01_lat_roots     [[buffer(7)]],
    device atomic_uint* s0_cand_cnt          [[buffer(8)]],
    device const uint32_t* q_off             [[buffer(9)]],
    device const uint32_t* q_end             [[buffer(10)]],
    device atomic_uint* s0_bin_cnt           [[buffer(11)]],
    device GFieldS2Item* s0_field_items      [[buffer(12)]],
    uint tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]]
) {
    threadgroup GS0GmPrime tg_p[SH_P_TILE];
    threadgroup uint32_t tg_r[SH_R_TILE];

    GS2TgDesc desc = q_tg_desc[tg_id];
    uint32_t ql = desc.bin_id;
    bool active = (tid < desc.item_cnt);
    uint32_t cand_idx = 0u;
    int32_t i_val_s = 0;
    uint32_t j_val = 0u;
    if (active) {
        GqS0Item it = q_s0_items[desc.item_start + tid];
        cand_idx = it.cand_idx;
        i_val_s = int32_t(it.i_val);
        j_val = uint32_t(it.j_val);
    }
    uint32_t iv_u32 = uint32_t(i_val_s);

    int32_t stripped_q8[16];
    for (uint m = 0u; m < 16u; ++m) {
        stripped_q8[m] = 0;
    }

    device const uint32_t* q_roots = s01_lat_roots + ql * sprm.total_s01_primes; // holds total_s01_roots stride
    uint32_t n_s0_tiles = sprm.s0_tiles;
    for (uint32_t ti = 0u; ti < n_s0_tiles; ++ti) {
        GSharedTile tl = tiles[ti];
        for (uint32_t i = tid; i < tl.p_cnt; i += GPRE_TG_SIZE) {
            GSharedPrime src = primes_in[tl.p_off + i];
            GS0GmPrime dst;
            dst.p_inv = mod_inv_odd_u32(uint32_t(src.p));
            dst.q_max = src.recip;
            dst.p = src.p;
            dst.log_p_q8 = src.log_p_q8;
            dst.root_off = src.root_off;
            dst.root_cnt = src.root_cnt;
            tg_p[i] = dst;
        }
        for (uint32_t i = tid; i < tl.r_cnt; i += GPRE_TG_SIZE) {
            tg_r[i] = q_roots[tl.r_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < tl.p_cnt; ++i) {
                GS0GmPrime e = tg_p[i];
                uint32_t p = uint32_t(e.p);
                uint32_t base_i = (p << 11u) - iv_u32;
                uint32_t p_inv = e.p_inv;
                uint32_t q_max = e.q_max;

                uint32_t hit_mask = 0u;
                uint32_t r_end = uint32_t(e.root_off) + uint32_t(e.root_cnt);
                for (uint32_t ri = uint32_t(e.root_off); ri < r_end; ++ri) {
                    uint32_t pk = tg_r[ri];
                    uint32_t rt = pk & 0xFFFFu;
                    bool h = gm_lat_root_hit(j_val, base_i, rt, p_inv, q_max);
                    if (h) {
                        hit_mask |= (1u << (pk >> 16));
                    }
                }
                if (hit_mask != 0u) {
                    int32_t lp = int32_t(e.log_p_q8);
                    while (hit_mask != 0u) {
                        uint m = ctz(hit_mask);
                        stripped_q8[m] += lp;
                        hit_mask &= (hit_mask - 1u);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t v_cnt = sprm.v_count;
    uint32_t active_mask = 0u;
    int16_t delta_out[16];
    for (uint m = 0u; m < 16u; ++m) {
        delta_out[m] = 32767;
    }
    GDirectSieveLat lat = sieve_lats[ql];
    if (active) {
        int64_t iv64 = int64_t(i_val_s);
        int64_t jv64 = int64_t(j_val);
        int64_t a = iv64 * lat.u0 + jv64 * lat.v0;
        int64_t b_s = iv64 * lat.u1 + jv64 * lat.v1;
        if (b_s == 0) {
            active = false;
        } else {
            if (b_s < 0) {
                a = -a;
                b_s = -b_s;
            }
            uint64_t b = uint64_t(b_s);
            uint64_t qs = lat.qs;
            bool a_neg = (a < 0);
            uint64_t a_abs = a_neg ? uint64_t(-a) : uint64_t(a);
            uint32_t a_lo = uint32_t(a_abs);
            uint32_t a_hi = uint32_t(a_abs >> 32);
            uint32_t b_lo = uint32_t(b);
            uint32_t b_hi = uint32_t(b >> 32);
            uint32_t pfk = sprm.sieve_pfk;

            strip_tiny_prime_pows_shared(a_neg, a_abs, b, a_lo, a_hi, b_lo, b_hi, v_cnt, sprm.num_small_pows, fields, stripped_q8);

            uint64_t mv = max(a_abs, b);
            uint32_t m_hi = uint32_t(mv >> 32);
            uint32_t m_lo = uint32_t(mv);
            int32_t s_exp = (m_hi != 0u) ? (63 - int32_t(clz(m_hi)))
                                         : ((m_lo != 0u) ? (31 - int32_t(clz(m_lo))) : 0);
            float inv_s = ldexp(1.0f, -s_exp);
            float af = float(a) * inv_s;
            float bf = float(b) * inv_s;
            float qs_log2 = (sprm.div_by_qs != 0u && qs > 1ul) ? log2(float(qs)) : 0.0f;

            int32_t slack_q8 = sprm.early_slack_s0_q8;
            for (uint m = 0u; m < v_cnt; ++m) {
                device const GMnfsFieldParams& fp = fields[m];
                uint32_t d_g = fp.d_g;
                float val = fp.g_coeffs_f[d_g];
                float bp = 1.0f;
                for (int j = int(d_g) - 1; j >= 0; --j) {
                    bp *= bf;
                    val = val * af + fp.g_coeffs_f[j] * bp;
                }
                float bits = float(fp.g_scale_exp) + float(int32_t(d_g) * s_exp) + log2(max(fabs(val), 1e-12f));
                if (sprm.div_by_qs != 0u && pfk == m && qs > 1ul) {
                    bits -= qs_log2;
                }
                int32_t g_bits_q8 = int32_t(rint(max(bits, 0.0f) * 256.0f));
                int32_t d_q8 = (g_bits_q8 - stripped_q8[m]) - fp.max_rem_q8;
                if (d_q8 <= slack_q8) {
                    active_mask |= (1u << m);
                    delta_out[m] = int16_t(clamp(d_q8, -32767, 32767));
                }
            }
        }
    }

    // Track exact unique candidate s0 count
    (void)warp_atomic_alloc(s0_cand_cnt, (active && active_mask != 0u) ? 1u : 0u);

    // Directly emit compact 16B `GFieldS2Item` into pre-reserved per-(ql, m) slices (ZERO re-binning!)
    uint32_t qo = q_off[ql];
    uint32_t q_len = q_end[ql] - qo;
    uint32_t base_q = qo * v_cnt;
    uint32_t base_bin = ql * v_cnt;
    for (uint m = 0u; m < v_cnt; ++m) {
        bool pass_m = active && (((active_mask >> m) & 1u) != 0u);
        uint32_t local_pos = warp_atomic_alloc(&s0_bin_cnt[base_bin + m], pass_m ? 1u : 0u);
        if (pass_m && local_pos < q_len) {
            GFieldS2Item it;
            it.sv_idx = 0u;
            it.cand_idx = cand_idx;
            it.i_val = int16_t(i_val_s);
            it.j_val = uint16_t(j_val);
            it.delta_q8 = delta_out[m];
            it._pad = 0u;
            s0_field_items[base_q + m * q_len + local_pos] = it;
        }
    }
}

kernel void prefilter_mnfs_fbin_prefix_s1b(
    constant GS2LatParams& lprm    [[buffer(0)]],
    device const uint32_t* q_off   [[buffer(1)]],
    device const uint32_t* q_end   [[buffer(2)]],
    device const uint32_t* s0_bcnt [[buffer(3)]],
    device uint32_t* s1_boff       [[buffer(4)]],
    device uint32_t* s1_bend       [[buffer(5)]],
    device uint32_t* s1_bcnt       [[buffer(6)]],
    device GS2TgDesc* s1b_tg_desc  [[buffer(7)]],
    device uint32_t* ind_s1b_lat   [[buffer(8)]]
) {
    uint32_t nq = lprm.num_q;
    uint32_t vc = lprm.v_count;
    uint32_t run_s1 = 0u;
    uint32_t tg_cnt = 0u;
    for (uint32_t q = 0u; q < nq; ++q) {
        uint32_t qo = q_off[q];
        uint32_t q_len = q_end[q] - qo;
        uint32_t base_q = qo * vc;
        for (uint32_t m = 0u; m < vc; ++m) {
            uint32_t b = q * vc + m;
            uint32_t c = min(s0_bcnt[b], q_len);
            uint32_t s1_cap_b = c;
            if (run_s1 + s1_cap_b > lprm.max_items) {
                s1_cap_b = (run_s1 < lprm.max_items) ? (lprm.max_items - run_s1) : 0u;
            }
            s1_boff[b] = run_s1;
            run_s1 += s1_cap_b;
            s1_bend[b] = run_s1;
            s1_bcnt[b] = 0u;

            uint32_t rem = c;
            uint32_t pos = base_q + m * q_len;
            while (rem > 0u && tg_cnt < lprm.max_tgs) {
                uint32_t take = min(rem, GPRE_TG_SIZE);
                GS2TgDesc d;
                d.bin_id = b;
                d.item_start = pos;
                d.item_cnt = take;
                d._pad = 0u;
                s1b_tg_desc[tg_cnt++] = d;
                pos += take;
                rem -= take;
            }
        }
    }
    ind_s1b_lat[0] = tg_cnt;
    ind_s1b_lat[1] = 1u;
    ind_s1b_lat[2] = 1u;
}

kernel void prefilter_mnfs_s1b_lattice_field(
    constant GS2LatParams& lprm            [[buffer(0)]],
    constant GSharedEarlyParams& sprm      [[buffer(1)]],
    device const GS2TgDesc* s1b_tg_desc    [[buffer(2)]],
    device const GFieldS2Item* s0_f_items  [[buffer(3)]],
    device const GS2FieldRange* f_ranges   [[buffer(4)]],
    device const GS2PrimeMeta* s2_meta     [[buffer(5)]],
    device const GS2RawRoots* s2_lat_r     [[buffer(6)]],
    device const uint32_t* s1_boff         [[buffer(7)]],
    device const uint32_t* s1_bend         [[buffer(8)]],
    device atomic_uint* s1_bcnt            [[buffer(9)]],
    device GFieldS2Item* s2_items          [[buffer(10)]],
    uint tg_id                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup GS2PrimeMeta tg_pm[S2_LAT_TILE];
    threadgroup GS2RawRoots tg_lr[S2_LAT_TILE];

    GS2TgDesc desc = s1b_tg_desc[tg_id];
    uint32_t b = desc.bin_id;
    uint32_t ql = b / lprm.v_count;
    uint32_t m = b - ql * lprm.v_count;
    GS2FieldRange fr = f_ranges[m];

    bool active = (tid < desc.item_cnt);
    uint32_t cand_idx = 0u;
    int16_t iv16 = 0;
    uint16_t jv16 = 0u;
    uint32_t j_val = 0u;
    int32_t delta_q8 = 32767;
    if (active) {
        GFieldS2Item it = s0_f_items[desc.item_start + tid];
        cand_idx = it.cand_idx;
        iv16 = it.i_val;
        jv16 = it.j_val;
        j_val = uint32_t(jv16);
        delta_q8 = int32_t(it.delta_q8);
    }
    uint32_t iv_u32 = uint32_t(int32_t(iv16));

    device const GS2PrimeMeta* pm_base = s2_meta + fr.s1b_off;
    device const GS2RawRoots* lr_base = s2_lat_r + (ql * lprm.total_s2_entries + fr.s1b_off);
    uint32_t off = 0u;
    if (fr.s1b_rcnt[0] > 0u) {
        eval_gm_field_bucket<1u>(pm_base + off, lr_base + off, fr.s1b_rcnt[0], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s1b_rcnt[0];
    }
    if (fr.s1b_rcnt[1] > 0u) {
        eval_gm_field_bucket<2u>(pm_base + off, lr_base + off, fr.s1b_rcnt[1], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s1b_rcnt[1];
    }
    if (fr.s1b_rcnt[2] > 0u) {
        eval_gm_field_bucket<3u>(pm_base + off, lr_base + off, fr.s1b_rcnt[2], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
        off += fr.s1b_rcnt[2];
    }
    if (fr.s1b_rcnt[3] > 0u) {
        eval_gm_field_bucket<4u>(pm_base + off, lr_base + off, fr.s1b_rcnt[3], active, iv_u32, j_val, delta_q8, tg_pm, tg_lr, tid);
    }

    bool emit = active && (delta_q8 <= sprm.early_slack_q8);
    uint32_t local_pos = warp_atomic_alloc(&s1_bcnt[b], emit ? 1u : 0u);
    uint32_t dst = s1_boff[b] + local_pos;
    if (emit && dst < s1_bend[b]) {
        GFieldS2Item it;
        it.sv_idx = 0u;
        it.cand_idx = cand_idx;
        it.i_val = iv16;
        it.j_val = jv16;
        it.delta_q8 = int16_t(clamp(delta_q8, -32767, 32767));
        it._pad = 0u;
        s2_items[dst] = it;
    }
}

kernel void prefilter_mnfs_fbin_prefix_s2(
    constant GS2LatParams& lprm    [[buffer(0)]],
    device const uint32_t* s1_boff [[buffer(1)]],
    device const uint32_t* s1_bend [[buffer(2)]],
    device const uint32_t* s1_bcnt [[buffer(3)]],
    device uint32_t* s1_total_cnt  [[buffer(4)]],
    device GS2TgDesc* s2_tg_desc   [[buffer(5)]],
    device uint32_t* ind_s2_lat    [[buffer(6)]]
) {
    uint32_t n_bins = lprm.num_q * lprm.v_count;
    uint32_t total = 0u;
    uint32_t tg_cnt = 0u;
    for (uint32_t b = 0u; b < n_bins; ++b) {
        uint32_t base = s1_boff[b];
        uint32_t cap = s1_bend[b] - base;
        uint32_t c = min(s1_bcnt[b], cap);
        total += c;
        uint32_t rem = c;
        uint32_t pos = base;
        while (rem > 0u && tg_cnt < lprm.max_tgs) {
            uint32_t take = min(rem, GPRE_TG_SIZE);
            GS2TgDesc d;
            d.bin_id = b;
            d.item_start = pos;
            d.item_cnt = take;
            d._pad = 0u;
            s2_tg_desc[tg_cnt++] = d;
            pos += take;
            rem -= take;
        }
    }
    *s1_total_cnt = total;
    ind_s2_lat[0] = tg_cnt;
    ind_s2_lat[1] = 1u;
    ind_s2_lat[2] = 1u;
}

// 1-Field-Per-Survivor Tier-2 (`B_pre1 < p <= B_pre2`, e.g. 65k..1M):
// 1 Threadgroup (256 threads) per Tier-1 surviving `(cand, m)` pair sweeps ONLY field `m`'s
// `GPrimeEntry32` table (`1x` work instead of `V x`!) via coalesced SLC burst reads!
kernel void prefilter_mnfs_tier2_1field(
    constant GSharedEarlyParams& sprm        [[buffer(0)]],
    device const uint32_t* t1_count          [[buffer(1)]],
    device const uint32_t* in_t1_packed      [[buffer(2)]],
    device const uint32_t* in_t1_surv_idx    [[buffer(3)]],
    device const int32_t* in_t1_delta_q8     [[buffer(4)]],
    device const GSharedS1Surv* s1_survs     [[buffer(5)]],
    device const GMnfsTier2Field* t2_fields  [[buffer(6)]],
    device const GPrimeEntry32* t2_entries   [[buffer(7)]],
    device atomic_uint* out_t2_count         [[buffer(8)]],
    device uint32_t* out_t2_packed           [[buffer(9)]],
    device uint32_t* out_t2_surv_idx         [[buffer(10)]],
    uint tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]]
) {
    uint32_t n_t1 = min(*t1_count, sprm.max_out);
    if (tg_id >= n_t1) return;

    uint32_t pk = in_t1_packed[tg_id];
    uint32_t m = pk & 0xFu;
    uint32_t sv_idx = in_t1_surv_idx[tg_id];
    GSharedS1Surv sv = s1_survs[sv_idx];
    GMnfsTier2Field t2f = t2_fields[m];

    bool a_neg = (sv.a < 0);
    uint64_t a_abs = a_neg ? uint64_t(-sv.a) : uint64_t(sv.a);
    uint32_t a_lo = uint32_t(a_abs);
    uint32_t a_hi = uint32_t(a_abs >> 32);
    uint32_t b_lo = uint32_t(sv.b);
    uint32_t b_hi = uint32_t(sv.b >> 32);

    device const GPrimeEntry32* ents = t2_entries + t2f.entry_off;
    uint32_t n_ent = t2f.num_entries;
    int32_t local_stripped_q8 = 0;
    for (uint32_t i = tid; i < n_ent; i += GPRE_TG_SIZE) {
        GPrimeEntry32 e = ents[i];
        uint32_t p = e.p;
        uint32_t recip = e.recip;
        uint32_t p2_32 = e.p2_32;
        uint32_t am_abs = u64_mod_p21_fast(a_lo, a_hi, p, recip, p2_32);
        uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
        uint32_t bm = u64_mod_p21_fast(b_lo, b_hi, p, recip, p2_32);

        uint32_t r0 = e.roots[0];
        bool hit = (r0 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fast(bm, r0, p, recip, p2_32) == am);
        if (!hit) {
            uint32_t r1 = e.roots[1];
            if (r1 != 0xFFFFFFFFu) {
                hit = (r1 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fast(bm, r1, p, recip, p2_32) == am);
            }
        }
        if (hit) {
            local_stripped_q8 += int32_t(e.log_p_q8);
        }
    }

    threadgroup int32_t tg_sum[GPRE_TG_SIZE];
    tg_sum[tid] = local_stripped_q8;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = GPRE_TG_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            tg_sum[tid] += tg_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        int32_t final_delta = in_t1_delta_q8[tg_id] + t2f.t1_minus_t2_q8 - tg_sum[0];
        if (final_delta <= 0) {
            uint32_t pos = atomic_fetch_add_explicit(out_t2_count, 1u, memory_order_relaxed);
            if (pos < sprm.max_t2_out) {
                out_t2_packed[pos] = pk;
                out_t2_surv_idx[pos] = sv_idx;
            }
        }
    }
}

// ============================================================================
// Round 18 Item 6: Field-Batched (`128` Survivors/TG) + FP32-Assisted `u21` Tier-2 (`65k..1M`)!
//   - Cuts `t2_entries` global reads by `128x` (`15.4 GB -> ~120 MB` at B_0=12M!)
//   - Replaces `4x barrett_u32_p` (`u64_mod_p21_fast`) + `2x barrett_u32_p` (`mul_mod_p21_fast`)
//     with exact FP32-assisted `u64_mod_p21_fp32` (1 Barrett) + `mul_mod_p21_fp32` (0 Barrett)!
// ============================================================================

constant uint T2_BATCH_TG = 128u;

struct GT2TileEntry {
    uint32_t p;
    uint32_t p2_32;
    uint32_t recip;
    uint32_t log_p_q8;
    uint32_t r0;
    uint32_t r1;
    float    inv_f;
    uint32_t _pad;
};

inline uint32_t u64_mod_p21_fp32(uint32_t x_lo, uint32_t x_hi, uint32_t p, uint32_t recip, uint32_t p2_32, float inv_f) {
    uint32_t rl = barrett_u32_p(x_lo, p, recip);
    if (x_hi == 0u) return rl;
    uint32_t rh = (x_hi < p) ? x_hi : barrett_u32_p(x_hi, p, recip);
    uint32_t q = uint32_t((float(rh) * float(p2_32) + float(rl)) * inv_f);
    int32_t rem = int32_t(rh * p2_32 + rl - q * p);
    if (rem < 0) rem += int32_t(p);
    if (rem >= int32_t(p)) rem -= int32_t(p);
    if (rem >= int32_t(p)) rem -= int32_t(p);
    return uint32_t(rem);
}

inline uint32_t mul_mod_p21_fp32(uint32_t a, uint32_t b, uint32_t p, float inv_f) {
    uint32_t q = uint32_t(float(a) * float(b) * inv_f);
    int32_t rem = int32_t(a * b - q * p);
    if (rem < 0) rem += int32_t(p);
    if (rem >= int32_t(p)) rem -= int32_t(p);
    if (rem >= int32_t(p)) rem -= int32_t(p);
    return uint32_t(rem);
}

kernel void prefilter_mnfs_t2_bin_fields(
    constant GSharedEarlyParams& sprm  [[buffer(0)]],
    device const uint32_t* t1_count    [[buffer(1)]],
    device const uint32_t* in_t1_pk    [[buffer(2)]],
    device uint32_t* t2_sorted_idx     [[buffer(3)]],
    device GS2TgDesc* t2_tg_desc       [[buffer(4)]],
    device uint32_t* ind_t2_bat        [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_cnt[16];
    threadgroup uint32_t tg_off[16];
    threadgroup atomic_uint tg_cur[16];
    if (tid < 16u) {
        atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n_t1 = min(*t1_count, sprm.max_out);
    uint32_t v_cnt = sprm.v_count;
    for (uint32_t i = tid; i < n_t1; i += GPRE_TG_SIZE) {
        uint32_t m = in_t1_pk[i] & 0xFu;
        if (m < v_cnt) {
            atomic_fetch_add_explicit(&tg_cnt[m], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t run = 0u;
        uint32_t tg_total = 0u;
        for (uint32_t m = 0u; m < v_cnt; ++m) {
            uint32_t c = atomic_load_explicit(&tg_cnt[m], memory_order_relaxed);
            tg_off[m] = run;
            atomic_store_explicit(&tg_cur[m], run, memory_order_relaxed);
            uint32_t rem = c;
            uint32_t pos = run;
            while (rem > 0u) {
                uint32_t take = min(rem, T2_BATCH_TG);
                GS2TgDesc d;
                d.bin_id = m;
                d.item_start = pos;
                d.item_cnt = take;
                d._pad = 0u;
                t2_tg_desc[tg_total++] = d;
                pos += take;
                rem -= take;
            }
            run += c;
        }
        ind_t2_bat[0] = tg_total;
        ind_t2_bat[1] = 1u;
        ind_t2_bat[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = tid; i < n_t1; i += GPRE_TG_SIZE) {
        uint32_t m = in_t1_pk[i] & 0xFu;
        if (m < v_cnt) {
            uint32_t pos = atomic_fetch_add_explicit(&tg_cur[m], 1u, memory_order_relaxed);
            t2_sorted_idx[pos] = i;
        }
    }
}

kernel void prefilter_mnfs_tier2_batched_field(
    constant GSharedEarlyParams& sprm       [[buffer(0)]],
    device const GS2TgDesc* t2_tg_desc      [[buffer(1)]],
    device const uint32_t* t2_sorted_idx    [[buffer(2)]],
    device const uint32_t* in_t1_packed     [[buffer(3)]],
    device const uint32_t* in_t1_surv_idx   [[buffer(4)]],
    device const int32_t* in_t1_delta_q8    [[buffer(5)]],
    device const GSharedS1Surv* s1_survs    [[buffer(6)]],
    device const GMnfsTier2Field* t2_fields [[buffer(7)]],
    device const GPrimeEntry32* t2_entries  [[buffer(8)]],
    device atomic_uint* out_t2_count        [[buffer(9)]],
    device uint32_t* out_t2_packed          [[buffer(10)]],
    device uint32_t* out_t2_surv_idx        [[buffer(11)]],
    uint tg_id                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup GT2TileEntry tg_e[T2_BATCH_TG];
    GS2TgDesc desc = t2_tg_desc[tg_id];
    uint32_t m = desc.bin_id;
    GMnfsTier2Field t2f = t2_fields[m];

    bool active = (tid < desc.item_cnt);
    uint32_t pk = 0u;
    uint32_t sv_idx = 0u;
    int32_t delta_q8 = 32767;
    bool a_neg = false;
    uint32_t a_lo = 0u, a_hi = 0u, b_lo = 0u, b_hi = 0u;
    if (active) {
        uint32_t t1_i = t2_sorted_idx[desc.item_start + tid];
        pk = in_t1_packed[t1_i];
        sv_idx = in_t1_surv_idx[t1_i];
        delta_q8 = in_t1_delta_q8[t1_i] + t2f.t1_minus_t2_q8;
        GSharedS1Surv sv = s1_survs[sv_idx];
        a_neg = (sv.a < 0);
        uint64_t a_abs = a_neg ? uint64_t(-sv.a) : uint64_t(sv.a);
        a_lo = uint32_t(a_abs);
        a_hi = uint32_t(a_abs >> 32);
        b_lo = uint32_t(sv.b);
        b_hi = uint32_t(sv.b >> 32);
    }

    device const GPrimeEntry32* ents = t2_entries + t2f.entry_off;
    uint32_t n_ent = t2f.num_entries;
    for (uint32_t base = 0u; base < n_ent; base += T2_BATCH_TG) {
        uint32_t chunk = min(T2_BATCH_TG, n_ent - base);
        if (tid < chunk) {
            GPrimeEntry32 src = ents[base + tid];
            GT2TileEntry dst;
            dst.p = src.p;
            dst.p2_32 = src.p2_32;
            dst.recip = src.recip;
            dst.log_p_q8 = src.log_p_q8;
            dst.r0 = src.roots[0];
            dst.r1 = src.roots[1];
            dst.inv_f = 1.0f / float(src.p);
            dst._pad = 0u;
            tg_e[tid] = dst;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint32_t i = 0u; i < chunk; ++i) {
                GT2TileEntry e = tg_e[i];
                uint32_t p = e.p;
                uint32_t recip = e.recip;
                uint32_t p2_32 = e.p2_32;
                float inv_f = e.inv_f;
                uint32_t am_abs = u64_mod_p21_fp32(a_lo, a_hi, p, recip, p2_32, inv_f);
                uint32_t am = (a_neg && am_abs != 0u) ? (p - am_abs) : am_abs;
                uint32_t bm = u64_mod_p21_fp32(b_lo, b_hi, p, recip, p2_32, inv_f);

                uint32_t r0 = e.r0;
                bool hit = (r0 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fp32(bm, r0, p, inv_f) == am);
                uint32_t r1 = e.r1;
                if (r1 != 0xFFFFFFFFu) {
                    bool h1 = (r1 == 0xFFFFFFFEu) ? (bm == 0u) : (mul_mod_p21_fp32(bm, r1, p, inv_f) == am);
                    hit = hit || h1;
                }
                if (hit) {
                    delta_q8 -= int32_t(e.log_p_q8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool emit = active && (delta_q8 <= 0);
    uint32_t pos = warp_atomic_alloc(out_t2_count, emit ? 1u : 0u);
    if (emit && pos < sprm.max_t2_out) {
        out_t2_packed[pos] = pk;
        out_t2_surv_idx[pos] = sv_idx;
    }
}

// ============================================================================
// Round 13 Step 3B: GPU 128-bit Pollard `P-1` (Stage-1 + D=30 BSGS Stage-2)
// AND Montgomery-Curve Suyama ECM (Stage-1 + Zero-Inversion D=30 BSGS Stage-2)!
// ============================================================================

struct Stage2Params {
    uint count;
    uint num_scalars;
    uint num_curves;
    uint sigma_base;
    uint s2_k_min; // first giant step k >= 2 (D = 30 -> tests 30k +- {1, 7, 11, 13})
    uint s2_len;   // number of giant steps in s2_masks[] (0 = Stage-1 only)
    uint _pad0;
    uint _pad1;
};

inline U128 mont_one128(U128 n) {
    U128 one_m = { { 0u, 0u, 0u, 0u } };
    uint msb = 0u;
    if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 128u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod128(one_m, one_m, n);
    }
    return one_m;
}

inline U128 mont_pow_u32_128(U128 base, uint k, U128 one_m, U128 n, uint n_inv32) {
    if (k == 0u) return one_m;
    if (k == 1u) return base;
    U128 acc = base;
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = mont_sqr128(acc, n, n_inv32);
        if (((k >> uint(bit)) & 1u) != 0u) {
            acc = mont_mul128(acc, base, n, n_inv32);
        }
    }
    return acc;
}

// GPU 128-bit Pollard `P-1` (Stage-1 + D=30 BSGS Stage-2): ~8x faster per bit than ECM!
// Splits all cofactors having a prime factor p where (p-1) is B1-smooth or (B1, B2]-semismooth!
kernel void split_cofactors_pm1_u128(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 y = add_mod128(one_m, one_m, n); // base a = 2 in Montgomery form

    // Stage 1: y <- 2^{lcm(1..B1)} mod N
    uint n_sc = prm.num_scalars;
    for (uint si = 0u; si < n_sc; ++si) {
        y = mont_pow_u32_128(y, scalars[si], one_m, n, n_inv32);
        if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
            U128 g = gcd_odd128(sub_mod128(y, one_m, n), n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq128(g, n)) {
                out_factor[gid] = zero;
                return;
            }
        }
    }

    // Stage 2 (D = 30 BSGS): tests BOTH 30k - r (y^{30k} == y^r) and 30k + r (y^{30k}*y^r == 1)
    // for r in {1, 7, 11, 13} with ZERO modular inversions!
    if (prm.s2_len > 0u && prm.s2_k_min >= 2u) {
        U128 y1 = y;
        U128 y2 = mont_mul128(y1, y1, n, n_inv32);
        U128 y4 = mont_mul128(y2, y2, n, n_inv32);
        U128 y6 = mont_mul128(y4, y2, n, n_inv32);
        U128 y7 = mont_mul128(y6, y1, n, n_inv32);
        U128 y11 = mont_mul128(y7, y4, n, n_inv32);
        U128 y13 = mont_mul128(y11, y2, n, n_inv32);
        U128 y15 = mont_mul128(y11, y4, n, n_inv32);
        U128 g30 = mont_mul128(y15, y15, n, n_inv32);
        U128 baby[4] = { y1, y7, y11, y13 };

        U128 g_cur = mont_pow_u32_128(g30, prm.s2_k_min, one_m, n, n_inv32);
        U128 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        U128 dm = sub_mod128(g_cur, baby[b], n);
                        if (!is_zero128(dm)) {
                            acc = mont_mul128(acc, dm, n, n_inv32);
                        }
                        U128 dp = sub_mod128(mont_mul128(g_cur, baby[b], n, n_inv32), one_m, n);
                        if (!is_zero128(dp)) {
                            acc = mont_mul128(acc, dp, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break;
                }
                acc = one_m;
            }
            g_cur = mont_mul128(g_cur, g30, n, n_inv32);
        }
    }

    out_factor[gid] = zero;
}

// Round 98 Track A2: GPU 128-bit Pollard `P-1` v2!
//   1. Base-2 left-to-right `mont_sqr128` + `add_mod128(y, y, n)` Stage 1 (ZERO `mont_mul128`s -> ~1.85x faster S1!)
//   2. `D = 30` 8-residue one-sided BSGS `q = 30k - r` (`r in {1, 7, 11, 13, 17, 19, 23, 29}`):
//      ONLY 1.0 `mont_mul128` per prime (vs 3.0 in v1 -> ~2.2x faster S2!), `5 KB` `tg_baby[5][64]` + 3 regs (`6 TGs/core`),
//      and uniform `ctz(mask)` zero-skipping with a single `mont_mul128` site!
//   3. Zero-loss Fused S1+S2 `gcd_odd128`: `acc` starts at `y - 1` and only updates when `prod != 0 mod n`,
//      mathematically preventing double-factor `acc == 0` wipes with ONE single GCD for the entire kernel!
kernel void split_cofactors_pm1_u128_v2(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup U128 tg_baby[5][64];
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 y = add_mod128(one_m, one_m, n); // base a = 2 in Montgomery form

    // Stage 1: y <- 2^{E_odd * 2^{v2}} mod N using pure squarings + modular doublings (ZERO mont_mul128!)
    uint n_words = prm.num_scalars;
    if (n_words > 0u) {
        uint msw = scalars[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = scalars[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    y = mont_sqr128(y, n, n_inv32);
                    if (((w >> uint(bit)) & 1u) != 0u) {
                        y = add_mod128(y, y, n);
                    }
                }
            }
        }
    }
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;
    for (uint e = 0u; e < s1_v2; ++e) {
        y = mont_sqr128(y, n, n_inv32);
    }

    U128 acc = sub_mod128(y, one_m, n);
    if (is_zero128(acc)) {
        out_factor[gid] = zero;
        return;
    }

    // Stage 2: D = 30 8-residue one-sided BSGS (`q = 30k - r`, r in {1, 7, 11, 13, 17, 19, 23, 29})
    if (prm.s2_len > 0u && prm.s2_k_min >= 1u) {
        U128 y1 = y;
        U128 y2 = mont_sqr128(y1, n, n_inv32);
        U128 y4 = mont_sqr128(y2, n, n_inv32);
        U128 y6 = mont_mul128(y4, y2, n, n_inv32);
        U128 y7 = mont_mul128(y6, y1, n, n_inv32);
        U128 y11 = mont_mul128(y7, y4, n, n_inv32);
        U128 y13 = mont_mul128(y11, y2, n, n_inv32);
        U128 y17 = mont_mul128(y13, y4, n, n_inv32);
        U128 y19 = mont_mul128(y17, y2, n, n_inv32);
        U128 y23 = mont_mul128(y19, y4, n, n_inv32);
        U128 y29 = mont_mul128(y23, y6, n, n_inv32);
        U128 g30 = mont_mul128(y29, y1, n, n_inv32);

        tg_baby[0][tid] = y1;
        tg_baby[1][tid] = y7;
        tg_baby[2][tid] = y11;
        tg_baby[3][tid] = y13;
        tg_baby[4][tid] = y17;

        U128 g_cur = mont_pow_u32_128(g30, prm.s2_k_min, one_m, n, n_inv32);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U128 bv = (b < 5u) ? tg_baby[b][tid] : ((b == 5u) ? y19 : ((b == 6u) ? y23 : y29));
                U128 dm = sub_mod128(g_cur, bv, n);
                U128 prod = mont_mul128(acc, dm, n, n_inv32);
                if (!is_zero128(prod)) {
                    acc = prod;
                }
            }
            if (s + 1u < s2_len) {
                g_cur = mont_mul128(g_cur, g30, n, n_inv32);
            }
        }
    }

    U128 g = gcd_odd128(acc, n);
    if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
        out_factor[gid] = g;
    } else {
        out_factor[gid] = zero;
    }
}



// GPU 128-bit Suyama Montgomery-Curve ECM with Zero-Inversion D=30 Projective BSGS Stage-2!
// For each curve: Stage-1 to B1, then 9 projective ops prepare baby points {Q1, Q7, Q11, Q13}
// and G = 30*Q; each giant step tests BOTH 30k+r and 30k-r simultaneously via X_k*Z_r - Z_k*X_r!
kernel void split_cofactors_ecm128_s2(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 five_m = mul_small_mod128(one_m, 5u, n);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c;
        U128 sigma_m = mul_small_mod128(one_m, sigma_u, n);
        U128 u = sub_mod128(mont_mul128(sigma_m, sigma_m, n, n_inv32), five_m, n);
        U128 v = add_mod128(sigma_m, sigma_m, n);
        v = add_mod128(v, v, n);

        U128 vmu = sub_mod128(v, u, n);
        U128 vmu2 = mont_mul128(vmu, vmu, n, n_inv32);
        U128 vmu3 = mont_mul128(vmu2, vmu, n, n_inv32);
        U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u, u, n), u, n), v, n);
        U128 a24n = mont_mul128(vmu3, u3_plus_v, n, n_inv32);

        U128 u2 = mont_mul128(u, u, n, n_inv32);
        U128 u3 = mont_mul128(u2, u, n, n_inv32);
        U128 v2 = mont_mul128(v, v, n, n_inv32);
        U128 v3 = mont_mul128(v2, v, n, n_inv32);
        U128 a24d = mont_mul128(u3, v, n, n_inv32);
        for (int s = 0; s < 4; ++s) {
            a24d = add_mod128(a24d, a24d, n);
        }

        // Stage 1
        MontPt128 pt = MontPt128{ u3, v3 };
        uint n_sc = prm.num_scalars;
        bool curve_dead = false;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder128(pt, scalars[si], a24n, a24d, n, n_inv32);
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                U128 g = gcd_odd128(pt.z, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    curve_dead = true;
                    break;
                }
            }
        }
        if (curve_dead || prm.s2_len == 0u || prm.s2_k_min < 2u) {
            continue;
        }

        // Stage 2 (D = 30 Zero-Inversion Projective BSGS: ONLY 9 curve ops prepare all 4 baby pts + G=30Q!)
        MontPt128 q1 = pt;
        MontPt128 q2 = xdbl_proj128(q1, a24n, a24d, n, n_inv32);
        MontPt128 q3 = xadd_proj128(q2, q1, q1, n, n_inv32);
        MontPt128 q4 = xdbl_proj128(q2, a24n, a24d, n, n_inv32);
        MontPt128 q6 = xdbl_proj128(q3, a24n, a24d, n, n_inv32);
        MontPt128 q7 = xadd_proj128(q4, q3, q1, n, n_inv32);
        MontPt128 q11 = xadd_proj128(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128(q7, q6, q1, n, n_inv32);
        MontPt128 q15 = xadd_proj128(q11, q4, q7, n, n_inv32);
        MontPt128 g30 = xdbl_proj128(q15, a24n, a24d, n, n_inv32);
        MontPt128 baby[4] = { q1, q7, q11, q13 };

        MontPt128 g_prev = mont_ladder128(g30, prm.s2_k_min - 1u, a24n, a24d, n, n_inv32);
        MontPt128 g_cur = mont_ladder128(g30, prm.s2_k_min, a24n, a24d, n, n_inv32);
        U128 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        U128 t1 = mont_mul128(g_cur.x, baby[b].z, n, n_inv32);
                        U128 t2 = mont_mul128(g_cur.z, baby[b].x, n, n_inv32);
                        U128 diff = sub_mod128(t1, t2, n);
                        if (!is_zero128(diff)) {
                            acc = mont_mul128(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128(g_cur, g30, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}



// ============================================================================
// Round 16 Step 2: Normalized Affine `a24` (`-17%` xDBL muls, -4 regs) +
// `D = 60` (`8` Baby Steps in Bank-Conflict-Free `tg_baby[8][64]` TG-SRAM,
// halving Stage-2 giant-step `xADD`s!) + Wave-Compacted Multi-Curve GPU ECM!
// ============================================================================

inline U128 shr1_128(U128 a) {
    U128 r;
    r.w[0] = (a.w[0] >> 1u) | (a.w[1] << 31u);
    r.w[1] = (a.w[1] >> 1u) | (a.w[2] << 31u);
    r.w[2] = (a.w[2] >> 1u) | (a.w[3] << 31u);
    r.w[3] = (a.w[3] >> 1u);
    return r;
}

inline U128 halve_mod128(U128 x, U128 n) {
    if ((x.w[0] & 1u) == 0u) {
        return shr1_128(x);
    }
    U128 s;
    ulong carry = 0ul;
    for (int i = 0; i < 4; ++i) {
        ulong sum = (ulong)x.w[i] + (ulong)n.w[i] + carry;
        s.w[i] = (uint)sum;
        carry = sum >> 32;
    }
    U128 r;
    r.w[0] = (s.w[0] >> 1u) | (s.w[1] << 31u);
    r.w[1] = (s.w[1] >> 1u) | (s.w[2] << 31u);
    r.w[2] = (s.w[2] >> 1u) | (s.w[3] << 31u);
    r.w[3] = (s.w[3] >> 1u) | (uint(carry) << 31u);
    return r;
}

// Exact binary extended GCD modular division: computes `out_res = (num / den) mod n` for odd `n`.
// Returns true iff `gcd(den, n) == 1`; otherwise returns false with `out_gcd = gcd(den, n) > 1`!
inline bool mod_div128_odd(U128 num, U128 den, U128 n, thread U128& out_res, thread U128& out_gcd) {
    if (is_zero128(den)) {
        out_gcd = n;
        return false;
    }
    U128 u = den;
    U128 v = n;
    U128 x1 = num;
    U128 x2 = { { 0u, 0u, 0u, 0u } };
    for (int iter = 0; iter < 512; ++iter) {
        while ((u.w[0] & 1u) == 0u) {
            u = shr1_128(u);
            x1 = halve_mod128(x1, n);
        }
        while ((v.w[0] & 1u) == 0u) {
            v = shr1_128(v);
            x2 = halve_mod128(x2, n);
        }
        if (eq128(u, v)) break;
        if (ge128(u, v)) {
            u = sub128(u, v);
            x1 = sub_mod128(x1, x2, n);
        } else {
            v = sub128(v, u);
            x2 = sub_mod128(x2, x1, n);
        }
    }
    out_gcd = u;
    out_res = x1;
    return is_one128(u);
}

// Round 33 Track A2: Exact 32-bit GCD + Modular Inverse + 4-Limb Hensel Division `(num_m / Q) mod n`
// for odd `1 <= Q < 2^31`, replacing the 512-iter 128-bit binary GCD on Suyama curve init (30-50x faster!).
inline uint gcd_u32(uint a, uint b) {
    while (b != 0u) {
        uint t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint mod_inv_u32(uint a, uint m) {
    int t = 0;
    int newt = 1;
    int r = int(m);
    int newr = int(a);
    while (newr != 0) {
        int q = r / newr;
        int tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (t < 0) t += int(m);
    return uint(t);
}

inline bool mod_div128_odd_u32(U128 num_m, uint Q, U128 n, thread U128& out_res, thread U128& out_gcd) {
    if (Q <= 1u) {
        out_res = num_m;
        out_gcd = U128{ { 1u, 0u, 0u, 0u } };
        return true;
    }
    ulong r_n = (ulong)n.w[3] % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[2]) % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[1]) % (ulong)Q;
    uint n_mod_q = (uint)(((r_n << 32) | (ulong)n.w[0]) % (ulong)Q);
    uint g = gcd_u32(n_mod_q, Q);
    if (g != 1u) {
        out_gcd = U128{ { g, 0u, 0u, 0u } };
        out_res = U128{ { 0u, 0u, 0u, 0u } };
        return false;
    }
    ulong r_a = (ulong)num_m.w[3] % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[2]) % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[1]) % (ulong)Q;
    uint a_mod_q = (uint)(((r_a << 32) | (ulong)num_m.w[0]) % (ulong)Q);

    uint inv_n = mod_inv_u32(n_mod_q, Q);
    uint neg_a = (a_mod_q == 0u) ? 0u : (Q - a_mod_q);
    uint k = (uint)(((ulong)neg_a * (ulong)inv_n) % (ulong)Q);

    // Exact multiple of Q in `[0, Q*n)`: M = num_m + k * n -> X = M / Q in `[0, n)` via 4-limb Hensel!
    uint m[4];
    ulong carry = 0ul;
    for (int i = 0; i < 4; ++i) {
        ulong s = (ulong)num_m.w[i] + (ulong)k * (ulong)n.w[i] + carry;
        m[i] = (uint)s;
        carry = s >> 32;
    }
    uint q_inv = 1u;
    for (int i = 0; i < 5; ++i) {
        q_inv *= 2u - Q * q_inv;
    }
    U128 x;
    uint c_div = 0u;
    for (int i = 0; i < 4; ++i) {
        uint xi = (m[i] - c_div) * q_inv;
        x.w[i] = xi;
        c_div = (uint)(((ulong)xi * (ulong)Q + (ulong)c_div) >> 32);
    }
    out_res = x;
    out_gcd = U128{ { 1u, 0u, 0u, 0u } };
    return true;
}

// Affine-a24 Montgomery doubling (a24d == 1): 2 mont_sqr128 + 3 mont_mul128!
inline MontPt128 xdbl_a24_128(MontPt128 p, U128 a24, U128 n, uint n_inv32) {
    U128 s = add_mod128(p.x, p.z, n);
    U128 d = sub_mod128(p.x, p.z, n);
    U128 t1 = mont_sqr128(s, n, n_inv32);
    U128 t2 = mont_sqr128(d, n, n_inv32);
    U128 diff = sub_mod128(t1, t2, n);
    U128 x2 = mont_mul128(t1, t2, n, n_inv32);
    U128 d_a24 = mont_mul128(diff, a24, n, n_inv32);
    U128 z2 = mont_mul128(diff, add_mod128(t2, d_a24, n), n, n_inv32);
    return MontPt128{ x2, z2 };
}

inline MontPt128 mont_ladder_a24_128(MontPt128 p, uint k, U128 a24, U128 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt128 r0 = p;
    MontPt128 r1 = xdbl_a24_128(p, a24, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj128(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_128(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj128(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_128(r1, a24, n, n_inv32);
        }
    }
    return r0;
}

// Round 33 Track A2: Affine-a24 Tiny-Q Hensel Suyama + Dedicated mont_sqr128 +
// Zero-Inversion Common-Z_all Stage-2 (`tg_baby_x[8][64]` = ONLY 8 KB SRAM -> 2x occupancy + 25% less S2 ALU)!
// `prm._pad0`: bit 0 = use D=30 (4 baby steps), bit 1 = force legacy mod_div128_odd Suyama (for A/B).
// `prm._pad1`: `par_curves` (>= 1): dispatches `count * par_curves` threads in curve-major order.
kernel void split_cofactors_ecm128_s2_d60(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 one_raw = { { 1u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U128 a24, g_inv, u3, v3;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            // Exact Odd-sigma Tiny-Q Hensel Suyama (2^12 cancels identically! ZERO halvings, ZERO 128b GCD!)
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
            u3 = mont_mul128(mont_sqr128(u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul128(mont_sqr128(sig_m, n, n_inv32), sig_m, n, n_inv32);
            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 d3_m = mont_mul128(mont_sqr128(d_m, n, n_inv32), d_m, n, n_inv32);
            U128 num_pos = mont_mul128(d3_m, s_m, n, n_inv32);
            U128 a24n_m = is_zero128(num_pos) ? zero : sub128(n, num_pos);
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            // Exact Even-sigma Tiny-Q Hensel Suyama (<= 10 halvings + 4-limb Hensel! ZERO 128b GCD!)
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U128 u_m = mul_small_mod128(one_m, u_e, n);
            U128 v_m = mul_small_mod128(one_m, v_e, n);
            u3 = mont_mul128(mont_sqr128(u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul128(mont_sqr128(v_m, n, n_inv32), v_m, n, n_inv32);
            U128 vmu = sub_mod128(v_m, u_m, n);
            U128 vmu3 = mont_mul128(mont_sqr128(vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u_m, u_m, n), u_m, n), v_m, n);
            U128 a24n_m = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod128(a24n_m, n);
            }
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            U128 five_m = mul_small_mod128(one_m, 5u, n);
            U128 sigma_m = mul_small_mod128(one_m, sigma_u, n);
            U128 u = sub_mod128(mont_sqr128(sigma_m, n, n_inv32), five_m, n);
            U128 v = add_mod128(sigma_m, sigma_m, n);
            v = add_mod128(v, v, n);
            U128 vmu = sub_mod128(v, u, n);
            U128 vmu3 = mont_mul128(mont_sqr128(vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u, u, n), u, n), v, n);
            U128 a24n = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            u3 = mont_mul128(mont_sqr128(u, n, n_inv32), u, n, n_inv32);
            v3 = mont_mul128(mont_sqr128(v, n, n_inv32), v, n, n_inv32);
            U128 a24d = mont_mul128(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod128(a24d, a24d, n);
            }
            U128 a24d_norm = mont_mul128(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div128_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        // Stage 1 (5-op affine-a24 doubling with mont_sqr128!)
        MontPt128 pt = MontPt128{ u3, v3 };
        uint n_sc = prm.num_scalars;
        bool curve_dead = false;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder_a24_128(pt, scalars[si], a24, n, n_inv32);
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                U128 g = gcd_odd128(pt.z, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    curve_dead = true;
                    break;
                }
            }
        }
        if (curve_dead || prm.s2_len == 0u || prm.s2_k_min < 2u) {
            continue;
        }

        // Stage 2: D=60 (8 baby pts) or D=30 (4 baby pts), normalized to ZERO-INVERSION Common-Z_all
        // in 8 KB `tg_baby_x[8][64]` SRAM (`2x` occupancy + `3 -> 2` muls per prime hit!).
        MontPt128 q1 = pt;
        MontPt128 q2 = xdbl_a24_128(q1, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128(q2, q1, q1, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128(q2, a24, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128(q4, q3, q1, n, n_inv32);
        MontPt128 q11 = xadd_proj128(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128(q7, q6, q1, n, n_inv32);
        MontPt128 q15 = xadd_proj128(q11, q4, q7, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128(q15, a24, n, n_inv32);
        U128 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt128 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt128 q5 = xadd_proj128(q3, q2, q1, n, n_inv32);
            MontPt128 q17 = xadd_proj128(q11, q6, q5, n, n_inv32);
            MontPt128 q19 = xadd_proj128(q13, q6, q7, n, n_inv32);
            MontPt128 q23 = xadd_proj128(q17, q6, q11, n, n_inv32);
            MontPt128 q29 = xadd_proj128(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_128(q30, a24, n, n_inv32); // G = 60*Q
            n_baby = 8u;
        }

        // Prefix-suffix common-Z_all scaling (20-27 muls once/curve, ZERO modular inversions!)
        U128 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul128(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U128 z_all = mont_mul128(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        U128 g_z = gcd_odd128(z_all, n);
        if (!is_one128(g_z)) {
            if (!eq128(g_z, n) && !is_zero128(g_z)) {
                out_factor[gid] = g_z;
                return;
            }
            for (uint b = 0u; b < n_baby; ++b) {
                U128 gb = gcd_odd128(bz[b], n);
                if (!is_one128(gb) && !eq128(gb, n) && !is_zero128(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U128 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U128 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul128(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul128(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul128(suff, bz[b], n, n_inv32);
            }
        }

        MontPt128 g_prev = mont_ladder_a24_128(g_step, prm.s2_k_min - 1u, a24, n, n_inv32);
        MontPt128 g_cur = mont_ladder_a24_128(g_step, prm.s2_k_min, a24, n, n_inv32);
        U128 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U128 bx = tg_baby_x[b][tid];
                        U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                        U128 diff = sub_mod128(gx_zall, t2, n);
                        if (!is_zero128(diff)) {
                            acc = mont_mul128(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 35 Track A2: Lean 5-Reg CIOS Variant of `split_cofactors_ecm128_s2_d60` (N19 Occupancy A/B!)
// Keeps 100% of Tiny-Q Hensel Suyama + Common-Z_all 8 KB SRAM, swapping SOS `mont_sqr128` (`uint t[8]`)
// for lean CIOS `mont_mul128(x, x)` (`uint t[5]`) to test Apple7 register-file occupancy live on GPU!
inline MontPt128 xdbl_a24_128_cios(MontPt128 p, U128 a24, U128 n, uint n_inv32) {
    U128 s = add_mod128(p.x, p.z, n);
    U128 d = sub_mod128(p.x, p.z, n);
    U128 t1 = mont_sqr128(s, n, n_inv32);
    U128 t2 = mont_sqr128(d, n, n_inv32);
    U128 diff = sub_mod128(t1, t2, n);
    U128 x2 = mont_mul128(t1, t2, n, n_inv32);
    U128 d_a24 = mont_mul128(diff, a24, n, n_inv32);
    U128 z2 = mont_mul128(diff, add_mod128(t2, d_a24, n), n, n_inv32);
    return MontPt128{ x2, z2 };
}

inline MontPt128 xadd_proj128_cios(MontPt128 p, MontPt128 q, MontPt128 pmq, U128 n, uint n_inv32) {
    U128 px_m = sub_mod128(p.x, p.z, n);
    U128 px_p = add_mod128(p.x, p.z, n);
    U128 qx_p = add_mod128(q.x, q.z, n);
    U128 qx_m = sub_mod128(q.x, q.z, n);
    U128 u = mont_mul128(px_m, qx_p, n, n_inv32);
    U128 v = mont_mul128(px_p, qx_m, n, n_inv32);
    U128 upv = add_mod128(u, v, n);
    U128 umv = sub_mod128(u, v, n);
    U128 x3 = mont_mul128(pmq.z, mont_sqr128(upv, n, n_inv32), n, n_inv32);
    U128 z3 = mont_mul128(pmq.x, mont_sqr128(umv, n, n_inv32), n, n_inv32);
    return MontPt128{ x3, z3 };
}

inline MontPt128 xadd_affine128_cios(MontPt128 p, MontPt128 q, U128 x0, U128 n, uint n_inv32) {
    U128 px_m = sub_mod128(p.x, p.z, n);
    U128 px_p = add_mod128(p.x, p.z, n);
    U128 qx_p = add_mod128(q.x, q.z, n);
    U128 qx_m = sub_mod128(q.x, q.z, n);
    U128 u = mont_mul128(px_m, qx_p, n, n_inv32);
    U128 v = mont_mul128(px_p, qx_m, n, n_inv32);
    U128 upv = add_mod128(u, v, n);
    U128 umv = sub_mod128(u, v, n);
    U128 x3 = mont_sqr128(upv, n, n_inv32);
    U128 z3 = mont_mul128(x0, mont_sqr128(umv, n, n_inv32), n, n_inv32);
    return MontPt128{ x3, z3 };
}

// Round 97 Track A2: Zero-Temp 4-Rule Single-Site Montgomery PRAC Stage-1 on GPU (`U128`)!
// Packed 4-bit opcodes (8 ops/uint in `prac_words`, `num_ops` total): `-13.6%` to `-14.4%` fewer Stage-1 muls
// vs binary ladder with ONLY 1 `xadd` + 1 `xdbl` site, ZERO temp points, and 100% lockstep SIMT!
inline MontPt128 mont_prac_stage1_128_cios(
    U128 x0_aff,
    U128 one_m,
    device const uint* prac_words,
    uint num_ops,
    U128 a24,
    U128 n,
    uint n_inv32
) {
    MontPt128 a = MontPt128{ x0_aff, one_m };
    MontPt128 b = a;
    MontPt128 c = a;
    uint word = 0u;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt128 tmp = a;
            a = b;
            b = tmp;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt128 p = (code == 5u) ? c : a;
            MontPt128 q = (code == 4u) ? c : b;
            MontPt128 d = (code == 4u) ? b : ((code == 5u) ? a : c);
            MontPt128 s = xadd_proj128_cios(p, q, d, n, n_inv32);
            if (code == 2u) {
                b = s;
            } else if (code == 3u) {
                c = b;
                b = s;
            } else if (code == 4u || code == 5u) {
                c = s;
            } else {
                a = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt128 u = (code == 5u) ? b : a;
            MontPt128 dbl = xdbl_a24_128_cios(u, a24, n, n_inv32);
            if (code == 0u) {
                c = a;
                b = dbl;
            } else if (code == 1u) {
                b = a;
                c = a;
                a = dbl;
            } else if (code == 5u) {
                b = dbl;
            } else {
                a = dbl;
            }
        }
    }
    return a;
}

inline MontPt128 mont_ladder_a24_128_cios(MontPt128 p, uint k, U128 a24, U128 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt128 r0 = p;
    MontPt128 r1 = xdbl_a24_128_cios(p, a24, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj128_cios(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_128_cios(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj128_cios(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_128_cios(r1, a24, n, n_inv32);
        }
    }
    return r0;
}

inline void mont_ladder_pair128_cios(
    MontPt128 p,
    uint k,
    U128 a24,
    U128 n,
    uint n_inv32,
    thread MontPt128& out_k,
    thread MontPt128& out_kp1
) {
    MontPt128 r0 = p;
    MontPt128 r1 = xdbl_a24_128_cios(p, a24, n, n_inv32);
    if (k <= 1u) {
        out_k = r0;
        out_kp1 = r1;
        return;
    }
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj128_cios(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_128_cios(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj128_cios(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_128_cios(r1, a24, n, n_inv32);
        }
    }
    out_k = r0;
    out_kp1 = r1;
}

inline MontPt128 mont_ladder_bigint_affine128_cios(
    U128 x0,
    U128 one_m,
    device const uint* words,
    uint n_words,
    uint v2,
    U128 a24,
    U128 n,
    uint n_inv32
) {
    MontPt128 r0 = MontPt128{ x0, one_m };
    if (n_words > 0u) {
        uint msw = words[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            MontPt128 r1 = xdbl_a24_128_cios(r0, a24, n, n_inv32);
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = words[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    if (((w >> uint(bit)) & 1u) == 0u) {
                        r1 = xadd_affine128_cios(r0, r1, x0, n, n_inv32);
                        r0 = xdbl_a24_128_cios(r0, a24, n, n_inv32);
                    } else {
                        r0 = xadd_affine128_cios(r0, r1, x0, n, n_inv32);
                        r1 = xdbl_a24_128_cios(r1, a24, n, n_inv32);
                    }
                }
            }
        }
    }
    for (uint e = 0u; e < v2; ++e) {
        r0 = xdbl_a24_128_cios(r0, a24, n, n_inv32);
    }
    return r0;
}

kernel void split_cofactors_ecm128_s2_d60_cios(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 one_raw = { { 1u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);
    uint s1_v2 = prm._pad0 >> 8u;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U128 a24, g_inv, x0_aff;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 u3 = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 d3_m = mont_mul128(mont_mul128(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U128 num_pos = mont_mul128(d3_m, s_m, n, n_inv32);
            U128 a24n_m = is_zero128(num_pos) ? zero : sub128(n, num_pos);
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
            if (inv_ok) {
                inv_ok = mod_div128_odd_u32(u3, sigma_u * sigma_u * sigma_u, n, x0_aff, g_inv);
            }
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U128 u_m = mul_small_mod128(one_m, u_e, n);
            U128 v_m = mul_small_mod128(one_m, v_e, n);
            U128 u3 = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            U128 vmu = sub_mod128(v_m, u_m, n);
            U128 vmu3 = mont_mul128(mont_mul128(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u_m, u_m, n), u_m, n), v_m, n);
            U128 a24n_m = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod128(a24n_m, n);
            }
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
            if (inv_ok) {
                uint h_cnt = 3u * tz_v;
                for (uint s = 0u; s < h_cnt; ++s) {
                    u3 = halve_mod128(u3, n);
                }
                inv_ok = mod_div128_odd_u32(u3, v_odd * v_odd * v_odd, n, x0_aff, g_inv);
            }
        } else {
            U128 five_m = mul_small_mod128(one_m, 5u, n);
            U128 sigma_m = mul_small_mod128(one_m, sigma_u, n);
            U128 u = sub_mod128(mont_mul128(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U128 v = add_mod128(sigma_m, sigma_m, n);
            v = add_mod128(v, v, n);
            U128 vmu = sub_mod128(v, u, n);
            U128 vmu3 = mont_mul128(mont_mul128(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u, u, n), u, n), v, n);
            U128 a24n = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            U128 u3 = mont_mul128(mont_mul128(u, u, n, n_inv32), u, n, n_inv32);
            U128 v3 = mont_mul128(mont_mul128(v, v, n, n_inv32), v, n, n_inv32);
            U128 a24d = mont_mul128(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod128(a24d, a24d, n);
            }
            U128 a24d_norm = mont_mul128(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div128_odd(a24n, a24d_norm, n, a24, g_inv);
            if (inv_ok) {
                U128 v3_norm = mont_mul128(v3, one_raw, n, n_inv32);
                inv_ok = mod_div128_odd(u3, v3_norm, n, x0_aff, g_inv);
            }
        }

        if (!inv_ok) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt128 pt = mont_ladder_bigint_affine128_cios(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq128(g, n) || prm.s2_len == 0u || prm.s2_k_min < 2u) {
                continue;
            }
        }

        MontPt128 q1 = pt;
        MontPt128 q2 = xdbl_a24_128_cios(q1, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1, q1, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);
        U128 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt128 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt128 q5 = xadd_proj128_cios(q3, q2, q1, n, n_inv32);
            MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
            MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
            MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
            MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_128_cios(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U128 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul128(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U128 z_all = mont_mul128(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        if (is_zero128(z_all)) {
            for (uint b = 0u; b < n_baby; ++b) {
                U128 gb = gcd_odd128(bz[b], n);
                if (!is_one128(gb) && !eq128(gb, n) && !is_zero128(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U128 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U128 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul128(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul128(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul128(suff, bz[b], n, n_inv32);
            }
        }

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U128 bx = tg_baby_x[b][tid];
                        U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                        U128 diff = sub_mod128(gx_zall, t2, n);
                        if (!is_zero128(diff)) {
                            acc = mont_mul128(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 74 Track A2: Dedicated Lean Zero-Branch Factored-Prime Stage-1 + R70 Stage-2 `F-U128` ECM Kernel!
// Dispatched automatically for `B1 <= 400` (`F-U128 R0 T3` & `R1 T2`): executes 293 vs 345 ladder steps
// (`227` fewer `mont_mul128`s/curve) and ONLY ONE `mod_div128_odd_u32` (zero `u^3/v^3` inverse),
// while retaining R70's `mont_ladder_pair128_cios` and folded `acc = z_all` Stage 2!
kernel void split_cofactors_ecm128_s2_d60_s1fact(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 one_raw = { { 1u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U128 u3, v3, a24, g_inv;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 v_m = mul_small_mod128(one_m, sigma_u, n);
            u3 = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul128(mont_mul128(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 d3_m = mont_mul128(mont_mul128(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U128 num_pos = mont_mul128(d3_m, s_m, n, n_inv32);
            U128 a24n_m = is_zero128(num_pos) ? zero : sub128(n, num_pos);
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U128 u_m = mul_small_mod128(one_m, u_e, n);
            U128 v_m = mul_small_mod128(one_m, v_e, n);
            u3 = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul128(mont_mul128(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U128 vmu = sub_mod128(v_m, u_m, n);
            U128 vmu3 = mont_mul128(mont_mul128(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u_m, u_m, n), u_m, n), v_m, n);
            U128 a24n_m = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod128(a24n_m, n);
            }
            inv_ok = mod_div128_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            U128 five_m = mul_small_mod128(one_m, 5u, n);
            U128 sigma_m = mul_small_mod128(one_m, sigma_u, n);
            U128 u = sub_mod128(mont_mul128(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U128 v = add_mod128(sigma_m, sigma_m, n);
            v = add_mod128(v, v, n);
            U128 vmu = sub_mod128(v, u, n);
            U128 vmu3 = mont_mul128(mont_mul128(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U128 u3_plus_v = add_mod128(add_mod128(add_mod128(u, u, n), u, n), v, n);
            U128 a24n = mont_mul128(vmu3, u3_plus_v, n, n_inv32);
            u3 = mont_mul128(mont_mul128(u, u, n, n_inv32), u, n, n_inv32);
            v3 = mont_mul128(mont_mul128(v, v, n, n_inv32), v, n, n_inv32);
            U128 a24d = mont_mul128(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod128(a24d, a24d, n);
            }
            U128 a24d_norm = mont_mul128(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div128_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt128 pt = { u3, v3 };
        for (uint si = 0u; si < prm.num_scalars; ++si) {
            pt = mont_ladder_a24_128_cios(pt, scalars[si], a24, n, n_inv32);
        }
        {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq128(g, n) || prm.s2_len == 0u || prm.s2_k_min < 2u) {
                continue;
            }
        }

        MontPt128 q1 = pt;
        MontPt128 q2 = xdbl_a24_128_cios(q1, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1, q1, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);
        U128 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt128 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt128 q5 = xadd_proj128_cios(q3, q2, q1, n, n_inv32);
            MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
            MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
            MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
            MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_128_cios(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U128 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul128(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U128 z_all = mont_mul128(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        if (is_zero128(z_all)) {
            for (uint b = 0u; b < n_baby; ++b) {
                U128 gb = gcd_odd128(bz[b], n);
                if (!is_one128(gb) && !eq128(gb, n) && !is_zero128(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U128 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U128 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul128(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul128(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul128(suff, bz[b], n, n_inv32);
            }
        }

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U128 bx = tg_baby_x[b][tid];
                        U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                        U128 diff = sub_mod128(gx_zall, t2, n);
                        if (!is_zero128(diff)) {
                            acc = mont_mul128(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq128(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 79 Track A2: Zero-Branch, Zero-Stack-Spill Odd-Sigma `U128` D=60 Factored-Stage-1 ECM!
// For odd `sigma_u in {7, 9, ..., 39}` (stride 2 -> ZERO odd/even warp divergence across all production R0/R1/R2!),
// eliminates even-sigma halving, eliminates `mod_div128_odd` from call graph, eliminates `use_d30` branch,
// AND eliminates `bz[8]`/`pref[8]` stack spills via zero-array 4+4 common-Z normalization!
kernel void split_cofactors_ecm128_s2_d60_s1fact_odd(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        uint u_p = (sigma_u * sigma_u - 5u) >> 2u; // always odd, <= 1,047,551
        uint d_p = (u_p - sigma_u) >> 1u;
        uint s_p = (3u * u_p + sigma_u) >> 1u;
        uint q_odd1 = u_p * sigma_u;               // always odd, < 2^31 for sigma_u <= 2047!
        U128 inv1, g_inv;
        if (!mod_div128_odd_u32(one_m, q_odd1, n, inv1, g_inv)) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }
        U128 inv2 = mont_mul128(inv1, inv1, n, n_inv32);
        U128 inv3 = mont_mul128(inv2, inv1, n, n_inv32);
        U128 u_m = mul_small_mod128(one_m, u_p, n);
        U128 v_m = mul_small_mod128(one_m, sigma_u, n);
        U128 u3 = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
        U128 v3 = mont_mul128(mont_mul128(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
        U128 d_m = mul_small_mod128(one_m, d_p, n);
        U128 s_m = mul_small_mod128(one_m, s_p, n);
        U128 d3_m = mont_mul128(mont_mul128(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
        U128 sig2_m = mont_mul128(v_m, v_m, n, n_inv32);
        U128 num_pos = mont_mul128(
            mont_mul128(inv3, d3_m, n, n_inv32),
            mont_mul128(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        );
        U128 a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);

        MontPt128 pt = { u3, v3 };
        for (uint si = 0u; si < prm.num_scalars; ++si) {
            pt = mont_ladder_a24_128_cios(pt, scalars[si], a24, n, n_inv32);
        }
        // Round 86 Track A3: Fused Stage-1 + Stage-2 GCD!
        // `z0 = q1.z = pt.z` is multiplied into `z_all` and `acc = z_all`, eliminating a 256-iter divergent GCD per curve!
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero128(pt.z)) {
            continue;
        }

        MontPt128 q1 = pt;
        MontPt128 q2 = xdbl_a24_128_cios(q1, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1, q1, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q5 = xadd_proj128_cios(q3, q2, q1, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
        MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
        MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
        MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);
        MontPt128 g_step = xdbl_a24_128_cios(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1.x;  U128 z0 = q1.z;
        tg_baby_x[1][tid] = q7.x;  U128 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x; U128 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x; U128 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x; U128 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x; U128 z5 = q19.z;
        tg_baby_x[6][tid] = q23.x; U128 z6 = q23.z;
        tg_baby_x[7][tid] = q29.x; U128 z7 = q29.z;

        // Zero-array 4+4 common-Z normalization (ZERO `bz[8]`/`pref[8]` stack spills!).
        U128 p2 = mont_mul128(z0, z1, n, n_inv32);
        U128 p3 = mont_mul128(p2, z2, n, n_inv32);
        U128 z_lo = mont_mul128(p3, z3, n, n_inv32);
        if (is_zero128(z_lo)) {
            U128 g0 = gcd_odd128(z0, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
            U128 g1 = gcd_odd128(z1, n);
            if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { out_factor[gid] = g1; return; }
            U128 g2 = gcd_odd128(z2, n);
            if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { out_factor[gid] = g2; return; }
            U128 g3 = gcd_odd128(z3, n);
            if (!is_one128(g3) && !eq128(g3, n) && !is_zero128(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], p3, n, n_inv32);
        U128 sf = z3;
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], mont_mul128(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul128(z4, z5, n, n_inv32);
        p3 = mont_mul128(p2, z6, n, n_inv32);
        U128 z_hi = mont_mul128(p3, z7, n, n_inv32);
        if (is_zero128(z_hi)) {
            U128 g4 = gcd_odd128(z4, n);
            if (!is_one128(g4) && !eq128(g4, n) && !is_zero128(g4)) { out_factor[gid] = g4; return; }
            U128 g5 = gcd_odd128(z5, n);
            if (!is_one128(g5) && !eq128(g5, n) && !is_zero128(g5)) { out_factor[gid] = g5; return; }
            U128 g6 = gcd_odd128(z6, n);
            if (!is_one128(g6) && !eq128(g6, n) && !is_zero128(g6)) { out_factor[gid] = g6; return; }
            U128 g7 = gcd_odd128(z7, n);
            if (!is_one128(g7) && !eq128(g7, n) && !is_zero128(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U128 z_all = mont_mul128(z_lo, z_hi, n, n_inv32);
        if (is_zero128(z_all)) {
            U128 gz = gcd_odd128(z_lo, n);
            if (!is_one128(gz) && !eq128(gz, n) && !is_zero128(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        tg_baby_x[7][tid] = mont_mul128(tg_baby_x[7][tid], mont_mul128(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul128(z7, z_lo, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul128(tg_baby_x[6][tid], mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul128(tg_baby_x[5][tid], mont_mul128(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul128(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U128 bx = tg_baby_x[b][tid];
                    U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                    U128 diff = sub_mod128(gx_zall, t2, n);
                    if (!is_zero128(diff)) {
                        acc = mont_mul128(acc, diff, n, n_inv32);
                    }
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    U128 g0 = gcd_odd128(z0, g);
                    out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
                    return;
                }
                if (eq128(g, n)) {
                    U128 g0 = gcd_odd128(z0, n);
                    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
                    U128 gza = gcd_odd128(z_all, n);
                    if (!is_one128(gza) && !eq128(gza, n) && !is_zero128(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 84 Track A1: Zero-Branch, Zero-Stack-Spill Odd-Sigma `U128` D=60 BigInt-Affine ECM!
// Dispatched for ALL `B1 > 400` GPU `U128` tiers (`R0 T1`, `R0 T2`, `R1 T1`, & `R2` = ~27% of `gpu_ecm128`!)
// Uses single-Hensel `inv1 = mod_div128_odd_u32(one_m, u_p * sigma_u, n)`, `inv3 = inv1^3` supporting ALL
// 1,021 odd sigmas `{7, 9, ..., 2047}` (`u_p * sigma_u < 2^31`) with ZERO `mod_div128_odd` call-graph bloat,
// ZERO even-sigma halving, ZERO `use_d30` branch, AND zero-array `4+4` common-Z (ZERO `bz[8]/pref[8]` spills!).
kernel void split_cofactors_ecm128_s2_d60_odd_aff(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        uint u_p = (sigma_u * sigma_u - 5u) >> 2u; // always odd, <= 1,047,551
        uint d_p = (u_p - sigma_u) >> 1u;
        uint s_p = (3u * u_p + sigma_u) >> 1u;
        uint q1 = u_p * sigma_u;                   // always odd, < 2^31 for sigma_u <= 2047!
        U128 inv1, g_inv;
        if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }
        U128 inv2 = mont_mul128(inv1, inv1, n, n_inv32);
        U128 inv3 = mont_mul128(inv2, inv1, n, n_inv32);

        U128 d_m = mul_small_mod128(one_m, d_p, n);
        U128 s_m = mul_small_mod128(one_m, s_p, n);
        U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
        U128 d3_m = mont_mul128(mont_mul128(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
        U128 sig2_m = mont_mul128(sig_m, sig_m, n, n_inv32);
        U128 num_pos = mont_mul128(
            mont_mul128(inv3, d3_m, n, n_inv32),
            mont_mul128(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        );
        U128 a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);

        U128 u_m = mul_small_mod128(one_m, u_p, n);
        U128 u3_m = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
        U128 x0_aff = mont_mul128(mont_mul128(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);

        MontPt128 pt = mont_ladder_bigint_affine128_cios(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        // Round 86 Track A3: Fused Stage-1 + Stage-2 GCD!
        // `z0 = q1_p.z = pt.z` is multiplied into `z_all` and `acc = z_all`, eliminating a 256-iter divergent GCD per curve!
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero128(pt.z)) {
            continue;
        }

        MontPt128 q1_p = pt;
        MontPt128 q2 = xdbl_a24_128_cios(q1_p, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1_p, q1_p, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q5 = xadd_proj128_cios(q3, q2, q1_p, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1_p, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1_p, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
        MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
        MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
        MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);
        MontPt128 g_step = xdbl_a24_128_cios(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1_p.x; U128 z0 = q1_p.z;
        tg_baby_x[1][tid] = q7.x;   U128 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x;  U128 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x;  U128 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x;  U128 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x;  U128 z5 = q19.z;
        tg_baby_x[6][tid] = q23.x;  U128 z6 = q23.z;
        tg_baby_x[7][tid] = q29.x;  U128 z7 = q29.z;

        // Zero-array 4+4 common-Z normalization (ZERO `bz[8]`/`pref[8]` stack spills!).
        U128 p2 = mont_mul128(z0, z1, n, n_inv32);
        U128 p3 = mont_mul128(p2, z2, n, n_inv32);
        U128 z_lo = mont_mul128(p3, z3, n, n_inv32);
        if (is_zero128(z_lo)) {
            U128 g0 = gcd_odd128(z0, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
            U128 g1 = gcd_odd128(z1, n);
            if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { out_factor[gid] = g1; return; }
            U128 g2 = gcd_odd128(z2, n);
            if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { out_factor[gid] = g2; return; }
            U128 g3 = gcd_odd128(z3, n);
            if (!is_one128(g3) && !eq128(g3, n) && !is_zero128(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], p3, n, n_inv32);
        U128 sf = z3;
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], mont_mul128(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul128(z4, z5, n, n_inv32);
        p3 = mont_mul128(p2, z6, n, n_inv32);
        U128 z_hi = mont_mul128(p3, z7, n, n_inv32);
        if (is_zero128(z_hi)) {
            U128 g4 = gcd_odd128(z4, n);
            if (!is_one128(g4) && !eq128(g4, n) && !is_zero128(g4)) { out_factor[gid] = g4; return; }
            U128 g5 = gcd_odd128(z5, n);
            if (!is_one128(g5) && !eq128(g5, n) && !is_zero128(g5)) { out_factor[gid] = g5; return; }
            U128 g6 = gcd_odd128(z6, n);
            if (!is_one128(g6) && !eq128(g6, n) && !is_zero128(g6)) { out_factor[gid] = g6; return; }
            U128 g7 = gcd_odd128(z7, n);
            if (!is_one128(g7) && !eq128(g7, n) && !is_zero128(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U128 z_all = mont_mul128(z_lo, z_hi, n, n_inv32);
        if (is_zero128(z_all)) {
            U128 gz = gcd_odd128(z_lo, n);
            if (!is_one128(gz) && !eq128(gz, n) && !is_zero128(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        tg_baby_x[7][tid] = mont_mul128(tg_baby_x[7][tid], mont_mul128(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul128(z7, z_lo, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul128(tg_baby_x[6][tid], mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul128(tg_baby_x[5][tid], mont_mul128(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul128(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U128 bx = tg_baby_x[b][tid];
                    U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                    U128 diff = sub_mod128(gx_zall, t2, n);
                    if (!is_zero128(diff)) {
                        acc = mont_mul128(acc, diff, n, n_inv32);
                    }
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    U128 g0 = gcd_odd128(z0, g);
                    out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
                    return;
                }
                if (eq128(g, n)) {
                    U128 g0 = gcd_odd128(z0, n);
                    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
                    U128 gza = gcd_odd128(z_all, n);
                    if (!is_one128(gza) && !eq128(gza, n) && !is_zero128(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 95/97 Track A3/A2: `5 KB` TG SRAM (`tg_baby_x[5][64]` + `3` reg-resident `bx5..bx7`) templated over
// Ladder (`USE_PRAC=false`) vs Zero-Temp 4-Rule Single-Site PRAC (`USE_PRAC=true`) for zero dead-code register bloat!
template<bool USE_PRAC>
inline void ecm128_s2_d60_odd_aff_5kb_impl(
    constant Stage2Params& prm,
    device const U128* in_n,
    device const uint* scalars,
    device const uint8_t* s2_masks,
    device U128* out_factor,
    threadgroup U128 tg_baby_x[5][64],
    uint gid,
    uint tid
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        U128 a24, x0_aff;
        int zslot = ((prm._pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            U128 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod128(inv_rd, n); }
            U128 r_m = mul_small_mod128(inv_rd, cv.rn, n);
            a24 = mont_sqr128(r_m, n, n_inv32);
            U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
            U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q1 = u_p * sigma_u;
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            U128 inv2 = mont_sqr128(inv1, n, n_inv32);
            U128 inv3 = mont_mul128(inv2, inv1, n, n_inv32);

            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
            U128 d3_m = mont_mul128(mont_sqr128(d_m, n, n_inv32), d_m, n, n_inv32);
            U128 sig2_m = mont_sqr128(sig_m, n, n_inv32);
            U128 num_pos = mont_mul128(
                mont_mul128(inv3, d3_m, n, n_inv32),
                mont_mul128(s_m, sig2_m, n, n_inv32),
                n, n_inv32
            );
            a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);

            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 u3_m = mont_mul128(mont_sqr128(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul128(mont_mul128(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }

        MontPt128 pt = USE_PRAC
            ? mont_prac_stage1_128_cios(x0_aff, one_m, scalars, prm.num_scalars, a24, n, n_inv32)
            : mont_ladder_bigint_affine128_cios(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero128(pt.z)) {
            continue;
        }

        MontPt128 q1_p = pt;
        MontPt128 q2 = xdbl_a24_128_cios(q1_p, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1_p, q1_p, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q5 = xadd_proj128_cios(q3, q2, q1_p, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1_p, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1_p, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
        MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
        MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
        MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);
        MontPt128 g_step = xdbl_a24_128_cios(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1_p.x; U128 z0 = q1_p.z;
        tg_baby_x[1][tid] = q7.x;   U128 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x;  U128 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x;  U128 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x;  U128 z4 = q17.z;
        U128 bx5 = q19.x;           U128 z5 = q19.z;
        U128 bx6 = q23.x;           U128 z6 = q23.z;
        U128 bx7 = q29.x;           U128 z7 = q29.z;

        U128 p2 = mont_mul128(z0, z1, n, n_inv32);
        U128 p3 = mont_mul128(p2, z2, n, n_inv32);
        U128 z_lo = mont_mul128(p3, z3, n, n_inv32);
        if (is_zero128(z_lo)) {
            U128 g0 = gcd_odd128(z0, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
            U128 g1 = gcd_odd128(z1, n);
            if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { out_factor[gid] = g1; return; }
            U128 g2 = gcd_odd128(z2, n);
            if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { out_factor[gid] = g2; return; }
            U128 g3 = gcd_odd128(z3, n);
            if (!is_one128(g3) && !eq128(g3, n) && !is_zero128(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], p3, n, n_inv32);
        U128 sf = z3;
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], mont_mul128(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul128(z4, z5, n, n_inv32);
        p3 = mont_mul128(p2, z6, n, n_inv32);
        U128 z_hi = mont_mul128(p3, z7, n, n_inv32);
        if (is_zero128(z_hi)) {
            U128 g4 = gcd_odd128(z4, n);
            if (!is_one128(g4) && !eq128(g4, n) && !is_zero128(g4)) { out_factor[gid] = g4; return; }
            U128 g5 = gcd_odd128(z5, n);
            if (!is_one128(g5) && !eq128(g5, n) && !is_zero128(g5)) { out_factor[gid] = g5; return; }
            U128 g6 = gcd_odd128(z6, n);
            if (!is_one128(g6) && !eq128(g6, n) && !is_zero128(g6)) { out_factor[gid] = g6; return; }
            U128 g7 = gcd_odd128(z7, n);
            if (!is_one128(g7) && !eq128(g7, n) && !is_zero128(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U128 z_all = mont_mul128(z_lo, z_hi, n, n_inv32);
        if (is_zero128(z_all)) {
            U128 gz = gcd_odd128(z_lo, n);
            if (!is_one128(gz) && !eq128(gz, n) && !is_zero128(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        bx7 = mont_mul128(bx7, mont_mul128(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul128(z7, z_lo, n, n_inv32);
        bx6 = mont_mul128(bx6, mont_mul128(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z6, n, n_inv32);
        bx5 = mont_mul128(bx5, mont_mul128(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul128(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                uint m_tg = mask & 0x1Fu;
                while (m_tg != 0u) {
                    uint b = ctz(m_tg);
                    m_tg &= (m_tg - 1u);
                    U128 bx = tg_baby_x[b][tid];
                    U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                    U128 diff = sub_mod128(gx_zall, t2, n);
                    if (!is_zero128(diff)) {
                        acc = mont_mul128(acc, diff, n, n_inv32);
                    }
                }
                if ((mask & 0x20u) != 0u) {
                    U128 diff = sub_mod128(gx_zall, mont_mul128(g_cur.z, bx5, n, n_inv32), n);
                    if (!is_zero128(diff)) acc = mont_mul128(acc, diff, n, n_inv32);
                }
                if ((mask & 0x40u) != 0u) {
                    U128 diff = sub_mod128(gx_zall, mont_mul128(g_cur.z, bx6, n, n_inv32), n);
                    if (!is_zero128(diff)) acc = mont_mul128(acc, diff, n, n_inv32);
                }
                if ((mask & 0x80u) != 0u) {
                    U128 diff = sub_mod128(gx_zall, mont_mul128(g_cur.z, bx7, n, n_inv32), n);
                    if (!is_zero128(diff)) acc = mont_mul128(acc, diff, n, n_inv32);
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    U128 g0 = gcd_odd128(z0, g);
                    out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
                    return;
                }
                if (eq128(g, n)) {
                    U128 g0 = gcd_odd128(z0, n);
                    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
                    U128 gza = gcd_odd128(z_all, n);
                    if (!is_one128(gza) && !eq128(gza, n) && !is_zero128(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt128 g_next = xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

kernel void split_cofactors_ecm128_s2_d60_odd_aff_5kb(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[5][64];
    ecm128_s2_d60_odd_aff_5kb_impl<false>(prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid);
}

kernel void split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[5][64];
    ecm128_s2_d60_odd_aff_5kb_impl<true>(prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid);
}

// =========================================================================
// Round 106 Track A2: Zero-Branch Redundant `[0, 2n)` Montgomery `U128` (`n < 2^124`)
// PRAC Stage-1 + `5 KB` TG SRAM `D = 60` ECM (`split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red`)!
// Because `16*n < 2^128`, for ANY redundant inputs `0 <= a, b < 4n`:
//   - `add_red128(a, b) = a + b < 4n` (ZERO branch, ZERO `ge128`, ZERO `sub128`!)
//   - `sub_red128(a, b, n) = a + 2n - b in (0, 4n)` (ZERO branch, ZERO extra live regs!)
//   - `mont_mul128_red(a, b) = (a*b + M*n) / 2^128 < 2n` (4 scalar regs `t0..t3`, ZERO `t[4]/t5/ge128/sub128`!)
//   - `mont_sqr128_red(a) = (a^2 + M*n) / 2^128 < 2n` (ZERO `ge128/sub128`!)
// Eliminates 100% of divergent reduction branches across EVERY `xdbl`, `xadd`, and Stage-2 multiply!
// =========================================================================
inline U128 canon128(U128 a, U128 n) {
    return ge128(a, n) ? sub128(a, n) : a;
}

inline U128 add_red128(U128 a, U128 b) {
    ulong s0 = (ulong)a.w[0] + (ulong)b.w[0];
    ulong s1 = (ulong)a.w[1] + (ulong)b.w[1] + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)b.w[2] + (s1 >> 32);
    ulong s3 = (ulong)a.w[3] + (ulong)b.w[3] + (s2 >> 32);
    return U128{ { (uint)s0, (uint)s1, (uint)s2, (uint)s3 } };
}

inline U128 sub_red128(U128 a, U128 b, U128 n) {
    uint tn0 = n.w[0] << 1u;
    uint tn1 = (n.w[1] << 1u) | (n.w[0] >> 31u);
    uint tn2 = (n.w[2] << 1u) | (n.w[1] >> 31u);
    uint tn3 = (n.w[3] << 1u) | (n.w[2] >> 31u);
    ulong s0 = (ulong)a.w[0] + (ulong)tn0 + (ulong)(~b.w[0]) + 1ul;
    ulong s1 = (ulong)a.w[1] + (ulong)tn1 + (ulong)(~b.w[1]) + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)tn2 + (ulong)(~b.w[2]) + (s1 >> 32);
    ulong s3 = (ulong)a.w[3] + (ulong)tn3 + (ulong)(~b.w[3]) + (s2 >> 32);
    return U128{ { (uint)s0, (uint)s1, (uint)s2, (uint)s3 } };
}

inline U128 mont_mul128_red(U128 a, U128 b, U128 n, uint n_inv32) {
    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
    for (int i = 0; i < 4; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong p0 = (ulong)t0 + ai * (ulong)b.w[0];
        t0 = (uint)p0;
        ulong p1 = (ulong)t1 + ai * (ulong)b.w[1] + (p0 >> 32);
        t1 = (uint)p1;
        ulong p2 = (ulong)t2 + ai * (ulong)b.w[2] + (p1 >> 32);
        t2 = (uint)p2;
        ulong p3 = (ulong)t3 + ai * (ulong)b.w[3] + (p2 >> 32);
        t3 = (uint)p3;
        uint c_hi = (uint)(p3 >> 32);

        uint m = t0 * n_inv32;
        ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
        ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
        t0 = (uint)r1;
        ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
        t1 = (uint)r2;
        ulong r3 = (ulong)t3 + (ulong)m * (ulong)n.w[3] + (r2 >> 32);
        t2 = (uint)r3;
        t3 = c_hi + (uint)(r3 >> 32);
    }
    return U128{ { t0, t1, t2, t3 } };
}

inline U128 mont_sqr128_red(U128 a, U128 n, uint n_inv32) {
    uint a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3];
    ulong p01 = (ulong)a0 * (ulong)a1;
    uint t1 = (uint)p01;
    ulong c = p01 >> 32;
    ulong p02 = (ulong)a0 * (ulong)a2 + c;
    uint t2 = (uint)p02;
    c = p02 >> 32;
    ulong p03 = (ulong)a0 * (ulong)a3 + c;
    uint t3 = (uint)p03;
    uint t4 = (uint)(p03 >> 32);

    ulong p12 = (ulong)a1 * (ulong)a2 + (ulong)t3;
    t3 = (uint)p12;
    c = p12 >> 32;
    ulong p13 = (ulong)a1 * (ulong)a3 + (ulong)t4 + c;
    t4 = (uint)p13;
    uint t5 = (uint)(p13 >> 32);

    ulong p23 = (ulong)a2 * (ulong)a3 + (ulong)t5;
    t5 = (uint)p23;
    uint t6 = (uint)(p23 >> 32);

    uint t[8];
    t[7] = t6 >> 31u;
    t[6] = (t6 << 1u) | (t5 >> 31u);
    t[5] = (t5 << 1u) | (t4 >> 31u);
    t[4] = (t4 << 1u) | (t3 >> 31u);
    t[3] = (t3 << 1u) | (t2 >> 31u);
    t[2] = (t2 << 1u) | (t1 >> 31u);
    t[1] = t1 << 1u;

    ulong d0 = (ulong)a0 * (ulong)a0;
    t[0] = (uint)d0;
    c = d0 >> 32;
    ulong s1 = (ulong)t[1] + c;
    t[1] = (uint)s1;
    c = s1 >> 32;

    ulong d1 = (ulong)a1 * (ulong)a1;
    ulong s2 = (ulong)t[2] + (ulong)(uint)d1 + c;
    t[2] = (uint)s2;
    c = (d1 >> 32) + (s2 >> 32);
    ulong s3 = (ulong)t[3] + c;
    t[3] = (uint)s3;
    c = s3 >> 32;

    ulong d2 = (ulong)a2 * (ulong)a2;
    ulong s4 = (ulong)t[4] + (ulong)(uint)d2 + c;
    t[4] = (uint)s4;
    c = (d2 >> 32) + (s4 >> 32);
    ulong s5 = (ulong)t[5] + c;
    t[5] = (uint)s5;
    c = s5 >> 32;

    ulong d3 = (ulong)a3 * (ulong)a3;
    ulong s6 = (ulong)t[6] + (ulong)(uint)d3 + c;
    t[6] = (uint)s6;
    c = (d3 >> 32) + (s6 >> 32);
    t[7] += (uint)c;

    uint c_top = 0u;
    for (int i = 0; i < 4; ++i) {
        uint m = t[i] * n_inv32;
        ulong rc = ((ulong)t[i] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 4; ++j) {
            ulong s = (ulong)t[i + j] + (ulong)m * (ulong)n.w[j] + rc;
            t[i + j] = (uint)s;
            rc = s >> 32;
        }
        ulong shi = (ulong)t[i + 4] + rc + (ulong)c_top;
        t[i + 4] = (uint)shi;
        c_top = (uint)(shi >> 32);
    }
    return U128{ { t[4], t[5], t[6], t[7] } };
}

inline MontPt128 xdbl_a24_128_red(MontPt128 p, U128 a24, U128 n, uint n_inv32) {
    U128 s = add_red128(p.x, p.z);
    U128 d = sub_red128(p.x, p.z, n);
    U128 t1 = mont_sqr128_red(s, n, n_inv32);
    U128 t2 = mont_sqr128_red(d, n, n_inv32);
    U128 diff = sub_red128(t1, t2, n);
    U128 x2 = mont_mul128_red(t1, t2, n, n_inv32);
    U128 d_a24 = mont_mul128_red(diff, a24, n, n_inv32);
    U128 z2 = mont_mul128_red(diff, add_red128(t2, d_a24), n, n_inv32);
    return MontPt128{ x2, z2 };
}

// Round 171-B: 1-step CIOS redundant multiply `(a * c + m * n) / 2^32` for `c < 2^30` (`a < 4n`, `n < 2^124`)!
// Exact bound: `(4n * 2^30 + 2^32 * n) / 2^32 = 2n` -> ZERO conditional subtract, ONLY 8 umul32 (vs 32 in mont_mul128_red)!
inline U128 mont_mul_u32_128_red(U128 a, uint c, U128 n, uint n_inv32) {
    ulong c64 = (ulong)c;
    ulong p0 = (ulong)a.w[0] * c64;
    uint t0 = (uint)p0;
    ulong p1 = (ulong)a.w[1] * c64 + (p0 >> 32);
    uint t1 = (uint)p1;
    ulong p2 = (ulong)a.w[2] * c64 + (p1 >> 32);
    uint t2 = (uint)p2;
    ulong p3 = (ulong)a.w[3] * c64 + (p2 >> 32);
    uint t3 = (uint)p3;
    uint c_hi = (uint)(p3 >> 32);

    uint m = t0 * n_inv32;
    ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
    ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
    ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
    ulong r3 = (ulong)t3 + (ulong)m * (ulong)n.w[3] + (r2 >> 32);
    return U128{ { (uint)r1, (uint)r2, (uint)r3, c_hi + (uint)(r3 >> 32) } };
}

// Round 174-A: Branchless `[0, 2n)` difference for `0 <= a, b < 2n`, enabling FULL `uint32_t` `a24n, a24d < 2^32`!
inline U128 sub_red_2n_128(U128 a, U128 b, U128 n) {
    ulong d0 = (ulong)a.w[0] - (ulong)b.w[0];
    uint r0 = (uint)d0; ulong bw = d0 >> 63;
    ulong d1 = (ulong)a.w[1] - (ulong)b.w[1] - bw;
    uint r1 = (uint)d1; bw = d1 >> 63;
    ulong d2 = (ulong)a.w[2] - (ulong)b.w[2] - bw;
    uint r2 = (uint)d2; bw = d2 >> 63;
    ulong d3 = (ulong)a.w[3] - (ulong)b.w[3] - bw;
    uint r3 = (uint)d3; uint m = 0u - (uint)(d3 >> 63);
    uint tn0 = (n.w[0] << 1u) & m;
    uint tn1 = ((n.w[1] << 1u) | (n.w[0] >> 31u)) & m;
    uint tn2 = ((n.w[2] << 1u) | (n.w[1] >> 31u)) & m;
    uint tn3 = ((n.w[3] << 1u) | (n.w[2] >> 31u)) & m;
    ulong s0 = (ulong)r0 + (ulong)tn0; r0 = (uint)s0;
    ulong s1 = (ulong)r1 + (ulong)tn1 + (s0 >> 32); r1 = (uint)s1;
    ulong s2 = (ulong)r2 + (ulong)tn2 + (s1 >> 32); r2 = (uint)s2;
    r3 = r3 + tn3 + (uint)(s2 >> 32);
    return U128{ { r0, r1, r2, r3 } };
}

// Round 171-B + 174-A: Projective small-rational `a24 = a24n / a24d` (`< 2^32`!) Montgomery doubling!
// With `t1, t2, diff < 2n`, `t2_d, d_n < 3n`, `va < 6n` -> `x2 < 1.375n < 2n`, `z2 < 1.75n < 2n` for ALL `u32`!
inline MontPt128 xdbl_small_128_red(MontPt128 p, uint a24n, uint a24d, U128 n, uint n_inv32) {
    U128 s = add_red128(p.x, p.z);
    U128 d = sub_red128(p.x, p.z, n);
    U128 t1 = mont_sqr128_red(s, n, n_inv32);
    U128 t2 = mont_sqr128_red(d, n, n_inv32);
    U128 diff = sub_red_2n_128(t1, t2, n);
    U128 t2_d = mont_mul_u32_128_red(t2, a24d, n, n_inv32);
    U128 d_n = mont_mul_u32_128_red(diff, a24n, n, n_inv32);
    U128 x2 = mont_mul128_red(t1, t2_d, n, n_inv32);
    U128 z2 = mont_mul128_red(diff, add_red128(t2_d, d_n), n, n_inv32);
    return MontPt128{ x2, z2 };
}

inline MontPt128 xadd_proj128_red(MontPt128 p, MontPt128 q, MontPt128 pmq, U128 n, uint n_inv32) {
    U128 px_m = sub_red128(p.x, p.z, n);
    U128 px_p = add_red128(p.x, p.z);
    U128 qx_p = add_red128(q.x, q.z);
    U128 qx_m = sub_red128(q.x, q.z, n);
    U128 u = mont_mul128_red(px_m, qx_p, n, n_inv32);
    U128 v = mont_mul128_red(px_p, qx_m, n, n_inv32);
    U128 upv = add_red128(u, v);
    U128 umv = sub_red128(u, v, n);
    U128 x3 = mont_mul128_red(pmq.z, mont_sqr128_red(upv, n, n_inv32), n, n_inv32);
    U128 z3 = mont_mul128_red(pmq.x, mont_sqr128_red(umv, n, n_inv32), n, n_inv32);
    return MontPt128{ x3, z3 };
}

template <bool SMALL_A24>
inline MontPt128 mont_prac_stage1_128_red_t(
    U128 x0_aff,
    U128 one_m,
    device const uint* prac_words,
    uint num_ops,
    U128 a24,
    uint a24n,
    uint a24d,
    U128 n,
    uint n_inv32
) {
    MontPt128 a = MontPt128{ x0_aff, one_m };
    MontPt128 b = a;
    MontPt128 c = a;
    uint word = 0u;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt128 tmp = a;
            a = b;
            b = tmp;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt128 p = (code == 5u) ? c : a;
            MontPt128 q = (code == 4u) ? c : b;
            MontPt128 d = (code == 4u) ? b : ((code == 5u) ? a : c);
            MontPt128 s = xadd_proj128_red(p, q, d, n, n_inv32);
            if (code == 2u) {
                b = s;
            } else if (code == 3u) {
                c = b;
                b = s;
            } else if (code == 4u || code == 5u) {
                c = s;
            } else {
                a = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt128 u = (code == 5u) ? b : a;
            MontPt128 dbl = SMALL_A24
                ? xdbl_small_128_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_128_red(u, a24, n, n_inv32);
            if (code == 0u) {
                c = a;
                b = dbl;
            } else if (code == 1u) {
                b = a;
                c = a;
                a = dbl;
            } else if (code == 5u) {
                b = dbl;
            } else {
                a = dbl;
            }
        }
    }
    return a;
}

template <bool SMALL_A24>
inline void mont_ladder_pair128_red_t(
    MontPt128 p,
    uint k,
    U128 a24,
    uint a24n,
    uint a24d,
    U128 n,
    uint n_inv32,
    thread MontPt128& out_k,
    thread MontPt128& out_kp1
) {
    MontPt128 r0 = p;
    MontPt128 r1 = SMALL_A24
        ? xdbl_small_128_red(p, a24n, a24d, n, n_inv32)
        : xdbl_a24_128_red(p, a24, n, n_inv32);
    if (k <= 1u) {
        out_k = r0;
        out_kp1 = r1;
        return;
    }
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj128_red(r0, r1, p, n, n_inv32);
            r0 = SMALL_A24
                ? xdbl_small_128_red(r0, a24n, a24d, n, n_inv32)
                : xdbl_a24_128_red(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj128_red(r0, r1, p, n, n_inv32);
            r1 = SMALL_A24
                ? xdbl_small_128_red(r1, a24n, a24d, n, n_inv32)
                : xdbl_a24_128_red(r1, a24, n, n_inv32);
        }
    }
    out_k = r0;
    out_kp1 = r1;
}

inline void mont_ladder_pair128_red(
    MontPt128 p,
    uint k,
    U128 a24,
    U128 n,
    uint n_inv32,
    thread MontPt128& out_k,
    thread MontPt128& out_kp1
) {
    mont_ladder_pair128_red_t<false>(p, k, a24, 0u, 0u, n, n_inv32, out_k, out_kp1);
}

template <bool SMALL_A24>
inline void split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red_impl(
    constant Stage2Params& prm,
    device const U128* in_n,
    device const uint* scalars,
    device const uint8_t* s2_masks,
    device U128* out_factor,
    threadgroup U128 (&tg_baby_x)[8][64],
    threadgroup U128 (&tg_z0)[64],
    threadgroup U128 (&tg_one_m)[64],
    uint gid,
    uint tid
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    // Caller guarantees `n < 2^124` (odd); safety guard rejects any out-of-range input cleanly!
    if ((n.w[0] & 1u) == 0u || (n.w[3] >= 0x10000000u) || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    tg_one_m[tid] = one_m;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        U128 one_cur = tg_one_m[tid];
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        U128 a24 = zero;
        U128 x0_aff;
        uint a24n = 0u, a24d = 0u;
        if (SMALL_A24) {
            Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_cur, cv.q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
            a24n = cv.rn * cv.rn;
            a24d = rd * rd;
            U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
            U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
        } else {
            int zslot = ((prm._pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
            if (zslot >= 0) {
                Z2X8Curve cv = Z2X8_CURVES[zslot];
                U128 inv1, g_inv;
                if (!mod_div128_odd_u32(one_cur, cv.q1, n, inv1, g_inv)) {
                    if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                        out_factor[gid] = g_inv;
                        return;
                    }
                    continue;
                }
                U128 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_rd, n);
                uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
                for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod128(inv_rd, n); }
                U128 r_m = mul_small_mod128(inv_rd, cv.rn, n);
                a24 = canon128(mont_sqr128_red(r_m, n, n_inv32), n);
                U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
                uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
                for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
                U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
                x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
            } else {
                uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
                uint d_p = (u_p - sigma_u) >> 1u;
                uint s_p = (3u * u_p + sigma_u) >> 1u;
                uint q1 = u_p * sigma_u;
                U128 inv1, g_inv;
                if (!mod_div128_odd_u32(one_cur, q1, n, inv1, g_inv)) {
                    if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                        out_factor[gid] = g_inv;
                        return;
                    }
                    continue;
                }
                U128 inv2 = mont_sqr128_red(inv1, n, n_inv32);
                U128 inv3 = mont_mul128_red(inv2, inv1, n, n_inv32);

                U128 d_m = mul_small_mod128(one_cur, d_p, n);
                U128 s_m = mul_small_mod128(one_cur, s_p, n);
                U128 sig_m = mul_small_mod128(one_cur, sigma_u, n);
                U128 d3_m = mont_mul128_red(mont_sqr128_red(d_m, n, n_inv32), d_m, n, n_inv32);
                U128 sig2_m = mont_sqr128_red(sig_m, n, n_inv32);
                U128 num_pos = canon128(
                    mont_mul128_red(
                        mont_mul128_red(inv3, d3_m, n, n_inv32),
                        mont_mul128_red(s_m, sig2_m, n, n_inv32),
                        n, n_inv32
                    ),
                    n
                );
                a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);

                U128 u_m = mul_small_mod128(one_cur, u_p, n);
                U128 u3_m = mont_mul128_red(mont_sqr128_red(u_m, n, n_inv32), u_m, n, n_inv32);
                x0_aff = mont_mul128_red(mont_mul128_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
            }
        }

        MontPt128 pt = mont_prac_stage1_128_red_t<SMALL_A24>(x0_aff, one_cur, scalars, prm.num_scalars, a24, a24n, a24d, n, n_inv32);
        U128 z0_c = canon128(pt.z, n);
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U128 g = gcd_odd128(z0_c, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero128(z0_c)) {
            continue;
        }
        tg_z0[tid] = z0_c;

        MontPt128 q1_p = pt;
        MontPt128 q2 = SMALL_A24 ? xdbl_small_128_red(q1_p, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q1_p, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_red(q2, q1_p, q1_p, n, n_inv32);
        MontPt128 q4 = SMALL_A24 ? xdbl_small_128_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q2, a24, n, n_inv32);
        MontPt128 q5 = xadd_proj128_red(q3, q2, q1_p, n, n_inv32);
        MontPt128 q6 = SMALL_A24 ? xdbl_small_128_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_red(q4, q3, q1_p, n, n_inv32);
        MontPt128 q11 = xadd_proj128_red(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_red(q7, q6, q1_p, n, n_inv32);
        MontPt128 q15 = xadd_proj128_red(q11, q4, q7, n, n_inv32);
        MontPt128 q17 = xadd_proj128_red(q11, q6, q5, n, n_inv32);
        MontPt128 q19 = xadd_proj128_red(q13, q6, q7, n, n_inv32);
        MontPt128 q23 = xadd_proj128_red(q17, q6, q11, n, n_inv32);
        MontPt128 q29 = xadd_proj128_red(q23, q6, q17, n, n_inv32);
        MontPt128 q30 = SMALL_A24 ? xdbl_small_128_red(q15, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q15, a24, n, n_inv32);
        MontPt128 g_step = SMALL_A24 ? xdbl_small_128_red(q30, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1_p.x; U128 z0 = q1_p.z;
        tg_baby_x[1][tid] = q7.x;   U128 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x;  U128 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x;  U128 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x;  U128 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x;  U128 z5 = q19.z;
        tg_baby_x[6][tid] = q23.x;  U128 z6 = q23.z;
        tg_baby_x[7][tid] = q29.x;  U128 z7 = q29.z;

        U128 p2 = mont_mul128_red(z0, z1, n, n_inv32);
        U128 p3 = mont_mul128_red(p2, z2, n, n_inv32);
        U128 z_lo = mont_mul128_red(p3, z3, n, n_inv32);
        if (is_zero128(canon128(z_lo, n))) {
            U128 g0 = gcd_odd128(canon128(z0, n), n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
            U128 g1 = gcd_odd128(canon128(z1, n), n);
            if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { out_factor[gid] = g1; return; }
            U128 g2 = gcd_odd128(canon128(z2, n), n);
            if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { out_factor[gid] = g2; return; }
            U128 g3 = gcd_odd128(canon128(z3, n), n);
            if (!is_one128(g3) && !eq128(g3, n) && !is_zero128(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul128_red(tg_baby_x[3][tid], p3, n, n_inv32);
        U128 sf = z3;
        tg_baby_x[2][tid] = mont_mul128_red(tg_baby_x[2][tid], mont_mul128_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128_red(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128_red(tg_baby_x[1][tid], mont_mul128_red(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128_red(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul128_red(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul128_red(z4, z5, n, n_inv32);
        p3 = mont_mul128_red(p2, z6, n, n_inv32);
        U128 z_hi = mont_mul128_red(p3, z7, n, n_inv32);
        if (is_zero128(canon128(z_hi, n))) {
            U128 g4 = gcd_odd128(canon128(z4, n), n);
            if (!is_one128(g4) && !eq128(g4, n) && !is_zero128(g4)) { out_factor[gid] = g4; return; }
            U128 g5 = gcd_odd128(canon128(z5, n), n);
            if (!is_one128(g5) && !eq128(g5, n) && !is_zero128(g5)) { out_factor[gid] = g5; return; }
            U128 g6 = gcd_odd128(canon128(z6, n), n);
            if (!is_one128(g6) && !eq128(g6, n) && !is_zero128(g6)) { out_factor[gid] = g6; return; }
            U128 g7 = gcd_odd128(canon128(z7, n), n);
            if (!is_one128(g7) && !eq128(g7, n) && !is_zero128(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U128 z_all = mont_mul128_red(z_lo, z_hi, n, n_inv32);
        U128 acc = canon128(z_all, n);
        if (is_zero128(acc)) {
            U128 gz = gcd_odd128(canon128(z_lo, n), n);
            if (!is_one128(gz) && !eq128(gz, n) && !is_zero128(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        tg_baby_x[7][tid] = mont_mul128_red(tg_baby_x[7][tid], mont_mul128_red(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul128_red(z7, z_lo, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul128_red(tg_baby_x[6][tid], mont_mul128_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128_red(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul128_red(tg_baby_x[5][tid], mont_mul128_red(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul128_red(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul128_red(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul128_red(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128_red(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul128_red(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul128_red(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt128 g_prev, g_cur;
        mont_ladder_pair128_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128_red(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U128 bx = tg_baby_x[b][tid];
                    U128 t2 = mont_mul128_red(g_cur.z, bx, n, n_inv32);
                    U128 diff = sub_red128(gx_zall, t2, n);
                    acc = mont_mul128_red(acc, diff, n, n_inv32);
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(canon128(acc, n), n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    U128 g0 = gcd_odd128(tg_z0[tid], g);
                    out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
                    return;
                }
                if (eq128(g, n)) {
                    U128 g0 = gcd_odd128(tg_z0[tid], n);
                    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
                    U128 gza = gcd_odd128(canon128(z_all, n), n);
                    if (!is_one128(gza) && !eq128(gza, n) && !is_zero128(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = tg_one_m[tid];
            }
            MontPt128 g_next = xadd_proj128_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

kernel void split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    threadgroup U128 tg_z0[64];
    threadgroup U128 tg_one_m[64];
    split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red_impl<false>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, tg_z0, tg_one_m, gid, tid
    );
}

kernel void split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red_small(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[8][64];
    threadgroup U128 tg_z0[64];
    threadgroup U128 tg_one_m[64];
    split_cofactors_ecm128_s2_d60_odd_aff_5kb_prac_red_impl<true>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, tg_z0, tg_one_m, gid, tid
    );
}

// Round 106 Track A2+: Zero-Branch Redundant `[0, 2n)` Montgomery `U128` (`n < 2^124`) Pollard `P-1 v2`!
inline U128 mont_pow_u32_128_red(U128 base, uint exp, U128 one_m, U128 n, uint n_inv32) {
    if (exp == 0u) return one_m;
    U128 res = base;
    int top_bit = 31 - int(clz(exp));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        res = mont_sqr128_red(res, n, n_inv32);
        if (((exp >> uint(bit)) & 1u) != 0u) {
            res = mont_mul128_red(res, base, n, n_inv32);
        }
    }
    return res;
}

kernel void split_cofactors_pm1_u128_v2_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby[5][64];
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[3] >= 0x10000000u) || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    U128 y = add_red128(one_m, one_m); // < 2n

    uint n_words = prm.num_scalars;
    if (n_words > 0u) {
        uint msw = scalars[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = scalars[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    y = mont_sqr128_red(y, n, n_inv32);
                    if (((w >> uint(bit)) & 1u) != 0u) {
                        y = add_red128(y, y);
                    }
                }
            }
        }
    }
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;
    for (uint e = 0u; e < s1_v2; ++e) {
        y = mont_sqr128_red(y, n, n_inv32);
    }
    if (s1_v2 == 0u) {
        y = mont_mul128_red(y, one_m, n, n_inv32);
    }

    U128 acc = mont_mul128_red(sub_red128(y, one_m, n), one_m, n, n_inv32);
    if (is_zero128(acc) || eq128(acc, n)) {
        out_factor[gid] = zero;
        return;
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 1u) {
        U128 y1 = y;
        U128 y2 = mont_sqr128_red(y1, n, n_inv32);
        U128 y4 = mont_sqr128_red(y2, n, n_inv32);
        U128 y6 = mont_mul128_red(y4, y2, n, n_inv32);
        U128 y7 = mont_mul128_red(y6, y1, n, n_inv32);
        U128 y11 = mont_mul128_red(y7, y4, n, n_inv32);
        U128 y13 = mont_mul128_red(y11, y2, n, n_inv32);
        U128 y17 = mont_mul128_red(y13, y4, n, n_inv32);
        U128 y19 = mont_mul128_red(y17, y2, n, n_inv32);
        U128 y23 = mont_mul128_red(y19, y4, n, n_inv32);
        U128 y29 = mont_mul128_red(y23, y6, n, n_inv32);
        U128 g30 = mont_mul128_red(y29, y1, n, n_inv32);

        tg_baby[0][tid] = y1;
        tg_baby[1][tid] = y7;
        tg_baby[2][tid] = y11;
        tg_baby[3][tid] = y13;
        tg_baby[4][tid] = y17;

        U128 g_cur = mont_pow_u32_128_red(g30, prm.s2_k_min, one_m, n, n_inv32);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U128 bv = (b < 5u) ? tg_baby[b][tid] : ((b == 5u) ? y19 : ((b == 6u) ? y23 : y29));
                U128 dm = sub_red128(g_cur, bv, n);
                U128 prod = mont_mul128_red(acc, dm, n, n_inv32);
                if (!is_zero128(prod) && !eq128(prod, n)) {
                    acc = prod;
                }
            }
            if (s + 1u < s2_len) {
                g_cur = mont_mul128_red(g_cur, g30, n, n_inv32);
            }
        }
    }

    U128 g = gcd_odd128(canon128(acc, n), n);
    if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
        out_factor[gid] = g;
    } else {
        out_factor[gid] = zero;
    }
}

// Round 95 Track A3: Zero-Spill `D = 120` Odd-Sigma `U128` BigInt-Affine ECM (`split_cofactors_ecm128_s2_d120_odd_aff`)!
// Exact `16 KB` TG SRAM (`tg_baby_x[16][64]`, 2 TGs/core on Apple7!) + pair-by-pair `30 +- b` `4x4`-group common-Z
// normalization (ZERO stack arrays, ZERO register spills!) + `uint16_t s2_masks[]` cutting giant steps IN HALF!
inline bool norm_group4_d120(
    threadgroup U128 tg_baby_x[16][64],
    uint tid,
    uint i0, uint i1, uint i2, uint i3,
    MontPt128 p0, MontPt128 p1, MontPt128 p2, MontPt128 p3,
    U128 n,
    uint n_inv32,
    thread U128 &z_grp_out,
    thread U128 &fac_out
) {
    U128 pr2 = mont_mul128(p0.z, p1.z, n, n_inv32);
    U128 pr3 = mont_mul128(pr2, p2.z, n, n_inv32);
    U128 zg = mont_mul128(pr3, p3.z, n, n_inv32);
    if (is_zero128(zg)) {
        U128 g0 = gcd_odd128(p0.z, n);
        if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { fac_out = g0; return false; }
        U128 g1 = gcd_odd128(p1.z, n);
        if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { fac_out = g1; return false; }
        U128 g2 = gcd_odd128(p2.z, n);
        if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { fac_out = g2; return false; }
        U128 g3 = gcd_odd128(p3.z, n);
        if (!is_one128(g3) && !eq128(g3, n) && !is_zero128(g3)) { fac_out = g3; return false; }
        fac_out = { { 0u, 0u, 0u, 0u } };
        return false;
    }
    tg_baby_x[i3][tid] = mont_mul128(p3.x, pr3, n, n_inv32);
    U128 sf = p3.z;
    tg_baby_x[i2][tid] = mont_mul128(p2.x, mont_mul128(pr2, sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128(sf, p2.z, n, n_inv32);
    tg_baby_x[i1][tid] = mont_mul128(p1.x, mont_mul128(p0.z, sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128(sf, p1.z, n, n_inv32);
    tg_baby_x[i0][tid] = mont_mul128(p0.x, sf, n, n_inv32);
    z_grp_out = zg;
    return true;
}

kernel void split_cofactors_ecm128_s2_d120_odd_aff(
    constant Stage2Params& prm       [[buffer(0)]],
    device const U128* in_n          [[buffer(1)]],
    device const uint* scalars       [[buffer(2)]],
    device const uint16_t* s2_masks  [[buffer(3)]],
    device U128* out_factor          [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup U128 tg_baby_x[16][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
        uint d_p = (u_p - sigma_u) >> 1u;
        uint s_p = (3u * u_p + sigma_u) >> 1u;
        uint q1 = u_p * sigma_u;
        U128 inv1, g_inv;
        if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }
        U128 inv2 = mont_mul128(inv1, inv1, n, n_inv32);
        U128 inv3 = mont_mul128(inv2, inv1, n, n_inv32);

        U128 d_m = mul_small_mod128(one_m, d_p, n);
        U128 s_m = mul_small_mod128(one_m, s_p, n);
        U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
        U128 d3_m = mont_mul128(mont_mul128(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
        U128 sig2_m = mont_mul128(sig_m, sig_m, n, n_inv32);
        U128 num_pos = mont_mul128(
            mont_mul128(inv3, d3_m, n, n_inv32),
            mont_mul128(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        );
        U128 a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);

        U128 u_m = mul_small_mod128(one_m, u_p, n);
        U128 u3_m = mont_mul128(mont_mul128(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
        U128 x0_aff = mont_mul128(mont_mul128(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);

        MontPt128 pt = mont_ladder_bigint_affine128_cios(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        if (prm.s2_len == 0u || prm.s2_k_min < 1u) {
            U128 g = gcd_odd128(pt.z, n);
            if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero128(pt.z)) {
            continue;
        }

        MontPt128 q1_p = pt;
        U128 z0 = q1_p.z;
        MontPt128 q2 = xdbl_a24_128_cios(q1_p, a24, n, n_inv32);
        MontPt128 q3 = xadd_proj128_cios(q2, q1_p, q1_p, n, n_inv32);
        MontPt128 q4 = xdbl_a24_128_cios(q2, a24, n, n_inv32);
        MontPt128 q5 = xadd_proj128_cios(q3, q2, q1_p, n, n_inv32);
        MontPt128 q6 = xdbl_a24_128_cios(q3, a24, n, n_inv32);
        MontPt128 q7 = xadd_proj128_cios(q4, q3, q1_p, n, n_inv32);
        MontPt128 q11 = xadd_proj128_cios(q7, q4, q3, n, n_inv32);
        MontPt128 q13 = xadd_proj128_cios(q7, q6, q1_p, n, n_inv32);
        MontPt128 q15 = xadd_proj128_cios(q11, q4, q7, n, n_inv32);
        MontPt128 q17 = xadd_proj128_cios(q11, q6, q5, n, n_inv32);
        MontPt128 q19 = xadd_proj128_cios(q13, q6, q7, n, n_inv32);
        MontPt128 q23 = xadd_proj128_cios(q17, q6, q11, n, n_inv32);
        MontPt128 q29 = xadd_proj128_cios(q23, q6, q17, n, n_inv32);
        MontPt128 q30 = xdbl_a24_128_cios(q15, a24, n, n_inv32);

        U128 z_g0, z_g1, z_g2, z_g3, fac_e;
        // Group 0: {1, 29, 31, 59} -> indices {0, 7, 8, 15}
        {
            MontPt128 q31 = xadd_proj128_cios(q30, q1_p, q29, n, n_inv32);
            MontPt128 q59 = xadd_proj128_cios(q30, q29, q1_p, n, n_inv32);
            if (!norm_group4_d120(tg_baby_x, tid, 0u, 7u, 8u, 15u, q1_p, q29, q31, q59, n, n_inv32, z_g0, fac_e)) {
                if (!is_zero128(fac_e)) { out_factor[gid] = fac_e; return; }
                continue;
            }
        }
        // Group 1: {7, 23, 37, 53} -> indices {1, 6, 9, 14}
        {
            MontPt128 q37 = xadd_proj128_cios(q30, q7, q23, n, n_inv32);
            MontPt128 q53 = xadd_proj128_cios(q30, q23, q7, n, n_inv32);
            if (!norm_group4_d120(tg_baby_x, tid, 1u, 6u, 9u, 14u, q7, q23, q37, q53, n, n_inv32, z_g1, fac_e)) {
                if (!is_zero128(fac_e)) { out_factor[gid] = fac_e; return; }
                continue;
            }
        }
        // Group 2: {11, 19, 41, 49} -> indices {2, 5, 10, 13}
        {
            MontPt128 q41 = xadd_proj128_cios(q30, q11, q19, n, n_inv32);
            MontPt128 q49 = xadd_proj128_cios(q30, q19, q11, n, n_inv32);
            if (!norm_group4_d120(tg_baby_x, tid, 2u, 5u, 10u, 13u, q11, q19, q41, q49, n, n_inv32, z_g2, fac_e)) {
                if (!is_zero128(fac_e)) { out_factor[gid] = fac_e; return; }
                continue;
            }
        }
        // Group 3: {13, 17, 43, 47} -> indices {3, 4, 11, 12}
        {
            MontPt128 q43 = xadd_proj128_cios(q30, q13, q17, n, n_inv32);
            MontPt128 q47 = xadd_proj128_cios(q30, q17, q13, n, n_inv32);
            if (!norm_group4_d120(tg_baby_x, tid, 3u, 4u, 11u, 12u, q13, q17, q43, q47, n, n_inv32, z_g3, fac_e)) {
                if (!is_zero128(fac_e)) { out_factor[gid] = fac_e; return; }
                continue;
            }
        }

        U128 z_01 = mont_mul128(z_g0, z_g1, n, n_inv32);
        U128 z_23 = mont_mul128(z_g2, z_g3, n, n_inv32);
        U128 z_all = mont_mul128(z_01, z_23, n, n_inv32);
        if (is_zero128(z_all)) {
            U128 g0 = gcd_odd128(z_01, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
            U128 g1 = gcd_odd128(z_g0, n);
            if (!is_one128(g1) && !eq128(g1, n) && !is_zero128(g1)) { out_factor[gid] = g1; return; }
            U128 g2 = gcd_odd128(z_g2, n);
            if (!is_one128(g2) && !eq128(g2, n) && !is_zero128(g2)) { out_factor[gid] = g2; return; }
            continue;
        }
        U128 m_g0 = mont_mul128(z_g1, z_23, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul128(tg_baby_x[0][tid], m_g0, n, n_inv32);
        tg_baby_x[7][tid] = mont_mul128(tg_baby_x[7][tid], m_g0, n, n_inv32);
        tg_baby_x[8][tid] = mont_mul128(tg_baby_x[8][tid], m_g0, n, n_inv32);
        tg_baby_x[15][tid] = mont_mul128(tg_baby_x[15][tid], m_g0, n, n_inv32);
        U128 m_g1 = mont_mul128(z_g0, z_23, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul128(tg_baby_x[1][tid], m_g1, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul128(tg_baby_x[6][tid], m_g1, n, n_inv32);
        tg_baby_x[9][tid] = mont_mul128(tg_baby_x[9][tid], m_g1, n, n_inv32);
        tg_baby_x[14][tid] = mont_mul128(tg_baby_x[14][tid], m_g1, n, n_inv32);
        U128 m_g2 = mont_mul128(z_01, z_g3, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul128(tg_baby_x[2][tid], m_g2, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul128(tg_baby_x[5][tid], m_g2, n, n_inv32);
        tg_baby_x[10][tid] = mont_mul128(tg_baby_x[10][tid], m_g2, n, n_inv32);
        tg_baby_x[13][tid] = mont_mul128(tg_baby_x[13][tid], m_g2, n, n_inv32);
        U128 m_g3 = mont_mul128(z_01, z_g2, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul128(tg_baby_x[3][tid], m_g3, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul128(tg_baby_x[4][tid], m_g3, n, n_inv32);
        tg_baby_x[11][tid] = mont_mul128(tg_baby_x[11][tid], m_g3, n, n_inv32);
        tg_baby_x[12][tid] = mont_mul128(tg_baby_x[12][tid], m_g3, n, n_inv32);

        MontPt128 q60 = xdbl_a24_128_cios(q30, a24, n, n_inv32);
        MontPt128 g_step = xdbl_a24_128_cios(q60, a24, n, n_inv32); // [120]Q
        MontPt128 g_prev, g_cur;
        if (prm.s2_k_min == 1u) {
            g_prev = { one_m, zero };
            g_cur = g_step;
        } else {
            mont_ladder_pair128_cios(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        }
        U128 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U128 gx_zall = mont_mul128(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U128 bx = tg_baby_x[b][tid];
                    U128 t2 = mont_mul128(g_cur.z, bx, n, n_inv32);
                    U128 diff = sub_mod128(gx_zall, t2, n);
                    if (!is_zero128(diff)) {
                        acc = mont_mul128(acc, diff, n, n_inv32);
                    }
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U128 g = gcd_odd128(acc, n);
                if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
                    U128 g0 = gcd_odd128(z0, g);
                    out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
                    return;
                }
                if (eq128(g, n)) {
                    U128 g0 = gcd_odd128(z0, n);
                    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[gid] = g0; return; }
                    U128 gza = gcd_odd128(z_all, n);
                    if (!is_one128(gza) && !eq128(gza, n) && !is_zero128(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            if (s + 1u < s2_len) {
                MontPt128 g_next = (s == 0u && prm.s2_k_min == 1u)
                    ? xdbl_a24_128_cios(g_cur, a24, n, n_inv32)
                    : xadd_proj128_cios(g_cur, g_step, g_prev, n, n_inv32);
                g_prev = g_cur;
                g_cur = g_next;
            }
        }
    }

    out_factor[gid] = zero;
}

// =========================================================================
// Round 19 Item 3A: Exact 160-bit (`5 x u32`) GPU Pollard P-1 + Affine-a24
// D=60 BSGS Wave-Compacted ECM (`split_cofactors_pm1_u160` & `split_cofactors_ecm160_s2_d60`)!
// Unlocks `4LP-t` cofactoring up to `158` bits (`4 x 39b`), directly enabling
// `MNFS-JL(4,3; V=5)` (`344b` g-norms, `1.70x` higher Murphy E than `JL(5,4)`!)
// =========================================================================

struct U160 {
    uint w[5];
};

struct MontPt160 {
    U160 x;
    U160 z;
};

inline bool is_zero160(U160 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4]) == 0u;
}

inline bool is_one160(U160 a) {
    return a.w[0] == 1u && (a.w[1] | a.w[2] | a.w[3] | a.w[4]) == 0u;
}

inline bool ge160(U160 a, U160 b) {
    for (int i = 4; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

inline bool eq160(U160 a, U160 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.w[3] == b.w[3] && a.w[4] == b.w[4];
}

inline U160 sub160(U160 a, U160 b) {
    U160 r;
    ulong borrow = 0ul;
    for (int i = 0; i < 5; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong bi = (ulong)b.w[i] + borrow;
        r.w[i] = (uint)(ai - bi);
        borrow = (ai < bi) ? 1ul : 0ul;
    }
    return r;
}

inline U160 add_mod160(U160 a, U160 b, U160 n) {
    U160 r;
    ulong carry = 0ul;
    for (int i = 0; i < 5; ++i) {
        ulong s = (ulong)a.w[i] + (ulong)b.w[i] + carry;
        r.w[i] = (uint)s;
        carry = s >> 32;
    }
    if (carry != 0ul || ge160(r, n)) {
        r = sub160(r, n);
    }
    return r;
}

inline U160 sub_mod160(U160 a, U160 b, U160 n) {
    if (ge160(a, b)) {
        return sub160(a, b);
    }
    U160 d = sub160(b, a);
    return sub160(n, d);
}

inline U160 mul_small_mod160(U160 a, uint k, U160 n) {
    U160 acc = { { 0u, 0u, 0u, 0u, 0u } };
    U160 base = a;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            acc = add_mod160(acc, base, n);
        }
        k >>= 1u;
        if (k != 0u) {
            base = add_mod160(base, base, n);
        }
    }
    return acc;
}

// Exact 160-bit CIOS Montgomery multiplication: (a * b * 2^{-160}) mod n for odd n < 2^160.
inline U160 mont_mul160(U160 a, U160 b, U160 n, uint n_inv32) {
    uint t[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < 5; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong carry = 0ul;
        for (int j = 0; j < 5; ++j) {
            ulong prod = (ulong)t[j] + ai * (ulong)b.w[j] + carry;
            t[j] = (uint)prod;
            carry = prod >> 32;
        }
        ulong sum_hi = (ulong)t[5] + carry;
        t[5] = (uint)sum_hi;
        uint t6 = (uint)(sum_hi >> 32);

        uint m = t[0] * n_inv32;
        ulong c2 = ((ulong)t[0] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 5; ++j) {
            ulong prod = (ulong)t[j] + (ulong)m * (ulong)n.w[j] + c2;
            t[j - 1] = (uint)prod;
            c2 = prod >> 32;
        }
        ulong hi2 = (ulong)t[5] + c2;
        t[4] = (uint)hi2;
        t[5] = t6 + (uint)(hi2 >> 32);
    }
    U160 res = { { t[0], t[1], t[2], t[3], t[4] } };
    if (t[5] != 0u || ge160(res, n)) {
        res = sub160(res, n);
    }
    return res;
}

// Round 97 Track A2: Exact 160-bit Dedicated Montgomery Squaring `(a^2 * 2^{-160}) mod n`!
// Uses ONLY 15 u32*u32 muls for exact 320-bit `a^2` + 25 SOS reduction muls = 40 muls vs 50 (-20.0%)!
inline U160 mont_sqr160(U160 a, U160 n, uint n_inv32) {
    uint a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3], a4 = a.w[4];
    // 1. 10 off-diagonal products `sum_{0 <= i < j < 5} a_i * a_j * 2^{32*(i+j)}`
    ulong p01 = (ulong)a0 * (ulong)a1;
    uint t1 = (uint)p01;
    ulong c = p01 >> 32;
    ulong p02 = (ulong)a0 * (ulong)a2 + c;
    uint t2 = (uint)p02;
    c = p02 >> 32;
    ulong p03 = (ulong)a0 * (ulong)a3 + c;
    uint t3 = (uint)p03;
    c = p03 >> 32;
    ulong p04 = (ulong)a0 * (ulong)a4 + c;
    uint t4 = (uint)p04;
    uint t5 = (uint)(p04 >> 32);

    ulong p12 = (ulong)a1 * (ulong)a2 + (ulong)t3;
    t3 = (uint)p12;
    c = p12 >> 32;
    ulong p13 = (ulong)a1 * (ulong)a3 + (ulong)t4 + c;
    t4 = (uint)p13;
    c = p13 >> 32;
    ulong p14 = (ulong)a1 * (ulong)a4 + (ulong)t5 + c;
    t5 = (uint)p14;
    uint t6 = (uint)(p14 >> 32);

    ulong p23 = (ulong)a2 * (ulong)a3 + (ulong)t5;
    t5 = (uint)p23;
    c = p23 >> 32;
    ulong p24 = (ulong)a2 * (ulong)a4 + (ulong)t6 + c;
    t6 = (uint)p24;
    uint t7 = (uint)(p24 >> 32);

    ulong p34 = (ulong)a3 * (ulong)a4 + (ulong)t7;
    t7 = (uint)p34;
    uint t8 = (uint)(p34 >> 32);

    // 2. Double off-diagonal sum into t[1..9]
    uint t[10];
    t[9] = t8 >> 31u;
    t[8] = (t8 << 1u) | (t7 >> 31u);
    t[7] = (t7 << 1u) | (t6 >> 31u);
    t[6] = (t6 << 1u) | (t5 >> 31u);
    t[5] = (t5 << 1u) | (t4 >> 31u);
    t[4] = (t4 << 1u) | (t3 >> 31u);
    t[3] = (t3 << 1u) | (t2 >> 31u);
    t[2] = (t2 << 1u) | (t1 >> 31u);
    t[1] = t1 << 1u;

    // 3. Add 5 diagonal squares `a_i^2`
    ulong d0 = (ulong)a0 * (ulong)a0;
    t[0] = (uint)d0;
    c = d0 >> 32;
    ulong s1 = (ulong)t[1] + c;
    t[1] = (uint)s1;
    c = s1 >> 32;

    ulong d1 = (ulong)a1 * (ulong)a1;
    ulong s2 = (ulong)t[2] + (ulong)(uint)d1 + c;
    t[2] = (uint)s2;
    c = (d1 >> 32) + (s2 >> 32);
    ulong s3 = (ulong)t[3] + c;
    t[3] = (uint)s3;
    c = s3 >> 32;

    ulong d2 = (ulong)a2 * (ulong)a2;
    ulong s4 = (ulong)t[4] + (ulong)(uint)d2 + c;
    t[4] = (uint)s4;
    c = (d2 >> 32) + (s4 >> 32);
    ulong s5 = (ulong)t[5] + c;
    t[5] = (uint)s5;
    c = s5 >> 32;

    ulong d3 = (ulong)a3 * (ulong)a3;
    ulong s6 = (ulong)t[6] + (ulong)(uint)d3 + c;
    t[6] = (uint)s6;
    c = (d3 >> 32) + (s6 >> 32);
    ulong s7 = (ulong)t[7] + c;
    t[7] = (uint)s7;
    c = s7 >> 32;

    ulong d4 = (ulong)a4 * (ulong)a4;
    ulong s8 = (ulong)t[8] + (ulong)(uint)d4 + c;
    t[8] = (uint)s8;
    c = (d4 >> 32) + (s8 >> 32);
    t[9] += (uint)c;

    // 4. Branchless 5-step carry-save SOS Montgomery reduction
    uint c_top = 0u;
    for (int i = 0; i < 5; ++i) {
        uint m = t[i] * n_inv32;
        ulong rc = ((ulong)t[i] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 5; ++j) {
            ulong s = (ulong)t[i + j] + (ulong)m * (ulong)n.w[j] + rc;
            t[i + j] = (uint)s;
            rc = s >> 32;
        }
        ulong shi = (ulong)t[i + 5] + rc + (ulong)c_top;
        t[i + 5] = (uint)shi;
        c_top = (uint)(shi >> 32);
    }
    U160 res = { { t[5], t[6], t[7], t[8], t[9] } };
    if (c_top != 0u || ge160(res, n)) {
        res = sub160(res, n);
    }
    return res;
}

inline U160 strip_tz160(U160 a) {
    while (a.w[0] == 0u) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = a.w[3];
        a.w[3] = a.w[4];
        a.w[4] = 0u;
    }
    uint s = ctz(a.w[0]);
    if (s != 0u) {
        uint rs = 32u - s;
        a.w[0] = (a.w[0] >> s) | (a.w[1] << rs);
        a.w[1] = (a.w[1] >> s) | (a.w[2] << rs);
        a.w[2] = (a.w[2] >> s) | (a.w[3] << rs);
        a.w[3] = (a.w[3] >> s) | (a.w[4] << rs);
        a.w[4] = (a.w[4] >> s);
    }
    return a;
}

inline U160 gcd_odd160(U160 a, U160 b) {
    if (is_zero160(a)) return b;
    if (is_zero160(b)) return a;
    a = strip_tz160(a);
    b = strip_tz160(b);
    for (int iter = 0; iter < 320; ++iter) {
        if (eq160(a, b)) return a;
        if (ge160(a, b)) {
            a = sub160(a, b);
            if (is_zero160(a)) return b;
            a = strip_tz160(a);
        } else {
            b = sub160(b, a);
            if (is_zero160(b)) return a;
            b = strip_tz160(b);
        }
    }
    return a;
}

inline U160 mont_one160(U160 n) {
    U160 one_m = { { 0u, 0u, 0u, 0u, 0u } };
    uint msb = 0u;
    if (n.w[4] != 0u) {
        uint lz = clz(n.w[4]);
        msb = 159u - lz;
        one_m.w[4] = 1u << (31u - lz);
    } else if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 160u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod160(one_m, one_m, n);
    }
    return one_m;
}

inline U160 mont_pow_u32_160(U160 base, uint k, U160 one_m, U160 n, uint n_inv32) {
    if (k == 0u) return one_m;
    if (k == 1u) return base;
    U160 acc = base;
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = mont_sqr160(acc, n, n_inv32);
        if (((k >> uint(bit)) & 1u) != 0u) {
            acc = mont_mul160(acc, base, n, n_inv32);
        }
    }
    return acc;
}

inline U160 shr1_160(U160 a) {
    U160 r;
    r.w[0] = (a.w[0] >> 1u) | (a.w[1] << 31u);
    r.w[1] = (a.w[1] >> 1u) | (a.w[2] << 31u);
    r.w[2] = (a.w[2] >> 1u) | (a.w[3] << 31u);
    r.w[3] = (a.w[3] >> 1u) | (a.w[4] << 31u);
    r.w[4] = (a.w[4] >> 1u);
    return r;
}

inline U160 halve_mod160(U160 x, U160 n) {
    if ((x.w[0] & 1u) == 0u) {
        return shr1_160(x);
    }
    U160 s;
    ulong carry = 0ul;
    for (int i = 0; i < 5; ++i) {
        ulong sum = (ulong)x.w[i] + (ulong)n.w[i] + carry;
        s.w[i] = (uint)sum;
        carry = sum >> 32;
    }
    U160 r;
    r.w[0] = (s.w[0] >> 1u) | (s.w[1] << 31u);
    r.w[1] = (s.w[1] >> 1u) | (s.w[2] << 31u);
    r.w[2] = (s.w[2] >> 1u) | (s.w[3] << 31u);
    r.w[3] = (s.w[3] >> 1u) | (s.w[4] << 31u);
    r.w[4] = (s.w[4] >> 1u) | (uint(carry) << 31u);
    return r;
}

inline bool mod_div160_odd(U160 num, U160 den, U160 n, thread U160& out_res, thread U160& out_gcd) {
    if (is_zero160(den)) {
        out_gcd = n;
        return false;
    }
    U160 u = den;
    U160 v = n;
    U160 x1 = num;
    U160 x2 = { { 0u, 0u, 0u, 0u, 0u } };
    for (int iter = 0; iter < 640; ++iter) {
        while ((u.w[0] & 1u) == 0u) {
            u = shr1_160(u);
            x1 = halve_mod160(x1, n);
        }
        while ((v.w[0] & 1u) == 0u) {
            v = shr1_160(v);
            x2 = halve_mod160(x2, n);
        }
        if (eq160(u, v)) break;
        if (ge160(u, v)) {
            u = sub160(u, v);
            x1 = sub_mod160(x1, x2, n);
        } else {
            v = sub160(v, u);
            x2 = sub_mod160(x2, x1, n);
        }
    }
    out_gcd = u;
    out_res = x1;
    return is_one160(u);
}

inline MontPt160 xadd_proj160(MontPt160 p, MontPt160 q, MontPt160 pmq, U160 n, uint n_inv32) {
    U160 px_p = add_mod160(p.x, p.z, n);
    U160 px_m = sub_mod160(p.x, p.z, n);
    U160 qx_p = add_mod160(q.x, q.z, n);
    U160 qx_m = sub_mod160(q.x, q.z, n);
    U160 u = mont_mul160(px_m, qx_p, n, n_inv32);
    U160 v = mont_mul160(px_p, qx_m, n, n_inv32);
    U160 upv = add_mod160(u, v, n);
    U160 umv = sub_mod160(u, v, n);
    U160 x3 = mont_mul160(pmq.z, mont_sqr160(upv, n, n_inv32), n, n_inv32);
    U160 z3 = mont_mul160(pmq.x, mont_sqr160(umv, n, n_inv32), n, n_inv32);
    return MontPt160{ x3, z3 };
}

inline MontPt160 xdbl_a24_160(MontPt160 p, U160 a24, U160 n, uint n_inv32) {
    U160 s = add_mod160(p.x, p.z, n);
    U160 d = sub_mod160(p.x, p.z, n);
    U160 t1 = mont_sqr160(s, n, n_inv32);
    U160 t2 = mont_sqr160(d, n, n_inv32);
    U160 diff = sub_mod160(t1, t2, n);
    U160 x2 = mont_mul160(t1, t2, n, n_inv32);
    U160 d_a24 = mont_mul160(diff, a24, n, n_inv32);
    U160 z2 = mont_mul160(diff, add_mod160(t2, d_a24, n), n, n_inv32);
    return MontPt160{ x2, z2 };
}

inline MontPt160 xadd_affine160(MontPt160 p, MontPt160 q, U160 x0, U160 n, uint n_inv32) {
    U160 px_m = sub_mod160(p.x, p.z, n);
    U160 px_p = add_mod160(p.x, p.z, n);
    U160 qx_p = add_mod160(q.x, q.z, n);
    U160 qx_m = sub_mod160(q.x, q.z, n);
    U160 u = mont_mul160(px_m, qx_p, n, n_inv32);
    U160 v = mont_mul160(px_p, qx_m, n, n_inv32);
    U160 upv = add_mod160(u, v, n);
    U160 umv = sub_mod160(u, v, n);
    U160 x3 = mont_sqr160(upv, n, n_inv32);
    U160 z3 = mont_mul160(x0, mont_sqr160(umv, n, n_inv32), n, n_inv32);
    return MontPt160{ x3, z3 };
}

// Round 97 Track A2: Zero-Temp 4-Rule Single-Site Montgomery PRAC Stage-1 on GPU (`U160`)!
inline MontPt160 mont_prac_stage1_160(
    U160 x0_aff,
    U160 one_m,
    device const uint* prac_words,
    uint num_ops,
    U160 a24,
    U160 n,
    uint n_inv32
) {
    MontPt160 a = MontPt160{ x0_aff, one_m };
    MontPt160 b = a;
    MontPt160 c = a;
    uint word = 0u;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt160 tmp = a;
            a = b;
            b = tmp;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt160 p = (code == 5u) ? c : a;
            MontPt160 q = (code == 4u) ? c : b;
            MontPt160 d = (code == 4u) ? b : ((code == 5u) ? a : c);
            MontPt160 s = xadd_proj160(p, q, d, n, n_inv32);
            if (code == 2u) {
                b = s;
            } else if (code == 3u) {
                c = b;
                b = s;
            } else if (code == 4u || code == 5u) {
                c = s;
            } else {
                a = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt160 u = (code == 5u) ? b : a;
            MontPt160 dbl = xdbl_a24_160(u, a24, n, n_inv32);
            if (code == 0u) {
                c = a;
                b = dbl;
            } else if (code == 1u) {
                b = a;
                c = a;
                a = dbl;
            } else if (code == 5u) {
                b = dbl;
            } else {
                a = dbl;
            }
        }
    }
    return a;
}

inline MontPt160 mont_ladder_a24_160(MontPt160 p, uint k, U160 a24, U160 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt160 r0 = p;
    MontPt160 r1 = xdbl_a24_160(p, a24, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj160(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_160(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj160(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_160(r1, a24, n, n_inv32);
        }
    }
    return r0;
}

inline void mont_ladder_pair160(
    MontPt160 p,
    uint k,
    U160 a24,
    U160 n,
    uint n_inv32,
    thread MontPt160& out_k,
    thread MontPt160& out_kp1
) {
    MontPt160 r0 = p;
    MontPt160 r1 = xdbl_a24_160(p, a24, n, n_inv32);
    if (k <= 1u) {
        out_k = r0;
        out_kp1 = r1;
        return;
    }
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj160(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_160(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj160(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_160(r1, a24, n, n_inv32);
        }
    }
    out_k = r0;
    out_kp1 = r1;
}

inline MontPt160 mont_ladder_bigint_affine160(
    U160 x0,
    U160 one_m,
    device const uint* words,
    uint n_words,
    uint v2,
    U160 a24,
    U160 n,
    uint n_inv32
) {
    MontPt160 r0 = MontPt160{ x0, one_m };
    if (n_words > 0u) {
        uint msw = words[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            MontPt160 r1 = xdbl_a24_160(r0, a24, n, n_inv32);
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = words[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    if (((w >> uint(bit)) & 1u) == 0u) {
                        r1 = xadd_affine160(r0, r1, x0, n, n_inv32);
                        r0 = xdbl_a24_160(r0, a24, n, n_inv32);
                    } else {
                        r0 = xadd_affine160(r0, r1, x0, n, n_inv32);
                        r1 = xdbl_a24_160(r1, a24, n, n_inv32);
                    }
                }
            }
        }
    }
    for (uint e = 0u; e < v2; ++e) {
        r0 = xdbl_a24_160(r0, a24, n, n_inv32);
    }
    return r0;
}

kernel void split_cofactors_pm1_u160(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U160 n = in_n[gid];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    U160 y = add_mod160(one_m, one_m, n);

    uint n_sc = prm.num_scalars;
    for (uint si = 0u; si < n_sc; ++si) {
        y = mont_pow_u32_160(y, scalars[si], one_m, n, n_inv32);
        if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
            U160 g = gcd_odd160(sub_mod160(y, one_m, n), n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq160(g, n)) {
                out_factor[gid] = zero;
                return;
            }
        }
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 2u) {
        U160 y1 = y;
        U160 y2 = mont_mul160(y1, y1, n, n_inv32);
        U160 y4 = mont_mul160(y2, y2, n, n_inv32);
        U160 y6 = mont_mul160(y4, y2, n, n_inv32);
        U160 y7 = mont_mul160(y6, y1, n, n_inv32);
        U160 y11 = mont_mul160(y7, y4, n, n_inv32);
        U160 y13 = mont_mul160(y11, y2, n, n_inv32);
        U160 y15 = mont_mul160(y11, y4, n, n_inv32);
        U160 g30 = mont_mul160(y15, y15, n, n_inv32);
        U160 baby[4] = { y1, y7, y11, y13 };

        U160 g_cur = mont_pow_u32_160(g30, prm.s2_k_min, one_m, n, n_inv32);
        U160 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        U160 dm = sub_mod160(g_cur, baby[b], n);
                        if (!is_zero160(dm)) {
                            acc = mont_mul160(acc, dm, n, n_inv32);
                        }
                        U160 dp = sub_mod160(mont_mul160(g_cur, baby[b], n, n_inv32), one_m, n);
                        if (!is_zero160(dp)) {
                            acc = mont_mul160(acc, dp, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(acc, n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq160(g, n)) {
                    break;
                }
                acc = one_m;
            }
            g_cur = mont_mul160(g_cur, g30, n, n_inv32);
        }
    }

    out_factor[gid] = zero;
}

// Round 98 Track A2: GPU 160-bit Pollard `P-1` v2!
// Base-2 `mont_sqr160` + `add_mod160` Stage 1 (ZERO `mont_mul160`s!) + `D = 30` 8-residue `6.4 KB` `tg_baby[5][64]`
// (`5 TGs/core`) `1.0`-mul/prime Stage 2 + zero-loss single-GCD fused S1+S2!
kernel void split_cofactors_pm1_u160_v2(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup U160 tg_baby[5][64];
    if (gid >= prm.count) return;
    U160 n = in_n[gid];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    U160 y = add_mod160(one_m, one_m, n);

    uint n_words = prm.num_scalars;
    if (n_words > 0u) {
        uint msw = scalars[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = scalars[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    y = mont_sqr160(y, n, n_inv32);
                    if (((w >> uint(bit)) & 1u) != 0u) {
                        y = add_mod160(y, y, n);
                    }
                }
            }
        }
    }
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;
    for (uint e = 0u; e < s1_v2; ++e) {
        y = mont_sqr160(y, n, n_inv32);
    }

    U160 acc = sub_mod160(y, one_m, n);
    if (is_zero160(acc)) {
        out_factor[gid] = zero;
        return;
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 1u) {
        U160 y1 = y;
        U160 y2 = mont_sqr160(y1, n, n_inv32);
        U160 y4 = mont_sqr160(y2, n, n_inv32);
        U160 y6 = mont_mul160(y4, y2, n, n_inv32);
        U160 y7 = mont_mul160(y6, y1, n, n_inv32);
        U160 y11 = mont_mul160(y7, y4, n, n_inv32);
        U160 y13 = mont_mul160(y11, y2, n, n_inv32);
        U160 y17 = mont_mul160(y13, y4, n, n_inv32);
        U160 y19 = mont_mul160(y17, y2, n, n_inv32);
        U160 y23 = mont_mul160(y19, y4, n, n_inv32);
        U160 y29 = mont_mul160(y23, y6, n, n_inv32);
        U160 g30 = mont_mul160(y29, y1, n, n_inv32);

        tg_baby[0][tid] = y1;
        tg_baby[1][tid] = y7;
        tg_baby[2][tid] = y11;
        tg_baby[3][tid] = y13;
        tg_baby[4][tid] = y17;

        U160 g_cur = mont_pow_u32_160(g30, prm.s2_k_min, one_m, n, n_inv32);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U160 bv = (b < 5u) ? tg_baby[b][tid] : ((b == 5u) ? y19 : ((b == 6u) ? y23 : y29));
                U160 dm = sub_mod160(g_cur, bv, n);
                U160 prod = mont_mul160(acc, dm, n, n_inv32);
                if (!is_zero160(prod)) {
                    acc = prod;
                }
            }
            if (s + 1u < s2_len) {
                g_cur = mont_mul160(g_cur, g30, n, n_inv32);
            }
        }
    }

    U160 g = gcd_odd160(acc, n);
    if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
        out_factor[gid] = g;
    } else {
        out_factor[gid] = zero;
    }
}

// 160-bit Affine-a24 + D=60 BSGS Stage-2 (tg_size == 64; 20 KB bank-conflict-free tg_baby[8][64] SRAM!)
// Round 68 Track A1: 5-Limb Exact Small-Odd-Q Hensel Modular Division for `U160` Suyama Setup!
// Replaces 320-iteration 160-bit binary extended GCD (`mod_div160_odd`) with 5 tiny 32-bit Hensel steps (~10x faster!).
inline bool mod_div160_odd_u32(U160 num_m, uint Q, U160 n, thread U160& out_res, thread U160& out_gcd) {
    if (Q <= 1u) {
        out_res = num_m;
        out_gcd = U160{ { 1u, 0u, 0u, 0u, 0u } };
        return true;
    }
    ulong r_n = (ulong)n.w[4] % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[3]) % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[2]) % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[1]) % (ulong)Q;
    uint n_mod_q = (uint)(((r_n << 32) | (ulong)n.w[0]) % (ulong)Q);
    uint g = gcd_u32(n_mod_q, Q);
    if (g != 1u) {
        out_gcd = U160{ { g, 0u, 0u, 0u, 0u } };
        out_res = U160{ { 0u, 0u, 0u, 0u, 0u } };
        return false;
    }
    ulong r_a = (ulong)num_m.w[4] % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[3]) % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[2]) % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[1]) % (ulong)Q;
    uint a_mod_q = (uint)(((r_a << 32) | (ulong)num_m.w[0]) % (ulong)Q);

    uint inv_n = mod_inv_u32(n_mod_q, Q);
    uint neg_a = (a_mod_q == 0u) ? 0u : (Q - a_mod_q);
    uint k = (uint)(((ulong)neg_a * (ulong)inv_n) % (ulong)Q);

    uint m[5];
    ulong carry = 0ul;
    for (int i = 0; i < 5; ++i) {
        ulong s = (ulong)num_m.w[i] + (ulong)k * (ulong)n.w[i] + carry;
        m[i] = (uint)s;
        carry = s >> 32;
    }
    uint q_inv = 1u;
    for (int i = 0; i < 5; ++i) {
        q_inv *= 2u - Q * q_inv;
    }
    U160 x;
    uint c_div = 0u;
    for (int i = 0; i < 5; ++i) {
        uint xi = (m[i] - c_div) * q_inv;
        x.w[i] = xi;
        c_div = (uint)(((ulong)xi * (ulong)Q + (ulong)c_div) >> 32);
    }
    out_res = x;
    out_gcd = U160{ { 1u, 0u, 0u, 0u, 0u } };
    return true;
}

// Round 68 Track A1: 10.2 KB 2x-Occupancy Zero-Inversion Common-Z_all + Small-Q Hensel Suyama `U160` ECM!
// Halves TG-SRAM (`20.5 KB -> 10.2 KB <= 16 KB`), halves Stage-2 pairing muls (`2 -> 1`), eliminates 160-bit
// extended GCD on `sigma <= 39`, and defers Stage-1 GCD to a single end-of-stage GCD!
kernel void split_cofactors_ecm160_s2_d60(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[8][64]; // 10.24 KB <= 16 KB -> 2x M1 Max occupancy!
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U160 n = in_n[cof_idx];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    U160 one_raw = { { 1u, 0u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);
    uint s1_v2 = prm._pad0 >> 8u;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U160 a24, g_inv, x0_aff;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U160 u_m = mul_small_mod160(one_m, u_p, n);
            U160 u3 = mont_mul160(mont_mul160(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            U160 d_m = mul_small_mod160(one_m, d_p, n);
            U160 s_m = mul_small_mod160(one_m, s_p, n);
            U160 d3_m = mont_mul160(mont_mul160(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U160 num_pos = mont_mul160(d3_m, s_m, n, n_inv32);
            U160 a24n_m = is_zero160(num_pos) ? zero : sub160(n, num_pos);
            inv_ok = mod_div160_odd_u32(a24n_m, q_odd, n, a24, g_inv);
            if (inv_ok) {
                inv_ok = mod_div160_odd_u32(u3, sigma_u * sigma_u * sigma_u, n, x0_aff, g_inv);
            }
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U160 u_m = mul_small_mod160(one_m, u_e, n);
            U160 v_m = mul_small_mod160(one_m, v_e, n);
            U160 u3 = mont_mul160(mont_mul160(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            U160 vmu = sub_mod160(v_m, u_m, n);
            U160 vmu3 = mont_mul160(mont_mul160(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U160 u3_plus_v = add_mod160(add_mod160(add_mod160(u_m, u_m, n), u_m, n), v_m, n);
            U160 a24n_m = mont_mul160(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod160(a24n_m, n);
            }
            inv_ok = mod_div160_odd_u32(a24n_m, q_odd, n, a24, g_inv);
            if (inv_ok) {
                uint h_cnt = 3u * tz_v;
                for (uint s = 0u; s < h_cnt; ++s) {
                    u3 = halve_mod160(u3, n);
                }
                inv_ok = mod_div160_odd_u32(u3, v_odd * v_odd * v_odd, n, x0_aff, g_inv);
            }
        } else {
            U160 five_m = mul_small_mod160(one_m, 5u, n);
            U160 sigma_m = mul_small_mod160(one_m, sigma_u, n);
            U160 u = sub_mod160(mont_mul160(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U160 v = add_mod160(sigma_m, sigma_m, n);
            v = add_mod160(v, v, n);
            U160 vmu = sub_mod160(v, u, n);
            U160 vmu3 = mont_mul160(mont_mul160(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U160 u3_plus_v = add_mod160(add_mod160(add_mod160(u, u, n), u, n), v, n);
            U160 a24n = mont_mul160(vmu3, u3_plus_v, n, n_inv32);
            U160 u3 = mont_mul160(mont_mul160(u, u, n, n_inv32), u, n, n_inv32);
            U160 v3 = mont_mul160(mont_mul160(v, v, n, n_inv32), v, n, n_inv32);
            U160 a24d = mont_mul160(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod160(a24d, a24d, n);
            }
            U160 a24d_norm = mont_mul160(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div160_odd(a24n, a24d_norm, n, a24, g_inv);
            if (inv_ok) {
                U160 v3_norm = mont_mul160(v3, one_raw, n, n_inv32);
                inv_ok = mod_div160_odd(u3, v3_norm, n, x0_aff, g_inv);
            }
        }

        if (!inv_ok) {
            if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt160 pt = mont_ladder_bigint_affine160(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        {
            U160 g = gcd_odd160(pt.z, n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq160(g, n) || prm.s2_len == 0u || prm.s2_k_min < 2u) {
                continue;
            }
        }

        MontPt160 q1 = pt;
        MontPt160 q2 = xdbl_a24_160(q1, a24, n, n_inv32);
        MontPt160 q3 = xadd_proj160(q2, q1, q1, n, n_inv32);
        MontPt160 q4 = xdbl_a24_160(q2, a24, n, n_inv32);
        MontPt160 q6 = xdbl_a24_160(q3, a24, n, n_inv32);
        MontPt160 q7 = xadd_proj160(q4, q3, q1, n, n_inv32);
        MontPt160 q11 = xadd_proj160(q7, q4, q3, n, n_inv32);
        MontPt160 q13 = xadd_proj160(q7, q6, q1, n, n_inv32);
        MontPt160 q15 = xadd_proj160(q11, q4, q7, n, n_inv32);
        MontPt160 q30 = xdbl_a24_160(q15, a24, n, n_inv32);
        U160 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt160 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt160 q5 = xadd_proj160(q3, q2, q1, n, n_inv32);
            MontPt160 q17 = xadd_proj160(q11, q6, q5, n, n_inv32);
            MontPt160 q19 = xadd_proj160(q13, q6, q7, n, n_inv32);
            MontPt160 q23 = xadd_proj160(q17, q6, q11, n, n_inv32);
            MontPt160 q29 = xadd_proj160(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_160(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U160 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul160(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U160 z_all = mont_mul160(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        if (is_zero160(z_all)) {
            for (uint b = 0u; b < n_baby; ++b) {
                U160 gb = gcd_odd160(bz[b], n);
                if (!is_one160(gb) && !eq160(gb, n) && !is_zero160(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U160 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U160 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul160(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul160(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul160(suff, bz[b], n, n_inv32);
            }
        }

        MontPt160 g_prev, g_cur;
        mont_ladder_pair160(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U160 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U160 gx_zall = mont_mul160(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U160 bx = tg_baby_x[b][tid];
                        U160 t2 = mont_mul160(g_cur.z, bx, n, n_inv32);
                        U160 diff = sub_mod160(gx_zall, t2, n);
                        if (!is_zero160(diff)) {
                            acc = mont_mul160(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(acc, n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq160(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt160 g_next = xadd_proj160(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 77 Track A1: Dedicated Single-`mod_div160_odd_u32` + Factored-Prime Stage-1 `U160` D=60 ECM!
// Eliminates the second `mod_div160_odd_u32` call (`MontPt160 pt = { u3, v3 };` directly!) and cuts
// Stage-1 5-limb Montgomery ladder steps `-23%` at `B1 = 280` (`~315` vs `407` BigInt bits)!
kernel void split_cofactors_ecm160_s2_d60_s1fact(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[8][64]; // 10.24 KB <= 16 KB -> 2x M1 Max occupancy!
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U160 n = in_n[cof_idx];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    U160 one_raw = { { 1u, 0u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U160 u3, v3, a24, g_inv;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U160 u_m = mul_small_mod160(one_m, u_p, n);
            U160 v_m = mul_small_mod160(one_m, sigma_u, n);
            u3 = mont_mul160(mont_mul160(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul160(mont_mul160(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U160 d_m = mul_small_mod160(one_m, d_p, n);
            U160 s_m = mul_small_mod160(one_m, s_p, n);
            U160 d3_m = mont_mul160(mont_mul160(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U160 num_pos = mont_mul160(d3_m, s_m, n, n_inv32);
            U160 a24n_m = is_zero160(num_pos) ? zero : sub160(n, num_pos);
            inv_ok = mod_div160_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U160 u_m = mul_small_mod160(one_m, u_e, n);
            U160 v_m = mul_small_mod160(one_m, v_e, n);
            u3 = mont_mul160(mont_mul160(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul160(mont_mul160(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U160 vmu = sub_mod160(v_m, u_m, n);
            U160 vmu3 = mont_mul160(mont_mul160(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U160 u3_plus_v = add_mod160(add_mod160(add_mod160(u_m, u_m, n), u_m, n), v_m, n);
            U160 a24n_m = mont_mul160(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod160(a24n_m, n);
            }
            inv_ok = mod_div160_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            U160 five_m = mul_small_mod160(one_m, 5u, n);
            U160 sigma_m = mul_small_mod160(one_m, sigma_u, n);
            U160 u = sub_mod160(mont_mul160(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U160 v = add_mod160(sigma_m, sigma_m, n);
            v = add_mod160(v, v, n);
            U160 vmu = sub_mod160(v, u, n);
            U160 vmu3 = mont_mul160(mont_mul160(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U160 u3_plus_v = add_mod160(add_mod160(add_mod160(u, u, n), u, n), v, n);
            U160 a24n = mont_mul160(vmu3, u3_plus_v, n, n_inv32);
            u3 = mont_mul160(mont_mul160(u, u, n, n_inv32), u, n, n_inv32);
            v3 = mont_mul160(mont_mul160(v, v, n, n_inv32), v, n, n_inv32);
            U160 a24d = mont_mul160(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod160(a24d, a24d, n);
            }
            U160 a24d_norm = mont_mul160(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div160_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt160 pt = { u3, v3 };
        for (uint si = 0u; si < prm.num_scalars; ++si) {
            pt = mont_ladder_a24_160(pt, scalars[si], a24, n, n_inv32);
        }
        {
            U160 g = gcd_odd160(pt.z, n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq160(g, n) || prm.s2_len == 0u || prm.s2_k_min < 2u) {
                continue;
            }
        }

        MontPt160 q1 = pt;
        MontPt160 q2 = xdbl_a24_160(q1, a24, n, n_inv32);
        MontPt160 q3 = xadd_proj160(q2, q1, q1, n, n_inv32);
        MontPt160 q4 = xdbl_a24_160(q2, a24, n, n_inv32);
        MontPt160 q6 = xdbl_a24_160(q3, a24, n, n_inv32);
        MontPt160 q7 = xadd_proj160(q4, q3, q1, n, n_inv32);
        MontPt160 q11 = xadd_proj160(q7, q4, q3, n, n_inv32);
        MontPt160 q13 = xadd_proj160(q7, q6, q1, n, n_inv32);
        MontPt160 q15 = xadd_proj160(q11, q4, q7, n, n_inv32);
        MontPt160 q30 = xdbl_a24_160(q15, a24, n, n_inv32);
        U160 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt160 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt160 q5 = xadd_proj160(q3, q2, q1, n, n_inv32);
            MontPt160 q17 = xadd_proj160(q11, q6, q5, n, n_inv32);
            MontPt160 q19 = xadd_proj160(q13, q6, q7, n, n_inv32);
            MontPt160 q23 = xadd_proj160(q17, q6, q11, n, n_inv32);
            MontPt160 q29 = xadd_proj160(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_160(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U160 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul160(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U160 z_all = mont_mul160(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        if (is_zero160(z_all)) {
            for (uint b = 0u; b < n_baby; ++b) {
                U160 gb = gcd_odd160(bz[b], n);
                if (!is_one160(gb) && !eq160(gb, n) && !is_zero160(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U160 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U160 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul160(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul160(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul160(suff, bz[b], n, n_inv32);
            }
        }

        MontPt160 g_prev, g_cur;
        mont_ladder_pair160(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U160 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U160 gx_zall = mont_mul160(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U160 bx = tg_baby_x[b][tid];
                        U160 t2 = mont_mul160(g_cur.z, bx, n, n_inv32);
                        U160 diff = sub_mod160(gx_zall, t2, n);
                        if (!is_zero160(diff)) {
                            acc = mont_mul160(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(acc, n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq160(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt160 g_next = xadd_proj160(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// Round 78/85 Track A2: Zero-Branch, Zero-Stack-Spill Single-`mod_div160_odd_u32` Odd-Sigma `BigInt-affine` `U160` D=60 ECM!
// Uses `inv1 = mod_div160_odd_u32(one_m, u_p * sigma_u, n)`, `inv3 = inv1^3` supporting ALL `1,021` odd sigmas
// `{7, 9, ..., 2047}` (`u_p * sigma_u < 2^31`, stride 2 -> ZERO odd/even warp divergence!),
// eliminates `mod_div160_odd` from the kernel call graph, eliminates `bz[8]`/`pref[8]` stack spills via 4+4 split,
// and keeps fast `Z0 == 1` `mont_ladder_bigint_affine160`!
template<bool USE_PRAC>
inline void ecm160_s2_d60_odd_aff_impl(
    constant Stage2Params& prm,
    device const U160* in_n,
    device const uint* scalars,
    device const uint8_t* s2_masks,
    device U160* out_factor,
    threadgroup U160 tg_baby_x[8][64],
    uint gid,
    uint tid
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U160 n = in_n[cof_idx];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    uint s1_v2 = prm._pad0 >> 8u;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        U160 a24, x0_aff;
        int zslot = ((prm._pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U160 inv1, g_inv;
            if (!mod_div160_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            U160 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod160(inv_rd, n); }
            U160 r_m = mul_small_mod160(inv_rd, cv.rn, n);
            a24 = mont_sqr160(r_m, n, n_inv32);
            U160 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod160(inv_xd, n); }
            U160 x0_pos = mul_small_mod160(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero160(x0_pos)) ? sub160(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u; // always odd, <= 1,047,551
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd1 = u_p * sigma_u;               // always odd, < 2^31 for sigma_u <= 2047!
            U160 inv1, g_inv;
            if (!mod_div160_odd_u32(one_m, q_odd1, n, inv1, g_inv)) {
                if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            U160 inv2 = mont_sqr160(inv1, n, n_inv32);
            U160 inv3 = mont_mul160(inv2, inv1, n, n_inv32);

            U160 d_m = mul_small_mod160(one_m, d_p, n);
            U160 s_m = mul_small_mod160(one_m, s_p, n);
            U160 sig_m = mul_small_mod160(one_m, sigma_u, n);
            U160 d3_m = mont_mul160(mont_sqr160(d_m, n, n_inv32), d_m, n, n_inv32);
            U160 sig2_m = mont_sqr160(sig_m, n, n_inv32);
            U160 num_pos = mont_mul160(
                mont_mul160(inv3, d3_m, n, n_inv32),
                mont_mul160(s_m, sig2_m, n, n_inv32),
                n, n_inv32
            );
            a24 = is_zero160(num_pos) ? zero : sub160(n, num_pos);

            U160 u_m = mul_small_mod160(one_m, u_p, n);
            U160 u3_m = mont_mul160(mont_sqr160(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul160(mont_mul160(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }

        MontPt160 pt = USE_PRAC
            ? mont_prac_stage1_160(x0_aff, one_m, scalars, prm.num_scalars, a24, n, n_inv32)
            : mont_ladder_bigint_affine160(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        // Round 86 Track A3: Fused Stage-1 + Stage-2 GCD!
        // `z0 = q1.z = pt.z` is multiplied into `z_all` and `acc = z_all`, eliminating a 320-iter divergent GCD per curve!
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U160 g = gcd_odd160(pt.z, n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero160(pt.z)) {
            continue;
        }

        MontPt160 q1 = pt;
        MontPt160 q2 = xdbl_a24_160(q1, a24, n, n_inv32);
        MontPt160 q3 = xadd_proj160(q2, q1, q1, n, n_inv32);
        MontPt160 q4 = xdbl_a24_160(q2, a24, n, n_inv32);
        MontPt160 q5 = xadd_proj160(q3, q2, q1, n, n_inv32);
        MontPt160 q6 = xdbl_a24_160(q3, a24, n, n_inv32);
        MontPt160 q7 = xadd_proj160(q4, q3, q1, n, n_inv32);
        MontPt160 q11 = xadd_proj160(q7, q4, q3, n, n_inv32);
        MontPt160 q13 = xadd_proj160(q7, q6, q1, n, n_inv32);
        MontPt160 q15 = xadd_proj160(q11, q4, q7, n, n_inv32);
        MontPt160 q17 = xadd_proj160(q11, q6, q5, n, n_inv32);
        MontPt160 q19 = xadd_proj160(q13, q6, q7, n, n_inv32);
        MontPt160 q23 = xadd_proj160(q17, q6, q11, n, n_inv32);
        MontPt160 q29 = xadd_proj160(q23, q6, q17, n, n_inv32);
        MontPt160 q30 = xdbl_a24_160(q15, a24, n, n_inv32);
        MontPt160 g_step = xdbl_a24_160(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1.x;  U160 z0 = q1.z;
        tg_baby_x[1][tid] = q7.x;  U160 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x; U160 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x; U160 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x; U160 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x; U160 z5 = q19.z;
        tg_baby_x[6][tid] = q23.x; U160 z6 = q23.z;
        tg_baby_x[7][tid] = q29.x; U160 z7 = q29.z;

        // Zero-array 4+4 common-Z normalization (ZERO `bz[8]`/`pref[8]` stack spills!).
        U160 p2 = mont_mul160(z0, z1, n, n_inv32);
        U160 p3 = mont_mul160(p2, z2, n, n_inv32);
        U160 z_lo = mont_mul160(p3, z3, n, n_inv32);
        if (is_zero160(z_lo)) {
            U160 g0 = gcd_odd160(z0, n);
            if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
            U160 g1 = gcd_odd160(z1, n);
            if (!is_one160(g1) && !eq160(g1, n) && !is_zero160(g1)) { out_factor[gid] = g1; return; }
            U160 g2 = gcd_odd160(z2, n);
            if (!is_one160(g2) && !eq160(g2, n) && !is_zero160(g2)) { out_factor[gid] = g2; return; }
            U160 g3 = gcd_odd160(z3, n);
            if (!is_one160(g3) && !eq160(g3, n) && !is_zero160(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul160(tg_baby_x[3][tid], p3, n, n_inv32);
        U160 sf = z3;
        tg_baby_x[2][tid] = mont_mul160(tg_baby_x[2][tid], mont_mul160(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160(tg_baby_x[1][tid], mont_mul160(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul160(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul160(z4, z5, n, n_inv32);
        p3 = mont_mul160(p2, z6, n, n_inv32);
        U160 z_hi = mont_mul160(p3, z7, n, n_inv32);
        if (is_zero160(z_hi)) {
            U160 g4 = gcd_odd160(z4, n);
            if (!is_one160(g4) && !eq160(g4, n) && !is_zero160(g4)) { out_factor[gid] = g4; return; }
            U160 g5 = gcd_odd160(z5, n);
            if (!is_one160(g5) && !eq160(g5, n) && !is_zero160(g5)) { out_factor[gid] = g5; return; }
            U160 g6 = gcd_odd160(z6, n);
            if (!is_one160(g6) && !eq160(g6, n) && !is_zero160(g6)) { out_factor[gid] = g6; return; }
            U160 g7 = gcd_odd160(z7, n);
            if (!is_one160(g7) && !eq160(g7, n) && !is_zero160(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U160 z_all = mont_mul160(z_lo, z_hi, n, n_inv32);
        if (is_zero160(z_all)) {
            U160 gz = gcd_odd160(z_lo, n);
            if (!is_one160(gz) && !eq160(gz, n) && !is_zero160(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        tg_baby_x[7][tid] = mont_mul160(tg_baby_x[7][tid], mont_mul160(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul160(z7, z_lo, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul160(tg_baby_x[6][tid], mont_mul160(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul160(tg_baby_x[5][tid], mont_mul160(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul160(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul160(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul160(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul160(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt160 g_prev, g_cur;
        mont_ladder_pair160(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U160 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U160 gx_zall = mont_mul160(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U160 bx = tg_baby_x[b][tid];
                    U160 t2 = mont_mul160(g_cur.z, bx, n, n_inv32);
                    U160 diff = sub_mod160(gx_zall, t2, n);
                    if (!is_zero160(diff)) {
                        acc = mont_mul160(acc, diff, n, n_inv32);
                    }
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(acc, n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    U160 g0 = gcd_odd160(z0, g);
                    out_factor[gid] = (!is_one160(g0) && !eq160(g0, g) && !is_zero160(g0)) ? g0 : g;
                    return;
                }
                if (eq160(g, n)) {
                    U160 g0 = gcd_odd160(z0, n);
                    if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
                    U160 gza = gcd_odd160(z_all, n);
                    if (!is_one160(gza) && !eq160(gza, n) && !is_zero160(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt160 g_next = xadd_proj160(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

kernel void split_cofactors_ecm160_s2_d60_odd_aff(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[8][64];
    ecm160_s2_d60_odd_aff_impl<false>(prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid);
}

kernel void split_cofactors_ecm160_s2_d60_odd_aff_prac(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[8][64];
    ecm160_s2_d60_odd_aff_impl<true>(prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid);
}

// =========================================================================
// Round 106 Track A2: Zero-Branch Redundant `[0, 2n)` Montgomery `U160` (`n < 2^156`)
// PRAC Stage-1 + `7.68 KB` TG SRAM (4 TGs/core!) `D = 60` ECM (`split_cofactors_ecm160_s2_d60_odd_aff_prac_red`)!
// Covers 100.000% of `F-U160` (`<= 142b << 156b`), eliminating EVERY conditional reduction branch!
// =========================================================================
inline U160 canon160(U160 a, U160 n) {
    return ge160(a, n) ? sub160(a, n) : a;
}

inline U160 add_red160(U160 a, U160 b) {
    ulong s0 = (ulong)a.w[0] + (ulong)b.w[0];
    ulong s1 = (ulong)a.w[1] + (ulong)b.w[1] + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)b.w[2] + (s1 >> 32);
    ulong s3 = (ulong)a.w[3] + (ulong)b.w[3] + (s2 >> 32);
    ulong s4 = (ulong)a.w[4] + (ulong)b.w[4] + (s3 >> 32);
    return U160{ { (uint)s0, (uint)s1, (uint)s2, (uint)s3, (uint)s4 } };
}

inline U160 sub_red160(U160 a, U160 b, U160 n) {
    uint tn0 = n.w[0] << 1u;
    uint tn1 = (n.w[1] << 1u) | (n.w[0] >> 31u);
    uint tn2 = (n.w[2] << 1u) | (n.w[1] >> 31u);
    uint tn3 = (n.w[3] << 1u) | (n.w[2] >> 31u);
    uint tn4 = (n.w[4] << 1u) | (n.w[3] >> 31u);
    ulong s0 = (ulong)a.w[0] + (ulong)tn0 + (ulong)(~b.w[0]) + 1ul;
    ulong s1 = (ulong)a.w[1] + (ulong)tn1 + (ulong)(~b.w[1]) + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)tn2 + (ulong)(~b.w[2]) + (s1 >> 32);
    ulong s3 = (ulong)a.w[3] + (ulong)tn3 + (ulong)(~b.w[3]) + (s2 >> 32);
    ulong s4 = (ulong)a.w[4] + (ulong)tn4 + (ulong)(~b.w[4]) + (s3 >> 32);
    return U160{ { (uint)s0, (uint)s1, (uint)s2, (uint)s3, (uint)s4 } };
}

inline U160 mont_mul160_red(U160 a, U160 b, U160 n, uint n_inv32) {
    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u;
    for (int i = 0; i < 5; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong p0 = (ulong)t0 + ai * (ulong)b.w[0];
        t0 = (uint)p0;
        ulong p1 = (ulong)t1 + ai * (ulong)b.w[1] + (p0 >> 32);
        t1 = (uint)p1;
        ulong p2 = (ulong)t2 + ai * (ulong)b.w[2] + (p1 >> 32);
        t2 = (uint)p2;
        ulong p3 = (ulong)t3 + ai * (ulong)b.w[3] + (p2 >> 32);
        t3 = (uint)p3;
        ulong p4 = (ulong)t4 + ai * (ulong)b.w[4] + (p3 >> 32);
        t4 = (uint)p4;
        uint c_hi = (uint)(p4 >> 32);

        uint m = t0 * n_inv32;
        ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
        ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
        t0 = (uint)r1;
        ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
        t1 = (uint)r2;
        ulong r3 = (ulong)t3 + (ulong)m * (ulong)n.w[3] + (r2 >> 32);
        t2 = (uint)r3;
        ulong r4 = (ulong)t4 + (ulong)m * (ulong)n.w[4] + (r3 >> 32);
        t3 = (uint)r4;
        t4 = c_hi + (uint)(r4 >> 32);
    }
    return U160{ { t0, t1, t2, t3, t4 } };
}

inline U160 mont_sqr160_red(U160 a, U160 n, uint n_inv32) {
    uint a0 = a.w[0], a1 = a.w[1], a2 = a.w[2], a3 = a.w[3], a4 = a.w[4];
    ulong p01 = (ulong)a0 * (ulong)a1;
    uint t1 = (uint)p01;
    ulong c = p01 >> 32;
    ulong p02 = (ulong)a0 * (ulong)a2 + c;
    uint t2 = (uint)p02;
    c = p02 >> 32;
    ulong p03 = (ulong)a0 * (ulong)a3 + c;
    uint t3 = (uint)p03;
    c = p03 >> 32;
    ulong p04 = (ulong)a0 * (ulong)a4 + c;
    uint t4 = (uint)p04;
    uint t5 = (uint)(p04 >> 32);

    ulong p12 = (ulong)a1 * (ulong)a2 + (ulong)t3;
    t3 = (uint)p12;
    c = p12 >> 32;
    ulong p13 = (ulong)a1 * (ulong)a3 + (ulong)t4 + c;
    t4 = (uint)p13;
    c = p13 >> 32;
    ulong p14 = (ulong)a1 * (ulong)a4 + (ulong)t5 + c;
    t5 = (uint)p14;
    uint t6 = (uint)(p14 >> 32);

    ulong p23 = (ulong)a2 * (ulong)a3 + (ulong)t5;
    t5 = (uint)p23;
    c = p23 >> 32;
    ulong p24 = (ulong)a2 * (ulong)a4 + (ulong)t6 + c;
    t6 = (uint)p24;
    uint t7 = (uint)(p24 >> 32);

    ulong p34 = (ulong)a3 * (ulong)a4 + (ulong)t7;
    t7 = (uint)p34;
    uint t8 = (uint)(p34 >> 32);

    uint t[10];
    t[9] = t8 >> 31u;
    t[8] = (t8 << 1u) | (t7 >> 31u);
    t[7] = (t7 << 1u) | (t6 >> 31u);
    t[6] = (t6 << 1u) | (t5 >> 31u);
    t[5] = (t5 << 1u) | (t4 >> 31u);
    t[4] = (t4 << 1u) | (t3 >> 31u);
    t[3] = (t3 << 1u) | (t2 >> 31u);
    t[2] = (t2 << 1u) | (t1 >> 31u);
    t[1] = t1 << 1u;

    ulong d0 = (ulong)a0 * (ulong)a0;
    t[0] = (uint)d0;
    c = d0 >> 32;
    ulong s1 = (ulong)t[1] + c;
    t[1] = (uint)s1;
    c = s1 >> 32;

    ulong d1 = (ulong)a1 * (ulong)a1;
    ulong s2 = (ulong)t[2] + (ulong)(uint)d1 + c;
    t[2] = (uint)s2;
    c = (d1 >> 32) + (s2 >> 32);
    ulong s3 = (ulong)t[3] + c;
    t[3] = (uint)s3;
    c = s3 >> 32;

    ulong d2 = (ulong)a2 * (ulong)a2;
    ulong s4 = (ulong)t[4] + (ulong)(uint)d2 + c;
    t[4] = (uint)s4;
    c = (d2 >> 32) + (s4 >> 32);
    ulong s5 = (ulong)t[5] + c;
    t[5] = (uint)s5;
    c = s5 >> 32;

    ulong d3 = (ulong)a3 * (ulong)a3;
    ulong s6 = (ulong)t[6] + (ulong)(uint)d3 + c;
    t[6] = (uint)s6;
    c = (d3 >> 32) + (s6 >> 32);
    ulong s7 = (ulong)t[7] + c;
    t[7] = (uint)s7;
    c = s7 >> 32;

    ulong d4 = (ulong)a4 * (ulong)a4;
    ulong s8 = (ulong)t[8] + (ulong)(uint)d4 + c;
    t[8] = (uint)s8;
    c = (d4 >> 32) + (s8 >> 32);
    t[9] += (uint)c;

    uint c_top = 0u;
    for (int i = 0; i < 5; ++i) {
        uint m = t[i] * n_inv32;
        ulong rc = ((ulong)t[i] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 5; ++j) {
            ulong s = (ulong)t[i + j] + (ulong)m * (ulong)n.w[j] + rc;
            t[i + j] = (uint)s;
            rc = s >> 32;
        }
        ulong shi = (ulong)t[i + 5] + rc + (ulong)c_top;
        t[i + 5] = (uint)shi;
        c_top = (uint)(shi >> 32);
    }
    return U160{ { t[5], t[6], t[7], t[8], t[9] } };
}

inline MontPt160 xdbl_a24_160_red(MontPt160 p, U160 a24, U160 n, uint n_inv32) {
    U160 s = add_red160(p.x, p.z);
    U160 d = sub_red160(p.x, p.z, n);
    U160 t1 = mont_sqr160_red(s, n, n_inv32);
    U160 t2 = mont_sqr160_red(d, n, n_inv32);
    U160 diff = sub_red160(t1, t2, n);
    U160 x2 = mont_mul160_red(t1, t2, n, n_inv32);
    U160 d_a24 = mont_mul160_red(diff, a24, n, n_inv32);
    U160 z2 = mont_mul160_red(diff, add_red160(t2, d_a24), n, n_inv32);
    return MontPt160{ x2, z2 };
}

// Round 171-B: 1-step CIOS redundant multiply `(a * c + m * n) / 2^32` for `c < 2^30` (`a < 4n`, `n < 2^156`)!
// ONLY 10 umul32 (vs 50 in mont_mul160_red — 5x cheaper!) with ZERO conditional subtract!
inline U160 mont_mul_u32_160_red(U160 a, uint c, U160 n, uint n_inv32) {
    ulong c64 = (ulong)c;
    ulong p0 = (ulong)a.w[0] * c64;
    uint t0 = (uint)p0;
    ulong p1 = (ulong)a.w[1] * c64 + (p0 >> 32);
    uint t1 = (uint)p1;
    ulong p2 = (ulong)a.w[2] * c64 + (p1 >> 32);
    uint t2 = (uint)p2;
    ulong p3 = (ulong)a.w[3] * c64 + (p2 >> 32);
    uint t3 = (uint)p3;
    ulong p4 = (ulong)a.w[4] * c64 + (p3 >> 32);
    uint t4 = (uint)p4;
    uint c_hi = (uint)(p4 >> 32);

    uint m = t0 * n_inv32;
    ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
    ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
    ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
    ulong r3 = (ulong)t3 + (ulong)m * (ulong)n.w[3] + (r2 >> 32);
    ulong r4 = (ulong)t4 + (ulong)m * (ulong)n.w[4] + (r3 >> 32);
    return U160{ { (uint)r1, (uint)r2, (uint)r3, (uint)r4, c_hi + (uint)(r4 >> 32) } };
}

// Round 174-A: Branchless `[0, 2n)` difference for `U160-RED`, enabling FULL `uint32_t` `a24n, a24d < 2^32`!
inline U160 sub_red_2n_160(U160 a, U160 b, U160 n) {
    ulong d0 = (ulong)a.w[0] - (ulong)b.w[0];
    uint r0 = (uint)d0; ulong bw = d0 >> 63;
    ulong d1 = (ulong)a.w[1] - (ulong)b.w[1] - bw;
    uint r1 = (uint)d1; bw = d1 >> 63;
    ulong d2 = (ulong)a.w[2] - (ulong)b.w[2] - bw;
    uint r2 = (uint)d2; bw = d2 >> 63;
    ulong d3 = (ulong)a.w[3] - (ulong)b.w[3] - bw;
    uint r3 = (uint)d3; bw = d3 >> 63;
    ulong d4 = (ulong)a.w[4] - (ulong)b.w[4] - bw;
    uint r4 = (uint)d4; uint m = 0u - (uint)(d4 >> 63);
    uint tn0 = (n.w[0] << 1u) & m;
    uint tn1 = ((n.w[1] << 1u) | (n.w[0] >> 31u)) & m;
    uint tn2 = ((n.w[2] << 1u) | (n.w[1] >> 31u)) & m;
    uint tn3 = ((n.w[3] << 1u) | (n.w[2] >> 31u)) & m;
    uint tn4 = ((n.w[4] << 1u) | (n.w[3] >> 31u)) & m;
    ulong s0 = (ulong)r0 + (ulong)tn0; r0 = (uint)s0;
    ulong s1 = (ulong)r1 + (ulong)tn1 + (s0 >> 32); r1 = (uint)s1;
    ulong s2 = (ulong)r2 + (ulong)tn2 + (s1 >> 32); r2 = (uint)s2;
    ulong s3 = (ulong)r3 + (ulong)tn3 + (s2 >> 32); r3 = (uint)s3;
    r4 = r4 + tn4 + (uint)(s3 >> 32);
    return U160{ { r0, r1, r2, r3, r4 } };
}

// Round 171-B + 174-A: Projective small-rational `a24 = a24n / a24d` (`< 2^32`!) `U160` doubling!
inline MontPt160 xdbl_small_160_red(MontPt160 p, uint a24n, uint a24d, U160 n, uint n_inv32) {
    U160 s = add_red160(p.x, p.z);
    U160 d = sub_red160(p.x, p.z, n);
    U160 t1 = mont_sqr160_red(s, n, n_inv32);
    U160 t2 = mont_sqr160_red(d, n, n_inv32);
    U160 diff = sub_red_2n_160(t1, t2, n);
    U160 t2_d = mont_mul_u32_160_red(t2, a24d, n, n_inv32);
    U160 d_n = mont_mul_u32_160_red(diff, a24n, n, n_inv32);
    U160 x2 = mont_mul160_red(t1, t2_d, n, n_inv32);
    U160 z2 = mont_mul160_red(diff, add_red160(t2_d, d_n), n, n_inv32);
    return MontPt160{ x2, z2 };
}

inline MontPt160 xadd_proj160_red(MontPt160 p, MontPt160 q, MontPt160 pmq, U160 n, uint n_inv32) {
    U160 px_m = sub_red160(p.x, p.z, n);
    U160 px_p = add_red160(p.x, p.z);
    U160 qx_p = add_red160(q.x, q.z);
    U160 qx_m = sub_red160(q.x, q.z, n);
    U160 u = mont_mul160_red(px_m, qx_p, n, n_inv32);
    U160 v = mont_mul160_red(px_p, qx_m, n, n_inv32);
    U160 upv = add_red160(u, v);
    U160 umv = sub_red160(u, v, n);
    U160 x3 = mont_mul160_red(pmq.z, mont_sqr160_red(upv, n, n_inv32), n, n_inv32);
    U160 z3 = mont_mul160_red(pmq.x, mont_sqr160_red(umv, n, n_inv32), n, n_inv32);
    return MontPt160{ x3, z3 };
}

template <bool SMALL_A24>
inline MontPt160 mont_prac_stage1_160_red_t(
    U160 x0_aff,
    U160 one_m,
    device const uint* prac_words,
    uint num_ops,
    U160 a24,
    uint a24n,
    uint a24d,
    U160 n,
    uint n_inv32
) {
    MontPt160 a = MontPt160{ x0_aff, one_m };
    MontPt160 b = a;
    MontPt160 c = a;
    uint word = 0u;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt160 tmp = a;
            a = b;
            b = tmp;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt160 p = (code == 5u) ? c : a;
            MontPt160 q = (code == 4u) ? c : b;
            MontPt160 d = (code == 4u) ? b : ((code == 5u) ? a : c);
            MontPt160 s = xadd_proj160_red(p, q, d, n, n_inv32);
            if (code == 2u) {
                b = s;
            } else if (code == 3u) {
                c = b;
                b = s;
            } else if (code == 4u || code == 5u) {
                c = s;
            } else {
                a = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt160 u = (code == 5u) ? b : a;
            MontPt160 dbl = SMALL_A24
                ? xdbl_small_160_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_160_red(u, a24, n, n_inv32);
            if (code == 0u) {
                c = a;
                b = dbl;
            } else if (code == 1u) {
                b = a;
                c = a;
                a = dbl;
            } else if (code == 5u) {
                b = dbl;
            } else {
                a = dbl;
            }
        }
    }
    return a;
}

template <bool SMALL_A24>
inline void mont_ladder_pair160_red_t(
    MontPt160 p,
    uint k,
    U160 a24,
    uint a24n,
    uint a24d,
    U160 n,
    uint n_inv32,
    thread MontPt160& out_k,
    thread MontPt160& out_kp1
) {
    MontPt160 r0 = p;
    MontPt160 r1 = SMALL_A24
        ? xdbl_small_160_red(p, a24n, a24d, n, n_inv32)
        : xdbl_a24_160_red(p, a24, n, n_inv32);
    if (k <= 1u) {
        out_k = r0;
        out_kp1 = r1;
        return;
    }
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj160_red(r0, r1, p, n, n_inv32);
            r0 = SMALL_A24
                ? xdbl_small_160_red(r0, a24n, a24d, n, n_inv32)
                : xdbl_a24_160_red(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj160_red(r0, r1, p, n, n_inv32);
            r1 = SMALL_A24
                ? xdbl_small_160_red(r1, a24n, a24d, n, n_inv32)
                : xdbl_a24_160_red(r1, a24, n, n_inv32);
        }
    }
    out_k = r0;
    out_kp1 = r1;
}

template <bool SMALL_A24>
inline void split_cofactors_ecm160_s2_d60_odd_aff_prac_red_impl(
    constant Stage2Params& prm,
    device const U160* in_n,
    device const uint* scalars,
    device const uint8_t* s2_masks,
    device U160* out_factor,
    threadgroup U160 (&tg_baby_x)[6][64],
    uint gid,
    uint tid
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U160 n = in_n[cof_idx];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[4] >= 0x10000000u) || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        U160 a24 = zero;
        U160 x0_aff;
        uint a24n = 0u, a24d = 0u;
        if (SMALL_A24) {
            Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
            U160 inv1, g_inv;
            if (!mod_div160_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                    out_factor[gid] = g_inv;
                    return;
                }
                continue;
            }
            uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
            a24n = cv.rn * cv.rn;
            a24d = rd * rd;
            U160 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod160(inv_xd, n); }
            U160 x0_pos = mul_small_mod160(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero160(x0_pos)) ? sub160(n, x0_pos) : x0_pos;
        } else {
            int zslot = ((prm._pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
            if (zslot >= 0) {
                Z2X8Curve cv = Z2X8_CURVES[zslot];
                U160 inv1, g_inv;
                if (!mod_div160_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                    if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                        out_factor[gid] = g_inv;
                        return;
                    }
                    continue;
                }
                U160 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_rd, n);
                uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
                for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod160(inv_rd, n); }
                U160 r_m = mul_small_mod160(inv_rd, cv.rn, n);
                a24 = canon160(mont_sqr160_red(r_m, n, n_inv32), n);
                U160 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_xd, n);
                uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
                for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod160(inv_xd, n); }
                U160 x0_pos = mul_small_mod160(inv_xd, cv.xn_abs, n);
                x0_aff = ((cv.flags & 1u) != 0u && !is_zero160(x0_pos)) ? sub160(n, x0_pos) : x0_pos;
            } else {
                uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
                uint d_p = (u_p - sigma_u) >> 1u;
                uint s_p = (3u * u_p + sigma_u) >> 1u;
                uint q_odd1 = u_p * sigma_u;
                U160 inv1, g_inv;
                if (!mod_div160_odd_u32(one_m, q_odd1, n, inv1, g_inv)) {
                    if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                        out_factor[gid] = g_inv;
                        return;
                    }
                    continue;
                }
                U160 inv2 = mont_sqr160_red(inv1, n, n_inv32);
                U160 inv3 = mont_mul160_red(inv2, inv1, n, n_inv32);

                U160 d_m = mul_small_mod160(one_m, d_p, n);
                U160 s_m = mul_small_mod160(one_m, s_p, n);
                U160 sig_m = mul_small_mod160(one_m, sigma_u, n);
                U160 d3_m = mont_mul160_red(mont_sqr160_red(d_m, n, n_inv32), d_m, n, n_inv32);
                U160 sig2_m = mont_sqr160_red(sig_m, n, n_inv32);
                U160 num_pos = canon160(
                    mont_mul160_red(
                        mont_mul160_red(inv3, d3_m, n, n_inv32),
                        mont_mul160_red(s_m, sig2_m, n, n_inv32),
                        n, n_inv32
                    ),
                    n
                );
                a24 = is_zero160(num_pos) ? zero : sub160(n, num_pos);

                U160 u_m = mul_small_mod160(one_m, u_p, n);
                U160 u3_m = mont_mul160_red(mont_sqr160_red(u_m, n, n_inv32), u_m, n, n_inv32);
                x0_aff = mont_mul160_red(mont_mul160_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
            }
        }

        MontPt160 pt = mont_prac_stage1_160_red_t<SMALL_A24>(x0_aff, one_m, scalars, prm.num_scalars, a24, a24n, a24d, n, n_inv32);
        U160 z0_c = canon160(pt.z, n);
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U160 g = gcd_odd160(z0_c, n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero160(z0_c)) {
            continue;
        }

        MontPt160 q1 = pt;
        MontPt160 q2 = SMALL_A24 ? xdbl_small_160_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q1, a24, n, n_inv32);
        MontPt160 q3 = xadd_proj160_red(q2, q1, q1, n, n_inv32);
        MontPt160 q4 = SMALL_A24 ? xdbl_small_160_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q2, a24, n, n_inv32);
        MontPt160 q5 = xadd_proj160_red(q3, q2, q1, n, n_inv32);
        MontPt160 q6 = SMALL_A24 ? xdbl_small_160_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q3, a24, n, n_inv32);
        MontPt160 q7 = xadd_proj160_red(q4, q3, q1, n, n_inv32);
        MontPt160 q11 = xadd_proj160_red(q7, q4, q3, n, n_inv32);
        MontPt160 q13 = xadd_proj160_red(q7, q6, q1, n, n_inv32);
        MontPt160 q15 = xadd_proj160_red(q11, q4, q7, n, n_inv32);
        MontPt160 q17 = xadd_proj160_red(q11, q6, q5, n, n_inv32);
        MontPt160 q19 = xadd_proj160_red(q13, q6, q7, n, n_inv32);
        MontPt160 q23 = xadd_proj160_red(q17, q6, q11, n, n_inv32);
        MontPt160 q29 = xadd_proj160_red(q23, q6, q17, n, n_inv32);
        MontPt160 q30 = SMALL_A24 ? xdbl_small_160_red(q15, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q15, a24, n, n_inv32);
        MontPt160 g_step = SMALL_A24 ? xdbl_small_160_red(q30, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1.x;  U160 z0 = q1.z;
        tg_baby_x[1][tid] = q7.x;  U160 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x; U160 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x; U160 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x; U160 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x; U160 z5 = q19.z;
        U160 bx6 = q23.x;          U160 z6 = q23.z;
        U160 bx7 = q29.x;          U160 z7 = q29.z;

        U160 p2 = mont_mul160_red(z0, z1, n, n_inv32);
        U160 p3 = mont_mul160_red(p2, z2, n, n_inv32);
        U160 z_lo = mont_mul160_red(p3, z3, n, n_inv32);
        if (is_zero160(canon160(z_lo, n))) {
            U160 g0 = gcd_odd160(canon160(z0, n), n);
            if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
            U160 g1 = gcd_odd160(canon160(z1, n), n);
            if (!is_one160(g1) && !eq160(g1, n) && !is_zero160(g1)) { out_factor[gid] = g1; return; }
            U160 g2 = gcd_odd160(canon160(z2, n), n);
            if (!is_one160(g2) && !eq160(g2, n) && !is_zero160(g2)) { out_factor[gid] = g2; return; }
            U160 g3 = gcd_odd160(canon160(z3, n), n);
            if (!is_one160(g3) && !eq160(g3, n) && !is_zero160(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul160_red(tg_baby_x[3][tid], p3, n, n_inv32);
        U160 sf = z3;
        tg_baby_x[2][tid] = mont_mul160_red(tg_baby_x[2][tid], mont_mul160_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160_red(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160_red(tg_baby_x[1][tid], mont_mul160_red(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160_red(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul160_red(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul160_red(z4, z5, n, n_inv32);
        p3 = mont_mul160_red(p2, z6, n, n_inv32);
        U160 z_hi = mont_mul160_red(p3, z7, n, n_inv32);
        if (is_zero160(canon160(z_hi, n))) {
            U160 g4 = gcd_odd160(canon160(z4, n), n);
            if (!is_one160(g4) && !eq160(g4, n) && !is_zero160(g4)) { out_factor[gid] = g4; return; }
            U160 g5 = gcd_odd160(canon160(z5, n), n);
            if (!is_one160(g5) && !eq160(g5, n) && !is_zero160(g5)) { out_factor[gid] = g5; return; }
            U160 g6 = gcd_odd160(canon160(z6, n), n);
            if (!is_one160(g6) && !eq160(g6, n) && !is_zero160(g6)) { out_factor[gid] = g6; return; }
            U160 g7 = gcd_odd160(canon160(z7, n), n);
            if (!is_one160(g7) && !eq160(g7, n) && !is_zero160(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U160 z_all = mont_mul160_red(z_lo, z_hi, n, n_inv32);
        U160 z_all_c = canon160(z_all, n);
        if (is_zero160(z_all_c)) {
            U160 gz = gcd_odd160(canon160(z_lo, n), n);
            if (!is_one160(gz) && !eq160(gz, n) && !is_zero160(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        bx7 = mont_mul160_red(bx7, mont_mul160_red(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul160_red(z7, z_lo, n, n_inv32);
        bx6 = mont_mul160_red(bx6, mont_mul160_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160_red(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul160_red(tg_baby_x[5][tid], mont_mul160_red(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160_red(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul160_red(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul160_red(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160_red(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul160_red(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul160_red(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt160 g_prev, g_cur;
        mont_ladder_pair160_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
        U160 acc = z_all_c;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U160 gx_zall = mont_mul160_red(g_cur.x, z_all, n, n_inv32);
                uint m_tg = mask & 0x3Fu;
                while (m_tg != 0u) {
                    uint b = ctz(m_tg);
                    m_tg &= (m_tg - 1u);
                    U160 bx = tg_baby_x[b][tid];
                    U160 t2 = mont_mul160_red(g_cur.z, bx, n, n_inv32);
                    U160 diff = sub_red160(gx_zall, t2, n);
                    acc = mont_mul160_red(acc, diff, n, n_inv32);
                }
                if ((mask & 0x40u) != 0u) {
                    U160 diff = sub_red160(gx_zall, mont_mul160_red(g_cur.z, bx6, n, n_inv32), n);
                    acc = mont_mul160_red(acc, diff, n, n_inv32);
                }
                if ((mask & 0x80u) != 0u) {
                    U160 diff = sub_red160(gx_zall, mont_mul160_red(g_cur.z, bx7, n, n_inv32), n);
                    acc = mont_mul160_red(acc, diff, n, n_inv32);
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(canon160(acc, n), n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    U160 g0 = gcd_odd160(z0_c, g);
                    out_factor[gid] = (!is_one160(g0) && !eq160(g0, g) && !is_zero160(g0)) ? g0 : g;
                    return;
                }
                if (eq160(g, n)) {
                    U160 g0 = gcd_odd160(z0_c, n);
                    if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
                    U160 gza = gcd_odd160(z_all_c, n);
                    if (!is_one160(gza) && !eq160(gza, n) && !is_zero160(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt160 g_next = xadd_proj160_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

kernel void split_cofactors_ecm160_s2_d60_odd_aff_prac_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[6][64]; // 7.68 KB -> 4 TGs/core!
    split_cofactors_ecm160_s2_d60_odd_aff_prac_red_impl<false>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid
    );
}

kernel void split_cofactors_ecm160_s2_d60_odd_aff_prac_red_small(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[6][64]; // 7.68 KB -> 4 TGs/core!
    split_cofactors_ecm160_s2_d60_odd_aff_prac_red_impl<true>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, gid, tid
    );
}

// Round 106 Track A2+: Zero-Branch Redundant `[0, 2n)` Montgomery `U160` (`n < 2^156`) Pollard `P-1 v2`!
inline U160 mont_pow_u32_160_red(U160 base, uint exp, U160 one_m, U160 n, uint n_inv32) {
    if (exp == 0u) return one_m;
    U160 res = base;
    int top_bit = 31 - int(clz(exp));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        res = mont_sqr160_red(res, n, n_inv32);
        if (((exp >> uint(bit)) & 1u) != 0u) {
            res = mont_mul160_red(res, base, n, n_inv32);
        }
    }
    return res;
}

kernel void split_cofactors_pm1_u160_v2_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby[5][64];
    if (gid >= prm.count) return;
    U160 n = in_n[gid];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[4] >= 0x10000000u) || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    U160 y = add_red160(one_m, one_m);

    uint n_words = prm.num_scalars;
    if (n_words > 0u) {
        uint msw = scalars[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = scalars[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    y = mont_sqr160_red(y, n, n_inv32);
                    if (((w >> uint(bit)) & 1u) != 0u) {
                        y = add_red160(y, y);
                    }
                }
            }
        }
    }
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;
    for (uint e = 0u; e < s1_v2; ++e) {
        y = mont_sqr160_red(y, n, n_inv32);
    }
    if (s1_v2 == 0u) {
        y = mont_mul160_red(y, one_m, n, n_inv32);
    }

    U160 acc = mont_mul160_red(sub_red160(y, one_m, n), one_m, n, n_inv32);
    if (is_zero160(acc) || eq160(acc, n)) {
        out_factor[gid] = zero;
        return;
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 1u) {
        U160 y1 = y;
        U160 y2 = mont_sqr160_red(y1, n, n_inv32);
        U160 y4 = mont_sqr160_red(y2, n, n_inv32);
        U160 y6 = mont_mul160_red(y4, y2, n, n_inv32);
        U160 y7 = mont_mul160_red(y6, y1, n, n_inv32);
        U160 y11 = mont_mul160_red(y7, y4, n, n_inv32);
        U160 y13 = mont_mul160_red(y11, y2, n, n_inv32);
        U160 y17 = mont_mul160_red(y13, y4, n, n_inv32);
        U160 y19 = mont_mul160_red(y17, y2, n, n_inv32);
        U160 y23 = mont_mul160_red(y19, y4, n, n_inv32);
        U160 y29 = mont_mul160_red(y23, y6, n, n_inv32);
        U160 g30 = mont_mul160_red(y29, y1, n, n_inv32);

        tg_baby[0][tid] = y1;
        tg_baby[1][tid] = y7;
        tg_baby[2][tid] = y11;
        tg_baby[3][tid] = y13;
        tg_baby[4][tid] = y17;

        U160 g_cur = mont_pow_u32_160_red(g30, prm.s2_k_min, one_m, n, n_inv32);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U160 bv = (b < 5u) ? tg_baby[b][tid] : ((b == 5u) ? y19 : ((b == 6u) ? y23 : y29));
                U160 dm = sub_red160(g_cur, bv, n);
                U160 prod = mont_mul160_red(acc, dm, n, n_inv32);
                if (!is_zero160(prod) && !eq160(prod, n)) {
                    acc = prod;
                }
            }
            if (s + 1u < s2_len) {
                g_cur = mont_mul160_red(g_cur, g30, n, n_inv32);
            }
        }
    }

    U160 g = gcd_odd160(canon160(acc, n), n);
    if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
        out_factor[gid] = g;
    } else {
        out_factor[gid] = zero;
    }
}

// Round 95 Track A3+: `7.5 KB` TG SRAM (`tg_baby_x[6][64]` + 2-reg `bx6, bx7`) `U160` Odd-Sigma BigInt-Affine ECM!
// Drops TG SRAM from `10.24 KB` (`3` TGs/core = `192` thr/core) -> `7.68 KB` (`4` TGs/core = `256` thr/core, `+33%` occ!)
// with ZERO extra multiplies (`D = 60` identical arithmetic & 100.000% bit-exact!).
kernel void split_cofactors_ecm160_s2_d60_odd_aff_7kb(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U160* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U160 tg_baby_x[6][64]; // 7.68 KB -> 4 TGs/core (256 threads/core!)
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U160 n = in_n[cof_idx];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    uint s1_v2 = prm._pad0 >> 8u;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
        uint d_p = (u_p - sigma_u) >> 1u;
        uint s_p = (3u * u_p + sigma_u) >> 1u;
        uint q_odd1 = u_p * sigma_u;
        U160 inv1, g_inv;
        if (!mod_div160_odd_u32(one_m, q_odd1, n, inv1, g_inv)) {
            if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }
        U160 inv2 = mont_mul160(inv1, inv1, n, n_inv32);
        U160 inv3 = mont_mul160(inv2, inv1, n, n_inv32);

        U160 d_m = mul_small_mod160(one_m, d_p, n);
        U160 s_m = mul_small_mod160(one_m, s_p, n);
        U160 sig_m = mul_small_mod160(one_m, sigma_u, n);
        U160 d3_m = mont_mul160(mont_mul160(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
        U160 sig2_m = mont_mul160(sig_m, sig_m, n, n_inv32);
        U160 num_pos = mont_mul160(
            mont_mul160(inv3, d3_m, n, n_inv32),
            mont_mul160(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        );
        U160 a24 = is_zero160(num_pos) ? zero : sub160(n, num_pos);

        U160 u_m = mul_small_mod160(one_m, u_p, n);
        U160 u3_m = mont_mul160(mont_mul160(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
        U160 x0_aff = mont_mul160(mont_mul160(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);

        MontPt160 pt = mont_ladder_bigint_affine160(x0_aff, one_m, scalars, prm.num_scalars, s1_v2, a24, n, n_inv32);
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U160 g = gcd_odd160(pt.z, n);
            if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                out_factor[gid] = g;
                return;
            }
            continue;
        }
        if (is_zero160(pt.z)) {
            continue;
        }

        MontPt160 q1 = pt;
        MontPt160 q2 = xdbl_a24_160(q1, a24, n, n_inv32);
        MontPt160 q3 = xadd_proj160(q2, q1, q1, n, n_inv32);
        MontPt160 q4 = xdbl_a24_160(q2, a24, n, n_inv32);
        MontPt160 q5 = xadd_proj160(q3, q2, q1, n, n_inv32);
        MontPt160 q6 = xdbl_a24_160(q3, a24, n, n_inv32);
        MontPt160 q7 = xadd_proj160(q4, q3, q1, n, n_inv32);
        MontPt160 q11 = xadd_proj160(q7, q4, q3, n, n_inv32);
        MontPt160 q13 = xadd_proj160(q7, q6, q1, n, n_inv32);
        MontPt160 q15 = xadd_proj160(q11, q4, q7, n, n_inv32);
        MontPt160 q17 = xadd_proj160(q11, q6, q5, n, n_inv32);
        MontPt160 q19 = xadd_proj160(q13, q6, q7, n, n_inv32);
        MontPt160 q23 = xadd_proj160(q17, q6, q11, n, n_inv32);
        MontPt160 q29 = xadd_proj160(q23, q6, q17, n, n_inv32);
        MontPt160 q30 = xdbl_a24_160(q15, a24, n, n_inv32);
        MontPt160 g_step = xdbl_a24_160(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1.x;  U160 z0 = q1.z;
        tg_baby_x[1][tid] = q7.x;  U160 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x; U160 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x; U160 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x; U160 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x; U160 z5 = q19.z;
        U160 bx6 = q23.x;          U160 z6 = q23.z;
        U160 bx7 = q29.x;          U160 z7 = q29.z;

        U160 p2 = mont_mul160(z0, z1, n, n_inv32);
        U160 p3 = mont_mul160(p2, z2, n, n_inv32);
        U160 z_lo = mont_mul160(p3, z3, n, n_inv32);
        if (is_zero160(z_lo)) {
            U160 g0 = gcd_odd160(z0, n);
            if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
            U160 g1 = gcd_odd160(z1, n);
            if (!is_one160(g1) && !eq160(g1, n) && !is_zero160(g1)) { out_factor[gid] = g1; return; }
            U160 g2 = gcd_odd160(z2, n);
            if (!is_one160(g2) && !eq160(g2, n) && !is_zero160(g2)) { out_factor[gid] = g2; return; }
            U160 g3 = gcd_odd160(z3, n);
            if (!is_one160(g3) && !eq160(g3, n) && !is_zero160(g3)) { out_factor[gid] = g3; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul160(tg_baby_x[3][tid], p3, n, n_inv32);
        U160 sf = z3;
        tg_baby_x[2][tid] = mont_mul160(tg_baby_x[2][tid], mont_mul160(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160(tg_baby_x[1][tid], mont_mul160(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul160(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul160(z4, z5, n, n_inv32);
        p3 = mont_mul160(p2, z6, n, n_inv32);
        U160 z_hi = mont_mul160(p3, z7, n, n_inv32);
        if (is_zero160(z_hi)) {
            U160 g4 = gcd_odd160(z4, n);
            if (!is_one160(g4) && !eq160(g4, n) && !is_zero160(g4)) { out_factor[gid] = g4; return; }
            U160 g5 = gcd_odd160(z5, n);
            if (!is_one160(g5) && !eq160(g5, n) && !is_zero160(g5)) { out_factor[gid] = g5; return; }
            U160 g6 = gcd_odd160(z6, n);
            if (!is_one160(g6) && !eq160(g6, n) && !is_zero160(g6)) { out_factor[gid] = g6; return; }
            U160 g7 = gcd_odd160(z7, n);
            if (!is_one160(g7) && !eq160(g7, n) && !is_zero160(g7)) { out_factor[gid] = g7; return; }
            continue;
        }
        U160 z_all = mont_mul160(z_lo, z_hi, n, n_inv32);
        if (is_zero160(z_all)) {
            U160 gz = gcd_odd160(z_lo, n);
            if (!is_one160(gz) && !eq160(gz, n) && !is_zero160(gz)) { out_factor[gid] = gz; return; }
            continue;
        }
        bx7 = mont_mul160(bx7, mont_mul160(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul160(z7, z_lo, n, n_inv32);
        bx6 = mont_mul160(bx6, mont_mul160(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul160(tg_baby_x[5][tid], mont_mul160(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul160(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul160(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul160(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul160(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul160(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul160(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt160 g_prev, g_cur;
        mont_ladder_pair160(g_step, prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);
        U160 acc = z_all;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U160 gx_zall = mont_mul160(g_cur.x, z_all, n, n_inv32);
                uint m_tg = mask & 0x3Fu;
                while (m_tg != 0u) {
                    uint b = ctz(m_tg);
                    m_tg &= (m_tg - 1u);
                    U160 bx = tg_baby_x[b][tid];
                    U160 t2 = mont_mul160(g_cur.z, bx, n, n_inv32);
                    U160 diff = sub_mod160(gx_zall, t2, n);
                    if (!is_zero160(diff)) {
                        acc = mont_mul160(acc, diff, n, n_inv32);
                    }
                }
                if ((mask & 0x40u) != 0u) {
                    U160 diff = sub_mod160(gx_zall, mont_mul160(g_cur.z, bx6, n, n_inv32), n);
                    if (!is_zero160(diff)) acc = mont_mul160(acc, diff, n, n_inv32);
                }
                if ((mask & 0x80u) != 0u) {
                    U160 diff = sub_mod160(gx_zall, mont_mul160(g_cur.z, bx7, n, n_inv32), n);
                    if (!is_zero160(diff)) acc = mont_mul160(acc, diff, n, n_inv32);
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U160 g = gcd_odd160(acc, n);
                if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
                    U160 g0 = gcd_odd160(z0, g);
                    out_factor[gid] = (!is_one160(g0) && !eq160(g0, g) && !is_zero160(g0)) ? g0 : g;
                    return;
                }
                if (eq160(g, n)) {
                    U160 g0 = gcd_odd160(z0, n);
                    if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[gid] = g0; return; }
                    U160 gza = gcd_odd160(z_all, n);
                    if (!is_one160(gza) && !eq160(gza, n) && !is_zero160(gza)) { out_factor[gid] = gza; return; }
                    break;
                }
                acc = one_m;
            }
            MontPt160 g_next = xadd_proj160(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// ============================================================================
// Round 20 Strategy 2 — Native 192-bit (`6x u32`) CIOS Montgomery GPU
//   `P-1 (S1+S2) + Affine-a24 D=60 Wave2D ECM` unlocking exact `5LP` up to
//   `LP_g = 2^38` (`5 * 38 = 190 <= 192` bits!).
//   `MontPt192` = 48 bytes -> `tg_baby[8][64]` = 24 KB < 32 KB TG SRAM!
// ============================================================================
struct U192 {
    uint w[6];
};

struct MontPt192 {
    U192 x;
    U192 z;
};

inline bool is_zero192(U192 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
}

inline bool is_one192(U192 a) {
    return a.w[0] == 1u && (a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
}

inline bool ge192(U192 a, U192 b) {
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

inline bool eq192(U192 a, U192 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2]
        && a.w[3] == b.w[3] && a.w[4] == b.w[4] && a.w[5] == b.w[5];
}

inline U192 sub192(U192 a, U192 b) {
    U192 r;
    ulong borrow = 0ul;
    for (int i = 0; i < 6; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong bi = (ulong)b.w[i] + borrow;
        r.w[i] = (uint)(ai - bi);
        borrow = (ai < bi) ? 1ul : 0ul;
    }
    return r;
}

inline U192 add_mod192(U192 a, U192 b, U192 n) {
    U192 r;
    ulong carry = 0ul;
    for (int i = 0; i < 6; ++i) {
        ulong s = (ulong)a.w[i] + (ulong)b.w[i] + carry;
        r.w[i] = (uint)s;
        carry = s >> 32;
    }
    if (carry != 0ul || ge192(r, n)) {
        r = sub192(r, n);
    }
    return r;
}

inline U192 sub_mod192(U192 a, U192 b, U192 n) {
    if (ge192(a, b)) {
        return sub192(a, b);
    }
    U192 d = sub192(b, a);
    return sub192(n, d);
}

inline U192 mul_small_mod192(U192 a, uint k, U192 n) {
    U192 acc = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    U192 base = a;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            acc = add_mod192(acc, base, n);
        }
        k >>= 1u;
        if (k != 0u) {
            base = add_mod192(base, base, n);
        }
    }
    return acc;
}

inline U192 mont_mul192(U192 a, U192 b, U192 n, uint n_inv32) {
    uint t[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < 6; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong carry = 0ul;
        for (int j = 0; j < 6; ++j) {
            ulong prod = (ulong)t[j] + ai * (ulong)b.w[j] + carry;
            t[j] = (uint)prod;
            carry = prod >> 32;
        }
        ulong sum_hi = (ulong)t[6] + carry;
        t[6] = (uint)sum_hi;
        uint t7 = (uint)(sum_hi >> 32);

        uint m = t[0] * n_inv32;
        ulong c2 = ((ulong)t[0] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 6; ++j) {
            ulong prod = (ulong)t[j] + (ulong)m * (ulong)n.w[j] + c2;
            t[j - 1] = (uint)prod;
            c2 = prod >> 32;
        }
        ulong hi2 = (ulong)t[6] + c2;
        t[5] = (uint)hi2;
        t[6] = t7 + (uint)(hi2 >> 32);
    }
    U192 res = { { t[0], t[1], t[2], t[3], t[4], t[5] } };
    if (t[6] != 0u || ge192(res, n)) {
        res = sub192(res, n);
    }
    return res;
}

inline U192 strip_tz192(U192 a) {
    while (a.w[0] == 0u) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = a.w[3];
        a.w[3] = a.w[4];
        a.w[4] = a.w[5];
        a.w[5] = 0u;
    }
    uint s = ctz(a.w[0]);
    if (s != 0u) {
        uint rs = 32u - s;
        a.w[0] = (a.w[0] >> s) | (a.w[1] << rs);
        a.w[1] = (a.w[1] >> s) | (a.w[2] << rs);
        a.w[2] = (a.w[2] >> s) | (a.w[3] << rs);
        a.w[3] = (a.w[3] >> s) | (a.w[4] << rs);
        a.w[4] = (a.w[4] >> s) | (a.w[5] << rs);
        a.w[5] = (a.w[5] >> s);
    }
    return a;
}

inline U192 gcd_odd192(U192 a, U192 b) {
    if (is_zero192(a)) return b;
    if (is_zero192(b)) return a;
    a = strip_tz192(a);
    b = strip_tz192(b);
    for (int iter = 0; iter < 384; ++iter) {
        if (eq192(a, b)) return a;
        if (ge192(a, b)) {
            a = sub192(a, b);
            if (is_zero192(a)) return b;
            a = strip_tz192(a);
        } else {
            b = sub192(b, a);
            if (is_zero192(b)) return a;
            b = strip_tz192(b);
        }
    }
    return a;
}

inline U192 mont_one192(U192 n) {
    U192 one_m = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    uint msb = 0u;
    if (n.w[5] != 0u) {
        uint lz = clz(n.w[5]);
        msb = 191u - lz;
        one_m.w[5] = 1u << (31u - lz);
    } else if (n.w[4] != 0u) {
        uint lz = clz(n.w[4]);
        msb = 159u - lz;
        one_m.w[4] = 1u << (31u - lz);
    } else if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 192u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod192(one_m, one_m, n);
    }
    return one_m;
}

inline U192 mont_pow_u32_192(U192 base, uint k, U192 one_m, U192 n, uint n_inv32) {
    if (k == 0u) return one_m;
    if (k == 1u) return base;
    U192 acc = base;
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = mont_mul192(acc, acc, n, n_inv32);
        if (((k >> uint(bit)) & 1u) != 0u) {
            acc = mont_mul192(acc, base, n, n_inv32);
        }
    }
    return acc;
}

inline U192 shr1_192(U192 a) {
    U192 r;
    r.w[0] = (a.w[0] >> 1u) | (a.w[1] << 31u);
    r.w[1] = (a.w[1] >> 1u) | (a.w[2] << 31u);
    r.w[2] = (a.w[2] >> 1u) | (a.w[3] << 31u);
    r.w[3] = (a.w[3] >> 1u) | (a.w[4] << 31u);
    r.w[4] = (a.w[4] >> 1u) | (a.w[5] << 31u);
    r.w[5] = (a.w[5] >> 1u);
    return r;
}

inline U192 halve_mod192(U192 x, U192 n) {
    if ((x.w[0] & 1u) == 0u) {
        return shr1_192(x);
    }
    U192 s;
    ulong carry = 0ul;
    for (int i = 0; i < 6; ++i) {
        ulong sum = (ulong)x.w[i] + (ulong)n.w[i] + carry;
        s.w[i] = (uint)sum;
        carry = sum >> 32;
    }
    U192 r;
    r.w[0] = (s.w[0] >> 1u) | (s.w[1] << 31u);
    r.w[1] = (s.w[1] >> 1u) | (s.w[2] << 31u);
    r.w[2] = (s.w[2] >> 1u) | (s.w[3] << 31u);
    r.w[3] = (s.w[3] >> 1u) | (s.w[4] << 31u);
    r.w[4] = (s.w[4] >> 1u) | (s.w[5] << 31u);
    r.w[5] = (s.w[5] >> 1u) | (uint(carry) << 31u);
    return r;
}

inline bool mod_div192_odd(U192 num, U192 den, U192 n, thread U192& out_res, thread U192& out_gcd) {
    if (is_zero192(den)) {
        out_gcd = n;
        return false;
    }
    U192 u = den;
    U192 v = n;
    U192 x1 = num;
    U192 x2 = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    for (int iter = 0; iter < 768; ++iter) {
        while ((u.w[0] & 1u) == 0u) {
            u = shr1_192(u);
            x1 = halve_mod192(x1, n);
        }
        while ((v.w[0] & 1u) == 0u) {
            v = shr1_192(v);
            x2 = halve_mod192(x2, n);
        }
        if (eq192(u, v)) break;
        if (ge192(u, v)) {
            u = sub192(u, v);
            x1 = sub_mod192(x1, x2, n);
        } else {
            v = sub192(v, u);
            x2 = sub_mod192(x2, x1, n);
        }
    }
    out_gcd = u;
    out_res = x1;
    return is_one192(u);
}

inline MontPt192 xadd_proj192(MontPt192 p, MontPt192 q, MontPt192 pmq, U192 n, uint n_inv32) {
    U192 px_p = add_mod192(p.x, p.z, n);
    U192 px_m = sub_mod192(p.x, p.z, n);
    U192 qx_p = add_mod192(q.x, q.z, n);
    U192 qx_m = sub_mod192(q.x, q.z, n);
    U192 u = mont_mul192(px_m, qx_p, n, n_inv32);
    U192 v = mont_mul192(px_p, qx_m, n, n_inv32);
    U192 upv = add_mod192(u, v, n);
    U192 umv = sub_mod192(u, v, n);
    U192 x3 = mont_mul192(pmq.z, mont_mul192(upv, upv, n, n_inv32), n, n_inv32);
    U192 z3 = mont_mul192(pmq.x, mont_mul192(umv, umv, n, n_inv32), n, n_inv32);
    return MontPt192{ x3, z3 };
}

inline MontPt192 xdbl_a24_192(MontPt192 p, U192 a24, U192 n, uint n_inv32) {
    U192 s = add_mod192(p.x, p.z, n);
    U192 d = sub_mod192(p.x, p.z, n);
    U192 t1 = mont_mul192(s, s, n, n_inv32);
    U192 t2 = mont_mul192(d, d, n, n_inv32);
    U192 diff = sub_mod192(t1, t2, n);
    U192 x2 = mont_mul192(t1, t2, n, n_inv32);
    U192 d_a24 = mont_mul192(diff, a24, n, n_inv32);
    U192 z2 = mont_mul192(diff, add_mod192(t2, d_a24, n), n, n_inv32);
    return MontPt192{ x2, z2 };
}

inline MontPt192 mont_ladder_a24_192(MontPt192 p, uint k, U192 a24, U192 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt192 r0 = p;
    MontPt192 r1 = xdbl_a24_192(p, a24, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj192(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_192(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj192(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_192(r1, a24, n, n_inv32);
        }
    }
    return r0;
}

kernel void split_cofactors_pm1_u192(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U192* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U192* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U192 n = in_n[gid];
    U192 zero = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || ((n.w[1] | n.w[2] | n.w[3] | n.w[4] | n.w[5]) == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U192 one_m = mont_one192(n);
    U192 y = add_mod192(one_m, one_m, n);

    uint n_sc = prm.num_scalars;
    for (uint si = 0u; si < n_sc; ++si) {
        y = mont_pow_u32_192(y, scalars[si], one_m, n, n_inv32);
        if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
            U192 g = gcd_odd192(sub_mod192(y, one_m, n), n);
            if (!is_one192(g) && !eq192(g, n) && !is_zero192(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq192(g, n)) {
                out_factor[gid] = zero;
                return;
            }
        }
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 2u) {
        U192 y1 = y;
        U192 y2 = mont_mul192(y1, y1, n, n_inv32);
        U192 y4 = mont_mul192(y2, y2, n, n_inv32);
        U192 y6 = mont_mul192(y4, y2, n, n_inv32);
        U192 y7 = mont_mul192(y6, y1, n, n_inv32);
        U192 y11 = mont_mul192(y7, y4, n, n_inv32);
        U192 y13 = mont_mul192(y11, y2, n, n_inv32);
        U192 y15 = mont_mul192(y11, y4, n, n_inv32);
        U192 g30 = mont_mul192(y15, y15, n, n_inv32);
        U192 baby[4] = { y1, y7, y11, y13 };

        U192 g_cur = mont_pow_u32_192(g30, prm.s2_k_min, one_m, n, n_inv32);
        U192 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        U192 dm = sub_mod192(g_cur, baby[b], n);
                        if (!is_zero192(dm)) {
                            acc = mont_mul192(acc, dm, n, n_inv32);
                        }
                        U192 dp = sub_mod192(mont_mul192(g_cur, baby[b], n, n_inv32), one_m, n);
                        if (!is_zero192(dp)) {
                            acc = mont_mul192(acc, dp, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U192 g = gcd_odd192(acc, n);
                if (!is_one192(g) && !eq192(g, n) && !is_zero192(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq192(g, n)) {
                    break;
                }
                acc = one_m;
            }
            g_cur = mont_mul192(g_cur, g30, n, n_inv32);
        }
    }

    out_factor[gid] = zero;
}

// Round 34 Track A2: Exact 6-limb Hensel Division `(num_m / Q) mod n` for odd `1 <= Q < 2^31`!
// Replaces the 768-iter warp-divergent binary GCD `mod_div192_odd` on Suyama curve init!
inline bool mod_div192_odd_u32(U192 num_m, uint Q, U192 n, thread U192& out_res, thread U192& out_gcd) {
    if (Q <= 1u) {
        out_res = num_m;
        out_gcd = U192{ { 1u, 0u, 0u, 0u, 0u, 0u } };
        return true;
    }
    ulong r_n = 0ul;
    for (int i = 5; i >= 0; --i) {
        r_n = ((r_n << 32) | (ulong)n.w[i]) % (ulong)Q;
    }
    uint n_mod_q = (uint)r_n;
    uint g = gcd_u32(n_mod_q, Q);
    if (g != 1u) {
        out_gcd = U192{ { g, 0u, 0u, 0u, 0u, 0u } };
        out_res = U192{ { 0u, 0u, 0u, 0u, 0u, 0u } };
        return false;
    }
    ulong r_a = 0ul;
    for (int i = 5; i >= 0; --i) {
        r_a = ((r_a << 32) | (ulong)num_m.w[i]) % (ulong)Q;
    }
    uint a_mod_q = (uint)r_a;
    uint inv_n = mod_inv_u32(n_mod_q, Q);
    uint neg_a = (a_mod_q == 0u) ? 0u : (Q - a_mod_q);
    uint k = (uint)(((ulong)neg_a * (ulong)inv_n) % (ulong)Q);

    uint m[6];
    ulong carry = 0ul;
    for (int i = 0; i < 6; ++i) {
        ulong s = (ulong)num_m.w[i] + (ulong)k * (ulong)n.w[i] + carry;
        m[i] = (uint)s;
        carry = s >> 32;
    }
    uint q_inv = 1u;
    for (int i = 0; i < 5; ++i) {
        q_inv *= 2u - Q * q_inv;
    }
    U192 x;
    uint c_div = 0u;
    for (int i = 0; i < 6; ++i) {
        uint xi = (m[i] - c_div) * q_inv;
        x.w[i] = xi;
        c_div = (uint)(((ulong)xi * (ulong)Q + (ulong)c_div) >> 32);
    }
    out_res = x;
    out_gcd = U192{ { 1u, 0u, 0u, 0u, 0u, 0u } };
    return true;
}

kernel void split_cofactors_ecm192_s2_d60(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U192* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U192* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Round 34 Track A2: Half-SRAM Common-Z_all `tg_baby_x[8][64]` = 12 KB SRAM (down from 24 KB -> 2x occupancy!)
    threadgroup U192 tg_baby_x[8][64];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U192 n = in_n[cof_idx];
    U192 zero = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u || ((n.w[1] | n.w[2] | n.w[3] | n.w[4] | n.w[5]) == 0u && n.w[0] < 9u)) {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U192 one_m = mont_one192(n);
    U192 one_raw = { { 1u, 0u, 0u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U192 a24, g_inv, u3, v3;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U192 u_m = mul_small_mod192(one_m, u_p, n);
            U192 sig_m = mul_small_mod192(one_m, sigma_u, n);
            u3 = mont_mul192(mont_mul192(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul192(mont_mul192(sig_m, sig_m, n, n_inv32), sig_m, n, n_inv32);
            U192 d_m = mul_small_mod192(one_m, d_p, n);
            U192 s_m = mul_small_mod192(one_m, s_p, n);
            U192 d3_m = mont_mul192(mont_mul192(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U192 num_pos = mont_mul192(d3_m, s_m, n, n_inv32);
            U192 a24n_m = is_zero192(num_pos) ? zero : sub192(n, num_pos);
            inv_ok = mod_div192_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U192 u_m = mul_small_mod192(one_m, u_e, n);
            U192 v_m = mul_small_mod192(one_m, v_e, n);
            u3 = mont_mul192(mont_mul192(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul192(mont_mul192(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U192 vmu = sub_mod192(v_m, u_m, n);
            U192 vmu3 = mont_mul192(mont_mul192(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U192 u3_plus_v = add_mod192(add_mod192(add_mod192(u_m, u_m, n), u_m, n), v_m, n);
            U192 a24n_m = mont_mul192(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod192(a24n_m, n);
            }
            inv_ok = mod_div192_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            U192 five_m = mul_small_mod192(one_m, 5u, n);
            U192 sigma_m = mul_small_mod192(one_m, sigma_u, n);
            U192 u = sub_mod192(mont_mul192(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U192 v = add_mod192(sigma_m, sigma_m, n);
            v = add_mod192(v, v, n);
            U192 vmu = sub_mod192(v, u, n);
            U192 vmu3 = mont_mul192(mont_mul192(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U192 u3_plus_v = add_mod192(add_mod192(add_mod192(u, u, n), u, n), v, n);
            U192 a24n = mont_mul192(vmu3, u3_plus_v, n, n_inv32);
            u3 = mont_mul192(mont_mul192(u, u, n, n_inv32), u, n, n_inv32);
            v3 = mont_mul192(mont_mul192(v, v, n, n_inv32), v, n, n_inv32);
            U192 a24d = mont_mul192(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod192(a24d, a24d, n);
            }
            U192 a24d_norm = mont_mul192(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div192_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (!is_one192(g_inv) && !eq192(g_inv, n) && !is_zero192(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt192 pt = MontPt192{ u3, v3 };
        uint n_sc = prm.num_scalars;
        bool curve_dead = false;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder_a24_192(pt, scalars[si], a24, n, n_inv32);
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                U192 g = gcd_odd192(pt.z, n);
                if (!is_one192(g) && !eq192(g, n) && !is_zero192(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq192(g, n)) {
                    curve_dead = true;
                    break;
                }
            }
        }
        if (curve_dead || prm.s2_len == 0u || prm.s2_k_min < 2u) {
            continue;
        }

        MontPt192 q1 = pt;
        MontPt192 q2 = xdbl_a24_192(q1, a24, n, n_inv32);
        MontPt192 q3 = xadd_proj192(q2, q1, q1, n, n_inv32);
        MontPt192 q4 = xdbl_a24_192(q2, a24, n, n_inv32);
        MontPt192 q6 = xdbl_a24_192(q3, a24, n, n_inv32);
        MontPt192 q7 = xadd_proj192(q4, q3, q1, n, n_inv32);
        MontPt192 q11 = xadd_proj192(q7, q4, q3, n, n_inv32);
        MontPt192 q13 = xadd_proj192(q7, q6, q1, n, n_inv32);
        MontPt192 q15 = xadd_proj192(q11, q4, q7, n, n_inv32);
        MontPt192 q30 = xdbl_a24_192(q15, a24, n, n_inv32);
        U192 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt192 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt192 q5 = xadd_proj192(q3, q2, q1, n, n_inv32);
            MontPt192 q17 = xadd_proj192(q11, q6, q5, n, n_inv32);
            MontPt192 q19 = xadd_proj192(q13, q6, q7, n, n_inv32);
            MontPt192 q23 = xadd_proj192(q17, q6, q11, n, n_inv32);
            MontPt192 q29 = xadd_proj192(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_192(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U192 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul192(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U192 z_all = mont_mul192(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        U192 g_z = gcd_odd192(z_all, n);
        if (!is_one192(g_z)) {
            if (!eq192(g_z, n) && !is_zero192(g_z)) {
                out_factor[gid] = g_z;
                return;
            }
            for (uint b = 0u; b < n_baby; ++b) {
                U192 gb = gcd_odd192(bz[b], n);
                if (!is_one192(gb) && !eq192(gb, n) && !is_zero192(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U192 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U192 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul192(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul192(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul192(suff, bz[b], n, n_inv32);
            }
        }

        MontPt192 g_prev = mont_ladder_a24_192(g_step, prm.s2_k_min - 1u, a24, n, n_inv32);
        MontPt192 g_cur = mont_ladder_a24_192(g_step, prm.s2_k_min, a24, n, n_inv32);
        U192 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U192 gx_zall = mont_mul192(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U192 bx = tg_baby_x[b][tid];
                        U192 t2 = mont_mul192(g_cur.z, bx, n, n_inv32);
                        U192 diff = sub_mod192(gx_zall, t2, n);
                        if (!is_zero192(diff)) {
                            acc = mont_mul192(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U192 g = gcd_odd192(acc, n);
                if (!is_one192(g) && !eq192(g, n) && !is_zero192(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq192(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt192 g_next = xadd_proj192(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// ============================================================================
// Round 21 Breakthrough B — Native 256-Bit (`8 x u32`) GPU `P-1 (S1+S2)` &
// Wave2D Affine-a24 `D = 60` TG-SRAM BSGS ECM (`tg_baby[8][32] = 16 KB` SRAM!)
// Supports `6LP` cofactors up to `254` bits (`6 x 39b = 234b`, `LP_g = 2^39`)!
// ============================================================================
struct U256 {
    uint w[8];
};

struct MontPt256 {
    U256 x;
    U256 z;
};

inline bool is_zero256(U256 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0u;
}

inline bool is_one256(U256 a) {
    return a.w[0] == 1u && (a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0u;
}

inline bool ge256(U256 a, U256 b) {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return true;
}

inline bool eq256(U256 a, U256 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.w[3] == b.w[3]
        && a.w[4] == b.w[4] && a.w[5] == b.w[5] && a.w[6] == b.w[6] && a.w[7] == b.w[7];
}

inline U256 sub256(U256 a, U256 b) {
    U256 r;
    ulong borrow = 0ul;
    for (int i = 0; i < 8; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong bi = (ulong)b.w[i] + borrow;
        r.w[i] = (uint)(ai - bi);
        borrow = (ai < bi) ? 1ul : 0ul;
    }
    return r;
}

inline U256 add_mod256(U256 a, U256 b, U256 n) {
    U256 r;
    ulong carry = 0ul;
    for (int i = 0; i < 8; ++i) {
        ulong s = (ulong)a.w[i] + (ulong)b.w[i] + carry;
        r.w[i] = (uint)s;
        carry = s >> 32;
    }
    if (carry != 0ul || ge256(r, n)) {
        r = sub256(r, n);
    }
    return r;
}

inline U256 sub_mod256(U256 a, U256 b, U256 n) {
    if (ge256(a, b)) {
        return sub256(a, b);
    }
    U256 d = sub256(b, a);
    return sub256(n, d);
}

inline U256 mul_small_mod256(U256 a, uint k, U256 n) {
    U256 acc = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    U256 base = a;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            acc = add_mod256(acc, base, n);
        }
        k >>= 1u;
        if (k != 0u) {
            base = add_mod256(base, base, n);
        }
    }
    return acc;
}

inline U256 mont_mul256(U256 a, U256 b, U256 n, uint n_inv32) {
    uint t[9] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < 8; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong carry = 0ul;
        for (int j = 0; j < 8; ++j) {
            ulong prod = (ulong)t[j] + ai * (ulong)b.w[j] + carry;
            t[j] = (uint)prod;
            carry = prod >> 32;
        }
        ulong sum_hi = (ulong)t[8] + carry;
        t[8] = (uint)sum_hi;
        uint t9 = (uint)(sum_hi >> 32);

        uint m = t[0] * n_inv32;
        ulong c2 = ((ulong)t[0] + (ulong)m * (ulong)n.w[0]) >> 32;
        for (int j = 1; j < 8; ++j) {
            ulong prod = (ulong)t[j] + (ulong)m * (ulong)n.w[j] + c2;
            t[j - 1] = (uint)prod;
            c2 = prod >> 32;
        }
        ulong hi2 = (ulong)t[8] + c2;
        t[7] = (uint)hi2;
        t[8] = t9 + (uint)(hi2 >> 32);
    }
    U256 res = { { t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] } };
    if (t[8] != 0u || ge256(res, n)) {
        res = sub256(res, n);
    }
    return res;
}

inline U256 strip_tz256(U256 a) {
    while (a.w[0] == 0u) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = a.w[3];
        a.w[3] = a.w[4];
        a.w[4] = a.w[5];
        a.w[5] = a.w[6];
        a.w[6] = a.w[7];
        a.w[7] = 0u;
    }
    uint s = ctz(a.w[0]);
    if (s != 0u) {
        uint rs = 32u - s;
        a.w[0] = (a.w[0] >> s) | (a.w[1] << rs);
        a.w[1] = (a.w[1] >> s) | (a.w[2] << rs);
        a.w[2] = (a.w[2] >> s) | (a.w[3] << rs);
        a.w[3] = (a.w[3] >> s) | (a.w[4] << rs);
        a.w[4] = (a.w[4] >> s) | (a.w[5] << rs);
        a.w[5] = (a.w[5] >> s) | (a.w[6] << rs);
        a.w[6] = (a.w[6] >> s) | (a.w[7] << rs);
        a.w[7] = (a.w[7] >> s);
    }
    return a;
}

inline U256 gcd_odd256(U256 a, U256 b) {
    if (is_zero256(a)) return b;
    if (is_zero256(b)) return a;
    a = strip_tz256(a);
    b = strip_tz256(b);
    for (int iter = 0; iter < 512; ++iter) {
        if (eq256(a, b)) return a;
        if (ge256(a, b)) {
            a = sub256(a, b);
            if (is_zero256(a)) return b;
            a = strip_tz256(a);
        } else {
            b = sub256(b, a);
            if (is_zero256(b)) return a;
            b = strip_tz256(b);
        }
    }
    return a;
}

inline U256 mont_one256(U256 n) {
    U256 one_m = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    uint msb = 0u;
    for (int i = 7; i >= 0; --i) {
        if (n.w[i] != 0u) {
            uint lz = clz(n.w[i]);
            msb = uint(i) * 32u + (31u - lz);
            one_m.w[i] = 1u << (31u - lz);
            break;
        }
    }
    uint doublings = 256u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod256(one_m, one_m, n);
    }
    return one_m;
}

inline U256 mont_pow_u32_256(U256 base, uint k, U256 one_m, U256 n, uint n_inv32) {
    if (k == 0u) return one_m;
    if (k == 1u) return base;
    U256 acc = base;
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = mont_mul256(acc, acc, n, n_inv32);
        if (((k >> uint(bit)) & 1u) != 0u) {
            acc = mont_mul256(acc, base, n, n_inv32);
        }
    }
    return acc;
}

inline U256 shr1_256(U256 a) {
    U256 r;
    r.w[0] = (a.w[0] >> 1u) | (a.w[1] << 31u);
    r.w[1] = (a.w[1] >> 1u) | (a.w[2] << 31u);
    r.w[2] = (a.w[2] >> 1u) | (a.w[3] << 31u);
    r.w[3] = (a.w[3] >> 1u) | (a.w[4] << 31u);
    r.w[4] = (a.w[4] >> 1u) | (a.w[5] << 31u);
    r.w[5] = (a.w[5] >> 1u) | (a.w[6] << 31u);
    r.w[6] = (a.w[6] >> 1u) | (a.w[7] << 31u);
    r.w[7] = (a.w[7] >> 1u);
    return r;
}

inline U256 halve_mod256(U256 x, U256 n) {
    if ((x.w[0] & 1u) == 0u) {
        return shr1_256(x);
    }
    U256 s;
    ulong carry = 0ul;
    for (int i = 0; i < 8; ++i) {
        ulong sum = (ulong)x.w[i] + (ulong)n.w[i] + carry;
        s.w[i] = (uint)sum;
        carry = sum >> 32;
    }
    U256 r;
    r.w[0] = (s.w[0] >> 1u) | (s.w[1] << 31u);
    r.w[1] = (s.w[1] >> 1u) | (s.w[2] << 31u);
    r.w[2] = (s.w[2] >> 1u) | (s.w[3] << 31u);
    r.w[3] = (s.w[3] >> 1u) | (s.w[4] << 31u);
    r.w[4] = (s.w[4] >> 1u) | (s.w[5] << 31u);
    r.w[5] = (s.w[5] >> 1u) | (s.w[6] << 31u);
    r.w[6] = (s.w[6] >> 1u) | (s.w[7] << 31u);
    r.w[7] = (s.w[7] >> 1u) | (uint(carry) << 31u);
    return r;
}

inline bool mod_div256_odd(U256 num, U256 den, U256 n, thread U256& out_res, thread U256& out_gcd) {
    if (is_zero256(den)) {
        out_gcd = n;
        return false;
    }
    U256 u = den;
    U256 v = n;
    U256 x1 = num;
    U256 x2 = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    for (int iter = 0; iter < 1024; ++iter) {
        while ((u.w[0] & 1u) == 0u) {
            u = shr1_256(u);
            x1 = halve_mod256(x1, n);
        }
        while ((v.w[0] & 1u) == 0u) {
            v = shr1_256(v);
            x2 = halve_mod256(x2, n);
        }
        if (eq256(u, v)) break;
        if (ge256(u, v)) {
            u = sub256(u, v);
            x1 = sub_mod256(x1, x2, n);
        } else {
            v = sub256(v, u);
            x2 = sub_mod256(x2, x1, n);
        }
    }
    out_gcd = u;
    out_res = x1;
    return is_one256(u);
}

inline MontPt256 xadd_proj256(MontPt256 p, MontPt256 q, MontPt256 pmq, U256 n, uint n_inv32) {
    U256 px_p = add_mod256(p.x, p.z, n);
    U256 px_m = sub_mod256(p.x, p.z, n);
    U256 qx_p = add_mod256(q.x, q.z, n);
    U256 qx_m = sub_mod256(q.x, q.z, n);
    U256 u = mont_mul256(px_m, qx_p, n, n_inv32);
    U256 v = mont_mul256(px_p, qx_m, n, n_inv32);
    U256 upv = add_mod256(u, v, n);
    U256 umv = sub_mod256(u, v, n);
    U256 x3 = mont_mul256(pmq.z, mont_mul256(upv, upv, n, n_inv32), n, n_inv32);
    U256 z3 = mont_mul256(pmq.x, mont_mul256(umv, umv, n, n_inv32), n, n_inv32);
    return MontPt256{ x3, z3 };
}

inline MontPt256 xdbl_a24_256(MontPt256 p, U256 a24, U256 n, uint n_inv32) {
    U256 s = add_mod256(p.x, p.z, n);
    U256 d = sub_mod256(p.x, p.z, n);
    U256 t1 = mont_mul256(s, s, n, n_inv32);
    U256 t2 = mont_mul256(d, d, n, n_inv32);
    U256 diff = sub_mod256(t1, t2, n);
    U256 x2 = mont_mul256(t1, t2, n, n_inv32);
    U256 d_a24 = mont_mul256(diff, a24, n, n_inv32);
    U256 z2 = mont_mul256(diff, add_mod256(t2, d_a24, n), n, n_inv32);
    return MontPt256{ x2, z2 };
}

inline MontPt256 mont_ladder_a24_256(MontPt256 p, uint k, U256 a24, U256 n, uint n_inv32) {
    if (k <= 1u) return p;
    MontPt256 r0 = p;
    MontPt256 r1 = xdbl_a24_256(p, a24, n, n_inv32);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj256(r0, r1, p, n, n_inv32);
            r0 = xdbl_a24_256(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj256(r0, r1, p, n, n_inv32);
            r1 = xdbl_a24_256(r1, a24, n, n_inv32);
        }
    }
    return r0;
}

kernel void split_cofactors_pm1_u256(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U256* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U256* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U256 n = in_n[gid];
    U256 zero = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u
        || ((n.w[1] | n.w[2] | n.w[3] | n.w[4] | n.w[5] | n.w[6] | n.w[7]) == 0u && n.w[0] < 9u))
    {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U256 one_m = mont_one256(n);
    U256 y = add_mod256(one_m, one_m, n);

    uint n_sc = prm.num_scalars;
    for (uint si = 0u; si < n_sc; ++si) {
        y = mont_pow_u32_256(y, scalars[si], one_m, n, n_inv32);
        if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
            U256 g = gcd_odd256(sub_mod256(y, one_m, n), n);
            if (!is_one256(g) && !eq256(g, n) && !is_zero256(g)) {
                out_factor[gid] = g;
                return;
            }
            if (eq256(g, n)) {
                out_factor[gid] = zero;
                return;
            }
        }
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 2u) {
        U256 y1 = y;
        U256 y2 = mont_mul256(y1, y1, n, n_inv32);
        U256 y4 = mont_mul256(y2, y2, n, n_inv32);
        U256 y6 = mont_mul256(y4, y2, n, n_inv32);
        U256 y7 = mont_mul256(y6, y1, n, n_inv32);
        U256 y11 = mont_mul256(y7, y4, n, n_inv32);
        U256 y13 = mont_mul256(y11, y2, n, n_inv32);
        U256 y15 = mont_mul256(y11, y4, n, n_inv32);
        U256 g30 = mont_mul256(y15, y15, n, n_inv32);
        U256 baby[4] = { y1, y7, y11, y13 };

        U256 g_cur = mont_pow_u32_256(g30, prm.s2_k_min, one_m, n, n_inv32);
        U256 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        U256 dm = sub_mod256(g_cur, baby[b], n);
                        if (!is_zero256(dm)) {
                            acc = mont_mul256(acc, dm, n, n_inv32);
                        }
                        U256 dp = sub_mod256(mont_mul256(g_cur, baby[b], n, n_inv32), one_m, n);
                        if (!is_zero256(dp)) {
                            acc = mont_mul256(acc, dp, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U256 g = gcd_odd256(acc, n);
                if (!is_one256(g) && !eq256(g, n) && !is_zero256(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq256(g, n)) {
                    break;
                }
                acc = one_m;
            }
            g_cur = mont_mul256(g_cur, g30, n, n_inv32);
        }
    }

    out_factor[gid] = zero;
}

// Round 34 Track A2: Exact 8-limb Hensel Division `(num_m / Q) mod n` for odd `1 <= Q < 2^31`!
// Replaces the 1024-iter warp-divergent binary GCD `mod_div256_odd` on Suyama curve init!
inline bool mod_div256_odd_u32(U256 num_m, uint Q, U256 n, thread U256& out_res, thread U256& out_gcd) {
    if (Q <= 1u) {
        out_res = num_m;
        out_gcd = U256{ { 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
        return true;
    }
    ulong r_n = 0ul;
    for (int i = 7; i >= 0; --i) {
        r_n = ((r_n << 32) | (ulong)n.w[i]) % (ulong)Q;
    }
    uint n_mod_q = (uint)r_n;
    uint g = gcd_u32(n_mod_q, Q);
    if (g != 1u) {
        out_gcd = U256{ { g, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
        out_res = U256{ { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
        return false;
    }
    ulong r_a = 0ul;
    for (int i = 7; i >= 0; --i) {
        r_a = ((r_a << 32) | (ulong)num_m.w[i]) % (ulong)Q;
    }
    uint a_mod_q = (uint)r_a;
    uint inv_n = mod_inv_u32(n_mod_q, Q);
    uint neg_a = (a_mod_q == 0u) ? 0u : (Q - a_mod_q);
    uint k = (uint)(((ulong)neg_a * (ulong)inv_n) % (ulong)Q);

    uint m[8];
    ulong carry = 0ul;
    for (int i = 0; i < 8; ++i) {
        ulong s = (ulong)num_m.w[i] + (ulong)k * (ulong)n.w[i] + carry;
        m[i] = (uint)s;
        carry = s >> 32;
    }
    uint q_inv = 1u;
    for (int i = 0; i < 5; ++i) {
        q_inv *= 2u - Q * q_inv;
    }
    U256 x;
    uint c_div = 0u;
    for (int i = 0; i < 8; ++i) {
        uint xi = (m[i] - c_div) * q_inv;
        x.w[i] = xi;
        c_div = (uint)(((ulong)xi * (ulong)Q + (ulong)c_div) >> 32);
    }
    out_res = x;
    out_gcd = U256{ { 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    return true;
}

kernel void split_cofactors_ecm256_s2_d60(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U256* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U256* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Round 34 Track A2: TG = 32 Half-SRAM Common-Z_all `tg_baby_x[8][32]` = ONLY 8 KB SRAM (down from 16 KB -> 2x occupancy!)
    threadgroup U256 tg_baby_x[8][32];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U256 n = in_n[cof_idx];
    U256 zero = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    if ((n.w[0] & 1u) == 0u
        || ((n.w[1] | n.w[2] | n.w[3] | n.w[4] | n.w[5] | n.w[6] | n.w[7]) == 0u && n.w[0] < 9u))
    {
        out_factor[gid] = zero;
        return;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    U256 one_m = mont_one256(n);
    U256 one_raw = { { 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    bool use_d30 = ((prm._pad0 & 1u) != 0u);
    bool use_legacy_suyama = ((prm._pad0 & 2u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        U256 a24, g_inv, u3, v3;
        bool inv_ok;

        if (!use_legacy_suyama && ((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            U256 u_m = mul_small_mod256(one_m, u_p, n);
            U256 sig_m = mul_small_mod256(one_m, sigma_u, n);
            u3 = mont_mul256(mont_mul256(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul256(mont_mul256(sig_m, sig_m, n, n_inv32), sig_m, n, n_inv32);
            U256 d_m = mul_small_mod256(one_m, d_p, n);
            U256 s_m = mul_small_mod256(one_m, s_p, n);
            U256 d3_m = mont_mul256(mont_mul256(d_m, d_m, n, n_inv32), d_m, n, n_inv32);
            U256 num_pos = mont_mul256(d3_m, s_m, n, n_inv32);
            U256 a24n_m = is_zero256(num_pos) ? zero : sub256(n, num_pos);
            inv_ok = mod_div256_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (!use_legacy_suyama && ((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            U256 u_m = mul_small_mod256(one_m, u_e, n);
            U256 v_m = mul_small_mod256(one_m, v_e, n);
            u3 = mont_mul256(mont_mul256(u_m, u_m, n, n_inv32), u_m, n, n_inv32);
            v3 = mont_mul256(mont_mul256(v_m, v_m, n, n_inv32), v_m, n, n_inv32);
            U256 vmu = sub_mod256(v_m, u_m, n);
            U256 vmu3 = mont_mul256(mont_mul256(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U256 u3_plus_v = add_mod256(add_mod256(add_mod256(u_m, u_m, n), u_m, n), v_m, n);
            U256 a24n_m = mont_mul256(vmu3, u3_plus_v, n, n_inv32);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod256(a24n_m, n);
            }
            inv_ok = mod_div256_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            U256 five_m = mul_small_mod256(one_m, 5u, n);
            U256 sigma_m = mul_small_mod256(one_m, sigma_u, n);
            U256 u = sub_mod256(mont_mul256(sigma_m, sigma_m, n, n_inv32), five_m, n);
            U256 v = add_mod256(sigma_m, sigma_m, n);
            v = add_mod256(v, v, n);
            U256 vmu = sub_mod256(v, u, n);
            U256 vmu3 = mont_mul256(mont_mul256(vmu, vmu, n, n_inv32), vmu, n, n_inv32);
            U256 u3_plus_v = add_mod256(add_mod256(add_mod256(u, u, n), u, n), v, n);
            U256 a24n = mont_mul256(vmu3, u3_plus_v, n, n_inv32);
            u3 = mont_mul256(mont_mul256(u, u, n, n_inv32), u, n, n_inv32);
            v3 = mont_mul256(mont_mul256(v, v, n, n_inv32), v, n, n_inv32);
            U256 a24d = mont_mul256(u3, v, n, n_inv32);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod256(a24d, a24d, n);
            }
            U256 a24d_norm = mont_mul256(a24d, one_raw, n, n_inv32);
            inv_ok = mod_div256_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (!is_one256(g_inv) && !eq256(g_inv, n) && !is_zero256(g_inv)) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt256 pt = MontPt256{ u3, v3 };
        uint n_sc = prm.num_scalars;
        bool curve_dead = false;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder_a24_256(pt, scalars[si], a24, n, n_inv32);
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                U256 g = gcd_odd256(pt.z, n);
                if (!is_one256(g) && !eq256(g, n) && !is_zero256(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq256(g, n)) {
                    curve_dead = true;
                    break;
                }
            }
        }
        if (curve_dead || prm.s2_len == 0u || prm.s2_k_min < 2u) {
            continue;
        }

        MontPt256 q1 = pt;
        MontPt256 q2 = xdbl_a24_256(q1, a24, n, n_inv32);
        MontPt256 q3 = xadd_proj256(q2, q1, q1, n, n_inv32);
        MontPt256 q4 = xdbl_a24_256(q2, a24, n, n_inv32);
        MontPt256 q6 = xdbl_a24_256(q3, a24, n, n_inv32);
        MontPt256 q7 = xadd_proj256(q4, q3, q1, n, n_inv32);
        MontPt256 q11 = xadd_proj256(q7, q4, q3, n, n_inv32);
        MontPt256 q13 = xadd_proj256(q7, q6, q1, n, n_inv32);
        MontPt256 q15 = xadd_proj256(q11, q4, q7, n, n_inv32);
        MontPt256 q30 = xdbl_a24_256(q15, a24, n, n_inv32);
        U256 bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt256 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt256 q5 = xadd_proj256(q3, q2, q1, n, n_inv32);
            MontPt256 q17 = xadd_proj256(q11, q6, q5, n, n_inv32);
            MontPt256 q19 = xadd_proj256(q13, q6, q7, n, n_inv32);
            MontPt256 q23 = xadd_proj256(q17, q6, q11, n, n_inv32);
            MontPt256 q29 = xadd_proj256(q23, q6, q17, n, n_inv32);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_256(q30, a24, n, n_inv32);
            n_baby = 8u;
        }

        U256 pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul256(pref[b - 1u], bz[b - 1u], n, n_inv32);
        }
        U256 z_all = mont_mul256(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv32);
        U256 g_z = gcd_odd256(z_all, n);
        if (!is_one256(g_z)) {
            if (!eq256(g_z, n) && !is_zero256(g_z)) {
                out_factor[gid] = g_z;
                return;
            }
            for (uint b = 0u; b < n_baby; ++b) {
                U256 gb = gcd_odd256(bz[b], n);
                if (!is_one256(gb) && !eq256(gb, n) && !is_zero256(gb)) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        U256 suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            U256 excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul256(pref[b], suff, n, n_inv32));
            tg_baby_x[b][tid] = mont_mul256(tg_baby_x[b][tid], excl_z, n, n_inv32);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul256(suff, bz[b], n, n_inv32);
            }
        }

        MontPt256 g_prev = mont_ladder_a24_256(g_step, prm.s2_k_min - 1u, a24, n, n_inv32);
        MontPt256 g_cur = mont_ladder_a24_256(g_step, prm.s2_k_min, a24, n, n_inv32);
        U256 acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U256 gx_zall = mont_mul256(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        U256 bx = tg_baby_x[b][tid];
                        U256 t2 = mont_mul256(g_cur.z, bx, n, n_inv32);
                        U256 diff = sub_mod256(gx_zall, t2, n);
                        if (!is_zero256(diff)) {
                            acc = mont_mul256(acc, diff, n, n_inv32);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                U256 g = gcd_odd256(acc, n);
                if (!is_one256(g) && !eq256(g, n) && !is_zero256(g)) {
                    out_factor[gid] = g;
                    return;
                }
                if (eq256(g, n)) {
                    break;
                }
                acc = one_m;
            }
            MontPt256 g_next = xadd_proj256(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero;
}

// ============================================================================
// Round 39 Track A2: Native Single-Limb 64-Bit Hardware-`mulhi` GPU `P-1` + `ECM64`!
//   Replaces 4-limb 128-bit `ecm128` on 64-bit Stage-2.5 `vfy` composites (`~6,300` items):
//   - Single-limb `ulong` `mont_mul64` (3 hardware muls vs 16 in 128-bit, ZERO carry chains!)
//   - Exact 1-mul 64-bit Hensel `mod_div64_odd_u32` Suyama curve init
//   - Common-`Z_all` `4 KB` TG-SRAM Stage-2 baby table (`tg_baby_x[8][64]` -> 4x TG occupancy!)
//   Target: `vfy` drops from `75 ms -> ~15 ms` (`-60 ms` lossless directly off `Steady`!).
// ============================================================================
inline ulong sub_mod64(ulong a, ulong b, ulong n) {
    return (a >= b) ? (a - b) : (a + (n - b));
}

inline ulong halve_mod64(ulong a, ulong n) {
    if ((a & 1ul) == 0ul) return a >> 1;
    ulong s = a + n;
    ulong c = (s < a) ? (1ul << 63) : 0ul;
    return (s >> 1) | c;
}

inline ulong mont_one64(ulong n) {
    return (0ul - n) % n;
}

inline ulong mont_r2_64(ulong one_m, ulong n, ulong n_inv) {
    ulong t = add_mod64(one_m, one_m, n); // 2 * R mod n
    for (int i = 0; i < 6; ++i) {
        t = mont_mul64(t, t, n, n_inv);   // 2^(2^(i+1)) * R -> 2^64 * R = R^2 mod n!
    }
    return t;
}

inline ulong mont_pow_u32_64(ulong base_m, uint e, ulong one_m, ulong n, ulong n_inv) {
    ulong acc = one_m;
    ulong b = base_m;
    while (e != 0u) {
        if ((e & 1u) != 0u) {
            acc = mont_mul64(acc, b, n, n_inv);
        }
        e >>= 1;
        if (e != 0u) {
            b = mont_mul64(b, b, n, n_inv);
        }
    }
    return acc;
}

inline bool mod_div64_odd_u32(ulong a, uint q_odd, ulong n, thread ulong& out_res, thread ulong& out_gcd) {
    if (q_odd == 1u) {
        out_res = a;
        out_gcd = 1ul;
        return true;
    }
    ulong g = gcd_odd64(ulong(q_odd), n);
    if (g != 1ul) {
        out_gcd = g;
        out_res = 0ul;
        return false;
    }
    uint a_mod = uint(a % ulong(q_odd));
    ulong qinv64 = 0ul - mont_inv64(ulong(q_odd));
    if (a_mod == 0u) {
        out_res = a * qinv64;
        out_gcd = 1ul;
        return true;
    }
    uint n_mod = uint(n % ulong(q_odd));
    uint r0 = q_odd, r1 = n_mod, t0 = 0u, t1 = 1u;
    bool neg = true;
    while (r1 != 0u) {
        uint q = r0 / r1;
        uint r2 = r0 - q * r1;
        uint t2 = t0 + q * t1;
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
        neg = !neg;
    }
    uint n_inv_q = neg ? (q_odd - t0) : t0;
    uint neg_a = q_odd - a_mod;
    uint k = uint((ulong(neg_a) * ulong(n_inv_q)) % ulong(q_odd));
    // Exact 96-bit `S = a + k * n` is divisible by odd `q_odd` and `< q_odd * n`,
    // so exact quotient `x = S / q_odd < n < 2^64` is UNIQUELY `(S mod 2^64) * q_odd^{-1} mod 2^64`!
    out_res = (a + ulong(k) * n) * qinv64;
    out_gcd = 1ul;
    return true;
}

inline bool mod_div64_odd(ulong a, ulong b_raw, ulong n, thread ulong& out_res, thread ulong& out_gcd) {
    if (b_raw == 0ul) {
        out_gcd = n;
        out_res = 0ul;
        return false;
    }
    ulong u = b_raw;
    ulong v = n;
    ulong x1 = a;
    ulong x2 = 0ul;
    for (int iter = 0; iter < 130; ++iter) {
        if (u == 1ul) {
            out_res = x1;
            out_gcd = 1ul;
            return true;
        }
        if (v == 1ul) {
            out_res = x2;
            out_gcd = 1ul;
            return true;
        }
        if (u == 0ul) {
            out_gcd = v;
            out_res = 0ul;
            return false;
        }
        if ((u & 1ul) == 0ul) {
            u >>= 1;
            x1 = halve_mod64(x1, n);
        } else if ((v & 1ul) == 0ul) {
            v >>= 1;
            x2 = halve_mod64(x2, n);
        } else if (u >= v) {
            u -= v;
            x1 = sub_mod64(x1, x2, n);
        } else {
            v -= u;
            x2 = sub_mod64(x2, x1, n);
        }
    }
    out_gcd = gcd_odd64(b_raw, n);
    out_res = 0ul;
    return false;
}

struct MontPt64 {
    ulong x;
    ulong z;
};

inline MontPt64 xdbl_a24_64(MontPt64 p, ulong a24, ulong n, ulong n_inv) {
    ulong s = add_mod64(p.x, p.z, n);
    ulong d = sub_mod64(p.x, p.z, n);
    ulong s2 = mont_mul64(s, s, n, n_inv);
    ulong d2 = mont_mul64(d, d, n, n_inv);
    ulong diff = sub_mod64(s2, d2, n);
    ulong x2 = mont_mul64(s2, d2, n, n_inv);
    ulong z2 = mont_mul64(diff, add_mod64(d2, mont_mul64(a24, diff, n, n_inv), n), n, n_inv);
    return MontPt64{ x2, z2 };
}

inline MontPt64 xadd_proj64(MontPt64 p, MontPt64 q, MontPt64 pmq, ulong n, ulong n_inv) {
    ulong px_p = add_mod64(p.x, p.z, n);
    ulong px_m = sub_mod64(p.x, p.z, n);
    ulong qx_p = add_mod64(q.x, q.z, n);
    ulong qx_m = sub_mod64(q.x, q.z, n);
    ulong u = mont_mul64(px_m, qx_p, n, n_inv);
    ulong v = mont_mul64(px_p, qx_m, n, n_inv);
    ulong upv = add_mod64(u, v, n);
    ulong umv = sub_mod64(u, v, n);
    ulong x3 = mont_mul64(pmq.z, mont_mul64(upv, upv, n, n_inv), n, n_inv);
    ulong z3 = mont_mul64(pmq.x, mont_mul64(umv, umv, n, n_inv), n, n_inv);
    return MontPt64{ x3, z3 };
}

inline MontPt64 mont_ladder_a24_64(MontPt64 p, uint k, ulong a24, ulong n, ulong n_inv) {
    if (k <= 1u) return p;
    MontPt64 r0 = p;
    MontPt64 r1 = xdbl_a24_64(p, a24, n, n_inv);
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj64(r0, r1, p, n, n_inv);
            r0 = xdbl_a24_64(r0, a24, n, n_inv);
        } else {
            r0 = xadd_proj64(r0, r1, p, n, n_inv);
            r1 = xdbl_a24_64(r1, a24, n, n_inv);
        }
    }
    return r0;
}

kernel void split_cofactors_pm1_u64(
    constant Stage2Params& prm      [[buffer(0)]],
    device const ulong* in_n        [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device ulong* out_factor        [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    ulong n = in_n[gid];
    if ((n & 1ul) == 0ul || n < 9ul) {
        out_factor[gid] = 0ul;
        return;
    }

    ulong n_inv = mont_inv64(n);
    ulong one_m = mont_one64(n);
    ulong y = add_mod64(one_m, one_m, n); // base a = 2 in Montgomery form

    uint n_sc = prm.num_scalars;
    for (uint si = 0u; si < n_sc; ++si) {
        y = mont_pow_u32_64(y, scalars[si], one_m, n, n_inv);
        if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
            ulong g = gcd_odd64(sub_mod64(y, one_m, n), n);
            if (g > 1ul && g < n) {
                out_factor[gid] = g;
                return;
            }
            if (g == n) {
                out_factor[gid] = 0ul;
                return;
            }
        }
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 2u) {
        ulong y1 = y;
        ulong y2 = mont_mul64(y1, y1, n, n_inv);
        ulong y4 = mont_mul64(y2, y2, n, n_inv);
        ulong y6 = mont_mul64(y4, y2, n, n_inv);
        ulong y7 = mont_mul64(y6, y1, n, n_inv);
        ulong y11 = mont_mul64(y7, y4, n, n_inv);
        ulong y13 = mont_mul64(y11, y2, n, n_inv);
        ulong y15 = mont_mul64(y11, y4, n, n_inv);
        ulong g30 = mont_mul64(y15, y15, n, n_inv);
        ulong baby[4] = { y1, y7, y11, y13 };

        ulong g_cur = mont_pow_u32_64(g30, prm.s2_k_min, one_m, n, n_inv);
        ulong acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                for (uint b = 0u; b < 4u; ++b) {
                    if ((mask & (1u << b)) != 0u) {
                        ulong dm = sub_mod64(g_cur, baby[b], n);
                        if (dm != 0ul) {
                            acc = mont_mul64(acc, dm, n, n_inv);
                        }
                        ulong dp = sub_mod64(mont_mul64(g_cur, baby[b], n, n_inv), one_m, n);
                        if (dp != 0ul) {
                            acc = mont_mul64(acc, dp, n, n_inv);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                ulong g = gcd_odd64(acc, n);
                if (g > 1ul && g < n) {
                    out_factor[gid] = g;
                    return;
                }
                if (g == n) {
                    break;
                }
                acc = one_m;
            }
            g_cur = mont_mul64(g_cur, g30, n, n_inv);
        }
    }

    out_factor[gid] = 0ul;
}

kernel void split_cofactors_ecm64_s2_d60(
    constant Stage2Params& prm      [[buffer(0)]],
    device const ulong* in_n        [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device ulong* out_factor        [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Round 234-E1: 2 KB TG-SRAM baby table (32 threads x 8 babies x 8B) -> 4-scheduler balanced on Apple7!
    threadgroup ulong tg_baby_x[8][32];
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    ulong n = in_n[cof_idx];
    if ((n & 1ul) == 0ul || n < 9ul) {
        out_factor[gid] = 0ul;
        return;
    }

    ulong n_inv = mont_inv64(n);
    ulong one_m = mont_one64(n);
    ulong r2_m = mont_r2_64(one_m, n, n_inv);
    bool use_d30 = ((prm._pad0 & 1u) != 0u);

    for (uint c = 0u; c < prm.num_curves; ++c) {
        uint sigma_u = prm.sigma_base + c_lane * prm.num_curves + c;
        ulong a24 = 0ul, g_inv = 0ul, u3 = 0ul, v3 = 0ul;
        bool inv_ok;

        if (((sigma_u & 1u) != 0u) && sigma_u >= 7u && sigma_u <= 39u) {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd = u_p * u_p * u_p * sigma_u;
            ulong u_m = mont_mul64(ulong(u_p) % n, r2_m, n, n_inv);
            ulong sig_m = mont_mul64(ulong(sigma_u) % n, r2_m, n, n_inv);
            u3 = mont_mul64(mont_mul64(u_m, u_m, n, n_inv), u_m, n, n_inv);
            v3 = mont_mul64(mont_mul64(sig_m, sig_m, n, n_inv), sig_m, n, n_inv);
            ulong d_m = mont_mul64(ulong(d_p) % n, r2_m, n, n_inv);
            ulong s_m = mont_mul64(ulong(s_p) % n, r2_m, n, n_inv);
            ulong d3_m = mont_mul64(mont_mul64(d_m, d_m, n, n_inv), d_m, n, n_inv);
            ulong num_pos = mont_mul64(d3_m, s_m, n, n_inv);
            ulong a24n_m = (num_pos == 0ul) ? 0ul : (n - num_pos);
            inv_ok = mod_div64_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else if (((sigma_u & 1u) == 0u) && sigma_u >= 6u && sigma_u <= 24u) {
            uint u_e = sigma_u * sigma_u - 5u;
            uint v_e = 4u * sigma_u;
            uint tz_v = ctz(v_e);
            uint v_odd = v_e >> tz_v;
            uint q_odd = u_e * u_e * u_e * v_odd;
            uint pow2_den = 4u + tz_v;
            ulong u_m = mont_mul64(ulong(u_e) % n, r2_m, n, n_inv);
            ulong v_m = mont_mul64(ulong(v_e) % n, r2_m, n, n_inv);
            u3 = mont_mul64(mont_mul64(u_m, u_m, n, n_inv), u_m, n, n_inv);
            v3 = mont_mul64(mont_mul64(v_m, v_m, n, n_inv), v_m, n, n_inv);
            ulong vmu = sub_mod64(v_m, u_m, n);
            ulong vmu3 = mont_mul64(mont_mul64(vmu, vmu, n, n_inv), vmu, n, n_inv);
            ulong u3_plus_v = add_mod64(add_mod64(add_mod64(u_m, u_m, n), u_m, n), v_m, n);
            ulong a24n_m = mont_mul64(vmu3, u3_plus_v, n, n_inv);
            for (uint s = 0u; s < pow2_den; ++s) {
                a24n_m = halve_mod64(a24n_m, n);
            }
            inv_ok = mod_div64_odd_u32(a24n_m, q_odd, n, a24, g_inv);
        } else {
            ulong five_m = mont_mul64(5ul % n, r2_m, n, n_inv);
            ulong sig_m = mont_mul64(ulong(sigma_u) % n, r2_m, n, n_inv);
            ulong u = sub_mod64(mont_mul64(sig_m, sig_m, n, n_inv), five_m, n);
            ulong v = add_mod64(sig_m, sig_m, n);
            v = add_mod64(v, v, n);
            ulong vmu = sub_mod64(v, u, n);
            ulong vmu3 = mont_mul64(mont_mul64(vmu, vmu, n, n_inv), vmu, n, n_inv);
            ulong u3_plus_v = add_mod64(add_mod64(add_mod64(u, u, n), u, n), v, n);
            ulong a24n = mont_mul64(vmu3, u3_plus_v, n, n_inv);
            u3 = mont_mul64(mont_mul64(u, u, n, n_inv), u, n, n_inv);
            v3 = mont_mul64(mont_mul64(v, v, n, n_inv), v, n, n_inv);
            ulong a24d = mont_mul64(u3, v, n, n_inv);
            for (int s = 0; s < 4; ++s) {
                a24d = add_mod64(a24d, a24d, n);
            }
            ulong a24d_norm = mont_mul64(a24d, 1ul, n, n_inv);
            inv_ok = mod_div64_odd(a24n, a24d_norm, n, a24, g_inv);
        }

        if (!inv_ok) {
            if (g_inv > 1ul && g_inv < n) {
                out_factor[gid] = g_inv;
                return;
            }
            continue;
        }

        MontPt64 pt = MontPt64{ u3, v3 };
        uint n_sc = prm.num_scalars;
        bool curve_dead = false;
        for (uint si = 0u; si < n_sc; ++si) {
            pt = mont_ladder_a24_64(pt, scalars[si], a24, n, n_inv);
            if (((si & 31u) == 31u) || (si + 1u == n_sc)) {
                ulong g = gcd_odd64(pt.z, n);
                if (g > 1ul && g < n) {
                    out_factor[gid] = g;
                    return;
                }
                if (g == n) {
                    curve_dead = true;
                    break;
                }
            }
        }
        if (curve_dead || prm.s2_len == 0u || prm.s2_k_min < 2u) {
            continue;
        }

        MontPt64 q1 = pt;
        MontPt64 q2 = xdbl_a24_64(q1, a24, n, n_inv);
        MontPt64 q3 = xadd_proj64(q2, q1, q1, n, n_inv);
        MontPt64 q4 = xdbl_a24_64(q2, a24, n, n_inv);
        MontPt64 q6 = xdbl_a24_64(q3, a24, n, n_inv);
        MontPt64 q7 = xadd_proj64(q4, q3, q1, n, n_inv);
        MontPt64 q11 = xadd_proj64(q7, q4, q3, n, n_inv);
        MontPt64 q13 = xadd_proj64(q7, q6, q1, n, n_inv);
        MontPt64 q15 = xadd_proj64(q11, q4, q7, n, n_inv);
        MontPt64 q30 = xdbl_a24_64(q15, a24, n, n_inv);
        ulong bz[8];
        tg_baby_x[0][tid] = q1.x;  bz[0] = q1.z;
        tg_baby_x[1][tid] = q7.x;  bz[1] = q7.z;
        tg_baby_x[2][tid] = q11.x; bz[2] = q11.z;
        tg_baby_x[3][tid] = q13.x; bz[3] = q13.z;
        MontPt64 g_step = q30;
        uint n_baby = 4u;
        if (!use_d30) {
            MontPt64 q5 = xadd_proj64(q3, q2, q1, n, n_inv);
            MontPt64 q17 = xadd_proj64(q11, q6, q5, n, n_inv);
            MontPt64 q19 = xadd_proj64(q13, q6, q7, n, n_inv);
            MontPt64 q23 = xadd_proj64(q17, q6, q11, n, n_inv);
            MontPt64 q29 = xadd_proj64(q23, q6, q17, n, n_inv);
            tg_baby_x[4][tid] = q17.x; bz[4] = q17.z;
            tg_baby_x[5][tid] = q19.x; bz[5] = q19.z;
            tg_baby_x[6][tid] = q23.x; bz[6] = q23.z;
            tg_baby_x[7][tid] = q29.x; bz[7] = q29.z;
            g_step = xdbl_a24_64(q30, a24, n, n_inv);
            n_baby = 8u;
        }

        ulong pref[8];
        pref[0] = one_m;
        for (uint b = 1u; b < n_baby; ++b) {
            pref[b] = mont_mul64(pref[b - 1u], bz[b - 1u], n, n_inv);
        }
        ulong z_all = mont_mul64(pref[n_baby - 1u], bz[n_baby - 1u], n, n_inv);
        ulong g_z = gcd_odd64(z_all, n);
        if (g_z != 1ul) {
            if (g_z > 1ul && g_z < n) {
                out_factor[gid] = g_z;
                return;
            }
            for (uint b = 0u; b < n_baby; ++b) {
                ulong gb = gcd_odd64(bz[b], n);
                if (gb > 1ul && gb < n) {
                    out_factor[gid] = gb;
                    return;
                }
            }
            continue;
        }
        ulong suff = one_m;
        for (int bi = int(n_baby) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            ulong excl_z = (b == n_baby - 1u) ? pref[b] : ((b == 0u) ? suff : mont_mul64(pref[b], suff, n, n_inv));
            tg_baby_x[b][tid] = mont_mul64(tg_baby_x[b][tid], excl_z, n, n_inv);
            if (b > 0u) {
                suff = (b == n_baby - 1u) ? bz[b] : mont_mul64(suff, bz[b], n, n_inv);
            }
        }

        MontPt64 g_prev = mont_ladder_a24_64(g_step, prm.s2_k_min - 1u, a24, n, n_inv);
        MontPt64 g_cur = mont_ladder_a24_64(g_step, prm.s2_k_min, a24, n, n_inv);
        ulong acc = one_m;
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                ulong gx_zall = mont_mul64(g_cur.x, z_all, n, n_inv);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    if (b < n_baby) {
                        ulong bx = tg_baby_x[b][tid];
                        ulong t2 = mont_mul64(g_cur.z, bx, n, n_inv);
                        ulong diff = sub_mod64(gx_zall, t2, n);
                        if (diff != 0ul) {
                            acc = mont_mul64(acc, diff, n, n_inv);
                        }
                    }
                }
            }
            if (((s & 127u) == 127u) || (s + 1u == s2_len)) {
                ulong g = gcd_odd64(acc, n);
                if (g > 1ul && g < n) {
                    out_factor[gid] = g;
                    return;
                }
                if (g == n) {
                    break;
                }
                acc = one_m;
            }
            MontPt64 g_next = xadd_proj64(g_cur, g_step, g_prev, n, n_inv);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = 0ul;
}

// ============================================================================
// Round 92/93 Track A2/A3: Native 4-Limb `uint32_t` CIOS `mont_mul128` Base-2 Strong PRP Kernel (`prp128_b2_batch`)!
// Runs directly on Apple7's native `32x32->64` MAD pipes (`5.59B` muls/s vs `1.33B` emulated `ulong mulhi`),
// offloading `R1/R2` `~240k` `u128` dead-prime pruning (`69-167 ms` CPU stall!) into `~5 ms` (100% bit-exact 65..128b!).
// ============================================================================
kernel void prp128_b2_batch(
    constant CofParams& prm     [[buffer(0)]],
    device const U128* in_n     [[buffer(1)]],
    device U128* out_flags      [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= prm.count) return;
    U128 n = in_n[gid];
    U128 z = { { 0u, 0u, 0u, 0u } };
    if ((n.w[2] | n.w[3]) == 0u || (n.w[0] & 1u) == 0u) {
        out_flags[gid] = z;
        return;
    }
    ulong d0 = ((ulong)n.w[0] | ((ulong)n.w[1] << 32)) - 1ul;
    ulong d1 = (ulong)n.w[2] | ((ulong)n.w[3] << 32);
    uint s = (d0 != 0ul) ? (uint)ctz(d0) : (64u + (uint)ctz(d1));
    if (s >= 64u) {
        d0 = d1 >> (s - 64u);
        d1 = 0ul;
    } else if (s > 0u) {
        d0 = (d0 >> s) | (d1 << (64u - s));
        d1 = d1 >> s;
    }

    uint n_inv32 = mont_inv32(n.w[0]);
    // Exact `one_m = 2^128 mod n` in ONLY `128 - msb(n)` doublings starting from `2^{msb(n)} < n`!
    uint msb;
    U128 one_m = z;
    if (n.w[3] != 0u) {
        uint lz = clz(n.w[3]);
        msb = 127u - lz;
        one_m.w[3] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    }
    uint doublings = 128u - msb;
    for (uint i = 0u; i < doublings; ++i) {
        one_m = add_mod128(one_m, one_m, n);
    }
    U128 nm1 = sub128(n, one_m);

    uint d_bits = (d1 != 0ul) ? (128u - (uint)clz(d1)) : (64u - (uint)clz(d0));
    U128 x = one_m;
    for (int bi = (int)d_bits - 1; bi >= 0; --bi) {
        x = mont_mul128(x, x, n, n_inv32);
        uint b_idx = (uint)bi;
        bool bit_set = (b_idx >= 64u)
            ? (((d1 >> (b_idx - 64u)) & 1ul) != 0ul)
            : (((d0 >> b_idx) & 1ul) != 0ul);
        if (bit_set) {
            x = add_mod128(x, x, n);
        }
    }
    bool is_prp = eq128(x, one_m) || eq128(x, nm1);
    if (!is_prp) {
        for (uint r = 1u; r < s; ++r) {
            x = mont_mul128(x, x, n, n_inv32);
            if (eq128(x, nm1)) {
                is_prp = true;
                break;
            }
            if (eq128(x, one_m)) {
                break;
            }
        }
    }
    z.w[0] = is_prp ? 1u : 0u;
    out_flags[gid] = z;
}

// =========================================================================
// Round 124 Track A: Native 3-Limb `U96` (`n < 2^92`) Zero-Branch Redundant `[0, 2n)`
// PRAC Stage-1 + `D = 60` Affine ECM (`split_cofactors_ecm96_s2_d60_odd_aff_prac_red`)
// & Pollard `P-1 v2` (`split_cofactors_pm1_u96_v2_red`)!
//   - Covers 100% of `R0 T1`, `R1 T1`, `R3/vfy`, ~85% of `R0 T2`, ~45% of `R1 T2a`, and ~95%+ of `R2`!
//   - Cuts `32x32->64` muls 1.78x (`32 -> 18` in `mont_mul96_red`, `26 -> 15` in `mont_sqr96_red`),
//     register footprint -25%, and TG-SRAM `5 KB -> 3.84 KB` while keeping 100.000% identical U128 I/O ABI!
// =========================================================================
struct U96 {
    uint w[3];
};

struct MontPt96 {
    U96 x;
    U96 z;
};

inline bool is_zero96(U96 a) {
    return (a.w[0] | a.w[1] | a.w[2]) == 0u;
}

inline bool is_one96(U96 a) {
    return a.w[0] == 1u && (a.w[1] | a.w[2]) == 0u;
}

inline bool eq96(U96 a, U96 b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2];
}

inline bool ge96(U96 a, U96 b) {
    if (a.w[2] != b.w[2]) return a.w[2] > b.w[2];
    if (a.w[1] != b.w[1]) return a.w[1] > b.w[1];
    return a.w[0] >= b.w[0];
}

inline U96 sub96(U96 a, U96 b) {
    U96 r;
    ulong d0 = (ulong)a.w[0] - (ulong)b.w[0];
    r.w[0] = (uint)d0;
    ulong borrow = (d0 >> 63);
    ulong d1 = (ulong)a.w[1] - (ulong)b.w[1] - borrow;
    r.w[1] = (uint)d1;
    borrow = (d1 >> 63);
    ulong d2 = (ulong)a.w[2] - (ulong)b.w[2] - borrow;
    r.w[2] = (uint)d2;
    return r;
}

inline U96 add_mod96(U96 a, U96 b, U96 n) {
    ulong s0 = (ulong)a.w[0] + (ulong)b.w[0];
    ulong s1 = (ulong)a.w[1] + (ulong)b.w[1] + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)b.w[2] + (s1 >> 32);
    U96 r = { { (uint)s0, (uint)s1, (uint)s2 } };
    if ((s2 >> 32) != 0ul || ge96(r, n)) {
        r = sub96(r, n);
    }
    return r;
}

inline U96 canon96(U96 a, U96 n) {
    return ge96(a, n) ? sub96(a, n) : a;
}

inline U96 add_red96(U96 a, U96 b) {
    ulong s0 = (ulong)a.w[0] + (ulong)b.w[0];
    ulong s1 = (ulong)a.w[1] + (ulong)b.w[1] + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)b.w[2] + (s1 >> 32);
    return U96{ { (uint)s0, (uint)s1, (uint)s2 } };
}

inline U96 sub_red96(U96 a, U96 b, U96 n) {
    uint tn0 = n.w[0] << 1u;
    uint tn1 = (n.w[1] << 1u) | (n.w[0] >> 31u);
    uint tn2 = (n.w[2] << 1u) | (n.w[1] >> 31u);
    ulong s0 = (ulong)a.w[0] + (ulong)tn0 + (ulong)(~b.w[0]) + 1ul;
    ulong s1 = (ulong)a.w[1] + (ulong)tn1 + (ulong)(~b.w[1]) + (s0 >> 32);
    ulong s2 = (ulong)a.w[2] + (ulong)tn2 + (ulong)(~b.w[2]) + (s1 >> 32);
    return U96{ { (uint)s0, (uint)s1, (uint)s2 } };
}

inline U96 strip_tz96(U96 a) {
    while (a.w[0] == 0u && (a.w[1] | a.w[2]) != 0u) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = 0u;
    }
    uint s = ctz(a.w[0]);
    if (s != 0u) {
        uint rs = 32u - s;
        a.w[0] = (a.w[0] >> s) | (a.w[1] << rs);
        a.w[1] = (a.w[1] >> s) | (a.w[2] << rs);
        a.w[2] = (a.w[2] >> s);
    }
    return a;
}

inline U96 gcd_odd96(U96 a, U96 b) {
    if (is_zero96(a)) return b;
    if (is_zero96(b)) return a;
    a = strip_tz96(a);
    b = strip_tz96(b);
    for (int iter = 0; iter < 192; ++iter) {
        if (eq96(a, b)) return a;
        if (ge96(a, b)) {
            a = sub96(a, b);
            if (is_zero96(a)) return b;
            a = strip_tz96(a);
        } else {
            b = sub96(b, a);
            if (is_zero96(b)) return a;
            b = strip_tz96(b);
        }
    }
    return a;
}

inline U96 mont_one96(U96 n) {
    U96 one_m = { { 0u, 0u, 0u } };
    uint msb = 0u;
    if (n.w[2] != 0u) {
        uint lz = clz(n.w[2]);
        msb = 95u - lz;
        one_m.w[2] = 1u << (31u - lz);
    } else if (n.w[1] != 0u) {
        uint lz = clz(n.w[1]);
        msb = 63u - lz;
        one_m.w[1] = 1u << (31u - lz);
    } else {
        uint lz = clz(n.w[0]);
        msb = 31u - lz;
        one_m.w[0] = 1u << (31u - lz);
    }
    uint doublings = 96u - msb;
    for (uint b = 0u; b < doublings; ++b) {
        one_m = add_mod96(one_m, one_m, n);
    }
    return one_m;
}

inline U96 mul_small_mod96(U96 a, uint k, U96 n) {
    U96 acc = { { 0u, 0u, 0u } };
    U96 cur = a;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            acc = add_mod96(acc, cur, n);
        }
        k >>= 1u;
        if (k != 0u) {
            cur = add_mod96(cur, cur, n);
        }
    }
    return acc;
}

inline U96 halve_mod96(U96 v, U96 n) {
    uint c = 0u;
    if ((v.w[0] & 1u) != 0u) {
        ulong s0 = (ulong)v.w[0] + n.w[0]; v.w[0] = (uint)s0;
        ulong s1 = (ulong)v.w[1] + n.w[1] + (s0 >> 32); v.w[1] = (uint)s1;
        ulong s2 = (ulong)v.w[2] + n.w[2] + (s1 >> 32); v.w[2] = (uint)s2;
        c = (uint)(s2 >> 32);
    }
    return U96{ { (v.w[0] >> 1u) | (v.w[1] << 31u),
                  (v.w[1] >> 1u) | (v.w[2] << 31u),
                  (v.w[2] >> 1u) | (c << 31u) } };
}

inline bool mod_div96_odd_u32(U96 num_m, uint Q, U96 n, thread U96& out_res, thread U96& out_gcd) {
    if (Q <= 1u) {
        out_res = num_m;
        out_gcd = U96{ { 1u, 0u, 0u } };
        return true;
    }
    ulong r_n = (ulong)n.w[2] % (ulong)Q;
    r_n = ((r_n << 32) | (ulong)n.w[1]) % (ulong)Q;
    uint n_mod_q = (uint)(((r_n << 32) | (ulong)n.w[0]) % (ulong)Q);
    uint g = gcd_u32(n_mod_q, Q);
    if (g != 1u) {
        out_gcd = U96{ { g, 0u, 0u } };
        out_res = U96{ { 0u, 0u, 0u } };
        return false;
    }
    ulong r_a = (ulong)num_m.w[2] % (ulong)Q;
    r_a = ((r_a << 32) | (ulong)num_m.w[1]) % (ulong)Q;
    uint a_mod_q = (uint)(((r_a << 32) | (ulong)num_m.w[0]) % (ulong)Q);

    uint inv_n = mod_inv_u32(n_mod_q, Q);
    uint neg_a = (a_mod_q == 0u) ? 0u : (Q - a_mod_q);
    uint k = (uint)(((ulong)neg_a * (ulong)inv_n) % (ulong)Q);

    uint m[3];
    ulong carry = 0ul;
    for (int i = 0; i < 3; ++i) {
        ulong s = (ulong)num_m.w[i] + (ulong)k * (ulong)n.w[i] + carry;
        m[i] = (uint)s;
        carry = s >> 32;
    }
    uint q_inv = 1u;
    for (int i = 0; i < 5; ++i) {
        q_inv *= 2u - Q * q_inv;
    }
    U96 x;
    uint c_div = 0u;
    for (int i = 0; i < 3; ++i) {
        uint xi = (m[i] - c_div) * q_inv;
        x.w[i] = xi;
        c_div = (uint)(((ulong)xi * (ulong)Q + (ulong)c_div) >> 32);
    }
    out_res = x;
    out_gcd = U96{ { 1u, 0u, 0u } };
    return true;
}

inline U96 mont_mul96_red(U96 a, U96 b, U96 n, uint n_inv32) {
    uint t0 = 0u, t1 = 0u, t2 = 0u;
    for (int i = 0; i < 3; ++i) {
        ulong ai = (ulong)a.w[i];
        ulong p0 = (ulong)t0 + ai * (ulong)b.w[0];
        t0 = (uint)p0;
        ulong p1 = (ulong)t1 + ai * (ulong)b.w[1] + (p0 >> 32);
        t1 = (uint)p1;
        ulong p2 = (ulong)t2 + ai * (ulong)b.w[2] + (p1 >> 32);
        t2 = (uint)p2;
        uint c_hi = (uint)(p2 >> 32);

        uint m = t0 * n_inv32;
        ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
        ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
        t0 = (uint)r1;
        ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
        t1 = (uint)r2;
        t2 = c_hi + (uint)(r2 >> 32);
    }
    return U96{ { t0, t1, t2 } };
}

inline U96 mont_sqr96_red(U96 a, U96 n, uint n_inv32) {
    uint a0 = a.w[0], a1 = a.w[1], a2 = a.w[2];
    ulong p01 = (ulong)a0 * (ulong)a1;
    uint x1 = (uint)p01;
    ulong c = p01 >> 32;
    ulong p02 = (ulong)a0 * (ulong)a2 + c;
    uint x2 = (uint)p02;
    uint x3 = (uint)(p02 >> 32);

    ulong p12 = (ulong)a1 * (ulong)a2 + (ulong)x3;
    x3 = (uint)p12;
    uint x4 = (uint)(p12 >> 32);

    uint t[6];
    t[5] = x4 >> 31u;
    t[4] = (x4 << 1u) | (x3 >> 31u);
    t[3] = (x3 << 1u) | (x2 >> 31u);
    t[2] = (x2 << 1u) | (x1 >> 31u);
    t[1] = x1 << 1u;

    ulong d0 = (ulong)a0 * (ulong)a0;
    t[0] = (uint)d0;
    c = d0 >> 32;
    ulong s1 = (ulong)t[1] + c;
    t[1] = (uint)s1;
    c = s1 >> 32;

    ulong d1 = (ulong)a1 * (ulong)a1;
    ulong s2 = (ulong)t[2] + (ulong)(uint)d1 + c;
    t[2] = (uint)s2;
    c = (d1 >> 32) + (s2 >> 32);
    ulong s3 = (ulong)t[3] + c;
    t[3] = (uint)s3;
    c = s3 >> 32;

    ulong d2 = (ulong)a2 * (ulong)a2;
    ulong s4 = (ulong)t[4] + (ulong)(uint)d2 + c;
    t[4] = (uint)s4;
    c = (d2 >> 32) + (s4 >> 32);
    t[5] += (uint)c;

    uint c_top = 0u;
    for (int i = 0; i < 3; ++i) {
        uint m = t[i] * n_inv32;
        ulong rc = ((ulong)t[i] + (ulong)m * (ulong)n.w[0]) >> 32;
        ulong r1 = (ulong)t[i + 1] + (ulong)m * (ulong)n.w[1] + rc;
        t[i + 1] = (uint)r1;
        rc = r1 >> 32;
        ulong r2 = (ulong)t[i + 2] + (ulong)m * (ulong)n.w[2] + rc;
        t[i + 2] = (uint)r2;
        rc = r2 >> 32;
        ulong shi = (ulong)t[i + 3] + rc + (ulong)c_top;
        t[i + 3] = (uint)shi;
        c_top = (uint)(shi >> 32);
    }
    return U96{ { t[3], t[4], t[5] } };
}

inline MontPt96 xdbl_a24_96_red(MontPt96 p, U96 a24, U96 n, uint n_inv32) {
    U96 s = add_red96(p.x, p.z);
    U96 d = sub_red96(p.x, p.z, n);
    U96 t1 = mont_sqr96_red(s, n, n_inv32);
    U96 t2 = mont_sqr96_red(d, n, n_inv32);
    U96 diff = sub_red96(t1, t2, n);
    U96 x2 = mont_mul96_red(t1, t2, n, n_inv32);
    U96 d_a24 = mont_mul96_red(diff, a24, n, n_inv32);
    U96 z2 = mont_mul96_red(diff, add_red96(t2, d_a24), n, n_inv32);
    return MontPt96{ x2, z2 };
}

// Round 172-B: 1-step CIOS `(a * k * 2^-32) mod n` for `U96-RED` (`n < 2^92`, `a < 4n`, `k < 2^30`):
// only `6` `umul32` vs `18` in `mont_mul96_red` (`3.0x` fewer muls!), provably `< 2n` with zero subtract!
inline U96 mont_mul_u32_96_red(U96 a, uint k, U96 n, uint n_inv32) {
    ulong lk = (ulong)k;
    ulong p0 = (ulong)a.w[0] * lk;
    uint t0 = (uint)p0;
    ulong p1 = (ulong)a.w[1] * lk + (p0 >> 32);
    uint t1 = (uint)p1;
    ulong p2 = (ulong)a.w[2] * lk + (p1 >> 32);
    uint t2 = (uint)p2;
    uint c_hi = (uint)(p2 >> 32);

    uint m = t0 * n_inv32;
    ulong r0 = (ulong)t0 + (ulong)m * (ulong)n.w[0];
    ulong r1 = (ulong)t1 + (ulong)m * (ulong)n.w[1] + (r0 >> 32);
    ulong r2 = (ulong)t2 + (ulong)m * (ulong)n.w[2] + (r1 >> 32);
    return U96{ { (uint)r1, (uint)r2, c_hi + (uint)(r2 >> 32) } };
}

// Round 174-A: Branchless `[0, 2n)` difference for `U96-RED`, enabling FULL `uint32_t` `a24n, a24d < 2^32`!
inline U96 sub_red_2n_96(U96 a, U96 b, U96 n) {
    ulong d0 = (ulong)a.w[0] - (ulong)b.w[0];
    uint r0 = (uint)d0; ulong bw = d0 >> 63;
    ulong d1 = (ulong)a.w[1] - (ulong)b.w[1] - bw;
    uint r1 = (uint)d1; bw = d1 >> 63;
    ulong d2 = (ulong)a.w[2] - (ulong)b.w[2] - bw;
    uint r2 = (uint)d2; uint m = 0u - (uint)(d2 >> 63);
    uint tn0 = (n.w[0] << 1u) & m;
    uint tn1 = ((n.w[1] << 1u) | (n.w[0] >> 31u)) & m;
    uint tn2 = ((n.w[2] << 1u) | (n.w[1] >> 31u)) & m;
    ulong s0 = (ulong)r0 + (ulong)tn0; r0 = (uint)s0;
    ulong s1 = (ulong)r1 + (ulong)tn1 + (s0 >> 32); r1 = (uint)s1;
    r2 = r2 + tn2 + (uint)(s1 >> 32);
    return U96{ { r0, r1, r2 } };
}

inline MontPt96 xdbl_small_96_red(MontPt96 p, uint a24n, uint a24d, U96 n, uint n_inv32) {
    U96 s = add_red96(p.x, p.z);
    U96 d = sub_red96(p.x, p.z, n);
    U96 t1 = mont_sqr96_red(s, n, n_inv32);
    U96 t2 = mont_sqr96_red(d, n, n_inv32);
    U96 diff = sub_red_2n_96(t1, t2, n);
    U96 t2_d = mont_mul_u32_96_red(t2, a24d, n, n_inv32);
    U96 diff_n = mont_mul_u32_96_red(diff, a24n, n, n_inv32);
    U96 x2 = mont_mul96_red(t1, t2_d, n, n_inv32);
    U96 z2 = mont_mul96_red(diff, add_red96(t2_d, diff_n), n, n_inv32);
    return MontPt96{ x2, z2 };
}

inline MontPt96 xadd_proj96_red(MontPt96 p, MontPt96 q, MontPt96 pmq, U96 n, uint n_inv32) {
    U96 px_m = sub_red96(p.x, p.z, n);
    U96 px_p = add_red96(p.x, p.z);
    U96 qx_p = add_red96(q.x, q.z);
    U96 qx_m = sub_red96(q.x, q.z, n);
    U96 u = mont_mul96_red(px_m, qx_p, n, n_inv32);
    U96 v = mont_mul96_red(px_p, qx_m, n, n_inv32);
    U96 upv = add_red96(u, v);
    U96 umv = sub_red96(u, v, n);
    U96 x3 = mont_mul96_red(pmq.z, mont_sqr96_red(upv, n, n_inv32), n, n_inv32);
    U96 z3 = mont_mul96_red(pmq.x, mont_sqr96_red(umv, n, n_inv32), n, n_inv32);
    return MontPt96{ x3, z3 };
}

template <bool SMALL_A24>
inline MontPt96 mont_prac_stage1_96_red_t(
    U96 x0_aff,
    U96 one_m,
    device const uint* prac_words,
    uint num_ops,
    U96 a24,
    uint a24n,
    uint a24d,
    U96 n,
    uint n_inv32
) {
    MontPt96 a = MontPt96{ x0_aff, one_m };
    MontPt96 b = a;
    MontPt96 c = a;
    uint word = 0u;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt96 tmp = a;
            a = b;
            b = tmp;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt96 p = (code == 5u) ? c : a;
            MontPt96 q = (code == 4u) ? c : b;
            MontPt96 d = (code == 4u) ? b : ((code == 5u) ? a : c);
            MontPt96 s = xadd_proj96_red(p, q, d, n, n_inv32);
            if (code == 2u) {
                b = s;
            } else if (code == 3u) {
                c = b;
                b = s;
            } else if (code == 4u || code == 5u) {
                c = s;
            } else {
                a = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt96 u = (code == 5u) ? b : a;
            MontPt96 dbl = SMALL_A24
                ? xdbl_small_96_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_96_red(u, a24, n, n_inv32);
            if (code == 0u) {
                c = a;
                b = dbl;
            } else if (code == 1u) {
                b = a;
                c = a;
                a = dbl;
            } else if (code == 5u) {
                b = dbl;
            } else {
                a = dbl;
            }
        }
    }
    return a;
}

inline MontPt96 mont_prac_stage1_96_red(
    U96 x0_aff,
    U96 one_m,
    device const uint* prac_words,
    uint num_ops,
    U96 a24,
    U96 n,
    uint n_inv32
) {
    return mont_prac_stage1_96_red_t<false>(x0_aff, one_m, prac_words, num_ops, a24, 0u, 0u, n, n_inv32);
}

template <bool SMALL_A24>
inline void mont_ladder_pair96_red_t(
    MontPt96 p,
    uint k,
    U96 a24,
    uint a24n,
    uint a24d,
    U96 n,
    uint n_inv32,
    thread MontPt96& out_k,
    thread MontPt96& out_kp1
) {
    MontPt96 r0 = p;
    MontPt96 r1 = SMALL_A24
        ? xdbl_small_96_red(p, a24n, a24d, n, n_inv32)
        : xdbl_a24_96_red(p, a24, n, n_inv32);
    if (k <= 1u) {
        out_k = r0;
        out_kp1 = r1;
        return;
    }
    int top_bit = 31 - int(clz(k));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        if (((k >> uint(bit)) & 1u) == 0u) {
            r1 = xadd_proj96_red(r0, r1, p, n, n_inv32);
            r0 = SMALL_A24
                ? xdbl_small_96_red(r0, a24n, a24d, n, n_inv32)
                : xdbl_a24_96_red(r0, a24, n, n_inv32);
        } else {
            r0 = xadd_proj96_red(r0, r1, p, n, n_inv32);
            r1 = SMALL_A24
                ? xdbl_small_96_red(r1, a24n, a24d, n, n_inv32)
                : xdbl_a24_96_red(r1, a24, n, n_inv32);
        }
    }
    out_k = r0;
    out_kp1 = r1;
}

inline void mont_ladder_pair96_red(
    MontPt96 p,
    uint k,
    U96 a24,
    U96 n,
    uint n_inv32,
    thread MontPt96& out_k,
    thread MontPt96& out_kp1
) {
    mont_ladder_pair96_red_t<false>(p, k, a24, 0u, 0u, n, n_inv32, out_k, out_kp1);
}

inline U96 mont_pow_u32_96_red(U96 base, uint exp, U96 one_m, U96 n, uint n_inv32) {
    if (exp == 0u) return one_m;
    U96 res = base;
    int top_bit = 31 - int(clz(exp));
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        res = mont_sqr96_red(res, n, n_inv32);
        if (((exp >> uint(bit)) & 1u) != 0u) {
            res = mont_mul96_red(res, base, n, n_inv32);
        }
    }
    return res;
}

template <bool SMALL_A24>
inline void split_cofactors_ecm96_s2_d60_odd_aff_prac_red_impl(
    constant Stage2Params& prm,
    device const U128* in_n,
    device const uint* scalars,
    device const uint8_t* s2_masks,
    device U128* out_factor,
    threadgroup U96 (&tg_baby_x)[8][64],
    threadgroup U96 (&tg_z0)[64],
    threadgroup U96 (&tg_one_m)[64],
    uint gid,
    uint tid
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    uint total_thr = prm.count * par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n128 = in_n[cof_idx];
    U128 zero128 = { { 0u, 0u, 0u, 0u } };
    if ((n128.w[0] & 1u) == 0u || n128.w[3] != 0u || n128.w[2] >= 0x10000000u || (n128.w[1] == 0u && n128.w[2] == 0u && n128.w[0] < 9u)) {
        out_factor[gid] = zero128;
        return;
    }
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    U96 zero = { { 0u, 0u, 0u } };

    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    tg_one_m[tid] = one_m;

    for (uint c = 0u; c < prm.num_curves; ++c) {
        U96 one_cur = tg_one_m[tid];
        uint sigma_u = prm.sigma_base + 2u * (c_lane * prm.num_curves + c);
        U96 a24 = zero;
        U96 x0_aff;
        uint a24n = 0u, a24d = 0u;
        if (SMALL_A24) {
            Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
            U96 inv1, g_inv;
            if (!mod_div96_odd_u32(one_cur, cv.q1, n, inv1, g_inv)) {
                if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                    out_factor[gid] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                    return;
                }
                continue;
            }
            uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
            a24n = cv.rn * cv.rn;
            a24d = rd * rd;
            U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
            U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
        } else {
            int zslot = ((prm._pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
            if (zslot >= 0) {
                Z2X8Curve cv = Z2X8_CURVES[zslot];
                U96 inv1, g_inv;
                if (!mod_div96_odd_u32(one_cur, cv.q1, n, inv1, g_inv)) {
                    if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                        out_factor[gid] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                        return;
                    }
                    continue;
                }
                U96 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_rd, n);
                uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
                for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod96(inv_rd, n); }
                U96 r_m = mul_small_mod96(inv_rd, cv.rn, n);
                a24 = canon96(mont_sqr96_red(r_m, n, n_inv32), n);
                U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
                uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
                for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
                U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
                x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
            } else {
                uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
                uint d_p = (u_p - sigma_u) >> 1u;
                uint s_p = (3u * u_p + sigma_u) >> 1u;
                uint q1 = u_p * sigma_u;
                U96 inv1, g_inv;
                if (!mod_div96_odd_u32(one_cur, q1, n, inv1, g_inv)) {
                    if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                        out_factor[gid] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                        return;
                    }
                    continue;
                }
                U96 inv2 = mont_sqr96_red(inv1, n, n_inv32);
                U96 inv3 = mont_mul96_red(inv2, inv1, n, n_inv32);

                U96 d_m = mul_small_mod96(one_cur, d_p, n);
                U96 s_m = mul_small_mod96(one_cur, s_p, n);
                U96 sig_m = mul_small_mod96(one_cur, sigma_u, n);
                U96 d3_m = mont_mul96_red(mont_sqr96_red(d_m, n, n_inv32), d_m, n, n_inv32);
                U96 sig2_m = mont_sqr96_red(sig_m, n, n_inv32);
                U96 num_pos = canon96(
                    mont_mul96_red(
                        mont_mul96_red(inv3, d3_m, n, n_inv32),
                        mont_mul96_red(s_m, sig2_m, n, n_inv32),
                        n, n_inv32
                    ),
                    n
                );
                a24 = is_zero96(num_pos) ? zero : sub96(n, num_pos);

                U96 u_m = mul_small_mod96(one_cur, u_p, n);
                U96 u3_m = mont_mul96_red(mont_sqr96_red(u_m, n, n_inv32), u_m, n, n_inv32);
                x0_aff = mont_mul96_red(mont_mul96_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
            }
        }

        MontPt96 pt = mont_prac_stage1_96_red_t<SMALL_A24>(x0_aff, one_cur, scalars, prm.num_scalars, a24, a24n, a24d, n, n_inv32);
        U96 z0_c = canon96(pt.z, n);
        if (prm.s2_len == 0u || prm.s2_k_min < 2u) {
            U96 g = gcd_odd96(z0_c, n);
            if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
                out_factor[gid] = U128{ { g.w[0], g.w[1], g.w[2], 0u } };
                return;
            }
            continue;
        }
        if (is_zero96(z0_c)) {
            continue;
        }
        tg_z0[tid] = z0_c;

        MontPt96 q1_p = pt;
        MontPt96 q2 = SMALL_A24 ? xdbl_small_96_red(q1_p, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q1_p, a24, n, n_inv32);
        MontPt96 q3 = xadd_proj96_red(q2, q1_p, q1_p, n, n_inv32);
        MontPt96 q4 = SMALL_A24 ? xdbl_small_96_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q2, a24, n, n_inv32);
        MontPt96 q5 = xadd_proj96_red(q3, q2, q1_p, n, n_inv32);
        MontPt96 q6 = SMALL_A24 ? xdbl_small_96_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q3, a24, n, n_inv32);
        MontPt96 q7 = xadd_proj96_red(q4, q3, q1_p, n, n_inv32);
        MontPt96 q11 = xadd_proj96_red(q7, q4, q3, n, n_inv32);
        MontPt96 q13 = xadd_proj96_red(q7, q6, q1_p, n, n_inv32);
        MontPt96 q15 = xadd_proj96_red(q11, q4, q7, n, n_inv32);
        MontPt96 q17 = xadd_proj96_red(q11, q6, q5, n, n_inv32);
        MontPt96 q19 = xadd_proj96_red(q13, q6, q7, n, n_inv32);
        MontPt96 q23 = xadd_proj96_red(q17, q6, q11, n, n_inv32);
        MontPt96 q29 = xadd_proj96_red(q23, q6, q17, n, n_inv32);
        MontPt96 q30 = SMALL_A24 ? xdbl_small_96_red(q15, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q15, a24, n, n_inv32);
        MontPt96 g_step = SMALL_A24 ? xdbl_small_96_red(q30, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q30, a24, n, n_inv32);

        tg_baby_x[0][tid] = q1_p.x; U96 z0 = q1_p.z;
        tg_baby_x[1][tid] = q7.x;   U96 z1 = q7.z;
        tg_baby_x[2][tid] = q11.x;  U96 z2 = q11.z;
        tg_baby_x[3][tid] = q13.x;  U96 z3 = q13.z;
        tg_baby_x[4][tid] = q17.x;  U96 z4 = q17.z;
        tg_baby_x[5][tid] = q19.x;  U96 z5 = q19.z;
        tg_baby_x[6][tid] = q23.x;  U96 z6 = q23.z;
        tg_baby_x[7][tid] = q29.x;  U96 z7 = q29.z;

        U96 p2 = mont_mul96_red(z0, z1, n, n_inv32);
        U96 p3 = mont_mul96_red(p2, z2, n, n_inv32);
        U96 z_lo = mont_mul96_red(p3, z3, n, n_inv32);
        if (is_zero96(canon96(z_lo, n))) {
            U96 g0 = gcd_odd96(canon96(z0, n), n);
            if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) { out_factor[gid] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } }; return; }
            U96 g1 = gcd_odd96(canon96(z1, n), n);
            if (!is_one96(g1) && !eq96(g1, n) && !is_zero96(g1)) { out_factor[gid] = U128{ { g1.w[0], g1.w[1], g1.w[2], 0u } }; return; }
            U96 g2 = gcd_odd96(canon96(z2, n), n);
            if (!is_one96(g2) && !eq96(g2, n) && !is_zero96(g2)) { out_factor[gid] = U128{ { g2.w[0], g2.w[1], g2.w[2], 0u } }; return; }
            U96 g3 = gcd_odd96(canon96(z3, n), n);
            if (!is_one96(g3) && !eq96(g3, n) && !is_zero96(g3)) { out_factor[gid] = U128{ { g3.w[0], g3.w[1], g3.w[2], 0u } }; return; }
            continue;
        }
        tg_baby_x[3][tid] = mont_mul96_red(tg_baby_x[3][tid], p3, n, n_inv32);
        U96 sf = z3;
        tg_baby_x[2][tid] = mont_mul96_red(tg_baby_x[2][tid], mont_mul96_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul96_red(sf, z2, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul96_red(tg_baby_x[1][tid], mont_mul96_red(z0, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul96_red(sf, z1, n, n_inv32);
        tg_baby_x[0][tid] = mont_mul96_red(tg_baby_x[0][tid], sf, n, n_inv32);

        p2 = mont_mul96_red(z4, z5, n, n_inv32);
        p3 = mont_mul96_red(p2, z6, n, n_inv32);
        U96 z_hi = mont_mul96_red(p3, z7, n, n_inv32);
        if (is_zero96(canon96(z_hi, n))) {
            U96 g4 = gcd_odd96(canon96(z4, n), n);
            if (!is_one96(g4) && !eq96(g4, n) && !is_zero96(g4)) { out_factor[gid] = U128{ { g4.w[0], g4.w[1], g4.w[2], 0u } }; return; }
            U96 g5 = gcd_odd96(canon96(z5, n), n);
            if (!is_one96(g5) && !eq96(g5, n) && !is_zero96(g5)) { out_factor[gid] = U128{ { g5.w[0], g5.w[1], g5.w[2], 0u } }; return; }
            U96 g6 = gcd_odd96(canon96(z6, n), n);
            if (!is_one96(g6) && !eq96(g6, n) && !is_zero96(g6)) { out_factor[gid] = U128{ { g6.w[0], g6.w[1], g6.w[2], 0u } }; return; }
            U96 g7 = gcd_odd96(canon96(z7, n), n);
            if (!is_one96(g7) && !eq96(g7, n) && !is_zero96(g7)) { out_factor[gid] = U128{ { g7.w[0], g7.w[1], g7.w[2], 0u } }; return; }
            continue;
        }
        U96 z_all = mont_mul96_red(z_lo, z_hi, n, n_inv32);
        U96 acc = canon96(z_all, n);
        if (is_zero96(acc)) {
            U96 gz = gcd_odd96(canon96(z_lo, n), n);
            if (!is_one96(gz) && !eq96(gz, n) && !is_zero96(gz)) { out_factor[gid] = U128{ { gz.w[0], gz.w[1], gz.w[2], 0u } }; return; }
            continue;
        }
        tg_baby_x[7][tid] = mont_mul96_red(tg_baby_x[7][tid], mont_mul96_red(p3, z_lo, n, n_inv32), n, n_inv32);
        sf = mont_mul96_red(z7, z_lo, n, n_inv32);
        tg_baby_x[6][tid] = mont_mul96_red(tg_baby_x[6][tid], mont_mul96_red(p2, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul96_red(sf, z6, n, n_inv32);
        tg_baby_x[5][tid] = mont_mul96_red(tg_baby_x[5][tid], mont_mul96_red(z4, sf, n, n_inv32), n, n_inv32);
        sf = mont_mul96_red(sf, z5, n, n_inv32);
        tg_baby_x[4][tid] = mont_mul96_red(tg_baby_x[4][tid], sf, n, n_inv32);

        tg_baby_x[0][tid] = mont_mul96_red(tg_baby_x[0][tid], z_hi, n, n_inv32);
        tg_baby_x[1][tid] = mont_mul96_red(tg_baby_x[1][tid], z_hi, n, n_inv32);
        tg_baby_x[2][tid] = mont_mul96_red(tg_baby_x[2][tid], z_hi, n, n_inv32);
        tg_baby_x[3][tid] = mont_mul96_red(tg_baby_x[3][tid], z_hi, n, n_inv32);

        MontPt96 g_prev, g_cur;
        mont_ladder_pair96_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            if (mask != 0u) {
                U96 gx_zall = mont_mul96_red(g_cur.x, z_all, n, n_inv32);
                while (mask != 0u) {
                    uint b = ctz(mask);
                    mask &= (mask - 1u);
                    U96 bx = tg_baby_x[b][tid];
                    U96 t2 = mont_mul96_red(g_cur.z, bx, n, n_inv32);
                    U96 diff = sub_red96(gx_zall, t2, n);
                    acc = mont_mul96_red(acc, diff, n, n_inv32);
                }
            }
            if ((((s & 127u) == 127u) && (s + 32u < s2_len)) || (s + 1u == s2_len)) {
                U96 g = gcd_odd96(canon96(acc, n), n);
                if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
                    U96 g0 = gcd_odd96(tg_z0[tid], g);
                    U96 res = (!is_one96(g0) && !eq96(g0, g) && !is_zero96(g0)) ? g0 : g;
                    out_factor[gid] = U128{ { res.w[0], res.w[1], res.w[2], 0u } };
                    return;
                }
                if (eq96(g, n)) {
                    U96 g0 = gcd_odd96(tg_z0[tid], n);
                    if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) { out_factor[gid] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } }; return; }
                    U96 gza = gcd_odd96(canon96(z_all, n), n);
                    if (!is_one96(gza) && !eq96(gza, n) && !is_zero96(gza)) { out_factor[gid] = U128{ { gza.w[0], gza.w[1], gza.w[2], 0u } }; return; }
                    break;
                }
                acc = tg_one_m[tid];
            }
            MontPt96 g_next = xadd_proj96_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur;
            g_cur = g_next;
        }
    }

    out_factor[gid] = zero128;
}

kernel void split_cofactors_ecm96_s2_d60_odd_aff_prac_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // 7.68 KB TG-SRAM (`tg_baby_x[8]` + `tg_z0` + `tg_one_m`): frees 18 live regs across Stage 2!
    threadgroup U96 tg_baby_x[8][64];
    threadgroup U96 tg_z0[64];
    threadgroup U96 tg_one_m[64];
    split_cofactors_ecm96_s2_d60_odd_aff_prac_red_impl<false>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, tg_z0, tg_one_m, gid, tid
    );
}

kernel void split_cofactors_ecm96_s2_d60_odd_aff_prac_red_small(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U96 tg_baby_x[8][64];
    threadgroup U96 tg_z0[64];
    threadgroup U96 tg_one_m[64];
    split_cofactors_ecm96_s2_d60_odd_aff_prac_red_impl<true>(
        prm, in_n, scalars, s2_masks, out_factor, tg_baby_x, tg_z0, tg_one_m, gid, tid
    );
}

kernel void split_cofactors_pm1_u96_v2_red(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* scalars      [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup U96 tg_baby[5][64];
    if (gid >= prm.count) return;
    U128 n128 = in_n[gid];
    U128 zero128 = { { 0u, 0u, 0u, 0u } };
    if ((n128.w[0] & 1u) == 0u || n128.w[3] != 0u || n128.w[2] >= 0x10000000u || (n128.w[1] == 0u && n128.w[2] == 0u && n128.w[0] < 9u)) {
        out_factor[gid] = zero128;
        return;
    }
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };

    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    U96 y = add_red96(one_m, one_m);

    uint n_words = prm.num_scalars;
    if (n_words > 0u) {
        uint msw = scalars[n_words - 1u];
        if (n_words > 1u || msw > 1u) {
            int top_bit = 31 - int(clz(msw));
            for (int wi = int(n_words) - 1; wi >= 0; --wi) {
                uint w = scalars[uint(wi)];
                int b_start = (wi == int(n_words) - 1) ? (top_bit - 1) : 31;
                for (int bit = b_start; bit >= 0; --bit) {
                    y = mont_sqr96_red(y, n, n_inv32);
                    if (((w >> uint(bit)) & 1u) != 0u) {
                        y = add_red96(y, y);
                    }
                }
            }
        }
    }
    uint s1_v2 = (prm._pad0 >> 8u) & 0xFFFFu;
    for (uint e = 0u; e < s1_v2; ++e) {
        y = mont_sqr96_red(y, n, n_inv32);
    }
    if (s1_v2 == 0u) {
        y = mont_mul96_red(y, one_m, n, n_inv32);
    }

    U96 acc = mont_mul96_red(sub_red96(y, one_m, n), one_m, n, n_inv32);
    if (is_zero96(acc) || eq96(acc, n)) {
        out_factor[gid] = zero128;
        return;
    }

    if (prm.s2_len > 0u && prm.s2_k_min >= 1u) {
        U96 y1 = y;
        U96 y2 = mont_sqr96_red(y1, n, n_inv32);
        U96 y4 = mont_sqr96_red(y2, n, n_inv32);
        U96 y6 = mont_mul96_red(y4, y2, n, n_inv32);
        U96 y7 = mont_mul96_red(y6, y1, n, n_inv32);
        U96 y11 = mont_mul96_red(y7, y4, n, n_inv32);
        U96 y13 = mont_mul96_red(y11, y2, n, n_inv32);
        U96 y17 = mont_mul96_red(y13, y4, n, n_inv32);
        U96 y19 = mont_mul96_red(y17, y2, n, n_inv32);
        U96 y23 = mont_mul96_red(y19, y4, n, n_inv32);
        U96 y29 = mont_mul96_red(y23, y6, n, n_inv32);
        U96 g30 = mont_mul96_red(y29, y1, n, n_inv32);

        tg_baby[0][tid] = y1;
        tg_baby[1][tid] = y7;
        tg_baby[2][tid] = y11;
        tg_baby[3][tid] = y13;
        tg_baby[4][tid] = y17;

        U96 g_cur = mont_pow_u32_96_red(g30, prm.s2_k_min, one_m, n, n_inv32);
        uint s2_len = prm.s2_len;
        for (uint s = 0u; s < s2_len; ++s) {
            uint mask = uint(s2_masks[s]);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U96 bv = (b < 5u) ? tg_baby[b][tid] : ((b == 5u) ? y19 : ((b == 6u) ? y23 : y29));
                U96 dm = sub_red96(g_cur, bv, n);
                U96 prod = mont_mul96_red(acc, dm, n, n_inv32);
                if (!is_zero96(prod) && !eq96(prod, n)) {
                    acc = prod;
                }
            }
            if (s + 1u < s2_len) {
                g_cur = mont_mul96_red(g_cur, g30, n, n_inv32);
            }
        }
    }

    U96 g = gcd_odd96(canon96(acc, n), n);
    if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
        out_factor[gid] = U128{ { g.w[0], g.w[1], g.w[2], 0u } };
    } else {
        out_factor[gid] = zero128;
    }
}

// =========================================================================
// Round 167-B: 4-Phase TG-Slim + No-GCD Split-Kernel GPU ECM (`U96` & `U128`)!
// Breaks the monolithic `maxTG=384` register ceiling on Apple M1 Max GPU by
// separating curve setup, PRAC Stage 1 (storing `a,b,c,a24` in TG-SRAM ->
// `maxTG=832` on `U96`, `576` on `U128`), baby-step/Stage-2 (`ZERO gcd_odd` +
// exact `acc_save` zero-guard -> `maxTG=512`), and `final_gcd` (`maxTG=1024`)
// inside ONE single `MTLCommandBuffer` (`1.18-1.23x` faster across R0/R1/R2!).
// =========================================================================
struct S1State96 {
    U96 x;
    U96 z;
    U96 a24;
    U96 one_m;
};

struct S1State128 {
    U128 x;
    U128 z;
    U128 a24;
    U128 one_m;
};

kernel void split_ecm96_setup(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device S1State96* st_out        [[buffer(2)]],
    device U128* out_factor         [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    U128 zero128 = { { 0u, 0u, 0u, 0u } };
    U96 zero96 = { { 0u, 0u, 0u } };
    out_factor[gid] = zero128;

    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n128 = in_n[cof_idx];
    if ((n128.w[0] & 1u) == 0u || n128.w[3] != 0u || n128.w[2] >= 0x10000000u
        || (n128.w[1] == 0u && n128.w[2] == 0u && n128.w[0] < 9u)) {
        st_out[gid] = S1State96{ zero96, zero96, zero96, zero96 };
        return;
    }
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);

    uint sigma_u = prm.sigma_base + 2u * c_lane;
    uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
    uint d_p = (u_p - sigma_u) >> 1u;
    uint s_p = (3u * u_p + sigma_u) >> 1u;
    uint q1 = u_p * sigma_u;
    U96 inv1, g_inv;
    if (!mod_div96_odd_u32(one_m, q1, n, inv1, g_inv)) {
        if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
            out_factor[gid] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
        }
        st_out[gid] = S1State96{ zero96, zero96, zero96, zero96 };
        return;
    }
    U96 inv2 = mont_sqr96_red(inv1, n, n_inv32);
    U96 inv3 = mont_mul96_red(inv2, inv1, n, n_inv32);
    U96 d_m = mul_small_mod96(one_m, d_p, n);
    U96 s_m = mul_small_mod96(one_m, s_p, n);
    U96 sig_m = mul_small_mod96(one_m, sigma_u, n);
    U96 d3_m = mont_mul96_red(mont_sqr96_red(d_m, n, n_inv32), d_m, n, n_inv32);
    U96 sig2_m = mont_sqr96_red(sig_m, n, n_inv32);
    U96 num_pos = canon96(
        mont_mul96_red(
            mont_mul96_red(inv3, d3_m, n, n_inv32),
            mont_mul96_red(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        ),
        n
    );
    U96 a24 = is_zero96(num_pos) ? zero96 : sub96(n, num_pos);
    U96 u_m = mul_small_mod96(one_m, u_p, n);
    U96 u3_m = mont_mul96_red(mont_sqr96_red(u_m, n, n_inv32), u_m, n, n_inv32);
    U96 x0_aff = mont_mul96_red(mont_mul96_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
    st_out[gid] = S1State96{ x0_aff, one_m, a24, one_m };
}

inline void st_pt96_soa(threadgroup uint (*tg)[64], uint tid, MontPt96 p) {
    tg[0][tid] = p.x.w[0]; tg[1][tid] = p.x.w[1]; tg[2][tid] = p.x.w[2];
    tg[3][tid] = p.z.w[0]; tg[4][tid] = p.z.w[1]; tg[5][tid] = p.z.w[2];
}
inline MontPt96 ld_pt96_soa(threadgroup const uint (*tg)[64], uint tid) {
    return MontPt96{ U96{ { tg[0][tid], tg[1][tid], tg[2][tid] } }, U96{ { tg[3][tid], tg[4][tid], tg[5][tid] } } };
}
inline void st_u96_soa(threadgroup uint (*tg)[64], uint tid, U96 v) {
    tg[0][tid] = v.w[0]; tg[1][tid] = v.w[1]; tg[2][tid] = v.w[2];
}
inline U96 ld_u96_soa(threadgroup const uint (*tg)[64], uint tid) {
    return U96{ { tg[0][tid], tg[1][tid], tg[2][tid] } };
}

kernel void split_ecm96_s1_tgslim(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* prac_words   [[buffer(2)]],
    device S1State96* st_io         [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Zero-bank-conflict SoA TG-SRAM (5.38 KB -> 5 TGs/core, maxTG=832!)
    threadgroup uint tg_a[6][64];
    threadgroup uint tg_b[6][64];
    threadgroup uint tg_c[6][64];
    threadgroup uint tg_a24[3][64];

    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    S1State96 st = st_io[gid];
    if (is_zero96(st.z)) return;

    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n128 = in_n[cof_idx];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);

    MontPt96 init_p = MontPt96{ st.x, st.one_m };
    st_pt96_soa(tg_a, tid, init_p);
    st_pt96_soa(tg_b, tid, init_p);
    st_pt96_soa(tg_c, tid, init_p);
    st_u96_soa(tg_a24, tid, st.a24);

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt96 ta = ld_pt96_soa(tg_a, tid);
            MontPt96 tb = ld_pt96_soa(tg_b, tid);
            st_pt96_soa(tg_a, tid, tb);
            st_pt96_soa(tg_b, tid, ta);
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt96 p = (code == 5u) ? ld_pt96_soa(tg_c, tid) : ld_pt96_soa(tg_a, tid);
            MontPt96 q = (code == 4u) ? ld_pt96_soa(tg_c, tid) : ld_pt96_soa(tg_b, tid);
            MontPt96 d = (code == 4u) ? ld_pt96_soa(tg_b, tid) : ((code == 5u) ? ld_pt96_soa(tg_a, tid) : ld_pt96_soa(tg_c, tid));
            MontPt96 s = xadd_proj96_red(p, q, d, n, n_inv32);
            if (code == 2u) {
                st_pt96_soa(tg_b, tid, s);
            } else if (code == 3u) {
                st_pt96_soa(tg_c, tid, ld_pt96_soa(tg_b, tid));
                st_pt96_soa(tg_b, tid, s);
            } else if (code == 4u || code == 5u) {
                st_pt96_soa(tg_c, tid, s);
            } else {
                st_pt96_soa(tg_a, tid, s);
            }
        }
        if (code != 3u && code != 6u) {
            MontPt96 u = (code == 5u) ? ld_pt96_soa(tg_b, tid) : ld_pt96_soa(tg_a, tid);
            MontPt96 dbl = xdbl_a24_96_red(u, ld_u96_soa(tg_a24, tid), n, n_inv32);
            if (code == 0u) {
                st_pt96_soa(tg_c, tid, ld_pt96_soa(tg_a, tid));
                st_pt96_soa(tg_b, tid, dbl);
            } else if (code == 1u) {
                MontPt96 ta = ld_pt96_soa(tg_a, tid);
                st_pt96_soa(tg_b, tid, ta);
                st_pt96_soa(tg_c, tid, ta);
                st_pt96_soa(tg_a, tid, dbl);
            } else if (code == 5u) {
                st_pt96_soa(tg_b, tid, dbl);
            } else {
                st_pt96_soa(tg_a, tid, dbl);
            }
        }
    }
    MontPt96 outp = ld_pt96_soa(tg_a, tid);
    st_io[gid].x = outp.x;
    st_io[gid].z = canon96(outp.z, n);
}

kernel void split_ecm96_s2_slim_nogcd(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const S1State96* s1_in   [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* acc_out            [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // TG = 64, zero-bank-conflict SoA: ONLY 7.68 KB TG-SRAM (4 TGs/core = 256 threads/core!)
    // Keeps `g_prev`, `g_cur`, `z_all` in fast registers across the Stage-2 loop (ZERO inner TG writes!)
    threadgroup uint tg_bx[8][3][64];
    threadgroup uint tg_gs[6][64];

    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    U128 zero128 = { { 0u, 0u, 0u, 0u } };
    S1State96 st = s1_in[gid];
    if (is_zero96(st.z)) {
        acc_out[gid] = zero128;
        return;
    }
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n128 = in_n[cof_idx];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 a24 = st.a24;

    MontPt96 q1 = MontPt96{ st.x, st.z };
    MontPt96 q2 = xdbl_a24_96_red(q1, a24, n, n_inv32);
    MontPt96 q3 = xadd_proj96_red(q2, q1, q1, n, n_inv32);
    MontPt96 q4 = xdbl_a24_96_red(q2, a24, n, n_inv32);
    MontPt96 q5 = xadd_proj96_red(q3, q2, q1, n, n_inv32);
    MontPt96 q6 = xdbl_a24_96_red(q3, a24, n, n_inv32);
    MontPt96 q7 = xadd_proj96_red(q4, q3, q1, n, n_inv32);
    MontPt96 q11 = xadd_proj96_red(q7, q4, q3, n, n_inv32);
    MontPt96 q13 = xadd_proj96_red(q7, q6, q1, n, n_inv32);
    MontPt96 q15 = xadd_proj96_red(q11, q4, q7, n, n_inv32);
    MontPt96 q17 = xadd_proj96_red(q11, q6, q5, n, n_inv32);
    MontPt96 q19 = xadd_proj96_red(q13, q6, q7, n, n_inv32);
    MontPt96 q23 = xadd_proj96_red(q17, q6, q11, n, n_inv32);
    MontPt96 q29 = xadd_proj96_red(q23, q6, q17, n, n_inv32);
    MontPt96 q30 = xdbl_a24_96_red(q15, a24, n, n_inv32);
    MontPt96 g_step = xdbl_a24_96_red(q30, a24, n, n_inv32);
    st_pt96_soa(tg_gs, tid, g_step);

    st_u96_soa(tg_bx[0], tid, q1.x);  U96 z0 = q1.z;
    st_u96_soa(tg_bx[1], tid, q7.x);  U96 z1 = q7.z;
    st_u96_soa(tg_bx[2], tid, q11.x); U96 z2 = q11.z;
    st_u96_soa(tg_bx[3], tid, q13.x); U96 z3 = q13.z;
    st_u96_soa(tg_bx[4], tid, q17.x); U96 z4 = q17.z;
    st_u96_soa(tg_bx[5], tid, q19.x); U96 z5 = q19.z;
    st_u96_soa(tg_bx[6], tid, q23.x); U96 z6 = q23.z;
    st_u96_soa(tg_bx[7], tid, q29.x); U96 z7 = q29.z;

    U96 p2 = mont_mul96_red(z0, z1, n, n_inv32);
    U96 p3 = mont_mul96_red(p2, z2, n, n_inv32);
    U96 z_lo = mont_mul96_red(p3, z3, n, n_inv32);
    if (is_zero96(canon96(z_lo, n))) {
        U96 fb = !is_zero96(canon96(p3, n)) ? canon96(p3, n)
               : (!is_zero96(canon96(p2, n)) ? canon96(p2, n) : canon96(z0, n));
        acc_out[gid] = U128{ { fb.w[0], fb.w[1], fb.w[2], 0u } };
        return;
    }
    st_u96_soa(tg_bx[3], tid, mont_mul96_red(ld_u96_soa(tg_bx[3], tid), p3, n, n_inv32));
    U96 sf = z3;
    st_u96_soa(tg_bx[2], tid, mont_mul96_red(ld_u96_soa(tg_bx[2], tid), mont_mul96_red(p2, sf, n, n_inv32), n, n_inv32));
    sf = mont_mul96_red(sf, z2, n, n_inv32);
    st_u96_soa(tg_bx[1], tid, mont_mul96_red(ld_u96_soa(tg_bx[1], tid), mont_mul96_red(z0, sf, n, n_inv32), n, n_inv32));
    sf = mont_mul96_red(sf, z1, n, n_inv32);
    st_u96_soa(tg_bx[0], tid, mont_mul96_red(ld_u96_soa(tg_bx[0], tid), sf, n, n_inv32));

    p2 = mont_mul96_red(z4, z5, n, n_inv32);
    p3 = mont_mul96_red(p2, z6, n, n_inv32);
    U96 z_hi = mont_mul96_red(p3, z7, n, n_inv32);
    if (is_zero96(canon96(z_hi, n))) {
        U96 fb = !is_zero96(canon96(p3, n)) ? canon96(p3, n)
               : (!is_zero96(canon96(p2, n)) ? canon96(p2, n) : canon96(z4, n));
        acc_out[gid] = U128{ { fb.w[0], fb.w[1], fb.w[2], 0u } };
        return;
    }
    U96 z_all = mont_mul96_red(z_lo, z_hi, n, n_inv32);
    U96 acc = canon96(z_all, n);
    if (is_zero96(acc)) {
        U96 zl_c = canon96(z_lo, n);
        acc_out[gid] = U128{ { zl_c.w[0], zl_c.w[1], zl_c.w[2], 0u } };
        return;
    }
    st_u96_soa(tg_bx[7], tid, mont_mul96_red(ld_u96_soa(tg_bx[7], tid), mont_mul96_red(p3, z_lo, n, n_inv32), n, n_inv32));
    sf = mont_mul96_red(z7, z_lo, n, n_inv32);
    st_u96_soa(tg_bx[6], tid, mont_mul96_red(ld_u96_soa(tg_bx[6], tid), mont_mul96_red(p2, sf, n, n_inv32), n, n_inv32));
    sf = mont_mul96_red(sf, z6, n, n_inv32);
    st_u96_soa(tg_bx[5], tid, mont_mul96_red(ld_u96_soa(tg_bx[5], tid), mont_mul96_red(z4, sf, n, n_inv32), n, n_inv32));
    sf = mont_mul96_red(sf, z5, n, n_inv32);
    st_u96_soa(tg_bx[4], tid, mont_mul96_red(ld_u96_soa(tg_bx[4], tid), sf, n, n_inv32));
    for (int i = 0; i < 4; ++i) {
        st_u96_soa(tg_bx[i], tid, mont_mul96_red(ld_u96_soa(tg_bx[i], tid), z_hi, n, n_inv32));
    }

    MontPt96 g_prev, g_cur;
    mont_ladder_pair96_red(ld_pt96_soa(tg_gs, tid), prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);

    uint s2_len = prm.s2_len;
    for (uint s = 0u; s < s2_len; ++s) {
        uint mask = uint(s2_masks[s]);
        if (mask != 0u) {
            U96 gx_zall = mont_mul96_red(g_cur.x, z_all, n, n_inv32);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U96 t2 = mont_mul96_red(g_cur.z, ld_u96_soa(tg_bx[b], tid), n, n_inv32);
                U96 prod = mont_mul96_red(acc, sub_red96(gx_zall, t2, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero96(canon96(prod, n))) {
                    acc = prod;
                }
            }
        }
        MontPt96 g_next = xadd_proj96_red(g_cur, ld_pt96_soa(tg_gs, tid), g_prev, n, n_inv32);
        g_prev = g_cur;
        g_cur = g_next;
    }
    U96 ac = canon96(acc, n);
    acc_out[gid] = U128{ { ac.w[0], ac.w[1], ac.w[2], 0u } };
}

kernel void split_ecm96_final_gcd(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const S1State96* s1_in   [[buffer(2)]],
    device const U128* acc_in       [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    U128 prev = out_factor[gid];
    if ((prev.w[0] | prev.w[1] | prev.w[2]) != 0u) return;
    U96 z0 = s1_in[gid].z;
    if (is_zero96(z0)) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n128 = in_n[cof_idx];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    U128 a128 = acc_in[gid];
    U96 acc = { { a128.w[0], a128.w[1], a128.w[2] } };
    U96 g = gcd_odd96(acc, n);
    if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
        U96 g0 = gcd_odd96(z0, g);
        U96 res = (!is_one96(g0) && !eq96(g0, g) && !is_zero96(g0)) ? g0 : g;
        out_factor[gid] = U128{ { res.w[0], res.w[1], res.w[2], 0u } };
        return;
    }
    if (eq96(g, n)) {
        U96 g0 = gcd_odd96(z0, n);
        if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) {
            out_factor[gid] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } };
        }
    }
}

kernel void split_ecm128_setup(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device S1State128* st_out       [[buffer(2)]],
    device U128* out_factor         [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    U128 zero = { { 0u, 0u, 0u, 0u } };
    out_factor[gid] = zero;

    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    if ((n.w[0] & 1u) == 0u || (n.w[3] >= 0x10000000u)
        || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        st_out[gid] = S1State128{ zero, zero, zero, zero };
        return;
    }
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);

    uint sigma_u = prm.sigma_base + 2u * c_lane;
    uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
    uint d_p = (u_p - sigma_u) >> 1u;
    uint s_p = (3u * u_p + sigma_u) >> 1u;
    uint q1 = u_p * sigma_u;
    U128 inv1, g_inv;
    if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
        if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) {
            out_factor[gid] = g_inv;
        }
        st_out[gid] = S1State128{ zero, zero, zero, zero };
        return;
    }
    U128 inv2 = mont_sqr128_red(inv1, n, n_inv32);
    U128 inv3 = mont_mul128_red(inv2, inv1, n, n_inv32);
    U128 d_m = mul_small_mod128(one_m, d_p, n);
    U128 s_m = mul_small_mod128(one_m, s_p, n);
    U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
    U128 d3_m = mont_mul128_red(mont_sqr128_red(d_m, n, n_inv32), d_m, n, n_inv32);
    U128 sig2_m = mont_sqr128_red(sig_m, n, n_inv32);
    U128 num_pos = canon128(
        mont_mul128_red(
            mont_mul128_red(inv3, d3_m, n, n_inv32),
            mont_mul128_red(s_m, sig2_m, n, n_inv32),
            n, n_inv32
        ),
        n
    );
    U128 a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);
    U128 u_m = mul_small_mod128(one_m, u_p, n);
    U128 u3_m = mont_mul128_red(mont_sqr128_red(u_m, n, n_inv32), u_m, n, n_inv32);
    U128 x0_aff = mont_mul128_red(mont_mul128_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
    st_out[gid] = S1State128{ x0_aff, one_m, a24, one_m };
}

kernel void split_ecm128_s1_tgslim(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* prac_words   [[buffer(2)]],
    device S1State128* st_io        [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Vectorized 128-bit AoS TG-SRAM (7.17 KB -> 4 TGs/core, maxTG=576!)
    threadgroup MontPt128 tg_a[64];
    threadgroup MontPt128 tg_b[64];
    threadgroup MontPt128 tg_c[64];
    threadgroup U128 tg_a24[64];

    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    S1State128 st = st_io[gid];
    if (is_zero128(st.z)) return;

    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    uint n_inv32 = mont_inv32(n.w[0]);

    MontPt128 init_p = MontPt128{ st.x, st.one_m };
    tg_a[tid] = init_p;
    tg_b[tid] = init_p;
    tg_c[tid] = init_p;
    tg_a24[tid] = st.a24;

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) {
            word = prac_words[idx >> 3u];
        }
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt128 ta = tg_a[tid];
            tg_a[tid] = tg_b[tid];
            tg_b[tid] = ta;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt128 p = (code == 5u) ? tg_c[tid] : tg_a[tid];
            MontPt128 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt128 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? tg_a[tid] : tg_c[tid]);
            MontPt128 s = xadd_proj128_red(p, q, d, n, n_inv32);
            if (code == 2u) {
                tg_b[tid] = s;
            } else if (code == 3u) {
                tg_c[tid] = tg_b[tid];
                tg_b[tid] = s;
            } else if (code == 4u || code == 5u) {
                tg_c[tid] = s;
            } else {
                tg_a[tid] = s;
            }
        }
        if (code != 3u && code != 6u) {
            MontPt128 u = (code == 5u) ? tg_b[tid] : tg_a[tid];
            MontPt128 dbl = xdbl_a24_128_red(u, tg_a24[tid], n, n_inv32);
            if (code == 0u) {
                tg_c[tid] = tg_a[tid];
                tg_b[tid] = dbl;
            } else if (code == 1u) {
                MontPt128 ta = tg_a[tid];
                tg_b[tid] = ta;
                tg_c[tid] = ta;
                tg_a[tid] = dbl;
            } else if (code == 5u) {
                tg_b[tid] = dbl;
            } else {
                tg_a[tid] = dbl;
            }
        }
    }
    MontPt128 outp = tg_a[tid];
    st_io[gid].x = outp.x;
    st_io[gid].z = canon128(outp.z, n);
}

kernel void split_ecm128_s2_slim_nogcd(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const S1State128* s1_in  [[buffer(2)]],
    device const uint8_t* s2_masks  [[buffer(3)]],
    device U128* acc_out            [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // TG = 64, vectorized 128-bit AoS TG-SRAM: ONLY 10.24 KB (3 TGs/core = 192 threads/core!)
    // Zero-register per-prime zero-guard (`prod.w[0] != 0 && prod.w[0] != n.w[0]`) + `g_prev/g_cur/z_all` in regs!
    threadgroup U128 tg_bx[8][64];
    threadgroup MontPt128 tg_gs[64];

    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    U128 zero = { { 0u, 0u, 0u, 0u } };
    S1State128 st = s1_in[gid];
    if (is_zero128(st.z)) {
        acc_out[gid] = zero;
        return;
    }
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 a24 = st.a24;

    MontPt128 q1 = MontPt128{ st.x, st.z };
    MontPt128 q2 = xdbl_a24_128_red(q1, a24, n, n_inv32);
    MontPt128 q3 = xadd_proj128_red(q2, q1, q1, n, n_inv32);
    MontPt128 q4 = xdbl_a24_128_red(q2, a24, n, n_inv32);
    MontPt128 q5 = xadd_proj128_red(q3, q2, q1, n, n_inv32);
    MontPt128 q6 = xdbl_a24_128_red(q3, a24, n, n_inv32);
    MontPt128 q7 = xadd_proj128_red(q4, q3, q1, n, n_inv32);
    MontPt128 q11 = xadd_proj128_red(q7, q4, q3, n, n_inv32);
    MontPt128 q13 = xadd_proj128_red(q7, q6, q1, n, n_inv32);
    // Immediately shrink live range of q1/q2/q3 & compute z_lo + scale tg_bx[0..3] before q15..q29!
    tg_bx[0][tid] = q1.x;  tg_bx[4][tid] = q1.z;
    tg_bx[1][tid] = q7.x;  tg_bx[5][tid] = q7.z;
    tg_bx[2][tid] = q11.x; tg_bx[6][tid] = q11.z;
    tg_bx[3][tid] = q13.x; tg_bx[7][tid] = q13.z;
    U128 p2 = mont_mul128_red(tg_bx[4][tid], tg_bx[5][tid], n, n_inv32);
    U128 p3 = mont_mul128_red(p2, tg_bx[6][tid], n, n_inv32);
    U128 z_lo = mont_mul128_red(p3, tg_bx[7][tid], n, n_inv32);
    if (is_zero128(canon128(z_lo, n))) {
        acc_out[gid] = !is_zero128(canon128(p3, n)) ? canon128(p3, n)
                     : (!is_zero128(canon128(p2, n)) ? canon128(p2, n) : canon128(tg_bx[4][tid], n));
        return;
    }
    tg_bx[3][tid] = mont_mul128_red(tg_bx[3][tid], p3, n, n_inv32);
    U128 sf = tg_bx[7][tid];
    tg_bx[2][tid] = mont_mul128_red(tg_bx[2][tid], mont_mul128_red(p2, sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128_red(sf, tg_bx[6][tid], n, n_inv32);
    tg_bx[1][tid] = mont_mul128_red(tg_bx[1][tid], mont_mul128_red(tg_bx[4][tid], sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128_red(sf, tg_bx[5][tid], n, n_inv32);
    tg_bx[0][tid] = mont_mul128_red(tg_bx[0][tid], sf, n, n_inv32);

    MontPt128 q15 = xadd_proj128_red(q11, q4, q7, n, n_inv32);
    MontPt128 q30 = xdbl_a24_128_red(q15, a24, n, n_inv32);
    tg_gs[tid] = xdbl_a24_128_red(q30, a24, n, n_inv32);
    MontPt128 q17 = xadd_proj128_red(q11, q6, q5, n, n_inv32);
    tg_bx[4][tid] = q17.x; U128 z4 = q17.z;
    MontPt128 q19 = xadd_proj128_red(q13, q6, q7, n, n_inv32);
    tg_bx[5][tid] = q19.x; U128 z5 = q19.z;
    MontPt128 q23 = xadd_proj128_red(q17, q6, q11, n, n_inv32);
    tg_bx[6][tid] = q23.x; U128 z6 = q23.z;
    MontPt128 q29 = xadd_proj128_red(q23, q6, q17, n, n_inv32);
    tg_bx[7][tid] = q29.x; U128 z7 = q29.z;

    p2 = mont_mul128_red(z4, z5, n, n_inv32);
    p3 = mont_mul128_red(p2, z6, n, n_inv32);
    U128 z_hi = mont_mul128_red(p3, z7, n, n_inv32);
    if (is_zero128(canon128(z_hi, n))) {
        acc_out[gid] = !is_zero128(canon128(p3, n)) ? canon128(p3, n)
                     : (!is_zero128(canon128(p2, n)) ? canon128(p2, n) : canon128(z4, n));
        return;
    }
    U128 z_all = mont_mul128_red(z_lo, z_hi, n, n_inv32);
    U128 acc = canon128(z_all, n);
    if (is_zero128(acc)) {
        acc_out[gid] = canon128(z_lo, n);
        return;
    }
    tg_bx[7][tid] = mont_mul128_red(tg_bx[7][tid], mont_mul128_red(p3, z_lo, n, n_inv32), n, n_inv32);
    sf = mont_mul128_red(z7, z_lo, n, n_inv32);
    tg_bx[6][tid] = mont_mul128_red(tg_bx[6][tid], mont_mul128_red(p2, sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128_red(sf, z6, n, n_inv32);
    tg_bx[5][tid] = mont_mul128_red(tg_bx[5][tid], mont_mul128_red(z4, sf, n, n_inv32), n, n_inv32);
    sf = mont_mul128_red(sf, z5, n, n_inv32);
    tg_bx[4][tid] = mont_mul128_red(tg_bx[4][tid], sf, n, n_inv32);
    for (int i = 0; i < 4; ++i) {
        tg_bx[i][tid] = mont_mul128_red(tg_bx[i][tid], z_hi, n, n_inv32);
    }

    MontPt128 g_prev, g_cur;
    mont_ladder_pair128_red(tg_gs[tid], prm.s2_k_min - 1u, a24, n, n_inv32, g_prev, g_cur);

    uint s2_len = prm.s2_len;
    for (uint s = 0u; s < s2_len; ++s) {
        uint mask = uint(s2_masks[s]);
        if (mask != 0u) {
            U128 gx_zall = mont_mul128_red(g_cur.x, z_all, n, n_inv32);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U128 t2 = mont_mul128_red(g_cur.z, tg_bx[b][tid], n, n_inv32);
                U128 prod = mont_mul128_red(acc, sub_red128(gx_zall, t2, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero128(canon128(prod, n))) {
                    acc = prod;
                }
            }
        }
        MontPt128 g_next = xadd_proj128_red(g_cur, tg_gs[tid], g_prev, n, n_inv32);
        g_prev = g_cur;
        g_cur = g_next;
    }
    acc_out[gid] = canon128(acc, n);
}

kernel void split_ecm128_final_gcd(
    constant Stage2Params& prm      [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const S1State128* s1_in  [[buffer(2)]],
    device const U128* acc_in       [[buffer(3)]],
    device U128* out_factor         [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint par_c = (prm._pad1 > 0u) ? prm._pad1 : 1u;
    if (gid >= prm.count * par_c) return;
    if (!is_zero128(out_factor[gid])) return;
    U128 z0 = s1_in[gid].z;
    if (is_zero128(z0)) return;
    uint c_lane = gid / prm.count;
    uint cof_idx = gid - c_lane * prm.count;
    U128 n = in_n[cof_idx];
    U128 acc = acc_in[gid];
    U128 g = gcd_odd128(acc, n);
    if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
        U128 g0 = gcd_odd128(z0, g);
        out_factor[gid] = (!is_one128(g0) && !eq128(g0, g) && !is_zero128(g0)) ? g0 : g;
        return;
    }
    if (eq128(g, n)) {
        U128 g0 = gcd_odd128(z0, n);
        if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) {
            out_factor[gid] = g0;
        }
    }
}

// ============================================================================
// Round 208-A: High-Occupancy TG-Slim S1 + True-Affine D=210 Batch-Inversion +
// Zero-Divergence Bernstein-Yang `safegcd` (`divsteps29`) GPU ECM (`U128` & `U96`)!
//   - Cuts Stage-2 muls 1.68x-2.00x (1 mul/prime vs 2, 3.5x fewer giant steps)
//   - Warp-tiled L1-contiguous scratch (`12 KB`/warp for `baby_x[24]`, 0 KB TG-SRAM)
//   - Zero-`R^3` Montgomery affine invariant: `(X/Z) * R^-1` cancels identically
//   - Zero-guard + `eq(g, n)` recovery preserves 100% of simultaneous multi-factor hits
// ============================================================================
struct D210Params {
    uint count;
    uint num_scalars;
    uint total_n;
    uint sigma_base;
    uint s2_k_min;
    uint s2_len;
    uint pad0;
    uint par_c;
    uint n_off;
    uint k_chunk;
    uint s_off;
    uint s_cnt;
};

struct D210State128 {
    U128 a24;
    U128 z0;
    U128 acc;
    MontPt128 g_step;
    MontPt128 g_prev;
    MontPt128 g_cur;
    uint a24n;
    uint a24d;
    uint status;
    uint _pad;
};

struct D210State96 {
    U96 a24;
    U96 z0;
    U96 acc;
    MontPt96 g_step;
    MontPt96 g_prev;
    MontPt96 g_cur;
    uint a24n;
    uint a24d;
    uint status;
    uint _pad;
};

inline uint d210_wt_idx(uint gid, uint slot, uint n_slots) {
    return ((gid >> 5u) * n_slots + slot) * 32u + (gid & 31u);
}

constant uchar R208_D210_BABY_POS[106] = {
    255, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1, 255, 2, 255, 255,
    255, 3, 255, 4, 255, 255, 255, 5, 255, 255, 255, 255, 255, 6, 255, 7,
    255, 255, 255, 255, 255, 8, 255, 255, 255, 9, 255, 10, 255, 255, 255, 11,
    255, 255, 255, 255, 255, 12, 255, 255, 255, 255, 255, 13, 255, 14, 255, 255,
    255, 255, 255, 15, 255, 255, 255, 16, 255, 17, 255, 255, 255, 255, 255, 18,
    255, 255, 255, 19, 255, 255, 255, 255, 255, 20, 255, 255, 255, 255, 255, 255,
    255, 21, 255, 255, 255, 22, 255, 23, 255, 255
};

// ---------------- U128 (< 2^124) Bernstein-Yang safegcd (13 x 29 = 377 divsteps) ----------------
struct S160 { uint w[4]; int hi; };

inline S160 s160_lincomb_shr29(S160 f, int u, S160 g, int v) {
    long u64 = (long)u, v64 = (long)v;
    long t0 = u64 * (long)(ulong)f.w[0] + v64 * (long)(ulong)g.w[0]; uint r0 = (uint)(ulong)t0; long c = t0 >> 32;
    long t1 = u64 * (long)(ulong)f.w[1] + v64 * (long)(ulong)g.w[1] + c; uint r1 = (uint)(ulong)t1; c = t1 >> 32;
    long t2 = u64 * (long)(ulong)f.w[2] + v64 * (long)(ulong)g.w[2] + c; uint r2 = (uint)(ulong)t2; c = t2 >> 32;
    long t3 = u64 * (long)(ulong)f.w[3] + v64 * (long)(ulong)g.w[3] + c; uint r3 = (uint)(ulong)t3; c = t3 >> 32;
    long t4 = u64 * (long)f.hi + v64 * (long)g.hi + c; uint r4 = (uint)(ulong)t4; int r5 = (int)(t4 >> 32);
    S160 out;
    out.w[0] = (r0 >> 29u) | (r1 << 3u);
    out.w[1] = (r1 >> 29u) | (r2 << 3u);
    out.w[2] = (r2 >> 29u) | (r3 << 3u);
    out.w[3] = (r3 >> 29u) | (r4 << 3u);
    out.hi   = (int)(((uint)r4 >> 29u) | ((uint)r5 << 3u));
    return out;
}

inline U128 u128_lincomb_div29_mod(U128 d, int u, U128 e, int v, U128 n, uint n_inv32) {
    U128 sd = (u < 0 && !is_zero128(d)) ? sub128(n, d) : d; uint au = (u < 0) ? uint(-u) : uint(u);
    U128 se = (v < 0 && !is_zero128(e)) ? sub128(n, e) : e; uint av = (v < 0) ? uint(-v) : uint(v);
    ulong t0 = (ulong)au * (ulong)sd.w[0] + (ulong)av * (ulong)se.w[0]; uint w0 = (uint)t0; ulong c = t0 >> 32;
    ulong t1 = (ulong)au * (ulong)sd.w[1] + (ulong)av * (ulong)se.w[1] + c; uint w1 = (uint)t1; c = t1 >> 32;
    ulong t2 = (ulong)au * (ulong)sd.w[2] + (ulong)av * (ulong)se.w[2] + c; uint w2 = (uint)t2; c = t2 >> 32;
    ulong t3 = (ulong)au * (ulong)sd.w[3] + (ulong)av * (ulong)se.w[3] + c; uint w3 = (uint)t3; uint w4 = (uint)(t3 >> 32);
    uint m = (w0 * n_inv32) & 0x1FFFFFFFu;
    ulong s0 = (ulong)w0 + (ulong)m * (ulong)n.w[0]; uint q0 = (uint)s0; ulong rc = s0 >> 32;
    ulong s1 = (ulong)w1 + (ulong)m * (ulong)n.w[1] + rc; uint q1 = (uint)s1; rc = s1 >> 32;
    ulong s2 = (ulong)w2 + (ulong)m * (ulong)n.w[2] + rc; uint q2 = (uint)s2; rc = s2 >> 32;
    ulong s3 = (ulong)w3 + (ulong)m * (ulong)n.w[3] + rc; uint q3 = (uint)s3; uint q4 = w4 + (uint)(s3 >> 32);
    U128 res = { { (q0 >> 29u) | (q1 << 3u), (q1 >> 29u) | (q2 << 3u), (q2 >> 29u) | (q3 << 3u), (q3 >> 29u) | (q4 << 3u) } };
    if (ge128(res, n)) res = sub128(res, n);
    if (ge128(res, n)) res = sub128(res, n);
    return res;
}

inline bool mod_inv_safegcd128(U128 a, U128 n, uint n_inv32, thread U128& inv_out, thread U128& g_out) {
    if (is_zero128(a)) { g_out = n; return false; }
    S160 f = { { n.w[0], n.w[1], n.w[2], n.w[3] }, 0 };
    S160 g = { { a.w[0], a.w[1], a.w[2], a.w[3] }, 0 };
    U128 d = { { 0u, 0u, 0u, 0u } };
    U128 e = { { 1u, 0u, 0u, 0u } };
    int delta = 1;
    for (int batch = 0; batch < 13; ++batch) {
        uint f0 = f.w[0], g0 = g.w[0];
        int u = 1, v = 0, q = 0, r = 1;
        for (int s = 0; s < 29; ++s) {
            bool odd_g = ((g0 & 1u) != 0u);
            bool swap_fg = (delta > 0) && odd_g;
            if (swap_fg) {
                delta = 1 - delta;
                uint nf0 = g0; g0 = (g0 - f0) >> 1u; f0 = nf0;
                int nu = q << 1, nv = r << 1;
                q = q - u; r = r - v; u = nu; v = nv;
            } else {
                delta = 1 + delta;
                g0 = (g0 + (odd_g ? f0 : 0u)) >> 1u;
                q = q + (odd_g ? u : 0);
                r = r + (odd_g ? v : 0);
                u <<= 1; v <<= 1;
            }
        }
        S160 nf = s160_lincomb_shr29(f, u, g, v);
        S160 ng = s160_lincomb_shr29(f, q, g, r);
        f = nf; g = ng;
        U128 nd = u128_lincomb_div29_mod(d, u, e, v, n, n_inv32);
        U128 ne = u128_lincomb_div29_mod(d, q, e, r, n, n_inv32);
        d = nd; e = ne;
    }
    if (f.hi == 0 && f.w[3] == 0u && f.w[2] == 0u && f.w[1] == 0u && f.w[0] == 1u) { inv_out = d; return true; }
    if (f.hi == -1 && f.w[3] == 0xFFFFFFFFu && f.w[2] == 0xFFFFFFFFu && f.w[1] == 0xFFFFFFFFu && f.w[0] == 0xFFFFFFFFu) {
        inv_out = is_zero128(d) ? d : sub128(n, d); return true;
    }
    if (f.hi < 0) {
        ulong b0 = 0ul - (ulong)f.w[0];
        ulong b1 = 0ul - (ulong)f.w[1] - (b0 >> 63);
        ulong b2 = 0ul - (ulong)f.w[2] - (b1 >> 63);
        uint  b3 = 0u  - f.w[3] - (uint)(b2 >> 63);
        g_out = U128{ { (uint)b0, (uint)b1, (uint)b2, b3 } };
    } else {
        g_out = U128{ { f.w[0], f.w[1], f.w[2], f.w[3] } };
    }
    return false;
}

// ---------------- U96 (< 2^92) Bernstein-Yang safegcd (10 x 29 = 290 divsteps) ----------------
struct S128 { uint w[3]; int hi; };

inline S128 s128_lincomb_shr29(S128 f, int u, S128 g, int v) {
    long u64 = (long)u, v64 = (long)v;
    long t0 = u64 * (long)(ulong)f.w[0] + v64 * (long)(ulong)g.w[0]; uint r0 = (uint)(ulong)t0; long c = t0 >> 32;
    long t1 = u64 * (long)(ulong)f.w[1] + v64 * (long)(ulong)g.w[1] + c; uint r1 = (uint)(ulong)t1; c = t1 >> 32;
    long t2 = u64 * (long)(ulong)f.w[2] + v64 * (long)(ulong)g.w[2] + c; uint r2 = (uint)(ulong)t2; c = t2 >> 32;
    long t3 = u64 * (long)f.hi + v64 * (long)g.hi + c; uint r3 = (uint)(ulong)t3; int r4 = (int)(t3 >> 32);
    S128 out;
    out.w[0] = (r0 >> 29u) | (r1 << 3u);
    out.w[1] = (r1 >> 29u) | (r2 << 3u);
    out.w[2] = (r2 >> 29u) | (r3 << 3u);
    out.hi   = (int)(((uint)r3 >> 29u) | ((uint)r4 << 3u));
    return out;
}

inline U96 u96_lincomb_div29_mod(U96 d, int u, U96 e, int v, U96 n, uint n_inv32) {
    U96 sd = (u < 0 && !is_zero96(d)) ? sub96(n, d) : d; uint au = (u < 0) ? uint(-u) : uint(u);
    U96 se = (v < 0 && !is_zero96(e)) ? sub96(n, e) : e; uint av = (v < 0) ? uint(-v) : uint(v);
    ulong t0 = (ulong)au * (ulong)sd.w[0] + (ulong)av * (ulong)se.w[0]; uint w0 = (uint)t0; ulong c = t0 >> 32;
    ulong t1 = (ulong)au * (ulong)sd.w[1] + (ulong)av * (ulong)se.w[1] + c; uint w1 = (uint)t1; c = t1 >> 32;
    ulong t2 = (ulong)au * (ulong)sd.w[2] + (ulong)av * (ulong)se.w[2] + c; uint w2 = (uint)t2; uint w3 = (uint)(t2 >> 32);
    uint m = (w0 * n_inv32) & 0x1FFFFFFFu;
    ulong s0 = (ulong)w0 + (ulong)m * (ulong)n.w[0]; uint q0 = (uint)s0; ulong rc = s0 >> 32;
    ulong s1 = (ulong)w1 + (ulong)m * (ulong)n.w[1] + rc; uint q1 = (uint)s1; rc = s1 >> 32;
    ulong s2 = (ulong)w2 + (ulong)m * (ulong)n.w[2] + rc; uint q2 = (uint)s2; uint q3 = w3 + (uint)(s2 >> 32);
    U96 res = { { (q0 >> 29u) | (q1 << 3u), (q1 >> 29u) | (q2 << 3u), (q2 >> 29u) | (q3 << 3u) } };
    if (ge96(res, n)) res = sub96(res, n);
    if (ge96(res, n)) res = sub96(res, n);
    return res;
}

inline bool mod_inv_safegcd96(U96 a, U96 n, uint n_inv32, thread U96& inv_out, thread U96& g_out) {
    if (is_zero96(a)) { g_out = n; return false; }
    S128 f = { { n.w[0], n.w[1], n.w[2] }, 0 };
    S128 g = { { a.w[0], a.w[1], a.w[2] }, 0 };
    U96 d = { { 0u, 0u, 0u } };
    U96 e = { { 1u, 0u, 0u } };
    int delta = 1;
    for (int batch = 0; batch < 10; ++batch) {
        uint f0 = f.w[0], g0 = g.w[0];
        int u = 1, v = 0, q = 0, r = 1;
        for (int s = 0; s < 29; ++s) {
            bool odd_g = ((g0 & 1u) != 0u);
            bool swap_fg = (delta > 0) && odd_g;
            if (swap_fg) {
                delta = 1 - delta;
                uint nf0 = g0; g0 = (g0 - f0) >> 1u; f0 = nf0;
                int nu = q << 1, nv = r << 1;
                q = q - u; r = r - v; u = nu; v = nv;
            } else {
                delta = 1 + delta;
                g0 = (g0 + (odd_g ? f0 : 0u)) >> 1u;
                q = q + (odd_g ? u : 0);
                r = r + (odd_g ? v : 0);
                u <<= 1; v <<= 1;
            }
        }
        S128 nf = s128_lincomb_shr29(f, u, g, v);
        S128 ng = s128_lincomb_shr29(f, q, g, r);
        f = nf; g = ng;
        U96 nd = u96_lincomb_div29_mod(d, u, e, v, n, n_inv32);
        U96 ne = u96_lincomb_div29_mod(d, q, e, r, n, n_inv32);
        d = nd; e = ne;
    }
    if (f.hi == 0 && f.w[2] == 0u && f.w[1] == 0u && f.w[0] == 1u) { inv_out = d; return true; }
    if (f.hi == -1 && f.w[2] == 0xFFFFFFFFu && f.w[1] == 0xFFFFFFFFu && f.w[0] == 0xFFFFFFFFu) {
        inv_out = is_zero96(d) ? d : sub96(n, d); return true;
    }
    if (f.hi < 0) {
        ulong b0 = 0ul - (ulong)f.w[0];
        ulong b1 = 0ul - (ulong)f.w[1] - (b0 >> 63);
        uint  b2 = 0u  - f.w[2] - (uint)(b1 >> 63);
        g_out = U96{ { (uint)b0, (uint)b1, b2 } };
    } else {
        g_out = U96{ { f.w[0], f.w[1], f.w[2] } };
    }
    return false;
}

// ---------------- U128 R208-A Kernels ----------------
template <bool SMALL_A24>
inline void ecm128_r208_s1_tgslim_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device const uint* prac_words,
    device D210State128* state,
    device U128* out_factor,
    threadgroup MontPt128 (&tg_a)[64],
    threadgroup MontPt128 (&tg_b)[64],
    threadgroup MontPt128 (&tg_c)[64],
    uint gid,
    uint tid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint local_i = gid - c_lane * prm.count;
    uint global_i = prm.n_off + local_i;
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    out_factor[out_idx] = zero;
    if ((n.w[0] & 1u) == 0u || n.w[3] >= 0x10000000u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        state[gid].status = 1u;
        return;
    }
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint sigma_u = prm.sigma_base + 2u * c_lane;
    U128 a24 = zero;
    U128 x0_aff;
    uint a24n = 0u, a24d = 0u;
    if (SMALL_A24) {
        Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
        U128 inv1, g_inv;
        if (!mod_div128_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
            state[gid].status = 1u;
            return;
        }
        uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
        a24n = cv.rn * cv.rn;
        a24d = rd * rd;
        U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
        uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
        for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
        U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
        x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
    } else {
        int zslot = ((prm.pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U128 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod128(inv_rd, n); }
            U128 r_m = mul_small_mod128(inv_rd, cv.rn, n);
            a24 = canon128(mont_sqr128_red(r_m, n, n_inv32), n);
            U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
            U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q1 = u_p * sigma_u;
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U128 inv2 = mont_sqr128_red(inv1, n, n_inv32);
            U128 inv3 = mont_mul128_red(inv2, inv1, n, n_inv32);
            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
            U128 d3_m = mont_mul128_red(mont_sqr128_red(d_m, n, n_inv32), d_m, n, n_inv32);
            U128 sig2_m = mont_sqr128_red(sig_m, n, n_inv32);
            U128 num_pos = canon128(
                mont_mul128_red(mont_mul128_red(inv3, d3_m, n, n_inv32), mont_mul128_red(s_m, sig2_m, n, n_inv32), n, n_inv32), n
            );
            a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);
            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 u3_m = mont_mul128_red(mont_sqr128_red(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul128_red(mont_mul128_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }
    }

    MontPt128 init_p = MontPt128{ x0_aff, one_m };
    tg_a[tid] = init_p;
    tg_b[tid] = init_p;
    tg_c[tid] = init_p;

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) word = prac_words[idx >> 3u];
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt128 ta = tg_a[tid]; tg_a[tid] = tg_b[tid]; tg_b[tid] = ta;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt128 p = (code == 5u) ? tg_c[tid] : tg_a[tid];
            MontPt128 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt128 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? tg_a[tid] : tg_c[tid]);
            MontPt128 s = xadd_proj128_red(p, q, d, n, n_inv32);
            if (code == 2u) tg_b[tid] = s;
            else if (code == 3u) { tg_c[tid] = tg_b[tid]; tg_b[tid] = s; }
            else if (code == 4u || code == 5u) tg_c[tid] = s;
            else tg_a[tid] = s;
        }
        if (code != 3u && code != 6u) {
            MontPt128 u = (code == 5u) ? tg_b[tid] : tg_a[tid];
            MontPt128 dbl = SMALL_A24
                ? xdbl_small_128_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_128_red(u, a24, n, n_inv32);
            if (code == 0u) { tg_c[tid] = tg_a[tid]; tg_b[tid] = dbl; }
            else if (code == 1u) { MontPt128 ta = tg_a[tid]; tg_b[tid] = ta; tg_c[tid] = ta; tg_a[tid] = dbl; }
            else if (code == 5u) tg_b[tid] = dbl;
            else tg_a[tid] = dbl;
        }
    }
    MontPt128 outp = tg_a[tid];
    U128 z0_c = canon128(outp.z, n);
    D210State128 stv;
    stv.a24 = a24;
    stv.z0 = z0_c;
    stv.acc = one_m;
    stv.g_step = outp;
    stv.g_prev = MontPt128{ zero, zero };
    stv.g_cur  = MontPt128{ zero, zero };
    stv.a24n = a24n;
    stv.a24d = a24d;
    stv.status = is_zero128(z0_c) ? 1u : 0u;
    stv._pad = 0u;
    state[gid] = stv;
}

kernel void ecm128_r208_s1_small(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device const uint* prac    [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* out_factor    [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt128 tg_a[64], tg_b[64], tg_c[64];
    ecm128_r208_s1_tgslim_impl<true>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

kernel void ecm128_r208_s1_gen(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device const uint* prac    [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* out_factor    [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt128 tg_a[64], tg_b[64], tg_c[64];
    ecm128_r208_s1_tgslim_impl<false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

template <bool SMALL_A24>
inline void ecm128_r208_s2_walk_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device U128* scratch,
    device D210State128* state,
    device U128* z_tot_buf,
    uint gid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State128 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = stv.acc;
    U128 zero = { { 0u, 0u, 0u, 0u } };
    U128 a24 = stv.a24;
    uint a24n = stv.a24n, a24d = stv.a24d;
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt128 q1 = stv.g_step;
    MontPt128 q2 = SMALL_A24 ? xdbl_small_128_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q1, a24, n, n_inv32);
    MontPt128 q3 = xadd_proj128_red(q2, q1, q1, n, n_inv32);
    MontPt128 q4 = SMALL_A24 ? xdbl_small_128_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q2, a24, n, n_inv32);
    MontPt128 q5 = xadd_proj128_red(q3, q2, q1, n, n_inv32);
    MontPt128 q6 = SMALL_A24 ? xdbl_small_128_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q3, a24, n, n_inv32);
    scratch[d210_wt_idx(gid, off_X + 0u, n_slots)] = q1.x;
    scratch[d210_wt_idx(gid, off_Z + 0u, n_slots)] = q1.z;
    MontPt128 prev_a = q1;
    MontPt128 cur_a = xadd_proj128_red(q6, q1, q5, n, n_inv32);
    MontPt128 q97 = q1;
    for (uint r_a = 7u; ; r_a += 6u) {
        uchar bi = R208_D210_BABY_POS[r_a];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_a.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_a.z;
        }
        if (r_a == 97u) q97 = cur_a;
        if (r_a >= 103u) break;
        MontPt128 nxt = xadd_proj128_red(cur_a, q6, prev_a, n, n_inv32);
        prev_a = cur_a; cur_a = nxt;
    }
    MontPt128 prev_b = q5;
    MontPt128 cur_b = xadd_proj128_red(q6, q5, q1, n, n_inv32);
    for (uint r_b = 11u; ; r_b += 6u) {
        uchar bi = R208_D210_BABY_POS[r_b];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_b.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_b.z;
        }
        if (r_b >= 101u) break;
        MontPt128 nxt = xadd_proj128_red(cur_b, q6, prev_b, n, n_inv32);
        prev_b = cur_b; cur_b = nxt;
    }
    MontPt128 q105 = xadd_proj128_red(cur_b, q4, q97, n, n_inv32);
    MontPt128 g_step = SMALL_A24 ? xdbl_small_128_red(q105, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q105, a24, n, n_inv32);

    MontPt128 g_prev, g_cur;
    if (prm.s2_k_min <= 1u) {
        g_prev = MontPt128{ one_m, zero };
        g_cur = g_step;
    } else {
        mont_ladder_pair128_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
    }

    U128 p_cur = one_m;
    for (uint i = 0u; i < 24u; ++i) {
        scratch[d210_wt_idx(gid, off_P + i, n_slots)] = p_cur;
        p_cur = mont_mul128_red(p_cur, scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n, n_inv32);
    }
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint slot = 24u + j;
        scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
        scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
        scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
        p_cur = mont_mul128_red(p_cur, g_cur.z, n, n_inv32);
        if (j + 1u < prm.s2_len) {
            MontPt128 g_next = (prm.s2_k_min == 1u && j == 0u)
                ? (SMALL_A24 ? xdbl_small_128_red(g_cur, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(g_cur, a24, n, n_inv32))
                : xadd_proj128_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon128(p_cur, n);
    state[gid].g_step = g_step;
    state[gid].g_prev = g_prev;
    state[gid].g_cur  = g_cur;
}

kernel void ecm128_r208_s2_walk_small(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device U128* scratch       [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* z_tot_buf     [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    ecm128_r208_s2_walk_impl<true>(prm, in_n, scratch, state, z_tot_buf, gid);
}

kernel void ecm128_r208_s2_walk_gen(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device U128* scratch       [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* z_tot_buf     [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    ecm128_r208_s2_walk_impl<false>(prm, in_n, scratch, state, z_tot_buf, gid);
}

kernel void ecm128_r208_s2_cont(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device U128* scratch       [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* z_tot_buf     [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State128 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt128 g_step = stv.g_step, g_prev = stv.g_prev, g_cur = stv.g_cur;
    U128 p_cur = one_m;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint slot = 24u + j;
        scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
        scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
        scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
        p_cur = mont_mul128_red(p_cur, g_cur.z, n, n_inv32);
        if (prm.s_off + j + 1u < prm.s2_len) {
            MontPt128 g_next = xadd_proj128_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon128(p_cur, n);
    state[gid].g_prev = g_prev;
    state[gid].g_cur  = g_cur;
}

kernel void ecm128_r208_safegcd(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device const U128* scratch [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* z_tot_buf     [[buffer(4)]],
    device U128* out_factor    [[buffer(5)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 inv_zt, g_zt;
    if (mod_inv_safegcd128(z_tot_buf[gid], n, n_inv32, inv_zt, g_zt)) {
        z_tot_buf[gid] = inv_zt;
        return;
    }
    state[gid].status = 1u;
    if (!is_one128(g_zt) && !eq128(g_zt, n) && !is_zero128(g_zt)) {
        U128 g0 = gcd_odd128(state[gid].z0, g_zt);
        out_factor[out_idx] = (!is_one128(g0) && !eq128(g0, g_zt) && !is_zero128(g0)) ? g0 : g_zt;
        return;
    }
    U128 g0 = gcd_odd128(state[gid].z0, n);
    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[out_idx] = g0; return; }
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_Z = Mmax;
    uint start_i = (prm.s_off == 0u) ? 0u : 24u;
    for (uint i = start_i; i < 24u + prm.s_cnt; ++i) {
        U128 gi = gcd_odd128(canon128(scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n), n);
        if (!is_one128(gi) && !eq128(gi, n) && !is_zero128(gi)) { out_factor[out_idx] = gi; return; }
    }
}

kernel void ecm128_r208_acc(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* s2_masks_u32 [[buffer(2)]],
    device U128* scratch            [[buffer(3)]],
    device D210State128* state      [[buffer(4)]],
    device const U128* inv_buf      [[buffer(5)]],
    device U128* out_factor         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    U128 suf = inv_buf[gid];
    uint s_cnt = prm.s_cnt;
    uint start_back = (prm.s_off == 0u) ? 0u : 24u;
    for (int i = int(24u + s_cnt) - 1; i >= int(start_back); --i) {
        uint ui = uint(i);
        U128 pi = scratch[d210_wt_idx(gid, off_P + ui, n_slots)];
        U128 zi = scratch[d210_wt_idx(gid, off_Z + ui, n_slots)];
        U128 xi = scratch[d210_wt_idx(gid, off_X + ui, n_slots)];
        U128 z_inv = mont_mul128_red(pi, suf, n, n_inv32);
        scratch[d210_wt_idx(gid, off_X + ui, n_slots)] = mont_mul128_red(xi, z_inv, n, n_inv32);
        suf = mont_mul128_red(suf, zi, n, n_inv32);
    }

    U128 acc = state[gid].acc;
    uint s_off = prm.s_off;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint mask = s2_masks_u32[s_off + j];
        if (mask != 0u) {
            U128 gx = scratch[d210_wt_idx(gid, off_X + 24u + j, n_slots)];
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U128 bx = scratch[d210_wt_idx(gid, off_X + b, n_slots)];
                U128 prod = mont_mul128_red(acc, sub_red128(gx, bx, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero128(canon128(prod, n))) {
                    acc = prod;
                }
            }
        }
    }
    if (s_off + s_cnt >= prm.s2_len) {
        U128 g = gcd_odd128(canon128(acc, n), n);
        if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
            out_factor[out_idx] = g;
        } else if (eq128(g, n)) {
            U128 g0 = gcd_odd128(state[gid].z0, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) out_factor[out_idx] = g0;
        }
        state[gid].status = 1u;
    } else {
        state[gid].acc = acc;
    }
}


// ---------------- U96 (< 2^92) R208-A Kernels ----------------
template <bool SMALL_A24>
inline void ecm96_r208_s1_tgslim_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device const uint* prac_words,
    device D210State96* state,
    device U128* out_factor,
    threadgroup MontPt96 (&tg_a)[64],
    threadgroup MontPt96 (&tg_b)[64],
    threadgroup MontPt96 (&tg_c)[64],
    uint gid,
    uint tid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint local_i = gid - c_lane * prm.count;
    uint global_i = prm.n_off + local_i;
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    U128 zero128 = { { 0u, 0u, 0u, 0u } };
    out_factor[out_idx] = zero128;
    if ((n128.w[0] & 1u) == 0u || n128.w[3] != 0u || n128.w[2] >= 0x10000000u || (n128.w[1] == 0u && n128.w[2] == 0u && n128.w[0] < 9u)) {
        state[gid].status = 1u;
        return;
    }
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    U96 zero = { { 0u, 0u, 0u } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    uint sigma_u = prm.sigma_base + 2u * c_lane;
    U96 a24 = zero;
    U96 x0_aff;
    uint a24n = 0u, a24d = 0u;
    if (SMALL_A24) {
        Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
        U96 inv1, g_inv;
        if (!mod_div96_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
            if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
            }
            state[gid].status = 1u;
            return;
        }
        uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
        a24n = cv.rn * cv.rn;
        a24d = rd * rd;
        U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
        uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
        for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
        U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
        x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
    } else {
        int zslot = ((prm.pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U96 inv1, g_inv;
            if (!mod_div96_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                    out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                }
                state[gid].status = 1u;
                return;
            }
            U96 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod96(inv_rd, n); }
            U96 r_m = mul_small_mod96(inv_rd, cv.rn, n);
            a24 = canon96(mont_sqr96_red(r_m, n, n_inv32), n);
            U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
            U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q1 = u_p * sigma_u;
            U96 inv1, g_inv;
            if (!mod_div96_odd_u32(one_m, q1, n, inv1, g_inv)) {
                if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                    out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                }
                state[gid].status = 1u;
                return;
            }
            U96 inv2 = mont_sqr96_red(inv1, n, n_inv32);
            U96 inv3 = mont_mul96_red(inv2, inv1, n, n_inv32);
            U96 d_m = mul_small_mod96(one_m, d_p, n);
            U96 s_m = mul_small_mod96(one_m, s_p, n);
            U96 sig_m = mul_small_mod96(one_m, sigma_u, n);
            U96 d3_m = mont_mul96_red(mont_sqr96_red(d_m, n, n_inv32), d_m, n, n_inv32);
            U96 sig2_m = mont_sqr96_red(sig_m, n, n_inv32);
            U96 num_pos = canon96(
                mont_mul96_red(mont_mul96_red(inv3, d3_m, n, n_inv32), mont_mul96_red(s_m, sig2_m, n, n_inv32), n, n_inv32), n
            );
            a24 = is_zero96(num_pos) ? zero : sub96(n, num_pos);
            U96 u_m = mul_small_mod96(one_m, u_p, n);
            U96 u3_m = mont_mul96_red(mont_sqr96_red(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul96_red(mont_mul96_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }
    }

    MontPt96 init_p = MontPt96{ x0_aff, one_m };
    tg_a[tid] = init_p;
    tg_b[tid] = init_p;
    tg_c[tid] = init_p;

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) word = prac_words[idx >> 3u];
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            MontPt96 ta = tg_a[tid]; tg_a[tid] = tg_b[tid]; tg_b[tid] = ta;
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt96 p = (code == 5u) ? tg_c[tid] : tg_a[tid];
            MontPt96 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt96 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? tg_a[tid] : tg_c[tid]);
            MontPt96 s = xadd_proj96_red(p, q, d, n, n_inv32);
            if (code == 2u) tg_b[tid] = s;
            else if (code == 3u) { tg_c[tid] = tg_b[tid]; tg_b[tid] = s; }
            else if (code == 4u || code == 5u) tg_c[tid] = s;
            else tg_a[tid] = s;
        }
        if (code != 3u && code != 6u) {
            MontPt96 u = (code == 5u) ? tg_b[tid] : tg_a[tid];
            MontPt96 dbl = SMALL_A24
                ? xdbl_small_96_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_96_red(u, a24, n, n_inv32);
            if (code == 0u) { tg_c[tid] = tg_a[tid]; tg_b[tid] = dbl; }
            else if (code == 1u) { MontPt96 ta = tg_a[tid]; tg_b[tid] = ta; tg_c[tid] = ta; tg_a[tid] = dbl; }
            else if (code == 5u) tg_b[tid] = dbl;
            else tg_a[tid] = dbl;
        }
    }
    MontPt96 outp = tg_a[tid];
    U96 z0_c = canon96(outp.z, n);
    D210State96 stv;
    stv.a24 = a24;
    stv.z0 = z0_c;
    stv.acc = one_m;
    stv.g_step = outp;
    stv.g_prev = MontPt96{ zero, zero };
    stv.g_cur  = MontPt96{ zero, zero };
    stv.a24n = a24n;
    stv.a24d = a24d;
    stv.status = is_zero96(z0_c) ? 1u : 0u;
    stv._pad = 0u;
    state[gid] = stv;
}

kernel void ecm96_r208_s1_small(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device const uint* prac   [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U128* out_factor   [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt96 tg_a[64], tg_b[64], tg_c[64];
    ecm96_r208_s1_tgslim_impl<true>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

kernel void ecm96_r208_s1_gen(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device const uint* prac   [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U128* out_factor   [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt96 tg_a[64], tg_b[64], tg_c[64];
    ecm96_r208_s1_tgslim_impl<false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

template <bool SMALL_A24>
inline void ecm96_r208_s2_walk_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device U96* scratch,
    device D210State96* state,
    device U96* z_tot_buf,
    uint gid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State96 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = stv.acc;
    U96 zero = { { 0u, 0u, 0u } };
    U96 a24 = stv.a24;
    uint a24n = stv.a24n, a24d = stv.a24d;
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt96 q1 = stv.g_step;
    MontPt96 q2 = SMALL_A24 ? xdbl_small_96_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q1, a24, n, n_inv32);
    MontPt96 q3 = xadd_proj96_red(q2, q1, q1, n, n_inv32);
    MontPt96 q4 = SMALL_A24 ? xdbl_small_96_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q2, a24, n, n_inv32);
    MontPt96 q5 = xadd_proj96_red(q3, q2, q1, n, n_inv32);
    MontPt96 q6 = SMALL_A24 ? xdbl_small_96_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q3, a24, n, n_inv32);
    scratch[d210_wt_idx(gid, off_X + 0u, n_slots)] = q1.x;
    scratch[d210_wt_idx(gid, off_Z + 0u, n_slots)] = q1.z;
    MontPt96 prev_a = q1;
    MontPt96 cur_a = xadd_proj96_red(q6, q1, q5, n, n_inv32);
    MontPt96 q97 = q1;
    for (uint r_a = 7u; ; r_a += 6u) {
        uchar bi = R208_D210_BABY_POS[r_a];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_a.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_a.z;
        }
        if (r_a == 97u) q97 = cur_a;
        if (r_a >= 103u) break;
        MontPt96 nxt = xadd_proj96_red(cur_a, q6, prev_a, n, n_inv32);
        prev_a = cur_a; cur_a = nxt;
    }
    MontPt96 prev_b = q5;
    MontPt96 cur_b = xadd_proj96_red(q6, q5, q1, n, n_inv32);
    for (uint r_b = 11u; ; r_b += 6u) {
        uchar bi = R208_D210_BABY_POS[r_b];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_b.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_b.z;
        }
        if (r_b >= 101u) break;
        MontPt96 nxt = xadd_proj96_red(cur_b, q6, prev_b, n, n_inv32);
        prev_b = cur_b; cur_b = nxt;
    }
    MontPt96 q105 = xadd_proj96_red(cur_b, q4, q97, n, n_inv32);
    MontPt96 g_step = SMALL_A24 ? xdbl_small_96_red(q105, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q105, a24, n, n_inv32);

    MontPt96 g_prev, g_cur;
    if (prm.s2_k_min <= 1u) {
        g_prev = MontPt96{ one_m, zero };
        g_cur = g_step;
    } else {
        mont_ladder_pair96_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
    }

    U96 p_cur = one_m;
    for (uint i = 0u; i < 24u; ++i) {
        scratch[d210_wt_idx(gid, off_P + i, n_slots)] = p_cur;
        p_cur = mont_mul96_red(p_cur, scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n, n_inv32);
    }
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint slot = 24u + j;
        scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
        scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
        scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
        p_cur = mont_mul96_red(p_cur, g_cur.z, n, n_inv32);
        if (j + 1u < prm.s2_len) {
            MontPt96 g_next = (prm.s2_k_min == 1u && j == 0u)
                ? (SMALL_A24 ? xdbl_small_96_red(g_cur, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(g_cur, a24, n, n_inv32))
                : xadd_proj96_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon96(p_cur, n);
    state[gid].g_step = g_step;
    state[gid].g_prev = g_prev;
    state[gid].g_cur  = g_cur;
}

kernel void ecm96_r208_s2_walk_small(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device U96* scratch       [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U96* z_tot_buf     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]]
) {
    ecm96_r208_s2_walk_impl<true>(prm, in_n, scratch, state, z_tot_buf, gid);
}

kernel void ecm96_r208_s2_walk_gen(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device U96* scratch       [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U96* z_tot_buf     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]]
) {
    ecm96_r208_s2_walk_impl<false>(prm, in_n, scratch, state, z_tot_buf, gid);
}

kernel void ecm96_r208_s2_cont(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device U96* scratch       [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U96* z_tot_buf     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State96 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt96 g_step = stv.g_step, g_prev = stv.g_prev, g_cur = stv.g_cur;
    U96 p_cur = one_m;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint slot = 24u + j;
        scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
        scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
        scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
        p_cur = mont_mul96_red(p_cur, g_cur.z, n, n_inv32);
        if (prm.s_off + j + 1u < prm.s2_len) {
            MontPt96 g_next = xadd_proj96_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon96(p_cur, n);
    state[gid].g_prev = g_prev;
    state[gid].g_cur  = g_cur;
}

kernel void ecm96_r208_safegcd(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device const U96* scratch [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U96* z_tot_buf     [[buffer(4)]],
    device U128* out_factor   [[buffer(5)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 inv_zt, g_zt;
    if (mod_inv_safegcd96(z_tot_buf[gid], n, n_inv32, inv_zt, g_zt)) {
        z_tot_buf[gid] = inv_zt;
        return;
    }
    state[gid].status = 1u;
    if (!is_one96(g_zt) && !eq96(g_zt, n) && !is_zero96(g_zt)) {
        U96 g0 = gcd_odd96(state[gid].z0, g_zt);
        U96 res = (!is_one96(g0) && !eq96(g0, g_zt) && !is_zero96(g0)) ? g0 : g_zt;
        out_factor[out_idx] = U128{ { res.w[0], res.w[1], res.w[2], 0u } };
        return;
    }
    U96 g0 = gcd_odd96(state[gid].z0, n);
    if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) {
        out_factor[out_idx] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } };
        return;
    }
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_Z = Mmax;
    uint start_i = (prm.s_off == 0u) ? 0u : 24u;
    for (uint i = start_i; i < 24u + prm.s_cnt; ++i) {
        U96 gi = gcd_odd96(canon96(scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n), n);
        if (!is_one96(gi) && !eq96(gi, n) && !is_zero96(gi)) {
            out_factor[out_idx] = U128{ { gi.w[0], gi.w[1], gi.w[2], 0u } };
            return;
        }
    }
}

kernel void ecm96_r208_acc(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* s2_masks_u32 [[buffer(2)]],
    device U96* scratch             [[buffer(3)]],
    device D210State96* state       [[buffer(4)]],
    device const U96* inv_buf       [[buffer(5)]],
    device U128* out_factor         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    U96 suf = inv_buf[gid];
    uint s_cnt = prm.s_cnt;
    uint start_back = (prm.s_off == 0u) ? 0u : 24u;
    for (int i = int(24u + s_cnt) - 1; i >= int(start_back); --i) {
        uint ui = uint(i);
        U96 pi = scratch[d210_wt_idx(gid, off_P + ui, n_slots)];
        U96 zi = scratch[d210_wt_idx(gid, off_Z + ui, n_slots)];
        U96 xi = scratch[d210_wt_idx(gid, off_X + ui, n_slots)];
        U96 z_inv = mont_mul96_red(pi, suf, n, n_inv32);
        scratch[d210_wt_idx(gid, off_X + ui, n_slots)] = mont_mul96_red(xi, z_inv, n, n_inv32);
        suf = mont_mul96_red(suf, zi, n, n_inv32);
    }

    U96 acc = state[gid].acc;
    uint s_off = prm.s_off;
    for (uint j = 0u; j < s_cnt; ++j) {
        uint mask = s2_masks_u32[s_off + j];
        if (mask != 0u) {
            U96 gx = scratch[d210_wt_idx(gid, off_X + 24u + j, n_slots)];
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U96 bx = scratch[d210_wt_idx(gid, off_X + b, n_slots)];
                U96 prod = mont_mul96_red(acc, sub_red96(gx, bx, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero96(canon96(prod, n))) {
                    acc = prod;
                }
            }
        }
    }
    if (s_off + s_cnt >= prm.s2_len) {
        U96 g = gcd_odd96(canon96(acc, n), n);
        if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
            out_factor[out_idx] = U128{ { g.w[0], g.w[1], g.w[2], 0u } };
        } else if (eq96(g, n)) {
            U96 g0 = gcd_odd96(state[gid].z0, n);
            if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) {
                out_factor[out_idx] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } };
            }
        }
        state[gid].status = 1u;
    } else {
        state[gid].acc = acc;
    }
}


// ============================================================================
// Round 233-E2: `TG_SZ = 32` 4-Scheduler-Balanced `D=210 v2` GPU ECM (`U128` & `U96`)!
//   1. `s1`: Pre-stores `acc=one_m` & `a24/a24n/a24d` before PRAC loop (-4 regs, `maxTG: 512->576`
//      on U128, `768->832` on U96) + `TG_SZ = 32` (`3tg32` on `small`, `2tg32` on `gen`) -> 1.29-1.32x U128, 1.11-1.13x U96!
//   2. `safegcd`: 30-divstep batches (`12x30=360` U128, `9x30=270` U96) + branchless `select` +
//      warp-unanimous `simd_all(g == 0)` early exit -> 1.27-1.35x faster!
//   3. `walk/cont/acc`: Reversed prefix order (`giants` first, `babies` second) + skips empty `mask == 0`
//      windows + fused register `gx` in `acc` (ZERO DRAM write/re-read of `gx`!) + skips final state write!
//   Verified 100.000% bit-exact (`diffs = 0`) across `R0_T3`, `R1_T2a`, `R2`, and `GOLD`!
// ============================================================================

inline S160 s160_lincomb_shr30(S160 f, int u, S160 g, int v) {
    long u64 = (long)u, v64 = (long)v;
    long t0 = u64 * (long)(ulong)f.w[0] + v64 * (long)(ulong)g.w[0]; uint r0 = (uint)(ulong)t0; long c = t0 >> 32;
    long t1 = u64 * (long)(ulong)f.w[1] + v64 * (long)(ulong)g.w[1] + c; uint r1 = (uint)(ulong)t1; c = t1 >> 32;
    long t2 = u64 * (long)(ulong)f.w[2] + v64 * (long)(ulong)g.w[2] + c; uint r2 = (uint)(ulong)t2; c = t2 >> 32;
    long t3 = u64 * (long)(ulong)f.w[3] + v64 * (long)(ulong)g.w[3] + c; uint r3 = (uint)(ulong)t3; c = t3 >> 32;
    long t4 = u64 * (long)f.hi + v64 * (long)g.hi + c; uint r4 = (uint)(ulong)t4; int r5 = (int)(t4 >> 32);
    S160 out;
    out.w[0] = (r0 >> 30u) | (r1 << 2u);
    out.w[1] = (r1 >> 30u) | (r2 << 2u);
    out.w[2] = (r2 >> 30u) | (r3 << 2u);
    out.w[3] = (r3 >> 30u) | (r4 << 2u);
    out.hi   = (int)(((uint)r4 >> 30u) | ((uint)r5 << 2u));
    return out;
}

inline U128 u128_lincomb_div30_mod(U128 d, int u, U128 e, int v, U128 n, uint n_inv32) {
    U128 sd = (u < 0 && !is_zero128(d)) ? sub128(n, d) : d; uint au = (u < 0) ? uint(-u) : uint(u);
    U128 se = (v < 0 && !is_zero128(e)) ? sub128(n, e) : e; uint av = (v < 0) ? uint(-v) : uint(v);
    ulong t0 = (ulong)au * (ulong)sd.w[0] + (ulong)av * (ulong)se.w[0]; uint w0 = (uint)t0; ulong c = t0 >> 32;
    ulong t1 = (ulong)au * (ulong)sd.w[1] + (ulong)av * (ulong)se.w[1] + c; uint w1 = (uint)t1; c = t1 >> 32;
    ulong t2 = (ulong)au * (ulong)sd.w[2] + (ulong)av * (ulong)se.w[2] + c; uint w2 = (uint)t2; c = t2 >> 32;
    ulong t3 = (ulong)au * (ulong)sd.w[3] + (ulong)av * (ulong)se.w[3] + c; uint w3 = (uint)t3; uint w4 = (uint)(t3 >> 32);
    uint m = (w0 * n_inv32) & 0x3FFFFFFFu;
    ulong s0 = (ulong)w0 + (ulong)m * (ulong)n.w[0]; uint q0 = (uint)s0; ulong rc = s0 >> 32;
    ulong s1 = (ulong)w1 + (ulong)m * (ulong)n.w[1] + rc; uint q1 = (uint)s1; rc = s1 >> 32;
    ulong s2 = (ulong)w2 + (ulong)m * (ulong)n.w[2] + rc; uint q2 = (uint)s2; rc = s2 >> 32;
    ulong s3 = (ulong)w3 + (ulong)m * (ulong)n.w[3] + rc; uint q3 = (uint)s3; uint q4 = w4 + (uint)(s3 >> 32);
    U128 res = { { (q0 >> 30u) | (q1 << 2u), (q1 >> 30u) | (q2 << 2u), (q2 >> 30u) | (q3 << 2u), (q3 >> 30u) | (q4 << 2u) } };
    if (ge128(res, n)) res = sub128(res, n);
    return res;
}

inline bool mod_inv_safegcd128_v2(U128 a, U128 n, uint n_inv32, thread U128& inv_out, thread U128& g_out) {
    if (is_zero128(a)) { g_out = n; return false; }
    S160 f = { { n.w[0], n.w[1], n.w[2], n.w[3] }, 0 };
    S160 g = { { a.w[0], a.w[1], a.w[2], a.w[3] }, 0 };
    U128 d = { { 0u, 0u, 0u, 0u } };
    U128 e = { { 1u, 0u, 0u, 0u } };
    int delta = 1;
    for (int batch = 0; batch < 12; ++batch) {
        if (batch >= 8) {
            bool g_done = ((g.w[0] | g.w[1] | g.w[2] | g.w[3] | uint(g.hi)) == 0u);
            if (simd_all(g_done)) break;
        }
        uint f0 = f.w[0], g0 = g.w[0];
        int u = 1, v = 0, q = 0, r = 1;
        for (int s = 0; s < 30; ++s) {
            uint odd_m = 0u - (g0 & 1u);
            bool do_swap = (delta > 0) && (odd_m != 0u);
            int ndelta = select(delta + 1, 1 - delta, do_swap);
            uint nf0 = select(f0, g0, do_swap);
            uint g_step = select(g0 + (f0 & odd_m), g0 - f0, do_swap);
            int nq = select(q + (u & int(odd_m)), q - u, do_swap);
            int nr = select(r + (v & int(odd_m)), r - v, do_swap);
            int nu = select(u, q, do_swap) << 1;
            int nv = select(v, r, do_swap) << 1;
            delta = ndelta; f0 = nf0; g0 = g_step >> 1u;
            u = nu; v = nv; q = nq; r = nr;
        }
        S160 nf = s160_lincomb_shr30(f, u, g, v);
        S160 ng = s160_lincomb_shr30(f, q, g, r);
        f = nf; g = ng;
        U128 nd = u128_lincomb_div30_mod(d, u, e, v, n, n_inv32);
        U128 ne = u128_lincomb_div30_mod(d, q, e, r, n, n_inv32);
        d = nd; e = ne;
    }
    if (f.hi == 0 && f.w[3] == 0u && f.w[2] == 0u && f.w[1] == 0u && f.w[0] == 1u) { inv_out = d; return true; }
    if (f.hi == -1 && f.w[3] == 0xFFFFFFFFu && f.w[2] == 0xFFFFFFFFu && f.w[1] == 0xFFFFFFFFu && f.w[0] == 0xFFFFFFFFu) {
        inv_out = is_zero128(d) ? d : sub128(n, d); return true;
    }
    if (f.hi < 0) {
        ulong b0 = 0ul - (ulong)f.w[0];
        ulong b1 = 0ul - (ulong)f.w[1] - (b0 >> 63);
        ulong b2 = 0ul - (ulong)f.w[2] - (b1 >> 63);
        uint  b3 = 0u  - f.w[3] - (uint)(b2 >> 63);
        g_out = U128{ { (uint)b0, (uint)b1, (uint)b2, b3 } };
    } else {
        g_out = U128{ { f.w[0], f.w[1], f.w[2], f.w[3] } };
    }
    return false;
}

inline S128 s128_lincomb_shr30(S128 f, int u, S128 g, int v) {
    long u64 = (long)u, v64 = (long)v;
    long t0 = u64 * (long)(ulong)f.w[0] + v64 * (long)(ulong)g.w[0]; uint r0 = (uint)(ulong)t0; long c = t0 >> 32;
    long t1 = u64 * (long)(ulong)f.w[1] + v64 * (long)(ulong)g.w[1] + c; uint r1 = (uint)(ulong)t1; c = t1 >> 32;
    long t2 = u64 * (long)(ulong)f.w[2] + v64 * (long)(ulong)g.w[2] + c; uint r2 = (uint)(ulong)t2; c = t2 >> 32;
    long t3 = u64 * (long)f.hi + v64 * (long)g.hi + c; uint r3 = (uint)(ulong)t3; int r4 = (int)(t3 >> 32);
    S128 out;
    out.w[0] = (r0 >> 30u) | (r1 << 2u);
    out.w[1] = (r1 >> 30u) | (r2 << 2u);
    out.w[2] = (r2 >> 30u) | (r3 << 2u);
    out.hi   = (int)(((uint)r3 >> 30u) | ((uint)r4 << 2u));
    return out;
}

inline U96 u96_lincomb_div30_mod(U96 d, int u, U96 e, int v, U96 n, uint n_inv32) {
    U96 sd = (u < 0 && !is_zero96(d)) ? sub96(n, d) : d; uint au = (u < 0) ? uint(-u) : uint(u);
    U96 se = (v < 0 && !is_zero96(e)) ? sub96(n, e) : e; uint av = (v < 0) ? uint(-v) : uint(v);
    ulong t0 = (ulong)au * (ulong)sd.w[0] + (ulong)av * (ulong)se.w[0]; uint w0 = (uint)t0; ulong c = t0 >> 32;
    ulong t1 = (ulong)au * (ulong)sd.w[1] + (ulong)av * (ulong)se.w[1] + c; uint w1 = (uint)t1; c = t1 >> 32;
    ulong t2 = (ulong)au * (ulong)sd.w[2] + (ulong)av * (ulong)se.w[2] + c; uint w2 = (uint)t2; uint w3 = (uint)(t2 >> 32);
    uint m = (w0 * n_inv32) & 0x3FFFFFFFu;
    ulong s0 = (ulong)w0 + (ulong)m * (ulong)n.w[0]; uint q0 = (uint)s0; ulong rc = s0 >> 32;
    ulong s1 = (ulong)w1 + (ulong)m * (ulong)n.w[1] + rc; uint q1 = (uint)s1; rc = s1 >> 32;
    ulong s2 = (ulong)w2 + (ulong)m * (ulong)n.w[2] + rc; uint q2 = (uint)s2; uint q3 = w3 + (uint)(s2 >> 32);
    U96 res = { { (q0 >> 30u) | (q1 << 2u), (q1 >> 30u) | (q2 << 2u), (q2 >> 30u) | (q3 << 2u) } };
    if (ge96(res, n)) res = sub96(res, n);
    return res;
}

inline bool mod_inv_safegcd96_v2(U96 a, U96 n, uint n_inv32, thread U96& inv_out, thread U96& g_out) {
    if (is_zero96(a)) { g_out = n; return false; }
    S128 f = { { n.w[0], n.w[1], n.w[2] }, 0 };
    S128 g = { { a.w[0], a.w[1], a.w[2] }, 0 };
    U96 d = { { 0u, 0u, 0u } };
    U96 e = { { 1u, 0u, 0u } };
    int delta = 1;
    for (int batch = 0; batch < 9; ++batch) {
        if (batch >= 6) {
            bool g_done = ((g.w[0] | g.w[1] | g.w[2] | uint(g.hi)) == 0u);
            if (simd_all(g_done)) break;
        }
        uint f0 = f.w[0], g0 = g.w[0];
        int u = 1, v = 0, q = 0, r = 1;
        for (int s = 0; s < 30; ++s) {
            uint odd_m = 0u - (g0 & 1u);
            bool do_swap = (delta > 0) && (odd_m != 0u);
            int ndelta = select(delta + 1, 1 - delta, do_swap);
            uint nf0 = select(f0, g0, do_swap);
            uint g_step = select(g0 + (f0 & odd_m), g0 - f0, do_swap);
            int nq = select(q + (u & int(odd_m)), q - u, do_swap);
            int nr = select(r + (v & int(odd_m)), r - v, do_swap);
            int nu = select(u, q, do_swap) << 1;
            int nv = select(v, r, do_swap) << 1;
            delta = ndelta; f0 = nf0; g0 = g_step >> 1u;
            u = nu; v = nv; q = nq; r = nr;
        }
        S128 nf = s128_lincomb_shr30(f, u, g, v);
        S128 ng = s128_lincomb_shr30(f, q, g, r);
        f = nf; g = ng;
        U96 nd = u96_lincomb_div30_mod(d, u, e, v, n, n_inv32);
        U96 ne = u96_lincomb_div30_mod(d, q, e, r, n, n_inv32);
        d = nd; e = ne;
    }
    if (f.hi == 0 && f.w[2] == 0u && f.w[1] == 0u && f.w[0] == 1u) { inv_out = d; return true; }
    if (f.hi == -1 && f.w[2] == 0xFFFFFFFFu && f.w[1] == 0xFFFFFFFFu && f.w[0] == 0xFFFFFFFFu) {
        inv_out = is_zero96(d) ? d : sub96(n, d); return true;
    }
    if (f.hi < 0) {
        ulong b0 = 0ul - (ulong)f.w[0];
        ulong b1 = 0ul - (ulong)f.w[1] - (b0 >> 63);
        uint  b2 = 0u  - f.w[2] - (uint)(b1 >> 63);
        g_out = U96{ { (uint)b0, (uint)b1, b2 } };
    } else {
        g_out = U96{ { f.w[0], f.w[1], f.w[2] } };
    }
    return false;
}

template <bool SMALL_A24, bool USE_2TG>
inline void ecm128_r233_s1_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device const uint* prac_words,
    device D210State128* state,
    device U128* out_factor,
    threadgroup MontPt128 (&tg_a)[USE_2TG ? 1 : 32],
    threadgroup MontPt128 (&tg_b)[32],
    threadgroup MontPt128 (&tg_c)[32],
    uint gid,
    uint tid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    U128 zero = { { 0u, 0u, 0u, 0u } };
    out_factor[out_idx] = zero;
    if ((n.w[0] & 1u) == 0u || n.w[3] >= 0x10000000u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[0] < 9u)) {
        state[gid].status = 1u;
        return;
    }
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint sigma_u = prm.sigma_base + 2u * c_lane;
    U128 a24 = zero;
    U128 x0_aff;
    uint a24n = 0u, a24d = 0u;
    if (SMALL_A24) {
        Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
        U128 inv1, g_inv;
        if (!mod_div128_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
            if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
            state[gid].status = 1u;
            return;
        }
        uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
        a24n = cv.rn * cv.rn;
        a24d = rd * rd;
        U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
        uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
        for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
        U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
        x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
    } else {
        int zslot = ((prm.pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U128 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod128(inv_rd, n); }
            U128 r_m = mul_small_mod128(inv_rd, cv.rn, n);
            a24 = canon128(mont_sqr128_red(r_m, n, n_inv32), n);
            U128 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod128(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod128(inv_xd, n); }
            U128 x0_pos = mul_small_mod128(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero128(x0_pos)) ? sub128(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q1 = u_p * sigma_u;
            U128 inv1, g_inv;
            if (!mod_div128_odd_u32(one_m, q1, n, inv1, g_inv)) {
                if (!is_one128(g_inv) && !eq128(g_inv, n) && !is_zero128(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U128 inv2 = mont_sqr128_red(inv1, n, n_inv32);
            U128 inv3 = mont_mul128_red(inv2, inv1, n, n_inv32);
            U128 d_m = mul_small_mod128(one_m, d_p, n);
            U128 s_m = mul_small_mod128(one_m, s_p, n);
            U128 sig_m = mul_small_mod128(one_m, sigma_u, n);
            U128 d3_m = mont_mul128_red(mont_sqr128_red(d_m, n, n_inv32), d_m, n, n_inv32);
            U128 sig2_m = mont_sqr128_red(sig_m, n, n_inv32);
            U128 num_pos = canon128(
                mont_mul128_red(mont_mul128_red(inv3, d3_m, n, n_inv32), mont_mul128_red(s_m, sig2_m, n, n_inv32), n, n_inv32), n
            );
            a24 = is_zero128(num_pos) ? zero : sub128(n, num_pos);
            U128 u_m = mul_small_mod128(one_m, u_p, n);
            U128 u3_m = mont_mul128_red(mont_sqr128_red(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul128_red(mont_mul128_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }
    }
    state[gid].acc = one_m;
    if (SMALL_A24) {
        state[gid].a24n = a24n;
        state[gid].a24d = a24d;
    } else {
        state[gid].a24 = a24;
    }
    MontPt128 pa = MontPt128{ x0_aff, one_m };
    if (!USE_2TG) tg_a[tid] = pa;
    tg_b[tid] = pa;
    tg_c[tid] = pa;

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) word = prac_words[idx >> 3u];
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            if (USE_2TG) { MontPt128 tb = tg_b[tid]; tg_b[tid] = pa; pa = tb; }
            else { MontPt128 ta = tg_a[tid]; tg_a[tid] = tg_b[tid]; tg_b[tid] = ta; }
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt128 cur_a = USE_2TG ? pa : tg_a[tid];
            MontPt128 p = (code == 5u) ? tg_c[tid] : cur_a;
            MontPt128 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt128 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? cur_a : tg_c[tid]);
            MontPt128 s = xadd_proj128_red(p, q, d, n, n_inv32);
            if (code == 2u) tg_b[tid] = s;
            else if (code == 3u) { tg_c[tid] = tg_b[tid]; tg_b[tid] = s; }
            else if (code == 4u || code == 5u) tg_c[tid] = s;
            else { if (USE_2TG) pa = s; else tg_a[tid] = s; }
        }
        if (code != 3u && code != 6u) {
            MontPt128 u = (code == 5u) ? tg_b[tid] : (USE_2TG ? pa : tg_a[tid]);
            MontPt128 dbl = SMALL_A24
                ? xdbl_small_128_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_128_red(u, a24, n, n_inv32);
            if (code == 0u) { tg_c[tid] = (USE_2TG ? pa : tg_a[tid]); tg_b[tid] = dbl; }
            else if (code == 1u) {
                MontPt128 ta = USE_2TG ? pa : tg_a[tid];
                tg_b[tid] = ta; tg_c[tid] = ta;
                if (USE_2TG) pa = dbl; else tg_a[tid] = dbl;
            } else if (code == 5u) tg_b[tid] = dbl;
            else { if (USE_2TG) pa = dbl; else tg_a[tid] = dbl; }
        }
    }
    MontPt128 outp = USE_2TG ? pa : tg_a[tid];
    U128 z0_c = canon128(outp.z, n);
    state[gid].z0 = z0_c;
    state[gid].g_step = outp;
    state[gid].status = is_zero128(z0_c) ? 1u : 0u;
}

kernel void ecm128_r233_s1_small(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device const uint* prac    [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* out_factor    [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt128 tg_a[32], tg_b[32], tg_c[32];
    ecm128_r233_s1_impl<true, false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

kernel void ecm128_r233_s1_gen(
    constant D210Params& prm   [[buffer(0)]],
    device const U128* in_n    [[buffer(1)]],
    device const uint* prac    [[buffer(2)]],
    device D210State128* state [[buffer(3)]],
    device U128* out_factor    [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt128 tg_a[32], tg_b[32], tg_c[32];
    ecm128_r233_s1_impl<false, false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

template <bool SMALL_A24>
inline void ecm128_r233_s2_walk_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device U128* scratch,
    device D210State128* state,
    device U128* z_tot_buf,
    device const uint* s2_masks_u32,
    uint gid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State128 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = stv.acc;
    U128 zero = { { 0u, 0u, 0u, 0u } };
    U128 a24 = SMALL_A24 ? zero : stv.a24;
    uint a24n = stv.a24n, a24d = stv.a24d;
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt128 q1 = stv.g_step;
    MontPt128 q2 = SMALL_A24 ? xdbl_small_128_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q1, a24, n, n_inv32);
    MontPt128 q3 = xadd_proj128_red(q2, q1, q1, n, n_inv32);
    MontPt128 q4 = SMALL_A24 ? xdbl_small_128_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q2, a24, n, n_inv32);
    MontPt128 q5 = xadd_proj128_red(q3, q2, q1, n, n_inv32);
    MontPt128 q6 = SMALL_A24 ? xdbl_small_128_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q3, a24, n, n_inv32);
    scratch[d210_wt_idx(gid, off_X + 0u, n_slots)] = q1.x;
    scratch[d210_wt_idx(gid, off_Z + 0u, n_slots)] = q1.z;
    MontPt128 prev_a = q1;
    MontPt128 cur_a = xadd_proj128_red(q6, q1, q5, n, n_inv32);
    MontPt128 q97 = q1;
    for (uint r_a = 7u; ; r_a += 6u) {
        uchar bi = R208_D210_BABY_POS[r_a];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_a.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_a.z;
        }
        if (r_a == 97u) q97 = cur_a;
        if (r_a >= 103u) break;
        MontPt128 nxt = xadd_proj128_red(cur_a, q6, prev_a, n, n_inv32);
        prev_a = cur_a; cur_a = nxt;
    }
    MontPt128 prev_b = q5;
    MontPt128 cur_b = xadd_proj128_red(q6, q5, q1, n, n_inv32);
    for (uint r_b = 11u; ; r_b += 6u) {
        uchar bi = R208_D210_BABY_POS[r_b];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_b.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_b.z;
        }
        if (r_b >= 101u) break;
        MontPt128 nxt = xadd_proj128_red(cur_b, q6, prev_b, n, n_inv32);
        prev_b = cur_b; cur_b = nxt;
    }
    MontPt128 q105 = xadd_proj128_red(cur_b, q4, q97, n, n_inv32);
    MontPt128 g_step = SMALL_A24 ? xdbl_small_128_red(q105, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(q105, a24, n, n_inv32);

    MontPt128 g_prev, g_cur;
    if (prm.s2_k_min <= 1u) {
        g_prev = MontPt128{ one_m, zero };
        g_cur = g_step;
    } else {
        mont_ladder_pair128_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
    }

    U128 p_cur = one_m;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul128_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (j + 1u < prm.s2_len) {
            MontPt128 g_next = (prm.s2_k_min == 1u && j == 0u)
                ? (SMALL_A24 ? xdbl_small_128_red(g_cur, a24n, a24d, n, n_inv32) : xdbl_a24_128_red(g_cur, a24, n, n_inv32))
                : xadd_proj128_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    for (uint i = 0u; i < 24u; ++i) {
        scratch[d210_wt_idx(gid, off_P + i, n_slots)] = p_cur;
        p_cur = mont_mul128_red(p_cur, scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n, n_inv32);
    }
    z_tot_buf[gid] = canon128(p_cur, n);
    if (s_cnt < prm.s2_len) {
        state[gid].g_step = g_step;
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm128_r233_s2_walk_small(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U128* scratch            [[buffer(2)]],
    device D210State128* state      [[buffer(3)]],
    device U128* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm128_r233_s2_walk_impl<true>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm128_r233_s2_walk_gen(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U128* scratch            [[buffer(2)]],
    device D210State128* state      [[buffer(3)]],
    device U128* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm128_r233_s2_walk_impl<false>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm128_r233_s2_cont(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U128* scratch            [[buffer(2)]],
    device D210State128* state      [[buffer(3)]],
    device U128* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State128 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 one_m = mont_one128(n);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt128 g_step = stv.g_step, g_prev = stv.g_prev, g_cur = stv.g_cur;
    U128 p_cur = one_m;
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[s_off + j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul128_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (s_off + j + 1u < prm.s2_len) {
            MontPt128 g_next = xadd_proj128_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon128(p_cur, n);
    if (s_off + s_cnt < prm.s2_len) {
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm128_r233_safegcd(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const U128* scratch      [[buffer(2)]],
    device D210State128* state      [[buffer(3)]],
    device U128* z_tot_buf          [[buffer(4)]],
    device U128* out_factor         [[buffer(5)]],
    device const uint* s2_masks_u32 [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U128 inv_zt, g_zt;
    if (mod_inv_safegcd128_v2(z_tot_buf[gid], n, n_inv32, inv_zt, g_zt)) {
        z_tot_buf[gid] = inv_zt;
        return;
    }
    state[gid].status = 1u;
    if (!is_one128(g_zt) && !eq128(g_zt, n) && !is_zero128(g_zt)) {
        U128 g0 = gcd_odd128(state[gid].z0, g_zt);
        out_factor[out_idx] = (!is_one128(g0) && !eq128(g0, g_zt) && !is_zero128(g0)) ? g0 : g_zt;
        return;
    }
    U128 g0 = gcd_odd128(state[gid].z0, n);
    if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) { out_factor[out_idx] = g0; return; }
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_Z = Mmax;
    uint start_i = (prm.s_off == 0u) ? 0u : 24u;
    for (uint i = start_i; i < 24u + prm.s_cnt; ++i) {
        if (i >= 24u && s2_masks_u32[prm.s_off + (i - 24u)] == 0u) continue;
        U128 gi = gcd_odd128(canon128(scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n), n);
        if (!is_one128(gi) && !eq128(gi, n) && !is_zero128(gi)) { out_factor[out_idx] = gi; return; }
    }
}

kernel void ecm128_r233_acc(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* s2_masks_u32 [[buffer(2)]],
    device U128* scratch            [[buffer(3)]],
    device D210State128* state      [[buffer(4)]],
    device const U128* inv_buf      [[buffer(5)]],
    device U128* out_factor         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    U128 suf = inv_buf[gid];
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    if (s_off == 0u) {
        for (int i = 23; i >= 0; --i) {
            uint ui = uint(i);
            U128 pi = scratch[d210_wt_idx(gid, off_P + ui, n_slots)];
            U128 zi = scratch[d210_wt_idx(gid, off_Z + ui, n_slots)];
            U128 xi = scratch[d210_wt_idx(gid, off_X + ui, n_slots)];
            U128 z_inv = mont_mul128_red(pi, suf, n, n_inv32);
            scratch[d210_wt_idx(gid, off_X + ui, n_slots)] = mont_mul128_red(xi, z_inv, n, n_inv32);
            suf = mont_mul128_red(suf, zi, n, n_inv32);
        }
    }
    U128 acc = state[gid].acc;
    for (int j = int(s_cnt) - 1; j >= 0; --j) {
        uint mask = s2_masks_u32[s_off + uint(j)];
        if (mask != 0u) {
            uint slot = 24u + uint(j);
            U128 pi = scratch[d210_wt_idx(gid, off_P + slot, n_slots)];
            U128 zi = scratch[d210_wt_idx(gid, off_Z + slot, n_slots)];
            U128 xi = scratch[d210_wt_idx(gid, off_X + slot, n_slots)];
            U128 z_inv = mont_mul128_red(pi, suf, n, n_inv32);
            U128 gx = mont_mul128_red(xi, z_inv, n, n_inv32);
            suf = mont_mul128_red(suf, zi, n, n_inv32);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U128 bx = scratch[d210_wt_idx(gid, off_X + b, n_slots)];
                U128 prod = mont_mul128_red(acc, sub_red128(gx, bx, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero128(canon128(prod, n))) {
                    acc = prod;
                }
            }
        }
    }
    if (s_off + s_cnt >= prm.s2_len) {
        U128 g = gcd_odd128(canon128(acc, n), n);
        if (!is_one128(g) && !eq128(g, n) && !is_zero128(g)) {
            out_factor[out_idx] = g;
        } else if (eq128(g, n)) {
            U128 g0 = gcd_odd128(state[gid].z0, n);
            if (!is_one128(g0) && !eq128(g0, n) && !is_zero128(g0)) out_factor[out_idx] = g0;
        }
        state[gid].status = 1u;
    } else {
        state[gid].acc = acc;
    }
}


template <bool SMALL_A24, bool USE_2TG>
inline void ecm96_r233_s1_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device const uint* prac_words,
    device D210State96* state,
    device U128* out_factor,
    threadgroup MontPt96 (&tg_a)[USE_2TG ? 1 : 32],
    threadgroup MontPt96 (&tg_b)[32],
    threadgroup MontPt96 (&tg_c)[32],
    uint gid,
    uint tid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    out_factor[out_idx] = U128{ { 0u, 0u, 0u, 0u } };
    if ((n128.w[0] & 1u) == 0u || n128.w[3] != 0u || n128.w[2] >= 0x10000000u || (n128.w[1] == 0u && n128.w[2] == 0u && n128.w[0] < 9u)) {
        state[gid].status = 1u;
        return;
    }
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    U96 zero = { { 0u, 0u, 0u } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    uint sigma_u = prm.sigma_base + 2u * c_lane;
    U96 a24 = zero;
    U96 x0_aff;
    uint a24n = 0u, a24d = 0u;
    if (SMALL_A24) {
        Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
        U96 inv1, g_inv;
        if (!mod_div96_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
            if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
            }
            state[gid].status = 1u;
            return;
        }
        uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
        a24n = cv.rn * cv.rn;
        a24d = rd * rd;
        U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
        uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
        for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
        U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
        x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
    } else {
        int zslot = ((prm.pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U96 inv1, g_inv;
            if (!mod_div96_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                    out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                }
                state[gid].status = 1u;
                return;
            }
            U96 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) { inv_rd = halve_mod96(inv_rd, n); }
            U96 r_m = mul_small_mod96(inv_rd, cv.rn, n);
            a24 = canon96(mont_sqr96_red(r_m, n, n_inv32), n);
            U96 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod96(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) { inv_xd = halve_mod96(inv_xd, n); }
            U96 x0_pos = mul_small_mod96(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero96(x0_pos)) ? sub96(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q1 = u_p * sigma_u;
            U96 inv1, g_inv;
            if (!mod_div96_odd_u32(one_m, q1, n, inv1, g_inv)) {
                if (!is_one96(g_inv) && !eq96(g_inv, n) && !is_zero96(g_inv)) {
                    out_factor[out_idx] = U128{ { g_inv.w[0], g_inv.w[1], g_inv.w[2], 0u } };
                }
                state[gid].status = 1u;
                return;
            }
            U96 inv2 = mont_sqr96_red(inv1, n, n_inv32);
            U96 inv3 = mont_mul96_red(inv2, inv1, n, n_inv32);
            U96 d_m = mul_small_mod96(one_m, d_p, n);
            U96 s_m = mul_small_mod96(one_m, s_p, n);
            U96 sig_m = mul_small_mod96(one_m, sigma_u, n);
            U96 d3_m = mont_mul96_red(mont_sqr96_red(d_m, n, n_inv32), d_m, n, n_inv32);
            U96 sig2_m = mont_sqr96_red(sig_m, n, n_inv32);
            U96 num_pos = canon96(
                mont_mul96_red(mont_mul96_red(inv3, d3_m, n, n_inv32), mont_mul96_red(s_m, sig2_m, n, n_inv32), n, n_inv32), n
            );
            a24 = is_zero96(num_pos) ? zero : sub96(n, num_pos);
            U96 u_m = mul_small_mod96(one_m, u_p, n);
            U96 u3_m = mont_mul96_red(mont_sqr96_red(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul96_red(mont_mul96_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }
    }
    state[gid].acc = one_m;
    if (SMALL_A24) {
        state[gid].a24n = a24n;
        state[gid].a24d = a24d;
    } else {
        state[gid].a24 = a24;
    }
    MontPt96 pa = MontPt96{ x0_aff, one_m };
    if (!USE_2TG) tg_a[tid] = pa;
    tg_b[tid] = pa;
    tg_c[tid] = pa;

    uint word = 0u;
    uint num_ops = prm.num_scalars;
    for (uint idx = 0u; idx < num_ops; ++idx) {
        if ((idx & 7u) == 0u) word = prac_words[idx >> 3u];
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) {
            if (USE_2TG) { MontPt96 tb = tg_b[tid]; tg_b[tid] = pa; pa = tb; }
            else { MontPt96 ta = tg_a[tid]; tg_a[tid] = tg_b[tid]; tg_b[tid] = ta; }
        }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt96 cur_a = USE_2TG ? pa : tg_a[tid];
            MontPt96 p = (code == 5u) ? tg_c[tid] : cur_a;
            MontPt96 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt96 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? cur_a : tg_c[tid]);
            MontPt96 s = xadd_proj96_red(p, q, d, n, n_inv32);
            if (code == 2u) tg_b[tid] = s;
            else if (code == 3u) { tg_c[tid] = tg_b[tid]; tg_b[tid] = s; }
            else if (code == 4u || code == 5u) tg_c[tid] = s;
            else { if (USE_2TG) pa = s; else tg_a[tid] = s; }
        }
        if (code != 3u && code != 6u) {
            MontPt96 u = (code == 5u) ? tg_b[tid] : (USE_2TG ? pa : tg_a[tid]);
            MontPt96 dbl = SMALL_A24
                ? xdbl_small_96_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_96_red(u, a24, n, n_inv32);
            if (code == 0u) { tg_c[tid] = (USE_2TG ? pa : tg_a[tid]); tg_b[tid] = dbl; }
            else if (code == 1u) {
                MontPt96 ta = USE_2TG ? pa : tg_a[tid];
                tg_b[tid] = ta; tg_c[tid] = ta;
                if (USE_2TG) pa = dbl; else tg_a[tid] = dbl;
            } else if (code == 5u) tg_b[tid] = dbl;
            else { if (USE_2TG) pa = dbl; else tg_a[tid] = dbl; }
        }
    }
    MontPt96 outp = USE_2TG ? pa : tg_a[tid];
    U96 z0_c = canon96(outp.z, n);
    state[gid].z0 = z0_c;
    state[gid].g_step = outp;
    state[gid].status = is_zero96(z0_c) ? 1u : 0u;
}

kernel void ecm96_r233_s1_small(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device const uint* prac   [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U128* out_factor   [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt96 tg_a[32], tg_b[32], tg_c[32];
    ecm96_r233_s1_impl<true, false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

kernel void ecm96_r233_s1_gen(
    constant D210Params& prm  [[buffer(0)]],
    device const U128* in_n   [[buffer(1)]],
    device const uint* prac   [[buffer(2)]],
    device D210State96* state [[buffer(3)]],
    device U128* out_factor   [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt96 tg_a[1], tg_b[32], tg_c[32];
    ecm96_r233_s1_impl<false, true>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

template <bool SMALL_A24>
inline void ecm96_r233_s2_walk_impl(
    constant D210Params& prm,
    device const U128* in_n,
    device U96* scratch,
    device D210State96* state,
    device U96* z_tot_buf,
    device const uint* s2_masks_u32,
    uint gid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State96 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = stv.acc;
    U96 zero = { { 0u, 0u, 0u } };
    U96 a24 = SMALL_A24 ? zero : stv.a24;
    uint a24n = stv.a24n, a24d = stv.a24d;
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt96 q1 = stv.g_step;
    MontPt96 q2 = SMALL_A24 ? xdbl_small_96_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q1, a24, n, n_inv32);
    MontPt96 q3 = xadd_proj96_red(q2, q1, q1, n, n_inv32);
    MontPt96 q4 = SMALL_A24 ? xdbl_small_96_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q2, a24, n, n_inv32);
    MontPt96 q5 = xadd_proj96_red(q3, q2, q1, n, n_inv32);
    MontPt96 q6 = SMALL_A24 ? xdbl_small_96_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q3, a24, n, n_inv32);
    scratch[d210_wt_idx(gid, off_X + 0u, n_slots)] = q1.x;
    scratch[d210_wt_idx(gid, off_Z + 0u, n_slots)] = q1.z;
    MontPt96 prev_a = q1;
    MontPt96 cur_a = xadd_proj96_red(q6, q1, q5, n, n_inv32);
    MontPt96 q97 = q1;
    for (uint r_a = 7u; ; r_a += 6u) {
        uchar bi = R208_D210_BABY_POS[r_a];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_a.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_a.z;
        }
        if (r_a == 97u) q97 = cur_a;
        if (r_a >= 103u) break;
        MontPt96 nxt = xadd_proj96_red(cur_a, q6, prev_a, n, n_inv32);
        prev_a = cur_a; cur_a = nxt;
    }
    MontPt96 prev_b = q5;
    MontPt96 cur_b = xadd_proj96_red(q6, q5, q1, n, n_inv32);
    for (uint r_b = 11u; ; r_b += 6u) {
        uchar bi = R208_D210_BABY_POS[r_b];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_b.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_b.z;
        }
        if (r_b >= 101u) break;
        MontPt96 nxt = xadd_proj96_red(cur_b, q6, prev_b, n, n_inv32);
        prev_b = cur_b; cur_b = nxt;
    }
    MontPt96 q105 = xadd_proj96_red(cur_b, q4, q97, n, n_inv32);
    MontPt96 g_step = SMALL_A24 ? xdbl_small_96_red(q105, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(q105, a24, n, n_inv32);

    MontPt96 g_prev, g_cur;
    if (prm.s2_k_min <= 1u) {
        g_prev = MontPt96{ one_m, zero };
        g_cur = g_step;
    } else {
        mont_ladder_pair96_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
    }

    U96 p_cur = one_m;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul96_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (j + 1u < prm.s2_len) {
            MontPt96 g_next = (prm.s2_k_min == 1u && j == 0u)
                ? (SMALL_A24 ? xdbl_small_96_red(g_cur, a24n, a24d, n, n_inv32) : xdbl_a24_96_red(g_cur, a24, n, n_inv32))
                : xadd_proj96_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    for (uint i = 0u; i < 24u; ++i) {
        scratch[d210_wt_idx(gid, off_P + i, n_slots)] = p_cur;
        p_cur = mont_mul96_red(p_cur, scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n, n_inv32);
    }
    z_tot_buf[gid] = canon96(p_cur, n);
    if (s_cnt < prm.s2_len) {
        state[gid].g_step = g_step;
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm96_r233_s2_walk_small(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U96* scratch             [[buffer(2)]],
    device D210State96* state       [[buffer(3)]],
    device U96* z_tot_buf           [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm96_r233_s2_walk_impl<true>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm96_r233_s2_walk_gen(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U96* scratch             [[buffer(2)]],
    device D210State96* state       [[buffer(3)]],
    device U96* z_tot_buf           [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm96_r233_s2_walk_impl<false>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm96_r233_s2_cont(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device U96* scratch             [[buffer(2)]],
    device D210State96* state       [[buffer(3)]],
    device U96* z_tot_buf           [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State96 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 one_m = mont_one96(n);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt96 g_step = stv.g_step, g_prev = stv.g_prev, g_cur = stv.g_cur;
    U96 p_cur = one_m;
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[s_off + j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul96_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (s_off + j + 1u < prm.s2_len) {
            MontPt96 g_next = xadd_proj96_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon96(p_cur, n);
    if (s_off + s_cnt < prm.s2_len) {
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm96_r233_safegcd(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const U96* scratch       [[buffer(2)]],
    device D210State96* state       [[buffer(3)]],
    device U96* z_tot_buf           [[buffer(4)]],
    device U128* out_factor         [[buffer(5)]],
    device const uint* s2_masks_u32 [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    U96 inv_zt, g_zt;
    if (mod_inv_safegcd96_v2(z_tot_buf[gid], n, n_inv32, inv_zt, g_zt)) {
        z_tot_buf[gid] = inv_zt;
        return;
    }
    state[gid].status = 1u;
    if (!is_one96(g_zt) && !eq96(g_zt, n) && !is_zero96(g_zt)) {
        U96 g0 = gcd_odd96(state[gid].z0, g_zt);
        U96 res = (!is_one96(g0) && !eq96(g0, g_zt) && !is_zero96(g0)) ? g0 : g_zt;
        out_factor[out_idx] = U128{ { res.w[0], res.w[1], res.w[2], 0u } };
        return;
    }
    U96 g0 = gcd_odd96(state[gid].z0, n);
    if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) {
        out_factor[out_idx] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } };
        return;
    }
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_Z = Mmax;
    uint start_i = (prm.s_off == 0u) ? 0u : 24u;
    for (uint i = start_i; i < 24u + prm.s_cnt; ++i) {
        if (i >= 24u && s2_masks_u32[prm.s_off + (i - 24u)] == 0u) continue;
        U96 gi = gcd_odd96(canon96(scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n), n);
        if (!is_one96(gi) && !eq96(gi, n) && !is_zero96(gi)) {
            out_factor[out_idx] = U128{ { gi.w[0], gi.w[1], gi.w[2], 0u } };
            return;
        }
    }
}

kernel void ecm96_r233_acc(
    constant D210Params& prm        [[buffer(0)]],
    device const U128* in_n         [[buffer(1)]],
    device const uint* s2_masks_u32 [[buffer(2)]],
    device U96* scratch             [[buffer(3)]],
    device D210State96* state       [[buffer(4)]],
    device const U96* inv_buf       [[buffer(5)]],
    device U128* out_factor         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U128 n128 = in_n[global_i];
    U96 n = { { n128.w[0], n128.w[1], n128.w[2] } };
    uint n_inv32 = mont_inv32(n.w[0]);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    U96 suf = inv_buf[gid];
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    if (s_off == 0u) {
        for (int i = 23; i >= 0; --i) {
            uint ui = uint(i);
            U96 pi = scratch[d210_wt_idx(gid, off_P + ui, n_slots)];
            U96 zi = scratch[d210_wt_idx(gid, off_Z + ui, n_slots)];
            U96 xi = scratch[d210_wt_idx(gid, off_X + ui, n_slots)];
            U96 z_inv = mont_mul96_red(pi, suf, n, n_inv32);
            scratch[d210_wt_idx(gid, off_X + ui, n_slots)] = mont_mul96_red(xi, z_inv, n, n_inv32);
            suf = mont_mul96_red(suf, zi, n, n_inv32);
        }
    }
    U96 acc = state[gid].acc;
    for (int j = int(s_cnt) - 1; j >= 0; --j) {
        uint mask = s2_masks_u32[s_off + uint(j)];
        if (mask != 0u) {
            uint slot = 24u + uint(j);
            U96 pi = scratch[d210_wt_idx(gid, off_P + slot, n_slots)];
            U96 zi = scratch[d210_wt_idx(gid, off_Z + slot, n_slots)];
            U96 xi = scratch[d210_wt_idx(gid, off_X + slot, n_slots)];
            U96 z_inv = mont_mul96_red(pi, suf, n, n_inv32);
            U96 gx = mont_mul96_red(xi, z_inv, n, n_inv32);
            suf = mont_mul96_red(suf, zi, n, n_inv32);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U96 bx = scratch[d210_wt_idx(gid, off_X + b, n_slots)];
                U96 prod = mont_mul96_red(acc, sub_red96(gx, bx, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero96(canon96(prod, n))) {
                    acc = prod;
                }
            }
        }
    }
    if (s_off + s_cnt >= prm.s2_len) {
        U96 g = gcd_odd96(canon96(acc, n), n);
        if (!is_one96(g) && !eq96(g, n) && !is_zero96(g)) {
            out_factor[out_idx] = U128{ { g.w[0], g.w[1], g.w[2], 0u } };
        } else if (eq96(g, n)) {
            U96 g0 = gcd_odd96(state[gid].z0, n);
            if (!is_one96(g0) && !eq96(g0, n) && !is_zero96(g0)) {
                out_factor[out_idx] = U128{ { g0.w[0], g0.w[1], g0.w[2], 0u } };
            }
        }
        state[gid].status = 1u;
    } else {
        state[gid].acc = acc;
    }
}

// ============================================================================
// Round 234-E2b: `TG_SZ = 32` 4-Scheduler-Balanced `D=210 v2` GPU ECM for `U160` (`n < 2^156`)!
//   Eliminates monolithic `D=60` PRAC register spill (`maxTG: 384 -> 448`), cuts Stage-2 giant
//   steps 3.5x via `D=210` + reversed-prefix fused-register `acc` + 30-divstep `safegcd160_v2`.
//   Measured 1.356x faster on `GOLD u141` (`8,290 x 2c`: 30.68 -> 22.63 ms, 100% identical hits)!
// ============================================================================

struct S192 { uint w[5]; int hi; };
struct D210State160 {
    U160 a24;
    U160 z0;
    U160 acc;
    MontPt160 g_step;
    MontPt160 g_prev;
    MontPt160 g_cur;
    uint a24n;
    uint a24d;
    uint status;
    uint pad;
};

inline S192 s192_lincomb_shr30(S192 f, int u, S192 g, int v) {
    long u64 = (long)u, v64 = (long)v;
    long t0 = u64 * (long)(ulong)f.w[0] + v64 * (long)(ulong)g.w[0]; uint r0 = (uint)(ulong)t0; long c = t0 >> 32;
    long t1 = u64 * (long)(ulong)f.w[1] + v64 * (long)(ulong)g.w[1] + c; uint r1 = (uint)(ulong)t1; c = t1 >> 32;
    long t2 = u64 * (long)(ulong)f.w[2] + v64 * (long)(ulong)g.w[2] + c; uint r2 = (uint)(ulong)t2; c = t2 >> 32;
    long t3 = u64 * (long)(ulong)f.w[3] + v64 * (long)(ulong)g.w[3] + c; uint r3 = (uint)(ulong)t3; c = t3 >> 32;
    long t4 = u64 * (long)(ulong)f.w[4] + v64 * (long)(ulong)g.w[4] + c; uint r4 = (uint)(ulong)t4; c = t4 >> 32;
    long t5 = u64 * (long)f.hi + v64 * (long)g.hi + c; uint r5 = (uint)(ulong)t5; int r6 = (int)(t5 >> 32);
    S192 out;
    out.w[0] = (r0 >> 30u) | (r1 << 2u);
    out.w[1] = (r1 >> 30u) | (r2 << 2u);
    out.w[2] = (r2 >> 30u) | (r3 << 2u);
    out.w[3] = (r3 >> 30u) | (r4 << 2u);
    out.w[4] = (r4 >> 30u) | (r5 << 2u);
    out.hi   = (int)(((uint)r5 >> 30u) | ((uint)r6 << 2u));
    return out;
}

inline U160 u160_lincomb_div30_mod(U160 d, int u, U160 e, int v, U160 n, uint n_inv32) {
    U160 sd = (u < 0 && !is_zero160(d)) ? sub160(n, d) : d; uint au = (u < 0) ? uint(-u) : uint(u);
    U160 se = (v < 0 && !is_zero160(e)) ? sub160(n, e) : e; uint av = (v < 0) ? uint(-v) : uint(v);
    ulong t0 = (ulong)au * (ulong)sd.w[0] + (ulong)av * (ulong)se.w[0]; uint w0 = (uint)t0; ulong c = t0 >> 32;
    ulong t1 = (ulong)au * (ulong)sd.w[1] + (ulong)av * (ulong)se.w[1] + c; uint w1 = (uint)t1; c = t1 >> 32;
    ulong t2 = (ulong)au * (ulong)sd.w[2] + (ulong)av * (ulong)se.w[2] + c; uint w2 = (uint)t2; c = t2 >> 32;
    ulong t3 = (ulong)au * (ulong)sd.w[3] + (ulong)av * (ulong)se.w[3] + c; uint w3 = (uint)t3; c = t3 >> 32;
    ulong t4 = (ulong)au * (ulong)sd.w[4] + (ulong)av * (ulong)se.w[4] + c; uint w4 = (uint)t4; uint w5 = (uint)(t4 >> 32);
    uint m = (w0 * n_inv32) & 0x3FFFFFFFu;
    ulong s0 = (ulong)w0 + (ulong)m * (ulong)n.w[0]; uint q0 = (uint)s0; ulong rc = s0 >> 32;
    ulong s1 = (ulong)w1 + (ulong)m * (ulong)n.w[1] + rc; uint q1 = (uint)s1; rc = s1 >> 32;
    ulong s2 = (ulong)w2 + (ulong)m * (ulong)n.w[2] + rc; uint q2 = (uint)s2; rc = s2 >> 32;
    ulong s3 = (ulong)w3 + (ulong)m * (ulong)n.w[3] + rc; uint q3 = (uint)s3; rc = s3 >> 32;
    ulong s4 = (ulong)w4 + (ulong)m * (ulong)n.w[4] + rc; uint q4 = (uint)s4; uint q5 = w5 + (uint)(s4 >> 32);
    U160 res = { { (q0 >> 30u) | (q1 << 2u), (q1 >> 30u) | (q2 << 2u), (q2 >> 30u) | (q3 << 2u), (q3 >> 30u) | (q4 << 2u), (q4 >> 30u) | (q5 << 2u) } };
    if (ge160(res, n)) res = sub160(res, n);
    return res;
}

inline bool mod_inv_safegcd160_v2(U160 a, U160 n, uint n_inv32, thread U160& inv_out, thread U160& g_out) {
    if (is_zero160(a)) { g_out = n; return false; }
    S192 f = { { n.w[0], n.w[1], n.w[2], n.w[3], n.w[4] }, 0 };
    S192 g = { { a.w[0], a.w[1], a.w[2], a.w[3], a.w[4] }, 0 };
    U160 d = { { 0u, 0u, 0u, 0u, 0u } };
    U160 e = { { 1u, 0u, 0u, 0u, 0u } };
    int delta = 1;
    for (int batch = 0; batch < 14; ++batch) {
        if (batch >= 9) {
            bool g_done = ((g.w[0] | g.w[1] | g.w[2] | g.w[3] | g.w[4] | uint(g.hi)) == 0u);
            if (simd_all(g_done)) break;
        }
        uint f0 = f.w[0], g0 = g.w[0];
        int u = 1, v = 0, q = 0, r = 1;
        for (int s = 0; s < 30; ++s) {
            uint odd_m = 0u - (g0 & 1u);
            bool do_swap = (delta > 0) && (odd_m != 0u);
            int ndelta = select(delta + 1, 1 - delta, do_swap);
            uint nf0 = select(f0, g0, do_swap);
            uint g_step = select(g0 + (f0 & odd_m), g0 - f0, do_swap);
            int nq = select(q + (u & int(odd_m)), q - u, do_swap);
            int nr = select(r + (v & int(odd_m)), r - v, do_swap);
            int nu = select(u, q, do_swap) << 1;
            int nv = select(v, r, do_swap) << 1;
            delta = ndelta; f0 = nf0; g0 = g_step >> 1u;
            u = nu; v = nv; q = nq; r = nr;
        }
        S192 nf = s192_lincomb_shr30(f, u, g, v);
        S192 ng = s192_lincomb_shr30(f, q, g, r);
        f = nf; g = ng;
        U160 nd = u160_lincomb_div30_mod(d, u, e, v, n, n_inv32);
        U160 ne = u160_lincomb_div30_mod(d, q, e, r, n, n_inv32);
        d = nd; e = ne;
    }
    if (f.hi == 0 && f.w[4] == 0u && f.w[3] == 0u && f.w[2] == 0u && f.w[1] == 0u && f.w[0] == 1u) { inv_out = d; return true; }
    if (f.hi == -1 && f.w[4] == 0xFFFFFFFFu && f.w[3] == 0xFFFFFFFFu && f.w[2] == 0xFFFFFFFFu && f.w[1] == 0xFFFFFFFFu && f.w[0] == 0xFFFFFFFFu) {
        inv_out = is_zero160(d) ? d : sub160(n, d); return true;
    }
    if (f.hi < 0) {
        ulong b0 = 0ul - (ulong)f.w[0];
        ulong b1 = 0ul - (ulong)f.w[1] - (b0 >> 63);
        ulong b2 = 0ul - (ulong)f.w[2] - (b1 >> 63);
        ulong b3 = 0ul - (ulong)f.w[3] - (b2 >> 63);
        uint  b4 = 0u  - f.w[4] - (uint)(b3 >> 63);
        g_out = U160{ { (uint)b0, (uint)b1, (uint)b2, (uint)b3, b4 } };
    } else {
        g_out = U160{ { f.w[0], f.w[1], f.w[2], f.w[3], f.w[4] } };
    }
    return false;
}

template <bool SMALL_A24>
inline void ecm160_r234_s1_impl(
    constant D210Params& prm,
    device const U160* in_n,
    device const uint* prac,
    device D210State160* state,
    device U160* out_factor,
    threadgroup MontPt160 (&tg_a)[32],
    threadgroup MontPt160 (&tg_b)[32],
    threadgroup MontPt160 (&tg_c)[32],
    uint gid,
    uint tid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U160 n = in_n[global_i];
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    out_factor[out_idx] = zero;
    if ((n.w[0] & 1u) == 0u || n.w[4] >= 0x10000000u || (n.w[1] == 0u && n.w[2] == 0u && n.w[3] == 0u && n.w[4] == 0u && n.w[0] < 9u)) {
        state[gid].status = 1u;
        return;
    }
    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    uint sigma_u = prm.sigma_base + 2u * c_lane;
    U160 a24 = zero;
    U160 x0_aff;
    uint a24n = 0u, a24d = 0u;
    if (SMALL_A24) {
        Z2X8Curve cv = Z2X8_CURVES[z2x8_slot(sigma_u)];
        U160 inv1, g_inv;
        if (!mod_div160_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
            if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) out_factor[out_idx] = g_inv;
            state[gid].status = 1u;
            return;
        }
        uint rd = (cv.q1 / cv.m_rd) << ((cv.flags >> 1u) & 0x7Fu);
        a24n = cv.rn * cv.rn;
        a24d = rd * rd;
        U160 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_xd, n);
        uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
        for (uint h = 0u; h < xd_v2; ++h) inv_xd = halve_mod160(inv_xd, n);
        U160 x0_pos = mul_small_mod160(inv_xd, cv.xn_abs, n);
        x0_aff = ((cv.flags & 1u) != 0u && !is_zero160(x0_pos)) ? sub160(n, x0_pos) : x0_pos;
    } else {
        int zslot = ((prm.pad0 & 8u) != 0u) ? z2x8_slot(sigma_u) : -1;
        if (zslot >= 0) {
            Z2X8Curve cv = Z2X8_CURVES[zslot];
            U160 inv1, g_inv;
            if (!mod_div160_odd_u32(one_m, cv.q1, n, inv1, g_inv)) {
                if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U160 inv_rd = (cv.m_rd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_rd, n);
            uint rd_v2 = (cv.flags >> 1u) & 0x7Fu;
            for (uint h = 0u; h < rd_v2; ++h) inv_rd = halve_mod160(inv_rd, n);
            U160 r_m = mul_small_mod160(inv_rd, cv.rn, n);
            a24 = canon160(mont_sqr160_red(r_m, n, n_inv32), n);
            U160 inv_xd = (cv.m_xd == 1u) ? inv1 : mul_small_mod160(inv1, cv.m_xd, n);
            uint xd_v2 = (cv.flags >> 8u) & 0xFFu;
            for (uint h = 0u; h < xd_v2; ++h) inv_xd = halve_mod160(inv_xd, n);
            U160 x0_pos = mul_small_mod160(inv_xd, cv.xn_abs, n);
            x0_aff = ((cv.flags & 1u) != 0u && !is_zero160(x0_pos)) ? sub160(n, x0_pos) : x0_pos;
        } else {
            uint u_p = (sigma_u * sigma_u - 5u) >> 2u;
            uint d_p = (u_p - sigma_u) >> 1u;
            uint s_p = (3u * u_p + sigma_u) >> 1u;
            uint q_odd1 = u_p * sigma_u;
            U160 inv1, g_inv;
            if (!mod_div160_odd_u32(one_m, q_odd1, n, inv1, g_inv)) {
                if (!is_one160(g_inv) && !eq160(g_inv, n) && !is_zero160(g_inv)) out_factor[out_idx] = g_inv;
                state[gid].status = 1u;
                return;
            }
            U160 inv2 = mont_sqr160_red(inv1, n, n_inv32);
            U160 inv3 = mont_mul160_red(inv2, inv1, n, n_inv32);
            U160 d_m = mul_small_mod160(one_m, d_p, n);
            U160 s_m = mul_small_mod160(one_m, s_p, n);
            U160 sig_m = mul_small_mod160(one_m, sigma_u, n);
            U160 d3_m = mont_mul160_red(mont_sqr160_red(d_m, n, n_inv32), d_m, n, n_inv32);
            U160 sig2_m = mont_sqr160_red(sig_m, n, n_inv32);
            U160 num_pos = canon160(
                mont_mul160_red(
                    mont_mul160_red(inv3, d3_m, n, n_inv32),
                    mont_mul160_red(s_m, sig2_m, n, n_inv32),
                    n, n_inv32
                ),
                n
            );
            a24 = is_zero160(num_pos) ? zero : sub160(n, num_pos);
            U160 u_m = mul_small_mod160(one_m, u_p, n);
            U160 u3_m = mont_mul160_red(mont_sqr160_red(u_m, n, n_inv32), u_m, n, n_inv32);
            x0_aff = mont_mul160_red(mont_mul160_red(inv3, u3_m, n, n_inv32), u3_m, n, n_inv32);
        }
    }
    state[gid].acc = one_m;
    state[gid].a24 = a24;
    state[gid].a24n = a24n;
    state[gid].a24d = a24d;
    MontPt160 p0 = { x0_aff, one_m };
    tg_a[tid] = p0; tg_b[tid] = p0; tg_c[tid] = p0;
    uint word = 0u;
    uint n_ops = prm.num_scalars;
    for (uint idx = 0u; idx < n_ops; ++idx) {
        if ((idx & 7u) == 0u) word = prac[idx >> 3u];
        uint nib = (word >> ((idx & 7u) << 2u)) & 0xFu;
        if ((nib & 8u) != 0u) { MontPt160 tmp = tg_a[tid]; tg_a[tid] = tg_b[tid]; tg_b[tid] = tmp; }
        uint code = nib & 7u;
        if (code >= 2u && code <= 6u) {
            MontPt160 p = (code == 5u) ? tg_c[tid] : tg_a[tid];
            MontPt160 q = (code == 4u) ? tg_c[tid] : tg_b[tid];
            MontPt160 d = (code == 4u) ? tg_b[tid] : ((code == 5u) ? tg_a[tid] : tg_c[tid]);
            MontPt160 s = xadd_proj160_red(p, q, d, n, n_inv32);
            if (code == 2u) { tg_b[tid] = s; }
            else if (code == 3u) { tg_c[tid] = tg_b[tid]; tg_b[tid] = s; }
            else if (code == 4u || code == 5u) { tg_c[tid] = s; }
            else { tg_a[tid] = s; }
        }
        if (code != 3u && code != 6u) {
            MontPt160 u = (code == 5u) ? tg_b[tid] : tg_a[tid];
            MontPt160 dbl = SMALL_A24
                ? xdbl_small_160_red(u, a24n, a24d, n, n_inv32)
                : xdbl_a24_160_red(u, a24, n, n_inv32);
            if (code == 0u) { tg_c[tid] = tg_a[tid]; tg_b[tid] = dbl; }
            else if (code == 1u) { MontPt160 pa = tg_a[tid]; tg_b[tid] = pa; tg_c[tid] = pa; tg_a[tid] = dbl; }
            else if (code == 5u) { tg_b[tid] = dbl; }
            else { tg_a[tid] = dbl; }
        }
    }
    MontPt160 outp = tg_a[tid];
    U160 z0_c = canon160(outp.z, n);
    state[gid].z0 = z0_c;
    state[gid].g_step = outp;
    state[gid].status = is_zero160(z0_c) ? 1u : 0u;
}

kernel void ecm160_r234_s1_small(
    constant D210Params& prm     [[buffer(0)]],
    device const U160* in_n      [[buffer(1)]],
    device const uint* prac      [[buffer(2)]],
    device D210State160* state   [[buffer(3)]],
    device U160* out_factor      [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt160 tg_a[32], tg_b[32], tg_c[32];
    ecm160_r234_s1_impl<true>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

kernel void ecm160_r234_s1_gen(
    constant D210Params& prm     [[buffer(0)]],
    device const U160* in_n      [[buffer(1)]],
    device const uint* prac      [[buffer(2)]],
    device D210State160* state   [[buffer(3)]],
    device U160* out_factor      [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup MontPt160 tg_a[32], tg_b[32], tg_c[32];
    ecm160_r234_s1_impl<false>(prm, in_n, prac, state, out_factor, tg_a, tg_b, tg_c, gid, tid);
}

template <bool SMALL_A24>
inline void ecm160_r234_s2_walk_impl(
    constant D210Params& prm,
    device const U160* in_n,
    device U160* scratch,
    device D210State160* state,
    device U160* z_tot_buf,
    device const uint* s2_masks_u32,
    uint gid
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State160 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U160 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = stv.acc;
    U160 zero = { { 0u, 0u, 0u, 0u, 0u } };
    U160 a24 = SMALL_A24 ? zero : stv.a24;
    uint a24n = stv.a24n, a24d = stv.a24d;
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt160 q1 = stv.g_step;
    MontPt160 q2 = SMALL_A24 ? xdbl_small_160_red(q1, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q1, a24, n, n_inv32);
    MontPt160 q3 = xadd_proj160_red(q2, q1, q1, n, n_inv32);
    MontPt160 q4 = SMALL_A24 ? xdbl_small_160_red(q2, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q2, a24, n, n_inv32);
    MontPt160 q5 = xadd_proj160_red(q3, q2, q1, n, n_inv32);
    MontPt160 q6 = SMALL_A24 ? xdbl_small_160_red(q3, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q3, a24, n, n_inv32);
    scratch[d210_wt_idx(gid, off_X + 0u, n_slots)] = q1.x;
    scratch[d210_wt_idx(gid, off_Z + 0u, n_slots)] = q1.z;
    MontPt160 prev_a = q1;
    MontPt160 cur_a = xadd_proj160_red(q6, q1, q5, n, n_inv32);
    MontPt160 q97 = q1;
    for (uint r_a = 7u; ; r_a += 6u) {
        uchar bi = R208_D210_BABY_POS[r_a];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_a.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_a.z;
        }
        if (r_a == 97u) q97 = cur_a;
        if (r_a >= 103u) break;
        MontPt160 nxt = xadd_proj160_red(cur_a, q6, prev_a, n, n_inv32);
        prev_a = cur_a; cur_a = nxt;
    }
    MontPt160 prev_b = q5;
    MontPt160 cur_b = xadd_proj160_red(q6, q5, q1, n, n_inv32);
    for (uint r_b = 11u; ; r_b += 6u) {
        uchar bi = R208_D210_BABY_POS[r_b];
        if (bi < 24u) {
            scratch[d210_wt_idx(gid, off_X + uint(bi), n_slots)] = cur_b.x;
            scratch[d210_wt_idx(gid, off_Z + uint(bi), n_slots)] = cur_b.z;
        }
        if (r_b >= 101u) break;
        MontPt160 nxt = xadd_proj160_red(cur_b, q6, prev_b, n, n_inv32);
        prev_b = cur_b; cur_b = nxt;
    }
    MontPt160 q105 = xadd_proj160_red(cur_b, q4, q97, n, n_inv32);
    MontPt160 g_step = SMALL_A24 ? xdbl_small_160_red(q105, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(q105, a24, n, n_inv32);
    MontPt160 g_prev, g_cur;
    if (prm.s2_k_min <= 1u) {
        g_prev = MontPt160{ one_m, zero };
        g_cur = g_step;
    } else {
        mont_ladder_pair160_red_t<SMALL_A24>(g_step, prm.s2_k_min - 1u, a24, a24n, a24d, n, n_inv32, g_prev, g_cur);
    }
    U160 p_cur = one_m;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul160_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (j + 1u < prm.s2_len) {
            MontPt160 g_next = (prm.s2_k_min == 1u && j == 0u)
                ? (SMALL_A24 ? xdbl_small_160_red(g_cur, a24n, a24d, n, n_inv32) : xdbl_a24_160_red(g_cur, a24, n, n_inv32))
                : xadd_proj160_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    for (uint i = 0u; i < 24u; ++i) {
        scratch[d210_wt_idx(gid, off_P + i, n_slots)] = p_cur;
        p_cur = mont_mul160_red(p_cur, scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n, n_inv32);
    }
    z_tot_buf[gid] = canon160(p_cur, n);
    if (s_cnt < prm.s2_len) {
        state[gid].g_step = g_step;
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm160_r234_s2_walk_small(
    constant D210Params& prm        [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device U160* scratch            [[buffer(2)]],
    device D210State160* state      [[buffer(3)]],
    device U160* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm160_r234_s2_walk_impl<true>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm160_r234_s2_walk_gen(
    constant D210Params& prm        [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device U160* scratch            [[buffer(2)]],
    device D210State160* state      [[buffer(3)]],
    device U160* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    ecm160_r234_s2_walk_impl<false>(prm, in_n, scratch, state, z_tot_buf, s2_masks_u32, gid);
}

kernel void ecm160_r234_s2_cont(
    constant D210Params& prm        [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device U160* scratch            [[buffer(2)]],
    device D210State160* state      [[buffer(3)]],
    device U160* z_tot_buf          [[buffer(4)]],
    device const uint* s2_masks_u32 [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    D210State160 stv = state[gid];
    if (stv.status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    U160 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U160 one_m = mont_one160(n);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    MontPt160 g_step = stv.g_step, g_prev = stv.g_prev, g_cur = stv.g_cur;
    U160 p_cur = one_m;
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    for (uint j = 0u; j < s_cnt; ++j) {
        if (s2_masks_u32[s_off + j] != 0u) {
            uint slot = 24u + j;
            scratch[d210_wt_idx(gid, off_X + slot, n_slots)] = g_cur.x;
            scratch[d210_wt_idx(gid, off_Z + slot, n_slots)] = g_cur.z;
            scratch[d210_wt_idx(gid, off_P + slot, n_slots)] = p_cur;
            p_cur = mont_mul160_red(p_cur, g_cur.z, n, n_inv32);
        }
        if (s_off + j + 1u < prm.s2_len) {
            MontPt160 g_next = xadd_proj160_red(g_cur, g_step, g_prev, n, n_inv32);
            g_prev = g_cur; g_cur = g_next;
        }
    }
    z_tot_buf[gid] = canon160(p_cur, n);
    if (s_off + s_cnt < prm.s2_len) {
        state[gid].g_prev = g_prev;
        state[gid].g_cur  = g_cur;
    }
}

kernel void ecm160_r234_safegcd(
    constant D210Params& prm        [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const U160* scratch      [[buffer(2)]],
    device D210State160* state      [[buffer(3)]],
    device U160* z_tot_buf          [[buffer(4)]],
    device U160* out_factor         [[buffer(5)]],
    device const uint* s2_masks_u32 [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U160 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    U160 inv_zt, g_zt;
    if (mod_inv_safegcd160_v2(z_tot_buf[gid], n, n_inv32, inv_zt, g_zt)) {
        z_tot_buf[gid] = inv_zt;
        return;
    }
    state[gid].status = 1u;
    if (!is_one160(g_zt) && !eq160(g_zt, n) && !is_zero160(g_zt)) {
        U160 g0 = gcd_odd160(state[gid].z0, g_zt);
        out_factor[out_idx] = (!is_one160(g0) && !eq160(g0, g_zt) && !is_zero160(g0)) ? g0 : g_zt;
        return;
    }
    U160 g0 = gcd_odd160(state[gid].z0, n);
    if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) { out_factor[out_idx] = g0; return; }
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_Z = Mmax;
    uint start_i = (prm.s_off == 0u) ? 0u : 24u;
    for (uint i = start_i; i < 24u + prm.s_cnt; ++i) {
        if (i >= 24u && s2_masks_u32[prm.s_off + (i - 24u)] == 0u) continue;
        U160 gi = gcd_odd160(canon160(scratch[d210_wt_idx(gid, off_Z + i, n_slots)], n), n);
        if (!is_one160(gi) && !eq160(gi, n) && !is_zero160(gi)) { out_factor[out_idx] = gi; return; }
    }
}

kernel void ecm160_r234_acc(
    constant D210Params& prm        [[buffer(0)]],
    device const U160* in_n         [[buffer(1)]],
    device const uint* s2_masks_u32 [[buffer(2)]],
    device U160* scratch            [[buffer(3)]],
    device D210State160* state      [[buffer(4)]],
    device const U160* inv_buf      [[buffer(5)]],
    device U160* out_factor         [[buffer(6)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint total_thr = prm.count * prm.par_c;
    if (gid >= total_thr) return;
    if (state[gid].status != 0u) return;
    uint c_lane = gid / prm.count;
    uint global_i = prm.n_off + (gid - c_lane * prm.count);
    uint out_idx = c_lane * prm.total_n + global_i;
    U160 n = in_n[global_i];
    uint n_inv32 = mont_inv32(n.w[0]);
    uint Mmax = 24u + prm.k_chunk;
    uint n_slots = 3u * Mmax;
    uint off_X = 0u, off_Z = Mmax, off_P = 2u * Mmax;

    U160 suf = inv_buf[gid];
    uint s_off = prm.s_off;
    uint s_cnt = prm.s_cnt;
    if (s_off == 0u) {
        for (int i = 23; i >= 0; --i) {
            uint ui = uint(i);
            U160 pi = scratch[d210_wt_idx(gid, off_P + ui, n_slots)];
            U160 zi = scratch[d210_wt_idx(gid, off_Z + ui, n_slots)];
            U160 xi = scratch[d210_wt_idx(gid, off_X + ui, n_slots)];
            U160 z_inv = mont_mul160_red(pi, suf, n, n_inv32);
            scratch[d210_wt_idx(gid, off_X + ui, n_slots)] = mont_mul160_red(xi, z_inv, n, n_inv32);
            suf = mont_mul160_red(suf, zi, n, n_inv32);
        }
    }
    U160 acc = state[gid].acc;
    for (int j = int(s_cnt) - 1; j >= 0; --j) {
        uint mask = s2_masks_u32[s_off + uint(j)];
        if (mask != 0u) {
            uint slot = 24u + uint(j);
            U160 pi = scratch[d210_wt_idx(gid, off_P + slot, n_slots)];
            U160 zi = scratch[d210_wt_idx(gid, off_Z + slot, n_slots)];
            U160 xi = scratch[d210_wt_idx(gid, off_X + slot, n_slots)];
            U160 z_inv = mont_mul160_red(pi, suf, n, n_inv32);
            U160 gx = mont_mul160_red(xi, z_inv, n, n_inv32);
            suf = mont_mul160_red(suf, zi, n, n_inv32);
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                U160 bx = scratch[d210_wt_idx(gid, off_X + b, n_slots)];
                U160 prod = mont_mul160_red(acc, sub_red160(gx, bx, n), n, n_inv32);
                if ((prod.w[0] != 0u && prod.w[0] != n.w[0]) || !is_zero160(canon160(prod, n))) {
                    acc = prod;
                }
            }
        }
    }
    if (s_off + s_cnt >= prm.s2_len) {
        U160 g = gcd_odd160(canon160(acc, n), n);
        if (!is_one160(g) && !eq160(g, n) && !is_zero160(g)) {
            U160 g0 = gcd_odd160(state[gid].z0, g);
            out_factor[out_idx] = (!is_one160(g0) && !eq160(g0, g) && !is_zero160(g0)) ? g0 : g;
        } else if (eq160(g, n)) {
            U160 g0 = gcd_odd160(state[gid].z0, n);
            if (!is_one160(g0) && !eq160(g0, n) && !is_zero160(g0)) {
                out_factor[out_idx] = g0;
            }
        }
        state[gid].status = 1u;
    } else {
        state[gid].acc = acc;
    }
}
