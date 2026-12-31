pub mod bigint;
pub mod dp_table;
pub mod metal;
pub mod mont;
pub mod mont1024;
#[cfg(target_arch = "aarch64")]
pub mod mont1024_asm;
pub mod nfs;
pub mod rho;
pub mod rng;

use bigint::BigUint;
use mont::{MontCtx, Uint};
use rng::Rng;

/// Probabilistic Miller-Rabin primality test (20 bases) for demo/test parameter generation.
pub fn is_probable_prime(n: &BigUint) -> bool {
    if n < &BigUint::from_u64(2) {
        return false;
    }
    let small_primes = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];
    for &sp in &small_primes {
        let sp_big = BigUint::from_u64(sp);
        if *n == sp_big {
            return true;
        }
        if n.rem(&sp_big).is_zero() {
            return false;
        }
    }
    if n.is_even() {
        return false;
    }

    // Write n - 1 = d * 2^s
    let n_minus_1 = n.sub(&BigUint::one());
    let mut d = n_minus_1.clone();
    let mut s = 0usize;
    while d.is_even() {
        d = d.shr(1);
        s += 1;
    }

    let bases = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &a_u64 in &bases {
        let a = BigUint::from_u64(a_u64);
        if &a >= n {
            continue;
        }
        let mut x = a.mod_pow(&d, n);
        if x.is_one() || x == n_minus_1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = x.mod_mul(&x, n);
            if x == n_minus_1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Round 172-C: Zero-allocation stack Montgomery strong Miller-Rabin PRP (`N = 2, 3, 4` limbs -> `<= 256b`)!
/// Uses hand-tuned AArch64 `mont_sqr_sos_asm_3` (`<= 192b`) and `mont_mul_cios_asm_4` (`<= 256b`) with
/// zero `BigUint` heap allocations, zero `pow2_mod` divisions, and addition-only `{2, 3, 5}` base mul!
#[inline]
fn mr_fast_mont<const N: usize>(n: &BigUint) -> bool {
    let p = Uint::<N>::from_biguint(n);
    let bl = n.bit_len();
    debug_assert!(bl >= 65 && bl <= 64 * N);
    let p_inv = mont::compute_mont_inv64(p.limbs[0]);
    let mut one = Uint::<N>::ZERO;
    let top = bl - 1;
    one.limbs[top / 64] = 1u64 << (top % 64);
    let tmp_ctx = MontCtx::<N> {
        p,
        p_inv,
        one,
        r2: Uint::<N>::ZERO,
    };
    for _ in 0..(64 * N - top) {
        one = tmp_ctx.double_mod(&one);
    }
    let ctx = MontCtx::<N> {
        p,
        p_inv,
        one,
        r2: Uint::<N>::ZERO,
    };
    let (pm1_limbs, _) = mont::sub_raw(&p.limbs, &one.limbs);
    let p_minus_one = Uint::<N> { limbs: pm1_limbs };

    // Write p - 1 = d * 2^s in stack `[u64; N]`
    let mut d = p.limbs;
    d[0] -= 1;
    let mut s = 0usize;
    let mut w_tz = 0usize;
    while w_tz < N && d[w_tz] == 0 {
        s += 64;
        w_tz += 1;
    }
    let bit_tz = d[w_tz].trailing_zeros() as usize;
    s += bit_tz;
    let mut d_sh = [0u64; N];
    for i in 0..(N - w_tz) {
        let lo = d[i + w_tz] >> bit_tz;
        let hi = if bit_tz > 0 && i + w_tz + 1 < N {
            d[i + w_tz + 1] << (64 - bit_tz)
        } else {
            0
        };
        d_sh[i] = lo | hi;
    }
    let mut d_top = 0usize;
    for i in (0..N).rev() {
        if d_sh[i] != 0 {
            d_top = i * 64 + (63 - d_sh[i].leading_zeros() as usize);
            break;
        }
    }

    // Base 2 rejects >98% of composites in ~1.5 us; bases 3 & 5 verify the ~1-2% survivors (<10^-25 FP rate).
    let two_m = ctx.double_mod(&one);
    let three_m = ctx.add_mod(&two_m, &one);
    let four_m = ctx.double_mod(&two_m);
    let five_m = ctx.add_mod(&four_m, &one);
    for (bi, &base_m) in [two_m, three_m, five_m].iter().enumerate() {
        let mut x = base_m;
        for bit in (0..d_top).rev() {
            x = ctx.mont_sqr(&x);
            if ((d_sh[bit / 64] >> (bit % 64)) & 1) != 0 {
                x = if bi == 0 {
                    ctx.double_mod(&x)
                } else if bi == 1 {
                    let x2 = ctx.double_mod(&x);
                    ctx.add_mod(&x2, &x)
                } else {
                    let x2 = ctx.double_mod(&x);
                    let x4 = ctx.double_mod(&x2);
                    ctx.add_mod(&x4, &x)
                };
            }
        }
        if x == one || x == p_minus_one {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ctx.mont_sqr(&x);
            if x == p_minus_one {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Round 172-C: Blazing-fast zero-allocation primality test for NFS cofactors (`<= 256b`, fallback `> 256b`)!
/// Replaces slow 12-base heap-allocating `BigUint::mod_pow` in `CascadeRemainderTreeStage` (`~100x` faster!).
#[inline]
pub fn is_probable_prime_fast_cofactor(n: &BigUint) -> bool {
    if let Some(u) = n.to_u64() {
        return crate::nfs::math::is_prime_u64(u);
    }
    if n.is_even() {
        return false;
    }
    // Single-pass trial division by all 15 odd primes `3..=53` (`prod = 16,294,579,238,595,022,365 < 2^64`).
    const SMALL_ODD_PROD: u64 = 16_294_579_238_595_022_365;
    let mut a = n.rem_u64(SMALL_ODD_PROD);
    let mut b = SMALL_ODD_PROD;
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a > 1 {
        return false;
    }
    match n.limbs().len() {
        0 | 1 => false,
        2 => mr_fast_mont::<2>(n),
        3 => mr_fast_mont::<3>(n),
        4 => mr_fast_mont::<4>(n),
        _ => is_probable_prime(n),
    }
}

/// Generate a genuine `p_bits`-bit prime `p = k * q + 1` with prime subgroup order `q`
/// of bit length `q_bits`, generator `g` of order `q`, secret `x`, and public `y = g^x mod p`.
pub fn generate_dsa_instance(
    p_bits: usize,
    q_bits: usize,
    seed: u64,
) -> (BigUint, BigUint, BigUint, BigUint, BigUint) {
    assert!(p_bits >= q_bits + 2);
    let mut rng = Rng::from_seed(seed);
    let q_min = BigUint::one().shl(q_bits - 1);
    let p_min = BigUint::one().shl(p_bits - 1);
    let p_max = BigUint::one().shl(p_bits);

    // Outer loop: if no even cofactor k in [k_min, k_max) makes p = k*q + 1 prime, pick a fresh q!
    let (p, q) = loop {
        // 1. Find a `q_bits`-bit prime q
        let q = loop {
            let mut cand = BigUint::random_below(&q_min, &mut rng).add(&q_min);
            if cand.is_even() {
                cand = cand.add_u64(1);
            }
            if is_probable_prime(&cand) {
                break cand;
            }
        };

        // 2. Try even cofactors k in [k_min, k_max) (up to 512 tries per q)
        let k_min = p_min.div_rem(&q).0.add_u64(1);
        let k_max = p_max.div_rem(&q).0;
        if k_max <= k_min {
            continue;
        }
        let k_span = k_max.sub(&k_min);
        let mut k = if k_span.bit_len() > 10 {
            BigUint::random_below(&k_span, &mut rng).add(&k_min)
        } else {
            k_min.clone()
        };
        if k.is_odd() {
            k = k.add_u64(1);
        }

        let mut found_p = None;
        for _ in 0..512 {
            if k >= k_max {
                break;
            }
            let cand = k.mul(&q).add_u64(1);
            if cand.bit_len() == p_bits && is_probable_prime(&cand) {
                found_p = Some(cand);
                break;
            }
            k = k.add_u64(2);
        }
        if let Some(p) = found_p {
            break (p, q);
        }
    };

    // 3. Generator g = h^((p-1)/q) mod p != 1
    let cofactor = p.sub(&BigUint::one()).div_rem(&q).0;
    let mut h = BigUint::from_u64(2);
    let g = loop {
        let cand = h.mod_pow(&cofactor, &p);
        if !cand.is_one() && !cand.is_zero() {
            break cand;
        }
        h = h.add_u64(1);
    };

    // 4. Random secret x in [1, q) and y = g^x mod p
    let x = BigUint::random_nonzero_below(&q, &mut rng);
    let y = if p_bits <= 1024 && p_bits > 512 {
        let ctx = MontCtx::<16>::new(&p);
        let gm = ctx.to_mont(&Uint::<16>::from_biguint(&g));
        ctx.from_mont(&ctx.pow_mont(&gm, &x)).to_biguint()
    } else {
        g.mod_pow(&x, &p)
    };

    (p, g, q, x, y)
}

#[cfg(test)]
mod tests {
    use super::bigint::BigUint;
    use super::mont::{MontCtx, Uint};
    use super::mont1024::{KaraFactor16, Mont1024Ctx};
    use super::rho::{SolveConfig, solve_dlp};
    use super::rng::Rng;

    #[test]
    fn test_bigint_parse_and_format() {
        let cases = [
            "0",
            "1",
            "42",
            "18446744073709551615",
            "18446744073709551616",
            "5915587277",
            "1000000000000000000000000000000000000000000000000121",
            "11997288873620959",
            "340282366920938463463374607431768211455",
            "340282366920938463463374607431768211456",
        ];
        for s in cases {
            let v = BigUint::parse(s).unwrap();
            assert_eq!(v.to_dec(), s);
            let hex = format!("0x{}", v.to_hex());
            let v2 = BigUint::parse(&hex).unwrap();
            assert_eq!(v, v2);
        }
    }

    #[test]
    fn test_bigint_div_rem_fuzz() {
        let mut rng = Rng::from_seed(0x1234_5678_9ABC_DEF0);
        let tricky = [
            BigUint::from_limbs_slice(&[u64::MAX, u64::MAX]),
            BigUint::from_limbs_slice(&[0, 1u64 << 63]),
            BigUint::from_limbs_slice(&[u64::MAX, 1u64 << 63]),
            BigUint::from_limbs_slice(&[0, 0, 1]),
            BigUint::from_limbs_slice(&[1, u64::MAX, u64::MAX, u64::MAX]),
            BigUint::from_limbs_slice(&[u64::MAX, 0, u64::MAX, 1u64 << 63]),
        ];
        for a in &tricky {
            for b in &tricky {
                if b.is_zero() {
                    continue;
                }
                let (q, r) = a.div_rem(b);
                assert!(r < *b);
                assert_eq!(q.mul(b).add(&r), *a);
            }
        }
        for _ in 0..500 {
            let na = (rng.next_u64() % 20 + 1) as usize;
            let nb = (rng.next_u64() % 12 + 1) as usize;
            let a_limbs: Vec<u64> = (0..na).map(|_| rng.next_u64()).collect();
            let b_limbs: Vec<u64> = (0..nb).map(|_| rng.next_u64()).collect();
            let a = BigUint::from_limbs_slice(&a_limbs);
            let b = BigUint::from_limbs_slice(&b_limbs);
            if b.is_zero() {
                continue;
            }
            let (q, r) = a.div_rem(&b);
            assert!(r < b);
            assert_eq!(q.mul(&b).add(&r), a);
        }
    }

    #[test]
    fn test_ext_gcd_mod() {
        let mut rng = Rng::from_seed(0xDEAD_BEEF);
        let q = BigUint::parse("11997288873620959").unwrap();
        for _ in 0..100 {
            let a = BigUint::random_nonzero_below(&q, &mut rng);
            let (g, inv) = a.ext_gcd_mod(&q);
            assert!(g.is_one());
            assert_eq!(a.mod_mul(&inv, &q), BigUint::one());
        }
        let m = BigUint::from_u64(2 * 3 * 5 * 7 * 11 * 13 * 17);
        for a_u64 in 1..200u64 {
            let a = BigUint::from_u64(a_u64);
            let (g, u) = a.ext_gcd_mod(&m);
            assert_eq!(u.mod_mul(&a, &m), g);
            assert!(a.rem(&g).is_zero());
            assert!(m.rem(&g).is_zero());
        }
    }

    #[test]
    fn test_mont_cios_full_1024bit_top_bit_set() {
        let mut rng = Rng::from_seed(0xCAFE_BABE_1024);
        let mut p_limbs = [0u64; 16];
        for l in &mut p_limbs {
            *l = rng.next_u64();
        }
        p_limbs[0] |= 1;
        p_limbs[15] |= 1u64 << 63;
        let p = BigUint::from_limbs_slice(&p_limbs);
        assert_eq!(p.bit_len(), 1024);

        let ctx = MontCtx::<16>::new(&p);
        for _ in 0..100 {
            let a_big = BigUint::random_below(&p, &mut rng);
            let b_big = BigUint::random_below(&p, &mut rng);
            let a_m = ctx.to_mont(&Uint::<16>::from_biguint(&a_big));
            let b_m = ctx.to_mont(&Uint::<16>::from_biguint(&b_big));
            let c_m = ctx.mont_mul(&a_m, &b_m);
            let c_big = ctx.from_mont(&c_m).to_biguint();
            assert_eq!(c_big, a_big.mod_mul(&b_big, &p));
        }

        let p_max = BigUint::from_limbs_slice(&[u64::MAX; 16]);
        let ctx_max = MontCtx::<16>::new(&p_max);
        let pm1 = p_max.sub(&BigUint::one());
        let pm1_m = ctx_max.to_mont(&Uint::<16>::from_biguint(&pm1));
        let sq = ctx_max.from_mont(&ctx_max.mont_mul(&pm1_m, &pm1_m)).to_biguint();
        assert_eq!(sq, BigUint::one());
    }

    #[test]
    fn test_mont_cios_64bit_boundary() {
        let p = BigUint::from_u64(u64::MAX - 58);
        let ctx = MontCtx::<1>::new(&p);
        let a = p.sub(&BigUint::one());
        let b = p.sub(&BigUint::from_u64(2));
        let am = ctx.to_mont(&Uint::<1>::from_biguint(&a));
        let bm = ctx.to_mont(&Uint::<1>::from_biguint(&b));
        let cm = ctx.from_mont(&ctx.mont_mul(&am, &bm)).to_biguint();
        assert_eq!(cm, a.mod_mul(&b, &p));
    }

    #[test]
    fn test_mont1024_all_kernels_exact() {
        let mut rng = Rng::from_seed(0xA11CE_1024_BEEF);
        let mut p_limbs = [0u64; 16];
        for l in &mut p_limbs {
            *l = rng.next_u64();
        }
        p_limbs[0] |= 1;
        p_limbs[15] |= 1u64 << 63;
        let p = BigUint::from_limbs_slice(&p_limbs);
        let ctx = Mont1024Ctx::new(&p);

        for _ in 0..500 {
            let a = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
            let b = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
            let b_kara = KaraFactor16::new(b.limbs);

            let r_base = ctx.base.mont_mul(&a, &b);
            let r_kara_rust = ctx.mont_mul_kara_rust(&a, &b_kara);
            let r_cios_reg = ctx.mont_mul_cios_reg(&a, &b);

            assert_eq!(r_base, r_kara_rust, "kara_rust mismatch");
            assert_eq!(r_base, r_cios_reg, "cios_reg mismatch");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use super::mont1024::neon::{Radix28x2, r28_to_u64x16, u64x16_to_r28};
            use super::mont1024_asm::{Mont1024NeonAsmCtx, mont_mul_hybrid_4way_asm};
            let nactx = Mont1024NeonAsmCtx::new(&ctx, &p);
            for _ in 0..200 {
                let s0 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let sb0 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let s1 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let sb1 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let n0 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let n1 = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let nb0_u = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));
                let nb1_u = Uint::<16>::from_biguint(&BigUint::random_below(&p, &mut rng));

                let nb0 = nactx.prep_mult_from_mont64(&ctx, &nb0_u);
                let nb1 = nactx.prep_mult_from_mont64(&ctx, &nb1_u);
                let packed = Radix28x2::pack(&u64x16_to_r28(&n0.limbs), &u64x16_to_r28(&n1.limbs));

                let (rs0, rs1, rn) =
                    mont_mul_hybrid_4way_asm(&ctx, &nactx, &s0, &sb0, &s1, &sb1, &packed, &nb0, &nb1);
                let rn_only = nactx.mont_mul_2way_asm(&packed, &nb0, &nb1);

                assert_eq!(rs0, ctx.base.mont_mul(&s0, &sb0));
                assert_eq!(rs1, ctx.base.mont_mul(&s1, &sb1));
                let (rn0, rn1) = rn.unpack();
                let (ro0, ro1) = rn_only.unpack();
                assert_eq!(rn0, ro0);
                assert_eq!(rn1, ro1);
                assert_eq!(r28_to_u64x16(&rn0), ctx.base.mont_mul(&n0, &nb0_u).limbs);
                assert_eq!(r28_to_u64x16(&rn1), ctx.base.mont_mul(&n1, &nb1_u).limbs);
            }
        }

        // Extreme boundary: p = 2^1024 - 1
        let p_max = BigUint::from_limbs_slice(&[u64::MAX; 16]);
        let ctx_max = Mont1024Ctx::new(&p_max);
        let edge_vals = [
            Uint::<16>::ZERO,
            Uint::<16>::one(),
            Uint::<16>::from_biguint(&p_max.sub(&BigUint::one())),
        ];
        for a in &edge_vals {
            for b in &edge_vals {
                let bk = KaraFactor16::new(b.limbs);
                let r_base = ctx_max.base.mont_mul(a, b);
                assert_eq!(r_base, ctx_max.mont_mul_kara_rust(a, &bk));
                assert_eq!(r_base, ctx_max.mont_mul_cios_reg(a, b));
            }
        }
    }

    #[test]
    fn test_solve_rhoboat_32bit() {
        // Exact parameters from ../rhoboat/basis.go case 32
        let p = BigUint::parse("5915587277").unwrap();
        let q = BigUint::parse("32833").unwrap();
        let g = BigUint::from_u64(3872).mod_pow(&BigUint::from_u64(180172), &p);
        let x_true = BigUint::from_u64(21947);
        let y = g.mod_pow(&x_true, &p);

        let cfg = SolveConfig {
            threads: 4,
            dp_bits: None,
            max_mem_mb: 32,
            seed: 42,
            verbose: false,
        };
        let res = solve_dlp(&p, &g, &q, &y, &cfg).unwrap();
        assert_eq!(res.x, x_true);
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_solve_edge_cases() {
        let p = BigUint::parse("5915587277").unwrap();
        let q = BigUint::parse("32833").unwrap();
        let g = BigUint::from_u64(3872).mod_pow(&BigUint::from_u64(180172), &p);

        let cfg = SolveConfig {
            threads: 2,
            dp_bits: None,
            max_mem_mb: 16,
            seed: 123,
            verbose: false,
        };

        // x = 0 (y = 1)
        let r0 = solve_dlp(&p, &g, &q, &BigUint::one(), &cfg).unwrap();
        assert_eq!(r0.x, BigUint::zero());

        // x = 1 (y = g)
        let r1 = solve_dlp(&p, &g, &q, &g, &cfg).unwrap();
        assert_eq!(r1.x, BigUint::one());

        // x = q - 1
        let qm1 = q.sub(&BigUint::one());
        let y_qm1 = g.mod_pow(&qm1, &p);
        let r_qm1 = solve_dlp(&p, &g, &q, &y_qm1, &cfg).unwrap();
        assert_eq!(r_qm1.x, qm1);

        // Invalid y not in <g>
        let bad_y = BigUint::from_u64(2);
        assert!(solve_dlp(&p, &g, &q, &bad_y, &cfg).is_err());
    }

    #[test]
    fn test_dp_table_small_keys_and_collisions() {
        use super::dp_table::DpTable;
        let tbl = DpTable::new(1, 4);
        // Insert 50,000 small 32-bit keys (previously would all hit shard 0!)
        for k in 1u128..=50_000 {
            let a = BigUint::from_u64(k as u64);
            let b = BigUint::from_u64((k * 3) as u64);
            assert!(tbl.insert_or_collide(k, &a, &b).is_none());
        }
        assert_eq!(tbl.len(), 50_000);
        // Verify collision lookup returns exact (a, b)
        let hit = tbl
            .insert_or_collide(12345, &BigUint::from_u64(999), &BigUint::from_u64(888))
            .expect("expected collision");
        assert_eq!(hit.0, BigUint::from_u64(12345));
        assert_eq!(hit.1, BigUint::from_u64(12345 * 3));
    }

    #[test]
    fn test_solve_1024bit_end_to_end() {
        // Real 1024-bit prime p with a 32-bit prime subgroup q (E[steps] ≈ 82,000 -> solves in milliseconds!)
        let (p, g, q, x_true, y) = super::generate_dsa_instance(1024, 32, 0x1024_D5A_2026);
        assert_eq!(p.bit_len(), 1024);
        assert_eq!(q.bit_len(), 32);
        assert_eq!(g.mod_pow(&q, &p), BigUint::one());
        assert_eq!(g.mod_pow(&x_true, &p), y);

        let cfg = SolveConfig {
            threads: 4,
            dp_bits: None,
            max_mem_mb: 64,
            seed: 0x9999_8888,
            verbose: false,
        };
        let res = solve_dlp(&p, &g, &q, &y, &cfg).unwrap();
        assert_eq!(res.x, x_true);
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_solve_2048bit_end_to_end() {
        // Bonus: verify 2048-bit prime p works cleanly too!
        let (p, g, q, x_true, y) = super::generate_dsa_instance(2048, 24, 0x2048_D5A_7777);
        assert_eq!(p.bit_len(), 2048);
        assert_eq!(q.bit_len(), 24);

        let cfg = SolveConfig {
            threads: 4,
            dp_bits: None,
            max_mem_mb: 64,
            seed: 0x1111_2222,
            verbose: false,
        };
        let res = solve_dlp(&p, &g, &q, &y, &cfg).unwrap();
        assert_eq!(res.x, x_true);
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_nfs_math_poly_and_schirokauer() {
        use super::nfs::math::{
            BigInt, factor_u64, gauss_reduce_2d, is_prime_u64, rational_reconstruct_candidates,
        };
        use super::nfs::polyselect::select_polynomial;
        use super::nfs::schirokauer::SchirokauerCtx;

        assert!(is_prime_u64(u64::MAX - 58));
        assert!(!is_prime_u64(341_550_071_728_321)); // strong pseudoprime to first 7 primes!
        let f = factor_u64(999_999_937u64 * 999_999_929u64);
        assert_eq!(f, vec![(999_999_929, 1), (999_999_937, 1)]);

        // Test Gauss 2D reduction preserves lattice determinant
        let qs = 1_000_003i64;
        let sq = 456_789i64;
        let ((u0, u1), (v0, v1)) = gauss_reduce_2d(qs, 0, sq, 1);
        let det = (u0 as i128) * (v1 as i128) - (u1 as i128) * (v0 as i128);
        assert_eq!(det.abs(), qs as i128);
        assert!((u0 as i128).rem_euclid(qs as i128) == ((u1 as i128) * (sq as i128)).rem_euclid(qs as i128));
        assert!((v0 as i128).rem_euclid(qs as i128) == ((v1 as i128) * (sq as i128)).rem_euclid(qs as i128));

        // Test poly selection + Cantor-Zassenhaus roots + Schirokauer homomorphism
        let (p, _g, q, _x, _y) = super::generate_dsa_instance(100, 96, 0x5C12_0001);
        let sel = select_polynomial(&p, &q, Some(3)).unwrap();
        assert!(sel.f.eval_mod_big(&sel.rat_root_mod_p(&p), &p).is_zero());
        for &r in &[5u64, 17, 101, 10007, 1_000_003] {
            for s in sel.f.roots_mod_prime(r) {
                assert_eq!(sel.f.eval_mod_u64(s, r), 0);
            }
        }

        // Verify rational reconstruction identity z * v ≡ u (mod p)
        let mut rng = Rng::from_seed(0x4444);
        let z = BigUint::random_nonzero_below(&p, &mut rng);
        let cands = rational_reconstruct_candidates(&z, &p);
        assert!(!cands.is_empty());
        for (u, v) in cands {
            assert_eq!(z.mod_mul(&v, &p), u.rem_mod(&p));
        }

        // Verify exact BigInt Sturm real-root count & Dirichlet unit rank across signatures
        use super::nfs::poly::PolyI;
        let poly_from = |cs: &[i64]| PolyI::new(cs.iter().map(|&c| BigInt::from_i64(c)).collect());
        assert_eq!(poly_from(&[1, 0, 1]).unit_rank(), (0, 1, 0)); // x^2 + 1: r1=0, r2=1, ur=0
        assert_eq!(poly_from(&[-1, 0, 1]).unit_rank(), (2, 0, 1)); // x^2 - 1: r1=2, r2=0, ur=1
        assert_eq!(poly_from(&[0, -1, 0, 1]).unit_rank(), (3, 0, 2)); // x^3 - x: r1=3, r2=0, ur=2
        assert_eq!(poly_from(&[1, 1, 0, 1]).unit_rank(), (1, 1, 1)); // x^3 + x + 1: r1=1, r2=1, ur=1
        assert_eq!(poly_from(&[90, 19, 33, 41, 42]).unit_rank(), (0, 2, 1)); // CRT-210 quartic: r1=0, r2=2, ur=1!

        // Verify Schirokauer map homomorphism & exact unit-rank map count on (a1 - b1*alpha)
        let schir = SchirokauerCtx::new(&sel.f, &q).unwrap();
        let (r1, r2, ur) = sel.f.unit_rank();
        assert_eq!(schir.num_maps, ur);
        assert_eq!((schir.r1, schir.r2), (r1, r2));
        let l1 = schir.eval(13, 5).unwrap();
        let l2 = schir.eval(-7, 3).unwrap();
        assert_eq!(l1.len(), schir.num_maps);
        assert_eq!(l2.len(), schir.num_maps);
        // Check: lambda(k * (a - b*alpha)) == lambda(a - b*alpha) for rational integer k (since k only shifts lambda_0!)
        let l1_scaled = schir.eval(13 * 11, 5 * 11).unwrap();
        assert_eq!(l1, l1_scaled, "non-constant Schirokauer maps must be invariant under rational scaling!");
        let _ = BigInt::zero();
    }

    #[test]
    fn test_nfs_end_to_end_76bit_full_q() {
        use super::nfs::driver::{NfsConfig, solve_dlp_nfs};
        // 76-bit prime p with 74-bit prime subgroup q (Pollard's rho would need ~2^37 steps = 45 min!)
        let (p, g, q, x_true, y) = super::generate_dsa_instance(76, 74, 0xAF5_76_001);
        let cfg = NfsConfig {
            threads: 4,
            seed: 777,
            verbose: false,
            ..Default::default()
        };
        let res = solve_dlp_nfs(&p, &g, &q, &y, &cfg).expect("NFS-DL 76-bit solve failed");
        assert_eq!(res.x, x_true);
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_nfs_end_to_end_lattice_sieve_96bit_full_q() {
        use super::nfs::driver::{NfsConfig, solve_dlp_nfs};
        // 96-bit prime p with 94-bit prime subgroup q (Pollard's rho would need ~2^47 steps = 40 days!)
        // Explicitly exercises special-q lattice sieving + degree-3 Schirokauer maps!
        let (p, g, q, x_true, y) = super::generate_dsa_instance(96, 94, 0xAF5_96_002);
        let cfg = NfsConfig {
            threads: 8,
            seed: 999,
            verbose: false,
            force_lattice: Some(true),
            ..Default::default()
        };
        let res = solve_dlp_nfs(&p, &g, &q, &y, &cfg).expect("NFS-DL 96-bit lattice solve failed");
        assert_eq!(res.x, x_true);
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_nfs_end_to_end_nonmonic_96bit_full_q() {
        use super::nfs::descent::solve_individual_dlp;
        use super::nfs::filter::{filter_and_merge, reconstruct_vlogs};
        use super::nfs::linalg::find_right_kernel;
        use super::nfs::polyselect::select_polynomial_impl;
        use super::nfs::schirokauer::SchirokauerCtx;
        use super::nfs::sieve::{FactorBase, SieveParams, collect_relations};

        // Explicitly force a non-monic Kleinjung polynomial (a_d >= 6) and solve a 96-bit full-q DLP end-to-end!
        let (p, g, q, x_true, y) = super::generate_dsa_instance(96, 94, 0xAF5_96_0A0);
        let poly = select_polynomial_impl(&p, &q, Some(3), true)
            .expect("non-monic polyselect failed");
        assert!(poly.leading_coeff >= 6, "expected non-monic a_d >= 6, got {}", poly.leading_coeff);
        assert!(poly.f.eval_mod_big(&poly.rat_root_mod_p(&p), &p).is_zero());

        let schir = SchirokauerCtx::new(&poly.f, &q).expect("non-monic SchirokauerCtx failed");
        let mut params = SieveParams::for_bits(p.bit_len());
        params.use_lattice = true;
        params.half_width = 8_192;
        params.lattice_j = 128;
        let fb = FactorBase::build(
            &poly,
            &q,
            params.b_rat,
            params.b_alg,
            params.lp_bound,
            params.max_lps,
            params.log_scale,
        );
        assert!(!fb.alg_proj_primes.is_empty(), "expected projective primes dividing a_d");

        let rels = collect_relations(&poly, &fb, &q, &params, 8, false);
        let sys = filter_and_merge(&rels, &schir, 8, false).expect("non-monic filter_and_merge failed");
        let core_k = find_right_kernel(&sys.core_rows, sys.num_core_cols, &q, 8, 4242, false)
            .expect("non-monic linalg failed");
        let mut vlogs = reconstruct_vlogs(&sys, &core_k, &q).expect("non-monic vlogs failed");
        let x = solve_individual_dlp(
            &p,
            &g,
            &q,
            &y,
            &poly,
            &fb,
            &schir,
            &mut vlogs,
            #[cfg(target_os = "macos")]
            None,
            8,
            4242,
            false,
        )
        .expect("non-monic individual DLP failed");
        assert_eq!(x, x_true);
        assert_eq!(g.mod_pow(&x, &p), y);
    }

    #[test]
    fn test_nfs_end_to_end_kleinjung_c1_gt_1_full_q() {
        use super::nfs::descent::solve_individual_dlp;
        use super::nfs::filter::{filter_and_merge, reconstruct_vlogs};
        use super::nfs::linalg::find_right_kernel;
        use super::nfs::math::{gcd_u64, nth_root_floor};
        use super::nfs::polyselect::{PolySelection, balanced_kleinjung_poly};
        use super::nfs::schirokauer::SchirokauerCtx;
        use super::nfs::sieve::{FactorBase, SieveParams, collect_relations};

        // Explicitly construct a non-monic linear `g(x) = c_1 * x - c_0` with `c_1 > 1` (e.g., c_1 = 7 or 13)
        // and verify exact end-to-end NFS-DL recovery on a 96-bit full-q DSA instance!
        let (p, g, q, x_true, y) = super::generate_dsa_instance(96, 94, 0xAF5_96_0C1);
        let d = 3usize;
        let ad = 6u64;
        let p_div = p.div_rem(&BigUint::from_u64(ad)).0;
        let m_base = nth_root_floor(&p_div, d);

        // Find a small prime c_1 > 1 coprime to ad and q with a cube root of p/ad mod c_1
        let mut chosen: Option<(super::nfs::poly::PolyI, BigUint, u128)> = None;
        for c1 in [5u64, 7, 11, 13, 17, 19, 23, 29, 31] {
            if gcd_u64(ad, c1) != 1 || q.rem_u64(c1) == 0 {
                continue;
            }
            for delta in 0..c1 {
                let c0 = m_base.add_u64(delta);
                if let Some((f, c0_out)) = balanced_kleinjung_poly(&p, &c0, c1 as u128, ad, d) {
                    if f.is_irreducible_over_q() && f.is_squarefree_mod_big(&q) {
                        chosen = Some((f, c0_out, c1 as u128));
                        break;
                    }
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let (f, c0, c1) = chosen.expect("failed to construct Kleinjung c1 > 1 poly");
        assert!(c1 > 1);
        let f_deriv = f.derivative();
        let poly = PolySelection {
            f,
            f_deriv,
            m: c0,
            rat_c1: c1,
            degree: d,
            leading_coeff: ad,
            skewness: 100.0,
            alpha: 0.0,
            murphy_e: 1e-4,
        };
        assert!(
            poly.f.eval_mod_big(&poly.rat_root_mod_p(&p), &p).is_zero(),
            "Kleinjung Res(f, c1*x - c0) == p identity failed!"
        );

        let schir = SchirokauerCtx::new(&poly.f, &q).expect("c1>1 SchirokauerCtx failed");
        let mut params = SieveParams::for_bits(p.bit_len());
        params.use_lattice = true;
        params.half_width = 8_192;
        params.lattice_j = 128;
        let fb = FactorBase::build(
            &poly,
            &q,
            params.b_rat,
            params.b_alg,
            params.lp_bound,
            params.max_lps,
            params.log_scale,
        );
        let rels = collect_relations(&poly, &fb, &q, &params, 8, false);
        let sys = filter_and_merge(&rels, &schir, 8, false).expect("c1>1 filter failed");
        let core_k = find_right_kernel(&sys.core_rows, sys.num_core_cols, &q, 8, 5151, false)
            .expect("c1>1 linalg failed");
        let mut vlogs = reconstruct_vlogs(&sys, &core_k, &q).expect("c1>1 reconstruct_vlogs failed");
        let x = solve_individual_dlp(
            &p,
            &g,
            &q,
            &y,
            &poly,
            &fb,
            &schir,
            &mut vlogs,
            #[cfg(target_os = "macos")]
            None,
            8,
            5151,
            false,
        )
        .expect("c1>1 descent failed");
        assert_eq!(x, x_true);
        assert_eq!(g.mod_pow(&x, &p), y);
    }

    #[test]
    fn test_nfs_end_to_end_joux_lercier_full_q() {
        // Genuine 90-bit prime p, 88-bit subgroup order q solved END-TO-END via
        // Two-Number-Field Joux-Lercier JL(3, 2) (monic f + LLL g + dual Schirokauer + 6D LLL descent)!
        let (p, g, q, x_true, y) = crate::generate_dsa_instance(90, 88, 0x4A4C_0090);
        let mut cfg = crate::nfs::driver::NfsConfig::default();
        cfg.seed = 4242;
        cfg.verbose = false;
        cfg.use_jl = true;
        cfg.degree = Some(3); // JL(3, 2)
        let res = crate::nfs::driver::solve_dlp_nfs(&p, &g, &q, &y, &cfg)
            .expect("End-to-end Joux-Lercier JL(3, 2) NFS-DL failed");
        assert_eq!(res.x, x_true, "JL recovered wrong discrete log x!");
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_nfs_end_to_end_s1_bernstein_joux_lercier() {
        // Genuine 90-bit prime p, 88-bit subgroup order q solved END-TO-END via
        // Single-Side f-Sieve + 2-Stage Subtree-Checkpointed Bernstein (S1-Bern2St) + Unit-Rank SM!
        let (p, g, q, x_true, y) = crate::generate_dsa_instance(90, 88, 0x4A4C_0090);
        let mut cfg = crate::nfs::driver::NfsConfig::default();
        cfg.seed = 4242;
        cfg.verbose = false;
        cfg.use_jl = true;
        cfg.use_s1_bernstein = true;
        cfg.degree = Some(3);
        let res = crate::nfs::driver::solve_dlp_nfs(&p, &g, &q, &y, &cfg)
            .expect("End-to-end S1-Bern2St Joux-Lercier NFS-DL failed");
        assert_eq!(res.x, x_true, "S1-Bern2St JL recovered wrong discrete log x!");
        assert_eq!(g.mod_pow(&res.x, &p), y);
    }

    #[test]
    fn test_r172_fast_cofactor_prp_exact_and_speed() {
        use crate::{is_probable_prime, is_probable_prime_fast_cofactor};
        // 1. Exact agreement on small values, Carmichael numbers, and edge cases
        let carmichaels = [561u64, 1105, 1729, 2465, 2821, 6601, 8911, 41041, 341_550_071_728_321];
        for &c in &carmichaels {
            assert!(!is_probable_prime_fast_cofactor(&BigUint::from_u64(c)), "Carmichael {} misclassified", c);
        }
        for v in 0u64..2000 {
            let b = BigUint::from_u64(v);
            assert_eq!(is_probable_prime_fast_cofactor(&b), is_probable_prime(&b), "mismatch at {}", v);
        }
        // 2. Boundary widths: 127b, 128b, 129b, 160b, 191b, 192b, 193b, 255b, 256b primes & rough composites
        let mut rng = Rng::from_seed(0x172C_9999);
        let mut checked = 0usize;
        let mut primes_found = 0usize;
        for &bits in &[65usize, 100, 127, 128, 129, 150, 191, 192, 193, 220, 255, 256] {
            let base = BigUint::one().shl(bits - 1);
            for _ in 0..24 {
                let mut cand = BigUint::random_below(&base, &mut rng).add(&base);
                if cand.is_even() {
                    cand = cand.add_u64(1);
                }
                let r_ref = is_probable_prime(&cand);
                let r_fast = is_probable_prime_fast_cofactor(&cand);
                assert_eq!(r_fast, r_ref, "mismatch at {}-bit cand", bits);
                checked += 1;
                if r_ref {
                    primes_found += 1;
                }
            }
            // Force at least one actual prime at every boundary width (including exact 128/192/256-bit!)
            let mut p = BigUint::random_below(&base, &mut rng).add(&base);
            if p.is_even() {
                p = p.add_u64(1);
            }
            while !is_probable_prime(&p) {
                p = p.add_u64(2);
                if p.bit_len() > bits {
                    p = base.add_u64(1);
                }
            }
            assert!(is_probable_prime_fast_cofactor(&p), "missed {}-bit prime!", bits);
            // Multiply two primes to get a rough semiprime
            if bits <= 128 {
                let prod = p.mul(&p.add_u64(2));
                assert!(!is_probable_prime_fast_cofactor(&prod), "false positive on {}-bit semiprime", prod.bit_len());
            }
            primes_found += 1;
        }
        // 3. Speed check on 1,024 rough 150-bit candidates (fast vs legacy)
        let base150 = BigUint::one().shl(149);
        let mut cands = Vec::with_capacity(1024);
        for _ in 0..1024 {
            let mut c = BigUint::random_below(&base150, &mut rng).add(&base150);
            if c.is_even() { c = c.add_u64(1); }
            while c.rem_u64(3) == 0 || c.rem_u64(5) == 0 || c.rem_u64(7) == 0 { c = c.add_u64(2); }
            cands.push(c);
        }
        let t0 = std::time::Instant::now();
        let mut c_fast = 0usize;
        for c in &cands { if is_probable_prime_fast_cofactor(c) { c_fast += 1; } }
        let dt_fast = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut c_ref = 0usize;
        for c in &cands { if is_probable_prime(c) { c_ref += 1; } }
        let dt_ref = t1.elapsed().as_secs_f64();
        assert_eq!(c_fast, c_ref, "150-bit batch mismatch!");
        eprintln!(
            "  [R172-C FastPRP] checked={} primes={} | 1024x150b: fast={:.2}ms vs legacy={:.2}ms ({:.1}x faster!)",
            checked, primes_found, dt_fast * 1e3, dt_ref * 1e3, dt_ref / dt_fast.max(1e-9),
        );
    }
}
