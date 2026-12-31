//! Number Field Sieve for Discrete Logarithms (NFS-DL) over prime fields F_p.
//!
//! Architecture:
//! - `math`: Signed `BigInt`, fast 64-bit modular arithmetic, deterministic 64-bit Miller-Rabin,
//!   Brent Pollard-rho cofactor splitting, 2D Gauss lattice reduction, rational reconstruction.
//! - `poly`: Integer & modular polynomials, Cantor-Zassenhaus root finding mod p,
//!   distinct-degree factorization mod q.
//! - `polyselect`: Monic balanced base-m polynomial selection with skewness & Murphy-alpha scoring.
//! - `schirokauer`: Exact Schirokauer maps in (Z/q^2 Z)[x]/(f(x)) (dropping lambda_0 to eliminate
//!   the spurious algebraic-norm kernel vector).
//! - `sieve`: Cache-tiled, NEON-accelerated multi-threaded line sieve & special-q lattice sieve
//!   with 1-LP and 2-LP cofactorization.
//! - `filter`: Right-kernel duplicate removal, singleton pruning, and Structured Gaussian Elimination
//!   (weight-2/3 merge) with exact back-substitution stack.
//! - `linalg`: Parallel sparse linear algebra mod q (parallel Wiedemann over F_q + direct solver
//!   for compact merged matrices).
//! - `descent`: Individual logarithm via rational reconstruction + recursive special-q descent.

pub mod math;
#[cfg(target_arch = "aarch64")]
pub mod ecm_u192_neon;
#[cfg(target_arch = "aarch64")]
pub mod ecm_u128_neon;
pub mod ecm_u126_scalar;
pub mod ecm_u190_scalar;
pub mod bernstein;
pub mod poly;
pub mod polyselect;
pub mod schirokauer;
pub mod sieve;
pub mod filter;
pub mod ntt;
pub mod linalg;
pub mod descent;
pub mod jl;
pub mod mnfs;
pub mod driver;
