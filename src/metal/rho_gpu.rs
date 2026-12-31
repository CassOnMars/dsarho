//! Apple Silicon Metal GPU 1024-bit Parallel Distinguished-Point Pollard's Rho Engine.
//!
//! Uses bit-for-bit identical Montgomery representation (`R = 2^1024`), Teske `r = 32`
//! partition (`x.limbs[1] & 31`), DP predicate (`(x.limbs[0] & dp_mask) == 0`), and
//! 128-bit fingerprints as the CPU engine — enabling true heterogeneous CPU+GPU solving
//! into a single shared `DpTable`!

use std::time::{Duration, Instant};

use crate::bigint::BigUint;
use crate::metal::{MetalBuffer, MetalContext, MetalLibrary, MetalPso};
use crate::mont::{MontCtx, Uint};
use crate::rng::Rng;

const RHO_MSL: &str = include_str!("rho.metal");
const R_WALK: usize = 32;
const RHO_TG_SIZE: u64 = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct RhoParams {
    p: [u32; 32],
    p_inv32: u32,
    num_walks: u32,
    steps_per_dispatch: u32,
    dp_mask_lo: u32,
    dp_mask_hi: u32,
    max_dps: u32,
    max_trail_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuDpEvent {
    pub walk_id: u32,
    pub x: [u32; 32],
    pub hist: [u32; 32],
}

/// Compute `(-p0^{-1}) mod 2^32` via Newton-Raphson.
#[inline]
pub fn mont_inv32(p0: u32) -> u32 {
    let mut inv = 1u32;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p0.wrapping_mul(inv)));
    }
    inv.wrapping_neg()
}

/// Convert `Uint<16>` (16x u64 little-endian) to `[u32; 32]` little-endian.
#[inline]
pub fn u64x16_to_u32x32(v: &Uint<16>) -> [u32; 32] {
    let mut out = [0u32; 32];
    for i in 0..16 {
        out[2 * i] = v.limbs[i] as u32;
        out[2 * i + 1] = (v.limbs[i] >> 32) as u32;
    }
    out
}

/// Convert `[u32; 32]` little-endian back to `Uint<16>`.
#[inline]
pub fn u32x32_to_u64x16(v: &[u32; 32]) -> Uint<16> {
    let mut limbs = [0u64; 16];
    for i in 0..16 {
        limbs[i] = (v[2 * i] as u64) | ((v[2 * i + 1] as u64) << 32);
    }
    Uint { limbs }
}

/// Persistent Apple Silicon Metal GPU worker for 1024-bit Pollard's Rho.
pub struct MetalRho1024 {
    ctx: MetalContext,
    _lib: MetalLibrary,
    pso_step: MetalPso,
    buf_params: MetalBuffer<RhoParams>,
    buf_mults: MetalBuffer<u32>,
    buf_states: MetalBuffer<u32>,
    buf_hists: MetalBuffer<u32>,
    buf_trails: MetalBuffer<u32>,
    buf_dp_count: MetalBuffer<u32>,
    buf_dp_out: MetalBuffer<GpuDpEvent>,
    buf_steps: MetalBuffer<u64>,
    pub num_walks: usize,
    pub max_dps: usize,
    pub walk_a: Vec<BigUint>,
    pub walk_b: Vec<BigUint>,
}

impl MetalRho1024 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mont_ctx: &MontCtx<16>,
        g_m: &Uint<16>,
        y_m: &Uint<16>,
        gy_m: &Uint<16>,
        q: &BigUint,
        mults: &[Uint<16>; R_WALK],
        dp_mask: u64,
        max_trail_len: u64,
        num_walks: usize,
        steps_per_dispatch: u32,
        seed: u64,
    ) -> Result<Self, String> {
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(RHO_MSL)?;
        let pso_step = ctx.new_pso(&lib, "rho_step_1024")?;

        // Round num_walks up to a multiple of RHO_TG_SIZE (64)
        let num_walks = ((num_walks + (RHO_TG_SIZE as usize) - 1) / (RHO_TG_SIZE as usize))
            * (RHO_TG_SIZE as usize);
        let max_dps = 65_536usize;

        let p32 = u64x16_to_u32x32(&mont_ctx.p);
        let p_inv32 = mont_inv32(p32[0]);
        let params = RhoParams {
            p: p32,
            p_inv32,
            num_walks: num_walks as u32,
            steps_per_dispatch,
            dp_mask_lo: dp_mask as u32,
            dp_mask_hi: (dp_mask >> 32) as u32,
            max_dps: max_dps as u32,
            max_trail_len: max_trail_len.min(0xFFFF_FFFE) as u32,
            _pad: 0,
        };

        let mut mults_flat = vec![0u32; R_WALK * 32];
        for k in 0..R_WALK {
            let m32 = u64x16_to_u32x32(&mults[k]);
            mults_flat[k * 32..(k + 1) * 32].copy_from_slice(&m32);
        }

        let buf_params = ctx
            .alloc_shared_from_slice(&[params])
            .ok_or_else(|| "failed to allocate GPU params buffer".to_string())?;
        let buf_mults = ctx
            .alloc_shared_from_slice(&mults_flat)
            .ok_or_else(|| "failed to allocate GPU mults buffer".to_string())?;
        let mut buf_states = ctx
            .alloc_shared::<u32>(num_walks * 32)
            .ok_or_else(|| "failed to allocate GPU states buffer".to_string())?;
        let mut buf_hists = ctx
            .alloc_shared::<u32>(num_walks * 32)
            .ok_or_else(|| "failed to allocate GPU hists buffer".to_string())?;
        let mut buf_trails = ctx
            .alloc_shared::<u32>(num_walks)
            .ok_or_else(|| "failed to allocate GPU trails buffer".to_string())?;
        let mut buf_dp_count = ctx
            .alloc_shared::<u32>(1)
            .ok_or_else(|| "failed to allocate GPU dp_count buffer".to_string())?;
        let buf_dp_out = ctx
            .alloc_shared::<GpuDpEvent>(max_dps)
            .ok_or_else(|| "failed to allocate GPU dp_out buffer".to_string())?;
        let mut buf_steps = ctx
            .alloc_shared::<u64>(num_walks)
            .ok_or_else(|| "failed to allocate GPU steps buffer".to_string())?;

        buf_hists.as_mut_slice().fill(0);
        buf_trails.as_mut_slice().fill(0);
        buf_dp_count.as_mut_slice()[0] = 0;
        buf_steps.as_mut_slice().fill(0);

        // Initialize starting states on CPU (parallelized across available cores when large)
        let mut walk_a = Vec::with_capacity(num_walks);
        let mut walk_b = Vec::with_capacity(num_walks);
        let mut rng = Rng::from_seed(seed ^ 0x6900_A11C_E001_55AA);
        for _ in 0..num_walks {
            walk_a.push(BigUint::random_below(q, &mut rng));
            walk_b.push(BigUint::random_below(q, &mut rng));
        }

        // Compute initial Montgomery points in parallel across CPU cores!
        let n_init_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let init_states = buf_states.as_mut_slice();
        let chunk = (num_walks + n_init_threads - 1) / n_init_threads;
        std::thread::scope(|s| {
            for (tid, state_chunk) in init_states.chunks_mut(chunk * 32).enumerate() {
                let start_w = tid * chunk;
                let walk_a = &walk_a;
                let walk_b = &walk_b;
                s.spawn(move || {
                    let count = state_chunk.len() / 32;
                    for i in 0..count {
                        let w = start_w + i;
                        let x = mont_ctx.double_pow_mont(g_m, y_m, gy_m, &walk_a[w], &walk_b[w]);
                        let x32 = u64x16_to_u32x32(&x);
                        state_chunk[i * 32..(i + 1) * 32].copy_from_slice(&x32);
                    }
                });
            }
        });

        Ok(Self {
            ctx,
            _lib: lib,
            pso_step,
            buf_params,
            buf_mults,
            buf_states,
            buf_hists,
            buf_trails,
            buf_dp_count,
            buf_dp_out,
            buf_steps,
            num_walks,
            max_dps,
            walk_a,
            walk_b,
        })
    }

    /// Reseed a single walk (after fruitless collision or max-trail restart).
    pub fn reseed_walk(
        &mut self,
        walk_id: usize,
        mont_ctx: &MontCtx<16>,
        g_m: &Uint<16>,
        y_m: &Uint<16>,
        gy_m: &Uint<16>,
        q: &BigUint,
        rng: &mut Rng,
    ) {
        let a = BigUint::random_below(q, rng);
        let b = BigUint::random_below(q, rng);
        let x = mont_ctx.double_pow_mont(g_m, y_m, gy_m, &a, &b);
        let x32 = u64x16_to_u32x32(&x);
        self.walk_a[walk_id] = a;
        self.walk_b[walk_id] = b;
        self.buf_states.as_mut_slice()[walk_id * 32..(walk_id + 1) * 32].copy_from_slice(&x32);
        self.buf_hists.as_mut_slice()[walk_id * 32..(walk_id + 1) * 32].fill(0);
        self.buf_trails.as_mut_slice()[walk_id] = 0;
    }

    /// Run one full GPU batch of `steps_per_dispatch` steps across all `num_walks` lanes.
    /// Returns `(total_steps_executed, num_dp_events_captured, num_restarts_needed)`.
    pub fn run_batch(&mut self) -> (u64, usize, Vec<usize>) {
        self.buf_dp_count.as_mut_slice()[0] = 0;
        let bufs = [
            self.buf_params.raw(),
            self.buf_mults.raw(),
            self.buf_states.raw(),
            self.buf_hists.raw(),
            self.buf_trails.raw(),
            self.buf_dp_count.raw(),
            self.buf_dp_out.raw(),
            self.buf_steps.raw(),
        ];
        let num_tg = (self.num_walks as u64) / RHO_TG_SIZE;
        let cmd = self
            .ctx
            .dispatch_threadgroups_async(&self.pso_step, &bufs, None, (num_tg, 1), (RHO_TG_SIZE, 1));
        cmd.wait();

        let total_steps: u64 = self.buf_steps.as_slice().iter().sum();
        let raw_dp = self.buf_dp_count.as_slice()[0] as usize;
        let captured = raw_dp.min(self.max_dps);

        let mut need_reseed = Vec::new();
        for (w, &t) in self.buf_trails.as_slice().iter().enumerate() {
            if t == 0xFFFF_FFFF {
                need_reseed.push(w);
            }
        }
        (total_steps, captured, need_reseed)
    }

    pub fn dp_events(&self, count: usize) -> &[GpuDpEvent] {
        &self.buf_dp_out.as_slice()[..count]
    }

    /// Pure 1024-bit GPU Montgomery multiplication throughput benchmark (`rho_bench_1024`).
    pub fn bench_throughput(
        mont_ctx: &MontCtx<16>,
        mults: &[Uint<16>; R_WALK],
        num_walks: usize,
        steps_per_walk: u32,
        seed: u64,
    ) -> Result<(u64, Duration, Uint<16>), String> {
        let ctx = MetalContext::new().ok_or_else(|| "no Metal GPU device available".to_string())?;
        let lib = ctx.compile_lib(RHO_MSL)?;
        let pso_bench = ctx.new_pso(&lib, "rho_bench_1024")?;

        let num_walks = ((num_walks + (RHO_TG_SIZE as usize) - 1) / (RHO_TG_SIZE as usize))
            * (RHO_TG_SIZE as usize);
        let p32 = u64x16_to_u32x32(&mont_ctx.p);
        let params = RhoParams {
            p: p32,
            p_inv32: mont_inv32(p32[0]),
            num_walks: num_walks as u32,
            steps_per_dispatch: steps_per_walk,
            dp_mask_lo: 0,
            dp_mask_hi: 0,
            max_dps: 0,
            max_trail_len: 0,
            _pad: 0,
        };

        let mut mults_flat = vec![0u32; R_WALK * 32];
        for k in 0..R_WALK {
            let m32 = u64x16_to_u32x32(&mults[k]);
            mults_flat[k * 32..(k + 1) * 32].copy_from_slice(&m32);
        }

        // Fill initial valid Montgomery states (< p)
        let mut init_states = vec![0u32; num_walks * 32];
        let mut rng = Rng::from_seed(seed);
        let one_m = mont_ctx.one;
        for w in 0..num_walks {
            let k = (rng.next_u64() as usize) & 31;
            let st = mont_ctx.mont_mul(&one_m, &mults[k]);
            let st32 = u64x16_to_u32x32(&st);
            init_states[w * 32..(w + 1) * 32].copy_from_slice(&st32);
        }

        let buf_params = ctx.alloc_shared_from_slice(&[params]).unwrap();
        let buf_mults = ctx.alloc_shared_from_slice(&mults_flat).unwrap();
        let buf_states = ctx.alloc_shared_from_slice(&init_states).unwrap();

        let bufs = [buf_params.raw(), buf_mults.raw(), buf_states.raw()];
        let num_tg = (num_walks as u64) / RHO_TG_SIZE;

        // Warmup dispatch
        let warmup_cmd = ctx.dispatch_threadgroups_async(
            &pso_bench,
            &bufs,
            None,
            (num_tg, 1),
            (RHO_TG_SIZE, 1),
        );
        warmup_cmd.wait();

        // Timed dispatch
        let t0 = Instant::now();
        let cmd = ctx.dispatch_threadgroups_async(
            &pso_bench,
            &bufs,
            None,
            (num_tg, 1),
            (RHO_TG_SIZE, 1),
        );
        cmd.wait();
        let dt = t0.elapsed();

        let mut out0 = [0u32; 32];
        out0.copy_from_slice(&buf_states.as_slice()[0..32]);
        let total_steps = (num_walks as u64) * (steps_per_walk as u64);
        Ok((total_steps, dt, u32x32_to_u64x16(&out0)))
    }
}
