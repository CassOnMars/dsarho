#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

@interface DsarhoMetalCtx : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@end

@implementation DsarhoMetalCtx
@end

@interface DsarhoMetalLib : NSObject
@property (nonatomic, strong) id<MTLLibrary> lib;
@property (nonatomic, assign) uint64_t srcHash;
@property (nonatomic, strong) id<MTLBinaryArchive> archive API_AVAILABLE(macos(11.0));
@property (nonatomic, strong) NSString *archivePath;
@end

@implementation DsarhoMetalLib
@end

static uint64_t dsarho_fnv1a64(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 0x100000001b3ULL;
    }
    return h;
}

static NSObject *g_mtl_lock = nil;
static id<MTLDevice> g_mtl_device = nil;
static id<MTLCommandQueue> g_mtl_queue = nil;
static uint64_t g_mtl_dev_hash = 0;
static NSString *g_mtl_cache_dir = nil;
static NSMutableDictionary<NSNumber *, DsarhoMetalLib *> *g_mtl_lib_cache = nil;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_mtl_pso_cache = nil;

static void dsarho_mtl_init_globals(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_mtl_lock = [[NSObject alloc] init];
        g_mtl_device = MTLCreateSystemDefaultDevice();
        if (g_mtl_device) {
            g_mtl_queue = [g_mtl_device newCommandQueue];
            const char *dname = [[g_mtl_device name] UTF8String];
            g_mtl_dev_hash = dsarho_fnv1a64(dname ? dname : "apple_gpu");
        }
        g_mtl_lib_cache = [[NSMutableDictionary alloc] init];
        g_mtl_pso_cache = [[NSMutableDictionary alloc] init];
        NSString *baseDir = [NSTemporaryDirectory() stringByAppendingPathComponent:@"dsarho_mtl_cache_v1"];
        [[NSFileManager defaultManager] createDirectoryAtPath:baseDir
                                  withIntermediateDirectories:YES
                                                   attributes:nil
                                                        error:nil];
        g_mtl_cache_dir = baseDir;
    });
}

void *dsarho_mtl_create_ctx(void) {
    @autoreleasepool {
        dsarho_mtl_init_globals();
        if (!g_mtl_device || !g_mtl_queue) {
            return NULL;
        }
        DsarhoMetalCtx *ctx = [[DsarhoMetalCtx alloc] init];
        ctx.device = g_mtl_device;
        ctx.queue = g_mtl_queue;
        return (__bridge_retained void *)ctx;
    }
}

void dsarho_mtl_destroy_ctx(void *ctx_ptr) {
    if (!ctx_ptr) return;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge_transfer DsarhoMetalCtx *)ctx_ptr;
        (void)ctx;
    }
}

int dsarho_mtl_device_info(
    void *ctx_ptr,
    char *name_buf,
    size_t name_cap,
    uint64_t *max_tg_mem,
    uint64_t *max_threads_per_tg,
    uint64_t *working_set_mb,
    uint32_t *unified_mem
) {
    if (!ctx_ptr) return 0;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLDevice> dev = ctx.device;
        if (name_buf && name_cap > 0) {
            const char *cname = [[dev name] UTF8String];
            if (cname) {
                strncpy(name_buf, cname, name_cap - 1);
                name_buf[name_cap - 1] = '\0';
            } else {
                name_buf[0] = '\0';
            }
        }
        if (max_tg_mem) *max_tg_mem = (uint64_t)[dev maxThreadgroupMemoryLength];
        if (max_threads_per_tg) *max_threads_per_tg = (uint64_t)[dev maxThreadsPerThreadgroup].width;
        if (working_set_mb) *working_set_mb = (uint64_t)([dev recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL));
        if (unified_mem) *unified_mem = [dev hasUnifiedMemory] ? 1u : 0u;
        return 1;
    }
}

void *dsarho_mtl_compile_lib(void *ctx_ptr, const char *msl_src, char *err_buf, size_t err_cap) {
    if (!ctx_ptr || !msl_src) return NULL;
    @autoreleasepool {
        dsarho_mtl_init_globals();
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        uint64_t h = dsarho_fnv1a64(msl_src);
        NSNumber *hKey = @(h);

        @synchronized(g_mtl_lock) {
            DsarhoMetalLib *cached = g_mtl_lib_cache[hKey];
            if (cached) {
                return (__bridge_retained void *)cached;
            }
        }

        NSString *src = [NSString stringWithUTF8String:msl_src];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe; // exact integer/bit arithmetic!
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = NO; // exact integer/bit arithmetic!
#endif
        NSError *err = nil;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (err_buf && err_cap > 0) {
                const char *msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal compile error";
                strncpy(err_buf, msg ? msg : "Metal compile error", err_cap - 1);
                err_buf[err_cap - 1] = '\0';
            }
            return NULL;
        }

        DsarhoMetalLib *wrap = [[DsarhoMetalLib alloc] init];
        wrap.lib = lib;
        wrap.srcHash = h;
        if (@available(macOS 11.0, *)) {
            NSString *fname = [NSString stringWithFormat:@"%016llx_%016llx.mtlarc", g_mtl_dev_hash, h];
            NSString *fpath = [g_mtl_cache_dir stringByAppendingPathComponent:fname];
            wrap.archivePath = fpath;
            MTLBinaryArchiveDescriptor *adesc = [[MTLBinaryArchiveDescriptor alloc] init];
            if ([[NSFileManager defaultManager] fileExistsAtPath:fpath]) {
                adesc.url = [NSURL fileURLWithPath:fpath];
            }
            NSError *aerr = nil;
            id<MTLBinaryArchive> arch = [ctx.device newBinaryArchiveWithDescriptor:adesc error:&aerr];
            if (!arch && adesc.url != nil) {
                // Corrupt/incompatible archive: create a clean empty one
                adesc.url = nil;
                arch = [ctx.device newBinaryArchiveWithDescriptor:adesc error:&aerr];
            }
            wrap.archive = arch;
        }

        @synchronized(g_mtl_lock) {
            DsarhoMetalLib *existing = g_mtl_lib_cache[hKey];
            if (existing) {
                return (__bridge_retained void *)existing;
            }
            g_mtl_lib_cache[hKey] = wrap;
            return (__bridge_retained void *)wrap;
        }
    }
}

void dsarho_mtl_destroy_lib(void *lib_ptr) {
    if (!lib_ptr) return;
    @autoreleasepool {
        DsarhoMetalLib *wrap = (__bridge_transfer DsarhoMetalLib *)lib_ptr;
        (void)wrap;
    }
}

void *dsarho_mtl_new_pso(void *ctx_ptr, void *lib_ptr, const char *fn_name, char *err_buf, size_t err_cap) {
    if (!ctx_ptr || !lib_ptr || !fn_name) return NULL;
    @autoreleasepool {
        dsarho_mtl_init_globals();
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        DsarhoMetalLib *wrap = (__bridge DsarhoMetalLib *)lib_ptr;
        NSString *pKey = [NSString stringWithFormat:@"%016llx:%s", wrap.srcHash, fn_name];

        @synchronized(g_mtl_lock) {
            id<MTLComputePipelineState> cached = g_mtl_pso_cache[pKey];
            if (cached) {
                return (__bridge_retained void *)cached;
            }
        }

        NSString *name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [wrap.lib newFunctionWithName:name];
        if (!fn) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "Metal function '%s' not found", fn_name);
            }
            return NULL;
        }

        NSError *err = nil;
        id<MTLComputePipelineState> pso = nil;
        if (@available(macOS 11.0, *)) {
            if (wrap.archive) {
                MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                desc.binaryArchives = @[ wrap.archive ];
                // Fast path: load precompiled native Apple7 GPU ISA binary from on-disk archive!
                pso = [ctx.device newComputePipelineStateWithDescriptor:desc
                                                                options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                             reflection:nil
                                                                  error:&err];
                if (!pso) {
                    err = nil;
                    pso = [ctx.device newComputePipelineStateWithDescriptor:desc
                                                                    options:MTLPipelineOptionNone
                                                                 reflection:nil
                                                                      error:&err];
                    if (pso && wrap.archivePath) {
                        @synchronized(g_mtl_lock) {
                            NSError *aerr = nil;
                            if ([wrap.archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                                NSString *tmpPath = [NSString stringWithFormat:@"%@.tmp.%d", wrap.archivePath, (int)getpid()];
                                NSURL *tmpUrl = [NSURL fileURLWithPath:tmpPath];
                                if ([wrap.archive serializeToURL:tmpUrl error:&aerr]) {
                                    rename([tmpPath UTF8String], [wrap.archivePath UTF8String]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!pso) {
            pso = [ctx.device newComputePipelineStateWithFunction:fn error:&err];
        }
        if (!pso) {
            if (err_buf && err_cap > 0) {
                const char *msg = err ? [[err localizedDescription] UTF8String] : "unknown PSO error";
                strncpy(err_buf, msg ? msg : "PSO error", err_cap - 1);
                err_buf[err_cap - 1] = '\0';
            }
            return NULL;
        }

        @synchronized(g_mtl_lock) {
            g_mtl_pso_cache[pKey] = pso;
        }
        return (__bridge_retained void *)pso;
    }
}

uint64_t dsarho_mtl_pso_max_tg(void *pso_ptr) {
    if (!pso_ptr) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        return (uint64_t)[pso maxTotalThreadsPerThreadgroup];
    }
}

void dsarho_mtl_destroy_pso(void *pso_ptr) {
    if (!pso_ptr) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = (__bridge_transfer id<MTLComputePipelineState>)pso_ptr;
        (void)pso;
    }
}

void *dsarho_mtl_alloc_shared(void *ctx_ptr, size_t bytes) {
    if (!ctx_ptr) return NULL;
    if (bytes == 0) bytes = 16;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        return (__bridge_retained void *)buf;
    }
}

void *dsarho_mtl_alloc_private(void *ctx_ptr, size_t bytes) {
    if (!ctx_ptr) return NULL;
    if (bytes == 0) bytes = 16;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!buf) return NULL;
        return (__bridge_retained void *)buf;
    }
}

void *dsarho_mtl_buf_ptr(void *buf_ptr) {
    if (!buf_ptr) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
        return [buf contents];
    }
}

void dsarho_mtl_destroy_buf(void *buf_ptr) {
    if (!buf_ptr) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_ptr;
        (void)buf;
    }
}

void *dsarho_mtl_dispatch_threads_async(
    void *ctx_ptr,
    void *pso_ptr,
    void *const *bufs,
    uint32_t n_bufs,
    const void *bytes_data,
    uint32_t bytes_len,
    uint32_t bytes_idx,
    uint64_t grid_x,
    uint64_t grid_y,
    uint64_t tg_x,
    uint64_t tg_y
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < n_bufs; i++) {
            if (bufs[i]) {
                id<MTLBuffer> b = (__bridge id<MTLBuffer>)bufs[i];
                [enc setBuffer:b offset:0 atIndex:i];
            }
        }
        if (bytes_data && bytes_len > 0) {
            [enc setBytes:bytes_data length:bytes_len atIndex:bytes_idx];
        }
        [enc dispatchThreads:MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, 1)];
        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

void *dsarho_mtl_dispatch_threadgroups_async(
    void *ctx_ptr,
    void *pso_ptr,
    void *const *bufs,
    uint32_t n_bufs,
    const void *bytes_data,
    uint32_t bytes_len,
    uint32_t bytes_idx,
    uint64_t num_tg_x,
    uint64_t num_tg_y,
    uint64_t tg_x,
    uint64_t tg_y
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (uint32_t i = 0; i < n_bufs; i++) {
            if (bufs[i]) {
                id<MTLBuffer> b = (__bridge id<MTLBuffer>)bufs[i];
                [enc setBuffer:b offset:0 atIndex:i];
            }
        }
        if (bytes_data && bytes_len > 0) {
            [enc setBytes:bytes_data length:bytes_len atIndex:bytes_idx];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_tg_x, (NSUInteger)num_tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, 1)];
        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

int dsarho_mtl_wait_cmd(void *cmd_ptr) {
    if (!cmd_ptr) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_ptr;
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Pipelined single-command-buffer Krylov batch for Wiedemann over F_q!
// Encodes `num_steps` consecutive SpMV + dot-product reductions into ONE command buffer
// with ZERO CPU-GPU synchronization inside the batch.
//
// Buffer bindings for pso_spmv_dot:
//   0: params (ctx mod q, n, num_tg)
//   1: pos1_off, 2: pos1_col
//   3: neg1_off, 4: neg1_col
//   5: small_off, 6: small_ent
//   7: oth_off,  8: oth_col, 9: oth_val
//  10: diag
//  11: u_vec
//  12: x_in   (ping-ponged each step)
//  13: x_out  (ping-ponged each step)
//  14: partial_dots
//  15: step_flags (uint2: step_idx, do_spmv)
//
// Buffer bindings for pso_reduce:
//   0: params
//   1: partial_dots
//   2: seq_out
//   3: red_info (uint2: start_step, num_steps)
int dsarho_mtl_run_krylov_batch(
    void *ctx_ptr,
    void *pso_spmv_dot_ptr,
    void *pso_reduce_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs, // 10 buffers: pos1_off..diag
    void *buf_u_ptr,
    void *buf_x0_ptr,
    void *buf_x1_ptr,
    void *buf_partial_ptr,
    void *buf_seq_ptr,
    uint32_t n,
    uint32_t start_step,
    uint32_t num_steps,
    uint32_t total_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_spmv = (__bridge id<MTLComputePipelineState>)pso_spmv_dot_ptr;
        id<MTLComputePipelineState> pso_red = (__bridge id<MTLComputePipelineState>)pso_reduce_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;
        id<MTLBuffer> b_x0 = (__bridge id<MTLBuffer>)buf_x0_ptr;
        id<MTLBuffer> b_x1 = (__bridge id<MTLBuffer>)buf_x1_ptr;
        id<MTLBuffer> b_partial = (__bridge id<MTLBuffer>)buf_partial_ptr;
        id<MTLBuffer> b_seq = (__bridge id<MTLBuffer>)buf_seq_ptr;

        NSUInteger num_tg = (NSUInteger)((n + tg_size - 1) / tg_size);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Bind static CSR + parameter buffers ONCE for the entire batch!
        [enc setComputePipelineState:pso_spmv];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_cold = (__bridge id<MTLBuffer>)csr_bufs[10 + i];
                [enc setBuffer:b_cold offset:0 atIndex:(NSUInteger)(17 + i)];
            }
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_u offset:0 atIndex:11];
        [enc setBuffer:b_partial offset:0 atIndex:14];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t k = start_step + s;
            id<MTLBuffer> x_in = (k & 1u) == 0 ? b_x0 : b_x1;
            id<MTLBuffer> x_out = (k & 1u) == 0 ? b_x1 : b_x0;
            // flags.x = local batch slot s (0..num_steps), flags.y = do_spmv
            uint32_t flags[2] = { s, (k + 1 < total_steps) ? 1u : 0u };

            [enc setBuffer:x_in offset:0 atIndex:12];
            [enc setBuffer:x_out offset:0 atIndex:13];
            [enc setBytes:flags length:sizeof(flags) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
        }

        // Reduce ALL num_steps dot products in ONE parallel multi-threadgroup kernel!
        uint32_t red_info[2] = { start_step, num_steps };
        [enc setComputePipelineState:pso_red];
        [enc setBuffer:b_params offset:0 atIndex:0];
        [enc setBuffer:b_partial offset:0 atIndex:1];
        [enc setBuffer:b_seq offset:0 atIndex:2];
        [enc setBytes:red_info length:sizeof(red_info) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_steps, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Pipelined single-command-buffer PolyEval batch for Wiedemann:
// z += g_coeffs[k] * x_in; x_out = A * x_in
int dsarho_mtl_run_polyeval_batch(
    void *ctx_ptr,
    void *pso_step_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs, // 10 buffers
    void *buf_g_coeffs_ptr,
    void *buf_z_ptr,
    void *buf_x0_ptr,
    void *buf_x1_ptr,
    uint32_t n,
    uint32_t start_step,
    uint32_t num_steps,
    uint32_t total_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_step_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_g = (__bridge id<MTLBuffer>)buf_g_coeffs_ptr;
        id<MTLBuffer> b_z = (__bridge id<MTLBuffer>)buf_z_ptr;
        id<MTLBuffer> b_x0 = (__bridge id<MTLBuffer>)buf_x0_ptr;
        id<MTLBuffer> b_x1 = (__bridge id<MTLBuffer>)buf_x1_ptr;

        NSUInteger num_tg = (NSUInteger)((n + tg_size - 1) / tg_size);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_cold = (__bridge id<MTLBuffer>)csr_bufs[10 + i];
                [enc setBuffer:b_cold offset:0 atIndex:(NSUInteger)(17 + i)];
            }
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_g offset:0 atIndex:11];
        [enc setBuffer:b_z offset:0 atIndex:12];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t k = start_step + s;
            id<MTLBuffer> x_in = (k & 1u) == 0 ? b_x0 : b_x1;
            id<MTLBuffer> x_out = (k & 1u) == 0 ? b_x1 : b_x0;
            uint32_t flags[2] = { k, (k + 1 < total_steps) ? 1u : 0u };

            [enc setBuffer:x_in offset:0 atIndex:13];
            [enc setBuffer:x_out offset:0 atIndex:14];
            [enc setBytes:flags length:sizeof(flags) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// Block Wiedemann (B = 4 or B = 8) Single-Kernel Pipelined Krylov Batch!
// Encodes `num_steps` consecutive B-vector SpMV + sparse U^T X sampling steps
// in ONE command buffer with ZERO second reduction kernel and ZERO partial_dots!
// =========================================================================
int dsarho_mtl_run_block_krylov_batch(
    void *ctx_ptr,
    void *pso_step_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs, // 14 buffers (0..9 standard CSR, 10..13 optional hybrid cold CSR)
    void *buf_u_rows_ptr,
    void *buf_u_vals_ptr,
    void *buf_x0_ptr,
    void *buf_x1_ptr,
    void *buf_seq_ptr,
    uint32_t n,
    uint32_t block_width,   // 4 or 8
    uint32_t sample_u_rows, // 4 or 8 (for B=4), 8 or 16 (for B=8)
    uint32_t start_step,
    uint32_t num_steps,
    uint32_t total_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_step_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_ur = (__bridge id<MTLBuffer>)buf_u_rows_ptr;
        id<MTLBuffer> b_uv = (__bridge id<MTLBuffer>)buf_u_vals_ptr;
        id<MTLBuffer> b_x0 = (__bridge id<MTLBuffer>)buf_x0_ptr;
        id<MTLBuffer> b_x1 = (__bridge id<MTLBuffer>)buf_x1_ptr;
        id<MTLBuffer> b_seq = (__bridge id<MTLBuffer>)buf_seq_ptr;

        // num_spmv_tg threadgroups for SpMV + sample_tg threadgroups for U^T X sampling!
        // When bit 31 of sample_u_rows is set (Zero-CIOS sparse +-1 U^T), fan sampling across
        // ceil(m_u * block_width / tg_size) parallel threadgroups (even at M=256/512, < 2 us!).
        uint32_t m_u_only = sample_u_rows & 0x7FFFFFFFu;
        int is_pm1_u = (sample_u_rows & 0x80000000u) != 0u;
        NSUInteger sample_tg = (m_u_only == 0u) ? 1u
            : (is_pm1_u
                ? (NSUInteger)(((uint64_t)m_u_only * (uint64_t)block_width + (uint64_t)tg_size - 1ULL) / (uint64_t)tg_size)
                : 1u);
        if (sample_tg == 0) sample_tg = 1;
        NSUInteger num_spmv_tg = (NSUInteger)(((uint64_t)n * (uint64_t)block_width + (uint64_t)tg_size - 1ULL) / (uint64_t)tg_size);
        NSUInteger total_tg = num_spmv_tg + sample_tg;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_cold = (__bridge id<MTLBuffer>)csr_bufs[10 + i];
                [enc setBuffer:b_cold offset:0 atIndex:(NSUInteger)(17 + i)];
            }
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_ur offset:0 atIndex:11];
        [enc setBuffer:b_uv offset:0 atIndex:12];
        [enc setBuffer:b_seq offset:0 atIndex:15];

        int is_preshift = (start_step == 0xFFFFFFFFu);
        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t k = start_step + s;
            id<MTLBuffer> x_in = (is_preshift || (k & 1u) == 0) ? b_x0 : b_x1;
            id<MTLBuffer> x_out = (is_preshift || (k & 1u) == 0) ? b_x1 : b_x0;
            uint32_t flags[4] = {
                is_preshift ? 0u : k,
                (is_preshift || (k + 1u < total_steps)) ? 1u : 0u,
                (uint32_t)num_spmv_tg,
                is_preshift ? 0u : sample_u_rows
            };
            [enc setBuffer:x_in offset:0 atIndex:13];
            [enc setBuffer:x_out offset:0 atIndex:14];
            [enc setBytes:flags length:sizeof(flags) atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(total_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// 2D Vertical-Stripe SLC-Locked Cache-Tiled Block Wiedemann (B = 16 / 32)!
// Encodes `num_steps * num_row_tiles * num_stripes` tiled passes in ONE
// command buffer with ZERO CPU-GPU sync and optional Snake-Order stripe
// traversal so BOTH `x_in[stripe]` (21 MB) and `x_out[row_tile]` (21 MB)
// stay resident inside Apple M1 Max's 48 MB SLC!
// =========================================================================
int dsarho_mtl_run_block_tiled_krylov_batch(
    void *ctx_ptr,
    void *pso_tiled_ptr,
    void *pso_interior_ptr, // optional zero-CIOS lean PSO for interior stripes (pass_mode == 0)
    void *buf_params_ptr,
    void *const *csr_bufs, // 18 buffers: 0..9 standard/stripe CSR, 14..17 hot8 CSR
    void *buf_u_rows_ptr,
    void *buf_u_vals_ptr,
    void *buf_x0_ptr,
    void *buf_x1_ptr,
    void *buf_seq_ptr,
    uint32_t n,
    uint32_t block_width,   // 16 or 32
    uint32_t sample_u_rows, // 16 or 32
    uint32_t stripe_w,      // 65536 (B=16) or 32768 (B=32)
    uint32_t num_stripes,
    uint32_t row_tile_h,    // n (1D stripe) or 65536/32768 (2D SLC-locked tile!)
    uint32_t snake_order,   // 0=forward, 1=snake/zig-zag across row tiles
    const uint32_t *tile_dcsr_start, // optional [num_row_tiles * num_stripes] DCSR active-row slice starts
    const uint32_t *tile_dcsr_count, // optional [num_row_tiles * num_stripes] active-row counts
    uint32_t start_step,
    uint32_t num_steps,
    uint32_t total_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_tiled_ptr;
        const char *no_lean = getenv("DSARHO_NO_LEAN_STRIPE");
        id<MTLComputePipelineState> pso_interior = (pso_interior_ptr != NULL && (no_lean == NULL || no_lean[0] != '1'))
            ? (__bridge id<MTLComputePipelineState>)pso_interior_ptr
            : nil;
        id<MTLComputePipelineState> cur_pso = pso;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_ur = (__bridge id<MTLBuffer>)buf_u_rows_ptr;
        id<MTLBuffer> b_uv = (__bridge id<MTLBuffer>)buf_u_vals_ptr;
        id<MTLBuffer> b_x0 = (__bridge id<MTLBuffer>)buf_x0_ptr;
        id<MTLBuffer> b_x1 = (__bridge id<MTLBuffer>)buf_x1_ptr;
        id<MTLBuffer> b_seq = (__bridge id<MTLBuffer>)buf_seq_ptr;

        uint32_t r_tile = (row_tile_h == 0u || row_tile_h > n) ? n : row_tile_h;
        uint32_t num_row_tiles = (n + r_tile - 1u) / r_tile;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            id<MTLBuffer> b_dcsr = (__bridge id<MTLBuffer>)csr_bufs[10];
            [enc setBuffer:b_dcsr offset:0 atIndex:18];
        } else {
            [enc setBuffer:b_csr[0] offset:0 atIndex:18];
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_ur offset:0 atIndex:11];
        [enc setBuffer:b_uv offset:0 atIndex:12];
        [enc setBuffer:b_seq offset:0 atIndex:15];

        uint32_t m_u_only = sample_u_rows & 0x7FFFFFFFu;
        int is_pm1_u = (sample_u_rows & 0x80000000u) != 0u;
        NSUInteger sample_tg = (m_u_only == 0u) ? 0u
            : (is_pm1_u
                ? (NSUInteger)(((uint64_t)m_u_only * (uint64_t)block_width + (uint64_t)tg_size - 1ULL) / (uint64_t)tg_size)
                : 1u);
        int is_preshift = (start_step == 0xFFFFFFFFu);
        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t k = start_step + s;
            id<MTLBuffer> x_in = (is_preshift || (k & 1u) == 0) ? b_x0 : b_x1;
            id<MTLBuffer> x_out = (is_preshift || (k & 1u) == 0) ? b_x1 : b_x0;
            uint32_t do_spmv = (is_preshift || (k + 1u < total_steps)) ? 1u : 0u;

            [enc setBuffer:x_in offset:0 atIndex:13];
            [enc setBuffer:x_out offset:0 atIndex:14];

            if (!do_spmv) {
                // Final sample-only step: sample_tg threadgroups evaluate U^T X_in
                if (cur_pso != pso) {
                    [enc setComputePipelineState:pso];
                    cur_pso = pso;
                }
                uint32_t flags0[4] = { 0u, 0u, 0u, 0u };
                uint32_t flags1[4] = { 0u, k, 0u, sample_u_rows };
                [enc setBytes:flags0 length:sizeof(flags0) atIndex:16];
                [enc setBytes:flags1 length:sizeof(flags1) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(sample_tg > 0 ? sample_tg : 1u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
                continue;
            }

            const char *no_f2 = getenv("DSARHO_NO_FUSE2");
            const char *force_f2 = getenv("DSARHO_FORCE_FUSE2");
            // Live M1 Max A/B: fusing 2 stripes wins +6.6% on Block-32 (8 stripes, halves 1.2GB x_out RMW & REDCs)
            // and +3.8% on B=1 Horner (4MB working set), while Block-16 S=64k (42MB x_in + 20MB CSR > 48MB SLC)
            // runs 9% faster single-stripe! Gate cleanly on B >= 32 or 2-stripe x_in <= 21MB!
            int default_f2 = (block_width >= 32u) || ((uint64_t)block_width * (uint64_t)stripe_w <= 524288ULL);
            int allow_fuse2 = (num_stripes >= 2u)
                && (no_f2 == NULL || no_f2[0] != '1')
                && (default_f2 || (force_f2 != NULL && force_f2[0] == '1'));
            for (uint32_t rt = 0; rt < num_row_tiles; rt++) {
                uint32_t row_start = rt * r_tile;
                uint32_t row_count = (row_start + r_tile <= n) ? r_tile : (n - row_start);
                uint32_t si = 0u;
                while (si < num_stripes) {
                    uint32_t sa = (snake_order && ((rt & 1u) != 0u)) ? (num_stripes - 1u - si) : si;
                    int can_fuse = allow_fuse2 && (si + 1u < num_stripes);
                    uint32_t sb = 0xFFFFu;
                    if (can_fuse) {
                        uint32_t sb_cand = (snake_order && ((rt & 1u) != 0u)) ? (num_stripes - 1u - (si + 1u)) : (si + 1u);
                        // Keep DCSR single-stripe compaction when either stripe is hyper-sparse (<75% active)
                        if (tile_dcsr_start != NULL && tile_dcsr_count != NULL) {
                            uint32_t ac_a = tile_dcsr_count[rt * num_stripes + sa];
                            uint32_t ac_b = tile_dcsr_count[rt * num_stripes + sb_cand];
                            if (ac_a * 4u < row_count * 3u || ac_b * 4u < row_count * 3u) {
                                can_fuse = 0;
                            }
                        }
                        if (can_fuse) {
                            sb = sb_cand;
                        }
                    }
                    uint32_t step_cnt = (sb != 0xFFFFu) ? 2u : 1u;
                    uint32_t pass_mode = ((si == 0u) ? 1u : 0u)
                                       | ((sa == 0u || sb == 0u) ? 2u : 0u)
                                       | ((si + step_cnt == num_stripes) ? 4u : 0u);
                    uint32_t do_sample = (!is_preshift && rt == 0u && si == 0u) ? sample_u_rows : 0u;
                    uint32_t disp_start = row_start;
                    uint32_t disp_count = row_count;
                    if (sb == 0xFFFFu && pass_mode == 0u && tile_dcsr_start != NULL && tile_dcsr_count != NULL) {
                        uint32_t tidx = rt * num_stripes + sa;
                        uint32_t acnt = tile_dcsr_count[tidx];
                        if (acnt == 0u && do_sample == 0u) {
                            si += 1u;
                            continue;
                        }
                        if (acnt * 4u < row_count * 3u) {
                            disp_start = tile_dcsr_start[tidx];
                            disp_count = acnt;
                            pass_mode |= 8u;
                        }
                    }
                    NSUInteger num_tile_tg = (NSUInteger)(((uint64_t)disp_count * (uint64_t)block_width + (uint64_t)tg_size - 1ULL) / (uint64_t)tg_size);
                    NSUInteger total_tg = num_tile_tg + (do_sample != 0u ? sample_tg : 0u);
                    id<MTLComputePipelineState> want_pso = (pso_interior != nil
                        && (pass_mode & 7u) == 0u
                        && do_sample == 0u
                        && (block_width >= 32u || sb == 0xFFFFu))
                        ? pso_interior
                        : pso;
                    if (want_pso != cur_pso) {
                        [enc setComputePipelineState:want_pso];
                        cur_pso = want_pso;
                    }
                    uint32_t packed_stripes = (sa & 0xFFFFu) | ((sb & 0xFFFFu) << 16);
                    uint32_t flags0[4] = { disp_start, disp_count, packed_stripes, stripe_w };
                    uint32_t flags1[4] = { pass_mode, is_preshift ? 0u : k, (uint32_t)num_tile_tg, do_sample };
                    [enc setBytes:flags0 length:sizeof(flags0) atIndex:16];
                    [enc setBytes:flags1 length:sizeof(flags1) atIndex:17];
                    [enc dispatchThreadgroups:MTLSizeMake(total_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
                    si += step_cnt;
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// Block Wiedemann (B = 4 or B = 8) Pipelined Horner Evaluation Batch:
//   w_out = A * w_in + V * f_coeffs[d]   (or for d == 0: w_out = V * f_coeffs[0])
// Runs ONLY ceil(N / B) single-vector SpMV steps!
// =========================================================================
int dsarho_mtl_run_block_horner_batch(
    void *ctx_ptr,
    void *pso_horner_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs, // 10 buffers
    void *buf_v_ptr,       // N x B initial block V
    void *buf_f_ptr,       // (L + 1) x B generator coefficients f[d][0..B]
    void *buf_w0_ptr,
    void *buf_w1_ptr,
    uint32_t n,
    uint32_t start_d,
    uint32_t num_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_horner_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_v = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> b_f = (__bridge id<MTLBuffer>)buf_f_ptr;
        id<MTLBuffer> b_w0 = (__bridge id<MTLBuffer>)buf_w0_ptr;
        id<MTLBuffer> b_w1 = (__bridge id<MTLBuffer>)buf_w1_ptr;

        NSUInteger num_tg = (NSUInteger)((n + tg_size - 1u) / tg_size);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_cold = (__bridge id<MTLBuffer>)csr_bufs[10 + i];
                [enc setBuffer:b_cold offset:0 atIndex:(NSUInteger)(17 + i)];
            }
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_v offset:0 atIndex:11];
        [enc setBuffer:b_f offset:0 atIndex:12];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t d = start_d + s;
            // d == 0 writes into b_w0 (no A * w_in!); d == 1 reads b_w0 -> writes b_w1, etc.
            id<MTLBuffer> w_in = (d & 1u) == 1 ? b_w0 : b_w1;
            id<MTLBuffer> w_out = (d & 1u) == 1 ? b_w1 : b_w0;
            uint32_t flags[2] = { d, (d > 0u) ? 1u : 0u };
            [enc setBuffer:w_in offset:0 atIndex:13];
            [enc setBuffer:w_out offset:0 atIndex:14];
            [enc setBytes:flags length:sizeof(flags) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// 2D Vertical-Stripe SLC-Locked Tiled Block-16 Horner Evaluation Batch:
//   Reuses the ALREADY-ALLOCATED TiledStripe2D CSR buffers with ZERO duplicate
//   CSR RAM while keeping w_in/w_out SLC-locked for N > 65536!
// =========================================================================
int dsarho_mtl_run_block_tiled_horner_batch(
    void *ctx_ptr,
    void *pso_tiled_horner_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs, // 18 buffers: 0..9 stripe CSR, 14..17 hot8 CSR
    void *buf_v_ptr,
    void *buf_f_ptr,
    void *buf_w0_ptr,
    void *buf_w1_ptr,
    uint32_t n,
    uint32_t stripe_w,
    uint32_t num_stripes,
    uint32_t row_tile_h,
    uint32_t snake_order,
    const uint32_t *tile_dcsr_start,
    const uint32_t *tile_dcsr_count,
    uint32_t start_d,
    uint32_t num_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_tiled_horner_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_v = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> b_f = (__bridge id<MTLBuffer>)buf_f_ptr;
        id<MTLBuffer> b_w0 = (__bridge id<MTLBuffer>)buf_w0_ptr;
        id<MTLBuffer> b_w1 = (__bridge id<MTLBuffer>)buf_w1_ptr;

        uint32_t r_tile = (row_tile_h == 0u || row_tile_h > n) ? n : row_tile_h;
        uint32_t num_row_tiles = (n + r_tile - 1u) / r_tile;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            id<MTLBuffer> b_dcsr = (__bridge id<MTLBuffer>)csr_bufs[10];
            [enc setBuffer:b_dcsr offset:0 atIndex:18];
        } else {
            [enc setBuffer:b_csr[0] offset:0 atIndex:18];
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_v offset:0 atIndex:11];
        [enc setBuffer:b_f offset:0 atIndex:12];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t d = start_d + s;
            id<MTLBuffer> w_in = (d & 1u) == 1 ? b_w0 : b_w1;
            id<MTLBuffer> w_out = (d & 1u) == 1 ? b_w1 : b_w0;
            [enc setBuffer:w_in offset:0 atIndex:13];
            [enc setBuffer:w_out offset:0 atIndex:14];

            if (d == 0u) {
                NSUInteger num_tg = (NSUInteger)((n + tg_size - 1u) / tg_size);
                uint32_t flags0[4] = { 0u, n, 0u, 0u };
                uint32_t flags1[4] = { 0u, 0u, 0u, 0u };
                [enc setBytes:flags0 length:sizeof(flags0) atIndex:16];
                [enc setBytes:flags1 length:sizeof(flags1) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
                continue;
            }

            const char *no_f2 = getenv("DSARHO_NO_FUSE2");
            int allow_fuse2 = (no_f2 == NULL || no_f2[0] != '1') && (num_stripes >= 2u);
            for (uint32_t rt = 0; rt < num_row_tiles; rt++) {
                uint32_t row_start = rt * r_tile;
                uint32_t row_count = (row_start + r_tile <= n) ? r_tile : (n - row_start);
                uint32_t si = 0u;
                while (si < num_stripes) {
                    uint32_t sa = (snake_order && ((rt & 1u) != 0u)) ? (num_stripes - 1u - si) : si;
                    int can_fuse = allow_fuse2 && (si + 1u < num_stripes);
                    uint32_t sb = 0xFFFFu;
                    if (can_fuse) {
                        uint32_t sb_cand = (snake_order && ((rt & 1u) != 0u)) ? (num_stripes - 1u - (si + 1u)) : (si + 1u);
                        if (tile_dcsr_start != NULL && tile_dcsr_count != NULL) {
                            uint32_t ac_a = tile_dcsr_count[rt * num_stripes + sa];
                            uint32_t ac_b = tile_dcsr_count[rt * num_stripes + sb_cand];
                            if (ac_a * 4u < row_count * 3u || ac_b * 4u < row_count * 3u) {
                                can_fuse = 0;
                            }
                        }
                        if (can_fuse) {
                            sb = sb_cand;
                        }
                    }
                    uint32_t step_cnt = (sb != 0xFFFFu) ? 2u : 1u;
                    uint32_t pass_mode = ((si == 0u) ? 1u : 0u)
                                       | ((sa == 0u || sb == 0u) ? 2u : 0u)
                                       | ((si + step_cnt == num_stripes) ? 4u : 0u);
                    uint32_t disp_start = row_start;
                    uint32_t disp_count = row_count;
                    if (sb == 0xFFFFu && pass_mode == 0u && tile_dcsr_start != NULL && tile_dcsr_count != NULL) {
                        uint32_t tidx = rt * num_stripes + sa;
                        uint32_t acnt = tile_dcsr_count[tidx];
                        if (acnt == 0u) {
                            si += 1u;
                            continue;
                        }
                        if (acnt * 4u < row_count * 3u) {
                            disp_start = tile_dcsr_start[tidx];
                            disp_count = acnt;
                            pass_mode |= 8u;
                        }
                    }
                    NSUInteger num_tile_tg = (NSUInteger)((disp_count + tg_size - 1u) / tg_size);
                    uint32_t packed_stripes = (sa & 0xFFFFu) | ((sb & 0xFFFFu) << 16);
                    uint32_t flags0[4] = { disp_start, disp_count, packed_stripes, stripe_w };
                    uint32_t flags1[4] = { pass_mode, d, 1u, 0u };
                    [enc setBytes:flags0 length:sizeof(flags0) atIndex:16];
                    [enc setBytes:flags1 length:sizeof(flags1) atIndex:17];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tile_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
                    si += step_cnt;
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// Round 7: Untiled Fused Single-Dispatch Sparse-V B=1 Horner Batch!
//   1 PSO, 1 dispatch/step (fuses 1-byte v_col_of_row[gid] directly into SpMV!)
// =========================================================================
int dsarho_mtl_run_block_sparse_v_horner_batch(
    void *ctx_ptr,
    void *pso_spmv_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs,
    void *buf_v_col_ptr,
    void *buf_f_ptr,
    void *buf_w0_ptr,
    void *buf_w1_ptr,
    uint32_t n,
    uint32_t b_width,
    uint32_t start_d,
    uint32_t num_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_spmv = (__bridge id<MTLComputePipelineState>)pso_spmv_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_vc = (__bridge id<MTLBuffer>)buf_v_col_ptr;
        id<MTLBuffer> b_f = (__bridge id<MTLBuffer>)buf_f_ptr;
        id<MTLBuffer> b_w0 = (__bridge id<MTLBuffer>)buf_w0_ptr;
        id<MTLBuffer> b_w1 = (__bridge id<MTLBuffer>)buf_w1_ptr;

        NSUInteger num_tg = (NSUInteger)((n + tg_size - 1u) / tg_size);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_spmv];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_cold = (__bridge id<MTLBuffer>)csr_bufs[10 + i];
                [enc setBuffer:b_cold offset:0 atIndex:(NSUInteger)(17 + i)];
            }
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_vc offset:0 atIndex:11];
        [enc setBuffer:b_f offset:0 atIndex:12];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t d = start_d + s;
            id<MTLBuffer> w_in = (d & 1u) == 1 ? b_w0 : b_w1;
            id<MTLBuffer> w_out = (d & 1u) == 1 ? b_w1 : b_w0;
            uint32_t flags[4] = { d, b_width, (d > 0u) ? 1u : 0u, 0u };
            [enc setBuffer:w_in offset:0 atIndex:13];
            [enc setBuffer:w_out offset:0 atIndex:14];
            [enc setBytes:flags length:sizeof(flags) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// Round 7: Tiled Multi-Stripe Fused (up to 8x) Zero-CIOS Lean Sparse-V B=1 Horner!
// =========================================================================
typedef struct {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t stripe_w;
    uint32_t pass_mode;
    uint32_t n_stripes_pass;
    uint32_t stripes[16];
} HornerTileCfgHost;

int dsarho_mtl_run_block_tiled_sparse_v_horner_batch(
    void *ctx_ptr,
    void *pso_spmv_ptr,
    void *pso_interior_ptr,
    void *pso_zero_ptr,
    void *pso_vadd_ptr,
    void *buf_params_ptr,
    void *const *csr_bufs,
    void *buf_v_rows_ptr,
    void *buf_f_ptr,
    void *buf_w0_ptr,
    void *buf_w1_ptr,
    uint32_t n,
    uint32_t w_stride,
    uint32_t b_width,
    uint32_t k_per_col,
    uint32_t stripe_w,
    uint32_t num_stripes,
    uint32_t row_tile_h,
    uint32_t snake_order,
    const uint32_t *tile_dcsr_start,
    const uint32_t *tile_dcsr_count,
    uint32_t start_d,
    uint32_t num_steps,
    uint32_t tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_spmv = (__bridge id<MTLComputePipelineState>)pso_spmv_ptr;
        id<MTLComputePipelineState> pso_int = pso_interior_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_interior_ptr
            : nil;
        id<MTLComputePipelineState> pso_zero = (__bridge id<MTLComputePipelineState>)pso_zero_ptr;
        id<MTLComputePipelineState> pso_vadd = (__bridge id<MTLComputePipelineState>)pso_vadd_ptr;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_csr[10];
        for (int i = 0; i < 10; i++) b_csr[i] = (__bridge id<MTLBuffer>)csr_bufs[i];
        id<MTLBuffer> b_vr = (__bridge id<MTLBuffer>)buf_v_rows_ptr;
        id<MTLBuffer> b_f = (__bridge id<MTLBuffer>)buf_f_ptr;
        id<MTLBuffer> b_w0 = (__bridge id<MTLBuffer>)buf_w0_ptr;
        id<MTLBuffer> b_w1 = (__bridge id<MTLBuffer>)buf_w1_ptr;

        uint32_t max_fuse = 16u;
        const char *fuse_env = getenv("DSARHO_HORNER_FUSE");
        if (fuse_env != NULL) {
            int fv = atoi(fuse_env);
            if (fv >= 1 && fv <= 16) max_fuse = (uint32_t)fv;
        }
        // When ALL stripes fit in ONE fused pass (<= max_fuse), skip 2D row tiling completely -> 1 dispatch/step!
        uint32_t r_tile = (num_stripes <= max_fuse || row_tile_h == 0u || row_tile_h > n) ? n : row_tile_h;
        uint32_t num_row_tiles = (n + r_tile - 1u) / r_tile;

        uint32_t total_v = b_width * k_per_col;
        NSUInteger v_tg = (NSUInteger)((total_v + 63u) / 64u);
        if (v_tg == 0) v_tg = 1;
        uint32_t total_w_words = n * w_stride;
        NSUInteger z_tg = (NSUInteger)((total_w_words + 255u) / 256u);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:b_params offset:0 atIndex:0];
        for (int i = 0; i < 10; i++) {
            [enc setBuffer:b_csr[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        if (csr_bufs[10] != NULL) {
            id<MTLBuffer> b_dcsr = (__bridge id<MTLBuffer>)csr_bufs[10];
            [enc setBuffer:b_dcsr offset:0 atIndex:18];
        } else {
            [enc setBuffer:b_csr[0] offset:0 atIndex:18];
        }
        if (csr_bufs[14] != NULL) {
            for (int i = 0; i < 4; i++) {
                id<MTLBuffer> b_hot8 = (__bridge id<MTLBuffer>)csr_bufs[14 + i];
                [enc setBuffer:b_hot8 offset:0 atIndex:(NSUInteger)(21 + i)];
            }
        }
        [enc setBuffer:b_vr offset:0 atIndex:11];
        [enc setBuffer:b_f offset:0 atIndex:12];

        for (uint32_t s = 0; s < num_steps; s++) {
            uint32_t d = start_d + s;
            id<MTLBuffer> w_in = (d & 1u) == 1 ? b_w0 : b_w1;
            id<MTLBuffer> w_out = (d & 1u) == 1 ? b_w1 : b_w0;
            [enc setBuffer:w_in offset:0 atIndex:13];
            [enc setBuffer:w_out offset:0 atIndex:14];

            if (d == 0u) {
                [enc setComputePipelineState:pso_zero];
                [enc setBytes:&total_w_words length:sizeof(uint32_t) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                id<MTLComputePipelineState> cur_pso = nil;
                for (uint32_t rt = 0; rt < num_row_tiles; rt++) {
                    uint32_t row_start = rt * r_tile;
                    uint32_t row_count = (row_start + r_tile <= n) ? r_tile : (n - row_start);
                    uint32_t si = 0u;
                    while (si < num_stripes) {
                        uint32_t take = num_stripes - si;
                        if (take > max_fuse) take = max_fuse;
                        HornerTileCfgHost cfg;
                        cfg.row_start = row_start;
                        cfg.row_count = row_count;
                        cfg.stripe_w = stripe_w;
                        cfg.n_stripes_pass = take;
                        int has_zero_stripe = 0;
                        for (uint32_t j = 0; j < 16u; j++) {
                            if (j < take) {
                                uint32_t st = (snake_order && ((rt & 1u) != 0u))
                                    ? (num_stripes - 1u - (si + j))
                                    : (si + j);
                                cfg.stripes[j] = st;
                                if (st == 0u) has_zero_stripe = 1;
                            } else {
                                cfg.stripes[j] = 0u;
                            }
                        }
                        uint32_t pass_mode = ((si == 0u) ? 1u : 0u)
                                           | (has_zero_stripe ? 2u : 0u)
                                           | ((si + take == num_stripes) ? 4u : 0u);
                        if (take == 1u && pass_mode == 0u && tile_dcsr_start != NULL && tile_dcsr_count != NULL) {
                            uint32_t tidx = rt * num_stripes + cfg.stripes[0];
                            uint32_t acnt = tile_dcsr_count[tidx];
                            if (acnt == 0u) {
                                si += 1u;
                                continue;
                            }
                            if (acnt * 4u < row_count * 3u) {
                                cfg.row_start = tile_dcsr_start[tidx];
                                cfg.row_count = acnt;
                                pass_mode |= 8u;
                            }
                        }
                        cfg.pass_mode = pass_mode;
                        id<MTLComputePipelineState> want = (pso_int != nil && (pass_mode & 7u) == 0u)
                            ? pso_int
                            : pso_spmv;
                        if (want != cur_pso) {
                            [enc setComputePipelineState:want];
                            cur_pso = want;
                        }
                        NSUInteger num_tile_tg = (NSUInteger)((cfg.row_count + tg_size - 1u) / tg_size);
                        [enc setBytes:&cfg length:sizeof(cfg) atIndex:16];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tile_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_size, 1, 1)];
                        si += take;
                    }
                }
            }
            uint32_t vflags[4] = { d, b_width, k_per_col, total_v };
            [enc setComputePipelineState:pso_vadd];
            [enc setBytes:vflags length:sizeof(vflags) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(v_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// =========================================================================
// Single-Command-Buffer Fused 6-Stage GPU Lattice Sieve Pipeline +
// Optional Franke-Kleinjung 2D Bucket Scatter + Stage-5 GPU Cofactorizer +
// Native Metal Indirect Dispatch!
// Encodes: transform -> [fk_bucket_scatter] -> SRAM sieve -> prep_ind ->
// filter_rat (indirect) -> prep_ind -> filter_alg (indirect) -> prep_ind ->
// filter_cofactors_gpu (indirect) in ONE command buffer & ONE encoder!
// =========================================================================
void *dsarho_mtl_dispatch_sieve_pipeline_async(
    void *ctx_ptr,
    void *pso_xform_ptr,
    void *pso_zero_ptr,
    void *pso_bucket_ptr,
    void *pso_sieve_ptr,
    void *pso_sieve_even_ptr,
    void *pso_prep_ind_ptr,
    void *pso_filt_rat_ptr,
    void *pso_filt_alg_ptr,
    void *pso_filt_cof_ptr,
    void *buf_params_ptr,
    void *buf_lats_ptr,
    void *buf_rat_fb_ptr,
    void *buf_alg_fb_ptr,
    void *buf_rat_static_ptr,
    void *buf_alg_static_ptr,
    void *buf_rat_mapped_ptr,
    void *buf_alg_mapped_ptr,
    void *buf_bucket_counts_ptr,
    void *buf_bucket_data_ptr,
    void *buf_thresh_ptr,
    void *buf_cand_count_ptr,
    void *buf_cands_ptr,
    void *buf_rat_count_ptr,
    void *buf_rat_cands_ptr,
    void *buf_alg_count_ptr,
    void *buf_alg_cands_ptr,
    void *buf_filt_count_ptr,
    void *buf_filt_cands_ptr,
    void *buf_filt_params_ptr,
    void *buf_gm_rat_ptr,
    void *buf_gm_alg_ptr,
    void *buf_ind_rat_ptr,
    void *buf_ind_alg_ptr,
    void *buf_ind_cof_ptr,
    uint32_t num_q,
    uint32_t num_j_blks,
    uint32_t even_j_blks,
    uint32_t max_cands,
    uint32_t n_bucket_primes,
    uint32_t bucket_q_slab,
    uint32_t buckets_per_q,
    uint32_t n_total_fb,    // 0 => legacy 1D xform (num_q TGs), >0 => 2D 8x batch-inv xform!
    uint32_t sieve_tg_size  // 256 or 512
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_xform = (__bridge id<MTLComputePipelineState>)pso_xform_ptr;
        id<MTLComputePipelineState> pso_zero = pso_zero_ptr ? (__bridge id<MTLComputePipelineState>)pso_zero_ptr : nil;
        id<MTLComputePipelineState> pso_bucket = pso_bucket_ptr ? (__bridge id<MTLComputePipelineState>)pso_bucket_ptr : nil;
        id<MTLComputePipelineState> pso_sieve = (__bridge id<MTLComputePipelineState>)pso_sieve_ptr;
        id<MTLComputePipelineState> pso_sieve_even = pso_sieve_even_ptr ? (__bridge id<MTLComputePipelineState>)pso_sieve_even_ptr : nil;
        id<MTLComputePipelineState> pso_prep = (__bridge id<MTLComputePipelineState>)pso_prep_ind_ptr;
        id<MTLComputePipelineState> pso_frat = pso_filt_rat_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_rat_ptr : nil;
        id<MTLComputePipelineState> pso_falg = pso_filt_alg_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_alg_ptr : nil;
        id<MTLComputePipelineState> pso_fcof = pso_filt_cof_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_cof_ptr : nil;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;
        id<MTLBuffer> b_rat_fb = (__bridge id<MTLBuffer>)buf_rat_fb_ptr;
        id<MTLBuffer> b_alg_fb = (__bridge id<MTLBuffer>)buf_alg_fb_ptr;
        id<MTLBuffer> b_rat_st = (__bridge id<MTLBuffer>)buf_rat_static_ptr;
        id<MTLBuffer> b_alg_st = (__bridge id<MTLBuffer>)buf_alg_static_ptr;
        id<MTLBuffer> b_rat_map = (__bridge id<MTLBuffer>)buf_rat_mapped_ptr;
        id<MTLBuffer> b_alg_map = (__bridge id<MTLBuffer>)buf_alg_mapped_ptr;
        id<MTLBuffer> b_bcnt = (__bridge id<MTLBuffer>)buf_bucket_counts_ptr;
        id<MTLBuffer> b_bdat = (__bridge id<MTLBuffer>)buf_bucket_data_ptr;
        id<MTLBuffer> b_thresh = (__bridge id<MTLBuffer>)buf_thresh_ptr;
        id<MTLBuffer> b_cc = (__bridge id<MTLBuffer>)buf_cand_count_ptr;
        id<MTLBuffer> b_cands = (__bridge id<MTLBuffer>)buf_cands_ptr;
        id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)buf_rat_count_ptr;
        id<MTLBuffer> b_rcands = (__bridge id<MTLBuffer>)buf_rat_cands_ptr;
        id<MTLBuffer> b_ac = (__bridge id<MTLBuffer>)buf_alg_count_ptr;
        id<MTLBuffer> b_acands = (__bridge id<MTLBuffer>)buf_alg_cands_ptr;
        id<MTLBuffer> b_fc = (__bridge id<MTLBuffer>)buf_filt_count_ptr;
        id<MTLBuffer> b_fcands = (__bridge id<MTLBuffer>)buf_filt_cands_ptr;
        id<MTLBuffer> b_fp = (__bridge id<MTLBuffer>)buf_filt_params_ptr;
        id<MTLBuffer> b_gmr = (__bridge id<MTLBuffer>)buf_gm_rat_ptr;
        id<MTLBuffer> b_gma = (__bridge id<MTLBuffer>)buf_gm_alg_ptr;
        id<MTLBuffer> b_ind_r = (__bridge id<MTLBuffer>)buf_ind_rat_ptr;
        id<MTLBuffer> b_ind_a = (__bridge id<MTLBuffer>)buf_ind_alg_ptr;
        id<MTLBuffer> b_ind_c = (__bridge id<MTLBuffer>)buf_ind_cof_ptr;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Lattice FB transform (2D transposed 8x Montgomery batch-inversion when n_total_fb > 0!)
        //    Bit 31 of `n_total_fb` selects Round 12 Fused Zero-DRAM-Roundtrip `xform + fk_bucket_scatter`:
        //    `pso_xform` transforms ONLY the ~3.5k SRAM primes, while `pso_bucket` fuses xform+scatter in registers!
        int fused_fk = ((n_total_fb & 0x80000000u) != 0u);
        uint32_t n_xform_fb = n_total_fb & 0x7FFFFFFFu;
        if (!fused_fk || n_xform_fb > 0u) {
            [enc setComputePipelineState:pso_xform];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_rat_fb offset:0 atIndex:2];
            [enc setBuffer:b_alg_fb offset:0 atIndex:3];
            [enc setBuffer:b_rat_map offset:0 atIndex:4];
            [enc setBuffer:b_alg_map offset:0 atIndex:5];
            if (n_xform_fb > 0u) {
                NSUInteger xform_tx = (NSUInteger)((n_xform_fb + 255u) / 256u);
                NSUInteger xform_ty = (NSUInteger)((num_q + 7u) / 8u);
                [enc dispatchThreadgroups:MTLSizeMake(xform_tx, xform_ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_q, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 1B + 2. SLC-Locked Mini-Batch 16-bit FK-Bucket Scatter + On-Chip SRAM Lattice Sieve!
        // Reuses ONE 20-40 MB uint16_t bucket buffer 100% inside M1 Max's 48 MB SLC across slabs
        // of `bucket_q_slab` special-q's inside the SAME MTLCommandBuffer & encoder (zero CPU sync)!
        NSUInteger stg = (sieve_tg_size >= 512u) ? 512 : 256;
        const char *leg_grid = getenv("DSARHO_SIEVE_LEGACY_GRID");
        int use_tgrid = (leg_grid == NULL || leg_grid[0] != '1');
        int use_even_pack = (pso_sieve_even != nil && even_j_blks > 0u);
        if (pso_bucket && n_bucket_primes > 0u) {
            uint32_t slab = (bucket_q_slab > 0u) ? bucket_q_slab : num_q;
            NSUInteger b_tg_x = (NSUInteger)((n_bucket_primes + 255u) / 256u);
            for (uint32_t q_off = 0u; q_off < num_q; q_off += slab) {
                uint32_t q_cnt = (q_off + slab <= num_q) ? slab : (num_q - q_off);
                uint32_t n_bcnt = slab * buckets_per_q;
                if (pso_zero && n_bcnt > 0u) {
                    [enc setComputePipelineState:pso_zero];
                    [enc setBuffer:b_bcnt offset:0 atIndex:0];
                    [enc setBytes:&n_bcnt length:sizeof(uint32_t) atIndex:1];
                    NSUInteger z_tg = (NSUInteger)((n_bcnt + 255u) / 256u);
                    [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                uint32_t q_off_fk = use_even_pack ? (q_off | 0x40000000u) : q_off;
                if (fused_fk) {
                    uint32_t q_info[2] = { q_off_fk, q_cnt };
                    [enc setComputePipelineState:pso_bucket];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_lats offset:0 atIndex:1];
                    [enc setBuffer:b_rat_fb offset:0 atIndex:2];
                    [enc setBuffer:b_alg_fb offset:0 atIndex:3];
                    [enc setBuffer:b_bcnt offset:0 atIndex:4];
                    [enc setBuffer:b_bdat offset:0 atIndex:5];
                    [enc setBytes:q_info length:sizeof(q_info) atIndex:6];
                    NSUInteger b_tg_y = (NSUInteger)((q_cnt + 7u) / 8u);
                    [enc dispatchThreadgroups:MTLSizeMake(b_tg_x, b_tg_y, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_bucket];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_rat_map offset:0 atIndex:1];
                    [enc setBuffer:b_alg_map offset:0 atIndex:2];
                    [enc setBuffer:b_bcnt offset:0 atIndex:3];
                    [enc setBuffer:b_bdat offset:0 atIndex:4];
                    [enc setBytes:&q_off_fk length:sizeof(uint32_t) atIndex:5];
                    [enc setBuffer:b_rat_st offset:0 atIndex:6];
                    [enc setBuffer:b_alg_st offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(b_tg_x, (NSUInteger)q_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                uint32_t q_off_sieve = use_tgrid ? (q_off | 0x80000000u) : q_off;
                MTLSize sieve_grid = use_tgrid
                    ? MTLSizeMake((NSUInteger)num_j_blks, (NSUInteger)q_cnt, 1)
                    : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)num_j_blks, 1);
                [enc setComputePipelineState:pso_sieve];
                [enc setBuffer:b_params offset:0 atIndex:0];
                [enc setBuffer:b_rat_map offset:0 atIndex:1];
                [enc setBuffer:b_alg_map offset:0 atIndex:2];
                [enc setBuffer:b_thresh offset:0 atIndex:3];
                [enc setBuffer:b_cc offset:0 atIndex:4];
                [enc setBuffer:b_cands offset:0 atIndex:5];
                [enc setBuffer:b_bcnt offset:0 atIndex:6];
                [enc setBuffer:b_bdat offset:0 atIndex:7];
                [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                [enc setBuffer:b_rat_st offset:0 atIndex:9];
                [enc setBuffer:b_alg_st offset:0 atIndex:10];
                [enc dispatchThreadgroups:sieve_grid
                    threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                if (use_even_pack) {
                    MTLSize even_grid = use_tgrid
                        ? MTLSizeMake((NSUInteger)even_j_blks, (NSUInteger)q_cnt, 1)
                        : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)even_j_blks, 1);
                    [enc setComputePipelineState:pso_sieve_even];
                    [enc dispatchThreadgroups:even_grid
                        threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                }
            }
        } else {
            uint32_t q_off_sieve = use_tgrid ? 0x80000000u : 0u;
            MTLSize sieve_grid = use_tgrid
                ? MTLSizeMake((NSUInteger)num_j_blks, (NSUInteger)num_q, 1)
                : MTLSizeMake((NSUInteger)num_q, (NSUInteger)num_j_blks, 1);
            [enc setComputePipelineState:pso_sieve];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_rat_map offset:0 atIndex:1];
            [enc setBuffer:b_alg_map offset:0 atIndex:2];
            [enc setBuffer:b_thresh offset:0 atIndex:3];
            [enc setBuffer:b_cc offset:0 atIndex:4];
            [enc setBuffer:b_cands offset:0 atIndex:5];
            [enc setBuffer:b_bcnt offset:0 atIndex:6];
            [enc setBuffer:b_bdat offset:0 atIndex:7];
            [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
            [enc setBuffer:b_rat_st offset:0 atIndex:9];
            [enc setBuffer:b_alg_st offset:0 atIndex:10];
            [enc dispatchThreadgroups:sieve_grid
                threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            if (use_even_pack) {
                MTLSize even_grid = use_tgrid
                    ? MTLSizeMake((NSUInteger)even_j_blks, (NSUInteger)num_q, 1)
                    : MTLSizeMake((NSUInteger)num_q, (NSUInteger)even_j_blks, 1);
                [enc setComputePipelineState:pso_sieve_even];
                [enc dispatchThreadgroups:even_grid
                    threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            }
        }

        // 3a/3b. Optional Rational L1-broadcast multi-width GM pre-filter (skipped at B_0 >= 500k
        // where `MetalGPrefilter` rejects 99.9% of raw f-sieve hits 16x faster than GM over 283k primes!)
        if (pso_frat) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_cc offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_r offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_frat];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_gmr offset:0 atIndex:2];
            [enc setBuffer:b_cc offset:0 atIndex:3];
            [enc setBuffer:b_cands offset:0 atIndex:4];
            [enc setBuffer:b_rc offset:0 atIndex:5];
            [enc setBuffer:b_rcands offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_r
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 4a/4b. Optional Algebraic L1-broadcast GM pre-filter (skipped in Single-Side S1-Bern2St mode!)
        if (pso_falg) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_rc offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_a offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_falg];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_gma offset:0 atIndex:2];
            [enc setBuffer:b_rc offset:0 atIndex:3];
            [enc setBuffer:b_rcands offset:0 atIndex:4];
            [enc setBuffer:b_ac offset:0 atIndex:5];
            [enc setBuffer:b_acands offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_a
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5a/5b. Optional Stage-5 GPU 2-LP/3-LP cofactor filter (skipped in Single-Side S1-Bern2St mode!)
        if (pso_fcof) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_ac offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_c offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_fcof];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_ac offset:0 atIndex:1];
            [enc setBuffer:b_acands offset:0 atIndex:2];
            [enc setBuffer:b_fc offset:0 atIndex:3];
            [enc setBuffer:b_fcands offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_c
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

typedef struct {
    uint32_t q_off_flags;
    uint32_t stripe_shift;
    uint32_t stripe_mask;
    uint32_t num_stripes;
    uint32_t sb_cap;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} BobParamsHost;

// =========================================================================
// Round 11 Breakthrough #6: 2-Level SLC Bucket-of-Buckets (BoB) Sieve Pipeline!
// Identical to `dsarho_mtl_dispatch_sieve_pipeline_async`, replacing flat scattered
// `fk_bucket_scatter` with L1 coarse super-bucket scatter (`fk_bob_scatter_l1`, only
// ~64 L1-locked atomic counters!) + L2 zero-global-atomic TG-SRAM redist (`fk_bob_redist_l2`)!
// =========================================================================
void *dsarho_mtl_dispatch_sieve_pipeline_bob_async(
    void *ctx_ptr,
    void *pso_xform_ptr,
    void *pso_zero_ptr,
    void *pso_bob_l1_ptr,
    void *pso_bob_l2_ptr,
    void *pso_sieve_ptr,
    void *pso_sieve_even_ptr,
    void *pso_prep_ind_ptr,
    void *pso_filt_rat_ptr,
    void *pso_filt_alg_ptr,
    void *pso_filt_cof_ptr,
    void *buf_params_ptr,
    void *buf_lats_ptr,
    void *buf_rat_fb_ptr,
    void *buf_alg_fb_ptr,
    void *buf_rat_static_ptr,
    void *buf_alg_static_ptr,
    void *buf_rat_mapped_ptr,
    void *buf_alg_mapped_ptr,
    void *buf_sb_counts_ptr,
    void *buf_sb_data_ptr,
    void *buf_bucket_counts_ptr,
    void *buf_bucket_data_ptr,
    void *buf_thresh_ptr,
    void *buf_cand_count_ptr,
    void *buf_cands_ptr,
    void *buf_rat_count_ptr,
    void *buf_rat_cands_ptr,
    void *buf_alg_count_ptr,
    void *buf_alg_cands_ptr,
    void *buf_filt_count_ptr,
    void *buf_filt_cands_ptr,
    void *buf_filt_params_ptr,
    void *buf_gm_rat_ptr,
    void *buf_gm_alg_ptr,
    void *buf_ind_rat_ptr,
    void *buf_ind_alg_ptr,
    void *buf_ind_cof_ptr,
    uint32_t num_q,
    uint32_t num_j_blks,
    uint32_t even_j_blks,
    uint32_t max_cands,
    uint32_t n_bucket_primes,
    uint32_t bucket_q_slab,
    uint32_t stripe_shift,
    uint32_t num_stripes,
    uint32_t sb_cap,
    uint32_t bucket_num_sides,
    uint32_t n_total_fb,
    uint32_t sieve_tg_size
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_xform = (__bridge id<MTLComputePipelineState>)pso_xform_ptr;
        id<MTLComputePipelineState> pso_zero = pso_zero_ptr ? (__bridge id<MTLComputePipelineState>)pso_zero_ptr : nil;
        id<MTLComputePipelineState> pso_bob_l1 = (__bridge id<MTLComputePipelineState>)pso_bob_l1_ptr;
        id<MTLComputePipelineState> pso_bob_l2 = (__bridge id<MTLComputePipelineState>)pso_bob_l2_ptr;
        id<MTLComputePipelineState> pso_sieve = (__bridge id<MTLComputePipelineState>)pso_sieve_ptr;
        id<MTLComputePipelineState> pso_sieve_even = pso_sieve_even_ptr ? (__bridge id<MTLComputePipelineState>)pso_sieve_even_ptr : nil;
        id<MTLComputePipelineState> pso_prep = (__bridge id<MTLComputePipelineState>)pso_prep_ind_ptr;
        id<MTLComputePipelineState> pso_frat = pso_filt_rat_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_rat_ptr : nil;
        id<MTLComputePipelineState> pso_falg = pso_filt_alg_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_alg_ptr : nil;
        id<MTLComputePipelineState> pso_fcof = pso_filt_cof_ptr ? (__bridge id<MTLComputePipelineState>)pso_filt_cof_ptr : nil;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;
        id<MTLBuffer> b_rat_fb = (__bridge id<MTLBuffer>)buf_rat_fb_ptr;
        id<MTLBuffer> b_alg_fb = (__bridge id<MTLBuffer>)buf_alg_fb_ptr;
        id<MTLBuffer> b_rat_st = (__bridge id<MTLBuffer>)buf_rat_static_ptr;
        id<MTLBuffer> b_alg_st = (__bridge id<MTLBuffer>)buf_alg_static_ptr;
        id<MTLBuffer> b_rat_map = (__bridge id<MTLBuffer>)buf_rat_mapped_ptr;
        id<MTLBuffer> b_alg_map = (__bridge id<MTLBuffer>)buf_alg_mapped_ptr;
        id<MTLBuffer> b_sbcnt = (__bridge id<MTLBuffer>)buf_sb_counts_ptr;
        id<MTLBuffer> b_sbdat = (__bridge id<MTLBuffer>)buf_sb_data_ptr;
        id<MTLBuffer> b_bcnt = (__bridge id<MTLBuffer>)buf_bucket_counts_ptr;
        id<MTLBuffer> b_bdat = (__bridge id<MTLBuffer>)buf_bucket_data_ptr;
        id<MTLBuffer> b_thresh = (__bridge id<MTLBuffer>)buf_thresh_ptr;
        id<MTLBuffer> b_cc = (__bridge id<MTLBuffer>)buf_cand_count_ptr;
        id<MTLBuffer> b_cands = (__bridge id<MTLBuffer>)buf_cands_ptr;
        id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)buf_rat_count_ptr;
        id<MTLBuffer> b_rcands = (__bridge id<MTLBuffer>)buf_rat_cands_ptr;
        id<MTLBuffer> b_ac = (__bridge id<MTLBuffer>)buf_alg_count_ptr;
        id<MTLBuffer> b_acands = (__bridge id<MTLBuffer>)buf_alg_cands_ptr;
        id<MTLBuffer> b_fc = (__bridge id<MTLBuffer>)buf_filt_count_ptr;
        id<MTLBuffer> b_fcands = (__bridge id<MTLBuffer>)buf_filt_cands_ptr;
        id<MTLBuffer> b_fp = (__bridge id<MTLBuffer>)buf_filt_params_ptr;
        id<MTLBuffer> b_gmr = (__bridge id<MTLBuffer>)buf_gm_rat_ptr;
        id<MTLBuffer> b_gma = (__bridge id<MTLBuffer>)buf_gm_alg_ptr;
        id<MTLBuffer> b_ind_r = (__bridge id<MTLBuffer>)buf_ind_rat_ptr;
        id<MTLBuffer> b_ind_a = (__bridge id<MTLBuffer>)buf_ind_alg_ptr;
        id<MTLBuffer> b_ind_c = (__bridge id<MTLBuffer>)buf_ind_cof_ptr;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Lattice FB transform
        [enc setComputePipelineState:pso_xform];
        [enc setBuffer:b_params offset:0 atIndex:0];
        [enc setBuffer:b_lats offset:0 atIndex:1];
        [enc setBuffer:b_rat_fb offset:0 atIndex:2];
        [enc setBuffer:b_alg_fb offset:0 atIndex:3];
        [enc setBuffer:b_rat_map offset:0 atIndex:4];
        [enc setBuffer:b_alg_map offset:0 atIndex:5];
        if (n_total_fb > 0u) {
            NSUInteger xform_tx = (NSUInteger)((n_total_fb + 255u) / 256u);
            NSUInteger xform_ty = (NSUInteger)((num_q + 7u) / 8u);
            [enc dispatchThreadgroups:MTLSizeMake(xform_tx, xform_ty, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_q, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 1B + 1C + 2: 2-Level SLC Bucket-of-Buckets (L1 coarse scatter -> L2 TG-SRAM redist -> Sieve)
        NSUInteger stg = (sieve_tg_size >= 512u) ? 512 : 256;
        const char *leg_grid = getenv("DSARHO_SIEVE_LEGACY_GRID");
        int use_tgrid = (leg_grid == NULL || leg_grid[0] != '1');
        int use_even_pack = (pso_sieve_even != nil && even_j_blks > 0u);
        uint32_t slab = (bucket_q_slab > 0u) ? bucket_q_slab : num_q;
        NSUInteger b_tg_x = (NSUInteger)((n_bucket_primes + 255u) / 256u);
        uint32_t stripes_x_sides = num_stripes * bucket_num_sides;

        uint32_t sb_cshift_l1 = 0u;
        {
            const char *ev_sh = getenv("DSARHO_R79_SBCNT_SHIFT");
            if (ev_sh && ev_sh[0] != '\0') {
                int v = atoi(ev_sh);
                if (v < 0) v = 0;
                if (v > 5) v = 5;
                sb_cshift_l1 = (uint32_t)v;
            }
        }
        for (uint32_t q_off = 0u; q_off < num_q; q_off += slab) {
            uint32_t q_cnt = (q_off + slab <= num_q) ? slab : (num_q - q_off);
            uint32_t n_sbcnt = (q_cnt * stripes_x_sides) << sb_cshift_l1;
            if (pso_zero && n_sbcnt > 0u) {
                [enc setComputePipelineState:pso_zero];
                [enc setBuffer:b_sbcnt offset:0 atIndex:0];
                [enc setBytes:&n_sbcnt length:sizeof(uint32_t) atIndex:1];
                NSUInteger z_tg = (NSUInteger)((n_sbcnt + 255u) / 256u);
                [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            BobParamsHost bob;
            bob.q_off_flags = (q_off & 0x00FFFFFFu) | (sb_cshift_l1 << 24u) | (use_even_pack ? 0x40000000u : 0u);
            bob.stripe_shift = stripe_shift;
            bob.stripe_mask = (1u << stripe_shift) - 1u;
            bob.num_stripes = num_stripes;
            bob.sb_cap = sb_cap;
            bob._pad0 = 0u;
            bob._pad1 = 0u;
            bob._pad2 = 0u;

            // L1: Coarse row-stripe super-bucket scatter (only ~64 atomic counters in L1!)
            [enc setComputePipelineState:pso_bob_l1];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_rat_map offset:0 atIndex:1];
            [enc setBuffer:b_alg_map offset:0 atIndex:2];
            [enc setBuffer:b_sbcnt offset:0 atIndex:3];
            [enc setBuffer:b_sbdat offset:0 atIndex:4];
            [enc setBytes:&bob length:sizeof(BobParamsHost) atIndex:5];
            [enc setBuffer:b_rat_st offset:0 atIndex:6];
            [enc setBuffer:b_alg_st offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(b_tg_x, (NSUInteger)q_cnt, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // L2: Single-pass coalesced TG-SRAM redistribution (ZERO global atomics!)
            [enc setComputePipelineState:pso_bob_l2];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBytes:&bob length:sizeof(BobParamsHost) atIndex:1];
            [enc setBuffer:b_sbcnt offset:0 atIndex:2];
            [enc setBuffer:b_sbdat offset:0 atIndex:3];
            [enc setBuffer:b_bcnt offset:0 atIndex:4];
            [enc setBuffer:b_bdat offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)stripes_x_sides, (NSUInteger)q_cnt, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Identical SRAM lattice sieve consuming exact fine buckets
            uint32_t q_off_sieve = use_tgrid ? (q_off | 0x80000000u) : q_off;
            MTLSize sieve_grid = use_tgrid
                ? MTLSizeMake((NSUInteger)num_j_blks, (NSUInteger)q_cnt, 1)
                : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)num_j_blks, 1);
            [enc setComputePipelineState:pso_sieve];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_rat_map offset:0 atIndex:1];
            [enc setBuffer:b_alg_map offset:0 atIndex:2];
            [enc setBuffer:b_thresh offset:0 atIndex:3];
            [enc setBuffer:b_cc offset:0 atIndex:4];
            [enc setBuffer:b_cands offset:0 atIndex:5];
            [enc setBuffer:b_bcnt offset:0 atIndex:6];
            [enc setBuffer:b_bdat offset:0 atIndex:7];
            [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
            [enc setBuffer:b_rat_st offset:0 atIndex:9];
            [enc setBuffer:b_alg_st offset:0 atIndex:10];
            [enc dispatchThreadgroups:sieve_grid
                threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            if (use_even_pack) {
                MTLSize even_grid = use_tgrid
                    ? MTLSizeMake((NSUInteger)even_j_blks, (NSUInteger)q_cnt, 1)
                    : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)even_j_blks, 1);
                [enc setComputePipelineState:pso_sieve_even];
                [enc dispatchThreadgroups:even_grid
                    threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            }
        }

        // 3a/3b: Optional Filter rational / Side-0 candidates
        if (pso_frat) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_cc offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_r offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_frat];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_gmr offset:0 atIndex:2];
            [enc setBuffer:b_cc offset:0 atIndex:3];
            [enc setBuffer:b_cands offset:0 atIndex:4];
            [enc setBuffer:b_rc offset:0 atIndex:5];
            [enc setBuffer:b_rcands offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_r
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (pso_falg) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_rc offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_a offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_falg];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_gma offset:0 atIndex:2];
            [enc setBuffer:b_rc offset:0 atIndex:3];
            [enc setBuffer:b_rcands offset:0 atIndex:4];
            [enc setBuffer:b_ac offset:0 atIndex:5];
            [enc setBuffer:b_acands offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_a
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (pso_fcof) {
            [enc setComputePipelineState:pso_prep];
            [enc setBuffer:b_ac offset:0 atIndex:0];
            [enc setBytes:&max_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind_c offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_fcof];
            [enc setBuffer:b_fp offset:0 atIndex:0];
            [enc setBuffer:b_ac offset:0 atIndex:1];
            [enc setBuffer:b_acands offset:0 atIndex:2];
            [enc setBuffer:b_fc offset:0 atIndex:3];
            [enc setBuffer:b_fcands offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_c
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

// =========================================================================
// Round 20 Strategy 1: Single-Command-Buffer G-First 2-Level U30 Bucket Sieve
//   Encodes: xform (SRAM <=1M G primes ONLY) -> per-slab: zero sb_counts ->
//   fk_xform_bob_scatter_u30_l1 ((1M, 256M..512M] fused xform+FK+L1 scatter) ->
//   fk_bob_redist_l2 (coalesced TG-SRAM L2 redist, 0 global atomics) ->
//   lattice_sieve_rows_bucket (SRAM <=1M + L2 bucket drain -> G-survivors!)
// =========================================================================
void *dsarho_mtl_dispatch_gfirst_bob_u30_async(
    void *ctx_ptr,
    void *pso_xform_ptr,
    void *pso_zero_ptr,
    void *pso_bob_u30_l1_ptr,
    void *pso_bob_u33_l1_ptr,
    void *pso_bob_l2_ptr,
    void *pso_sieve_ptr,
    void *pso_sieve_even_ptr,
    void *buf_params_ptr,
    void *buf_lats_ptr,
    void *buf_sram_fb_ptr,
    void *buf_dummy_alg_fb_ptr,
    void *buf_sram_static_ptr,
    void *buf_dummy_alg_static_ptr,
    void *buf_sram_mapped_ptr,
    void *buf_dummy_alg_mapped_ptr,
    void *buf_u30_fb_ptr,
    void *buf_u33_fb_ptr,
    void *buf_sb_counts_ptr,
    void *buf_sb_data_ptr,
    void *buf_bucket_counts_ptr,
    void *buf_bucket_data_ptr,
    void *buf_thresh_ptr,
    void *buf_cand_count_ptr,
    void *buf_cands_ptr,
    uint32_t num_q,
    uint32_t num_j_blks,
    uint32_t even_j_blks,
    uint32_t n_sram_fb,
    uint32_t n_u30_fb,
    uint32_t n_u33_fb,
    uint32_t bucket_q_slab,
    uint32_t stripe_shift,
    uint32_t num_stripes,
    uint32_t sb_cap,
    uint32_t sieve_tg_size,
    uint32_t batch_max_j,
    uint32_t j_chunk_rows,
    uint32_t rows_per_tg,
    uint32_t even_rows_per_tg,
    void *pso_u30_xform_ptr,
    void *pso_u30_walk_ptr,
    void *buf_u30_roots_ptr,
    uint32_t u30_walk_step,
    void *pso_u30_med_ptr,
    uint32_t n_u30_med,
    void *pso_bob_u30_l1_hi_ptr,
    uint32_t n_u30_u31_split,
    void *pso_u30_tgwin_w4_ptr,
    uint32_t n_u30_tgwin_w4_end,
    void *pso_u30_tgwin_w16_ptr,
    uint32_t n_u30_tgwin_w16_end,
    void *pso_u30_tgwin_w64_ptr,
    uint32_t n_u30_tgwin_w64_end,
    void *pso_u30_med_simd_ptr,
    uint32_t n_u30_med_simd,
    void *pso_u30_tgwin_w128_ptr,
    uint32_t n_u30_tgwin_w128_end
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_xform = (__bridge id<MTLComputePipelineState>)pso_xform_ptr;
        id<MTLComputePipelineState> pso_zero = (__bridge id<MTLComputePipelineState>)pso_zero_ptr;
        id<MTLComputePipelineState> pso_u30_l1 = (__bridge id<MTLComputePipelineState>)pso_bob_u30_l1_ptr;
        id<MTLComputePipelineState> pso_u30_l1_hi = pso_bob_u30_l1_hi_ptr ? (__bridge id<MTLComputePipelineState>)pso_bob_u30_l1_hi_ptr : nil;
        id<MTLComputePipelineState> pso_u30_med = pso_u30_med_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_med_ptr : nil;
        id<MTLComputePipelineState> pso_u30_med_simd = pso_u30_med_simd_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_med_simd_ptr : nil;
        id<MTLComputePipelineState> pso_tgw4 = pso_u30_tgwin_w4_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_tgwin_w4_ptr : nil;
        id<MTLComputePipelineState> pso_tgw16 = pso_u30_tgwin_w16_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_tgwin_w16_ptr : nil;
        id<MTLComputePipelineState> pso_tgw64 = pso_u30_tgwin_w64_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_tgwin_w64_ptr : nil;
        id<MTLComputePipelineState> pso_tgw128 = pso_u30_tgwin_w128_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_tgwin_w128_ptr : nil;
        id<MTLComputePipelineState> pso_u33_l1 = pso_bob_u33_l1_ptr ? (__bridge id<MTLComputePipelineState>)pso_bob_u33_l1_ptr : nil;
        id<MTLComputePipelineState> pso_u30_xform = pso_u30_xform_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_xform_ptr : nil;
        id<MTLComputePipelineState> pso_u30_walk = pso_u30_walk_ptr ? (__bridge id<MTLComputePipelineState>)pso_u30_walk_ptr : nil;
        id<MTLBuffer> b_u30_roots = buf_u30_roots_ptr ? (__bridge id<MTLBuffer>)buf_u30_roots_ptr : nil;
        id<MTLComputePipelineState> pso_bob_l2 = (__bridge id<MTLComputePipelineState>)pso_bob_l2_ptr;
        id<MTLComputePipelineState> pso_sieve = (__bridge id<MTLComputePipelineState>)pso_sieve_ptr;
        id<MTLComputePipelineState> pso_sieve_even = pso_sieve_even_ptr ? (__bridge id<MTLComputePipelineState>)pso_sieve_even_ptr : nil;
        int use_split_u30 = (u30_walk_step > 0u && pso_u30_xform != nil && pso_u30_walk != nil && b_u30_roots != nil);
        int med_rest_is_t128 = ((n_u30_med & 0x80000000u) != 0u);
        uint32_t n_u30_med_clean = n_u30_med & 0x7FFFFFFFu;
        uint32_t n_med_use = (!use_split_u30 && pso_u30_med != nil && n_u30_med_clean > 0u && n_u30_med_clean <= n_u30_fb) ? n_u30_med_clean : 0u;
        int med_simd_is_t128 = ((n_u30_med_simd & 0x80000000u) != 0u);
        uint32_t n_med_simd_clean = n_u30_med_simd & 0x7FFFFFFFu;
        uint32_t n_med_simd_use = (n_med_use > 0u && pso_u30_med_simd != nil && n_med_simd_clean > 0u && n_med_simd_clean <= n_med_use) ? n_med_simd_clean : 0u;
        uint32_t n_med_rest = n_med_use - n_med_simd_use;
        uint32_t cur_off = n_med_use;
        int w4_is_t128 = ((n_u30_tgwin_w4_end & 0x80000000u) != 0u);
        uint32_t w4_end_clean = n_u30_tgwin_w4_end & 0x7FFFFFFFu;
        uint32_t w4_start = cur_off, w4_cnt = 0u;
        if (!use_split_u30 && pso_tgw4 != nil && w4_end_clean > cur_off) {
            uint32_t e = (w4_end_clean < n_u30_fb) ? w4_end_clean : n_u30_fb;
            w4_cnt = e - cur_off;
            cur_off = e;
        }
        uint32_t w16_start = cur_off, w16_cnt = 0u;
        if (!use_split_u30 && pso_tgw16 != nil && n_u30_tgwin_w16_end > cur_off) {
            uint32_t e = (n_u30_tgwin_w16_end < n_u30_fb) ? n_u30_tgwin_w16_end : n_u30_fb;
            w16_cnt = e - cur_off;
            cur_off = e;
        }
        int w64_is_8q = ((n_u30_tgwin_w64_end & 0x80000000u) != 0u);
        uint32_t w64_end_clean = n_u30_tgwin_w64_end & 0x7FFFFFFFu;
        uint32_t w64_start = cur_off, w64_cnt = 0u;
        if (!use_split_u30 && pso_tgw64 != nil && w64_end_clean > cur_off) {
            uint32_t e = (w64_end_clean < n_u30_fb) ? w64_end_clean : n_u30_fb;
            w64_cnt = e - cur_off;
            cur_off = e;
        }
        uint32_t w128_start = cur_off, w128_cnt = 0u;
        if (!use_split_u30 && pso_tgw128 != nil && n_u30_tgwin_w128_end > cur_off) {
            uint32_t e = (n_u30_tgwin_w128_end < n_u30_fb) ? n_u30_tgwin_w128_end : n_u30_fb;
            w128_cnt = e - cur_off;
            cur_off = e;
        }
        uint32_t n_tgwin_tot = w4_cnt + w16_cnt + w64_cnt + w128_cnt;
        uint32_t n_big_start = cur_off;
        uint32_t n_big_use = n_u30_fb - n_big_start;
        uint32_t n_big_lo = n_big_use;
        uint32_t n_big_hi = 0u;
        int u30_big_lo_is_t128 = ((n_u30_u31_split & 0x80000000u) != 0u);
        int u30_big_hi_is_t128 = ((n_u30_u31_split & 0x40000000u) != 0u);
        uint32_t n_u30_u31_split_clean = n_u30_u31_split & 0x3FFFFFFFu;
        if (pso_u30_l1_hi != nil && n_u30_u31_split_clean > n_big_start && n_u30_u31_split_clean < n_u30_fb) {
            n_big_lo = n_u30_u31_split_clean - n_big_start;
            n_big_hi = n_u30_fb - n_u30_u31_split_clean;
        }

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;
        id<MTLBuffer> b_sram_fb = (__bridge id<MTLBuffer>)buf_sram_fb_ptr;
        id<MTLBuffer> b_alg_fb = (__bridge id<MTLBuffer>)buf_dummy_alg_fb_ptr;
        id<MTLBuffer> b_sram_st = (__bridge id<MTLBuffer>)buf_sram_static_ptr;
        id<MTLBuffer> b_alg_st = (__bridge id<MTLBuffer>)buf_dummy_alg_static_ptr;
        id<MTLBuffer> b_sram_map = (__bridge id<MTLBuffer>)buf_sram_mapped_ptr;
        id<MTLBuffer> b_alg_map = (__bridge id<MTLBuffer>)buf_dummy_alg_mapped_ptr;
        id<MTLBuffer> b_u30_fb = (__bridge id<MTLBuffer>)buf_u30_fb_ptr;
        id<MTLBuffer> b_u33_fb = buf_u33_fb_ptr ? (__bridge id<MTLBuffer>)buf_u33_fb_ptr : nil;
        id<MTLBuffer> b_sbcnt = (__bridge id<MTLBuffer>)buf_sb_counts_ptr;
        id<MTLBuffer> b_sbdat = (__bridge id<MTLBuffer>)buf_sb_data_ptr;
        id<MTLBuffer> b_bcnt = (__bridge id<MTLBuffer>)buf_bucket_counts_ptr;
        id<MTLBuffer> b_bdat = (__bridge id<MTLBuffer>)buf_bucket_data_ptr;
        id<MTLBuffer> b_thresh = (__bridge id<MTLBuffer>)buf_thresh_ptr;
        id<MTLBuffer> b_cc = (__bridge id<MTLBuffer>)buf_cand_count_ptr;
        id<MTLBuffer> b_cands = (__bridge id<MTLBuffer>)buf_cands_ptr;

        uint32_t real_shift = stripe_shift & 0xFFu;
        uint32_t band_shift = (stripe_shift >> 8u) & 0xFFu;
        uint32_t bob_k_split = (stripe_shift >> 20u) & 0x1Fu;
        NSUInteger bob_l2_tg = ((stripe_shift >> 16u) & 2u) ? 1024 : (((stripe_shift >> 16u) & 1u) ? 512 : 256);
        if (band_shift == 0u || band_shift > real_shift) band_shift = real_shift;
        uint32_t n_bands = 1u << (real_shift - band_shift);
        // Round 175-A: Packed `sb_cshift_u30 = 0` (`14 KB` vs `448 KB`, 100% L1/L2 hot in Apple7 L2 atomic pipeline!):
        // Unclipped real-density ABABAB shootout: `u30_med` 1.72x-1.78x FASTER & `u30_big` 1.05x FASTER (100% bit-exact!).
        uint32_t sb_cshift_u30 = 0u;
        {
            const char *ev_sh = getenv("DSARHO_R79_SBCNT_SHIFT");
            if (ev_sh && ev_sh[0] != '\0') {
                int v = atoi(ev_sh);
                if (v < 0) v = 0;
                if (v > 5) v = 5;
                sb_cshift_u30 = (uint32_t)v;
            }
        }
        uint32_t no_stag_flag = 0u;
        {
            const char *ev_st = getenv("DSARHO_R79_NO_STAGGER");
            if (ev_st && ev_st[0] == '1') no_stag_flag = 0x10000000u;
        }
        // Round 94/95 Track A1/A2: Default bijective TG-interleaving `ILEAVE = 64` (`-3.2%..-15.1%` on Barrett,
        // `-21.5%` on small-j Mont-2TG!), overridable via `DSARHO_R94_U30_ILEAVE` (`0`, `32`, `64`, `128`).
        uint32_t ileave_flags = 0x20000000u;
        {
            const char *ev_il = getenv("DSARHO_R94_U30_ILEAVE");
            if (ev_il && ev_il[0] != '\0') {
                int v = atoi(ev_il);
                if (v == 0) ileave_flags = 0u;
                else if (v == 64) ileave_flags = 0x20000000u;
                else if (v == 128) ileave_flags = 0x80000000u;
                else if (v == 32) ileave_flags = 0xA0000000u;
            }
        }
        // Round 102 Track A2: Cache-Line Block-Interleaved `sb_data` (`DSARHO_R102_SB_BLK_SHIFT` in {0, 5..10})!
        // Collapses active `u30_l1` GPU L2-TLB working set from `3,072` 16KB pages -> `768` pages (4 buckets/page,
        // 100% TLB hit + `bob_l2` within ~4% of flat!), slashing `u30_l1` `-31.6%` (`-34.5%` 2P -> `6.34 Gpts/s`!).
        uint32_t sb_blk_shift = 10u; // 1024 u32s = 4KB blocks (strictly fastest across 2P, 3P, & 32-tile stream!)
        {
            const char *ev_blk = getenv("DSARHO_R102_SB_BLK_SHIFT");
            if (ev_blk && ev_blk[0] != '\0') {
                int v = atoi(ev_blk);
                if (v <= 0) sb_blk_shift = 0u;
                else if (v < 5) sb_blk_shift = 5u;
                else if (v > 10) sb_blk_shift = 10u;
                else sb_blk_shift = (uint32_t)v;
            }
            if (sb_blk_shift != 0u && (sb_cap & ((1u << sb_blk_shift) - 1u)) != 0u) {
                sb_blk_shift = 0u;
            }
        }
        uint32_t packed_stripe_shift = real_shift | (sb_blk_shift << 8u);
        static int r38_prof_u30 = -1;
        if (r38_prof_u30 < 0) {
            const char *ev = getenv("DSARHO_R38_SIEVE_PROF");
            r38_prof_u30 = (ev && ev[0] == '1') ? 1 : 0;
        }
        if (r38_prof_u30 == 1) {
            double ms_xform = 0.0, ms_u30_l1 = 0.0, ms_u30_med = 0.0, ms_u30_tgw = 0.0, ms_u30_big = 0.0, ms_u30_xf = 0.0, ms_u30_wk = 0.0, ms_bob_l2 = 0.0, ms_sieve_odd = 0.0, ms_sieve_even = 0.0;
            id<MTLCommandBuffer> cb_last = nil;
            if (n_sram_fb > 0u) {
                id<MTLCommandBuffer> cb0 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoder];
                [e0 setComputePipelineState:pso_xform];
                [e0 setBuffer:b_params offset:0 atIndex:0];
                [e0 setBuffer:b_lats offset:0 atIndex:1];
                [e0 setBuffer:b_sram_fb offset:0 atIndex:2];
                [e0 setBuffer:b_alg_fb offset:0 atIndex:3];
                [e0 setBuffer:b_sram_map offset:0 atIndex:4];
                [e0 setBuffer:b_alg_map offset:0 atIndex:5];
                [e0 dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_sram_fb + 255u) / 256u), (NSUInteger)((num_q + 7u) / 8u), 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];
                ms_xform += (cb0.GPUEndTime - cb0.GPUStartTime) * 1000.0;
                cb_last = cb0;
            }
            NSUInteger stg = ((sieve_tg_size & 0xFFFFu) >= 512u) ? 512 : 256;
            uint32_t ev_tg_raw = sieve_tg_size >> 16u;
            NSUInteger stg_even = (ev_tg_raw == 0u) ? stg : ((ev_tg_raw >= 512u) ? 512 : 256);
            int use_even_pack = (pso_sieve_even != nil && even_j_blks > 0u);
            uint32_t slab = (bucket_q_slab > 0u) ? bucket_q_slab : num_q;
            NSUInteger u30_tx = (NSUInteger)((n_u30_fb + 255u) / 256u);
            for (uint32_t q_off = 0u; q_off < num_q; q_off += slab) {
                uint32_t q_cnt = (q_off + slab <= num_q) ? slab : (num_q - q_off);
                uint32_t n_sbcnt = (q_cnt * num_stripes) << sb_cshift_u30;
                BobParamsHost bob;
                bob.q_off_flags = (q_off & 0x00FFFFFFu) | (sb_cshift_u30 << 24u) | no_stag_flag | ileave_flags | (use_even_pack ? 0x40000000u : 0u);
                bob.stripe_shift = packed_stripe_shift;
                bob.stripe_mask = (1u << real_shift) - 1u;
                bob.num_stripes = num_stripes;
                bob.sb_cap = sb_cap;
                bob._pad0 = q_cnt;
                bob._pad1 = n_u30_fb;
                bob._pad2 = 0u;
                {
                    id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                    if (n_sbcnt > 0u) {
                        [e1 setComputePipelineState:pso_zero];
                        [e1 setBuffer:b_sbcnt offset:0 atIndex:0];
                        [e1 setBytes:&n_sbcnt length:sizeof(uint32_t) atIndex:1];
                        [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_sbcnt + 255u) / 256u), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (n_u30_fb > 0u && !use_split_u30) {
                        if (n_med_use > 0u) {
                            static int med_wave_env = -1;
                            if (med_wave_env < 0) {
                                const char *ew = getenv("DSARHO_R111_MED_WAVE");
                                int v = (ew && ew[0]) ? atoi(ew) : 8;
                                if (v != 1 && v != 2 && v != 4 && v != 8) v = 8;
                                med_wave_env = v;
                            }
                            uint32_t med_wave = (uint32_t)med_wave_env;
                            if (n_med_simd_use > 0u) {
                                BobParamsHost bob_ms = bob;
                                bob_ms._pad1 = n_med_simd_use;
                                [e1 setComputePipelineState:pso_u30_med_simd];
                                [e1 setBuffer:b_params offset:0 atIndex:0];
                                [e1 setBuffer:b_lats offset:0 atIndex:1];
                                [e1 setBuffer:b_u30_fb offset:0 atIndex:2];
                                [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                                [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                                uint32_t ms_tg = med_simd_is_t128 ? 128u : 256u;
                                NSUInteger ms_tx = (NSUInteger)((n_med_simd_use + ms_tg - 1u) / ms_tg);
                                for (uint32_t k0 = 0u; k0 < q_cnt; k0 += med_wave) {
                                    uint32_t kc = (k0 + med_wave <= q_cnt) ? med_wave : (q_cnt - k0);
                                    bob_ms._pad2 = k0;
                                    [e1 setBytes:&bob_ms length:sizeof(BobParamsHost) atIndex:5];
                                    [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, ms_tx, 1)
                                       threadsPerThreadgroup:MTLSizeMake((NSUInteger)ms_tg, 1, 1)];
                                }
                            }
                            if (n_med_rest > 0u) {
                                BobParamsHost bob_m = bob;
                                bob_m._pad1 = n_med_rest;
                                [e1 setComputePipelineState:pso_u30_med];
                                [e1 setBuffer:b_params offset:0 atIndex:0];
                                [e1 setBuffer:b_lats offset:0 atIndex:1];
                                [e1 setBuffer:b_u30_fb offset:(NSUInteger)n_med_simd_use * 8u atIndex:2];
                                [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                                [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                                uint32_t mr_tg = med_rest_is_t128 ? 128u : 256u;
                                NSUInteger med_tx = (NSUInteger)((n_med_rest + mr_tg - 1u) / mr_tg);
                                for (uint32_t k0 = 0u; k0 < q_cnt; k0 += med_wave) {
                                    uint32_t kc = (k0 + med_wave <= q_cnt) ? med_wave : (q_cnt - k0);
                                    bob_m._pad2 = k0;
                                    [e1 setBytes:&bob_m length:sizeof(BobParamsHost) atIndex:5];
                                    [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, med_tx, 1)
                                       threadsPerThreadgroup:MTLSizeMake((NSUInteger)mr_tg, 1, 1)];
                                }
                            }
                            [e1 endEncoding];
                            [cb1 commit];
                            [cb1 waitUntilCompleted];
                            double dtm = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
                            ms_u30_med += dtm;
                            ms_u30_l1 += dtm;
                            cb_last = cb1;
                            cb1 = [ctx.queue commandBuffer];
                            e1 = [cb1 computeCommandEncoder];
                        }
                        if (n_tgwin_tot > 0u) {
                            uint32_t tw_starts[4] = { w4_start, w16_start, w64_start, w128_start };
                            uint32_t tw_cnts[4] = { w4_cnt, w16_cnt, w64_cnt, w128_cnt };
                            id<MTLComputePipelineState> tw_psos[4] = { pso_tgw4, pso_tgw16, pso_tgw64, pso_tgw128 };
                            for (int bi = 0; bi < 4; bi++) {
                                if (tw_cnts[bi] == 0u) continue;
                                BobParamsHost bob_t = bob;
                                bob_t._pad1 = tw_cnts[bi];
                                [e1 setComputePipelineState:tw_psos[bi]];
                                [e1 setBuffer:b_params offset:0 atIndex:0];
                                [e1 setBuffer:b_lats offset:0 atIndex:1];
                                [e1 setBuffer:b_u30_fb offset:(NSUInteger)tw_starts[bi] * 8u atIndex:2];
                                [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                                [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                                uint32_t tw_tg = (bi == 0 && w4_is_t128) ? 128u : 256u;
                                NSUInteger tw_tx = (NSUInteger)((tw_cnts[bi] + tw_tg - 1u) / tw_tg);
                                if ((bi == 2 && w64_is_8q) || bi == 3) {
                                    bob_t._pad2 = 0u;
                                    [e1 setBytes:&bob_t length:sizeof(BobParamsHost) atIndex:5];
                                    [e1 dispatchThreadgroups:MTLSizeMake(tw_tx, 1, 1)
                                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    for (uint32_t k0 = 0u; k0 < q_cnt; k0 += 8u) {
                                        uint32_t kc = (k0 + 8u <= q_cnt) ? 8u : (q_cnt - k0);
                                        bob_t._pad2 = k0;
                                        [e1 setBytes:&bob_t length:sizeof(BobParamsHost) atIndex:5];
                                        [e1 dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, tw_tx, 1)
                                           threadsPerThreadgroup:MTLSizeMake((NSUInteger)tw_tg, 1, 1)];
                                    }
                                }
                            }
                            [e1 endEncoding];
                            [cb1 commit];
                            [cb1 waitUntilCompleted];
                            double dtwg = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
                            ms_u30_tgw += dtwg;
                            ms_u30_l1 += dtwg;
                            cb_last = cb1;
                            cb1 = [ctx.queue commandBuffer];
                            e1 = [cb1 computeCommandEncoder];
                        }
                        if (n_big_lo > 0u) {
                            BobParamsHost bob_b = bob;
                            bob_b._pad1 = n_big_lo;
                            NSUInteger big_lo_tg = u30_big_lo_is_t128 ? 128 : 256;
                            NSUInteger big_lo_tx = u30_big_lo_is_t128
                                ? (NSUInteger)((n_big_lo + 127u) / 128u)
                                : (NSUInteger)((n_big_lo + 255u) / 256u);
                            [e1 setComputePipelineState:pso_u30_l1];
                            [e1 setBuffer:b_params offset:0 atIndex:0];
                            [e1 setBuffer:b_lats offset:0 atIndex:1];
                            [e1 setBuffer:b_u30_fb offset:(NSUInteger)n_big_start * 8u atIndex:2];
                            [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                            [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                            [e1 setBytes:&bob_b length:sizeof(BobParamsHost) atIndex:5];
                            [e1 dispatchThreadgroups:MTLSizeMake(big_lo_tx, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(big_lo_tg, 1, 1)];
                        }
                        if (n_big_hi > 0u) {
                            BobParamsHost bob_h = bob;
                            bob_h._pad1 = n_big_hi;
                            NSUInteger big_hi_tg = u30_big_hi_is_t128 ? 128 : 256;
                            NSUInteger big_hi_tx = u30_big_hi_is_t128
                                ? (NSUInteger)((n_big_hi + 127u) / 128u)
                                : (NSUInteger)((n_big_hi + 255u) / 256u);
                            [e1 setComputePipelineState:pso_u30_l1_hi];
                            [e1 setBuffer:b_params offset:0 atIndex:0];
                            [e1 setBuffer:b_lats offset:0 atIndex:1];
                            [e1 setBuffer:b_u30_fb offset:(NSUInteger)n_u30_u31_split_clean * 8u atIndex:2];
                            [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                            [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                            [e1 setBytes:&bob_h length:sizeof(BobParamsHost) atIndex:5];
                            [e1 dispatchThreadgroups:MTLSizeMake(big_hi_tx, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(big_hi_tg, 1, 1)];
                        }
                    }
                    if (n_u30_fb > 0u && use_split_u30) {
                        [e1 setComputePipelineState:pso_u30_xform];
                        [e1 setBuffer:b_params offset:0 atIndex:0];
                        [e1 setBuffer:b_lats offset:0 atIndex:1];
                        [e1 setBuffer:b_u30_fb offset:0 atIndex:2];
                        [e1 setBuffer:b_u30_roots offset:0 atIndex:3];
                        [e1 setBytes:&bob length:sizeof(BobParamsHost) atIndex:4];
                        [e1 dispatchThreadgroups:MTLSizeMake(u30_tx, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (n_u33_fb > 0u && pso_u33_l1 != nil && b_u33_fb != nil) {
                        BobParamsHost bob33 = bob;
                        bob33._pad1 = n_u33_fb;
                        NSUInteger u33_tx = (NSUInteger)((n_u33_fb + 255u) / 256u);
                        [e1 setComputePipelineState:pso_u33_l1];
                        [e1 setBuffer:b_params offset:0 atIndex:0];
                        [e1 setBuffer:b_lats offset:0 atIndex:1];
                        [e1 setBuffer:b_u33_fb offset:0 atIndex:2];
                        [e1 setBuffer:b_sbcnt offset:0 atIndex:3];
                        [e1 setBuffer:b_sbdat offset:0 atIndex:4];
                        [e1 setBytes:&bob33 length:sizeof(BobParamsHost) atIndex:5];
                        [e1 dispatchThreadgroups:MTLSizeMake(u33_tx, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [e1 endEncoding];
                    [cb1 commit];
                    [cb1 waitUntilCompleted];
                    double dt1 = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
                    ms_u30_l1 += dt1;
                    if (n_med_use > 0u || n_tgwin_tot > 0u) ms_u30_big += dt1;
                    if (use_split_u30) ms_u30_xf += dt1;
                    cb_last = cb1;
                    if (n_u30_fb > 0u && use_split_u30) {
                        id<MTLCommandBuffer> cb1w = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> e1w = [cb1w computeCommandEncoder];
                        [e1w setComputePipelineState:pso_u30_walk];
                        [e1w setBuffer:b_params offset:0 atIndex:0];
                        [e1w setBuffer:b_lats offset:0 atIndex:1];
                        [e1w setBuffer:b_u30_fb offset:0 atIndex:2];
                        [e1w setBuffer:b_u30_roots offset:0 atIndex:3];
                        [e1w setBuffer:b_sbcnt offset:0 atIndex:4];
                        [e1w setBuffer:b_sbdat offset:0 atIndex:5];
                        for (uint32_t k0 = 0u; k0 < q_cnt; k0 += u30_walk_step) {
                            uint32_t kc = (k0 + u30_walk_step <= q_cnt) ? u30_walk_step : (q_cnt - k0);
                            BobParamsHost bob_w = bob;
                            bob_w._pad0 = k0 | (kc << 16u);
                            bob_w._pad2 = q_cnt;
                            [e1w setBytes:&bob_w length:sizeof(BobParamsHost) atIndex:6];
                            [e1w dispatchThreadgroups:MTLSizeMake(u30_tx, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [e1w endEncoding];
                        [cb1w commit];
                        [cb1w waitUntilCompleted];
                        double dtw = (cb1w.GPUEndTime - cb1w.GPUStartTime) * 1000.0;
                        ms_u30_l1 += dtw;
                        ms_u30_wk += dtw;
                        cb_last = cb1w;
                    }
                }
                uint32_t stripe_rows = 1u << real_shift;
                uint32_t chunk_stripes = (j_chunk_rows > 0u && j_chunk_rows < batch_max_j)
                    ? ((j_chunk_rows + stripe_rows - 1u) / stripe_rows)
                    : num_stripes;
                if (chunk_stripes == 0u) chunk_stripes = num_stripes;
                for (uint32_t s_base = 0u; s_base < num_stripes; s_base += chunk_stripes) {
                    uint32_t s_cnt = (s_base + chunk_stripes <= num_stripes) ? chunk_stripes : (num_stripes - s_base);
                    uint32_t j_base = s_base << real_shift;
                    if (j_base >= batch_max_j) break;
                    uint32_t j_cnt_rows = s_cnt << real_shift;
                    if (j_base + j_cnt_rows > batch_max_j) j_cnt_rows = batch_max_j - j_base;
                    uint32_t c_odd_blks = num_j_blks;
                    uint32_t c_ev_blks = even_j_blks;
                    if (chunk_stripes < num_stripes) {
                        if (use_even_pack) {
                            uint32_t n_odd_c = (j_cnt_rows + 1u) >> 1u;
                            uint32_t n_ev_c = j_cnt_rows >> 1u;
                            c_odd_blks = (n_odd_c + rows_per_tg - 1u) / rows_per_tg;
                            c_ev_blks = (n_ev_c + even_rows_per_tg - 1u) / even_rows_per_tg;
                        } else {
                            c_odd_blks = (j_cnt_rows + rows_per_tg - 1u) / rows_per_tg;
                            c_ev_blks = 0u;
                        }
                    }
                    BobParamsHost bob_c = bob;
                    bob_c._pad1 = (bob_k_split >= 2u && n_bands == 1u) ? bob_k_split : ((n_bands > 1u) ? band_shift : 0u);
                    bob_c._pad2 = s_base;
                    {
                        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                        if (bob_k_split >= 2u && n_bands == 1u) {
                            uint32_t n_bcnt_z = (uint32_t)([b_bcnt length] >> 2u);
                            [e2 setComputePipelineState:pso_zero];
                            [e2 setBuffer:b_bcnt offset:0 atIndex:0];
                            [e2 setBytes:&n_bcnt_z length:sizeof(uint32_t) atIndex:1];
                            [e2 dispatchThreads:MTLSizeMake((NSUInteger)((n_bcnt_z + 255u) & ~255u), 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [e2 setComputePipelineState:pso_bob_l2];
                        [e2 setBuffer:b_params offset:0 atIndex:0];
                        [e2 setBytes:&bob_c length:sizeof(BobParamsHost) atIndex:1];
                        [e2 setBuffer:b_sbcnt offset:0 atIndex:2];
                        [e2 setBuffer:b_sbdat offset:0 atIndex:3];
                        [e2 setBuffer:b_bcnt offset:0 atIndex:4];
                        [e2 setBuffer:b_bdat offset:0 atIndex:5];
                        if (bob_k_split >= 2u && n_bands == 1u) {
                            [e2 dispatchThreadgroups:MTLSizeMake((NSUInteger)bob_k_split, (NSUInteger)s_cnt, (NSUInteger)q_cnt)
                               threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        } else {
                            [e2 dispatchThreadgroups:MTLSizeMake((NSUInteger)(s_cnt * n_bands), (NSUInteger)q_cnt, 1)
                               threadsPerThreadgroup:MTLSizeMake(bob_l2_tg, 1, 1)];
                        }
                        [e2 endEncoding];
                        [cb2 commit];
                        [cb2 waitUntilCompleted];
                        ms_bob_l2 += (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
                        cb_last = cb2;
                    }
                    uint32_t q_off_sieve = (q_off & 0x7FFFu) | (((j_base >> 4u) & 0x7FFFu) << 15u) | 0x80000000u;
                    if (c_odd_blks > 0u) {
                        id<MTLCommandBuffer> cb3 = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> e3 = [cb3 computeCommandEncoder];
                        [e3 setComputePipelineState:pso_sieve];
                        [e3 setBuffer:b_params offset:0 atIndex:0];
                        [e3 setBuffer:b_sram_map offset:0 atIndex:1];
                        [e3 setBuffer:b_alg_map offset:0 atIndex:2];
                        [e3 setBuffer:b_thresh offset:0 atIndex:3];
                        [e3 setBuffer:b_cc offset:0 atIndex:4];
                        [e3 setBuffer:b_cands offset:0 atIndex:5];
                        [e3 setBuffer:b_bcnt offset:0 atIndex:6];
                        [e3 setBuffer:b_bdat offset:0 atIndex:7];
                        [e3 setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                        [e3 setBuffer:b_sram_st offset:0 atIndex:9];
                        [e3 setBuffer:b_alg_st offset:0 atIndex:10];
                        [e3 dispatchThreadgroups:MTLSizeMake((NSUInteger)c_odd_blks, (NSUInteger)q_cnt, 1)
                           threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                        [e3 endEncoding];
                        [cb3 commit];
                        [cb3 waitUntilCompleted];
                        ms_sieve_odd += (cb3.GPUEndTime - cb3.GPUStartTime) * 1000.0;
                        cb_last = cb3;
                    }
                    if (use_even_pack && c_ev_blks > 0u) {
                        id<MTLCommandBuffer> cb4 = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                        [e4 setComputePipelineState:pso_sieve_even];
                        [e4 setBuffer:b_params offset:0 atIndex:0];
                        [e4 setBuffer:b_sram_map offset:0 atIndex:1];
                        [e4 setBuffer:b_alg_map offset:0 atIndex:2];
                        [e4 setBuffer:b_thresh offset:0 atIndex:3];
                        [e4 setBuffer:b_cc offset:0 atIndex:4];
                        [e4 setBuffer:b_cands offset:0 atIndex:5];
                        [e4 setBuffer:b_bcnt offset:0 atIndex:6];
                        [e4 setBuffer:b_bdat offset:0 atIndex:7];
                        [e4 setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                        [e4 setBuffer:b_sram_st offset:0 atIndex:9];
                        [e4 setBuffer:b_alg_st offset:0 atIndex:10];
                        [e4 dispatchThreadgroups:MTLSizeMake((NSUInteger)c_ev_blks, (NSUInteger)q_cnt, 1)
                           threadsPerThreadgroup:MTLSizeMake(stg_even, 1, 1)];
                        [e4 endEncoding];
                        [cb4 commit];
                        [cb4 waitUntilCompleted];
                        ms_sieve_even += (cb4.GPUEndTime - cb4.GPUStartTime) * 1000.0;
                        cb_last = cb4;
                    }
                }
            }
            double tot_ms = ms_xform + ms_u30_l1 + ms_bob_l2 + ms_sieve_odd + ms_sieve_even;
            if (use_split_u30) {
                fprintf(stderr,
                    "  [R38 GPU SIEVE PROF] q=%u slab=%u u30=%u wstep=%u | xform=%.2fms u30_l1=%.2fms(xf=%.2f+wk=%.2f) bob_l2=%.2fms sieve_odd=%.2fms sieve_even=%.2fms | gpu_tot=%.2fms\n",
                    num_q, slab, n_u30_fb, u30_walk_step, ms_xform, ms_u30_l1, ms_u30_xf, ms_u30_wk, ms_bob_l2, ms_sieve_odd, ms_sieve_even, tot_ms);
            } else if (n_tgwin_tot > 0u) {
                fprintf(stderr,
                    "  [R38 GPU SIEVE PROF] q=%u slab=%u u30=%u(med=%u,tgw=%u) | xform=%.2fms u30_l1=%.2fms(med=%.2f+tgw=%.2f+big=%.2f) bob_l2=%.2fms sieve_odd=%.2fms sieve_even=%.2fms | gpu_tot=%.2fms\n",
                    num_q, slab, n_u30_fb, n_med_use, n_tgwin_tot, ms_xform, ms_u30_l1, ms_u30_med, ms_u30_tgw, ms_u30_big, ms_bob_l2, ms_sieve_odd, ms_sieve_even, tot_ms);
            } else if (n_med_use > 0u) {
                fprintf(stderr,
                    "  [R38 GPU SIEVE PROF] q=%u slab=%u u30=%u(med=%u) | xform=%.2fms u30_l1=%.2fms(med=%.2f+big=%.2f) bob_l2=%.2fms sieve_odd=%.2fms sieve_even=%.2fms | gpu_tot=%.2fms\n",
                    num_q, slab, n_u30_fb, n_med_use, ms_xform, ms_u30_l1, ms_u30_med, ms_u30_big, ms_bob_l2, ms_sieve_odd, ms_sieve_even, tot_ms);
            } else {
                fprintf(stderr,
                    "  [R38 GPU SIEVE PROF] q=%u slab=%u u30=%u | xform=%.2fms u30_l1=%.2fms bob_l2=%.2fms sieve_odd=%.2fms sieve_even=%.2fms | gpu_tot=%.2fms\n",
                    num_q, slab, n_u30_fb, ms_xform, ms_u30_l1, ms_bob_l2, ms_sieve_odd, ms_sieve_even, tot_ms);
            }
            return (__bridge_retained void *)cb_last;
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Transform ONLY SRAM-tier G primes (<= 1M) via 2D 8x batch-inversion
        if (n_sram_fb > 0u) {
            [enc setComputePipelineState:pso_xform];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_sram_fb offset:0 atIndex:2];
            [enc setBuffer:b_alg_fb offset:0 atIndex:3];
            [enc setBuffer:b_sram_map offset:0 atIndex:4];
            [enc setBuffer:b_alg_map offset:0 atIndex:5];
            NSUInteger xform_tx = (NSUInteger)((n_sram_fb + 255u) / 256u);
            NSUInteger xform_ty = (NSUInteger)((num_q + 7u) / 8u);
            [enc dispatchThreadgroups:MTLSizeMake(xform_tx, xform_ty, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Per-slab U30 2-Level BoB scatter + SRAM sieve + bucket drain
        NSUInteger stg = ((sieve_tg_size & 0xFFFFu) >= 512u) ? 512 : 256;
        uint32_t ev_tg_raw = sieve_tg_size >> 16u;
        NSUInteger stg_even = (ev_tg_raw == 0u) ? stg : ((ev_tg_raw >= 512u) ? 512 : 256);
        int use_even_pack = (pso_sieve_even != nil && even_j_blks > 0u);
        uint32_t slab = (bucket_q_slab > 0u) ? bucket_q_slab : num_q;
        NSUInteger u30_tx = (NSUInteger)((n_u30_fb + 255u) / 256u);

        for (uint32_t q_off = 0u; q_off < num_q; q_off += slab) {
            uint32_t q_cnt = (q_off + slab <= num_q) ? slab : (num_q - q_off);
            uint32_t n_sbcnt = (q_cnt * num_stripes) << sb_cshift_u30;
            if (n_sbcnt > 0u) {
                [enc setComputePipelineState:pso_zero];
                [enc setBuffer:b_sbcnt offset:0 atIndex:0];
                [enc setBytes:&n_sbcnt length:sizeof(uint32_t) atIndex:1];
                NSUInteger z_tg = (NSUInteger)((n_sbcnt + 255u) / 256u);
                [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            BobParamsHost bob;
            bob.q_off_flags = (q_off & 0x00FFFFFFu) | (sb_cshift_u30 << 24u) | no_stag_flag | ileave_flags | (use_even_pack ? 0x40000000u : 0u);
            bob.stripe_shift = packed_stripe_shift;
            bob.stripe_mask = (1u << real_shift) - 1u;
            bob.num_stripes = num_stripes;
            bob.sb_cap = sb_cap;
            bob._pad0 = q_cnt;
            bob._pad1 = n_u30_fb;
            bob._pad2 = 0u;

            if (n_u30_fb > 0u) {
                if (use_split_u30) {
                    [enc setComputePipelineState:pso_u30_xform];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_lats offset:0 atIndex:1];
                    [enc setBuffer:b_u30_fb offset:0 atIndex:2];
                    [enc setBuffer:b_u30_roots offset:0 atIndex:3];
                    [enc setBytes:&bob length:sizeof(BobParamsHost) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(u30_tx, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_u30_walk];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_lats offset:0 atIndex:1];
                    [enc setBuffer:b_u30_fb offset:0 atIndex:2];
                    [enc setBuffer:b_u30_roots offset:0 atIndex:3];
                    [enc setBuffer:b_sbcnt offset:0 atIndex:4];
                    [enc setBuffer:b_sbdat offset:0 atIndex:5];
                    for (uint32_t k0 = 0u; k0 < q_cnt; k0 += u30_walk_step) {
                        uint32_t kc = (k0 + u30_walk_step <= q_cnt) ? u30_walk_step : (q_cnt - k0);
                        BobParamsHost bob_w = bob;
                        bob_w._pad0 = k0 | (kc << 16u);
                        bob_w._pad2 = q_cnt;
                        [enc setBytes:&bob_w length:sizeof(BobParamsHost) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(u30_tx, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    if (n_med_use > 0u) {
                        static int med_wave_env_p = -1;
                        if (med_wave_env_p < 0) {
                            const char *ew = getenv("DSARHO_R111_MED_WAVE");
                            int v = (ew && ew[0]) ? atoi(ew) : 8;
                            if (v != 1 && v != 2 && v != 4 && v != 8) v = 8;
                            med_wave_env_p = v;
                        }
                        uint32_t med_wave = (uint32_t)med_wave_env_p;
                        if (n_med_simd_use > 0u) {
                            BobParamsHost bob_ms = bob;
                            bob_ms._pad1 = n_med_simd_use;
                            [enc setComputePipelineState:pso_u30_med_simd];
                            [enc setBuffer:b_params offset:0 atIndex:0];
                            [enc setBuffer:b_lats offset:0 atIndex:1];
                            [enc setBuffer:b_u30_fb offset:0 atIndex:2];
                            [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                            [enc setBuffer:b_sbdat offset:0 atIndex:4];
                            uint32_t ms_tg = med_simd_is_t128 ? 128u : 256u;
                            NSUInteger ms_tx = (NSUInteger)((n_med_simd_use + ms_tg - 1u) / ms_tg);
                            for (uint32_t k0 = 0u; k0 < q_cnt; k0 += med_wave) {
                                uint32_t kc = (k0 + med_wave <= q_cnt) ? med_wave : (q_cnt - k0);
                                bob_ms._pad2 = k0;
                                [enc setBytes:&bob_ms length:sizeof(BobParamsHost) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, ms_tx, 1)
                                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)ms_tg, 1, 1)];
                            }
                        }
                        if (n_med_rest > 0u) {
                            BobParamsHost bob_m = bob;
                            bob_m._pad1 = n_med_rest;
                            [enc setComputePipelineState:pso_u30_med];
                            [enc setBuffer:b_params offset:0 atIndex:0];
                            [enc setBuffer:b_lats offset:0 atIndex:1];
                            [enc setBuffer:b_u30_fb offset:(NSUInteger)n_med_simd_use * 8u atIndex:2];
                            [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                            [enc setBuffer:b_sbdat offset:0 atIndex:4];
                            uint32_t mr_tg = med_rest_is_t128 ? 128u : 256u;
                            NSUInteger med_tx = (NSUInteger)((n_med_rest + mr_tg - 1u) / mr_tg);
                            for (uint32_t k0 = 0u; k0 < q_cnt; k0 += med_wave) {
                                uint32_t kc = (k0 + med_wave <= q_cnt) ? med_wave : (q_cnt - k0);
                                bob_m._pad2 = k0;
                                [enc setBytes:&bob_m length:sizeof(BobParamsHost) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, med_tx, 1)
                                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)mr_tg, 1, 1)];
                            }
                        }
                    }
                    if (n_tgwin_tot > 0u) {
                        uint32_t tw_starts[4] = { w4_start, w16_start, w64_start, w128_start };
                        uint32_t tw_cnts[4] = { w4_cnt, w16_cnt, w64_cnt, w128_cnt };
                        id<MTLComputePipelineState> tw_psos[4] = { pso_tgw4, pso_tgw16, pso_tgw64, pso_tgw128 };
                        for (int bi = 0; bi < 4; bi++) {
                            if (tw_cnts[bi] == 0u) continue;
                            BobParamsHost bob_t = bob;
                            bob_t._pad1 = tw_cnts[bi];
                            [enc setComputePipelineState:tw_psos[bi]];
                            [enc setBuffer:b_params offset:0 atIndex:0];
                            [enc setBuffer:b_lats offset:0 atIndex:1];
                            [enc setBuffer:b_u30_fb offset:(NSUInteger)tw_starts[bi] * 8u atIndex:2];
                            [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                            [enc setBuffer:b_sbdat offset:0 atIndex:4];
                            uint32_t tw_tg = (bi == 0 && w4_is_t128) ? 128u : 256u;
                            NSUInteger tw_tx = (NSUInteger)((tw_cnts[bi] + tw_tg - 1u) / tw_tg);
                            if ((bi == 2 && w64_is_8q) || bi == 3) {
                                bob_t._pad2 = 0u;
                                [enc setBytes:&bob_t length:sizeof(BobParamsHost) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(tw_tx, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            } else {
                                for (uint32_t k0 = 0u; k0 < q_cnt; k0 += 8u) {
                                    uint32_t kc = (k0 + 8u <= q_cnt) ? 8u : (q_cnt - k0);
                                    bob_t._pad2 = k0;
                                    [enc setBytes:&bob_t length:sizeof(BobParamsHost) atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)kc, tw_tx, 1)
                                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tw_tg, 1, 1)];
                                }
                            }
                        }
                    }
                    if (n_big_lo > 0u) {
                        BobParamsHost bob_b = bob;
                        bob_b._pad1 = n_big_lo;
                        NSUInteger big_lo_tg = u30_big_lo_is_t128 ? 128 : 256;
                        NSUInteger big_lo_tx = u30_big_lo_is_t128
                            ? (NSUInteger)((n_big_lo + 127u) / 128u)
                            : (NSUInteger)((n_big_lo + 255u) / 256u);
                        [enc setComputePipelineState:pso_u30_l1];
                        [enc setBuffer:b_params offset:0 atIndex:0];
                        [enc setBuffer:b_lats offset:0 atIndex:1];
                        [enc setBuffer:b_u30_fb offset:(NSUInteger)n_big_start * 8u atIndex:2];
                        [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                        [enc setBuffer:b_sbdat offset:0 atIndex:4];
                        [enc setBytes:&bob_b length:sizeof(BobParamsHost) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(big_lo_tx, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(big_lo_tg, 1, 1)];
                    }
                    if (n_big_hi > 0u) {
                        BobParamsHost bob_h = bob;
                        bob_h._pad1 = n_big_hi;
                        NSUInteger big_hi_tg = u30_big_hi_is_t128 ? 128 : 256;
                        NSUInteger big_hi_tx = u30_big_hi_is_t128
                            ? (NSUInteger)((n_big_hi + 127u) / 128u)
                            : (NSUInteger)((n_big_hi + 255u) / 256u);
                        [enc setComputePipelineState:pso_u30_l1_hi];
                        [enc setBuffer:b_params offset:0 atIndex:0];
                        [enc setBuffer:b_lats offset:0 atIndex:1];
                        [enc setBuffer:b_u30_fb offset:(NSUInteger)n_u30_u31_split_clean * 8u atIndex:2];
                        [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                        [enc setBuffer:b_sbdat offset:0 atIndex:4];
                        [enc setBytes:&bob_h length:sizeof(BobParamsHost) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(big_hi_tx, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(big_hi_tg, 1, 1)];
                    }
                }
            }
            if (n_u33_fb > 0u && pso_u33_l1 != nil && b_u33_fb != nil) {
                BobParamsHost bob33 = bob;
                bob33._pad1 = n_u33_fb;
                NSUInteger u33_tx = (NSUInteger)((n_u33_fb + 255u) / 256u);
                [enc setComputePipelineState:pso_u33_l1];
                [enc setBuffer:b_params offset:0 atIndex:0];
                [enc setBuffer:b_lats offset:0 atIndex:1];
                [enc setBuffer:b_u33_fb offset:0 atIndex:2];
                [enc setBuffer:b_sbcnt offset:0 atIndex:3];
                [enc setBuffer:b_sbdat offset:0 atIndex:4];
                [enc setBytes:&bob33 length:sizeof(BobParamsHost) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(u33_tx, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // L2 + Sieve j-Stripe Reuse Loop (Round 57 Track A1):
            // Keeps `u30_l1` at full `Q_SLAB = 8` (8-way Montgomery batch inversion) while looping
            // `bob_l2 -> sieve_odd -> sieve_even` over `j_chunk_rows` chunks (`6x-64x` smaller `bucket_data`
            // AND keeps L2 buckets hot in Apple Silicon's 48 MB SLC!).
            uint32_t stripe_rows = 1u << real_shift;
            uint32_t chunk_stripes = (j_chunk_rows > 0u && j_chunk_rows < batch_max_j)
                ? ((j_chunk_rows + stripe_rows - 1u) / stripe_rows)
                : num_stripes;
            if (chunk_stripes == 0u) chunk_stripes = num_stripes;
            for (uint32_t s_base = 0u; s_base < num_stripes; s_base += chunk_stripes) {
                uint32_t s_cnt = (s_base + chunk_stripes <= num_stripes) ? chunk_stripes : (num_stripes - s_base);
                uint32_t j_base = s_base << real_shift;
                if (j_base >= batch_max_j) break;
                uint32_t j_cnt_rows = s_cnt << real_shift;
                if (j_base + j_cnt_rows > batch_max_j) j_cnt_rows = batch_max_j - j_base;
                uint32_t c_odd_blks = num_j_blks;
                uint32_t c_ev_blks = even_j_blks;
                if (chunk_stripes < num_stripes) {
                    if (use_even_pack) {
                        uint32_t n_odd_c = (j_cnt_rows + 1u) >> 1u;
                        uint32_t n_ev_c = j_cnt_rows >> 1u;
                        c_odd_blks = (n_odd_c + rows_per_tg - 1u) / rows_per_tg;
                        c_ev_blks = (n_ev_c + even_rows_per_tg - 1u) / even_rows_per_tg;
                    } else {
                        c_odd_blks = (j_cnt_rows + rows_per_tg - 1u) / rows_per_tg;
                        c_ev_blks = 0u;
                    }
                }
                BobParamsHost bob_c = bob;
                bob_c._pad1 = (bob_k_split >= 2u && n_bands == 1u) ? bob_k_split : ((n_bands > 1u) ? band_shift : 0u);
                bob_c._pad2 = s_base;

                // L2: Coalesced TG-SRAM redistribution (Round 307 multi-TG SLC-locked split OR legacy 1-TG!)
                if (bob_k_split >= 2u && n_bands == 1u) {
                    uint32_t n_bcnt_z = (uint32_t)([b_bcnt length] >> 2u);
                    [enc setComputePipelineState:pso_zero];
                    [enc setBuffer:b_bcnt offset:0 atIndex:0];
                    [enc setBytes:&n_bcnt_z length:sizeof(uint32_t) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)((n_bcnt_z + 255u) & ~255u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:pso_bob_l2];
                [enc setBuffer:b_params offset:0 atIndex:0];
                [enc setBytes:&bob_c length:sizeof(BobParamsHost) atIndex:1];
                [enc setBuffer:b_sbcnt offset:0 atIndex:2];
                [enc setBuffer:b_sbdat offset:0 atIndex:3];
                [enc setBuffer:b_bcnt offset:0 atIndex:4];
                [enc setBuffer:b_bdat offset:0 atIndex:5];
                if (bob_k_split >= 2u && n_bands == 1u) {
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)bob_k_split, (NSUInteger)s_cnt, (NSUInteger)q_cnt)
                        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(s_cnt * n_bands), (NSUInteger)q_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(bob_l2_tg, 1, 1)];
                }

                // 3. SRAM sieve (<=1M) + L2 bucket drain -> G-survivors!
                uint32_t q_off_sieve = (q_off & 0x7FFFu) | (((j_base >> 4u) & 0x7FFFu) << 15u) | 0x80000000u;
                if (c_odd_blks > 0u) {
                    [enc setComputePipelineState:pso_sieve];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_sram_map offset:0 atIndex:1];
                    [enc setBuffer:b_alg_map offset:0 atIndex:2];
                    [enc setBuffer:b_thresh offset:0 atIndex:3];
                    [enc setBuffer:b_cc offset:0 atIndex:4];
                    [enc setBuffer:b_cands offset:0 atIndex:5];
                    [enc setBuffer:b_bcnt offset:0 atIndex:6];
                    [enc setBuffer:b_bdat offset:0 atIndex:7];
                    [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                    [enc setBuffer:b_sram_st offset:0 atIndex:9];
                    [enc setBuffer:b_alg_st offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c_odd_blks, (NSUInteger)q_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                }
                if (use_even_pack && c_ev_blks > 0u) {
                    [enc setComputePipelineState:pso_sieve_even];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_sram_map offset:0 atIndex:1];
                    [enc setBuffer:b_alg_map offset:0 atIndex:2];
                    [enc setBuffer:b_thresh offset:0 atIndex:3];
                    [enc setBuffer:b_cc offset:0 atIndex:4];
                    [enc setBuffer:b_cands offset:0 atIndex:5];
                    [enc setBuffer:b_bcnt offset:0 atIndex:6];
                    [enc setBuffer:b_bdat offset:0 atIndex:7];
                    [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                    [enc setBuffer:b_sram_st offset:0 atIndex:9];
                    [enc setBuffer:b_alg_st offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)c_ev_blks, (NSUInteger)q_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(stg_even, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

// =========================================================================
// Single-Command-Buffer Fused 3-Prime 31-bit Shoup RNS-NTT BigInt Multiply!
// Encodes ALL 3 primes (fwd A, fwd B, pointwise, inv C, scale) into ONE
// MTLCommandBuffer + ONE MTLComputeCommandEncoder with zero per-stage sync!
// =========================================================================
typedef struct {
    uint32_t n;
    uint32_t log_n;
    uint32_t half_len;
    uint32_t stage_shift;
    uint32_t out_len;
    uint32_t src_stride;
    uint32_t primes[4];
    uint32_t inv_ns[4];
    uint32_t inv_n_shoups[4];
    uint64_t mu_barretts[4];
    uint64_t garner_consts[4];
    uint64_t barrett_m_p2;
    uint32_t tw_stride;
    uint32_t _pad_end;
} DsarhoNtt3PrimeParams;

int dsarho_mtl_run_ntt_mul_3prime(
    void *ctx_ptr,
    void *pso_small1024_ptr,
    void *pso_radix4_ptr,
    void *pso_global_ptr,
    void *pso_pointwise_ptr,
    void *pso_garner_ptr,
    void *buf_a_in_ptr,
    void *buf_b_in_ptr,
    void *buf_a_ntt_ptr,
    void *buf_b_ntt_ptr,
    void *buf_c_out_ptr,
    void *buf_garner_out_ptr,
    void *buf_tw_fwd_ptr,
    void *buf_tw_inv_ptr,
    uint32_t n,
    uint32_t log_n,
    uint32_t out_len,
    uint32_t tw_stride,
    int is_square,
    const uint32_t primes[3],
    const uint32_t inv_ns[3],
    const uint32_t inv_n_shoups[3],
    const uint64_t mu_barretts[3],
    const uint64_t garner_consts[4],
    uint64_t barrett_m_p2
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_small = (__bridge id<MTLComputePipelineState>)pso_small1024_ptr;
        id<MTLComputePipelineState> pso_r4 = (__bridge id<MTLComputePipelineState>)pso_radix4_ptr;
        id<MTLComputePipelineState> pso_glob = (__bridge id<MTLComputePipelineState>)pso_global_ptr;
        id<MTLComputePipelineState> pso_pm = (__bridge id<MTLComputePipelineState>)pso_pointwise_ptr;
        id<MTLComputePipelineState> pso_garner = (__bridge id<MTLComputePipelineState>)pso_garner_ptr;

        id<MTLBuffer> b_a_in = (__bridge id<MTLBuffer>)buf_a_in_ptr;
        id<MTLBuffer> b_b_in = (__bridge id<MTLBuffer>)buf_b_in_ptr;
        id<MTLBuffer> b_a_ntt = (__bridge id<MTLBuffer>)buf_a_ntt_ptr;
        id<MTLBuffer> b_b_ntt = (__bridge id<MTLBuffer>)buf_b_ntt_ptr;
        id<MTLBuffer> b_c_out = (__bridge id<MTLBuffer>)buf_c_out_ptr;
        id<MTLBuffer> b_g_out = (__bridge id<MTLBuffer>)buf_garner_out_ptr;
        id<MTLBuffer> b_tw_f = (__bridge id<MTLBuffer>)buf_tw_fwd_ptr;
        id<MTLBuffer> b_tw_i = (__bridge id<MTLBuffer>)buf_tw_inv_ptr;

        NSUInteger num_tg_small = (NSUInteger)(n / 1024u);
        NSUInteger quarter_n = (NSUInteger)(n >> 2u);
        NSUInteger half_n = (NSUInteger)(n >> 1u);
        NSUInteger full_n = (NSUInteger)n;
        MTLSize tg256 = MTLSizeMake(256, 1, 1);

        DsarhoNtt3PrimeParams prm;
        prm.n = n;
        prm.log_n = log_n;
        prm.half_len = 1024u;
        prm.stage_shift = 10u;
        prm.out_len = out_len;
        prm.src_stride = 0u;
        for (int pi = 0; pi < 3; pi++) {
            prm.primes[pi] = primes[pi];
            prm.inv_ns[pi] = inv_ns[pi];
            prm.inv_n_shoups[pi] = inv_n_shoups[pi];
            prm.mu_barretts[pi] = mu_barretts[pi];
        }
        prm.primes[3] = 0u;
        prm.inv_ns[3] = 0u;
        prm.inv_n_shoups[3] = 0u;
        prm.mu_barretts[3] = 0ull;
        for (int k = 0; k < 4; k++) {
            prm.garner_consts[k] = garner_consts[k];
        }
        prm.barrett_m_p2 = barrett_m_p2;
        prm.tw_stride = tw_stride;
        prm._pad_end = 0u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Parallel 3-Prime Forward NTT(A) -> b_a_ntt (ALL 3 primes in ONE 2D grid!)
        prm.src_stride = 0u;
        [enc setComputePipelineState:pso_small];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_a_in offset:0 atIndex:1];
        [enc setBuffer:b_a_ntt offset:0 atIndex:2];
        [enc setBuffer:b_tw_f offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, 3, 1) threadsPerThreadgroup:tg256];

        uint32_t s = 10u;
        if (s + 1u < log_n) {
            [enc setComputePipelineState:pso_r4];
            [enc setBuffer:b_a_ntt offset:0 atIndex:1];
            [enc setBuffer:b_tw_f offset:0 atIndex:2];
            for (; s + 1u < log_n; s += 2u) {
                prm.half_len = 1u << s;
                prm.stage_shift = s;
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc dispatchThreads:MTLSizeMake(quarter_n, 3, 1) threadsPerThreadgroup:tg256];
            }
        }
        if (s < log_n) {
            [enc setComputePipelineState:pso_glob];
            [enc setBuffer:b_a_ntt offset:0 atIndex:1];
            [enc setBuffer:b_tw_f offset:0 atIndex:2];
            prm.half_len = 1u << s;
            prm.stage_shift = s;
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            [enc dispatchThreads:MTLSizeMake(half_n, 3, 1) threadsPerThreadgroup:tg256];
        }

        // 2. Parallel 3-Prime Forward NTT(B) -> b_b_ntt (SKIPPED on squaring [1] & cached-B [2]!)
        if (is_square == 0) {
            prm.src_stride = 0u;
            [enc setComputePipelineState:pso_small];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            [enc setBuffer:b_b_in offset:0 atIndex:1];
            [enc setBuffer:b_b_ntt offset:0 atIndex:2];
            [enc setBuffer:b_tw_f offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, 3, 1) threadsPerThreadgroup:tg256];

            uint32_t sb = 10u;
            if (sb + 1u < log_n) {
                [enc setComputePipelineState:pso_r4];
                [enc setBuffer:b_b_ntt offset:0 atIndex:1];
                [enc setBuffer:b_tw_f offset:0 atIndex:2];
                for (; sb + 1u < log_n; sb += 2u) {
                    prm.half_len = 1u << sb;
                    prm.stage_shift = sb;
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc dispatchThreads:MTLSizeMake(quarter_n, 3, 1) threadsPerThreadgroup:tg256];
                }
            }
            if (sb < log_n) {
                [enc setComputePipelineState:pso_glob];
                [enc setBuffer:b_b_ntt offset:0 atIndex:1];
                [enc setBuffer:b_tw_f offset:0 atIndex:2];
                prm.half_len = 1u << sb;
                prm.stage_shift = sb;
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc dispatchThreads:MTLSizeMake(half_n, 3, 1) threadsPerThreadgroup:tg256];
            }
        }

        // 3. Parallel 3-Prime Pointwise A_ntt *= (is_square==1 ? A_ntt : B_ntt) * inv_n mod p
        [enc setComputePipelineState:pso_pm];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_a_ntt offset:0 atIndex:1];
        [enc setBuffer:(is_square == 1 ? b_a_ntt : b_b_ntt) offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(full_n, 3, 1) threadsPerThreadgroup:tg256];

        // 4. Parallel 3-Prime Inverse NTT(A_ntt) -> b_c_out
        prm.src_stride = n;
        [enc setComputePipelineState:pso_small];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_a_ntt offset:0 atIndex:1];
        [enc setBuffer:b_c_out offset:0 atIndex:2];
        [enc setBuffer:b_tw_i offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, 3, 1) threadsPerThreadgroup:tg256];

        uint32_t si = 10u;
        if (si + 1u < log_n) {
            [enc setComputePipelineState:pso_r4];
            [enc setBuffer:b_c_out offset:0 atIndex:1];
            [enc setBuffer:b_tw_i offset:0 atIndex:2];
            for (; si + 1u < log_n; si += 2u) {
                prm.half_len = 1u << si;
                prm.stage_shift = si;
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc dispatchThreads:MTLSizeMake(quarter_n, 3, 1) threadsPerThreadgroup:tg256];
            }
        }
        if (si < log_n) {
            [enc setComputePipelineState:pso_glob];
            [enc setBuffer:b_c_out offset:0 atIndex:1];
            [enc setBuffer:b_tw_i offset:0 atIndex:2];
            prm.half_len = 1u << si;
            prm.stage_shift = si;
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            [enc dispatchThreads:MTLSizeMake(half_n, 3, 1) threadsPerThreadgroup:tg256];
        }

        // 5. On-GPU Exact 91-bit 3-Prime Garner CRT -> b_g_out (ZERO CPU Garner arithmetic!)
        [enc setComputePipelineState:pso_garner];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_c_out offset:0 atIndex:1];
        [enc setBuffer:b_g_out offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)out_len, 1, 1) threadsPerThreadgroup:tg256];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

typedef struct {
    uint32_t p;
    uint32_t pow64_mod_p;
    uint32_t pow128_mod_p;
    uint32_t scale_final;
    uint32_t scale_shoup;
    uint32_t tw_offset;
    uint64_t mu_barrett;
    uint64_t inv_p_87;
    uint64_t crt_w[4];
} DsarhoPmPrimeDesc;

typedef struct {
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
    uint64_t crt_w[4];
    uint64_t q_limbs[4];
    uint64_t q16_limbs[4];
    uint64_t p_mod_q[4];
    uint64_t q_inv64;
    uint64_t _pad_tail;
} DsarhoPmNttParams;

typedef struct {
    uint32_t n;
    uint32_t total_cells;
    uint32_t out_lo;
    uint32_t actual_out;
    uint32_t batch_cnt;
    uint32_t is_first;
    uint32_t is_last;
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
} DsarhoPmCrtBatchParams;

int dsarho_mtl_run_pm_ntt_matmul(
    void *ctx_ptr,
    void *pso_unpack_dif1024_ptr,
    void *pso_unpack_dif_r2_ptr,
    void *pso_unpack_dif_r4_ptr,
    void *pso_dif_radix4_ptr,
    void *pso_dif1024_ptr,
    void *pso_dit1024_ptr,
    void *pso_radix4_ptr,
    void *pso_global_ptr,
    void *pso_gemm_ptr,
    void *pso_gemm4x4_ptr,
    void *pso_crt_batch_ptr,
    void *buf_a_in_ptr,
    void *buf_b_in_ptr,
    void *buf_a_ntt_ptr,
    void *buf_b_ntt_ptr,
    void *buf_c_ntt_ptr,
    void *buf_c_inv_ring_ptr,
    void *buf_c_acc_ptr,
    void *buf_frac_acc_ptr,
    void *buf_out_q3_ptr,
    void *buf_tw_fwd_ptr,
    void *buf_tw_inv_ptr,
    uint32_t n,
    uint32_t log_n,
    uint32_t r_rows,
    uint32_t k_inner,
    uint32_t c_cols,
    uint32_t a_len,
    uint32_t b_len,
    uint32_t out_lo,
    uint32_t actual_out,
    uint32_t num_primes,
    uint32_t crt_batch_p,
    const DsarhoPmPrimeDesc *prime_descs,
    const uint64_t q_limbs[4],
    const uint64_t q16_limbs[4],
    const uint64_t p_mod_q[4],
    uint64_t q_inv64
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_udif1024 = (__bridge id<MTLComputePipelineState>)pso_unpack_dif1024_ptr;
        id<MTLComputePipelineState> pso_udifr2 = (__bridge id<MTLComputePipelineState>)pso_unpack_dif_r2_ptr;
        id<MTLComputePipelineState> pso_udifr4 = (__bridge id<MTLComputePipelineState>)pso_unpack_dif_r4_ptr;
        id<MTLComputePipelineState> pso_dif_r4 = (__bridge id<MTLComputePipelineState>)pso_dif_radix4_ptr;
        id<MTLComputePipelineState> pso_dif1024 = (__bridge id<MTLComputePipelineState>)pso_dif1024_ptr;
        id<MTLComputePipelineState> pso_dit1024 = (__bridge id<MTLComputePipelineState>)pso_dit1024_ptr;
        id<MTLComputePipelineState> pso_r4 = (__bridge id<MTLComputePipelineState>)pso_radix4_ptr;
        id<MTLComputePipelineState> pso_glob = (__bridge id<MTLComputePipelineState>)pso_global_ptr;
        id<MTLComputePipelineState> pso_gemm2 = (__bridge id<MTLComputePipelineState>)pso_gemm_ptr;
        id<MTLComputePipelineState> pso_gemm4 = (__bridge id<MTLComputePipelineState>)pso_gemm4x4_ptr;
        id<MTLComputePipelineState> pso_crt = (__bridge id<MTLComputePipelineState>)pso_crt_batch_ptr;

        id<MTLBuffer> b_a_in = (__bridge id<MTLBuffer>)buf_a_in_ptr;
        id<MTLBuffer> b_b_in = (__bridge id<MTLBuffer>)buf_b_in_ptr;
        id<MTLBuffer> b_a_ntt = (__bridge id<MTLBuffer>)buf_a_ntt_ptr;
        id<MTLBuffer> b_b_ntt = (__bridge id<MTLBuffer>)buf_b_ntt_ptr;
        id<MTLBuffer> b_c_ntt = (__bridge id<MTLBuffer>)buf_c_ntt_ptr;
        id<MTLBuffer> b_c_inv_ring = (__bridge id<MTLBuffer>)buf_c_inv_ring_ptr;
        id<MTLBuffer> b_c_acc = (__bridge id<MTLBuffer>)buf_c_acc_ptr;
        id<MTLBuffer> b_frac = (__bridge id<MTLBuffer>)buf_frac_acc_ptr;
        id<MTLBuffer> b_out_q3 = (__bridge id<MTLBuffer>)buf_out_q3_ptr;
        id<MTLBuffer> b_tw_f = (__bridge id<MTLBuffer>)buf_tw_fwd_ptr;
        id<MTLBuffer> b_tw_i = (__bridge id<MTLBuffer>)buf_tw_inv_ptr;

        NSUInteger num_tg_small = (NSUInteger)(n / 1024u);
        NSUInteger quarter_n = (NSUInteger)(n >> 2u);
        NSUInteger half_n = (NSUInteger)(n >> 1u);
        NSUInteger full_n = (NSUInteger)n;
        NSUInteger polys_a = (NSUInteger)(r_rows * k_inner);
        NSUInteger polys_b = (NSUInteger)(k_inner * c_cols);
        NSUInteger polys_c = (NSUInteger)(r_rows * c_cols);
        int use_4x4 = (r_rows >= 4u && c_cols >= 4u);
        NSUInteger gemm_tiles = use_4x4
            ? (NSUInteger)(((r_rows + 3u) >> 2u) * ((c_cols + 3u) >> 2u))
            : (NSUInteger)(((r_rows + 1u) >> 1u) * ((c_cols + 1u) >> 1u));
        id<MTLComputePipelineState> pso_gemm = use_4x4 ? pso_gemm4 : pso_gemm2;
        MTLSize tg256 = MTLSizeMake(256, 1, 1);
        NSUInteger inv_slot_bytes = polys_c * full_n * sizeof(uint32_t);
        uint32_t batch_p = (crt_batch_p >= 1u && crt_batch_p <= 6u) ? crt_batch_p : 1u;

        DsarhoPmNttParams prm;
        prm.n = n;
        prm.log_n = log_n;
        prm.half_len = 1024u;
        prm.stage_shift = 10u;
        prm.r_rows = r_rows;
        prm.k_inner = k_inner;
        prm.c_cols = c_cols;
        prm.num_polys = 0u;
        prm.src_len = 0u;
        prm.out_lo = out_lo;
        prm.actual_out = actual_out;
        prm.prime_idx = 0u;
        for (int i = 0; i < 4; i++) {
            prm.q_limbs[i] = q_limbs[i];
            prm.q16_limbs[i] = q16_limbs[i];
            prm.p_mod_q[i] = p_mod_q[i];
        }
        prm.q_inv64 = q_inv64;
        prm._pad_tail = 0ull;

        DsarhoPmCrtBatchParams cprm;
        memset(&cprm, 0, sizeof(cprm));
        cprm.n = n;
        cprm.total_cells = r_rows * c_cols;
        cprm.out_lo = out_lo;
        cprm.actual_out = actual_out;
        for (int i = 0; i < 4; i++) {
            cprm.q_limbs[i] = q_limbs[i];
            cprm.q16_limbs[i] = q16_limbs[i];
            cprm.p_mod_q[i] = p_mod_q[i];
        }
        cprm.q_inv64 = q_inv64;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t slot = 0u;
        uint32_t batch_start = 0u;
        for (uint32_t pi = 0u; pi < num_primes; pi++) {
            const DsarhoPmPrimeDesc *pd = &prime_descs[pi];
            prm.prime_idx = pi;
            prm.p = pd->p;
            prm.pow64_mod_p = pd->pow64_mod_p;
            prm.pow128_mod_p = pd->pow128_mod_p;
            prm.scale_final = pd->scale_final;
            prm.scale_shoup = pd->scale_shoup;
            prm.tw_offset = pd->tw_offset;
            prm.mu_barrett = pd->mu_barrett;
            prm.inv_p_87 = pd->inv_p_87;
            for (int i = 0; i < 4; i++) {
                prm.crt_w[i] = pd->crt_w[i];
            }

            // 1. Zero-Bitrev Coalesced DIF Forward NTT(A) -> b_a_ntt (bit-reversed frequency order)
            prm.num_polys = r_rows * k_inner;
            prm.src_len = a_len;
            if (log_n == 10u) {
                [enc setComputePipelineState:pso_udif1024];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:b_a_in offset:0 atIndex:1];
                [enc setBuffer:b_a_ntt offset:0 atIndex:2];
                [enc setBuffer:b_tw_f offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, polys_a, 1) threadsPerThreadgroup:tg256];
            } else {
                uint32_t rem_s = log_n - 10u;
                uint32_t s_cur;
                if ((rem_s & 1u) != 0u) {
                    [enc setComputePipelineState:pso_udifr2];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc setBuffer:b_a_in offset:0 atIndex:1];
                    [enc setBuffer:b_a_ntt offset:0 atIndex:2];
                    [enc setBuffer:b_tw_f offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(half_n, polys_a, 1) threadsPerThreadgroup:tg256];
                    s_cur = log_n - 1u;
                } else {
                    [enc setComputePipelineState:pso_udifr4];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc setBuffer:b_a_in offset:0 atIndex:1];
                    [enc setBuffer:b_a_ntt offset:0 atIndex:2];
                    [enc setBuffer:b_tw_f offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(quarter_n, polys_a, 1) threadsPerThreadgroup:tg256];
                    s_cur = log_n - 2u;
                }
                if (s_cur > 10u) {
                    [enc setComputePipelineState:pso_dif_r4];
                    [enc setBuffer:b_a_ntt offset:0 atIndex:1];
                    [enc setBuffer:b_tw_f offset:0 atIndex:2];
                    while (s_cur > 10u) {
                        s_cur -= 2u;
                        prm.half_len = 1u << s_cur;
                        prm.stage_shift = s_cur;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake(quarter_n, polys_a, 1) threadsPerThreadgroup:tg256];
                    }
                }
                [enc setComputePipelineState:pso_dif1024];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:b_a_ntt offset:0 atIndex:1];
                [enc setBuffer:b_tw_f offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, polys_a, 1) threadsPerThreadgroup:tg256];
            }

            // 2. Zero-Bitrev Coalesced DIF Forward NTT(B) -> b_b_ntt (bit-reversed frequency order)
            prm.num_polys = k_inner * c_cols;
            prm.src_len = b_len;
            if (log_n == 10u) {
                [enc setComputePipelineState:pso_udif1024];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:b_b_in offset:0 atIndex:1];
                [enc setBuffer:b_b_ntt offset:0 atIndex:2];
                [enc setBuffer:b_tw_f offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, polys_b, 1) threadsPerThreadgroup:tg256];
            } else {
                uint32_t rem_s = log_n - 10u;
                uint32_t s_cur;
                if ((rem_s & 1u) != 0u) {
                    [enc setComputePipelineState:pso_udifr2];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc setBuffer:b_b_in offset:0 atIndex:1];
                    [enc setBuffer:b_b_ntt offset:0 atIndex:2];
                    [enc setBuffer:b_tw_f offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(half_n, polys_b, 1) threadsPerThreadgroup:tg256];
                    s_cur = log_n - 1u;
                } else {
                    [enc setComputePipelineState:pso_udifr4];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc setBuffer:b_b_in offset:0 atIndex:1];
                    [enc setBuffer:b_b_ntt offset:0 atIndex:2];
                    [enc setBuffer:b_tw_f offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(quarter_n, polys_b, 1) threadsPerThreadgroup:tg256];
                    s_cur = log_n - 2u;
                }
                if (s_cur > 10u) {
                    [enc setComputePipelineState:pso_dif_r4];
                    [enc setBuffer:b_b_ntt offset:0 atIndex:1];
                    [enc setBuffer:b_tw_f offset:0 atIndex:2];
                    while (s_cur > 10u) {
                        s_cur -= 2u;
                        prm.half_len = 1u << s_cur;
                        prm.stage_shift = s_cur;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake(quarter_n, polys_b, 1) threadsPerThreadgroup:tg256];
                    }
                }
                [enc setComputePipelineState:pso_dif1024];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:b_b_ntt offset:0 atIndex:1];
                [enc setBuffer:b_tw_f offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, polys_b, 1) threadsPerThreadgroup:tg256];
            }

            // 3. 4x4 (or 2x2) Register-Tiled Pointwise GEMM: C_ntt = A_ntt * B_ntt mod p_i
            [enc setComputePipelineState:pso_gemm];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            [enc setBuffer:b_a_ntt offset:0 atIndex:1];
            [enc setBuffer:b_b_ntt offset:0 atIndex:2];
            [enc setBuffer:b_c_ntt offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(full_n, gemm_tiles, 1) threadsPerThreadgroup:tg256];

            // 4. Zero-Bitrev Coalesced DIT Inverse NTT(C_ntt) -> b_c_inv_ring[slot] (natural order!)
            NSUInteger slot_off = (NSUInteger)slot * inv_slot_bytes;
            prm.num_polys = r_rows * c_cols;
            [enc setComputePipelineState:pso_dit1024];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            [enc setBuffer:b_c_ntt offset:0 atIndex:1];
            [enc setBuffer:b_c_inv_ring offset:slot_off atIndex:2];
            [enc setBuffer:b_tw_i offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_tg_small, polys_c, 1) threadsPerThreadgroup:tg256];

            uint32_t si = 10u;
            if (si + 1u < log_n) {
                [enc setComputePipelineState:pso_r4];
                [enc setBuffer:b_c_inv_ring offset:slot_off atIndex:1];
                [enc setBuffer:b_tw_i offset:0 atIndex:2];
                for (; si + 1u < log_n; si += 2u) {
                    prm.half_len = 1u << si;
                    prm.stage_shift = si;
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc dispatchThreads:MTLSizeMake(quarter_n, polys_c, 1) threadsPerThreadgroup:tg256];
                }
            }
            if (si < log_n) {
                [enc setComputePipelineState:pso_glob];
                [enc setBuffer:b_c_inv_ring offset:slot_off atIndex:1];
                [enc setBuffer:b_tw_i offset:0 atIndex:2];
                prm.half_len = 1u << si;
                prm.stage_shift = si;
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc dispatchThreads:MTLSizeMake(half_n, polys_c, 1) threadsPerThreadgroup:tg256];
            }

            cprm.p[slot] = pd->p;
            cprm.scale_final[slot] = pd->scale_final;
            cprm.scale_shoup[slot] = pd->scale_shoup;
            cprm.inv_p_87[slot] = pd->inv_p_87;
            for (int i = 0; i < 4; i++) {
                cprm.crt_w[slot][i] = pd->crt_w[i];
            }
            slot++;

            // 5. Multi-Prime Batched CRT Accumulator + Fused Finalize REDC (up to 6 primes/pass!)
            if (slot == batch_p || (pi + 1u == num_primes)) {
                cprm.batch_cnt = slot;
                cprm.is_first = (batch_start == 0u) ? 1u : 0u;
                cprm.is_last = (pi + 1u == num_primes) ? 1u : 0u;
                [enc setComputePipelineState:pso_crt];
                [enc setBytes:&cprm length:sizeof(cprm) atIndex:0];
                [enc setBuffer:b_c_inv_ring offset:0 atIndex:1];
                [enc setBuffer:b_c_acc offset:0 atIndex:2];
                [enc setBuffer:b_frac offset:0 atIndex:3];
                [enc setBuffer:b_out_q3 offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)actual_out, polys_c, 1) threadsPerThreadgroup:tg256];
                batch_start = pi + 1u;
                slot = 0u;
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

typedef struct {
    uint32_t q[8];
    uint32_t r_32_mont[8];
    uint32_t q_inv32;
    uint32_t n_rows;
    uint32_t w_start;
    uint32_t w_end;
} SchurBlockParamsHost;

// Single-MTLCommandBuffer Block-16 Implicit Schur-Complement Krylov steps:
// Each step executes `u = A21*v` -> `delta` parallel `L22` wavefronts -> `y = A11*v` -> `y -= A12*u`!
int dsarho_mtl_run_block16_schur_steps(
    void *ctx_ptr,
    void *pso_set_ptr,
    void *pso_wave_ptr,
    void *pso_sub_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs, // 7 bufs: pos1_off, pos1_col, neg1_off, neg1_col, oth_off, oth_col, oth_val
    void *const *a12_bufs, // 7 bufs
    void *const *a21_bufs, // 7 bufs
    void *const *l22_bufs, // 7 bufs
    void *buf_diag_kind_ptr,
    void *buf_diag_inv_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_waves,
    const uint32_t *wave_starts,
    const uint32_t *wave_ends,
    uint32_t num_steps
) {
    if (!ctx_ptr || !pso_set_ptr || !pso_wave_ptr || !pso_sub_ptr) return 0;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_set = (__bridge id<MTLComputePipelineState>)pso_set_ptr;
        id<MTLComputePipelineState> pso_wave = (__bridge id<MTLComputePipelineState>)pso_wave_ptr;
        id<MTLComputePipelineState> pso_sub = (__bridge id<MTLComputePipelineState>)pso_sub_ptr;
        id<MTLBuffer> b_diag = (__bridge id<MTLBuffer>)buf_diag_kind_ptr;
        id<MTLBuffer> b_dinv = (__bridge id<MTLBuffer>)buf_diag_inv_ptr;
        id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)buf_v0_ptr;
        id<MTLBuffer> b_v1 = (__bridge id<MTLBuffer>)buf_v1_ptr;
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;

        SchurBlockParamsHost prm;
        memset(&prm, 0, sizeof(prm));
        for (int i = 0; i < 5; i++) {
            prm.q[i] = q5[i];
            prm.r_32_mont[i] = r32m5[i];
        }
        if (q5[4] != 0u) {
            uint32_t lz = (uint32_t)__builtin_clz(q5[4]);
            uint32_t q_top = (lz == 0u) ? q5[4] : ((q5[4] << lz) | (q5[3] >> (32u - lz)));
            prm.q[5] = (uint32_t)((1ULL << 63) / ((uint64_t)q_top + 1ULL));
            prm.q[6] = lz;
        }
        prm.q_inv32 = q_inv32;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        for (uint32_t step = 0u; step < num_steps; step++) {
            id<MTLBuffer> v_in = ((step & 1u) == 0u) ? b_v0 : b_v1;
            id<MTLBuffer> v_out = ((step & 1u) == 0u) ? b_v1 : b_v0;

            // 1. u = A21 * v_in (k_dim rows x 16 lanes)
            if (k_dim > 0u) {
                prm.n_rows = k_dim;
                prm.w_start = 0u;
                prm.w_end = k_dim;
                [enc setComputePipelineState:pso_set];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:v_in offset:0 atIndex:8];
                [enc setBuffer:b_u offset:0 atIndex:9];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * 16u, 1, 1) threadsPerThreadgroup:tg];

                // 2. Parallel L22 wavefront forward substitution: u <- L22^{-1} * u
                [enc setComputePipelineState:pso_wave];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:b_diag offset:0 atIndex:8];
                [enc setBuffer:b_u offset:0 atIndex:9];
                [enc setBuffer:b_dinv offset:0 atIndex:10];
                for (uint32_t w = 0u; w < num_waves; w++) {
                    uint32_t ws = wave_starts[w];
                    uint32_t we = wave_ends[w];
                    if (we <= ws) continue;
                    prm.n_rows = k_dim;
                    prm.w_start = ws;
                    prm.w_end = we;
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * 16u, 1, 1) threadsPerThreadgroup:tg];
                }
            }

            // 3. v_out = A11 * v_in (n1 rows x 16 lanes)
            prm.n_rows = n1;
            prm.w_start = 0u;
            prm.w_end = n1;
            [enc setComputePipelineState:pso_set];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            for (int i = 0; i < 7; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:v_in offset:0 atIndex:8];
            [enc setBuffer:v_out offset:0 atIndex:9];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];

            // 4. v_out -= A12 * u (n1 rows x 16 lanes)
            if (k_dim > 0u) {
                [enc setComputePipelineState:pso_sub];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:b_u offset:0 atIndex:8];
                [enc setBuffer:v_out offset:0 atIndex:9];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Round 11 #5+#3a: Single-MTLCommandBuffer Fused Four Russians (k=5) + Implicit Schur Wavefronts!
int dsarho_mtl_run_block16_schur_fr_steps(
    void *ctx_ptr,
    void *pso_fr_build_ptr,
    void *pso_fr_set_ptr,
    void *pso_wave_ptr,
    void *pso_sub_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs, // 7 CSR tail bufs
    void *a11_fr_off_ptr,
    void *a11_fr_ent_ptr,
    void *const *a12_bufs, // 7 CSR bufs
    void *const *a21_bufs, // 7 CSR tail bufs
    void *a21_fr_off_ptr,
    void *a21_fr_ent_ptr,
    void *const *l22_bufs, // 7 CSR bufs
    void *buf_diag_kind_ptr,
    void *buf_diag_inv_ptr,
    void *buf_fr_tab_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_waves,
    const uint32_t *wave_starts,
    const uint32_t *wave_ends,
    uint32_t num_steps
) {
    if (!ctx_ptr || !pso_fr_build_ptr || !pso_fr_set_ptr || !pso_wave_ptr || !pso_sub_ptr) return 0;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_fr_build = (__bridge id<MTLComputePipelineState>)pso_fr_build_ptr;
        id<MTLComputePipelineState> pso_fr_set = (__bridge id<MTLComputePipelineState>)pso_fr_set_ptr;
        id<MTLComputePipelineState> pso_wave = (__bridge id<MTLComputePipelineState>)pso_wave_ptr;
        id<MTLComputePipelineState> pso_sub = (__bridge id<MTLComputePipelineState>)pso_sub_ptr;
        id<MTLBuffer> b_diag = (__bridge id<MTLBuffer>)buf_diag_kind_ptr;
        id<MTLBuffer> b_dinv = (__bridge id<MTLBuffer>)buf_diag_inv_ptr;
        id<MTLBuffer> b_fr_tab = (__bridge id<MTLBuffer>)buf_fr_tab_ptr;
        id<MTLBuffer> b_a11_fo = (__bridge id<MTLBuffer>)a11_fr_off_ptr;
        id<MTLBuffer> b_a11_fe = (__bridge id<MTLBuffer>)a11_fr_ent_ptr;
        id<MTLBuffer> b_a21_fo = (__bridge id<MTLBuffer>)a21_fr_off_ptr;
        id<MTLBuffer> b_a21_fe = (__bridge id<MTLBuffer>)a21_fr_ent_ptr;
        id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)buf_v0_ptr;
        id<MTLBuffer> b_v1 = (__bridge id<MTLBuffer>)buf_v1_ptr;
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;

        SchurBlockParamsHost prm;
        memset(&prm, 0, sizeof(prm));
        for (int i = 0; i < 5; i++) {
            prm.q[i] = q5[i];
            prm.r_32_mont[i] = r32m5[i];
        }
        if (q5[4] != 0u) {
            uint32_t lz = (uint32_t)__builtin_clz(q5[4]);
            uint32_t q_top = (lz == 0u) ? q5[4] : ((q5[4] << lz) | (q5[3] >> (32u - lz)));
            prm.q[5] = (uint32_t)((1ULL << 63) / ((uint64_t)q_top + 1ULL));
            prm.q[6] = lz;
        }
        prm.q_inv32 = q_inv32;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        for (uint32_t step = 0u; step < num_steps; step++) {
            id<MTLBuffer> v_in = ((step & 1u) == 0u) ? b_v0 : b_v1;
            id<MTLBuffer> v_out = ((step & 1u) == 0u) ? b_v1 : b_v0;

            // 0. Build shared Four Russians k=5 lookup table ONCE for BOTH A21 and A11!
            if (num_fr_groups > 0u) {
                prm.w_start = num_fr_groups;
                [enc setComputePipelineState:pso_fr_build];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:v_in offset:0 atIndex:1];
                [enc setBuffer:b_fr_tab offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr_groups * 121u * 16u, 1, 1) threadsPerThreadgroup:tg];
            }

            // 1. u = (A21_fr + A21_tail) * v_in
            if (k_dim > 0u) {
                prm.n_rows = k_dim;
                prm.w_start = 0u;
                prm.w_end = k_dim;
                [enc setComputePipelineState:pso_fr_set];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:v_in offset:0 atIndex:8];
                [enc setBuffer:b_u offset:0 atIndex:9];
                [enc setBuffer:b_a21_fo offset:0 atIndex:10];
                [enc setBuffer:b_a21_fe offset:0 atIndex:11];
                [enc setBuffer:b_fr_tab offset:0 atIndex:12];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * 16u, 1, 1) threadsPerThreadgroup:tg];

                // 2. Parallel L22 wavefronts
                [enc setComputePipelineState:pso_wave];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:b_diag offset:0 atIndex:8];
                [enc setBuffer:b_u offset:0 atIndex:9];
                [enc setBuffer:b_dinv offset:0 atIndex:10];
                for (uint32_t w = 0u; w < num_waves; w++) {
                    uint32_t ws = wave_starts[w];
                    uint32_t we = wave_ends[w];
                    if (we <= ws) continue;
                    prm.n_rows = k_dim;
                    prm.w_start = ws;
                    prm.w_end = we;
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * 16u, 1, 1) threadsPerThreadgroup:tg];
                }
            }

            // 3. v_out = (A11_fr + A11_tail) * v_in (reusing the EXACT same L2-hot fr_tab!)
            prm.n_rows = n1;
            prm.w_start = 0u;
            prm.w_end = n1;
            [enc setComputePipelineState:pso_fr_set];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            for (int i = 0; i < 7; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:v_in offset:0 atIndex:8];
            [enc setBuffer:v_out offset:0 atIndex:9];
            [enc setBuffer:b_a11_fo offset:0 atIndex:10];
            [enc setBuffer:b_a11_fe offset:0 atIndex:11];
            [enc setBuffer:b_fr_tab offset:0 atIndex:12];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];

            // 4. v_out -= A12 * u
            if (k_dim > 0u) {
                [enc setComputePipelineState:pso_sub];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:b_u offset:0 atIndex:8];
                [enc setBuffer:v_out offset:0 atIndex:9];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Round 12 Breakthrough #5: Single-MTLCommandBuffer Fused Four Russians (k=5) + Exact Sparse-LU
// (`M22 = L22 * U22`) Implicit Schur Wavefronts! Solves `L22 * U22 * u = A21 * v` IN-PLACE in `u_buf`!
int dsarho_mtl_run_block16_sparse_lu_schur_steps(
    void *ctx_ptr,
    void *pso_fr_build_ptr,
    void *pso_fr_set_ptr,
    void *pso_lu_wave_ptr,
    void *pso_sub_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs, // 7 CSR tail bufs
    void *a11_fr_off_ptr,
    void *a11_fr_ent_ptr,
    void *const *a12_bufs, // 7 CSR bufs
    void *const *a21_bufs, // 7 CSR tail bufs
    void *a21_fr_off_ptr,
    void *a21_fr_ent_ptr,
    void *const *l22_bufs, // 7 CSR bufs
    void *buf_l_diag_kind_ptr,
    void *buf_l_diag_inv_ptr,
    void *buf_l_wave_rows_ptr,
    uint32_t num_l_waves,
    const uint32_t *l_wave_starts,
    const uint32_t *l_wave_ends,
    void *const *u22_bufs, // 7 CSR bufs
    void *buf_u_diag_kind_ptr,
    void *buf_u_diag_inv_ptr,
    void *buf_u_wave_rows_ptr,
    uint32_t num_u_waves,
    const uint32_t *u_wave_starts,
    const uint32_t *u_wave_ends,
    void *buf_fr_tab_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_steps
) {
    if (!ctx_ptr || !pso_fr_build_ptr || !pso_fr_set_ptr || !pso_lu_wave_ptr || !pso_sub_ptr) return 0;
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_fr_build = (__bridge id<MTLComputePipelineState>)pso_fr_build_ptr;
        id<MTLComputePipelineState> pso_fr_set = (__bridge id<MTLComputePipelineState>)pso_fr_set_ptr;
        id<MTLComputePipelineState> pso_lu_wave = (__bridge id<MTLComputePipelineState>)pso_lu_wave_ptr;
        id<MTLComputePipelineState> pso_sub = (__bridge id<MTLComputePipelineState>)pso_sub_ptr;
        id<MTLBuffer> b_l_diag = (__bridge id<MTLBuffer>)buf_l_diag_kind_ptr;
        id<MTLBuffer> b_l_dinv = (__bridge id<MTLBuffer>)buf_l_diag_inv_ptr;
        id<MTLBuffer> b_l_wrows = (__bridge id<MTLBuffer>)buf_l_wave_rows_ptr;
        id<MTLBuffer> b_u_diag = (__bridge id<MTLBuffer>)buf_u_diag_kind_ptr;
        id<MTLBuffer> b_u_dinv = (__bridge id<MTLBuffer>)buf_u_diag_inv_ptr;
        id<MTLBuffer> b_u_wrows = (__bridge id<MTLBuffer>)buf_u_wave_rows_ptr;
        id<MTLBuffer> b_fr_tab = (__bridge id<MTLBuffer>)buf_fr_tab_ptr;
        id<MTLBuffer> b_a11_fo = (__bridge id<MTLBuffer>)a11_fr_off_ptr;
        id<MTLBuffer> b_a11_fe = (__bridge id<MTLBuffer>)a11_fr_ent_ptr;
        id<MTLBuffer> b_a21_fo = (__bridge id<MTLBuffer>)a21_fr_off_ptr;
        id<MTLBuffer> b_a21_fe = (__bridge id<MTLBuffer>)a21_fr_ent_ptr;
        id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)buf_v0_ptr;
        id<MTLBuffer> b_v1 = (__bridge id<MTLBuffer>)buf_v1_ptr;
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;

        SchurBlockParamsHost prm;
        memset(&prm, 0, sizeof(prm));
        for (int i = 0; i < 5; i++) {
            prm.q[i] = q5[i];
            prm.r_32_mont[i] = r32m5[i];
        }
        if (q5[4] != 0u) {
            uint32_t lz = (uint32_t)__builtin_clz(q5[4]);
            uint32_t q_top = (lz == 0u) ? q5[4] : ((q5[4] << lz) | (q5[3] >> (32u - lz)));
            prm.q[5] = (uint32_t)((1ULL << 63) / ((uint64_t)q_top + 1ULL));
            prm.q[6] = lz;
        }
        prm.q_inv32 = q_inv32;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        for (uint32_t step = 0u; step < num_steps; step++) {
            id<MTLBuffer> v_in = ((step & 1u) == 0u) ? b_v0 : b_v1;
            id<MTLBuffer> v_out = ((step & 1u) == 0u) ? b_v1 : b_v0;

            // 0. Build shared Four Russians k=5 lookup table ONCE for BOTH A21 and A11!
            if (num_fr_groups > 0u) {
                prm.w_start = num_fr_groups;
                [enc setComputePipelineState:pso_fr_build];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:v_in offset:0 atIndex:1];
                [enc setBuffer:b_fr_tab offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr_groups * 121u * 16u, 1, 1) threadsPerThreadgroup:tg];
            }

            // 1. u = (A21_fr + A21_tail) * v_in
            if (k_dim > 0u) {
                prm.n_rows = k_dim;
                prm.w_start = 0u;
                prm.w_end = k_dim;
                [enc setComputePipelineState:pso_fr_set];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:v_in offset:0 atIndex:8];
                [enc setBuffer:b_u offset:0 atIndex:9];
                [enc setBuffer:b_a21_fo offset:0 atIndex:10];
                [enc setBuffer:b_a21_fe offset:0 atIndex:11];
                [enc setBuffer:b_fr_tab offset:0 atIndex:12];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * 16u, 1, 1) threadsPerThreadgroup:tg];

                // 2a. Forward L22 parallel DAG wavefronts (in-place in b_u!)
                if (num_l_waves > 0u) {
                    [enc setComputePipelineState:pso_lu_wave];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:b_l_diag offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_l_dinv offset:0 atIndex:10];
                    [enc setBuffer:b_l_wrows offset:0 atIndex:11];
                    for (uint32_t w = 0u; w < num_l_waves; w++) {
                        uint32_t ws = l_wave_starts[w];
                        uint32_t we = l_wave_ends[w];
                        if (we <= ws) continue;
                        prm.n_rows = k_dim;
                        prm.w_start = ws;
                        prm.w_end = we;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * 16u, 1, 1) threadsPerThreadgroup:tg];
                    }
                }

                // 2b. Backward U22 parallel DAG wavefronts (in-place in b_u!)
                if (num_u_waves > 0u) {
                    [enc setComputePipelineState:pso_lu_wave];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)u22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:b_u_diag offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_u_dinv offset:0 atIndex:10];
                    [enc setBuffer:b_u_wrows offset:0 atIndex:11];
                    for (uint32_t w = 0u; w < num_u_waves; w++) {
                        uint32_t ws = u_wave_starts[w];
                        uint32_t we = u_wave_ends[w];
                        if (we <= ws) continue;
                        prm.n_rows = k_dim;
                        prm.w_start = ws;
                        prm.w_end = we;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * 16u, 1, 1) threadsPerThreadgroup:tg];
                    }
                }
            }

            // 3. v_out = (A11_fr + A11_tail) * v_in (reusing the EXACT same L2-hot fr_tab!)
            prm.n_rows = n1;
            prm.w_start = 0u;
            prm.w_end = n1;
            [enc setComputePipelineState:pso_fr_set];
            [enc setBytes:&prm length:sizeof(prm) atIndex:0];
            for (int i = 0; i < 7; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:v_in offset:0 atIndex:8];
            [enc setBuffer:v_out offset:0 atIndex:9];
            [enc setBuffer:b_a11_fo offset:0 atIndex:10];
            [enc setBuffer:b_a11_fe offset:0 atIndex:11];
            [enc setBuffer:b_fr_tab offset:0 atIndex:12];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];

            // 4. v_out -= A12 * u
            if (k_dim > 0u) {
                [enc setComputePipelineState:pso_sub];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                for (int i = 0; i < 7; i++) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                }
                [enc setBuffer:b_u offset:0 atIndex:8];
                [enc setBuffer:v_out offset:0 atIndex:9];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * 16u, 1, 1) threadsPerThreadgroup:tg];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

typedef struct {
    uint32_t row_start;
    uint32_t row_end;
    uint32_t stripe_a;
    uint32_t stripe_b;
    uint32_t stride_n;
    uint32_t sign_neg;
    uint32_t _pad0;
    uint32_t _pad1;
} SchurStripeParamsHost;

static void encode_soa20_snake_stripes(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_stripe,
    const SchurBlockParamsHost *prm,
    void *const *sub_bufs,
    id<MTLBuffer> x_in,
    id<MTLBuffer> y_out,
    uint32_t n_rows,
    uint32_t num_stripes,
    uint32_t sign_neg,
    uint32_t b_width,
    MTLSize tg
) {
    if (num_stripes <= 1u || n_rows == 0u) return;
    [enc setComputePipelineState:pso_stripe];
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sub_bufs[0] offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sub_bufs[1] offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sub_bufs[2] offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)sub_bufs[3] offset:0 atIndex:4];
    [enc setBuffer:x_in offset:0 atIndex:5];
    [enc setBuffer:y_out offset:0 atIndex:6];

    if (b_width == 8u) {
        // Round 17 Step 6: 3-Stripe Fused `B=8` (`3 * 10.5 MB = 31.5 MB < 48 MB SLC`, leaving 16.5 MB
        // headroom for streaming y_out + CSR!) beats B=16 by +8..17% at 12-stripe >SLC scale & halves vec RAM!
        // (4-stripe = 42 MB crosses the SLC cliff -> 0.90x; env DSARHO_SCHUR_B8_FUSE=1..4 overrides.)
        const char *env_b8f = getenv("DSARHO_SCHUR_B8_FUSE");
        uint32_t fuse_k = env_b8f ? (uint32_t)atoi(env_b8f) : 3u;
        if (fuse_k < 1u) fuse_k = 1u;
        if (fuse_k > 4u) fuse_k = 4u;
        for (uint32_t sa = 1u; sa < num_stripes; sa += fuse_k) {
            uint32_t sb = (fuse_k >= 2u && sa + 1u < num_stripes) ? (sa + 1u) : 0xFFFFFFFFu;
            uint32_t sc = (fuse_k >= 3u && sa + 2u < num_stripes) ? (sa + 2u) : 0xFFFFFFFFu;
            uint32_t sd = (fuse_k >= 4u && sa + 3u < num_stripes) ? (sa + 3u) : 0xFFFFFFFFu;
            SchurStripeParamsHost sp = { 0u, n_rows, sa, sb, n_rows + 1u, sign_neg, sc, sd };
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_rows * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
        return;
    }

    uint32_t rem_stripes = num_stripes - 1u;
    uint32_t num_pairs = (rem_stripes + 1u) / 2u;
    static int s_stripe_mode = -1;
    if (s_stripe_mode < 0) {
        const char *env = getenv("DSARHO_SCHUR_STRIPE_MODE");
        s_stripe_mode = env ? atoi(env) : 1; // default 1 = Pair-Outer 1D (test 0=2D-Snake, 1=Pair-Outer, 2=Single-Stripe)
    }
    if (s_stripe_mode == 2) {
        // Mode 2: Single-Stripe 1D (20.9 MB working set/stripe, zero SLC pressure)
        for (uint32_t sa = 1u; sa < num_stripes; sa++) {
            SchurStripeParamsHost sp = { 0u, n_rows, sa, 0xFFFFFFFFu, n_rows + 1u, sign_neg, 0xFFFFFFFFu, 0xFFFFFFFFu };
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_rows * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
        return;
    }
    if (s_stripe_mode == 1 || num_pairs == 1u) {
        // Mode 1: Pair-Outer 1D (fused 2-stripe pairs, zero pair-switch SLC thrashing!)
        for (uint32_t pidx = 0u; pidx < num_pairs; pidx++) {
            uint32_t sa = 1u + pidx * 2u;
            uint32_t sb = (sa + 1u < num_stripes) ? (sa + 1u) : 0xFFFFFFFFu;
            SchurStripeParamsHost sp = { 0u, n_rows, sa, sb, n_rows + 1u, sign_neg, 0xFFFFFFFFu, 0xFFFFFFFFu };
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_rows * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
        return;
    }
    const uint32_t row_tile_h = 16384u;
    uint32_t num_rt = (n_rows + row_tile_h - 1u) / row_tile_h;
    for (uint32_t rt = 0u; rt < num_rt; rt++) {
        uint32_t rs = rt * row_tile_h;
        uint32_t re = rs + row_tile_h;
        if (re > n_rows) re = n_rows;
        bool rev = ((rt & 1u) != 0u);
        for (uint32_t pi = 0u; pi < num_pairs; pi++) {
            uint32_t pidx = rev ? (num_pairs - 1u - pi) : pi;
            uint32_t sa = 1u + pidx * 2u;
            uint32_t sb = (sa + 1u < num_stripes) ? (sa + 1u) : 0xFFFFFFFFu;
            SchurStripeParamsHost sp = { rs, re, sa, sb, n_rows + 1u, sign_neg, 0xFFFFFFFFu, 0xFFFFFFFFu };
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(re - rs) * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
    }
}

// Round 14 Step 2 + Round 15 Steps 3 & 5: Unified helper for `v_out = A11 * v_in - A12 * u_buf`
// supporting Block-16 & Block-32 (`b_width`) and Tiered `FR5 + FR3` (`num_fr3_groups`)!
static void encode_soa20_a11_sub_a12(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_fr1b_set,
    id<MTLComputePipelineState> pso_sub,
    id<MTLComputePipelineState> pso_a11_sub_a12,
    id<MTLComputePipelineState> pso_stripe_add,
    id<MTLComputePipelineState> pso_stripe_dual,
    SchurBlockParamsHost *prm,
    void *const *a11_bufs,
    uint32_t a11_stripes,
    id<MTLBuffer> b_a11_fd,
    id<MTLBuffer> b_a11_f3o,
    id<MTLBuffer> b_a11_f3t,
    void *const *a12_bufs,
    uint32_t a12_stripes,
    id<MTLBuffer> b_fr_tab,
    id<MTLBuffer> b_fr3_tab,
    id<MTLBuffer> v_in,
    id<MTLBuffer> b_u,
    id<MTLBuffer> v_out,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_fr3_groups,
    uint32_t b_width,
    MTLSize tg
) {
    static int s_fuse_mode = -1;
    if (s_fuse_mode < 0) {
        // Default 0 = lean unfused (beats 20-buffer fused by +4-8% on Apple7!);
        // 1 = fused A11_s0-A12_s0 (N52); 2 = u-Hot ordering (-A12 while u is SLC-hot, then +A11)!
        const char *env_f = getenv("DSARHO_SCHUR_FUSE");
        const char *env_u = getenv("DSARHO_SCHUR_U_HOT");
        if (env_u != NULL && env_u[0] == '1') {
            s_fuse_mode = 2;
        } else if (env_f != NULL && env_f[0] == '1') {
            s_fuse_mode = 1;
        } else {
            s_fuse_mode = 0;
        }
    }

    if (s_fuse_mode == 2 && k_dim > 0u) {
        prm->n_rows = n1;
        prm->w_start = 1u; // set_neg_mode: v_out = -(A12_s0 + A12_oth) * u
        prm->w_end = n1;
        [enc setComputePipelineState:pso_sub];
        [enc setBytes:prm length:sizeof(*prm) atIndex:0];
        for (int i = 0; i < 7; i++) {
            [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBuffer:b_u offset:0 atIndex:8];
        [enc setBuffer:v_out offset:0 atIndex:9];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
        encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a12_bufs, b_u, v_out, n1, a12_stripes, 1u, b_width, tg);

        prm->n_rows = n1;
        prm->w_start = num_fr_groups | 0x80000000u; // add_mode: v_out += (A11_fr + A11_fr3 + A11_s0 + A11_oth) * v_in
        prm->w_end = num_fr3_groups;
        [enc setComputePipelineState:pso_fr1b_set];
        [enc setBytes:prm length:sizeof(*prm) atIndex:0];
        for (int i = 0; i < 7; i++) {
            [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBuffer:v_in offset:0 atIndex:8];
        [enc setBuffer:v_out offset:0 atIndex:9];
        [enc setBuffer:b_a11_fd offset:0 atIndex:10];
        [enc setBuffer:b_fr_tab offset:0 atIndex:11];
        [enc setBuffer:b_a11_f3o offset:0 atIndex:12];
        [enc setBuffer:b_a11_f3t offset:0 atIndex:13];
        [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
        encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a11_bufs, v_in, v_out, n1, a11_stripes, 0u, b_width, tg);
        return;
    }

    if (s_fuse_mode == 0 || pso_a11_sub_a12 == nil) {
        // Default lean unfused path (100% Apple7 occupancy, beats 20-buffer fused kernel by +4-8%!)
        prm->n_rows = n1;
        prm->w_start = num_fr_groups;
        prm->w_end = num_fr3_groups;
        [enc setComputePipelineState:pso_fr1b_set];
        [enc setBytes:prm length:sizeof(*prm) atIndex:0];
        for (int i = 0; i < 7; i++) {
            [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBuffer:v_in offset:0 atIndex:8];
        [enc setBuffer:v_out offset:0 atIndex:9];
        [enc setBuffer:b_a11_fd offset:0 atIndex:10];
        [enc setBuffer:b_fr_tab offset:0 atIndex:11];
        [enc setBuffer:b_a11_f3o offset:0 atIndex:12];
        [enc setBuffer:b_a11_f3t offset:0 atIndex:13];
        [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
        encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a11_bufs, v_in, v_out, n1, a11_stripes, 0u, b_width, tg);
        if (k_dim > 0u) {
            prm->n_rows = n1;
            prm->w_start = 0u;
            prm->w_end = n1;
            [enc setComputePipelineState:pso_sub];
            [enc setBytes:prm length:sizeof(*prm) atIndex:0];
            for (int i = 0; i < 7; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:b_u offset:0 atIndex:8];
            [enc setBuffer:v_out offset:0 atIndex:9];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
            encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a12_bufs, b_u, v_out, n1, a12_stripes, 1u, b_width, tg);
        }
        return;
    }

    // Fused pass 1: v_out = (A11_1B_FR5 + A11_FR3 + A11_s0 + A11_oth)*v_in - (A12_s0 + A12_oth)*u_buf!
    prm->n_rows = n1;
    prm->w_start = num_fr_groups;
    prm->w_end = ((k_dim > 0u) ? 1u : 0u) | ((num_fr3_groups > 0u) ? 2u : 0u);
    [enc setComputePipelineState:pso_a11_sub_a12];
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    for (int i = 0; i < 7; i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
    }
    [enc setBuffer:b_a11_fd offset:0 atIndex:8];
    [enc setBuffer:b_fr_tab offset:0 atIndex:9];
    for (int i = 0; i < 7; i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(10 + i)];
    }
    [enc setBuffer:v_in offset:0 atIndex:17];
    [enc setBuffer:b_u offset:0 atIndex:18];
    [enc setBuffer:v_out offset:0 atIndex:19];
    [enc setBuffer:b_a11_f3o offset:0 atIndex:20];
    [enc setBuffer:b_a11_f3t offset:0 atIndex:21];
    [enc setBuffer:b_fr3_tab offset:0 atIndex:22];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];

    uint32_t rem11 = (a11_stripes > 1u) ? (a11_stripes - 1u) : 0u;
    uint32_t rem12 = (k_dim > 0u && a12_stripes > 1u) ? (a12_stripes - 1u) : 0u;
    uint32_t s11_limit = a11_stripes;
    uint32_t s12_limit = (k_dim > 0u) ? a12_stripes : 1u;

    if ((rem11 & 1u) == 1u && (rem12 & 1u) == 1u && pso_stripe_dual != nil) {
        uint32_t last11 = a11_stripes - 1u;
        uint32_t last12 = a12_stripes - 1u;
        s11_limit -= 1u;
        s12_limit -= 1u;
        [enc setComputePipelineState:pso_stripe_dual];
        [enc setBytes:prm length:sizeof(*prm) atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[0] offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[1] offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[2] offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[3] offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[0] offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[1] offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[2] offset:0 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[3] offset:0 atIndex:8];
        [enc setBuffer:v_in offset:0 atIndex:9];
        [enc setBuffer:b_u offset:0 atIndex:10];
        [enc setBuffer:v_out offset:0 atIndex:11];
        SchurStripeParamsHost sp = { 0u, n1, last11, last12, n1 + 1u, 0u, 0u, 0u };
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
    }

    encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a11_bufs, v_in, v_out, n1, s11_limit, 0u, b_width, tg);
    if (k_dim > 0u) {
        encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a12_bufs, b_u, v_out, n1, s12_limit, 1u, b_width, tg);
    }
}

// Round 16 Step 5: Stripe-Coalesced `[A11; A21] * v_in`!
// Reads `FR5`, `FR3`, and every 2-stripe pair of `v_in` from DRAM ONCE for BOTH `A11` and `A21`
// BEFORE `L22/U22` evicts `v_in`, cutting `v_in` DRAM reads in HALF AND keeping `u_buf` SLC-hot
// straight into `L22/U22` and `-A12 * u_buf`!
static void encode_soa20_coalesced_a11_a21(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_fr1b_set,
    id<MTLComputePipelineState> pso_stripe_add,
    SchurBlockParamsHost *prm,
    void *const *a11_bufs,
    uint32_t a11_stripes,
    id<MTLBuffer> b_a11_fd,
    id<MTLBuffer> b_a11_f3o,
    id<MTLBuffer> b_a11_f3t,
    void *const *a21_bufs,
    uint32_t a21_stripes,
    id<MTLBuffer> b_a21_fd,
    id<MTLBuffer> b_a21_f3o,
    id<MTLBuffer> b_a21_f3t,
    id<MTLBuffer> b_fr_tab,
    id<MTLBuffer> b_fr3_tab,
    id<MTLBuffer> v_in,
    id<MTLBuffer> v_out,
    id<MTLBuffer> b_u,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_fr3_groups,
    uint32_t b_width,
    MTLSize tg
) {
    // Pass 0: Stripe 0 + 1B-FR5 + Sparse-u16 FR3 (shared L2/SLC `FR5/FR3/v_in[0]`!)
    [enc setComputePipelineState:pso_fr1b_set];
    prm->n_rows = n1;
    prm->w_start = num_fr_groups;
    prm->w_end = num_fr3_groups;
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    for (int i = 0; i < 7; i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
    }
    [enc setBuffer:v_in offset:0 atIndex:8];
    [enc setBuffer:v_out offset:0 atIndex:9];
    [enc setBuffer:b_a11_fd offset:0 atIndex:10];
    [enc setBuffer:b_fr_tab offset:0 atIndex:11];
    [enc setBuffer:b_a11_f3o offset:0 atIndex:12];
    [enc setBuffer:b_a11_f3t offset:0 atIndex:13];
    [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];

    if (k_dim > 0u) {
        prm->n_rows = k_dim;
        [enc setBytes:prm length:sizeof(*prm) atIndex:0];
        for (int i = 0; i < 7; i++) {
            [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBuffer:b_u offset:0 atIndex:9];
        [enc setBuffer:b_a21_fd offset:0 atIndex:10];
        [enc setBuffer:b_a21_f3o offset:0 atIndex:12];
        [enc setBuffer:b_a21_f3t offset:0 atIndex:13];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * b_width, 1, 1) threadsPerThreadgroup:tg];
    }

    // Passes 1..P: Interleaved Pair-Outer Stripes `(sa, sb)` on `A11` then IMMEDIATELY `A21`!
    uint32_t max_stripes = a11_stripes;
    if (k_dim > 0u && a21_stripes > max_stripes) max_stripes = a21_stripes;
    if (max_stripes <= 1u) return;

    [enc setComputePipelineState:pso_stripe_add];
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    [enc setBuffer:v_in offset:0 atIndex:5];

    const char *env_sm = getenv("DSARHO_SCHUR_STRIPE_MODE");
    int smode = env_sm ? atoi(env_sm) : 1;
    uint32_t step_s = (smode == 2) ? 1u : 2u;
    for (uint32_t sa = 1u; sa < max_stripes; sa += step_s) {
        if (sa < a11_stripes) {
            uint32_t sb11 = (step_s == 2u && sa + 1u < a11_stripes) ? (sa + 1u) : 0xFFFFFFFFu;
            for (int i = 0; i < 4; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:v_out offset:0 atIndex:6];
            SchurStripeParamsHost sp11 = { 0u, n1, sa, sb11, n1 + 1u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu };
            [enc setBytes:&sp11 length:sizeof(sp11) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
        if (k_dim > 0u && sa < a21_stripes) {
            uint32_t sb21 = (step_s == 2u && sa + 1u < a21_stripes) ? (sa + 1u) : 0xFFFFFFFFu;
            for (int i = 0; i < 4; i++) {
                [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
            [enc setBuffer:b_u offset:0 atIndex:6];
            SchurStripeParamsHost sp21 = { 0u, k_dim, sa, sb21, k_dim + 1u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu };
            [enc setBytes:&sp21 length:sizeof(sp21) atIndex:7];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * b_width, 1, 1) threadsPerThreadgroup:tg];
        }
    }
}

static void encode_soa20_sub_a12_only(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_sub,
    id<MTLComputePipelineState> pso_stripe_add,
    SchurBlockParamsHost *prm,
    void *const *a12_bufs,
    uint32_t a12_stripes,
    id<MTLBuffer> b_u,
    id<MTLBuffer> v_out,
    uint32_t n1,
    uint32_t b_width,
    MTLSize tg
) {
    prm->n_rows = n1;
    prm->w_start = 0u;
    prm->w_end = n1;
    [enc setComputePipelineState:pso_sub];
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    for (int i = 0; i < 7; i++) {
        [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
    }
    [enc setBuffer:b_u offset:0 atIndex:8];
    [enc setBuffer:v_out offset:0 atIndex:9];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
    encode_soa20_snake_stripes(enc, pso_stripe_add, prm, a12_bufs, b_u, v_out, n1, a12_stripes, 1u, b_width, tg);
}

// Round 13 Step 5B + Round 14 Step 2 + Round 15 Steps 3 & 5: Single-MTLCommandBuffer Unified Row-SoA 20B
// + 1B-FR5 + Sparse-u16 FR3 + Block-16/32 Schur!
int dsarho_mtl_run_block16_schur_soa20_steps(
    void *ctx_ptr,
    void *pso_fr_build_ptr,
    void *pso_fr3_build_ptr,
    void *pso_fr1b_set_ptr,
    void *pso_stripe_add_ptr,
    void *pso_l22_wave_ptr,
    void *pso_sub_a12_ptr,
    void *pso_a11_sub_a12_ptr,
    void *pso_stripe_dual_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs, // 7 bufs (u16 striped pos1/neg1 + u32 oth)
    uint32_t a11_stripes,
    void *a11_fr_dense_ptr,
    void *a11_fr3_off_ptr,
    void *a11_fr3_tok_ptr,
    void *const *a12_bufs, // 7 bufs (u16 striped pos1/neg1 + u32 oth)
    uint32_t a12_stripes,
    void *const *a21_bufs, // 7 bufs (u16 striped pos1/neg1 + u32 oth)
    uint32_t a21_stripes,
    void *a21_fr_dense_ptr,
    void *a21_fr3_off_ptr,
    void *a21_fr3_tok_ptr,
    void *const *l22_bufs, // 7 bufs (u32 pos1/neg1/oth)
    void *buf_diag_kind_ptr,
    void *buf_diag_inv_ptr,
    void *buf_fr_tab_ptr,
    void *buf_fr3_tab_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_fr3_groups,
    uint32_t b_width,
    uint32_t num_waves,
    const uint32_t *wave_starts,
    const uint32_t *wave_ends,
    uint32_t num_steps
) {
    if (!ctx_ptr || !pso_fr_build_ptr || !pso_fr1b_set_ptr || !pso_stripe_add_ptr || !pso_l22_wave_ptr || !pso_sub_a12_ptr) {
        return 0;
    }
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_fr_build = (__bridge id<MTLComputePipelineState>)pso_fr_build_ptr;
        id<MTLComputePipelineState> pso_fr3_build = pso_fr3_build_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_fr3_build_ptr : nil;
        id<MTLComputePipelineState> pso_fr1b_set = (__bridge id<MTLComputePipelineState>)pso_fr1b_set_ptr;
        id<MTLComputePipelineState> pso_stripe_add = (__bridge id<MTLComputePipelineState>)pso_stripe_add_ptr;
        id<MTLComputePipelineState> pso_wave = (__bridge id<MTLComputePipelineState>)pso_l22_wave_ptr;
        id<MTLComputePipelineState> pso_sub = (__bridge id<MTLComputePipelineState>)pso_sub_a12_ptr;
        id<MTLComputePipelineState> pso_a11_sub_a12 = pso_a11_sub_a12_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_a11_sub_a12_ptr : nil;
        id<MTLComputePipelineState> pso_stripe_dual = pso_stripe_dual_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_stripe_dual_ptr : nil;

        id<MTLBuffer> b_diag = (__bridge id<MTLBuffer>)buf_diag_kind_ptr;
        id<MTLBuffer> b_dinv = (__bridge id<MTLBuffer>)buf_diag_inv_ptr;
        id<MTLBuffer> b_fr_tab = (__bridge id<MTLBuffer>)buf_fr_tab_ptr;
        id<MTLBuffer> b_fr3_tab = (__bridge id<MTLBuffer>)buf_fr3_tab_ptr;
        id<MTLBuffer> b_a11_fd = (__bridge id<MTLBuffer>)a11_fr_dense_ptr;
        id<MTLBuffer> b_a11_f3o = (__bridge id<MTLBuffer>)a11_fr3_off_ptr;
        id<MTLBuffer> b_a11_f3t = (__bridge id<MTLBuffer>)a11_fr3_tok_ptr;
        id<MTLBuffer> b_a21_fd = (__bridge id<MTLBuffer>)a21_fr_dense_ptr;
        id<MTLBuffer> b_a21_f3o = (__bridge id<MTLBuffer>)a21_fr3_off_ptr;
        id<MTLBuffer> b_a21_f3t = (__bridge id<MTLBuffer>)a21_fr3_tok_ptr;
        id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)buf_v0_ptr;
        id<MTLBuffer> b_v1 = (__bridge id<MTLBuffer>)buf_v1_ptr;
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;

        SchurBlockParamsHost prm;
        memset(&prm, 0, sizeof(prm));
        for (int i = 0; i < 5; i++) {
            prm.q[i] = q5[i];
            prm.r_32_mont[i] = r32m5[i];
        }
        if (q5[4] != 0u) {
            uint32_t lz = (uint32_t)__builtin_clz(q5[4]);
            uint32_t q_top = (lz == 0u) ? q5[4] : ((q5[4] << lz) | (q5[3] >> (32u - lz)));
            prm.q[5] = (uint32_t)((1ULL << 63) / ((uint64_t)q_top + 1ULL));
            prm.q[6] = lz;
        }
        prm.q_inv32 = q_inv32;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(256, 1, 1);

        const char *env_co = getenv("DSARHO_SCHUR_COALESCE");
        const char *env_f = getenv("DSARHO_SCHUR_FUSE");
        const char *env_u = getenv("DSARHO_SCHUR_U_HOT");
        // Default OFF (N57: interleaving A11+A21 evicts v_out across L22/U22 waves on 48MB SLC!)
        int use_coalesce = (env_co && env_co[0] == '1')
            && !(env_f && env_f[0] == '1')
            && !(env_u && env_u[0] == '1');

        for (uint32_t step = 0u; step < num_steps; step++) {
            id<MTLBuffer> v_in = ((step & 1u) == 0u) ? b_v0 : b_v1;
            id<MTLBuffer> v_out = ((step & 1u) == 0u) ? b_v1 : b_v0;

            // 0a. Build shared Row-SoA 20B FR5 table ONCE per step!
            if (num_fr_groups > 0u) {
                prm.w_start = num_fr_groups;
                prm.w_end = 0u;
                [enc setComputePipelineState:pso_fr_build];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:v_in offset:0 atIndex:1];
                [enc setBuffer:b_fr_tab offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr_groups * 121u * b_width, 1, 1) threadsPerThreadgroup:tg];
            }

            // 0b. Build shared Row-SoA 20B Tier-2 FR3 table ONCE per step!
            if (num_fr3_groups > 0u && pso_fr3_build != nil) {
                prm.w_start = num_fr3_groups;
                prm.w_end = num_fr_groups * 5u;
                [enc setComputePipelineState:pso_fr3_build];
                [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                [enc setBuffer:v_in offset:0 atIndex:1];
                [enc setBuffer:b_fr3_tab offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr3_groups * 13u * b_width, 1, 1) threadsPerThreadgroup:tg];
            }

            if (use_coalesce) {
                // 1. Coalesced `v_out = A11 * v_in` & `u = A21 * v_in` (reads `v_in` ONCE per stripe!)
                encode_soa20_coalesced_a11_a21(
                    enc, pso_fr1b_set, pso_stripe_add, &prm,
                    a11_bufs, a11_stripes, b_a11_fd, b_a11_f3o, b_a11_f3t,
                    a21_bufs, a21_stripes, b_a21_fd, b_a21_f3o, b_a21_f3t,
                    b_fr_tab, b_fr3_tab, v_in, v_out, b_u,
                    n1, k_dim, num_fr_groups, num_fr3_groups, b_width, tg
                );
                if (k_dim > 0u) {
                    // 2. Parallel L22 DAG wavefronts in Row-SoA 20B (while `u` is SLC-hot!)
                    [enc setComputePipelineState:pso_wave];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:b_diag offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_dinv offset:0 atIndex:10];
                    for (uint32_t w = 0u; w < num_waves; w++) {
                        uint32_t ws = wave_starts[w];
                        uint32_t we = wave_ends[w];
                        if (we <= ws) continue;
                        prm.n_rows = k_dim;
                        prm.w_start = ws;
                        prm.w_end = we;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * b_width, 1, 1) threadsPerThreadgroup:tg];
                    }
                    // 3. Immediately `v_out -= A12 * u` while `u` is STILL SLC-hot from L22!
                    encode_soa20_sub_a12_only(enc, pso_sub, pso_stripe_add, &prm, a12_bufs, a12_stripes, b_u, v_out, n1, b_width, tg);
                }
            } else {
                // Legacy non-coalesced schedule (A21 -> L22 -> A11 - A12)
                if (k_dim > 0u) {
                    prm.n_rows = k_dim;
                    prm.w_start = num_fr_groups;
                    prm.w_end = num_fr3_groups;
                    [enc setComputePipelineState:pso_fr1b_set];
                    [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:v_in offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_a21_fd offset:0 atIndex:10];
                    [enc setBuffer:b_fr_tab offset:0 atIndex:11];
                    [enc setBuffer:b_a21_f3o offset:0 atIndex:12];
                    [enc setBuffer:b_a21_f3t offset:0 atIndex:13];
                    [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * b_width, 1, 1) threadsPerThreadgroup:tg];

                    encode_soa20_snake_stripes(enc, pso_stripe_add, &prm, a21_bufs, v_in, b_u, k_dim, a21_stripes, 0u, b_width, tg);

                    [enc setComputePipelineState:pso_wave];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:b_diag offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_dinv offset:0 atIndex:10];
                    for (uint32_t w = 0u; w < num_waves; w++) {
                        uint32_t ws = wave_starts[w];
                        uint32_t we = wave_ends[w];
                        if (we <= ws) continue;
                        prm.n_rows = k_dim;
                        prm.w_start = ws;
                        prm.w_end = we;
                        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * b_width, 1, 1) threadsPerThreadgroup:tg];
                    }
                }
                encode_soa20_a11_sub_a12(
                    enc, pso_fr1b_set, pso_sub, pso_a11_sub_a12, pso_stripe_add, pso_stripe_dual,
                    &prm, a11_bufs, a11_stripes, b_a11_fd, b_a11_f3o, b_a11_f3t, a12_bufs, a12_stripes,
                    b_fr_tab, b_fr3_tab, v_in, b_u, v_out, n1, k_dim, num_fr_groups, num_fr3_groups, b_width, tg
                );
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

typedef struct {
    uint32_t row_start;
    uint32_t row_end;
    uint32_t stripe_a;
    uint32_t stripe_b; // 0xFFFFFFFFu = unused
    uint32_t stripe_c; // 0xFFFFFFFFu = unused
    uint32_t _pad;
} SchurDcsrGroupHost;

typedef struct {
    void *buf_rows;
    void *buf_pcol;
    void *buf_ncol;
    const SchurDcsrGroupHost *groups;
    uint32_t num_groups;
    uint32_t _pad;
} SchurDcsrMatHost;

static void encode_soa20_dcsr3_stripes(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_dcsr3,
    const SchurBlockParamsHost *prm,
    const SchurDcsrMatHost *dcsr,
    id<MTLBuffer> x_in,
    id<MTLBuffer> y_out,
    uint32_t sign_neg,
    uint32_t b_width,
    MTLSize tg
) {
    if (!pso_dcsr3 || !dcsr || dcsr->num_groups == 0u || !dcsr->groups) return;
    [enc setComputePipelineState:pso_dcsr3];
    [enc setBytes:prm length:sizeof(*prm) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dcsr->buf_rows offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)dcsr->buf_pcol offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dcsr->buf_ncol offset:0 atIndex:3];
    [enc setBuffer:x_in offset:0 atIndex:4];
    [enc setBuffer:y_out offset:0 atIndex:5];
    for (uint32_t g = 0u; g < dcsr->num_groups; g++) {
        SchurDcsrGroupHost gr = dcsr->groups[g];
        if (gr.row_end <= gr.row_start) continue;
        SchurStripeParamsHost sp = {
            gr.row_start, gr.row_end, gr.stripe_a, gr.stripe_b, 0u, sign_neg, gr.stripe_c, 0xFFFFFFFFu
        };
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(gr.row_end - gr.row_start) * b_width, 1, 1)
            threadsPerThreadgroup:tg];
    }
}

typedef struct {
    uint32_t mode;          // 0 = raw steps, 1 = Sym Krylov, 2 = Multi-Cand Horner, 3 = Asym +-1U Krylov
    uint32_t seq_or_steps;  // num_steps (mode 0), seq_len (mode 1/3), total_horner_steps (mode 2)
    uint32_t u_or_kv;       // u_k (mode 1), k_v (mode 2), m_rows (mode 3)
    uint32_t chunk_steps;   // steps per MTLCommandBuffer (0 => 256)
    uint32_t horner_b_tot;  // total V cols in Horner (0 => b_width)
    uint32_t _pad0;
    void *pso_diag_scale;
    void *buf_diag_mont;
    void *pso_sample_u;
    void *buf_u_rows;
    void *buf_u_vals;
    void *buf_seq_out;
    void *pso_horner_add;
    void *buf_v_rows;
    void *buf_f_all;
    void *pso_stripe_dcsr3;
    SchurDcsrMatHost dcsr_a11;
    SchurDcsrMatHost dcsr_a12;
    SchurDcsrMatHost dcsr_a21;
} SparseLuBwExtraHost;

// Round 14 Step 2 + Round 15 Steps 3 & 5 + Round 17 Step 7: Unified Production Native Row-SoA 20B
// (Block-8/16/32!) + 1B-FR5 + Tier-2 Sparse-u16 FR3 + Column-Pair CSE + u16 Stripes Sparse-LU (`L22 * U22`)!
int dsarho_mtl_run_block16_sparse_lu_soa20_bw(
    void *ctx_ptr,
    void *pso_fr_build_ptr,
    void *pso_fr3_build_ptr,
    void *pso_fr1b_set_ptr,
    void *pso_stripe_add_ptr,
    void *pso_lu_wave_ptr,
    void *pso_l22_unit_wave_ptr,
    void *pso_sub_a12_ptr,
    void *pso_a11_sub_a12_ptr,
    void *pso_stripe_dual_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs,
    uint32_t a11_stripes,
    void *a11_fr_dense_ptr,
    void *a11_fr3_off_ptr,
    void *a11_fr3_tok_ptr,
    void *const *a12_bufs,
    uint32_t a12_stripes,
    void *const *a21_bufs,
    uint32_t a21_stripes,
    void *a21_fr_dense_ptr,
    void *a21_fr3_off_ptr,
    void *a21_fr3_tok_ptr,
    void *const *l22_bufs,
    void *buf_l_diag_kind_ptr,
    void *buf_l_diag_inv_ptr,
    void *buf_l_wave_rows_ptr,
    uint32_t num_l_waves,
    const uint32_t *l_wave_starts,
    const uint32_t *l_wave_ends,
    void *const *u22_bufs,
    void *buf_u_diag_kind_ptr,
    void *buf_u_diag_inv_ptr,
    void *buf_u_wave_rows_ptr,
    uint32_t num_u_waves,
    const uint32_t *u_wave_starts,
    const uint32_t *u_wave_ends,
    void *buf_fr_tab_ptr,
    void *buf_fr3_tab_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_fr3_groups,
    uint32_t b_width,
    uint32_t num_steps,
    void *pso_cse_build_ptr,
    void *buf_cse_pairs_ptr,
    uint32_t num_cse_pairs,
    const SparseLuBwExtraHost *extra
) {
    if (!ctx_ptr || !pso_fr_build_ptr || !pso_fr1b_set_ptr || !pso_stripe_add_ptr || !pso_lu_wave_ptr || !pso_sub_a12_ptr) {
        return 0;
    }
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_fr_build = (__bridge id<MTLComputePipelineState>)pso_fr_build_ptr;
        id<MTLComputePipelineState> pso_fr3_build = pso_fr3_build_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_fr3_build_ptr : nil;
        id<MTLComputePipelineState> pso_cse_build = pso_cse_build_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_cse_build_ptr : nil;
        id<MTLComputePipelineState> pso_fr1b_set = (__bridge id<MTLComputePipelineState>)pso_fr1b_set_ptr;
        id<MTLComputePipelineState> pso_stripe_add = (__bridge id<MTLComputePipelineState>)pso_stripe_add_ptr;
        id<MTLComputePipelineState> pso_lu_wave = (__bridge id<MTLComputePipelineState>)pso_lu_wave_ptr;
        id<MTLComputePipelineState> pso_l22_unit = pso_l22_unit_wave_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_l22_unit_wave_ptr : nil;
        id<MTLComputePipelineState> pso_sub = (__bridge id<MTLComputePipelineState>)pso_sub_a12_ptr;
        id<MTLComputePipelineState> pso_a11_sub_a12 = pso_a11_sub_a12_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_a11_sub_a12_ptr : nil;
        id<MTLComputePipelineState> pso_stripe_dual = pso_stripe_dual_ptr
            ? (__bridge id<MTLComputePipelineState>)pso_stripe_dual_ptr : nil;

        id<MTLComputePipelineState> pso_diag_scale = (extra && extra->pso_diag_scale)
            ? (__bridge id<MTLComputePipelineState>)extra->pso_diag_scale : nil;
        id<MTLBuffer> b_diag_mont = (extra && extra->buf_diag_mont)
            ? (__bridge id<MTLBuffer>)extra->buf_diag_mont : nil;
        id<MTLComputePipelineState> pso_sample_u = (extra && extra->pso_sample_u)
            ? (__bridge id<MTLComputePipelineState>)extra->pso_sample_u : nil;
        id<MTLBuffer> b_u_rows = (extra && extra->buf_u_rows)
            ? (__bridge id<MTLBuffer>)extra->buf_u_rows : nil;
        id<MTLBuffer> b_u_vals = (extra && extra->buf_u_vals)
            ? (__bridge id<MTLBuffer>)extra->buf_u_vals : nil;
        id<MTLBuffer> b_seq_out = (extra && extra->buf_seq_out)
            ? (__bridge id<MTLBuffer>)extra->buf_seq_out : nil;
        id<MTLComputePipelineState> pso_horner_add = (extra && extra->pso_horner_add)
            ? (__bridge id<MTLComputePipelineState>)extra->pso_horner_add : nil;
        id<MTLBuffer> b_v_rows = (extra && extra->buf_v_rows)
            ? (__bridge id<MTLBuffer>)extra->buf_v_rows : nil;
        id<MTLBuffer> b_f_all = (extra && extra->buf_f_all)
            ? (__bridge id<MTLBuffer>)extra->buf_f_all : nil;
        id<MTLComputePipelineState> pso_stripe_dcsr3 = (extra && extra->pso_stripe_dcsr3)
            ? (__bridge id<MTLComputePipelineState>)extra->pso_stripe_dcsr3 : nil;
        const SchurDcsrMatHost *dcsr_a11 = (extra && pso_stripe_dcsr3 != nil && extra->dcsr_a11.num_groups > 0u)
            ? &extra->dcsr_a11 : NULL;
        const SchurDcsrMatHost *dcsr_a12 = (extra && pso_stripe_dcsr3 != nil && extra->dcsr_a12.num_groups > 0u)
            ? &extra->dcsr_a12 : NULL;
        const SchurDcsrMatHost *dcsr_a21 = (extra && pso_stripe_dcsr3 != nil && extra->dcsr_a21.num_groups > 0u)
            ? &extra->dcsr_a21 : NULL;
        int has_any_dcsr = (dcsr_a11 != NULL || dcsr_a12 != NULL || dcsr_a21 != NULL);

        id<MTLBuffer> b_l_diag = (__bridge id<MTLBuffer>)buf_l_diag_kind_ptr;
        id<MTLBuffer> b_l_dinv = (__bridge id<MTLBuffer>)buf_l_diag_inv_ptr;
        id<MTLBuffer> b_l_wrows = (__bridge id<MTLBuffer>)buf_l_wave_rows_ptr;
        id<MTLBuffer> b_u_diag = (__bridge id<MTLBuffer>)buf_u_diag_kind_ptr;
        id<MTLBuffer> b_u_dinv = (__bridge id<MTLBuffer>)buf_u_diag_inv_ptr;
        id<MTLBuffer> b_u_wrows = (__bridge id<MTLBuffer>)buf_u_wave_rows_ptr;
        id<MTLBuffer> b_fr_tab = (__bridge id<MTLBuffer>)buf_fr_tab_ptr;
        id<MTLBuffer> b_fr3_tab = (__bridge id<MTLBuffer>)buf_fr3_tab_ptr;
        id<MTLBuffer> b_cse_pairs = buf_cse_pairs_ptr ? (__bridge id<MTLBuffer>)buf_cse_pairs_ptr : nil;
        id<MTLBuffer> b_a11_fd = (__bridge id<MTLBuffer>)a11_fr_dense_ptr;
        id<MTLBuffer> b_a11_f3o = (__bridge id<MTLBuffer>)a11_fr3_off_ptr;
        id<MTLBuffer> b_a11_f3t = (__bridge id<MTLBuffer>)a11_fr3_tok_ptr;
        id<MTLBuffer> b_a21_fd = (__bridge id<MTLBuffer>)a21_fr_dense_ptr;
        id<MTLBuffer> b_a21_f3o = (__bridge id<MTLBuffer>)a21_fr3_off_ptr;
        id<MTLBuffer> b_a21_f3t = (__bridge id<MTLBuffer>)a21_fr3_tok_ptr;
        id<MTLBuffer> b_v0 = (__bridge id<MTLBuffer>)buf_v0_ptr;
        id<MTLBuffer> b_v1 = (__bridge id<MTLBuffer>)buf_v1_ptr;
        id<MTLBuffer> b_u = (__bridge id<MTLBuffer>)buf_u_ptr;

        SchurBlockParamsHost prm;
        memset(&prm, 0, sizeof(prm));
        for (int i = 0; i < 5; i++) {
            prm.q[i] = q5[i];
            prm.r_32_mont[i] = r32m5[i];
        }
        if (q5[4] != 0u) {
            uint32_t lz = (uint32_t)__builtin_clz(q5[4]);
            uint32_t q_top = (lz == 0u) ? q5[4] : ((q5[4] << lz) | (q5[3] >> (32u - lz)));
            prm.q[5] = (uint32_t)((1ULL << 63) / ((uint64_t)q_top + 1ULL));
            prm.q[6] = lz;
        }
        prm.q_inv32 = q_inv32;

        MTLSize tg = MTLSizeMake(256, 1, 1);
        const char *env_co = getenv("DSARHO_SCHUR_COALESCE");
        const char *env_f = getenv("DSARHO_SCHUR_FUSE");
        const char *env_u = getenv("DSARHO_SCHUR_U_HOT");
        int use_coalesce = (env_co && env_co[0] == '1')
            && !(env_f && env_f[0] == '1')
            && !(env_u && env_u[0] == '1');
        uint32_t fr3_cse_flag = (num_fr3_groups > 0u || num_cse_pairs > 0u) ? 1u : 0u;

        void (^encode_one_step)(id<MTLComputeCommandEncoder>, id<MTLBuffer>, id<MTLBuffer>) =
            ^(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> v_in, id<MTLBuffer> v_out) {
                SchurBlockParamsHost lp = prm;
                if (num_fr_groups > 0u) {
                    lp.w_start = num_fr_groups;
                    lp.w_end = 0u;
                    [enc setComputePipelineState:pso_fr_build];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    [enc setBuffer:v_in offset:0 atIndex:1];
                    [enc setBuffer:b_fr_tab offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr_groups * 121u * b_width, 1, 1) threadsPerThreadgroup:tg];
                }
                if (num_fr3_groups > 0u && pso_fr3_build != nil) {
                    lp.w_start = num_fr3_groups;
                    lp.w_end = num_fr_groups * 5u;
                    [enc setComputePipelineState:pso_fr3_build];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    [enc setBuffer:v_in offset:0 atIndex:1];
                    [enc setBuffer:b_fr3_tab offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)num_fr3_groups * 13u * b_width, 1, 1) threadsPerThreadgroup:tg];
                }
                if (num_cse_pairs > 0u && pso_cse_build != nil && b_cse_pairs != nil) {
                    lp.w_start = num_cse_pairs;
                    lp.w_end = num_fr3_groups * 13u;
                    [enc setComputePipelineState:pso_cse_build];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    [enc setBuffer:v_in offset:0 atIndex:1];
                    [enc setBuffer:b_cse_pairs offset:0 atIndex:2];
                    [enc setBuffer:b_fr3_tab offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)num_cse_pairs * b_width, 1, 1) threadsPerThreadgroup:tg];
                }
                if (use_coalesce && !has_any_dcsr) {
                    encode_soa20_coalesced_a11_a21(
                        enc, pso_fr1b_set, pso_stripe_add, &lp,
                        a11_bufs, a11_stripes, b_a11_fd, b_a11_f3o, b_a11_f3t,
                        a21_bufs, a21_stripes, b_a21_fd, b_a21_f3o, b_a21_f3t,
                        b_fr_tab, b_fr3_tab, v_in, v_out, b_u,
                        n1, k_dim, num_fr_groups, fr3_cse_flag, b_width, tg
                    );
                } else if (k_dim > 0u) {
                    lp.n_rows = k_dim;
                    lp.w_start = num_fr_groups;
                    lp.w_end = fr3_cse_flag;
                    [enc setComputePipelineState:pso_fr1b_set];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)a21_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:v_in offset:0 atIndex:8];
                    [enc setBuffer:b_u offset:0 atIndex:9];
                    [enc setBuffer:b_a21_fd offset:0 atIndex:10];
                    [enc setBuffer:b_fr_tab offset:0 atIndex:11];
                    [enc setBuffer:b_a21_f3o offset:0 atIndex:12];
                    [enc setBuffer:b_a21_f3t offset:0 atIndex:13];
                    [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)k_dim * b_width, 1, 1) threadsPerThreadgroup:tg];

                    if (dcsr_a21 != NULL) {
                        encode_soa20_dcsr3_stripes(enc, pso_stripe_dcsr3, &lp, dcsr_a21, v_in, b_u, 0u, b_width, tg);
                    } else if (pso_stripe_dcsr3 == nil) {
                        encode_soa20_snake_stripes(enc, pso_stripe_add, &lp, a21_bufs, v_in, b_u, k_dim, a21_stripes, 0u, b_width, tg);
                    }
                }
                if (k_dim > 0u) {
                    if (num_l_waves > 0u) {
                        if (pso_l22_unit != nil) {
                            [enc setComputePipelineState:pso_l22_unit];
                            for (int i = 0; i < 7; i++) {
                                [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                            }
                            [enc setBuffer:b_u offset:0 atIndex:8];
                        } else {
                            [enc setComputePipelineState:pso_lu_wave];
                            for (int i = 0; i < 7; i++) {
                                [enc setBuffer:(__bridge id<MTLBuffer>)l22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                            }
                            [enc setBuffer:b_l_diag offset:0 atIndex:8];
                            [enc setBuffer:b_u offset:0 atIndex:9];
                            [enc setBuffer:b_l_dinv offset:0 atIndex:10];
                            [enc setBuffer:b_l_wrows offset:0 atIndex:11];
                        }
                        for (uint32_t w = 0u; w < num_l_waves; w++) {
                            uint32_t ws = l_wave_starts[w];
                            uint32_t we = l_wave_ends[w];
                            if (we <= ws) continue;
                            lp.n_rows = k_dim;
                            lp.w_start = ws;
                            lp.w_end = we;
                            [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                            [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * b_width, 1, 1) threadsPerThreadgroup:tg];
                        }
                    }
                    if (num_u_waves > 0u) {
                        [enc setComputePipelineState:pso_lu_wave];
                        for (int i = 0; i < 7; i++) {
                            [enc setBuffer:(__bridge id<MTLBuffer>)u22_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                        }
                        [enc setBuffer:b_u_diag offset:0 atIndex:8];
                        [enc setBuffer:b_u offset:0 atIndex:9];
                        [enc setBuffer:b_u_dinv offset:0 atIndex:10];
                        [enc setBuffer:b_u_wrows offset:0 atIndex:11];
                        for (uint32_t w = 0u; w < num_u_waves; w++) {
                            uint32_t ws = u_wave_starts[w];
                            uint32_t we = u_wave_ends[w];
                            if (we <= ws) continue;
                            lp.n_rows = k_dim;
                            lp.w_start = ws;
                            lp.w_end = we;
                            [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                            [enc dispatchThreads:MTLSizeMake((NSUInteger)(we - ws) * b_width, 1, 1) threadsPerThreadgroup:tg];
                        }
                    }
                }
                if (use_coalesce && !has_any_dcsr) {
                    if (k_dim > 0u) {
                        encode_soa20_sub_a12_only(enc, pso_sub, pso_stripe_add, &lp, a12_bufs, a12_stripes, b_u, v_out, n1, b_width, tg);
                    }
                } else if (pso_stripe_dcsr3 != nil) {
                    lp.n_rows = n1;
                    lp.w_start = num_fr_groups;
                    lp.w_end = fr3_cse_flag;
                    [enc setComputePipelineState:pso_fr1b_set];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    for (int i = 0; i < 7; i++) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)a11_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                    }
                    [enc setBuffer:v_in offset:0 atIndex:8];
                    [enc setBuffer:v_out offset:0 atIndex:9];
                    [enc setBuffer:b_a11_fd offset:0 atIndex:10];
                    [enc setBuffer:b_fr_tab offset:0 atIndex:11];
                    [enc setBuffer:b_a11_f3o offset:0 atIndex:12];
                    [enc setBuffer:b_a11_f3t offset:0 atIndex:13];
                    [enc setBuffer:b_fr3_tab offset:0 atIndex:14];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
                    if (dcsr_a11 != NULL) {
                        encode_soa20_dcsr3_stripes(enc, pso_stripe_dcsr3, &lp, dcsr_a11, v_in, v_out, 0u, b_width, tg);
                    }
                    if (k_dim > 0u) {
                        lp.n_rows = n1;
                        lp.w_start = 0u;
                        lp.w_end = n1;
                        [enc setComputePipelineState:pso_sub];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                        for (int i = 0; i < 7; i++) {
                            [enc setBuffer:(__bridge id<MTLBuffer>)a12_bufs[i] offset:0 atIndex:(NSUInteger)(1 + i)];
                        }
                        [enc setBuffer:b_u offset:0 atIndex:8];
                        [enc setBuffer:v_out offset:0 atIndex:9];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
                        if (dcsr_a12 != NULL) {
                            encode_soa20_dcsr3_stripes(enc, pso_stripe_dcsr3, &lp, dcsr_a12, b_u, v_out, 1u, b_width, tg);
                        }
                    }
                } else {
                    encode_soa20_a11_sub_a12(
                        enc, pso_fr1b_set, pso_sub, pso_a11_sub_a12, pso_stripe_add, pso_stripe_dual,
                        &lp, a11_bufs, a11_stripes, b_a11_fd, b_a11_f3o, b_a11_f3t, a12_bufs, a12_stripes,
                        b_fr_tab, b_fr3_tab, v_in, b_u, v_out, n1, k_dim, num_fr_groups, fr3_cse_flag, b_width, tg
                    );
                }
                if (pso_diag_scale != nil && b_diag_mont != nil) {
                    lp.n_rows = n1;
                    [enc setComputePipelineState:pso_diag_scale];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                    [enc setBuffer:b_diag_mont offset:0 atIndex:1];
                    [enc setBuffer:v_out offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)n1 * b_width, 1, 1) threadsPerThreadgroup:tg];
                }
            };

        uint32_t mode = extra ? extra->mode : 0u;
        uint32_t total = extra ? extra->seq_or_steps : num_steps;
        uint32_t chunk = (extra && extra->chunk_steps > 0u) ? extra->chunk_steps : 256u;

        if (mode == 0u) {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t step = 0u; step < total; step++) {
                id<MTLBuffer> v_in = ((step & 1u) == 0u) ? b_v0 : b_v1;
                id<MTLBuffer> v_out = ((step & 1u) == 0u) ? b_v1 : b_v0;
                encode_one_step(enc, v_in, v_out);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
        }

        if (mode == 1u) {
            if (!pso_sample_u || !b_u_rows || !b_u_vals || !b_seq_out) return 0;
            uint32_t u_k = extra->u_or_kv;
            MTLSize tg_u = MTLSizeMake((NSUInteger)(b_width * b_width), 1, 1);
            if (tg_u.width > 256) tg_u.width = 256;
            for (uint32_t c0 = 0u; c0 < total; c0 += chunk) {
                uint32_t c1 = c0 + chunk;
                if (c1 > total) c1 = total;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t s = c0; s < c1; s++) {
                        id<MTLBuffer> v_in = ((s & 1u) == 0u) ? b_v0 : b_v1;
                        id<MTLBuffer> v_cur = ((s & 1u) == 0u) ? b_v1 : b_v0;
                        encode_one_step(enc, v_in, v_cur);
                        SchurBlockParamsHost lp = prm;
                        lp.w_start = s;
                        lp.w_end = u_k;
                        [enc setComputePipelineState:pso_sample_u];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                        [enc setBuffer:b_u_rows offset:0 atIndex:1];
                        [enc setBuffer:b_u_vals offset:0 atIndex:2];
                        [enc setBuffer:v_cur offset:0 atIndex:3];
                        [enc setBuffer:b_seq_out offset:0 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)b_width * b_width, 1, 1) threadsPerThreadgroup:tg_u];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) return 0;
                }
            }
            return 1;
        }

        if (mode == 3u) {
            // Round 18 Item 4: Coppersmith Asymmetric `M > B` Zero-CIOS `±1` Sparse `U` Krylov!
            if (!pso_sample_u || !b_u_rows || !b_seq_out) return 0;
            uint32_t m_rows = extra->u_or_kv;
            NSUInteger u_threads = (NSUInteger)m_rows * b_width;
            MTLSize tg_u = MTLSizeMake(u_threads < 256 ? u_threads : 256, 1, 1);
            for (uint32_t c0 = 0u; c0 < total; c0 += chunk) {
                uint32_t c1 = c0 + chunk;
                if (c1 > total) c1 = total;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t s = c0; s < c1; s++) {
                        id<MTLBuffer> v_in = ((s & 1u) == 0u) ? b_v0 : b_v1;
                        id<MTLBuffer> v_cur = ((s & 1u) == 0u) ? b_v1 : b_v0;
                        encode_one_step(enc, v_in, v_cur);
                        SchurBlockParamsHost lp = prm;
                        lp.w_start = s;
                        lp.w_end = m_rows;
                        [enc setComputePipelineState:pso_sample_u];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                        [enc setBuffer:b_u_rows offset:0 atIndex:1];
                        [enc setBuffer:v_cur offset:0 atIndex:2];
                        [enc setBuffer:b_seq_out offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(u_threads, 1, 1) threadsPerThreadgroup:tg_u];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) return 0;
                }
            }
            return 1;
        }

        if (mode == 2u || mode == 4u) {
            if (!pso_horner_add || !b_v_rows || !b_f_all) return 0;
            uint32_t k_or_n1 = extra->u_or_kv;
            uint32_t b_tot = (extra->horner_b_tot > 0u) ? extra->horner_b_tot : b_width;
            NSUInteger h_threads = (mode == 2u)
                ? ((NSUInteger)b_tot * k_or_n1 * b_width)
                : ((NSUInteger)k_or_n1 * b_width);
            MTLSize tg_h = MTLSizeMake(h_threads < 256 ? h_threads : 256, 1, 1);
            uint32_t cur_is_v1 = 0u;
            for (uint32_t c0 = 0u; c0 < total; c0 += chunk) {
                uint32_t c1 = c0 + chunk;
                if (c1 > total) c1 = total;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t d = c0; d < c1; d++) {
                        if (d > 0u) {
                            id<MTLBuffer> v_in = cur_is_v1 ? b_v1 : b_v0;
                            id<MTLBuffer> v_out = cur_is_v1 ? b_v0 : b_v1;
                            encode_one_step(enc, v_in, v_out);
                            cur_is_v1 ^= 1u;
                        }
                        id<MTLBuffer> v_cur = cur_is_v1 ? b_v1 : b_v0;
                        SchurBlockParamsHost lp = prm;
                        lp.n_rows = b_tot;
                        lp.w_start = d;
                        lp.w_end = k_or_n1;
                        [enc setComputePipelineState:pso_horner_add];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                        [enc setBuffer:b_v_rows offset:0 atIndex:1];
                        [enc setBuffer:b_f_all offset:0 atIndex:2];
                        [enc setBuffer:v_cur offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(h_threads, 1, 1) threadsPerThreadgroup:tg_h];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] != MTLCommandBufferStatusCompleted) return 0;
                }
            }
            return 1;
        }
        return 0;
    }
}

int dsarho_mtl_run_block16_sparse_lu_soa20_steps(
    void *ctx_ptr,
    void *pso_fr_build_ptr,
    void *pso_fr3_build_ptr,
    void *pso_fr1b_set_ptr,
    void *pso_stripe_add_ptr,
    void *pso_lu_wave_ptr,
    void *pso_l22_unit_wave_ptr,
    void *pso_sub_a12_ptr,
    void *pso_a11_sub_a12_ptr,
    void *pso_stripe_dual_ptr,
    const uint32_t *q5,
    const uint32_t *r32m5,
    uint32_t q_inv32,
    void *const *a11_bufs,
    uint32_t a11_stripes,
    void *a11_fr_dense_ptr,
    void *a11_fr3_off_ptr,
    void *a11_fr3_tok_ptr,
    void *const *a12_bufs,
    uint32_t a12_stripes,
    void *const *a21_bufs,
    uint32_t a21_stripes,
    void *a21_fr_dense_ptr,
    void *a21_fr3_off_ptr,
    void *a21_fr3_tok_ptr,
    void *const *l22_bufs,
    void *buf_l_diag_kind_ptr,
    void *buf_l_diag_inv_ptr,
    void *buf_l_wave_rows_ptr,
    uint32_t num_l_waves,
    const uint32_t *l_wave_starts,
    const uint32_t *l_wave_ends,
    void *const *u22_bufs,
    void *buf_u_diag_kind_ptr,
    void *buf_u_diag_inv_ptr,
    void *buf_u_wave_rows_ptr,
    uint32_t num_u_waves,
    const uint32_t *u_wave_starts,
    const uint32_t *u_wave_ends,
    void *buf_fr_tab_ptr,
    void *buf_fr3_tab_ptr,
    void *buf_v0_ptr,
    void *buf_v1_ptr,
    void *buf_u_ptr,
    uint32_t n1,
    uint32_t k_dim,
    uint32_t num_fr_groups,
    uint32_t num_fr3_groups,
    uint32_t b_width,
    uint32_t num_steps,
    void *pso_cse_build_ptr,
    void *buf_cse_pairs_ptr,
    uint32_t num_cse_pairs
) {
    return dsarho_mtl_run_block16_sparse_lu_soa20_bw(
        ctx_ptr, pso_fr_build_ptr, pso_fr3_build_ptr, pso_fr1b_set_ptr, pso_stripe_add_ptr,
        pso_lu_wave_ptr, pso_l22_unit_wave_ptr, pso_sub_a12_ptr, pso_a11_sub_a12_ptr, pso_stripe_dual_ptr,
        q5, r32m5, q_inv32,
        a11_bufs, a11_stripes, a11_fr_dense_ptr, a11_fr3_off_ptr, a11_fr3_tok_ptr,
        a12_bufs, a12_stripes,
        a21_bufs, a21_stripes, a21_fr_dense_ptr, a21_fr3_off_ptr, a21_fr3_tok_ptr,
        l22_bufs, buf_l_diag_kind_ptr, buf_l_diag_inv_ptr, buf_l_wave_rows_ptr, num_l_waves, l_wave_starts, l_wave_ends,
        u22_bufs, buf_u_diag_kind_ptr, buf_u_diag_inv_ptr, buf_u_wave_rows_ptr, num_u_waves, u_wave_starts, u_wave_ends,
        buf_fr_tab_ptr, buf_fr3_tab_ptr, buf_v0_ptr, buf_v1_ptr, buf_u_ptr,
        n1, k_dim, num_fr_groups, num_fr3_groups, b_width, num_steps,
        pso_cse_build_ptr, buf_cse_pairs_ptr, num_cse_pairs, NULL
    );
}

// =========================================================================
// Round 14 Step 5: Zero-Roundtrip Chained GPU `f`-Sieve -> Indirect 2-Stage
// Early-Abort (`B_early = 4k`) Shared-`(a,b) mod p` Multi-G + 1-Field Tier-2!
// =========================================================================
static void encode_mnfs_shared_2tier_on_encoder(
    id<MTLComputeCommandEncoder> enc,
    void *const *mg_psos,
    void *const *mg_bufs,
    const uint32_t *mg_u32,
    id<MTLBuffer> b_sieve_cc,
    id<MTLBuffer> b_sieve_cands,
    id<MTLBuffer> b_sieve_lats
) {
    id<MTLComputePipelineState> pso_prep_256 = (__bridge id<MTLComputePipelineState>)mg_psos[0];
    id<MTLComputePipelineState> pso_prep_1tg = (__bridge id<MTLComputePipelineState>)mg_psos[1];
    id<MTLComputePipelineState> pso_s1       = (__bridge id<MTLComputePipelineState>)mg_psos[2];
    id<MTLComputePipelineState> pso_s2       = (__bridge id<MTLComputePipelineState>)mg_psos[3];
    id<MTLComputePipelineState> pso_t2       = mg_psos[4] ? (__bridge id<MTLComputePipelineState>)mg_psos[4] : nil;
    id<MTLComputePipelineState> pso_s1b      = mg_psos[5] ? (__bridge id<MTLComputePipelineState>)mg_psos[5] : nil;
    id<MTLComputePipelineState> pso_xform_s01 = (mg_u32[3] != 0u && mg_psos[11] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[11]
        : nil;
    id<MTLComputePipelineState> pso_s1_lat    = (pso_xform_s01 != nil && mg_psos[12] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[12]
        : nil;
    id<MTLComputePipelineState> pso_s1b_lat   = (pso_xform_s01 != nil && pso_s1b != nil && mg_psos[13] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[13]
        : nil;
    id<MTLComputePipelineState> pso_q_cnt     = (pso_xform_s01 != nil && mg_psos[14] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[14]
        : nil;
    id<MTLComputePipelineState> pso_q_pref    = (pso_xform_s01 != nil && mg_psos[15] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[15]
        : nil;
    id<MTLComputePipelineState> pso_q_scat    = (pso_xform_s01 != nil && mg_psos[16] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[16]
        : nil;
    id<MTLComputePipelineState> pso_s0q_pref  = (pso_s1b_lat != nil && mg_psos[17] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[17]
        : nil;
    id<MTLComputePipelineState> pso_s0_fbins  = (pso_s1b_lat != nil && mg_psos[18] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[18]
        : nil;
    id<MTLComputePipelineState> pso_fb_ps1b   = (pso_s0_fbins != nil && mg_psos[19] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[19]
        : nil;
    id<MTLComputePipelineState> pso_s1b_field = (pso_s0_fbins != nil && mg_psos[20] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[20]
        : nil;
    id<MTLComputePipelineState> pso_fb_ps2    = (pso_s0_fbins != nil && mg_psos[21] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[21]
        : nil;

    id<MTLBuffer> b_sprm       = (__bridge id<MTLBuffer>)mg_bufs[0];
    id<MTLBuffer> b_fields     = (__bridge id<MTLBuffer>)mg_bufs[1];
    id<MTLBuffer> b_cands      = mg_bufs[2] ? (__bridge id<MTLBuffer>)mg_bufs[2] : nil;
    id<MTLBuffer> b_tiles      = (__bridge id<MTLBuffer>)mg_bufs[3];
    id<MTLBuffer> b_primes     = (__bridge id<MTLBuffer>)mg_bufs[4];
    id<MTLBuffer> b_roots      = (__bridge id<MTLBuffer>)mg_bufs[5];
    id<MTLBuffer> b_s1_cnt     = (__bridge id<MTLBuffer>)mg_bufs[6];
    id<MTLBuffer> b_s1_survs   = (__bridge id<MTLBuffer>)mg_bufs[7];
    id<MTLBuffer> b_t1_cnt     = (__bridge id<MTLBuffer>)mg_bufs[8];
    id<MTLBuffer> b_t1_packed  = (__bridge id<MTLBuffer>)mg_bufs[9];
    id<MTLBuffer> b_t1_sv_idx  = (__bridge id<MTLBuffer>)mg_bufs[10];
    id<MTLBuffer> b_t1_delta   = (__bridge id<MTLBuffer>)mg_bufs[11];
    id<MTLBuffer> b_ind        = (__bridge id<MTLBuffer>)mg_bufs[17];
    id<MTLBuffer> b_s0_cnt     = (pso_s1b != nil) ? (__bridge id<MTLBuffer>)mg_bufs[18] : nil;
    id<MTLBuffer> b_s0_survs   = (pso_s1b != nil) ? (__bridge id<MTLBuffer>)mg_bufs[19] : nil;
    id<MTLBuffer> b_s01_p_rb   = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[31] : nil;
    id<MTLBuffer> b_s01_lat_r  = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[32] : nil;
    id<MTLBuffer> b_q_meta     = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[33] : nil;
    id<MTLBuffer> b_q_cnt      = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[34] : nil;
    id<MTLBuffer> b_q_off      = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[35] : nil;
    id<MTLBuffer> b_q_end      = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[36] : nil;
    id<MTLBuffer> b_q_cur      = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[37] : nil;
    id<MTLBuffer> b_s0_q_cnt   = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[38] : nil;
    id<MTLBuffer> b_q_tg_desc  = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[39] : nil;
    id<MTLBuffer> b_q_s0_items = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[40] : nil;
    id<MTLBuffer> b_s0_ij      = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[41] : nil;
    id<MTLBuffer> b_ind_s0_lat = (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[42] : nil;
    id<MTLBuffer> b_ind_s1b_lat= (pso_xform_s01 != nil) ? (__bridge id<MTLBuffer>)mg_bufs[43] : nil;
    id<MTLBuffer> b_s0_f_items = (pso_s0_fbins != nil)  ? (__bridge id<MTLBuffer>)mg_bufs[44] : nil;
    id<MTLBuffer> b_s1_bcnt    = (pso_s0_fbins != nil)  ? (__bridge id<MTLBuffer>)mg_bufs[45] : nil;

    uint32_t num_cands  = mg_u32[0];
    uint32_t max_s1     = mg_u32[1];
    uint32_t max_t1_out = mg_u32[2];
    uint32_t from_sieve = mg_u32[3];
    uint32_t max_s0     = (pso_s1b != nil) ? mg_u32[4] : max_s1;

    id<MTLBuffer> b_first_cnt   = (pso_s1b != nil) ? b_s0_cnt   : b_s1_cnt;
    id<MTLBuffer> b_first_survs = (pso_s1b != nil) ? b_s0_survs : b_s1_survs;

    id<MTLComputePipelineState> pso_xform_s2 = (from_sieve != 0u && mg_psos[6] != NULL)
        ? (__bridge id<MTLComputePipelineState>)mg_psos[6]
        : nil;

    int use_lat_s01 = (from_sieve != 0u && pso_xform_s01 != nil && pso_s1_lat != nil
                       && pso_q_cnt != nil && pso_q_pref != nil && pso_q_scat != nil
                       && b_s01_p_rb != nil && b_s01_lat_r != nil);
    int use_unified_3st_field = (use_lat_s01 && pso_xform_s2 != nil && pso_s0_fbins != nil
                                 && pso_fb_ps1b != nil && pso_s1b_field != nil && pso_fb_ps2 != nil
                                 && b_s0_f_items != nil && b_s1_bcnt != nil);

    if (use_unified_3st_field) {
        // Round 17 Step 1C: Unified Field-Partitioned Lattice-`(i, j)` 3-Stage Pipeline!
        //   512 (q-uniform TG-SRAM -> direct (q, m) slices) -> 4k (per-field TG-SRAM, 0 divergence!)
        //   -> 65k (per-field TG-SRAM, 0 re-binning!) -> 1M (1-field Tier-2)!
        id<MTLComputePipelineState> pso_s2_lat = (__bridge id<MTLComputePipelineState>)mg_psos[10];
        id<MTLBuffer> b_lat_prm    = (__bridge id<MTLBuffer>)mg_bufs[20];
        id<MTLBuffer> b_s2_fields  = (__bridge id<MTLBuffer>)mg_bufs[21];
        id<MTLBuffer> b_s2_meta    = (__bridge id<MTLBuffer>)mg_bufs[22];
        id<MTLBuffer> b_s2_raw     = (__bridge id<MTLBuffer>)mg_bufs[23];
        id<MTLBuffer> b_s2_lat_r   = (__bridge id<MTLBuffer>)mg_bufs[24];
        id<MTLBuffer> b_bin_cnt    = (__bridge id<MTLBuffer>)mg_bufs[25];
        id<MTLBuffer> b_bin_off    = (__bridge id<MTLBuffer>)mg_bufs[26];
        id<MTLBuffer> b_bin_cur    = (__bridge id<MTLBuffer>)mg_bufs[27];
        id<MTLBuffer> b_s2_items   = (__bridge id<MTLBuffer>)mg_bufs[28];
        id<MTLBuffer> b_s2_tg_desc = (__bridge id<MTLBuffer>)mg_bufs[29];
        id<MTLBuffer> b_ind_s2_lat = (__bridge id<MTLBuffer>)mg_bufs[30];

        uint32_t lat_num_q   = mg_u32[5];
        uint32_t lat_s2_ents = mg_u32[6];
        uint32_t s0_primes   = mg_u32[8];

        [enc setComputePipelineState:pso_prep_256];
        [enc setBuffer:b_sieve_cc offset:0 atIndex:0];
        [enc setBytes:&num_cands length:sizeof(uint32_t) atIndex:1];
        [enc setBuffer:b_ind offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 1a. Transform ONLY `s0` (`23 <= p <= 512`, ~89 primes = 57 KB!) into q-major TG-SRAM roots
        NSUInteger xf0_tx = (NSUInteger)((s0_primes + 255u) / 256u);
        NSUInteger xf_ty  = (NSUInteger)((lat_num_q + 7u) / 8u);
        if (xf0_tx > 0 && xf_ty > 0) {
            [enc setComputePipelineState:pso_xform_s01];
            [enc setBuffer:b_q_meta offset:0 atIndex:0];
            [enc setBuffer:b_sieve_lats offset:0 atIndex:1];
            [enc setBuffer:b_primes offset:0 atIndex:2];
            [enc setBuffer:b_roots offset:0 atIndex:3];
            [enc setBuffer:b_s01_p_rb offset:0 atIndex:4];
            [enc setBuffer:b_s01_lat_r offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(xf0_tx, xf_ty, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 1b. Transform ALL per-field `s1b + s2` (`512 < p <= 65k`) roots into each special-q lattice
        NSUInteger xf2_tx = (NSUInteger)((lat_s2_ents + 255u) / 256u);
        if (xf2_tx > 0 && xf_ty > 0) {
            [enc setComputePipelineState:pso_xform_s2];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_sieve_lats offset:0 atIndex:1];
            [enc setBuffer:b_s2_meta offset:0 atIndex:2];
            [enc setBuffer:b_s2_raw offset:0 atIndex:3];
            [enc setBuffer:b_s2_lat_r offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(xf2_tx, xf_ty, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 1c. Group raw sieve cands by `q_local` (32 bins)
        [enc setComputePipelineState:pso_q_cnt];
        [enc setBuffer:b_q_meta offset:0 atIndex:0];
        [enc setBuffer:b_sieve_cc offset:0 atIndex:1];
        [enc setBuffer:b_sieve_cands offset:0 atIndex:2];
        [enc setBuffer:b_q_cnt offset:0 atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_q_pref];
        [enc setBuffer:b_q_meta offset:0 atIndex:0];
        [enc setBuffer:b_q_cnt offset:0 atIndex:1];
        [enc setBuffer:b_q_off offset:0 atIndex:2];
        [enc setBuffer:b_q_end offset:0 atIndex:3];
        [enc setBuffer:b_q_cur offset:0 atIndex:4];
        [enc setBuffer:b_s0_q_cnt offset:0 atIndex:5];
        [enc setBuffer:b_q_tg_desc offset:0 atIndex:6];
        [enc setBuffer:b_ind_s0_lat offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:pso_q_scat];
        [enc setBuffer:b_q_meta offset:0 atIndex:0];
        [enc setBuffer:b_sieve_cc offset:0 atIndex:1];
        [enc setBuffer:b_sieve_cands offset:0 atIndex:2];
        [enc setBuffer:b_q_cur offset:0 atIndex:3];
        [enc setBuffer:b_q_end offset:0 atIndex:4];
        [enc setBuffer:b_q_s0_items offset:0 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 1d. Stage-0 (`23..512` + zero-div `{2..19}`) -> emits directly into per-`(ql, m)` slices!
        [enc setComputePipelineState:pso_s0_fbins];
        [enc setBuffer:b_sprm offset:0 atIndex:0];
        [enc setBuffer:b_fields offset:0 atIndex:1];
        [enc setBuffer:b_q_tg_desc offset:0 atIndex:2];
        [enc setBuffer:b_q_s0_items offset:0 atIndex:3];
        [enc setBuffer:b_sieve_lats offset:0 atIndex:4];
        [enc setBuffer:b_tiles offset:0 atIndex:5];
        [enc setBuffer:b_primes offset:0 atIndex:6];
        [enc setBuffer:b_s01_lat_r offset:0 atIndex:7];
        [enc setBuffer:b_s0_cnt offset:0 atIndex:8];
        [enc setBuffer:b_q_off offset:0 atIndex:9];
        [enc setBuffer:b_q_end offset:0 atIndex:10];
        [enc setBuffer:b_bin_cnt offset:0 atIndex:11];
        [enc setBuffer:b_s0_f_items offset:0 atIndex:12];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s0_lat
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 1e. Build `s1b` TG worklist over `(ql, m)` bins (ZERO re-binning!)
        [enc setComputePipelineState:pso_fb_ps1b];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_q_off offset:0 atIndex:1];
        [enc setBuffer:b_q_end offset:0 atIndex:2];
        [enc setBuffer:b_bin_cnt offset:0 atIndex:3];
        [enc setBuffer:b_bin_off offset:0 atIndex:4];
        [enc setBuffer:b_bin_cur offset:0 atIndex:5];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:6];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:7];
        [enc setBuffer:b_ind_s1b_lat offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 1f. Field-Partitioned Lattice-`(i, j)` Stage-1b (`512 < p <= 4k`, 100% SIMD!) -> writes `s2_items`!
        [enc setComputePipelineState:pso_s1b_field];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_sprm offset:0 atIndex:1];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:2];
        [enc setBuffer:b_s0_f_items offset:0 atIndex:3];
        [enc setBuffer:b_s2_fields offset:0 atIndex:4];
        [enc setBuffer:b_s2_meta offset:0 atIndex:5];
        [enc setBuffer:b_s2_lat_r offset:0 atIndex:6];
        [enc setBuffer:b_bin_off offset:0 atIndex:7];
        [enc setBuffer:b_bin_cur offset:0 atIndex:8];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:9];
        [enc setBuffer:b_s2_items offset:0 atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s1b_lat
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 1g. Build `s2` TG worklist over `(ql, m)` bins (ZERO re-binning!)
        [enc setComputePipelineState:pso_fb_ps2];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_bin_off offset:0 atIndex:1];
        [enc setBuffer:b_bin_cur offset:0 atIndex:2];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:3];
        [enc setBuffer:b_s1_cnt offset:0 atIndex:4];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:5];
        [enc setBuffer:b_ind_s2_lat offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 1h. Field-Partitioned Lattice-`(i, j)` Stage-2 (`4k < p <= 65k`) -> writes T1 + `(a,b,qs)` for T1 only!
        [enc setComputePipelineState:pso_s2_lat];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:1];
        [enc setBuffer:b_s2_items offset:0 atIndex:2];
        [enc setBuffer:b_s2_fields offset:0 atIndex:3];
        [enc setBuffer:b_s2_meta offset:0 atIndex:4];
        [enc setBuffer:b_s2_lat_r offset:0 atIndex:5];
        [enc setBuffer:b_t1_cnt offset:0 atIndex:6];
        [enc setBuffer:b_t1_packed offset:0 atIndex:7];
        [enc setBuffer:b_t1_sv_idx offset:0 atIndex:8];
        [enc setBuffer:b_t1_delta offset:0 atIndex:9];
        [enc setBuffer:b_sieve_lats offset:0 atIndex:10];
        [enc setBuffer:b_s1_survs offset:0 atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s2_lat
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        // Stage 0 (512) or Stage 1 (4k): early-abort + 64B survivor compaction!
        if (use_lat_s01) {
            // Round 17 Step 1: q-Uniform TG-SRAM Lattice-`(i, j)` Stage-0 & Stage-1b!
            [enc setComputePipelineState:pso_prep_256];
            [enc setBuffer:b_sieve_cc offset:0 atIndex:0];
            [enc setBytes:&num_cands length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            uint32_t lat_num_q = mg_u32[5];
            uint32_t s01_primes = mg_u32[7];
            NSUInteger xf01_tx = (NSUInteger)((s01_primes + 255u) / 256u);
            NSUInteger xf01_ty = (NSUInteger)((lat_num_q + 7u) / 8u);
            if (xf01_tx > 0 && xf01_ty > 0) {
                [enc setComputePipelineState:pso_xform_s01];
                [enc setBuffer:b_q_meta offset:0 atIndex:0];
                [enc setBuffer:b_sieve_lats offset:0 atIndex:1];
                [enc setBuffer:b_primes offset:0 atIndex:2];
                [enc setBuffer:b_roots offset:0 atIndex:3];
                [enc setBuffer:b_s01_p_rb offset:0 atIndex:4];
                [enc setBuffer:b_s01_lat_r offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(xf01_tx, xf01_ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:pso_q_cnt];
            [enc setBuffer:b_q_meta offset:0 atIndex:0];
            [enc setBuffer:b_sieve_cc offset:0 atIndex:1];
            [enc setBuffer:b_sieve_cands offset:0 atIndex:2];
            [enc setBuffer:b_q_cnt offset:0 atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_q_pref];
            [enc setBuffer:b_q_meta offset:0 atIndex:0];
            [enc setBuffer:b_q_cnt offset:0 atIndex:1];
            [enc setBuffer:b_q_off offset:0 atIndex:2];
            [enc setBuffer:b_q_end offset:0 atIndex:3];
            [enc setBuffer:b_q_cur offset:0 atIndex:4];
            [enc setBuffer:b_s0_q_cnt offset:0 atIndex:5];
            [enc setBuffer:b_q_tg_desc offset:0 atIndex:6];
            [enc setBuffer:b_ind_s0_lat offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_q_scat];
            [enc setBuffer:b_q_meta offset:0 atIndex:0];
            [enc setBuffer:b_sieve_cc offset:0 atIndex:1];
            [enc setBuffer:b_sieve_cands offset:0 atIndex:2];
            [enc setBuffer:b_q_cur offset:0 atIndex:3];
            [enc setBuffer:b_q_end offset:0 atIndex:4];
            [enc setBuffer:b_q_s0_items offset:0 atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_s1_lat];
            [enc setBuffer:b_sprm offset:0 atIndex:0];
            [enc setBuffer:b_fields offset:0 atIndex:1];
            [enc setBuffer:b_q_tg_desc offset:0 atIndex:2];
            [enc setBuffer:b_q_s0_items offset:0 atIndex:3];
            [enc setBuffer:b_sieve_lats offset:0 atIndex:4];
            [enc setBuffer:b_tiles offset:0 atIndex:5];
            [enc setBuffer:b_primes offset:0 atIndex:6];
            [enc setBuffer:b_s01_lat_r offset:0 atIndex:7];
            [enc setBuffer:b_first_cnt offset:0 atIndex:8];
            [enc setBuffer:b_first_survs offset:0 atIndex:9];
            [enc setBuffer:b_q_off offset:0 atIndex:10];
            [enc setBuffer:b_q_end offset:0 atIndex:11];
            [enc setBuffer:b_s0_q_cnt offset:0 atIndex:12];
            [enc setBuffer:b_s0_ij offset:0 atIndex:13];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s0_lat
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (pso_s1b_lat != nil && pso_s0q_pref != nil) {
                [enc setComputePipelineState:pso_s0q_pref];
                [enc setBuffer:b_q_meta offset:0 atIndex:0];
                [enc setBuffer:b_q_off offset:0 atIndex:1];
                [enc setBuffer:b_q_end offset:0 atIndex:2];
                [enc setBuffer:b_s0_q_cnt offset:0 atIndex:3];
                [enc setBuffer:b_s0_cnt offset:0 atIndex:4];
                [enc setBuffer:b_q_tg_desc offset:0 atIndex:5];
                [enc setBuffer:b_ind_s1b_lat offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:pso_s1b_lat];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_q_tg_desc offset:0 atIndex:1];
                [enc setBuffer:b_s0_survs offset:0 atIndex:2];
                [enc setBuffer:b_s0_ij offset:0 atIndex:3];
                [enc setBuffer:b_tiles offset:0 atIndex:4];
                [enc setBuffer:b_primes offset:0 atIndex:5];
                [enc setBuffer:b_s01_lat_r offset:0 atIndex:6];
                [enc setBuffer:b_s1_cnt offset:0 atIndex:7];
                [enc setBuffer:b_s1_survs offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s1b_lat
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            if (from_sieve != 0u) {
                [enc setComputePipelineState:pso_prep_256];
                [enc setBuffer:b_sieve_cc offset:0 atIndex:0];
                [enc setBytes:&num_cands length:sizeof(uint32_t) atIndex:1];
                [enc setBuffer:b_ind offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:pso_s1];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_fields offset:0 atIndex:1];
                [enc setBuffer:b_sieve_cc offset:0 atIndex:2];
                [enc setBuffer:b_sieve_cands offset:0 atIndex:3];
                [enc setBuffer:b_sieve_lats offset:0 atIndex:4];
                [enc setBuffer:b_tiles offset:0 atIndex:5];
                [enc setBuffer:b_primes offset:0 atIndex:6];
                [enc setBuffer:b_roots offset:0 atIndex:7];
                [enc setBuffer:b_first_cnt offset:0 atIndex:8];
                [enc setBuffer:b_first_survs offset:0 atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                NSUInteger s1_tgs = (NSUInteger)((num_cands + 255u) / 256u);
                if (s1_tgs > 0) {
                    [enc setComputePipelineState:pso_s1];
                    [enc setBuffer:b_sprm offset:0 atIndex:0];
                    [enc setBuffer:b_fields offset:0 atIndex:1];
                    [enc setBuffer:b_cands offset:0 atIndex:2];
                    [enc setBuffer:b_tiles offset:0 atIndex:3];
                    [enc setBuffer:b_primes offset:0 atIndex:4];
                    [enc setBuffer:b_roots offset:0 atIndex:5];
                    [enc setBuffer:b_first_cnt offset:0 atIndex:6];
                    [enc setBuffer:b_first_survs offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(s1_tgs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            if (pso_s1b != nil) {
                [enc setComputePipelineState:pso_prep_256];
                [enc setBuffer:b_s0_cnt offset:0 atIndex:0];
                [enc setBytes:&max_s0 length:sizeof(uint32_t) atIndex:1];
                [enc setBuffer:b_ind offset:48 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:pso_s1b];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_s0_cnt offset:0 atIndex:1];
                [enc setBuffer:b_s0_survs offset:0 atIndex:2];
                [enc setBuffer:b_tiles offset:0 atIndex:3];
                [enc setBuffer:b_primes offset:0 atIndex:4];
                [enc setBuffer:b_roots offset:0 atIndex:5];
                [enc setBuffer:b_s1_cnt offset:0 atIndex:6];
                [enc setBuffer:b_s1_survs offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                       indirectBufferOffset:48
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Stage 2: Indirect `B_early < p <= B_pre1` ONLY on Stage-1 survivors (offset 16 in b_ind)!
        [enc setComputePipelineState:pso_prep_256];
        [enc setBuffer:b_s1_cnt offset:0 atIndex:0];
        [enc setBytes:&max_s1 length:sizeof(uint32_t) atIndex:1];
        [enc setBuffer:b_ind offset:16 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        if (pso_xform_s2 != nil) {
            id<MTLComputePipelineState> pso_bin_cnt  = (__bridge id<MTLComputePipelineState>)mg_psos[7];
            id<MTLComputePipelineState> pso_bin_pref = (__bridge id<MTLComputePipelineState>)mg_psos[8];
            id<MTLComputePipelineState> pso_bin_scat = (__bridge id<MTLComputePipelineState>)mg_psos[9];
            id<MTLComputePipelineState> pso_s2_lat   = (__bridge id<MTLComputePipelineState>)mg_psos[10];

            id<MTLBuffer> b_lat_prm    = (__bridge id<MTLBuffer>)mg_bufs[20];
            id<MTLBuffer> b_s2_fields  = (__bridge id<MTLBuffer>)mg_bufs[21];
            id<MTLBuffer> b_s2_meta    = (__bridge id<MTLBuffer>)mg_bufs[22];
            id<MTLBuffer> b_s2_raw     = (__bridge id<MTLBuffer>)mg_bufs[23];
            id<MTLBuffer> b_s2_lat_r   = (__bridge id<MTLBuffer>)mg_bufs[24];
            id<MTLBuffer> b_bin_cnt    = (__bridge id<MTLBuffer>)mg_bufs[25];
            id<MTLBuffer> b_bin_off    = (__bridge id<MTLBuffer>)mg_bufs[26];
            id<MTLBuffer> b_bin_cur    = (__bridge id<MTLBuffer>)mg_bufs[27];
            id<MTLBuffer> b_s2_items   = (__bridge id<MTLBuffer>)mg_bufs[28];
            id<MTLBuffer> b_s2_tg_desc = (__bridge id<MTLBuffer>)mg_bufs[29];
            id<MTLBuffer> b_ind_s2_lat = (__bridge id<MTLBuffer>)mg_bufs[30];

            uint32_t lat_num_q   = mg_u32[5];
            uint32_t lat_s2_ents = mg_u32[6];

            [enc setComputePipelineState:pso_bin_cnt];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_s1_cnt offset:0 atIndex:1];
            [enc setBuffer:b_s1_survs offset:0 atIndex:2];
            [enc setBuffer:b_sieve_cands offset:0 atIndex:3];
            [enc setBuffer:b_bin_cnt offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_bin_pref];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_bin_cnt offset:0 atIndex:1];
            [enc setBuffer:b_bin_off offset:0 atIndex:2];
            [enc setBuffer:b_bin_cur offset:0 atIndex:3];
            [enc setBuffer:b_s2_tg_desc offset:0 atIndex:4];
            [enc setBuffer:b_ind_s2_lat offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_bin_scat];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_s1_cnt offset:0 atIndex:1];
            [enc setBuffer:b_s1_survs offset:0 atIndex:2];
            [enc setBuffer:b_sieve_cands offset:0 atIndex:3];
            [enc setBuffer:b_bin_cur offset:0 atIndex:4];
            [enc setBuffer:b_bin_off offset:0 atIndex:5];
            [enc setBuffer:b_s2_items offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            NSUInteger xf_tx = (NSUInteger)((lat_s2_ents + 255u) / 256u);
            NSUInteger xf_ty = (NSUInteger)((lat_num_q + 7u) / 8u);
            if (xf_tx > 0 && xf_ty > 0) {
                [enc setComputePipelineState:pso_xform_s2];
                [enc setBuffer:b_lat_prm offset:0 atIndex:0];
                [enc setBuffer:b_sieve_lats offset:0 atIndex:1];
                [enc setBuffer:b_s2_meta offset:0 atIndex:2];
                [enc setBuffer:b_s2_raw offset:0 atIndex:3];
                [enc setBuffer:b_s2_lat_r offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(xf_tx, xf_ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:pso_s2_lat];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_s2_tg_desc offset:0 atIndex:1];
            [enc setBuffer:b_s2_items offset:0 atIndex:2];
            [enc setBuffer:b_s2_fields offset:0 atIndex:3];
            [enc setBuffer:b_s2_meta offset:0 atIndex:4];
            [enc setBuffer:b_s2_lat_r offset:0 atIndex:5];
            [enc setBuffer:b_t1_cnt offset:0 atIndex:6];
            [enc setBuffer:b_t1_packed offset:0 atIndex:7];
            [enc setBuffer:b_t1_sv_idx offset:0 atIndex:8];
            [enc setBuffer:b_t1_delta offset:0 atIndex:9];
            [enc setBuffer:b_sieve_lats offset:0 atIndex:10];
            [enc setBuffer:b_s1_survs offset:0 atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s2_lat
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_s2];
            [enc setBuffer:b_sprm offset:0 atIndex:0];
            [enc setBuffer:b_s1_cnt offset:0 atIndex:1];
            [enc setBuffer:b_s1_survs offset:0 atIndex:2];
            [enc setBuffer:b_tiles offset:0 atIndex:3];
            [enc setBuffer:b_primes offset:0 atIndex:4];
            [enc setBuffer:b_roots offset:0 atIndex:5];
            [enc setBuffer:b_t1_cnt offset:0 atIndex:6];
            [enc setBuffer:b_t1_packed offset:0 atIndex:7];
            [enc setBuffer:b_t1_sv_idx offset:0 atIndex:8];
            [enc setBuffer:b_t1_delta offset:0 atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Optional Tier 2 (`B_pre1 < p <= B_pre2`):
    // Round 18 Item 6: Field-Batched (`128` Survivors/TG) + FP32-Assisted `u21` (`128x` less DRAM reads!)
    // Falls back to legacy 1-TG-per-survivor when `DSARHO_NO_BATCHED_T2=1` (mg_psos[22..23] == NULL).
    if (pso_t2 != nil) {
        id<MTLBuffer> b_t2_fields  = (__bridge id<MTLBuffer>)mg_bufs[12];
        id<MTLBuffer> b_t2_entries = (__bridge id<MTLBuffer>)mg_bufs[13];
        id<MTLBuffer> b_t2_cnt     = (__bridge id<MTLBuffer>)mg_bufs[14];
        id<MTLBuffer> b_t2_packed  = (__bridge id<MTLBuffer>)mg_bufs[15];
        id<MTLBuffer> b_t2_sv_idx  = (__bridge id<MTLBuffer>)mg_bufs[16];
        id<MTLComputePipelineState> pso_t2_bin = mg_psos[22] ? (__bridge id<MTLComputePipelineState>)mg_psos[22] : nil;
        id<MTLComputePipelineState> pso_t2_bat = mg_psos[23] ? (__bridge id<MTLComputePipelineState>)mg_psos[23] : nil;

        if (pso_t2_bin != nil && pso_t2_bat != nil && mg_bufs[46] != NULL && mg_bufs[47] != NULL && mg_bufs[48] != NULL) {
            id<MTLBuffer> b_t2_sorted = (__bridge id<MTLBuffer>)mg_bufs[46];
            id<MTLBuffer> b_t2_desc   = (__bridge id<MTLBuffer>)mg_bufs[47];
            id<MTLBuffer> b_ind_t2b   = (__bridge id<MTLBuffer>)mg_bufs[48];

            [enc setComputePipelineState:pso_t2_bin];
            [enc setBuffer:b_sprm offset:0 atIndex:0];
            [enc setBuffer:b_t1_cnt offset:0 atIndex:1];
            [enc setBuffer:b_t1_packed offset:0 atIndex:2];
            [enc setBuffer:b_t2_sorted offset:0 atIndex:3];
            [enc setBuffer:b_t2_desc offset:0 atIndex:4];
            [enc setBuffer:b_ind_t2b offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_t2_bat];
            [enc setBuffer:b_sprm offset:0 atIndex:0];
            [enc setBuffer:b_t2_desc offset:0 atIndex:1];
            [enc setBuffer:b_t2_sorted offset:0 atIndex:2];
            [enc setBuffer:b_t1_packed offset:0 atIndex:3];
            [enc setBuffer:b_t1_sv_idx offset:0 atIndex:4];
            [enc setBuffer:b_t1_delta offset:0 atIndex:5];
            [enc setBuffer:b_s1_survs offset:0 atIndex:6];
            [enc setBuffer:b_t2_fields offset:0 atIndex:7];
            [enc setBuffer:b_t2_entries offset:0 atIndex:8];
            [enc setBuffer:b_t2_cnt offset:0 atIndex:9];
            [enc setBuffer:b_t2_packed offset:0 atIndex:10];
            [enc setBuffer:b_t2_sv_idx offset:0 atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_t2b
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_prep_1tg];
            [enc setBuffer:b_t1_cnt offset:0 atIndex:0];
            [enc setBytes:&max_t1_out length:sizeof(uint32_t) atIndex:1];
            [enc setBuffer:b_ind offset:32 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:pso_t2];
            [enc setBuffer:b_sprm offset:0 atIndex:0];
            [enc setBuffer:b_t1_cnt offset:0 atIndex:1];
            [enc setBuffer:b_t1_packed offset:0 atIndex:2];
            [enc setBuffer:b_t1_sv_idx offset:0 atIndex:3];
            [enc setBuffer:b_t1_delta offset:0 atIndex:4];
            [enc setBuffer:b_s1_survs offset:0 atIndex:5];
            [enc setBuffer:b_t2_fields offset:0 atIndex:6];
            [enc setBuffer:b_t2_entries offset:0 atIndex:7];
            [enc setBuffer:b_t2_cnt offset:0 atIndex:8];
            [enc setBuffer:b_t2_packed offset:0 atIndex:9];
            [enc setBuffer:b_t2_sv_idx offset:0 atIndex:10];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                   indirectBufferOffset:32
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

int dsarho_mtl_run_mnfs_shared_2tier(
    void *ctx_ptr,
    void *const *mg_psos,
    void *const *mg_bufs,
    const uint32_t *mg_u32
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_mnfs_shared_2tier_on_encoder(enc, mg_psos, mg_bufs, mg_u32, nil, nil, nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Round 17 Step 3: Direct GPU Unified Field-Partitioned Lattice-`(i, j)` Multi-G consumer
// for CPU-sieved `(q_local, i_val, j_val)` + `SpecialQLattice` streams!
int dsarho_mtl_run_mnfs_lattice_2tier(
    void *ctx_ptr,
    void *const *mg_psos,
    void *const *mg_bufs,
    const uint32_t *mg_u32,
    void *buf_cc_ptr,
    void *buf_cands_ptr,
    void *buf_lats_ptr
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLBuffer> b_cc = (__bridge id<MTLBuffer>)buf_cc_ptr;
        id<MTLBuffer> b_cands = (__bridge id<MTLBuffer>)buf_cands_ptr;
        id<MTLBuffer> b_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_mnfs_shared_2tier_on_encoder(enc, mg_psos, mg_bufs, mg_u32, b_cc, b_cands, b_lats);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Round 18 Item 2: Direct GPU Stage-1b (`4k`) -> Stage-2 (`65k`) -> Tier-2 (`1M`) consumer
// for CPU-NEON Stage-0 pre-filtered `(ql, m)` field bins! Skips `xform_s01`, `q_count/prefix/scatter`,
// and `s0_to_field_bins` completely on GPU!
int dsarho_mtl_run_mnfs_s1b_from_s0_bins(
    void *ctx_ptr,
    void *const *mg_psos,
    void *const *mg_bufs,
    const uint32_t *mg_u32,
    void *buf_lats_ptr
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLBuffer> b_sieve_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;

        id<MTLComputePipelineState> pso_prep_1tg  = (__bridge id<MTLComputePipelineState>)mg_psos[1];
        id<MTLComputePipelineState> pso_t2        = mg_psos[4]  ? (__bridge id<MTLComputePipelineState>)mg_psos[4]  : nil;
        id<MTLComputePipelineState> pso_xform_s2  = (__bridge id<MTLComputePipelineState>)mg_psos[6];
        id<MTLComputePipelineState> pso_s2_lat    = (__bridge id<MTLComputePipelineState>)mg_psos[10];
        id<MTLComputePipelineState> pso_fb_ps1b   = (__bridge id<MTLComputePipelineState>)mg_psos[19];
        id<MTLComputePipelineState> pso_s1b_field = (__bridge id<MTLComputePipelineState>)mg_psos[20];
        id<MTLComputePipelineState> pso_fb_ps2    = (__bridge id<MTLComputePipelineState>)mg_psos[21];

        id<MTLBuffer> b_sprm        = (__bridge id<MTLBuffer>)mg_bufs[0];
        id<MTLBuffer> b_s1_cnt      = (__bridge id<MTLBuffer>)mg_bufs[6];
        id<MTLBuffer> b_s1_survs    = (__bridge id<MTLBuffer>)mg_bufs[7];
        id<MTLBuffer> b_t1_cnt      = (__bridge id<MTLBuffer>)mg_bufs[8];
        id<MTLBuffer> b_t1_packed   = (__bridge id<MTLBuffer>)mg_bufs[9];
        id<MTLBuffer> b_t1_sv_idx   = (__bridge id<MTLBuffer>)mg_bufs[10];
        id<MTLBuffer> b_t1_delta    = (__bridge id<MTLBuffer>)mg_bufs[11];
        id<MTLBuffer> b_ind         = (__bridge id<MTLBuffer>)mg_bufs[17];
        id<MTLBuffer> b_lat_prm     = (__bridge id<MTLBuffer>)mg_bufs[20];
        id<MTLBuffer> b_s2_fields   = (__bridge id<MTLBuffer>)mg_bufs[21];
        id<MTLBuffer> b_s2_meta     = (__bridge id<MTLBuffer>)mg_bufs[22];
        id<MTLBuffer> b_s2_raw      = (__bridge id<MTLBuffer>)mg_bufs[23];
        id<MTLBuffer> b_s2_lat_r    = (__bridge id<MTLBuffer>)mg_bufs[24];
        id<MTLBuffer> b_bin_cnt     = (__bridge id<MTLBuffer>)mg_bufs[25];
        id<MTLBuffer> b_bin_off     = (__bridge id<MTLBuffer>)mg_bufs[26];
        id<MTLBuffer> b_bin_cur     = (__bridge id<MTLBuffer>)mg_bufs[27];
        id<MTLBuffer> b_s2_items    = (__bridge id<MTLBuffer>)mg_bufs[28];
        id<MTLBuffer> b_s2_tg_desc  = (__bridge id<MTLBuffer>)mg_bufs[29];
        id<MTLBuffer> b_ind_s2_lat  = (__bridge id<MTLBuffer>)mg_bufs[30];
        id<MTLBuffer> b_q_off       = (__bridge id<MTLBuffer>)mg_bufs[35];
        id<MTLBuffer> b_q_end       = (__bridge id<MTLBuffer>)mg_bufs[36];
        id<MTLBuffer> b_ind_s1b_lat = (__bridge id<MTLBuffer>)mg_bufs[43];
        id<MTLBuffer> b_s0_f_items  = (__bridge id<MTLBuffer>)mg_bufs[44];
        id<MTLBuffer> b_s1_bcnt     = (__bridge id<MTLBuffer>)mg_bufs[45];

        uint32_t max_t1_out  = mg_u32[2];
        uint32_t lat_num_q   = mg_u32[5];
        uint32_t lat_s2_ents = mg_u32[6];

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Transform per-field `s1b + s2` (`512 < p <= 65k`) roots into CPU's special-q lattices
        NSUInteger xf2_tx = (NSUInteger)((lat_s2_ents + 255u) / 256u);
        NSUInteger xf_ty  = (NSUInteger)((lat_num_q + 7u) / 8u);
        if (xf2_tx > 0 && xf_ty > 0) {
            [enc setComputePipelineState:pso_xform_s2];
            [enc setBuffer:b_lat_prm offset:0 atIndex:0];
            [enc setBuffer:b_sieve_lats offset:0 atIndex:1];
            [enc setBuffer:b_s2_meta offset:0 atIndex:2];
            [enc setBuffer:b_s2_raw offset:0 atIndex:3];
            [enc setBuffer:b_s2_lat_r offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(xf2_tx, xf_ty, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Build `s1b` TG worklist directly from CPU-populated `(ql, m)` Stage-0 field bins!
        [enc setComputePipelineState:pso_fb_ps1b];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_q_off offset:0 atIndex:1];
        [enc setBuffer:b_q_end offset:0 atIndex:2];
        [enc setBuffer:b_bin_cnt offset:0 atIndex:3];
        [enc setBuffer:b_bin_off offset:0 atIndex:4];
        [enc setBuffer:b_bin_cur offset:0 atIndex:5];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:6];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:7];
        [enc setBuffer:b_ind_s1b_lat offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 3. Field-Partitioned Granlund-Montgomery Stage-1b (`512 < p <= 4k`) -> writes `s2_items`!
        [enc setComputePipelineState:pso_s1b_field];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_sprm offset:0 atIndex:1];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:2];
        [enc setBuffer:b_s0_f_items offset:0 atIndex:3];
        [enc setBuffer:b_s2_fields offset:0 atIndex:4];
        [enc setBuffer:b_s2_meta offset:0 atIndex:5];
        [enc setBuffer:b_s2_lat_r offset:0 atIndex:6];
        [enc setBuffer:b_bin_off offset:0 atIndex:7];
        [enc setBuffer:b_bin_cur offset:0 atIndex:8];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:9];
        [enc setBuffer:b_s2_items offset:0 atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s1b_lat
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Build `s2` TG worklist over `(ql, m)` bins
        [enc setComputePipelineState:pso_fb_ps2];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_bin_off offset:0 atIndex:1];
        [enc setBuffer:b_bin_cur offset:0 atIndex:2];
        [enc setBuffer:b_s1_bcnt offset:0 atIndex:3];
        [enc setBuffer:b_s1_cnt offset:0 atIndex:4];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:5];
        [enc setBuffer:b_ind_s2_lat offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        // 5. Field-Partitioned Granlund-Montgomery Stage-2 (`4k < p <= 65k`) -> writes T1 + `(a,b,qs)`!
        [enc setComputePipelineState:pso_s2_lat];
        [enc setBuffer:b_lat_prm offset:0 atIndex:0];
        [enc setBuffer:b_s2_tg_desc offset:0 atIndex:1];
        [enc setBuffer:b_s2_items offset:0 atIndex:2];
        [enc setBuffer:b_s2_fields offset:0 atIndex:3];
        [enc setBuffer:b_s2_meta offset:0 atIndex:4];
        [enc setBuffer:b_s2_lat_r offset:0 atIndex:5];
        [enc setBuffer:b_t1_cnt offset:0 atIndex:6];
        [enc setBuffer:b_t1_packed offset:0 atIndex:7];
        [enc setBuffer:b_t1_sv_idx offset:0 atIndex:8];
        [enc setBuffer:b_t1_delta offset:0 atIndex:9];
        [enc setBuffer:b_sieve_lats offset:0 atIndex:10];
        [enc setBuffer:b_s1_survs offset:0 atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_s2_lat
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 6. Optional Tier 2 (`65k < p <= 1M`) — Batched 128-surv/TG + FP32 u21!
        if (pso_t2 != nil) {
            id<MTLBuffer> b_t2_fields  = (__bridge id<MTLBuffer>)mg_bufs[12];
            id<MTLBuffer> b_t2_entries = (__bridge id<MTLBuffer>)mg_bufs[13];
            id<MTLBuffer> b_t2_cnt     = (__bridge id<MTLBuffer>)mg_bufs[14];
            id<MTLBuffer> b_t2_packed  = (__bridge id<MTLBuffer>)mg_bufs[15];
            id<MTLBuffer> b_t2_sv_idx  = (__bridge id<MTLBuffer>)mg_bufs[16];
            id<MTLComputePipelineState> pso_t2_bin = mg_psos[22] ? (__bridge id<MTLComputePipelineState>)mg_psos[22] : nil;
            id<MTLComputePipelineState> pso_t2_bat = mg_psos[23] ? (__bridge id<MTLComputePipelineState>)mg_psos[23] : nil;

            if (pso_t2_bin != nil && pso_t2_bat != nil && mg_bufs[46] != NULL && mg_bufs[47] != NULL && mg_bufs[48] != NULL) {
                id<MTLBuffer> b_t2_sorted = (__bridge id<MTLBuffer>)mg_bufs[46];
                id<MTLBuffer> b_t2_desc   = (__bridge id<MTLBuffer>)mg_bufs[47];
                id<MTLBuffer> b_ind_t2b   = (__bridge id<MTLBuffer>)mg_bufs[48];

                [enc setComputePipelineState:pso_t2_bin];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_t1_cnt offset:0 atIndex:1];
                [enc setBuffer:b_t1_packed offset:0 atIndex:2];
                [enc setBuffer:b_t2_sorted offset:0 atIndex:3];
                [enc setBuffer:b_t2_desc offset:0 atIndex:4];
                [enc setBuffer:b_ind_t2b offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_t2_bat];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_t2_desc offset:0 atIndex:1];
                [enc setBuffer:b_t2_sorted offset:0 atIndex:2];
                [enc setBuffer:b_t1_packed offset:0 atIndex:3];
                [enc setBuffer:b_t1_sv_idx offset:0 atIndex:4];
                [enc setBuffer:b_t1_delta offset:0 atIndex:5];
                [enc setBuffer:b_s1_survs offset:0 atIndex:6];
                [enc setBuffer:b_t2_fields offset:0 atIndex:7];
                [enc setBuffer:b_t2_entries offset:0 atIndex:8];
                [enc setBuffer:b_t2_cnt offset:0 atIndex:9];
                [enc setBuffer:b_t2_packed offset:0 atIndex:10];
                [enc setBuffer:b_t2_sv_idx offset:0 atIndex:11];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_t2b
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_prep_1tg];
                [enc setBuffer:b_t1_cnt offset:0 atIndex:0];
                [enc setBytes:&max_t1_out length:sizeof(uint32_t) atIndex:1];
                [enc setBuffer:b_ind offset:32 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                [enc setComputePipelineState:pso_t2];
                [enc setBuffer:b_sprm offset:0 atIndex:0];
                [enc setBuffer:b_t1_cnt offset:0 atIndex:1];
                [enc setBuffer:b_t1_packed offset:0 atIndex:2];
                [enc setBuffer:b_t1_sv_idx offset:0 atIndex:3];
                [enc setBuffer:b_t1_delta offset:0 atIndex:4];
                [enc setBuffer:b_s1_survs offset:0 atIndex:5];
                [enc setBuffer:b_t2_fields offset:0 atIndex:6];
                [enc setBuffer:b_t2_entries offset:0 atIndex:7];
                [enc setBuffer:b_t2_cnt offset:0 atIndex:8];
                [enc setBuffer:b_t2_packed offset:0 atIndex:9];
                [enc setBuffer:b_t2_sv_idx offset:0 atIndex:10];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                       indirectBufferOffset:32
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

void *dsarho_mtl_dispatch_sieve_chained_multi_g_async(
    void *ctx_ptr,
    void *pso_xform_ptr,
    void *pso_zero_ptr,
    void *pso_bucket_ptr,
    void *pso_sieve_ptr,
    void *pso_sieve_even_ptr,
    void *buf_params_ptr,
    void *buf_lats_ptr,
    void *buf_rat_fb_ptr,
    void *buf_alg_fb_ptr,
    void *buf_rat_static_ptr,
    void *buf_alg_static_ptr,
    void *buf_rat_mapped_ptr,
    void *buf_alg_mapped_ptr,
    void *buf_bucket_counts_ptr,
    void *buf_bucket_data_ptr,
    void *buf_thresh_ptr,
    void *buf_cand_count_ptr,
    void *buf_cands_ptr,
    uint32_t num_q,
    uint32_t num_j_blks,
    uint32_t even_j_blks,
    uint32_t n_bucket_primes,
    uint32_t bucket_q_slab,
    uint32_t buckets_per_q,
    uint32_t n_total_fb,
    uint32_t sieve_tg_size,
    void *const *mg_psos,
    void *const *mg_bufs,
    const uint32_t *mg_u32
) {
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> pso_xform = (__bridge id<MTLComputePipelineState>)pso_xform_ptr;
        id<MTLComputePipelineState> pso_zero = pso_zero_ptr ? (__bridge id<MTLComputePipelineState>)pso_zero_ptr : nil;
        id<MTLComputePipelineState> pso_bucket = pso_bucket_ptr ? (__bridge id<MTLComputePipelineState>)pso_bucket_ptr : nil;
        id<MTLComputePipelineState> pso_sieve = (__bridge id<MTLComputePipelineState>)pso_sieve_ptr;
        id<MTLComputePipelineState> pso_sieve_even = pso_sieve_even_ptr ? (__bridge id<MTLComputePipelineState>)pso_sieve_even_ptr : nil;

        id<MTLBuffer> b_params = (__bridge id<MTLBuffer>)buf_params_ptr;
        id<MTLBuffer> b_lats = (__bridge id<MTLBuffer>)buf_lats_ptr;
        id<MTLBuffer> b_rat_fb = (__bridge id<MTLBuffer>)buf_rat_fb_ptr;
        id<MTLBuffer> b_alg_fb = (__bridge id<MTLBuffer>)buf_alg_fb_ptr;
        id<MTLBuffer> b_rat_st = (__bridge id<MTLBuffer>)buf_rat_static_ptr;
        id<MTLBuffer> b_alg_st = (__bridge id<MTLBuffer>)buf_alg_static_ptr;
        id<MTLBuffer> b_rat_map = (__bridge id<MTLBuffer>)buf_rat_mapped_ptr;
        id<MTLBuffer> b_alg_map = (__bridge id<MTLBuffer>)buf_alg_mapped_ptr;
        id<MTLBuffer> b_bcnt = (__bridge id<MTLBuffer>)buf_bucket_counts_ptr;
        id<MTLBuffer> b_bdat = (__bridge id<MTLBuffer>)buf_bucket_data_ptr;
        id<MTLBuffer> b_thresh = (__bridge id<MTLBuffer>)buf_thresh_ptr;
        id<MTLBuffer> b_cc = (__bridge id<MTLBuffer>)buf_cand_count_ptr;
        id<MTLBuffer> b_cands = (__bridge id<MTLBuffer>)buf_cands_ptr;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Lattice FB transform (SRAM primes only when fused_fk is active!)
        int fused_fk = ((n_total_fb & 0x80000000u) != 0u);
        uint32_t n_xform_fb = n_total_fb & 0x7FFFFFFFu;
        if (!fused_fk || n_xform_fb > 0u) {
            [enc setComputePipelineState:pso_xform];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_lats offset:0 atIndex:1];
            [enc setBuffer:b_rat_fb offset:0 atIndex:2];
            [enc setBuffer:b_alg_fb offset:0 atIndex:3];
            [enc setBuffer:b_rat_map offset:0 atIndex:4];
            [enc setBuffer:b_alg_map offset:0 atIndex:5];
            if (n_xform_fb > 0u) {
                NSUInteger xform_tx = (NSUInteger)((n_xform_fb + 255u) / 256u);
                NSUInteger xform_ty = (NSUInteger)((num_q + 7u) / 8u);
                [enc dispatchThreadgroups:MTLSizeMake(xform_tx, xform_ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_q, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 2. Band-Major FK-Bucket Scatter + On-Chip SRAM Side-0 Lattice Sieve!
        NSUInteger stg = (sieve_tg_size >= 512u) ? 512 : 256;
        const char *leg_grid = getenv("DSARHO_SIEVE_LEGACY_GRID");
        int use_tgrid = (leg_grid == NULL || leg_grid[0] != '1');
        int use_even_pack = (pso_sieve_even != nil && even_j_blks > 0u);
        if (pso_bucket && n_bucket_primes > 0u) {
            uint32_t slab = (bucket_q_slab > 0u) ? bucket_q_slab : num_q;
            NSUInteger b_tg_x = (NSUInteger)((n_bucket_primes + 255u) / 256u);
            for (uint32_t q_off = 0u; q_off < num_q; q_off += slab) {
                uint32_t q_cnt = (q_off + slab <= num_q) ? slab : (num_q - q_off);
                uint32_t n_bcnt = slab * buckets_per_q;
                if (pso_zero && n_bcnt > 0u) {
                    [enc setComputePipelineState:pso_zero];
                    [enc setBuffer:b_bcnt offset:0 atIndex:0];
                    [enc setBytes:&n_bcnt length:sizeof(uint32_t) atIndex:1];
                    NSUInteger z_tg = (NSUInteger)((n_bcnt + 255u) / 256u);
                    [enc dispatchThreadgroups:MTLSizeMake(z_tg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                uint32_t q_off_fk = use_even_pack ? (q_off | 0x40000000u) : q_off;
                if (fused_fk) {
                    uint32_t q_info[2] = { q_off_fk, q_cnt };
                    [enc setComputePipelineState:pso_bucket];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_lats offset:0 atIndex:1];
                    [enc setBuffer:b_rat_fb offset:0 atIndex:2];
                    [enc setBuffer:b_alg_fb offset:0 atIndex:3];
                    [enc setBuffer:b_bcnt offset:0 atIndex:4];
                    [enc setBuffer:b_bdat offset:0 atIndex:5];
                    [enc setBytes:q_info length:sizeof(q_info) atIndex:6];
                    NSUInteger b_tg_y = (NSUInteger)((q_cnt + 7u) / 8u);
                    [enc dispatchThreadgroups:MTLSizeMake(b_tg_x, b_tg_y, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_bucket];
                    [enc setBuffer:b_params offset:0 atIndex:0];
                    [enc setBuffer:b_rat_map offset:0 atIndex:1];
                    [enc setBuffer:b_alg_map offset:0 atIndex:2];
                    [enc setBuffer:b_bcnt offset:0 atIndex:3];
                    [enc setBuffer:b_bdat offset:0 atIndex:4];
                    [enc setBytes:&q_off_fk length:sizeof(uint32_t) atIndex:5];
                    [enc setBuffer:b_rat_st offset:0 atIndex:6];
                    [enc setBuffer:b_alg_st offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(b_tg_x, (NSUInteger)q_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                uint32_t q_off_sieve = use_tgrid ? (q_off | 0x80000000u) : q_off;
                MTLSize sieve_grid = use_tgrid
                    ? MTLSizeMake((NSUInteger)num_j_blks, (NSUInteger)q_cnt, 1)
                    : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)num_j_blks, 1);
                [enc setComputePipelineState:pso_sieve];
                [enc setBuffer:b_params offset:0 atIndex:0];
                [enc setBuffer:b_rat_map offset:0 atIndex:1];
                [enc setBuffer:b_alg_map offset:0 atIndex:2];
                [enc setBuffer:b_thresh offset:0 atIndex:3];
                [enc setBuffer:b_cc offset:0 atIndex:4];
                [enc setBuffer:b_cands offset:0 atIndex:5];
                [enc setBuffer:b_bcnt offset:0 atIndex:6];
                [enc setBuffer:b_bdat offset:0 atIndex:7];
                [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
                [enc setBuffer:b_rat_st offset:0 atIndex:9];
                [enc setBuffer:b_alg_st offset:0 atIndex:10];
                [enc dispatchThreadgroups:sieve_grid
                    threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                if (use_even_pack) {
                    MTLSize even_grid = use_tgrid
                        ? MTLSizeMake((NSUInteger)even_j_blks, (NSUInteger)q_cnt, 1)
                        : MTLSizeMake((NSUInteger)q_cnt, (NSUInteger)even_j_blks, 1);
                    [enc setComputePipelineState:pso_sieve_even];
                    [enc dispatchThreadgroups:even_grid
                        threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                }
            }
        } else {
            uint32_t q_off_sieve = use_tgrid ? 0x80000000u : 0u;
            MTLSize sieve_grid = use_tgrid
                ? MTLSizeMake((NSUInteger)num_j_blks, (NSUInteger)num_q, 1)
                : MTLSizeMake((NSUInteger)num_q, (NSUInteger)num_j_blks, 1);
            [enc setComputePipelineState:pso_sieve];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:b_rat_map offset:0 atIndex:1];
            [enc setBuffer:b_alg_map offset:0 atIndex:2];
            [enc setBuffer:b_thresh offset:0 atIndex:3];
            [enc setBuffer:b_cc offset:0 atIndex:4];
            [enc setBuffer:b_cands offset:0 atIndex:5];
            [enc setBuffer:b_bcnt offset:0 atIndex:6];
            [enc setBuffer:b_bdat offset:0 atIndex:7];
            [enc setBytes:&q_off_sieve length:sizeof(uint32_t) atIndex:8];
            [enc setBuffer:b_rat_st offset:0 atIndex:9];
            [enc setBuffer:b_alg_st offset:0 atIndex:10];
            [enc dispatchThreadgroups:sieve_grid
                threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            if (use_even_pack) {
                MTLSize even_grid = use_tgrid
                    ? MTLSizeMake((NSUInteger)even_j_blks, (NSUInteger)num_q, 1)
                    : MTLSizeMake((NSUInteger)num_q, (NSUInteger)even_j_blks, 1);
                [enc setComputePipelineState:pso_sieve_even];
                [enc dispatchThreadgroups:even_grid
                    threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
            }
        }

        // 3. Immediately chain 2-Stage Early-Abort Shared-ab Multi-G + optional 1-Field Tier-2
        //    directly on `b_cc`, `b_cands`, `b_lats` inside the EXACT SAME encoder (ZERO CPU sync!)
        encode_mnfs_shared_2tier_on_encoder(enc, mg_psos, mg_bufs, mg_u32, b_cc, b_cands, b_lats);

        [enc endEncoding];
        [cb commit];
        return (__bridge_retained void *)cb;
    }
}

// Round 167-B: Single-command-buffer 4-phase TG-Slim + No-GCD Split-Kernel ECM (`U96` & `U128`)!
// Encodes `setup -> s1_tgslim -> s2_slim_nogcd -> final_gcd` into ONE serial compute encoder (ZERO host sync!).
int32_t dsarho_mtl_run_ecm_split4(
    void *ctx_ptr,
    void *pso_setup_ptr,
    void *pso_s1_ptr,
    void *pso_s2_ptr,
    void *pso_gcd_ptr,
    void *buf_prm_ptr,
    void *buf_in_ptr,
    void *buf_sc_ptr,
    void *buf_masks_ptr,
    void *buf_s1_ptr,
    void *buf_acc_ptr,
    void *buf_out_ptr,
    uint64_t total_thr,
    uint64_t tg_s2
) {
    if (!ctx_ptr || !pso_setup_ptr || !pso_s1_ptr || !pso_s2_ptr || !pso_gcd_ptr || total_thr == 0) {
        return 0;
    }
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> p_set = (__bridge id<MTLComputePipelineState>)pso_setup_ptr;
        id<MTLComputePipelineState> p_s1  = (__bridge id<MTLComputePipelineState>)pso_s1_ptr;
        id<MTLComputePipelineState> p_s2  = (__bridge id<MTLComputePipelineState>)pso_s2_ptr;
        id<MTLComputePipelineState> p_gcd = (__bridge id<MTLComputePipelineState>)pso_gcd_ptr;
        id<MTLBuffer> b_prm = (__bridge id<MTLBuffer>)buf_prm_ptr;
        id<MTLBuffer> b_in  = (__bridge id<MTLBuffer>)buf_in_ptr;
        id<MTLBuffer> b_sc  = (__bridge id<MTLBuffer>)buf_sc_ptr;
        id<MTLBuffer> b_m   = (__bridge id<MTLBuffer>)buf_masks_ptr;
        id<MTLBuffer> b_s1  = (__bridge id<MTLBuffer>)buf_s1_ptr;
        id<MTLBuffer> b_acc = (__bridge id<MTLBuffer>)buf_acc_ptr;
        id<MTLBuffer> b_out = (__bridge id<MTLBuffer>)buf_out_ptr;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;

        MTLSize grid = MTLSizeMake((NSUInteger)total_thr, 1, 1);
        MTLSize tg64 = MTLSizeMake(64, 1, 1);
        MTLSize tgs2 = MTLSizeMake((NSUInteger)(tg_s2 > 0 ? tg_s2 : 64), 1, 1);

        [enc setComputePipelineState:p_set];
        [enc setBuffer:b_prm offset:0 atIndex:0];
        [enc setBuffer:b_in  offset:0 atIndex:1];
        [enc setBuffer:b_s1  offset:0 atIndex:2];
        [enc setBuffer:b_out offset:0 atIndex:3];
        [enc dispatchThreads:grid threadsPerThreadgroup:tg64];

        [enc setComputePipelineState:p_s1];
        [enc setBuffer:b_prm offset:0 atIndex:0];
        [enc setBuffer:b_in  offset:0 atIndex:1];
        [enc setBuffer:b_sc  offset:0 atIndex:2];
        [enc setBuffer:b_s1  offset:0 atIndex:3];
        [enc dispatchThreads:grid threadsPerThreadgroup:tg64];

        [enc setComputePipelineState:p_s2];
        [enc setBuffer:b_prm offset:0 atIndex:0];
        [enc setBuffer:b_in  offset:0 atIndex:1];
        [enc setBuffer:b_s1  offset:0 atIndex:2];
        [enc setBuffer:b_m   offset:0 atIndex:3];
        [enc setBuffer:b_acc offset:0 atIndex:4];
        [enc dispatchThreads:grid threadsPerThreadgroup:tgs2];

        [enc setComputePipelineState:p_gcd];
        [enc setBuffer:b_prm offset:0 atIndex:0];
        [enc setBuffer:b_in  offset:0 atIndex:1];
        [enc setBuffer:b_s1  offset:0 atIndex:2];
        [enc setBuffer:b_acc offset:0 atIndex:3];
        [enc setBuffer:b_out offset:0 atIndex:4];
        [enc dispatchThreads:grid threadsPerThreadgroup:tg64];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// Round 208-A: Single-Command-Buffer SLC-Chunked TG-Slim S1 + True-Affine D=210 + safegcd GPU ECM (`U96` & `U128`)!
// Encodes ALL balanced SLC waves & giant-step chunks into ONE serial compute encoder with ZERO host round-trips.
typedef struct {
    uint32_t count;
    uint32_t num_scalars;
    uint32_t total_n;
    uint32_t sigma_base;
    uint32_t s2_k_min;
    uint32_t s2_len;
    uint32_t pad0;
    uint32_t par_c;
    uint32_t n_off;
    uint32_t k_chunk;
    uint32_t s_off;
    uint32_t s_cnt;
} D210ParamsHost;

int32_t dsarho_mtl_run_ecm_d210_aff(
    void *ctx_ptr,
    void *pso_s1_ptr,
    void *pso_walk_ptr,
    void *pso_cont_ptr,
    void *pso_sgcd_ptr,
    void *pso_acc_ptr,
    void *buf_in_ptr,
    void *buf_sc_ptr,
    void *buf_masks_ptr,
    void *buf_scratch_ptr,
    void *buf_state_ptr,
    void *buf_ztot_ptr,
    void *buf_out_ptr,
    uint32_t total_n,
    uint32_t par_c,
    uint32_t num_scalars,
    uint32_t sigma_base,
    uint32_t s2_k_min,
    uint32_t s2_len,
    uint32_t pad0,
    uint32_t wave_n,
    uint32_t k_chunk
) {
    if (!ctx_ptr || !pso_s1_ptr || !pso_walk_ptr || !pso_cont_ptr || !pso_sgcd_ptr || !pso_acc_ptr
        || total_n == 0 || par_c == 0 || s2_len == 0 || wave_n == 0 || k_chunk == 0) {
        return 0;
    }
    @autoreleasepool {
        DsarhoMetalCtx *ctx = (__bridge DsarhoMetalCtx *)ctx_ptr;
        id<MTLComputePipelineState> p_s1   = (__bridge id<MTLComputePipelineState>)pso_s1_ptr;
        id<MTLComputePipelineState> p_walk = (__bridge id<MTLComputePipelineState>)pso_walk_ptr;
        id<MTLComputePipelineState> p_cont = (__bridge id<MTLComputePipelineState>)pso_cont_ptr;
        id<MTLComputePipelineState> p_sgcd = (__bridge id<MTLComputePipelineState>)pso_sgcd_ptr;
        id<MTLComputePipelineState> p_acc  = (__bridge id<MTLComputePipelineState>)pso_acc_ptr;
        id<MTLBuffer> b_in  = (__bridge id<MTLBuffer>)buf_in_ptr;
        id<MTLBuffer> b_sc  = (__bridge id<MTLBuffer>)buf_sc_ptr;
        id<MTLBuffer> b_m   = (__bridge id<MTLBuffer>)buf_masks_ptr;
        id<MTLBuffer> b_scr = (__bridge id<MTLBuffer>)buf_scratch_ptr;
        id<MTLBuffer> b_st  = (__bridge id<MTLBuffer>)buf_state_ptr;
        id<MTLBuffer> b_zt  = (__bridge id<MTLBuffer>)buf_ztot_ptr;
        id<MTLBuffer> b_out = (__bridge id<MTLBuffer>)buf_out_ptr;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        int r233_v2 = ((pad0 & 0x80000000u) != 0u);
        uint32_t pad0_clean = pad0 & 0x7FFFFFFFu;
        MTLSize tg_use = MTLSizeMake(r233_v2 ? 32 : 64, 1, 1);

        for (uint32_t off = 0u; off < total_n; off += wave_n) {
            uint32_t cn = (off + wave_n <= total_n) ? wave_n : (total_n - off);
            uint32_t cthr = cn * par_c;
            MTLSize grid = MTLSizeMake((NSUInteger)cthr, 1, 1);

            D210ParamsHost dp0 = {
                cn, num_scalars, total_n, sigma_base, s2_k_min, s2_len, pad0_clean, par_c, off, k_chunk, 0u, 0u
            };
            [enc setComputePipelineState:p_s1];
            [enc setBytes:&dp0 length:sizeof(dp0) atIndex:0];
            [enc setBuffer:b_in  offset:0 atIndex:1];
            [enc setBuffer:b_sc  offset:0 atIndex:2];
            [enc setBuffer:b_st  offset:0 atIndex:3];
            [enc setBuffer:b_out offset:0 atIndex:4];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg_use];

            for (uint32_t sb = 0u; sb < s2_len; sb += k_chunk) {
                uint32_t sc = (sb + k_chunk <= s2_len) ? k_chunk : (s2_len - sb);
                D210ParamsHost dp = {
                    cn, num_scalars, total_n, sigma_base, s2_k_min, s2_len, pad0_clean, par_c, off, k_chunk, sb, sc
                };
                if (sb == 0u) {
                    [enc setComputePipelineState:p_walk];
                } else {
                    [enc setComputePipelineState:p_cont];
                }
                [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                [enc setBuffer:b_in  offset:0 atIndex:1];
                [enc setBuffer:b_scr offset:0 atIndex:2];
                [enc setBuffer:b_st  offset:0 atIndex:3];
                [enc setBuffer:b_zt  offset:0 atIndex:4];
                if (r233_v2) {
                    [enc setBuffer:b_m offset:0 atIndex:5];
                }
                [enc dispatchThreads:grid threadsPerThreadgroup:tg_use];

                [enc setComputePipelineState:p_sgcd];
                [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                [enc setBuffer:b_in  offset:0 atIndex:1];
                [enc setBuffer:b_scr offset:0 atIndex:2];
                [enc setBuffer:b_st  offset:0 atIndex:3];
                [enc setBuffer:b_zt  offset:0 atIndex:4];
                [enc setBuffer:b_out offset:0 atIndex:5];
                if (r233_v2) {
                    [enc setBuffer:b_m offset:0 atIndex:6];
                }
                [enc dispatchThreads:grid threadsPerThreadgroup:tg_use];

                [enc setComputePipelineState:p_acc];
                [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                [enc setBuffer:b_in  offset:0 atIndex:1];
                [enc setBuffer:b_m   offset:0 atIndex:2];
                [enc setBuffer:b_scr offset:0 atIndex:3];
                [enc setBuffer:b_st  offset:0 atIndex:4];
                [enc setBuffer:b_zt  offset:0 atIndex:5];
                [enc setBuffer:b_out offset:0 atIndex:6];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg_use];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

// ============================================================================
// Round 226-A: Certified Accelerate `vDSP_fft_zripD` Balanced-16-Bit K-Block
// Convolution Primitives for CPU `Bg_strip` (`P_B mod M`, >3x faster than 2x60b NTT!).
// Every inverse output is runtime-verified `|raw - rint(raw)| < 0.25` (exact NTT fallback on >=0.25).
// ============================================================================

static FFTSetupD g_vdsp_setups[24] = { NULL };
static NSObject *g_vdsp_lock = nil;

void *dsarho_vdsp_setup_get(uint32_t log2n) {
    if (log2n < 4u || log2n > 22u) return NULL;
    static dispatch_once_t onceTok;
    dispatch_once(&onceTok, ^{
        g_vdsp_lock = [NSObject new];
    });
    @synchronized (g_vdsp_lock) {
        if (!g_vdsp_setups[log2n]) {
            g_vdsp_setups[log2n] = vDSP_create_fftsetupD((vDSP_Length)log2n, kFFTRadix2);
        }
        return (void *)g_vdsp_setups[log2n];
    }
}

size_t dsarho_vdsp_pack_bal16_fwd(
    void *setup_ptr,
    uint32_t log2n,
    const uint64_t *limbs,
    size_t n_limbs,
    double *re,
    double *im
) {
    if (!setup_ptr || log2n < 4u || log2n > 22u) return 0;
    size_t n = 1ULL << log2n;
    size_t half = n >> 1;
    while (n_limbs > 0 && limbs[n_limbs - 1] == 0ULL) n_limbs--;
    if (n_limbs == 0) {
        memset(re, 0, half * sizeof(double));
        memset(im, 0, half * sizeof(double));
        return 0;
    }
    int32_t carry = 0;
    size_t p = 0;
    for (size_t wi = 0; wi < n_limbs; wi++) {
        uint64_t w = limbs[wi];
        int32_t v0 = (int32_t)(w & 0xFFFFULL) + carry;
        carry = (v0 + 32768) >> 16;
        re[p] = (double)(v0 - (carry << 16));

        int32_t v1 = (int32_t)((w >> 16) & 0xFFFFULL) + carry;
        carry = (v1 + 32768) >> 16;
        im[p] = (double)(v1 - (carry << 16));
        p++;

        int32_t v2 = (int32_t)((w >> 32) & 0xFFFFULL) + carry;
        carry = (v2 + 32768) >> 16;
        re[p] = (double)(v2 - (carry << 16));

        int32_t v3 = (int32_t)(w >> 48) + carry;
        carry = (v3 + 32768) >> 16;
        im[p] = (double)(v3 - (carry << 16));
        p++;
    }
    size_t n_u16 = p << 1;
    if (carry != 0 && p < half) {
        re[p] = (double)carry;
        im[p] = 0.0;
        p++;
        n_u16++;
    }
    if (p < half) {
        memset(re + p, 0, (half - p) * sizeof(double));
        memset(im + p, 0, (half - p) * sizeof(double));
    }
    DSPDoubleSplitComplex sc = { re, im };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Forward);
    return n_u16;
}

void dsarho_vdsp_cma(
    size_t half,
    const double * __restrict ar,
    const double * __restrict ai,
    const double * __restrict br,
    const double * __restrict bi,
    double * __restrict cr,
    double * __restrict ci
) {
    if (half == 0) return;
    cr[0] += ar[0] * br[0];
    ci[0] += ai[0] * bi[0];
    for (size_t i = 1; i < half; i++) {
        double r0 = ar[i], i0 = ai[i], r1 = br[i], i1 = bi[i];
        cr[i] += r0 * r1 - i0 * i1;
        ci[i] += r0 * i1 + i0 * r1;
    }
}

void dsarho_vdsp_cmul_inplace(
    size_t half,
    double *ar,
    double *ai,
    const double *br,
    const double *bi
) {
    if (half == 0) return;
    ar[0] *= br[0];
    ai[0] *= bi[0];
    for (size_t i = 1; i < half; i++) {
        double r0 = ar[i], i0 = ai[i], r1 = br[i], i1 = bi[i];
        ar[i] = r0 * r1 - i0 * i1;
        ai[i] = r0 * i1 + i0 * r1;
    }
}

int dsarho_vdsp_inv_unpack_cyc_bal16(
    void *setup_ptr,
    uint32_t log2n,
    double *cr,
    double *ci,
    uint64_t *out_limbs,
    size_t l_words
) {
    if (!setup_ptr || log2n < 4u || log2n > 22u) return 0;
    size_t n = 1ULL << log2n;
    if (l_words != (n >> 2)) return 0;
    DSPDoubleSplitComplex sc = { cr, ci };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Inverse);
    double inv_scale = 0.25 / (double)n;
    double max_err = 0.0;
    int64_t carry = 0;
    for (size_t wi = 0; wi < l_words; wi++) {
        size_t i0 = wi << 2;
        uint64_t w = 0ULL;
        for (size_t sub = 0; sub < 4; sub++) {
            size_t idx = i0 + sub;
            double raw = (((idx & 1ULL) == 0ULL) ? cr[idx >> 1] : ci[idx >> 1]) * inv_scale;
            double rd = rint(raw);
            double err = fabs(raw - rd);
            if (err > max_err) max_err = err;
            int64_t val = (int64_t)rd + carry;
            uint64_t lo = (uint64_t)(val & 0xFFFFLL);
            carry = val >> 16;
            w |= lo << (sub << 4);
        }
        out_limbs[wi] = w;
    }
    if (max_err >= 0.25) return 0;
    if (carry > 0) {
        uint64_t c = (uint64_t)carry;
        size_t idx = 0;
        while (c > 0ULL) {
            uint64_t prev = out_limbs[idx];
            uint64_t s = prev + c;
            c = (s < prev) ? 1ULL : 0ULL;
            out_limbs[idx] = s;
            idx++;
            if (idx == l_words) idx = 0;
        }
    } else if (carry < 0) {
        uint64_t b_sub = (uint64_t)(-carry);
        size_t idx = 0;
        while (b_sub > 0ULL) {
            uint64_t prev = out_limbs[idx];
            uint64_t d = prev - b_sub;
            b_sub = (prev < b_sub) ? 1ULL : 0ULL;
            out_limbs[idx] = d;
            idx++;
            if (idx == l_words) idx = 0;
        }
    }
    return 1;
}

int dsarho_vdsp_inv_unpack_bal16(
    void *setup_ptr,
    uint32_t log2n,
    double *cr,
    double *ci,
    size_t out_u16_len,
    uint64_t *out_limbs,
    size_t out_limbs_cap,
    size_t *out_limbs_written
) {
    if (!setup_ptr || log2n < 4u || log2n > 22u) return 0;
    size_t n = 1ULL << log2n;
    if (out_u16_len > n) out_u16_len = n;
    DSPDoubleSplitComplex sc = { cr, ci };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Inverse);
    double inv_scale = 0.25 / (double)n;
    double max_err = 0.0;
    int64_t carry = 0;
    size_t w_idx = 0;
    uint64_t cur_w = 0ULL;
    size_t sub = 0;
    for (size_t i = 0; i < out_u16_len; i++) {
        double raw = (((i & 1ULL) == 0ULL) ? cr[i >> 1] : ci[i >> 1]) * inv_scale;
        double rd = rint(raw);
        double err = fabs(raw - rd);
        if (err > max_err) max_err = err;
        int64_t val = (int64_t)rd + carry;
        uint64_t lo = (uint64_t)(val & 0xFFFFLL);
        carry = val >> 16;
        cur_w |= lo << (sub << 4);
        sub++;
        if (sub == 4) {
            if (w_idx >= out_limbs_cap) return 0;
            out_limbs[w_idx++] = cur_w;
            cur_w = 0ULL;
            sub = 0;
        }
    }
    if (max_err >= 0.25 || carry < 0) {
        return 0;
    }
    while (carry > 0) {
        uint64_t lo = (uint64_t)(carry & 0xFFFFLL);
        carry >>= 16;
        cur_w |= lo << (sub << 4);
        sub++;
        if (sub == 4) {
            if (w_idx >= out_limbs_cap) return 0;
            out_limbs[w_idx++] = cur_w;
            cur_w = 0ULL;
            sub = 0;
        }
    }
    if (sub > 0) {
        if (w_idx >= out_limbs_cap) return 0;
        out_limbs[w_idx++] = cur_w;
    }
    while (w_idx > 0 && out_limbs[w_idx - 1] == 0ULL) w_idx--;
    *out_limbs_written = w_idx;
    return 1;
}

// Round 229-C1: Adaptive `bal-b` (`16 <= limb_bits <= 20`) pack/unpack/cyclic vDSP helpers!
// `bal-18/19` shrinks `2.29M-2.49M` bit moduli from `N = 524,288` (4 MB DRAM cliff) down to
// `N = 262,144` (2 MB) / `N_cyc = 131,072` (1 MB L2-resident!), cutting `vDSP_fft_zripD` 2.3-2.7x!
size_t dsarho_vdsp_pack_balb_fwd(
    void *setup_ptr,
    uint32_t log2n,
    uint32_t limb_bits,
    const uint64_t *limbs,
    size_t n_limbs,
    double *re,
    double *im
) {
    if (limb_bits == 16u) {
        return dsarho_vdsp_pack_bal16_fwd(setup_ptr, log2n, limbs, n_limbs, re, im);
    }
    if (!setup_ptr || log2n < 4u || log2n > 22u || limb_bits < 16u || limb_bits > 20u) return 0;
    size_t n = 1ULL << log2n;
    size_t half = n >> 1;
    while (n_limbs > 0 && limbs[n_limbs - 1] == 0ULL) n_limbs--;
    if (n_limbs == 0) {
        memset(re, 0, half * sizeof(double));
        memset(im, 0, half * sizeof(double));
        return 0;
    }
    size_t n_in = (n_limbs * 64ULL + (size_t)limb_bits - 1ULL) / (size_t)limb_bits;
    if (n_in + 2 > n) return 0;
    uint64_t mask = (1ULL << limb_bits) - 1ULL;
    int64_t half_b = 1LL << (limb_bits - 1u);
    uint64_t bitbuf = 0ULL;
    uint32_t nbits = 0u;
    size_t wi = 0;
    int64_t carry = 0;
    for (size_t i = 0; i < n_in; i++) {
        uint64_t raw;
        if (nbits < limb_bits) {
            if (wi < n_limbs) {
                uint64_t w = limbs[wi++];
                raw = (bitbuf | (w << nbits)) & mask;
                uint32_t take = limb_bits - nbits;
                bitbuf = w >> take;
                nbits = 64u - take;
            } else {
                raw = bitbuf & mask;
                bitbuf = 0ULL;
                nbits = 0u;
            }
        } else {
            raw = bitbuf & mask;
            bitbuf >>= limb_bits;
            nbits -= limb_bits;
        }
        int64_t v = (int64_t)raw + carry;
        carry = (v + half_b) >> limb_bits;
        double bal = (double)(v - (carry << limb_bits));
        if ((i & 1ULL) == 0ULL) re[i >> 1] = bal;
        else im[i >> 1] = bal;
    }
    size_t out_n = n_in;
    if (carry != 0 && out_n < n) {
        if ((out_n & 1ULL) == 0ULL) re[out_n >> 1] = (double)carry;
        else im[out_n >> 1] = (double)carry;
        out_n++;
    }
    if ((out_n & 1ULL) != 0ULL) {
        im[out_n >> 1] = 0.0;
        out_n++;
    }
    size_t p_end = out_n >> 1;
    if (p_end < half) {
        memset(re + p_end, 0, (half - p_end) * sizeof(double));
        memset(im + p_end, 0, (half - p_end) * sizeof(double));
    }
    DSPDoubleSplitComplex sc = { re, im };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Forward);
    return out_n;
}

int dsarho_vdsp_inv_unpack_balb(
    void *setup_ptr,
    uint32_t log2n,
    uint32_t limb_bits,
    double *cr,
    double *ci,
    size_t out_len,
    uint64_t *out_limbs,
    size_t out_limbs_cap,
    size_t *out_limbs_written
) {
    if (limb_bits == 16u) {
        return dsarho_vdsp_inv_unpack_bal16(
            setup_ptr, log2n, cr, ci, out_len, out_limbs, out_limbs_cap, out_limbs_written
        );
    }
    if (!setup_ptr || log2n < 4u || log2n > 22u || limb_bits < 16u || limb_bits > 20u) return 0;
    size_t n = 1ULL << log2n;
    if (out_len > n) out_len = n;
    DSPDoubleSplitComplex sc = { cr, ci };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Inverse);
    double inv_scale = 0.25 / (double)n;
    double max_err = 0.0;
    int64_t mask = (1LL << limb_bits) - 1LL;
    int64_t carry = 0;
    uint64_t bitbuf = 0ULL;
    uint32_t nbits = 0u;
    size_t w_idx = 0;
    for (size_t i = 0; i < out_len; i++) {
        double raw = (((i & 1ULL) == 0ULL) ? cr[i >> 1] : ci[i >> 1]) * inv_scale;
        double rd = rint(raw);
        double err = fabs(raw - rd);
        if (err > max_err) max_err = err;
        int64_t val = (int64_t)rd + carry;
        uint64_t lo = (uint64_t)(val & mask);
        carry = val >> limb_bits;
        bitbuf |= (lo << nbits);
        uint32_t next_bits = nbits + limb_bits;
        if (next_bits >= 64u) {
            if (w_idx >= out_limbs_cap) return 0;
            out_limbs[w_idx++] = bitbuf;
            bitbuf = lo >> (64u - nbits);
            nbits = next_bits - 64u;
        } else {
            nbits = next_bits;
        }
    }
    if (max_err >= 0.25 || carry < 0) return 0;
    while (carry > 0) {
        uint64_t lo = (uint64_t)(carry & mask);
        carry >>= limb_bits;
        bitbuf |= (lo << nbits);
        uint32_t next_bits = nbits + limb_bits;
        if (next_bits >= 64u) {
            if (w_idx >= out_limbs_cap) return 0;
            out_limbs[w_idx++] = bitbuf;
            bitbuf = lo >> (64u - nbits);
            nbits = next_bits - 64u;
        } else {
            nbits = next_bits;
        }
    }
    if (nbits > 0u && bitbuf != 0ULL) {
        if (w_idx >= out_limbs_cap) return 0;
        out_limbs[w_idx++] = bitbuf;
    }
    while (w_idx > 0 && out_limbs[w_idx - 1] == 0ULL) w_idx--;
    *out_limbs_written = w_idx;
    return 1;
}

int dsarho_vdsp_inv_unpack_cyc_balb(
    void *setup_ptr,
    uint32_t log2n,
    uint32_t limb_bits,
    double *cr,
    double *ci,
    uint64_t *out_limbs,
    size_t l_words
) {
    if (limb_bits == 16u) {
        return dsarho_vdsp_inv_unpack_cyc_bal16(setup_ptr, log2n, cr, ci, out_limbs, l_words);
    }
    if (!setup_ptr || log2n < 6u || log2n > 22u || limb_bits < 16u || limb_bits > 20u) return 0;
    size_t n = 1ULL << log2n;
    if (l_words != ((size_t)limb_bits * (n >> 6))) return 0;
    DSPDoubleSplitComplex sc = { cr, ci };
    vDSP_fft_zripD((FFTSetupD)setup_ptr, &sc, 1, (vDSP_Length)log2n, kFFTDirection_Inverse);
    double inv_scale = 0.25 / (double)n;
    double max_err = 0.0;
    int64_t mask = (1LL << limb_bits) - 1LL;
    int64_t carry = 0;
    uint64_t bitbuf = 0ULL;
    uint32_t nbits = 0u;
    size_t w_idx = 0;
    for (size_t i = 0; i < n; i++) {
        double raw = (((i & 1ULL) == 0ULL) ? cr[i >> 1] : ci[i >> 1]) * inv_scale;
        double rd = rint(raw);
        double err = fabs(raw - rd);
        if (err > max_err) max_err = err;
        int64_t val = (int64_t)rd + carry;
        uint64_t lo = (uint64_t)(val & mask);
        carry = val >> limb_bits;
        bitbuf |= (lo << nbits);
        uint32_t next_bits = nbits + limb_bits;
        if (next_bits >= 64u) {
            out_limbs[w_idx++] = bitbuf;
            bitbuf = lo >> (64u - nbits);
            nbits = next_bits - 64u;
        } else {
            nbits = next_bits;
        }
    }
    if (max_err >= 0.25 || w_idx != l_words || nbits != 0u) return 0;
    if (carry > 0) {
        uint64_t c = (uint64_t)carry;
        size_t idx = 0;
        while (c > 0ULL) {
            uint64_t prev = out_limbs[idx];
            uint64_t s = prev + c;
            c = (s < prev) ? 1ULL : 0ULL;
            out_limbs[idx] = s;
            idx++;
            if (idx == l_words) idx = 0;
        }
    } else if (carry < 0) {
        uint64_t b_sub = (uint64_t)(-carry);
        size_t idx = 0;
        while (b_sub > 0ULL) {
            uint64_t prev = out_limbs[idx];
            uint64_t d = prev - b_sub;
            b_sub = (prev < b_sub) ? 1ULL : 0ULL;
            out_limbs[idx] = d;
            idx++;
            if (idx == l_words) idx = 0;
        }
    }
    return 1;
}
