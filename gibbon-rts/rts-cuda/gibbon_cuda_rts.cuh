#ifndef _GIBBON_CUDA_RTS_CUH
#define _GIBBON_CUDA_RTS_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern "C" {
#include "gibbon_rts.h"
}

/* ============================================================================
 * Error checking
 * ============================================================================ */

static inline void gib_cuda_check(cudaError_t err, const char *ctx) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[gibbon-cuda] CUDA error at %s: %s\n",
                ctx, cudaGetErrorString(err));
        exit(1);
    }
}

/* ============================================================================
 * Slab-backed CUDA Unified Memory Allocator + Read-Mostly Prefetching
 * ============================================================================ */

#define GIB_CUDA_MAX_SLABS 512
#define GIB_CUDA_DEFAULT_SLAB_BYTES (64ULL * 1024ULL * 1024ULL)
#define GIB_CUDA_SMEM_BYTES 49152ULL

typedef struct {
    char  *base;
    size_t capacity;
    size_t used;
    bool   prefetched;
} GibCudaSlab;

static GibCudaSlab gib_cuda_slabs[GIB_CUDA_MAX_SLABS];
static int gib_cuda_num_slabs = 0;
static bool gib_cuda_initialized = false;
static int gib_cuda_device_id = 0;

static inline void gib_cuda_init_once(void) {
    if (gib_cuda_initialized) return;
    gib_cuda_initialized = true;
    const char *dev_env = getenv("GIBBON_GPU_DEVICE");
    if (dev_env != NULL) {
        gib_cuda_device_id = atoi(dev_env);
    }
    gib_cuda_check(cudaSetDevice(gib_cuda_device_id), "cudaSetDevice");
    size_t stack_bytes = 8192;
    const char *stack_env = getenv("GIBBON_GPU_STACK_BYTES");
    if (stack_env != NULL) {
        size_t parsed = (size_t)strtoull(stack_env, NULL, 10);
        if (parsed >= 1024) stack_bytes = parsed;
    }
    cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes);
}

static inline size_t gib_cuda_align16(size_t n) {
    return (n + 15ULL) & ~15ULL;
}

static void *gib_cuda_slab_alloc(size_t n) {
    gib_cuda_init_once();
    size_t sz = gib_cuda_align16(n == 0 ? 16 : n);
    if (gib_cuda_num_slabs > 0) {
        GibCudaSlab *cur = &gib_cuda_slabs[gib_cuda_num_slabs - 1];
        if (cur->used + sz <= cur->capacity) {
            void *ptr = cur->base + cur->used;
            cur->used += sz;
            cur->prefetched = false;
            return ptr;
        }
    }
    if (gib_cuda_num_slabs >= GIB_CUDA_MAX_SLABS) {
        fprintf(stderr, "[gibbon-cuda] Out of UVM slabs (max %d)\n", GIB_CUDA_MAX_SLABS);
        exit(1);
    }
    size_t cap = sz > GIB_CUDA_DEFAULT_SLAB_BYTES ? gib_cuda_align16(sz) : GIB_CUDA_DEFAULT_SLAB_BYTES;
    char *mem = NULL;
    gib_cuda_check(cudaMallocManaged((void **)&mem, cap, cudaMemAttachGlobal), "cudaMallocManaged");
    GibCudaSlab *slab = &gib_cuda_slabs[gib_cuda_num_slabs++];
    slab->base = mem;
    slab->capacity = cap;
    slab->used = sz;
    slab->prefetched = false;
    return mem;
}

static inline void gib_cuda_prefetch_all(void) {
    gib_cuda_init_once();
    for (int i = 0; i < gib_cuda_num_slabs; i++) {
        GibCudaSlab *s = &gib_cuda_slabs[i];
        if (!s->prefetched && s->used > 0) {
            size_t bytes = (s->used + 4095ULL) & ~4095ULL;
            if (bytes > s->capacity) bytes = s->capacity;
            cudaMemPrefetchAsync(s->base, bytes, gib_cuda_device_id, 0);
            s->prefetched = true;
        }
    }
}

// Compute safe readable byte window starting at ptr `p` within its UVM slab,
// capped at GIB_CUDA_SMEM_BYTES. Returns 0 if shared-memory caching is disabled
// or `p` is outside known slabs.
static inline size_t gib_cuda_smem_window(const char *p) {
    static int smem_enabled = -1;
    if (smem_enabled < 0) {
        const char *env = getenv("GIBBON_GPU_SMEM");
        smem_enabled = (env != NULL && atoi(env) == 0) ? 0 : 1;
    }
    if (!smem_enabled || p == NULL) return 0;
    for (int i = 0; i < gib_cuda_num_slabs; i++) {
        GibCudaSlab *s = &gib_cuda_slabs[i];
        if (p >= s->base && p < s->base + s->used) {
            size_t avail = (size_t)((s->base + s->used) - p);
            return avail < GIB_CUDA_SMEM_BYTES ? avail : GIB_CUDA_SMEM_BYTES;
        }
    }
    return 0;
}

extern "C" void *gib_alloc(size_t n) {
    return gib_cuda_slab_alloc(n);
}

extern "C" void gib_free(void *ptr) {
    (void)ptr;
}

/* ============================================================================
 * Runtime launch configuration
 * ============================================================================ */

static inline GibInt gib_cuda_get_threshold(void) {
    static GibInt cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_THRESHOLD");
        cached = (env != NULL) ? (GibInt)atoll(env) : 256;
    }
    return cached;
}

static inline int gib_cuda_get_block_size(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_BLOCK_SIZE");
        int v = (env != NULL) ? atoi(env) : 256;
        if (v < 32) v = 32;
        if (v > 256) v = 256;
        cached = v;
    }
    return cached;
}

/* ============================================================================
 * Shared-memory packed tree window context
 * ============================================================================ */

typedef struct {
    const char *base;
    size_t      len;
    const char *smem;
} GibSmemCtx;

__host__ __device__ __forceinline__ GibSmemCtx gib_smem_empty(void) {
    GibSmemCtx ctx = { NULL, 0, NULL };
    return ctx;
}

__device__ __forceinline__ void gib_cuda_smem_load(
    char *smem, const char *src, size_t len
) {
    if (len == 0) return;
    // Align to 4-byte loads when possible
    if (((uintptr_t)src & 3ULL) == 0) {
        size_t n4 = len >> 2;
        uint32_t *dst4 = (uint32_t *)smem;
        const uint32_t *src4 = (const uint32_t *)src;
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            dst4[i] = __ldg(&src4[i]);
        }
        for (size_t i = (n4 << 2) + threadIdx.x; i < len; i += blockDim.x) {
            smem[i] = __ldg(&src[i]);
        }
    } else {
        for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
            smem[i] = __ldg(&src[i]);
        }
    }
    __syncthreads();
}

__host__ __device__ __forceinline__ const char *gib_smem_resolve(
    const char *p, size_t sz, GibSmemCtx ctx
) {
#ifdef __CUDA_ARCH__
    if (ctx.smem != NULL && p >= ctx.base) {
        uintptr_t off = (uintptr_t)(p - ctx.base);
        if (off <= ctx.len && sz <= ctx.len - off) {
            return ctx.smem + off;
        }
    }
#else
    (void)sz;
    (void)ctx;
#endif
    return p;
}

/* ============================================================================
 * Byte-safe unaligned packed memory accessors with shared-memory + __ldg()
 * ============================================================================ */

__host__ __device__ __forceinline__ GibPackedTag gib_cuda_read_tag(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, 1, ctx);
#ifdef __CUDA_ARCH__
    return (GibPackedTag)(q == p ? __ldg((const unsigned char *)q) : (unsigned char)(*q));
#else
    return (GibPackedTag)(*q);
#endif
}

__host__ __device__ __forceinline__ void gib_cuda_write_tag(char *p, GibPackedTag t) {
    *p = (char)t;
}

__host__ __device__ __forceinline__ GibInt gib_cuda_read_int(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(GibInt), ctx);
    GibInt v;
    memcpy(&v, q, sizeof(GibInt));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_int(char *p, GibInt v) {
    memcpy(p, &v, sizeof(GibInt));
}

__host__ __device__ __forceinline__ GibFloat gib_cuda_read_float(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(GibFloat), ctx);
    GibFloat v;
    memcpy(&v, q, sizeof(GibFloat));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_float(char *p, GibFloat v) {
    memcpy(p, &v, sizeof(GibFloat));
}

__host__ __device__ __forceinline__ GibChar gib_cuda_read_char(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, 1, ctx);
    return (GibChar)(*q);
}

__host__ __device__ __forceinline__ void gib_cuda_write_char(char *p, GibChar v) {
    *p = (char)v;
}

__host__ __device__ __forceinline__ GibBool gib_cuda_read_bool(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(GibBool), ctx);
    GibBool v;
    memcpy(&v, q, sizeof(GibBool));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_bool(char *p, GibBool v) {
    memcpy(p, &v, sizeof(GibBool));
}

__host__ __device__ __forceinline__ GibSym gib_cuda_read_sym(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(GibSym), ctx);
    GibSym v;
    memcpy(&v, q, sizeof(GibSym));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_sym(char *p, GibSym v) {
    memcpy(p, &v, sizeof(GibSym));
}

__host__ __device__ __forceinline__ GibCursor gib_cuda_read_cursor(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(GibCursor), ctx);
    GibCursor v;
    memcpy(&v, q, sizeof(GibCursor));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_cursor(char *p, GibCursor v) {
    memcpy(p, &v, sizeof(GibCursor));
}

__host__ __device__ __forceinline__ uintptr_t gib_cuda_read_tagged_cursor(const char *p, GibSmemCtx ctx) {
    const char *q = gib_smem_resolve(p, sizeof(uintptr_t), ctx);
    uintptr_t v;
    memcpy(&v, q, sizeof(uintptr_t));
    return v;
}

__host__ __device__ __forceinline__ void gib_cuda_write_tagged_cursor(char *p, uintptr_t v) {
    memcpy(p, &v, sizeof(uintptr_t));
}

/* ============================================================================
 * Device-compatible Vector and Math helpers
 * ============================================================================ */

__host__ __device__ __forceinline__ GibInt gib_cuda_vector_length(const GibVector *vec) {
    return (vec->upper - vec->lower);
}

__host__ __device__ __forceinline__ void *gib_cuda_vector_nth(const GibVector *vec, GibInt i) {
    return (void *)((char *)vec->data + (vec->elt_size * (vec->lower + i)));
}

__host__ __device__ __forceinline__ GibVector *gib_cuda_vector_inplace_update(
    GibVector *vec, GibInt i, const void *elt
) {
    void *dst = (void *)((char *)vec->data + (vec->elt_size * (vec->lower + i)));
    memcpy(dst, elt, vec->elt_size);
    return vec;
}

__host__ __device__ __forceinline__ void gib_cuda_trap(const char *msg) {
#ifdef __CUDA_ARCH__
    printf("%s\n", msg);
    __trap();
#else
    printf("%s\n", msg);
    exit(1);
#endif
}

__host__ __device__ __forceinline__ GibInt gib_cuda_expll(GibInt base, GibInt exp) {
    GibInt result = 1;
    while (exp > 0) {
        if (exp & 1) result *= base;
        base *= base;
        exp >>= 1;
    }
    return result;
}

/* ============================================================================
 * Warp-Shuffle + Shared-Memory GPU Reduction Helpers (Approach 5)
 * ============================================================================ */

static inline int64_t *gib_cuda_reduce_i64_buf(void) {
    static int64_t *d_buf = NULL;
    if (!d_buf) {
        gib_cuda_check(cudaMalloc((void **)&d_buf, sizeof(int64_t)), "cudaMalloc(reduce_i64)");
    }
    gib_cuda_check(cudaMemset(d_buf, 0, sizeof(int64_t)), "cudaMemset(reduce_i64)");
    return d_buf;
}

static inline float *gib_cuda_reduce_f32_buf(void) {
    static float *d_buf = NULL;
    if (!d_buf) {
        gib_cuda_check(cudaMalloc((void **)&d_buf, sizeof(float)), "cudaMalloc(reduce_f32)");
    }
    gib_cuda_check(cudaMemset(d_buf, 0, sizeof(float)), "cudaMemset(reduce_f32)");
    return d_buf;
}

static inline int64_t gib_cuda_reduce_i64_readback(int64_t *d_buf) {
    int64_t h_val = 0;
    gib_cuda_check(cudaMemcpy(&h_val, d_buf, sizeof(int64_t), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(reduce_i64)");
    return h_val;
}

static inline float gib_cuda_reduce_f32_readback(float *d_buf) {
    float h_val = 0.0f;
    gib_cuda_check(cudaMemcpy(&h_val, d_buf, sizeof(float), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(reduce_f32)");
    return h_val;
}

#ifdef __CUDACC__
__device__ __forceinline__ long long gib_warp_reduce_add_i64(long long v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void gib_block_reduce_add_i64(long long v, int64_t *d_out) {
    __shared__ long long s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = gib_warp_reduce_add_i64(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        long long wv = (lane < nwarps) ? s_warp[lane] : 0LL;
        wv = gib_warp_reduce_add_i64(wv);
        if (lane == 0) {
            atomicAdd((unsigned long long *)d_out, (unsigned long long)wv);
        }
    }
}

__device__ __forceinline__ float gib_warp_reduce_add_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void gib_block_reduce_add_f32(float v, float *d_out) {
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = gib_warp_reduce_add_f32(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float wv = (lane < nwarps) ? s_warp[lane] : 0.0f;
        wv = gib_warp_reduce_add_f32(wv);
        if (lane == 0) {
            atomicAdd(d_out, wv);
        }
    }
}
#endif

#endif /* _GIBBON_CUDA_RTS_CUH */
