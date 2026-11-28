/* ============================================================================
 * Gibbon Direct-PTX GPU Runtime (Zero-nvcc, Pure C99 + CUDA Driver API dlopen)
 *
 * Compiles with plain `gcc -O3 ... -ldl -lm` — NO nvcc, NO CUDA headers!
 * Loads libcuda.so.1 dynamically at runtime, allocates Unified Memory slabs
 * via cuMemAllocManaged, JIT-compiles Gibbon-emitted PTX 7.8 strings in-process
 * via cuModuleLoadDataEx, and launches GPU kernels via cuLaunchKernel.
 * ============================================================================ */

#ifndef GIBBON_PTX_RTS_H
#define GIBBON_PTX_RTS_H

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "gibbon_rts.h"

/* Minimal CUDA Driver API ABI definitions (no <cuda.h> dependency!) */
typedef int      CUresult;
typedef int      CUdevice;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef uint64_t CUdeviceptr;

#define CUDA_SUCCESS 0
#define CU_MEM_ATTACH_GLOBAL 1U
#define CU_JIT_INFO_LOG_BUFFER 3
#define CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES 4
#define CU_JIT_ERROR_LOG_BUFFER 5
#define CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES 6

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*pfn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*pfn_cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
typedef CUresult (*pfn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*pfn_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*pfn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*pfn_cuMemPrefetchAsync)(CUdeviceptr, size_t, CUdevice, CUstream);
typedef CUresult (*pfn_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, int *, void **);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*pfn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
typedef CUresult (*pfn_cuCtxSynchronize)(void);
typedef CUresult (*pfn_cuGetErrorString)(CUresult, const char **);

static struct {
    bool initialized;
    void *lib;
    CUdevice dev;
    CUcontext ctx;
    pfn_cuInit              cuInit;
    pfn_cuDeviceGet         cuDeviceGet;
    pfn_cuCtxCreate_v2      cuCtxCreate;
    pfn_cuMemAllocManaged   cuMemAllocManaged;
    pfn_cuMemAlloc_v2       cuMemAlloc;
    pfn_cuMemsetD8_v2       cuMemsetD8;
    pfn_cuMemcpyDtoH_v2     cuMemcpyDtoH;
    pfn_cuMemPrefetchAsync  cuMemPrefetchAsync;
    pfn_cuModuleLoadDataEx  cuModuleLoadDataEx;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuLaunchKernel      cuLaunchKernel;
    pfn_cuCtxSynchronize    cuCtxSynchronize;
    pfn_cuGetErrorString    cuGetErrorString;
} g_ptx = { 0 };

static inline void gib_ptx_check(CUresult r, const char *where) {
    if (r != CUDA_SUCCESS) {
        const char *msg = "unknown CUDA driver error";
        if (g_ptx.cuGetErrorString) g_ptx.cuGetErrorString(r, &msg);
        fprintf(stderr, "Gibbon PTX Driver API error at %s: %d (%s)\n", where, (int)r, msg ? msg : "");
        exit(1);
    }
}

static inline void gib_ptx_init_once(void) {
    if (g_ptx.initialized) return;
    g_ptx.initialized = true;

    g_ptx.lib = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g_ptx.lib) g_ptx.lib = dlopen("libcuda.so", RTLD_LAZY);
    if (!g_ptx.lib) {
        fprintf(stderr, "Gibbon PTX error: failed to dlopen libcuda.so.1: %s\n", dlerror());
        exit(1);
    }

    #define GIB_LOAD_CU(field, sym) do { \
        g_ptx.field = (pfn_##sym)dlsym(g_ptx.lib, #sym); \
        if (!g_ptx.field) { \
            fprintf(stderr, "Gibbon PTX error: missing symbol %s\n", #sym); \
            exit(1); \
        } \
    } while (0)

    GIB_LOAD_CU(cuInit,              cuInit);
    GIB_LOAD_CU(cuDeviceGet,         cuDeviceGet);
    GIB_LOAD_CU(cuCtxCreate,         cuCtxCreate_v2);
    GIB_LOAD_CU(cuMemAllocManaged,   cuMemAllocManaged);
    GIB_LOAD_CU(cuMemAlloc,          cuMemAlloc_v2);
    GIB_LOAD_CU(cuMemsetD8,          cuMemsetD8_v2);
    GIB_LOAD_CU(cuMemcpyDtoH,        cuMemcpyDtoH_v2);
    GIB_LOAD_CU(cuMemPrefetchAsync,  cuMemPrefetchAsync);
    GIB_LOAD_CU(cuModuleLoadDataEx,  cuModuleLoadDataEx);
    GIB_LOAD_CU(cuModuleGetFunction, cuModuleGetFunction);
    GIB_LOAD_CU(cuLaunchKernel,      cuLaunchKernel);
    GIB_LOAD_CU(cuCtxSynchronize,    cuCtxSynchronize);
    GIB_LOAD_CU(cuGetErrorString,    cuGetErrorString);
    #undef GIB_LOAD_CU

    gib_ptx_check(g_ptx.cuInit(0), "cuInit");
    int dev_id = 0;
    const char *env_dev = getenv("GIBBON_GPU_DEVICE");
    if (env_dev && env_dev[0]) dev_id = atoi(env_dev);
    gib_ptx_check(g_ptx.cuDeviceGet(&g_ptx.dev, dev_id), "cuDeviceGet");
    gib_ptx_check(g_ptx.cuCtxCreate(&g_ptx.ctx, 0, g_ptx.dev), "cuCtxCreate");
}

/* ============================================================================
 * 64 MiB Slab-Backed Unified Memory Allocator (via cuMemAllocManaged)
 * ============================================================================ */

#define GIB_PTX_MAX_SLABS 256
#define GIB_PTX_SLAB_SIZE (64ULL * 1024ULL * 1024ULL)

typedef struct {
    char  *base;
    size_t cap;
    size_t used;
    bool   prefetched;
} GibPtxSlab;

static GibPtxSlab g_ptx_slabs[GIB_PTX_MAX_SLABS];
static int g_ptx_num_slabs = 0;

static inline void *gib_ptx_slab_alloc(size_t n) {
    gib_ptx_init_once();
    if (n == 0) n = 16;
    size_t aligned = (n + 15ULL) & ~15ULL;

    if (g_ptx_num_slabs > 0) {
        GibPtxSlab *cur = &g_ptx_slabs[g_ptx_num_slabs - 1];
        if (cur->used + aligned <= cur->cap) {
            void *p = cur->base + cur->used;
            cur->used += aligned;
            return p;
        }
    }

    if (g_ptx_num_slabs >= GIB_PTX_MAX_SLABS) {
        fprintf(stderr, "Gibbon PTX error: exceeded max UVM slabs (%d)\n", GIB_PTX_MAX_SLABS);
        exit(1);
    }

    size_t cap = aligned > GIB_PTX_SLAB_SIZE ? aligned : GIB_PTX_SLAB_SIZE;
    CUdeviceptr dptr = 0;
    gib_ptx_check(g_ptx.cuMemAllocManaged(&dptr, cap, CU_MEM_ATTACH_GLOBAL), "cuMemAllocManaged");
    GibPtxSlab *s = &g_ptx_slabs[g_ptx_num_slabs++];
    s->base = (char *)(uintptr_t)dptr;
    s->cap  = cap;
    s->used = aligned;
    s->prefetched = false;
    return (void *)s->base;
}

static inline void gib_ptx_prefetch_all(void) {
    for (int i = 0; i < g_ptx_num_slabs; i++) {
        GibPtxSlab *s = &g_ptx_slabs[i];
        if (!s->prefetched && s->used > 0) {
            g_ptx.cuMemPrefetchAsync((CUdeviceptr)(uintptr_t)s->base, s->used, g_ptx.dev, NULL);
            s->prefetched = true;
        }
    }
}

void *gib_alloc(size_t n) { return gib_ptx_slab_alloc(n); }
void  gib_free(void *ptr) { (void)ptr; }

/* ============================================================================
 * In-Process PTX JIT Compilation & Kernel Launch
 * ============================================================================ */

static inline CUfunction gib_ptx_load_kernel(const char *ptx_src, const char *entry_name) {
    gib_ptx_init_once();
    const char *dump = getenv("GIBBON_PTX_DUMP");
    if (dump && atoi(dump) != 0) {
        fprintf(stderr, "=== Gibbon Emitted PTX (%s) ===\n%s\n=== End PTX ===\n", entry_name, ptx_src);
    }
    char err_log[8192];
    err_log[0] = '\0';
    int opts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void *opt_vals[2] = { (void *)err_log, (void *)(uintptr_t)sizeof(err_log) };
    CUmodule mod = NULL;
    CUresult r = g_ptx.cuModuleLoadDataEx(&mod, ptx_src, 2, opts, opt_vals);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "Gibbon PTX JIT compilation failed for %s (code %d):\n%s\n", entry_name, (int)r, err_log);
        exit(1);
    }
    CUfunction fn = NULL;
    gib_ptx_check(g_ptx.cuModuleGetFunction(&fn, mod, entry_name), entry_name);
    return fn;
}

static inline void gib_ptx_launch(CUfunction fn, int grid, int block, void **params) {
    gib_ptx_check(
        g_ptx.cuLaunchKernel(fn, (unsigned int)grid, 1, 1, (unsigned int)block, 1, 1, 0, NULL, params, NULL),
        "cuLaunchKernel"
    );
    gib_ptx_check(g_ptx.cuCtxSynchronize(), "cuCtxSynchronize");
}

static inline GibInt gib_ptx_get_threshold(void) {
    static GibInt cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_THRESHOLD");
        cached = (env != NULL && env[0]) ? (GibInt)atoll(env) : 256;
    }
    return cached;
}

static inline int gib_ptx_get_block_size(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_BLOCK_SIZE");
        int v = (env != NULL && env[0]) ? atoi(env) : 256;
        if (v < 32) v = 32;
        if (v > 256) v = 256;
        v = (v / 32) * 32;
        cached = v;
    }
    return cached;
}

#define GIB_PTX_SMEM_BYTES 49088ULL

static inline uint64_t gib_ptx_smem_window(const char *p) {
    static int smem_enabled = -1;
    if (smem_enabled < 0) {
        const char *env = getenv("GIBBON_GPU_SMEM");
        smem_enabled = (env != NULL && atoi(env) == 0) ? 0 : 1;
    }
    if (!smem_enabled || p == NULL || (((uintptr_t)p & 15ULL) != 0ULL)) return 0ULL;
    for (int i = 0; i < g_ptx_num_slabs; i++) {
        GibPtxSlab *s = &g_ptx_slabs[i];
        if (p >= s->base && p < s->base + s->used) {
            size_t avail = (size_t)((s->base + s->used) - p);
            size_t w = avail < GIB_PTX_SMEM_BYTES ? avail : GIB_PTX_SMEM_BYTES;
            return (uint64_t)(w & ~15ULL);
        }
    }
    return 0ULL;
}

/* ============================================================================
 * Host-side byte-safe packed accessors & helpers (pure C99)
 * ============================================================================ */

static inline GibPackedTag gib_ptx_read_tag(const char *p) { return *(const GibPackedTag *)p; }
static inline void gib_ptx_write_tag(char *p, GibPackedTag t) { *(GibPackedTag *)p = t; }

static inline GibInt gib_ptx_read_int(const char *p) {
    GibInt v; memcpy(&v, p, sizeof(v)); return v;
}
static inline void gib_ptx_write_int(char *p, GibInt v) { memcpy(p, &v, sizeof(v)); }

static inline GibFloat gib_ptx_read_float(const char *p) {
    GibFloat v; memcpy(&v, p, sizeof(v)); return v;
}
static inline void gib_ptx_write_float(char *p, GibFloat v) { memcpy(p, &v, sizeof(v)); }

static inline GibChar gib_ptx_read_char(const char *p) { return *(const GibChar *)p; }
static inline void gib_ptx_write_char(char *p, GibChar v) { *(GibChar *)p = v; }

static inline GibBool gib_ptx_read_bool(const char *p) { return *(const GibBool *)p; }
static inline void gib_ptx_write_bool(char *p, GibBool v) { *(GibBool *)p = v; }

static inline GibSym gib_ptx_read_sym(const char *p) {
    GibSym v; memcpy(&v, p, sizeof(v)); return v;
}
static inline void gib_ptx_write_sym(char *p, GibSym v) { memcpy(p, &v, sizeof(v)); }

static inline GibCursor gib_ptx_read_cursor(const char *p) {
    GibCursor v; memcpy(&v, p, sizeof(v)); return v;
}
static inline void gib_ptx_write_cursor(char *p, GibCursor v) { memcpy(p, &v, sizeof(v)); }

static inline uintptr_t gib_ptx_read_tagged_cursor(const char *p) {
    uintptr_t v; memcpy(&v, p, sizeof(v)); return v;
}
static inline void gib_ptx_write_tagged_cursor(char *p, uintptr_t v) { memcpy(p, &v, sizeof(v)); }

static inline GibInt gib_ptx_expll(GibInt base, GibInt exp) {
    GibInt r = 1;
    while (exp > 0) {
        if (exp & 1) r *= base;
        base *= base;
        exp >>= 1;
    }
    return r;
}

/* Vector helpers on host (using UVM-backed gib_alloc!) */
static inline GibVector *gib_ptx_vector_alloc(GibInt n, size_t elt_size) {
    GibVector *vec = (GibVector *)gib_alloc(sizeof(GibVector));
    vec->lower = 0;
    vec->upper = n;
    vec->elt_size = elt_size;
    vec->data = gib_alloc((size_t)(n > 0 ? n : 1) * elt_size);
    return vec;
}

static inline GibVector *gib_ptx_vector_slice(GibInt i, GibInt n, GibVector *old) {
    GibVector *vec = (GibVector *)gib_alloc(sizeof(GibVector));
    vec->lower = old->lower + i;
    vec->upper = old->lower + i + n;
    vec->elt_size = old->elt_size;
    vec->data = old->data;
    return vec;
}

static inline GibInt gib_ptx_vector_length(const GibVector *vec) {
    return vec->upper - vec->lower;
}

static inline void *gib_ptx_vector_nth(const GibVector *vec, GibInt i) {
    return (void *)((char *)vec->data + ((size_t)(vec->lower + i) * vec->elt_size));
}

static inline GibVector *gib_ptx_vector_inplace_update(GibVector *vec, GibInt i, const void *val) {
    void *dst = (void *)((char *)vec->data + ((size_t)(vec->lower + i) * vec->elt_size));
    memcpy(dst, val, vec->elt_size);
    return vec;
}

static inline GibVector *gib_ptx_vector_copy(const GibVector *old) {
    GibInt len = old->upper - old->lower;
    GibVector *vec = gib_ptx_vector_alloc(len, old->elt_size);
    memcpy(vec->data, (char *)old->data + ((size_t)old->lower * old->elt_size), (size_t)len * old->elt_size);
    return vec;
}

/* ============================================================================
 * Persistent Device Scalar Reduction Buffers (Approach 6: Direct PTX Reduce)
 * ============================================================================ */

static inline CUdeviceptr gib_ptx_reduce_i64_buf(void) {
    gib_ptx_init_once();
    static CUdeviceptr d_buf = 0;
    if (!d_buf) {
        gib_ptx_check(g_ptx.cuMemAlloc(&d_buf, sizeof(int64_t)), "cuMemAlloc(reduce_i64)");
    }
    gib_ptx_check(g_ptx.cuMemsetD8(d_buf, 0, sizeof(int64_t)), "cuMemsetD8(reduce_i64)");
    return d_buf;
}

static inline int64_t gib_ptx_reduce_i64_readback(CUdeviceptr d_buf) {
    int64_t h_val = 0;
    gib_ptx_check(g_ptx.cuMemcpyDtoH(&h_val, d_buf, sizeof(int64_t)), "cuMemcpyDtoH(reduce_i64)");
    return h_val;
}

static inline CUdeviceptr gib_ptx_reduce_f32_buf(void) {
    gib_ptx_init_once();
    static CUdeviceptr d_buf = 0;
    if (!d_buf) {
        gib_ptx_check(g_ptx.cuMemAlloc(&d_buf, sizeof(float)), "cuMemAlloc(reduce_f32)");
    }
    gib_ptx_check(g_ptx.cuMemsetD8(d_buf, 0, sizeof(float)), "cuMemsetD8(reduce_f32)");
    return d_buf;
}

static inline float gib_ptx_reduce_f32_readback(CUdeviceptr d_buf) {
    float h_val = 0.0f;
    gib_ptx_check(g_ptx.cuMemcpyDtoH(&h_val, d_buf, sizeof(float)), "cuMemcpyDtoH(reduce_f32)");
    return h_val;
}

static inline void gib_ptx_launch_nosync(CUfunction fn, int grid, int block, void **params) {
    gib_ptx_check(
        g_ptx.cuLaunchKernel(fn, (unsigned int)grid, 1, 1,
                             (unsigned int)block, 1, 1,
                             0, NULL, params, NULL),
        "cuLaunchKernel"
    );
}

#endif /* GIBBON_PTX_RTS_H */
