#ifndef _GIBBON_CUDA_LAYOUT_RTS_CUH
#define _GIBBON_CUDA_LAYOUT_RTS_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

extern "C" {
#include "gibbon_rts.h"
}

/* ============================================================================
 * GPU Tree Layout Modes
 * ============================================================================ */

typedef enum {
    GIB_LAYOUT_BFS_AOS   = 0,
    GIB_LAYOUT_BFS_SOA   = 1,
    GIB_LAYOUT_EYTZINGER = 2,
    GIB_LAYOUT_VEB       = 3,
    GIB_LAYOUT_DFS_AOS   = 4
} GibGpuLayoutMode;

static inline const char *gib_layout_mode_name(GibGpuLayoutMode m) {
    switch (m) {
        case GIB_LAYOUT_BFS_AOS:   return "bfs-aos";
        case GIB_LAYOUT_BFS_SOA:   return "bfs-soa";
        case GIB_LAYOUT_EYTZINGER: return "eytzinger";
        case GIB_LAYOUT_VEB:       return "veb";
        case GIB_LAYOUT_DFS_AOS:   return "dfs-aos";
        default:                   return "unknown";
    }
}

/* ============================================================================
 * Error checking & runtime configuration
 * ============================================================================ */

static inline void gib_cuda_check(cudaError_t err, const char *ctx) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[gibbon-cuda-layout] CUDA error at %s: %s\n",
                ctx, cudaGetErrorString(err));
        exit(1);
    }
}

static inline double gib_gpu_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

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
static GibGpuLayoutMode gib_cuda_layout_mode = GIB_LAYOUT_EYTZINGER;
static int gib_cuda_smem_enabled = 0;
static int gib_cuda_stats_enabled = 0;

static inline void gib_cuda_init_once(void) {
    if (gib_cuda_initialized) return;
    gib_cuda_initialized = true;

    const char *dev_env = getenv("GIBBON_GPU_DEVICE");
    if (dev_env != NULL) {
        gib_cuda_device_id = atoi(dev_env);
    }
    gib_cuda_check(cudaSetDevice(gib_cuda_device_id), "cudaSetDevice");

    const char *lay_env = getenv("GIBBON_GPU_LAYOUT");
    if (lay_env != NULL) {
        if (strcmp(lay_env, "bfs-aos") == 0)        gib_cuda_layout_mode = GIB_LAYOUT_BFS_AOS;
        else if (strcmp(lay_env, "bfs-soa") == 0)   gib_cuda_layout_mode = GIB_LAYOUT_BFS_SOA;
        else if (strcmp(lay_env, "eytzinger") == 0) gib_cuda_layout_mode = GIB_LAYOUT_EYTZINGER;
        else if (strcmp(lay_env, "veb") == 0)       gib_cuda_layout_mode = GIB_LAYOUT_VEB;
        else if (strcmp(lay_env, "dfs-aos") == 0)   gib_cuda_layout_mode = GIB_LAYOUT_DFS_AOS;
        else {
            fprintf(stderr, "[gibbon-cuda-layout] Unknown GIBBON_GPU_LAYOUT='%s', using eytzinger\n", lay_env);
        }
    }

    const char *smem_env = getenv("GIBBON_GPU_SMEM");
    if (smem_env != NULL) {
        gib_cuda_smem_enabled = atoi(smem_env) != 0 ? 1 : 0;
    }

    const char *stats_env = getenv("GIBBON_GPU_STATS");
    if (stats_env != NULL) {
        gib_cuda_stats_enabled = atoi(stats_env) != 0 ? 1 : 0;
    }

    size_t stack_bytes = 8192;
    const char *stack_env = getenv("GIBBON_GPU_STACK_BYTES");
    if (stack_env != NULL) {
        size_t parsed = (size_t)strtoull(stack_env, NULL, 10);
        if (parsed >= 1024) stack_bytes = parsed;
    }
    cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes);
}

static inline GibGpuLayoutMode gib_cuda_get_layout_mode(void) {
    gib_cuda_init_once();
    return gib_cuda_layout_mode;
}

static inline int gib_cuda_smem_is_enabled(void) {
    gib_cuda_init_once();
    return gib_cuda_smem_enabled;
}

static inline int gib_cuda_stats_is_enabled(void) {
    gib_cuda_init_once();
    return gib_cuda_stats_enabled;
}

/* ============================================================================
 * Slab-backed CUDA Unified Memory Allocator (for GibVector & host packed trees)
 * ============================================================================ */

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
        fprintf(stderr, "[gibbon-cuda-layout] Out of UVM slabs (max %d)\n", GIB_CUDA_MAX_SLABS);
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

extern "C" void *gib_alloc(size_t n) {
    return gib_cuda_slab_alloc(n);
}

extern "C" void gib_free(void *ptr) {
    (void)ptr;
}

/* ============================================================================
 * Launch configuration helpers
 * ============================================================================ */

static inline GibInt gib_cuda_threshold(void) {
    static GibInt cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_THRESHOLD");
        cached = (env != NULL) ? (GibInt)atoll(env) : 256;
    }
    return cached;
}

static inline int gib_cuda_block_size(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("GIBBON_GPU_BLOCK_SIZE");
        int bs = (env != NULL && env[0]) ? atoi(env) : 256;
        if (bs < 32) bs = 32;
        if (bs > 256) bs = 256;
        bs = (bs / 32) * 32;
        cached = bs;
    }
    return cached;
}

static inline int gib_cuda_block_size_for(GibInt n) {
    const char *env = getenv("GIBBON_GPU_BLOCK_SIZE");
    if (env != NULL && env[0]) return gib_cuda_block_size();
    if (n <= 32768) return 32;
    if (n <= 262144) return 128;
    return 256;
}

static inline int gib_cuda_num_devices(void) {
    static int cached = -1;
    if (cached < 0) {
        int ndev = 1;
        cudaGetDeviceCount(&ndev);
        if (ndev < 1) ndev = 1;
        if (ndev > 8) ndev = 8;
        const char *env = getenv("GIBBON_GPU_NUM_DEVICES");
        if (env != NULL && env[0]) {
            int req = atoi(env);
            if (req >= 1 && req <= ndev) cached = req;
            else if (req > ndev) cached = ndev;
            else cached = 1;
        } else {
            cached = 1;
        }
    }
    return cached;
}

/* ============================================================================
 * Pure-VRAM Read-Only GibVector Device Cache (per-GPU cudaMalloc staging)
 * Eliminates UVM page-table overhead for hot read-only arrays (pts, qs, xs).
 * ============================================================================ */

#define GIB_VEC_CACHE_MAX 64
typedef struct {
    const void *h_ptr;
    size_t      bytes;
    int         dev_id;
    void       *d_ptr;
} GibVecDevCacheEntry;

static GibVecDevCacheEntry gib_vec_dev_cache[GIB_VEC_CACHE_MAX];
static int gib_vec_dev_cache_n = 0;

static inline const void *gib_cuda_vec_dev_ptr(const GibVector *v, int dev_id) {
    if (!v || !v->data || v->upper <= 0) return NULL;
    size_t bytes = (size_t)v->upper * v->elt_size;
    for (int i = 0; i < gib_vec_dev_cache_n; i++) {
        if (gib_vec_dev_cache[i].h_ptr == v->data &&
            gib_vec_dev_cache[i].bytes == bytes &&
            gib_vec_dev_cache[i].dev_id == dev_id) {
            return gib_vec_dev_cache[i].d_ptr;
        }
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != dev_id) cudaSetDevice(dev_id);
    void *d_ptr = NULL;
    gib_cuda_check(cudaMalloc(&d_ptr, bytes), "cudaMalloc vec cache");
    gib_cuda_check(cudaMemcpy(d_ptr, v->data, bytes, cudaMemcpyHostToDevice), "cudaMemcpy vec cache");
    if (prev_dev != dev_id) cudaSetDevice(prev_dev);
    if (gib_vec_dev_cache_n < GIB_VEC_CACHE_MAX) {
        gib_vec_dev_cache[gib_vec_dev_cache_n].h_ptr  = v->data;
        gib_vec_dev_cache[gib_vec_dev_cache_n].bytes  = bytes;
        gib_vec_dev_cache[gib_vec_dev_cache_n].dev_id = dev_id;
        gib_vec_dev_cache[gib_vec_dev_cache_n].d_ptr  = d_ptr;
        gib_vec_dev_cache_n++;
    }
    return d_ptr;
}

/* ============================================================================
 * Byte-safe host/device packed cursor reads (used by host transcoder & fallback)
 * ============================================================================ */

static inline __host__ __device__ GibPackedTag gib_cuda_read_tag(GibCursor p) {
    return *(const GibPackedTag *)p;
}

static inline __host__ __device__ GibInt gib_cuda_read_int(GibCursor p) {
    GibInt v = 0;
    memcpy(&v, p, sizeof(GibInt));
    return v;
}

static inline __host__ __device__ GibFloat gib_cuda_read_float(GibCursor p) {
    GibFloat v = 0.0f;
    memcpy(&v, p, sizeof(GibFloat));
    return v;
}

static inline __host__ __device__ GibBool gib_cuda_read_bool(GibCursor p) {
    GibBool v = 0;
    memcpy(&v, p, sizeof(GibBool));
    return v;
}

static inline __host__ __device__ GibChar gib_cuda_read_char(GibCursor p) {
    GibChar v = 0;
    memcpy(&v, p, sizeof(GibChar));
    return v;
}

static inline __host__ __device__ GibSym gib_cuda_read_sym(GibCursor p) {
    GibSym v = 0;
    memcpy(&v, p, sizeof(GibSym));
    return v;
}

static inline __host__ __device__ GibCursor gib_cuda_read_cursor(GibCursor p) {
    GibCursor v = NULL;
    memcpy(&v, p, sizeof(GibCursor));
    return v;
}

static inline __host__ __device__ uintptr_t gib_cuda_read_uintptr(GibCursor p) {
    uintptr_t v = 0;
    memcpy(&v, p, sizeof(uintptr_t));
    return v;
}

static inline __host__ __device__ void gib_cuda_write_tag(GibCursor p, GibPackedTag v) {
    *(GibPackedTag *)p = v;
}

static inline __host__ __device__ void gib_cuda_write_int(GibCursor p, GibInt v) {
    memcpy(p, &v, sizeof(GibInt));
}

static inline __host__ __device__ void gib_cuda_write_float(GibCursor p, GibFloat v) {
    memcpy(p, &v, sizeof(GibFloat));
}

static inline __host__ __device__ void gib_cuda_write_bool(GibCursor p, GibBool v) {
    memcpy(p, &v, sizeof(GibBool));
}

static inline __host__ __device__ void gib_cuda_write_char(GibCursor p, GibChar v) {
    memcpy(p, &v, sizeof(GibChar));
}

static inline __host__ __device__ void gib_cuda_write_sym(GibCursor p, GibSym v) {
    memcpy(p, &v, sizeof(GibSym));
}

static inline __host__ __device__ void gib_cuda_write_cursor(GibCursor p, GibCursor v) {
    memcpy(p, &v, sizeof(GibCursor));
}

static inline __host__ __device__ void gib_cuda_write_uintptr(GibCursor p, uintptr_t v) {
    memcpy(p, &v, sizeof(uintptr_t));
}

/* Resolve indirection/redirection chains on host during packed-to-GPU conversion */
static inline GibCursor gib_host_resolve_indirs(GibCursor p) {
    while (1) {
        GibPackedTag tag = *(const GibPackedTag *)p;
        if (tag == GIB_INDIRECTION_TAG || tag == GIB_REDIRECTION_TAG) {
            uintptr_t tagged = gib_cuda_read_uintptr(p + 1);
            p = (GibCursor)GIB_UNTAG(tagged);
        } else {
            return p;
        }
    }
}

/* ============================================================================
 * Device vector accessors (with __ldg read-only cache path on GPU)
 * ============================================================================ */

#include <type_traits>

template <typename T>
static inline __host__ __device__ T gib_cuda_vec_nth(const GibVector *v, GibInt i) {
    const char *base = (const char *)v->data;
    const T *ptr = (const T *)(base + (v->lower + i) * v->elt_size);
#ifdef __CUDA_ARCH__
    if constexpr (std::is_arithmetic<T>::value) {
        return __ldg(ptr);
    } else {
        return *ptr;
    }
#else
    return *ptr;
#endif
}

template <typename T>
static inline __host__ __device__ void gib_cuda_vec_set(GibVector *v, GibInt i, T val) {
    char *base = (char *)v->data;
    *(T *)(base + (v->lower + i) * v->elt_size) = val;
}

static inline __host__ __device__ GibInt gib_cuda_vec_length(const GibVector *v) {
    return v->upper - v->lower;
}

static inline bool gib_cuda_vecs_overlap(const GibVector *a, const GibVector *b) {
    if (!a || !b || !a->data || !b->data) return false;
    uintptr_t a0 = (uintptr_t)((const char *)a->data + a->lower * a->elt_size);
    uintptr_t a1 = (uintptr_t)((const char *)a->data + a->upper * a->elt_size);
    uintptr_t b0 = (uintptr_t)((const char *)b->data + b->lower * b->elt_size);
    uintptr_t b1 = (uintptr_t)((const char *)b->data + b->upper * b->elt_size);
    return (a0 < b1) && (b0 < a1);
}

template <typename S>
static inline __device__ S gib_ldg_struct(const S *ptr) {
    S out;
    const uint4 *src = (const uint4 *)ptr;
    uint4 *dst = (uint4 *)&out;
    constexpr int n = (int)(sizeof(S) / sizeof(uint4));
    #pragma unroll
    for (int k = 0; k < n; k++) {
        dst[k] = __ldg(src + k);
    }
    return out;
}

static inline __host__ __device__ GibInt gib_cuda_expll(GibInt base, GibInt exp) {
    GibInt res = 1;
    GibInt b = base;
    GibInt e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

/* ============================================================================
 * Generic Tree-Layout Permutation Builders (Host-side, O(N))
 *
 * Given N raw nodes in DFS order (root = 0) with `max_arity` child indices per
 * node in `children[i * max_arity + k]` (-1 if no child):
 *   - BFS:       level-order breadth-first layout (top levels contiguous)
 *   - DFS:       identity (preorder DFS layout, ablation baseline)
 *   - vEB:       blocked-BFS cache-oblivious layout (micro-trees of height 4 = 15 nodes)
 *   - Eytzinger: implicit-child heap indexing (left = 2i+1, right = 2i+2)
 * ============================================================================ */

/* Compute maximum tree depth (root = depth 0) from raw children array */
static inline int32_t gib_compute_max_depth(int32_t n, int arity, const int32_t *children) {
    if (n <= 0) return 0;
    int32_t *depth = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    int32_t *q = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t head = 0, tail = 0, max_d = 0;
    q[tail++] = 0;
    while (head < tail) {
        int32_t u = q[head++];
        int32_t du = depth[u];
        if (du > max_d) max_d = du;
        for (int k = 0; k < arity; k++) {
            int32_t c = children[u * arity + k];
            if (c >= 0 && c < n) {
                depth[c] = du + 1;
                q[tail++] = c;
            }
        }
    }
    free(depth);
    free(q);
    return max_d;
}

static inline void gib_build_order_bfs(
    int32_t n, int max_arity, const int32_t *children,
    int32_t *old_to_new, int32_t *new_to_old)
{
    int32_t *queue = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t head = 0, tail = 0;
    queue[tail++] = 0;
    while (head < tail) {
        int32_t u = queue[head];
        new_to_old[head] = u;
        old_to_new[u] = head;
        head++;
        for (int k = 0; k < max_arity; k++) {
            int32_t c = children[u * max_arity + k];
            if (c >= 0) queue[tail++] = c;
        }
    }
    free(queue);
}

static inline void gib_build_order_dfs(
    int32_t n, int32_t *old_to_new, int32_t *new_to_old)
{
    for (int32_t i = 0; i < n; i++) {
        old_to_new[i] = i;
        new_to_old[i] = i;
    }
}

/* Blocked-BFS (van Emde Boas style): pack micro-trees of height H=4 (up to 15
 * binary nodes) contiguously in BFS order, then recurse BFS on the fringe
 * roots below each micro-tree. Every 4 tree hops stay in 1 contiguous block. */
static inline void gib_build_order_veb(
    int32_t n, int max_arity, const int32_t *children,
    int32_t *old_to_new, int32_t *new_to_old)
{
    const int BLOCK_HEIGHT = 4;
    int32_t *block_roots = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *local_q = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *local_d = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t br_head = 0, br_tail = 0;
    int32_t out_pos = 0;

    block_roots[br_tail++] = 0;
    while (br_head < br_tail) {
        int32_t root = block_roots[br_head++];
        int32_t lq_head = 0, lq_tail = 0;
        local_q[lq_tail] = root;
        local_d[lq_tail] = 0;
        lq_tail++;

        while (lq_head < lq_tail) {
            int32_t u = local_q[lq_head];
            int32_t d = local_d[lq_head];
            lq_head++;
            new_to_old[out_pos] = u;
            old_to_new[u] = out_pos;
            out_pos++;
            for (int k = 0; k < max_arity; k++) {
                int32_t c = children[u * max_arity + k];
                if (c < 0) continue;
                if (d + 1 < BLOCK_HEIGHT) {
                    local_q[lq_tail] = c;
                    local_d[lq_tail] = d + 1;
                    lq_tail++;
                } else {
                    block_roots[br_tail++] = c;
                }
            }
        }
    }

    free(block_roots);
    free(local_q);
    free(local_d);
}

/* Try Eytzinger implicit-index layout for binary trees (max_arity == 2).
 * Returns true and sets *out_len + *out_new_to_old (malloc'd, -1 for empty slots)
 * if the tree is dense enough (max_idx < 4*n and max_idx < 16M).
 * Returns false if sparse/unbalanced, so caller falls back to BFS-AoS. */
static inline bool gib_try_build_order_eytzinger(
    int32_t n, int max_arity, const int32_t *children,
    int32_t *out_len, int32_t **out_new_to_old)
{
    if (max_arity != 2 || n <= 0) return false;

    const int64_t max_allowed = (int64_t)n * 4 < (1LL << 24) ? (int64_t)n * 4 : (1LL << 24);
    int32_t *q_node = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int64_t *q_idx  = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int32_t head = 0, tail = 0;
    int64_t max_idx = 0;

    q_node[tail] = 0;
    q_idx[tail]  = 0;
    tail++;

    bool ok = true;
    while (head < tail) {
        int32_t u = q_node[head];
        int64_t idx = q_idx[head];
        head++;
        if (idx > max_idx) max_idx = idx;
        if (idx >= max_allowed) {
            ok = false;
            break;
        }
        int32_t c0 = children[u * 2 + 0];
        int32_t c1 = children[u * 2 + 1];
        if (c0 >= 0) {
            q_node[tail] = c0;
            q_idx[tail]  = idx * 2 + 1;
            tail++;
        }
        if (c1 >= 0) {
            q_node[tail] = c1;
            q_idx[tail]  = idx * 2 + 2;
            tail++;
        }
    }

    if (!ok) {
        free(q_node);
        free(q_idx);
        return false;
    }

    int32_t len = (int32_t)(max_idx + 1);
    int32_t *new_to_old = (int32_t *)malloc((size_t)len * sizeof(int32_t));
    for (int32_t i = 0; i < len; i++) new_to_old[i] = -1;
    for (int32_t i = 0; i < tail; i++) {
        new_to_old[q_idx[i]] = q_node[i];
    }

    free(q_node);
    free(q_idx);
    *out_len = len;
    *out_new_to_old = new_to_old;
    return true;
}

#endif /* _GIBBON_CUDA_LAYOUT_RTS_CUH */
