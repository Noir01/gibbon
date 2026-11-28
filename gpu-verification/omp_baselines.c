#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void report(const char *name, int threads, double *times, int iters, int64_t out, int64_t expected) {
    double cold = times[0];
    double sorted[32];
    int warm_n = (iters > 1) ? (iters - 1) : iters;
    const double *warm_src = (iters > 1) ? (times + 1) : times;
    memcpy(sorted, warm_src, (size_t)warm_n * sizeof(double));
    qsort(sorted, (size_t)warm_n, sizeof(double), cmp_double);
    double med = (warm_n % 2 == 1)
        ? sorted[warm_n / 2]
        : 0.5 * (sorted[warm_n / 2 - 1] + sorted[warm_n / 2]);
    double best = sorted[0];
    printf("%-22s | thr=%2d | cold=%8.3f ms | med=%8.3f ms | best=%8.3f ms | out=%lld (%s)\n",
           name, threads, cold, med, best, (long long)out,
           out == expected ? "EXACT" : "MISMATCH");
}

/* ---- 1. dt_batch ---- */
typedef struct {
    int32_t is_leaf;
    int32_t feat_or_cls;
    float thresh;
    int32_t left;
    int32_t right;
} DTNode;

static int32_t build_dt(DTNode *nodes, int32_t *cnt, int d, int feat, int nfeats) {
    int32_t id = (*cnt)++;
    if (d <= 0) {
        nodes[id].is_leaf = 1;
        nodes[id].feat_or_cls = feat % 7;
        return id;
    }
    nodes[id].is_leaf = 0;
    nodes[id].feat_or_cls = feat;
    nodes[id].thresh = (float)((feat * 37 + d * 13) % 100) * 0.01f;
    nodes[id].left = build_dt(nodes, cnt, d - 1, (feat + 1) % nfeats, nfeats);
    nodes[id].right = build_dt(nodes, cnt, d - 1, (feat + 3) % nfeats, nfeats);
    return id;
}

static inline int64_t predict_dt(const DTNode *nodes, const float *q) {
    int32_t id = 0;
    while (!nodes[id].is_leaf) {
        id = (q[nodes[id].feat_or_cls] < nodes[id].thresh) ? nodes[id].left : nodes[id].right;
    }
    return nodes[id].feat_or_cls;
}

static void bench_dt_batch(int threads, int iters) {
    int depth = 12, nfeats = 16, nq = 2000000;
    DTNode *nodes = (DTNode *)malloc((size_t)(1 << (depth + 1)) * sizeof(DTNode));
    int32_t cnt = 0;
    build_dt(nodes, &cnt, depth, 0, nfeats);
    float *q = (float *)malloc((size_t)nq * nfeats * sizeof(float));
    int64_t *out = (int64_t *)malloc((size_t)nq * sizeof(int64_t));
    for (int64_t i = 0; i < (int64_t)nq * nfeats; i++)
        q[i] = (float)((i * 17 + 11) % 100) * 0.01f;

    double times[32];
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < nq; i++) {
            out[i] = predict_dt(nodes, q + (size_t)i * nfeats);
        }
        times[it] = now_ms() - t0;
    }
    int64_t sum = 0;
    for (int i = 0; i < nq; i++) sum += out[i];
    report("dt_batch", threads, times, iters, sum, 7120000LL);
    free(nodes); free(q); free(out);
}

/* ---- 2. dt_fused_reduce (SoA 4 features) ---- */
static int32_t build_dt_fused(DTNode *nodes, int32_t *cnt, int d, int64_t seed) {
    int32_t id = (*cnt)++;
    if (d <= 0) {
        nodes[id].is_leaf = 1;
        nodes[id].feat_or_cls = (int32_t)(seed % 7);
        return id;
    }
    nodes[id].is_leaf = 0;
    nodes[id].feat_or_cls = (int32_t)(seed % 4);
    nodes[id].thresh = (float)((seed * 37 + 13) % 1000) * 0.001f;
    nodes[id].left = build_dt_fused(nodes, cnt, d - 1, seed * 2 + 1);
    nodes[id].right = build_dt_fused(nodes, cnt, d - 1, seed * 2 + 2);
    return id;
}

static void bench_dt_fused_reduce(int threads, int iters) {
    int depth = 12, n = 2000000;
    DTNode *nodes = (DTNode *)malloc((size_t)(1 << (depth + 1)) * sizeof(DTNode));
    int32_t cnt = 0;
    build_dt_fused(nodes, &cnt, depth, 1);
    float *x0 = (float *)malloc((size_t)n * sizeof(float));
    float *x1 = (float *)malloc((size_t)n * sizeof(float));
    float *x2 = (float *)malloc((size_t)n * sizeof(float));
    float *x3 = (float *)malloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++) {
        x0[i] = (float)((i * 13 + 17) % 1000) * 0.001f;
        x1[i] = (float)((i * 29 + 17) % 1000) * 0.001f;
        x2[i] = (float)((i * 43 + 17) % 1000) * 0.001f;
        x3[i] = (float)((i * 59 + 17) % 1000) * 0.001f;
    }
    double times[32];
    int64_t total = 0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        int64_t acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc) num_threads(threads)
        for (int i = 0; i < n; i++) {
            float f0 = x0[i], f1 = x1[i], f2 = x2[i], f3 = x3[i];
            int32_t id = 0;
            while (!nodes[id].is_leaf) {
                int feat = nodes[id].feat_or_cls;
                float v = (feat == 0) ? f0 : (feat == 1 ? f1 : (feat == 2 ? f2 : f3));
                id = (v < nodes[id].thresh) ? nodes[id].left : nodes[id].right;
            }
            acc += nodes[id].feat_or_cls;
        }
        times[it] = now_ms() - t0;
        total = acc;
    }
    report("dt_fused_reduce", threads, times, iters, total, 5996000LL);
    free(nodes); free(x0); free(x1); free(x2); free(x3);
}

/* ---- 3. kd_batch, kd_deep_batch, kd_range_batch ---- */
typedef struct {
    int32_t is_leaf;
    int32_t axis;
    float split, px, py, pz;
    int32_t left, right;
} KDNode;

static int32_t build_kd(KDNode *nodes, int32_t *cnt, int d, float xlo, float xhi, float ylo, float yhi, float zlo, float zhi) {
    int32_t id = (*cnt)++;
    float mx = (xlo + xhi) * 0.5f, my = (ylo + yhi) * 0.5f, mz = (zlo + zhi) * 0.5f;
    nodes[id].px = mx; nodes[id].py = my; nodes[id].pz = mz;
    if (d <= 0) {
        nodes[id].is_leaf = 1;
        return id;
    }
    nodes[id].is_leaf = 0;
    int axis = d % 3;
    nodes[id].axis = axis;
    if (axis == 0) {
        nodes[id].split = mx;
        nodes[id].left = build_kd(nodes, cnt, d - 1, xlo, mx, ylo, yhi, zlo, zhi);
        nodes[id].right = build_kd(nodes, cnt, d - 1, mx, xhi, ylo, yhi, zlo, zhi);
    } else if (axis == 1) {
        nodes[id].split = my;
        nodes[id].left = build_kd(nodes, cnt, d - 1, xlo, xhi, ylo, my, zlo, zhi);
        nodes[id].right = build_kd(nodes, cnt, d - 1, xlo, xhi, my, yhi, zlo, zhi);
    } else {
        nodes[id].split = mz;
        nodes[id].left = build_kd(nodes, cnt, d - 1, xlo, xhi, ylo, yhi, zlo, mz);
        nodes[id].right = build_kd(nodes, cnt, d - 1, xlo, xhi, ylo, yhi, mz, zhi);
    }
    return id;
}

static float kd_nn(const KDNode *nodes, int32_t id, float qx, float qy, float qz, float best) {
    const KDNode *nd = &nodes[id];
    float dx = qx - nd->px, dy = qy - nd->py, dz = qz - nd->pz;
    float d2 = dx*dx + dy*dy + dz*dz;
    if (d2 < best) best = d2;
    if (nd->is_leaf) return best;
    float qv = (nd->axis == 0) ? qx : (nd->axis == 1 ? qy : qz);
    float diff = qv - nd->split;
    float diff2 = diff * diff;
    int32_t near = (diff < 0.0f) ? nd->left : nd->right;
    int32_t far  = (diff < 0.0f) ? nd->right : nd->left;
    best = kd_nn(nodes, near, qx, qy, qz, best);
    if (diff2 < best) best = kd_nn(nodes, far, qx, qy, qz, best);
    return best;
}

static int64_t kd_range(const KDNode *nodes, int32_t id, float qx, float qy, float qz, float r2) {
    const KDNode *nd = &nodes[id];
    float dx = qx - nd->px, dy = qy - nd->py, dz = qz - nd->pz;
    float d2 = dx*dx + dy*dy + dz*dz;
    int64_t here = (d2 <= r2) ? 1 : 0;
    if (nd->is_leaf) return here;
    float qv = (nd->axis == 0) ? qx : (nd->axis == 1 ? qy : qz);
    float diff = qv - nd->split;
    float diff2 = diff * diff;
    int32_t near = (diff < 0.0f) ? nd->left : nd->right;
    int32_t far  = (diff < 0.0f) ? nd->right : nd->left;
    int64_t c1 = kd_range(nodes, near, qx, qy, qz, r2);
    if (diff2 <= r2) return here + c1 + kd_range(nodes, far, qx, qy, qz, r2);
    return here + c1;
}

static void bench_kd(const char *name, int depth, int is_range, int64_t expected, int threads, int iters) {
    int nq = 500000;
    KDNode *nodes = (KDNode *)malloc((size_t)(1 << (depth + 1)) * sizeof(KDNode));
    int32_t cnt = 0;
    build_kd(nodes, &cnt, depth, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f);
    float *q = (float *)malloc((size_t)nq * 3 * sizeof(float));
    for (int64_t i = 0; i < (int64_t)nq * 3; i++)
        q[i] = (float)((i * 73 + 29) % 1000) * 0.001f;
    float *outf = is_range ? NULL : (float *)malloc((size_t)nq * sizeof(float));
    int64_t *outi = is_range ? (int64_t *)malloc((size_t)nq * sizeof(int64_t)) : NULL;

    double times[32];
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        if (!is_range) {
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < nq; i++) {
                outf[i] = kd_nn(nodes, 0, q[3*i], q[3*i+1], q[3*i+2], 1000000.0f);
            }
        } else {
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (int i = 0; i < nq; i++) {
                outi[i] = kd_range(nodes, 0, q[3*i], q[3*i+1], q[3*i+2], 0.04f);
            }
        }
        times[it] = now_ms() - t0;
    }
    int64_t total = 0;
    if (!is_range) {
        for (int i = 0; i < nq; i++) total += (int64_t)(outf[i] * 10000.0f);
    } else {
        for (int i = 0; i < nq; i++) total += outi[i];
    }
    report(name, threads, times, iters, total, expected);
    free(nodes); free(q); free(outf); free(outi);
}

/* ---- 4. vmap_math & vmap_fused_reduce ---- */
static void bench_vmap_math(int threads, int iters) {
    int n = 4000000;
    float *inp = (float *)malloc((size_t)n * sizeof(float));
    float *out = (float *)malloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++) inp[i] = (float)((i * 31 + 7) % 1000) * 0.001f;
    double times[32];
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < n; i++) {
            float x = inp[i];
            for (int k = 0; k < 16; k++) {
                float y = sqrtf(x * x + 1.25f) + x * 0.5f;
                x = y * 0.5f;
            }
            out[i] = x;
        }
        times[it] = now_ms() - t0;
    }
    int64_t chk = 0;
    for (int i = 0; i < 10000; i++) chk += (int64_t)(out[i] * 100.0f);
    report("vmap_math", threads, times, iters, chk, 990000LL);
    free(inp); free(out);
}

static void bench_vmap_fused_reduce(int threads, int iters) {
    int n = 4000000;
    float *inp = (float *)malloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++) inp[i] = (float)(i % 1000) * 0.01f;
    double times[32];
    int64_t total = 0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        int64_t acc = 0;
        #pragma omp parallel for schedule(static) reduction(+:acc) num_threads(threads)
        for (int i = 0; i < n; i++) {
            float x = inp[i];
            for (int k = 0; k < 16; k++) x = sqrtf(x + 1.25f);
            acc += (int64_t)(x * 100.0f);
        }
        times[it] = now_ms() - t0;
        total = acc;
    }
    report("vmap_fused_reduce", threads, times, iters, total, 688000000LL);
    free(inp);
}

/* ---- 5. tree_fold & tree_fold_light (complete binary tree stored in flat array, frontier-parallel OpenMP) ---- */
typedef struct {
    int64_t val;
    int32_t left;
    int32_t right;
} FoldNode;

static int32_t build_fold(FoldNode *nodes, int32_t *cnt, int d, int64_t seed) {
    int32_t id = (*cnt)++;
    if (d <= 0) {
        nodes[id].val = seed;
        nodes[id].left = -1;
        nodes[id].right = -1;
        return id;
    }
    nodes[id].val = seed % 97;
    nodes[id].left = build_fold(nodes, cnt, d - 1, seed * 2 + 1);
    nodes[id].right = build_fold(nodes, cnt, d - 1, seed * 2 + 2);
    return id;
}

static inline int64_t leaf_work(int64_t x) {
    for (int k = 0; k < 32; k++) x = (x * 1103515245LL + 12345LL) % 2147483647LL;
    return x;
}

static int64_t sum_fold_seq(const FoldNode *nodes, int32_t id, int heavy) {
    if (nodes[id].left < 0) return heavy ? leaf_work(nodes[id].val) : nodes[id].val;
    return nodes[id].val + sum_fold_seq(nodes, nodes[id].right, heavy)
                         + sum_fold_seq(nodes, nodes[id].left, heavy);
}

static void collect_frontier(const FoldNode *nodes, int32_t id, int depth, int32_t *front, int *fcnt, int64_t *top_sum) {
    if (depth == 0 || nodes[id].left < 0) {
        front[(*fcnt)++] = id;
        return;
    }
    *top_sum += nodes[id].val;
    collect_frontier(nodes, nodes[id].left, depth - 1, front, fcnt, top_sum);
    collect_frontier(nodes, nodes[id].right, depth - 1, front, fcnt, top_sum);
}

static void bench_tree_fold(const char *name, int depth, int heavy, int64_t expected, int threads, int iters) {
    int32_t n = (1 << (depth + 1)) - 1;
    FoldNode *nodes = (FoldNode *)malloc((size_t)n * sizeof(FoldNode));
    int32_t cnt = 0;
    build_fold(nodes, &cnt, depth, 1);

    int32_t front[1024];
    double times[32];
    int64_t total = 0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        if (threads == 1) {
            total = sum_fold_seq(nodes, 0, heavy);
        } else {
            int fcnt = 0;
            int64_t top_sum = 0;
            collect_frontier(nodes, 0, 8, front, &fcnt, &top_sum);
            int64_t sub = 0;
            #pragma omp parallel for schedule(static) reduction(+:sub) num_threads(threads)
            for (int i = 0; i < fcnt; i++) {
                sub += sum_fold_seq(nodes, front[i], heavy);
            }
            total = top_sum + sub;
        }
        times[it] = now_ms() - t0;
    }
    report(name, threads, times, iters, total, expected);
    free(nodes);
}

int main(void) {
    int iters = 7;
    int tlist[2] = {1, 24};
    for (int ti = 0; ti < 2; ti++) {
        int thr = tlist[ti];
        bench_dt_batch(thr, iters);
        bench_dt_fused_reduce(thr, iters);
        bench_kd("kd_batch", 10, 0, 11149000LL, thr, iters);
        bench_kd("kd_range_batch", 10, 1, 29041500LL, thr, iters);
        bench_kd("kd_deep_batch", 13, 0, 2960000LL, thr, iters);
        bench_vmap_math(thr, iters);
        bench_vmap_fused_reduce(thr, iters);
        bench_tree_fold("tree_fold", 20, 1, 1125897928166439LL, thr, iters);
        bench_tree_fold("tree_fold_light", 21, 0, 10995213795954LL, thr, iters);
    }
    return 0;
}
