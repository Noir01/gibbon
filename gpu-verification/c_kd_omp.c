#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <float.h>
#include <time.h>
#include <omp.h>

typedef struct {
    int32_t pt_idx;
    float split;
    int32_t left;
    int32_t right;
} KDNode;

typedef struct { float key; int32_t idx; } KeyIdx;

static int cmp_key(const void *a, const void *b) {
    const KeyIdx *ka = (const KeyIdx *)a;
    const KeyIdx *kb = (const KeyIdx *)b;
    if (ka->key < kb->key) return -1;
    if (ka->key > kb->key) return 1;
    return (ka->idx < kb->idx) ? -1 : (ka->idx > kb->idx ? 1 : 0);
}

static KDNode *g_nodes;
static int32_t g_next_node;
static const float *g_pts;
static int g_d;

static int32_t build_kd(int32_t *idx, KeyIdx *tmp, int n, int axis) {
    if (n <= 0) return -1;
    for (int i = 0; i < n; i++) {
        tmp[i].key = g_pts[(size_t)idx[i] * g_d + axis];
        tmp[i].idx = idx[i];
    }
    qsort(tmp, (size_t)n, sizeof(KeyIdx), cmp_key);
    for (int i = 0; i < n; i++) idx[i] = tmp[i].idx;
    int m = n / 2;
    int32_t me = g_next_node++;
    g_nodes[me].pt_idx = idx[m];
    g_nodes[me].split = tmp[m].key;
    int next_axis = (axis + 1 == g_d) ? 0 : axis + 1;
    g_nodes[me].left = build_kd(idx, tmp, m, next_axis);
    g_nodes[me].right = build_kd(idx + m + 1, tmp, n - m - 1, next_axis);
    return me;
}

static inline float sqdist(const float *a, const float *b, int d) {
    float s = 0.0f;
    for (int k = 0; k < d; k++) { float t = a[k] - b[k]; s += t * t; }
    return s;
}

static void nearest(int32_t node, const float *q, int axis, float *best_d, int32_t *best_i) {
    if (node < 0) return;
    int32_t pi = g_nodes[node].pt_idx;
    float dist = sqdist(g_pts + (size_t)pi * g_d, q, g_d);
    if (dist < *best_d) { *best_d = dist; *best_i = pi; }
    float diff = q[axis] - g_nodes[node].split;
    int next_axis = (axis + 1 == g_d) ? 0 : axis + 1;
    int32_t near = (diff < 0.0f) ? g_nodes[node].left : g_nodes[node].right;
    int32_t far  = (diff < 0.0f) ? g_nodes[node].right : g_nodes[node].left;
    nearest(near, q, next_axis, best_d, best_i);
    if (diff * diff < *best_d) {
        nearest(far, q, next_axis, best_d, best_i);
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *pts_path = argv[1];
    const char *qs_path = argv[2];
    int np = atoi(argv[3]);
    int nq = atoi(argv[4]);
    int d = atoi(argv[5]);
    int iters = atoi(argv[6]);
    int nthreads = atoi(argv[7]);
    omp_set_num_threads(nthreads);
    g_d = d;

    float *pts = malloc((size_t)np * d * sizeof(float));
    float *qs = malloc((size_t)nq * d * sizeof(float));
    int32_t *out = malloc((size_t)nq * sizeof(int32_t));
    FILE *f = fopen(pts_path, "rb");
    if (fread(pts, sizeof(float), (size_t)np * d, f) != (size_t)np * d) return 2;
    fclose(f);
    f = fopen(qs_path, "rb");
    if (fread(qs, sizeof(float), (size_t)nq * d, f) != (size_t)nq * d) return 3;
    fclose(f);

    g_pts = pts;
    g_nodes = malloc((size_t)np * sizeof(KDNode));
    g_next_node = 0;
    int32_t *idx = malloc((size_t)np * sizeof(int32_t));
    KeyIdx *tmp = malloc((size_t)np * sizeof(KeyIdx));
    for (int i = 0; i < np; i++) idx[i] = i;
    int32_t root = build_kd(idx, tmp, np, 0);
    free(idx); free(tmp);

    for (int it = 0; it < iters; it++) {
        double t0 = now_s();
        #pragma omp parallel for schedule(dynamic, 64) if(nthreads > 1)
        for (int j = 0; j < nq; j++) {
            const float *q = qs + (size_t)j * d;
            float bd = sqdist(pts, q, d);
            int32_t bi = 0;
            nearest(root, q, 0, &bd, &bi);
            out[j] = bi;
        }
        printf("itertime: %.6f\n", now_s() - t0);
    }
    int64_t sum = 0;
    for (int j = 0; j < nq; j++) sum += out[j];
    printf("SUM: %lld\n", (long long)sum);
    return 0;
}
