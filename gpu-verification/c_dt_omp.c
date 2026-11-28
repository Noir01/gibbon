#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>

typedef struct {
    int32_t feat;
    float thresh;
    int32_t left;
    int32_t right;
    int32_t cls;
} Node;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *nodes_path = argv[1];
    const char *xs_path = argv[2];
    int n_nodes = atoi(argv[3]);
    int n_rows = atoi(argv[4]);
    int n_feats = atoi(argv[5]);
    int iters = atoi(argv[6]);
    int nthreads = atoi(argv[7]);
    omp_set_num_threads(nthreads);

    Node *nodes = malloc((size_t)n_nodes * sizeof(Node));
    float *xs = malloc((size_t)n_rows * n_feats * sizeof(float));
    int64_t *out = malloc((size_t)n_rows * sizeof(int64_t));

    FILE *f = fopen(nodes_path, "rb");
    if (fread(nodes, sizeof(Node), n_nodes, f) != (size_t)n_nodes) return 2;
    fclose(f);
    f = fopen(xs_path, "rb");
    if (fread(xs, sizeof(float), (size_t)n_rows * n_feats, f) != (size_t)n_rows * n_feats) return 3;
    fclose(f);

    double *times = malloc(iters * sizeof(double));
    for (int it = 0; it < iters; it++) {
        double t0 = now_s();
        #pragma omp parallel for schedule(static) if(nthreads > 1)
        for (int i = 0; i < n_rows; i++) {
            const float *row = xs + (size_t)i * n_feats;
            int idx = 0;
            while (nodes[idx].feat >= 0) {
                idx = (row[nodes[idx].feat] <= nodes[idx].thresh) ? nodes[idx].left : nodes[idx].right;
            }
            out[i] = nodes[idx].cls;
        }
        times[it] = (now_s() - t0) * 1000.0;
        printf("itertime: %.6f\n", times[it] / 1000.0);
    }
    int64_t sum = 0;
    for (int i = 0; i < n_rows; i++) sum += out[i];
    printf("SUM: %lld\n", (long long)sum);
    return 0;
}
