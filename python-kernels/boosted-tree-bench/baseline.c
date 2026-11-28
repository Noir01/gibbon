// Array-of-structs boosted tree ensemble inference baseline (16-byte nodes,
// iterative loop). Reads the exact same model and feature files as the Gibbon
// programs and supports row-outer (1t / OpenMP) and tree-outer (1t) modes.
//
// usage: baseline NODES NUM_NODES ROOTS NUM_TREES BASE_SCORE FEATURES NUM_ROWS NUM_FEATURES ITERS MODE THREADS
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int32_t feature;
    float value;
    int32_t left;
    int32_t right;
} Node;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static inline float predict_tree(const Node *nodes, int32_t root, const float *x) {
    int32_t i = root;
    while (nodes[i].feature >= 0) {
        i = x[nodes[i].feature] <= nodes[i].value ? nodes[i].left : nodes[i].right;
    }
    return nodes[i].value;
}

int main(int argc, char **argv) {
    if (argc != 12) {
        fprintf(stderr, "usage: %s NODES NUM_NODES ROOTS NUM_TREES BASE_SCORE FEATURES NUM_ROWS NUM_FEATURES ITERS MODE THREADS\n", argv[0]);
        return 2;
    }
    long nn = atol(argv[2]);
    long nt = atol(argv[4]);
    float base_score = strtof(argv[5], NULL);
    long rows = atol(argv[7]);
    long nf = atol(argv[8]);
    long iters = atol(argv[9]);
    const char *mode = argv[10];
    int threads = atoi(argv[11]);

    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("nodes"); return 1; }
    Node *nodes = malloc((size_t)nn * sizeof(Node));
    for (long i = 0; i < nn; i++) {
        long feat, l, r;
        float v;
        if (fscanf(f, "%ld %f %ld %ld", &feat, &v, &l, &r) != 4) {
            fprintf(stderr, "bad nodes file at line %ld\n", i);
            return 1;
        }
        nodes[i] = (Node){ (int32_t)feat, v, (int32_t)l, (int32_t)r };
    }
    fclose(f);

    f = fopen(argv[3], "r");
    if (!f) { perror("roots"); return 1; }
    int32_t *roots = malloc((size_t)nt * sizeof(int32_t));
    for (long i = 0; i < nt; i++) {
        long rt;
        if (fscanf(f, "%ld", &rt) != 1) {
            fprintf(stderr, "bad roots file at line %ld\n", i);
            return 1;
        }
        roots[i] = (int32_t)rt;
    }
    fclose(f);

    f = fopen(argv[6], "r");
    if (!f) { perror("features"); return 1; }
    float *x = malloc((size_t)rows * (size_t)nf * sizeof(float));
    for (long i = 0; i < rows * nf; i++) {
        if (fscanf(f, "%f", &x[i]) != 1) {
            fprintf(stderr, "bad features file at %ld\n", i);
            return 1;
        }
    }
    fclose(f);

    float *out = malloc((size_t)rows * sizeof(float));
    double *times = malloc((size_t)iters * sizeof(double));
    double total = 0.0;
    int tree_outer = strcmp(mode, "tree") == 0;

#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

    for (long it = 0; it < iters; it++) {
        double t0 = now();
        if (tree_outer) {
            for (long r = 0; r < rows; r++) out[r] = base_score;
            for (long t = 0; t < nt; t++) {
                int32_t rt = roots[t];
                for (long r = 0; r < rows; r++) {
                    out[r] += predict_tree(nodes, rt, x + r * nf);
                }
            }
        } else if (threads > 1) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (long r = 0; r < rows; r++) {
                float acc = base_score;
                const float *xr = x + r * nf;
                for (long t = 0; t < nt; t++) {
                    acc += predict_tree(nodes, roots[t], xr);
                }
                out[r] = acc;
            }
        } else {
            for (long r = 0; r < rows; r++) {
                float acc = base_score;
                const float *xr = x + r * nf;
                for (long t = 0; t < nt; t++) {
                    acc += predict_tree(nodes, roots[t], xr);
                }
                out[r] = acc;
            }
        }
        times[it] = now() - t0;
        total += times[it];
        __asm__ volatile("" : : "r"(out) : "memory");
    }

    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    printf("ITERS: %ld\nSIZE: %ld\nBATCHTIME: %e\nSELFTIMED: %e\n", iters, rows, total, times[iters / 2]);
    for (long r = 0; r < rows; r++) {
        int64_t hi = (int64_t)out[r];
        float rem = out[r] - (float)hi;
        int64_t lo = (int64_t)(rem * 1099511627776.0f);
        printf("%ld %ld\n", (long)hi, (long)lo);
    }

    free(times);
    free(out);
    free(x);
    free(roots);
    free(nodes);
    return 0;
}
