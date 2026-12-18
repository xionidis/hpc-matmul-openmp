/*
 * matmul_bench.c - Dense double-precision matrix multiplication study (C = A x B)
 *
 * Four progressively optimised kernels, all computing the same result:
 *
 *   1. naive_ijk      Textbook triple loop. Inner loop strides down a column of B.
 *   2. reordered_ikj  Loop interchange. Inner loop is unit-stride over B and C.
 *   3. blocked        ikj kernel applied to BLOCK x BLOCK tiles so the working set
 *                     (one tile each of A, B, C) stays resident in L1/L2.
 *   4. blocked_omp    Same tiled kernel, C tiles distributed over OpenMP threads.
 *
 * Every kernel is checked against the naive result (max absolute error), timed with
 * omp_get_wtime(), and reported as time, GFLOP/s (2*N^3 / t) and speedup vs. naive.
 * Results are printed to stdout and written to a CSV file for plot_results.py.
 *
 * Usage:  ./matmul_bench [-n N1,N2,...] [-b BLOCK] [-t T1,T2,...] [-r REPS] [-o FILE]
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_LIST       32
#define DEFAULT_BLOCK  64
#define DEFAULT_REPS   3
#define ALIGNMENT      64
#define TOLERANCE      1e-9     /* max abs error accepted vs. the naive reference */

typedef void (*kernel_fn)(const double *restrict A, const double *restrict B,
                          double *restrict C, int n, int bs);

/* ------------------------------------------------------------------------- */
/* Kernels. All matrices are n x n, row-major, C is fully overwritten.        */
/* ------------------------------------------------------------------------- */

/* 1. Naive ijk: B is read with stride n in the inner loop (cache-hostile). */
static void matmul_naive(const double *restrict A, const double *restrict B,
                         double *restrict C, int n, int bs)
{
    (void)bs;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++)
                sum += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = sum;
        }
    }
}

/* 2. Loop reordered ikj: A[i][k] is a scalar, B and C rows are walked contiguously. */
static void matmul_ikj(const double *restrict A, const double *restrict B,
                       double *restrict C, int n, int bs)
{
    (void)bs;
    for (int i = 0; i < n; i++) {
        double *restrict Ci = C + (size_t)i * n;
        for (int j = 0; j < n; j++)
            Ci[j] = 0.0;
        for (int k = 0; k < n; k++) {
            const double a = A[(size_t)i * n + k];
            const double *restrict Bk = B + (size_t)k * n;
            for (int j = 0; j < n; j++)
                Ci[j] += a * Bk[j];
        }
    }
}

/*
 * Computes one C tile: C[ii:ii+bs, jj:jj+bs] = sum over k-tiles of A-tile x B-tile.
 * Shared by the serial and OpenMP kernels so the only difference between stages
 * 3 and 4 is the parallel directive.
 */
static inline void compute_tile(const double *restrict A, const double *restrict B,
                                double *restrict C, int n, int bs, int ii, int jj)
{
    const int imax = (ii + bs < n) ? ii + bs : n;
    const int jmax = (jj + bs < n) ? jj + bs : n;

    for (int i = ii; i < imax; i++)
        for (int j = jj; j < jmax; j++)
            C[(size_t)i * n + j] = 0.0;

    for (int kk = 0; kk < n; kk += bs) {
        const int kmax = (kk + bs < n) ? kk + bs : n;
        for (int i = ii; i < imax; i++) {
            double *restrict Ci = C + (size_t)i * n;
            for (int k = kk; k < kmax; k++) {
                const double a = A[(size_t)i * n + k];
                const double *restrict Bk = B + (size_t)k * n;
                for (int j = jj; j < jmax; j++)
                    Ci[j] += a * Bk[j];
            }
        }
    }
}

/* 3. Cache blocked (tiled), single thread. */
static void matmul_blocked(const double *restrict A, const double *restrict B,
                           double *restrict C, int n, int bs)
{
    for (int ii = 0; ii < n; ii += bs)
        for (int jj = 0; jj < n; jj += bs)
            compute_tile(A, B, C, n, bs, ii, jj);
}

/*
 * 4. Cache blocked + OpenMP. Each (ii, jj) pair owns a distinct C tile, so threads
 * never write to the same element and no synchronisation is needed. The k-loop is
 * kept inside the tile so each thread accumulates its C tile in cache.
 */
static void matmul_blocked_omp(const double *restrict A, const double *restrict B,
                               double *restrict C, int n, int bs)
{
#pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += bs)
        for (int jj = 0; jj < n; jj += bs)
            compute_tile(A, B, C, n, bs, ii, jj);
}

/* ------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* ------------------------------------------------------------------------- */

/* Deterministic xorshift64* generator -> uniform doubles in [-1, 1). */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static double rand_signed_unit(void)
{
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    uint64_t r = rng_state * 0x2545F4914F6CDD1DULL;
    return (double)(r >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static double *alloc_matrix(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, ALIGNMENT, n * n * sizeof(double)) != 0) {
        fprintf(stderr, "error: cannot allocate %zu x %zu matrix\n", n, n);
        exit(EXIT_FAILURE);
    }
    return (double *)p;
}

static double max_abs_diff(const double *X, const double *Y, size_t len)
{
    double m = 0.0;
    for (size_t i = 0; i < len; i++) {
        double d = fabs(X[i] - Y[i]);
        if (d > m)
            m = d;
    }
    return m;
}

/* Best-of-reps wall-clock time of one kernel invocation, in seconds. */
static double time_kernel(kernel_fn fn, const double *A, const double *B, double *C,
                          int n, int bs, int reps)
{
    double best = INFINITY;
    for (int r = 0; r < reps; r++) {
        double t0 = omp_get_wtime();
        fn(A, B, C, n, bs);
        double t = omp_get_wtime() - t0;
        if (t < best)
            best = t;
    }
    return best;
}

/* Parses "a,b,c" into out[]; returns the count, or 0 on error. */
static int parse_int_list(const char *s, int *out, int max)
{
    char buf[256];
    int count = 0;
    if (strlen(s) >= sizeof buf)
        return 0;
    strcpy(buf, s);
    for (char *tok = strtok(buf, ","); tok != NULL; tok = strtok(NULL, ",")) {
        char *end;
        long v = strtol(tok, &end, 10);
        if (*end != '\0' || v <= 0 || v > 1000000 || count >= max)
            return 0;
        out[count++] = (int)v;
    }
    return count;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [-n N1,N2,...] [-b BLOCK] [-t T1,T2,...] [-r REPS] [-o FILE]\n"
            "  -n  matrix sizes            (default 512,1024,2048)\n"
            "  -b  tile size for kernels 3,4 (default %d)\n"
            "  -t  OpenMP thread counts    (default 1,2,4,8)\n"
            "  -r  repetitions, best time kept for kernels 2-4 (default %d)\n"
            "      The naive kernel always runs once: it is also the reference.\n"
            "  -o  CSV output file         (default results.csv)\n",
            prog, DEFAULT_BLOCK, DEFAULT_REPS);
}

static void report(FILE *csv, const char *kernel, int n, int threads, int bs,
                   double t, double t_naive, double err)
{
    double gflops  = 2.0 * (double)n * (double)n * (double)n / (t * 1e9);
    double speedup = t_naive / t;
    int    ok      = err < TOLERANCE;

    printf("  %-14s N=%-5d thr=%-2d  time=%9.4f s  %8.2f GFLOP/s  speedup=%7.2fx  "
           "max|err|=%.2e  %s\n",
           kernel, n, threads, t, gflops, speedup, err, ok ? "PASS" : "FAIL");
    fprintf(csv, "%s,%d,%d,%d,%.6f,%.4f,%.4f,%.3e,%s\n", kernel, n, threads, bs, t,
            gflops, speedup, err, ok ? "PASS" : "FAIL");
}

/* ------------------------------------------------------------------------- */
/* Main                                                                       */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    int sizes[MAX_LIST]   = {512, 1024, 2048};
    int nsizes            = 3;
    int threads[MAX_LIST] = {1, 2, 4, 8};
    int nthreads          = 4;
    int bs                = DEFAULT_BLOCK;
    int reps              = DEFAULT_REPS;
    const char *out_path  = "results.csv";

    int opt;
    while ((opt = getopt(argc, argv, "n:b:t:r:o:h")) != -1) {
        switch (opt) {
        case 'n':
            nsizes = parse_int_list(optarg, sizes, MAX_LIST);
            if (nsizes == 0) { usage(argv[0]); return EXIT_FAILURE; }
            break;
        case 't':
            nthreads = parse_int_list(optarg, threads, MAX_LIST);
            if (nthreads == 0) { usage(argv[0]); return EXIT_FAILURE; }
            break;
        case 'b':
            bs = atoi(optarg);
            if (bs <= 0) { usage(argv[0]); return EXIT_FAILURE; }
            break;
        case 'r':
            reps = atoi(optarg);
            if (reps <= 0) { usage(argv[0]); return EXIT_FAILURE; }
            break;
        case 'o':
            out_path = optarg;
            break;
        case 'h':
        default:
            usage(argv[0]);
            return opt == 'h' ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }

    FILE *csv = fopen(out_path, "w");
    if (!csv) {
        perror(out_path);
        return EXIT_FAILURE;
    }
    fprintf(csv, "kernel,n,threads,block_size,time_s,gflops,speedup_vs_naive,"
                 "max_abs_err,verified\n");

    printf("matmul_bench - dense DGEMM study (double precision, row-major)\n");
    printf("  compiler : %s\n", __VERSION__);
#ifdef _OPENMP
    printf("  OpenMP   : %d, %d logical processors available\n", _OPENMP,
           omp_get_num_procs());
#endif
    printf("  tile size: %d  (3 tiles = %.1f KiB)   reps: %d   output: %s\n\n", bs,
           3.0 * bs * bs * sizeof(double) / 1024.0, reps, out_path);

    int failures = 0;

    for (int s = 0; s < nsizes; s++) {
        const int    n   = sizes[s];
        const size_t len = (size_t)n * n;

        double *A     = alloc_matrix(n);
        double *B     = alloc_matrix(n);
        double *C     = alloc_matrix(n);
        double *C_ref = alloc_matrix(n);

        for (size_t i = 0; i < len; i++) {
            A[i] = rand_signed_unit();
            B[i] = rand_signed_unit();
        }

        printf("N = %d  (%.2f GFLOP per multiplication)\n", n,
               2.0 * n * (double)n * n / 1e9);

        /* Stage 1: naive. Its output is the reference for all other kernels. */
        omp_set_num_threads(1);
        double t_naive = time_kernel(matmul_naive, A, B, C_ref, n, bs, 1);
        report(csv, "naive_ijk", n, 1, 0, t_naive, t_naive, 0.0);

        /* Stage 2: loop reordered. */
        double t = time_kernel(matmul_ikj, A, B, C, n, bs, reps);
        double err = max_abs_diff(C, C_ref, len);
        failures += !(err < TOLERANCE);
        report(csv, "reordered_ikj", n, 1, 0, t, t_naive, err);

        /* Stage 3: cache blocked, single thread. */
        t = time_kernel(matmul_blocked, A, B, C, n, bs, reps);
        err = max_abs_diff(C, C_ref, len);
        failures += !(err < TOLERANCE);
        report(csv, "blocked", n, 1, bs, t, t_naive, err);

        /* Stage 4: cache blocked + OpenMP, one run per thread count. */
        for (int ti = 0; ti < nthreads; ti++) {
            omp_set_num_threads(threads[ti]);
            t = time_kernel(matmul_blocked_omp, A, B, C, n, bs, reps);
            err = max_abs_diff(C, C_ref, len);
            failures += !(err < TOLERANCE);
            report(csv, "blocked_omp", n, threads[ti], bs, t, t_naive, err);
        }
        printf("\n");

        free(A);
        free(B);
        free(C);
        free(C_ref);
    }

    fclose(csv);
    printf("Wrote %s. Verification: %s\n", out_path,
           failures ? "FAILED (see FAIL rows above)" : "all kernels PASS");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
