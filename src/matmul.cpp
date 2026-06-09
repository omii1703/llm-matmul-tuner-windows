/**
 * matmul.cpp — Tunable Matrix Multiplication Kernel (Windows compatible)
 *
 * Compile-time parameters (passed via /D flags with MSVC, or -D with MinGW):
 *   TILE_M, TILE_N, TILE_K   — tile sizes for i/j/k loops
 *   UNROLL_FACTOR             — manual loop-unroll depth
 *   USE_PREFETCH              — 0/1 prefetch hints (ignored on MSVC, used on GCC)
 *
 * Runtime parameters (argv):
 *   matmul.exe <N> <num_threads> <num_warmup> <num_trials>
 *
 * Output (one line, space-separated):
 *   <N> <threads> <tile_m> <tile_n> <tile_k> <unroll> <prefetch> <gflops> <avg_ms> <correct>
 */

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

#ifdef _OPENMP
  #include <omp.h>
#endif

// ------------------------------------------------------------------
// Compile-time tuning knobs
// ------------------------------------------------------------------
#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_N
#define TILE_N 64
#endif
#ifndef TILE_K
#define TILE_K 64
#endif
#ifndef UNROLL_FACTOR
#define UNROLL_FACTOR 4
#endif
#ifndef USE_PREFETCH
#define USE_PREFETCH 1
#endif

// ------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------
static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(
        steady_clock::now().time_since_epoch()).count();
}

static void fill_random(float* A, int n) {
    for (int i = 0; i < n * n; ++i)
        A[i] = static_cast<float>(rand()) / RAND_MAX - 0.5f;
}

// ------------------------------------------------------------------
// Tiled matrix multiply  C = A * B  (row-major, square NxN)
// ------------------------------------------------------------------
static void matmul_tiled(const float* A, const float* B, float* C, int N)
{
    const int tm = TILE_M;
    const int tn = TILE_N;
    const int tk = TILE_K;

    memset(C, 0, sizeof(float) * N * N);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) collapse(2)
    #endif
    for (int i = 0; i < N; i += tm) {
        for (int j = 0; j < N; j += tn) {
            for (int k = 0; k < N; k += tk) {

                int i_end = (std::min)(i + tm, N);
                int j_end = (std::min)(j + tn, N);
                int k_end = (std::min)(k + tk, N);

                for (int ii = i; ii < i_end; ++ii) {
                    for (int kk = k; kk < k_end; ++kk) {
                        float a_val = A[ii * N + kk];

#if USE_PREFETCH && defined(__GNUC__)
                        __builtin_prefetch(&B[(kk + 1) * N + j], 0, 1);
#endif
                        const float* b_row = &B[kk * N + j];
                        float*       c_row = &C[ii * N + j];

                        int jj   = 0;
                        int jlen = j_end - j;

#if UNROLL_FACTOR >= 8
                        for (; jj <= jlen - 8; jj += 8) {
                            c_row[jj+0] += a_val * b_row[jj+0];
                            c_row[jj+1] += a_val * b_row[jj+1];
                            c_row[jj+2] += a_val * b_row[jj+2];
                            c_row[jj+3] += a_val * b_row[jj+3];
                            c_row[jj+4] += a_val * b_row[jj+4];
                            c_row[jj+5] += a_val * b_row[jj+5];
                            c_row[jj+6] += a_val * b_row[jj+6];
                            c_row[jj+7] += a_val * b_row[jj+7];
                        }
#elif UNROLL_FACTOR >= 4
                        for (; jj <= jlen - 4; jj += 4) {
                            c_row[jj+0] += a_val * b_row[jj+0];
                            c_row[jj+1] += a_val * b_row[jj+1];
                            c_row[jj+2] += a_val * b_row[jj+2];
                            c_row[jj+3] += a_val * b_row[jj+3];
                        }
#elif UNROLL_FACTOR >= 2
                        for (; jj <= jlen - 2; jj += 2) {
                            c_row[jj+0] += a_val * b_row[jj+0];
                            c_row[jj+1] += a_val * b_row[jj+1];
                        }
#endif
                        for (; jj < jlen; ++jj)
                            c_row[jj] += a_val * b_row[jj];
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------
// Correctness check vs naive triple-loop (small N only)
// ------------------------------------------------------------------
static bool verify(const float* A, const float* B, const float* C, int N) {
    const int CHECK = (std::min)(N, 64);
    for (int i = 0; i < CHECK; ++i) {
        for (int j = 0; j < CHECK; ++j) {
            double ref = 0.0;
            for (int k = 0; k < N; ++k)
                ref += static_cast<double>(A[i * N + k]) * B[k * N + j];
            float err = std::abs(static_cast<float>(ref) - C[i * N + j]);
            if (err > 1e-2f * std::abs(static_cast<float>(ref)) + 1e-4f)
                return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------
// main
// ------------------------------------------------------------------
int main(int argc, char* argv[]) {
    int N           = 512;
    int num_threads = 1;
    int num_warmup  = 2;
    int num_trials  = 5;

    if (argc > 1) N           = atoi(argv[1]);
    if (argc > 2) num_threads = atoi(argv[2]);
    if (argc > 3) num_warmup  = atoi(argv[3]);
    if (argc > 4) num_trials  = atoi(argv[4]);

#ifdef _OPENMP
    omp_set_num_threads(num_threads);
#endif

    srand(42);
    std::vector<float> A(N * N), B(N * N), C(N * N);
    fill_random(A.data(), N);
    fill_random(B.data(), N);

    for (int w = 0; w < num_warmup; ++w)
        matmul_tiled(A.data(), B.data(), C.data(), N);

    std::vector<double> times(num_trials);
    for (int t = 0; t < num_trials; ++t) {
        double t0 = now_ms();
        matmul_tiled(A.data(), B.data(), C.data(), N);
        times[t] = now_ms() - t0;
    }

    double avg_ms = 0;
    for (double d : times) avg_ms += d;
    avg_ms /= num_trials;

    double flops  = 2.0 * N * N * N;
    double gflops = flops / (avg_ms * 1e6);

    bool correct = verify(A.data(), B.data(), C.data(), N);

    printf("%d %d %d %d %d %d %d %.4f %.2f %s\n",
           N, num_threads,
           TILE_M, TILE_N, TILE_K,
           UNROLL_FACTOR, USE_PREFETCH,
           gflops, avg_ms,
           correct ? "OK" : "FAIL");

    return correct ? 0 : 1;
}
