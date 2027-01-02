#include "fem/fem_matrix_free_apply.cuh"
#include <cuda_runtime.h>

extern "C" __global__ void fem_matrix_free_apply(
    const R* local, const long long* dofs, const R* x, R* y,
    long long M, long long N) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M) return;

    R xg[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const long long gj = dofs[(long long)j * M + n];
        if (gj >= 0 && gj < N) {
            xg[j] = x[gj];
        } else {
            xg[j] = (R)0;
        }
    }

#pragma unroll
    for (int i = 0; i < 6; ++i) {
        R sum = (R)0;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            sum += local[((long long)i * 6 + j) * M + n] * xg[j];
        }
        const long long gi = dofs[(long long)i * M + n];
        if (gi >= 0 && gi < N) {
            atomicAdd(y + gi, sum);
        }
    }
}
