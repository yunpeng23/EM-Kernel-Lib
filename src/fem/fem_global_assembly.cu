#include "fem/fem_global_assembly.cuh"
#include <cuda_runtime.h>

extern "C" __global__ void fem_global_assembly(
    const R* local, const long long* dofs,
    const long long* row_ptr, const long long* col_idx,
    R* data, long long M, long long N, long long nnz) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = 36 * M;
    if (tid >= total) return;

    const long long pair = tid / M;
    const long long n = tid - pair * M;
    const int i = (int)(pair / 6);
    const int j = (int)(pair % 6);
    const long long r = dofs[(long long)i * M + n];
    const long long c = dofs[(long long)j * M + n];

    const long long row_lo = row_ptr[r];
    const long long row_hi = row_ptr[r + 1];
    long long lo = row_lo;
    long long hi = row_hi;
    while (lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if (col_idx[mid] < c) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < row_hi && col_idx[lo] == c) {
        atomicAdd(data + lo, local[pair * M + n]);
    }
}
