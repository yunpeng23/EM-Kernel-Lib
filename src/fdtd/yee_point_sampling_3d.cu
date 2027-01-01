#include "fdtd/yee_point_sampling_3d.cuh"

namespace {
__device__ __forceinline__ long long periodic_index(long long value, long long size) {
    const long long remainder = value % size;
    return remainder < 0 ? remainder + size : remainder;
}
}

extern "C" __global__ void yee_point_sampling_3d(
    const R* __restrict__ field,
    const long long* __restrict__ indices,
    R* __restrict__ out,
    long long C,
    long long nx,
    long long ny,
    long long nz,
    long long N) {
    const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= N) return;

    const long long i = periodic_index(indices[3 * p], nx);
    const long long j = periodic_index(indices[3 * p + 1], ny);
    const long long k = periodic_index(indices[3 * p + 2], nz);

    const long long syz = ny * nz;
    const long long plane = nx * syz;
    const long long offset = i * syz + j * nz + k;

    for (long long c = 0; c < C; ++c) {
        out[c * N + p] = field[c * plane + offset];
    }
}
