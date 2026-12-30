#include "fdtd/fdtd_dft_accumulation_3d.cuh"

extern "C" __global__ void fdtd_dft_accumulation_3d(const R* acc, const R* sample, R* out, long long nx, long long ny, long long nz, R phase) {
    const long long N = nx*ny*nz;
    const long long start = static_cast<long long>(blockIdx.x)*blockDim.x*2+threadIdx.x;
    #pragma unroll
    for (int lane=0; lane<2; ++lane) {
        const long long n = start + lane*blockDim.x;
        if (n >= N) break;
        out[n] = fma(sample[n], cos(phase), acc[n]);
        out[N+n] = fma(-sample[n], sin(phase), acc[N+n]);
    }
}
