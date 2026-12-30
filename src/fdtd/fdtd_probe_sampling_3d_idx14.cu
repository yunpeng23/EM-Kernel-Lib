#include "fdtd/fdtd_probe_sampling_3d.cuh"

extern "C" __global__ void fdtd_probe_sampling_3d(const R* field, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx*ny*((nz+1)/2);
    const long long start = static_cast<long long>(blockIdx.x)*blockDim.x*4+threadIdx.x;
    #pragma unroll
    for (int lane=0; lane<4; ++lane) {
        const long long n = start + lane*blockDim.x;
        if (n >= N) break;
        const long long width = (nz+1)/2;
        out[n] = field[nz%2 == 0 ? 2*n : (n/width)*nz+2*(n%width)];
    }
}
