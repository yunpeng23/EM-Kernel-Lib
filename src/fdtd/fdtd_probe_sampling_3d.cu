#include "fdtd/fdtd_probe_sampling_3d.cuh"

extern "C" __global__ void fdtd_probe_sampling_3d(const R* field, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx*ny*((nz+1)/2);
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long width = (nz+1)/2;
    out[n] = field[(n/width)*nz+2*(n%width)];
}
