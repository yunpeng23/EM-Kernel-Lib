#include "fdtd/fdtd_source_injection_3d.cuh"

extern "C" __global__ void fdtd_source_injection_3d(const R* field, const R* source, R* out, long long nx, long long ny, long long nz, R scale) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    out[n] = field[n]+scale*source[n];
}
