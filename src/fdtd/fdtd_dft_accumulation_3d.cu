#include "fdtd/fdtd_dft_accumulation_3d.cuh"

extern "C" __global__ void fdtd_dft_accumulation_3d(const R* acc, const R* sample, R* out, long long nx, long long ny, long long nz, R phase) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    out[n] = acc[n]+sample[n]*cos(phase);
    out[N+n] = acc[N+n]-sample[n]*sin(phase);
}
