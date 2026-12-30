#include "fdtd/fdtd_cpml_update_3d.cuh"

extern "C" __global__ void fdtd_cpml_update_3d(const R* g, const R* psi, const R* a, const R* b, const R* kappa, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx*ny*nz;
    const long long start = static_cast<long long>(blockIdx.x)*blockDim.x*2+threadIdx.x;
    #pragma unroll
    for (int lane=0; lane<2; ++lane) {
        const long long n = start + lane*blockDim.x;
        if (n >= N) break;
        const R next = fma(b[n], psi[n], a[n]*g[n]);
        out[n] = next;
        out[N+n] = g[n]/kappa[n]+next;
    }
}
