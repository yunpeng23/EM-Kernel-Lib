#include "fdtd/yee_energy_density_3d.cuh"

extern "C" __global__ void yee_energy_density_3d(const R* e, const R* h, const R* epsilon, const R* mu, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    R sum = 0;
    for (int c=0; c<3; ++c) {
        const long long q = c*N+n;
        sum += epsilon[q]*e[q]*e[q]+mu[q]*h[q]*h[q];
    }
    out[n] = R(0.5)*sum;
}
