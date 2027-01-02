#include "postprocess/electromagnetic_loss_density.cuh"

extern "C" __global__ void electromagnetic_loss_density(
    const R* e, const R* h, const R* sigma_e, const R* sigma_m,
    R* out, long long nx, long long ny, long long nz) {
    const long long N = nx * ny * nz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;
    R sum = R(0);
    for (int c = 0; c < 3; ++c) {
        const long long m = static_cast<long long>(c) * N + n;
        const R er = e[m];
        const R ei = e[3 * N + m];
        const R hr = h[m];
        const R hi = h[3 * N + m];
        sum += sigma_e[m] * (er * er + ei * ei) + sigma_m[m] * (hr * hr + hi * hi);
    }
    out[n] = R(0.5) * sum;
}
