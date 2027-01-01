#include "fdtd/multifrequency_dft_3d.cuh"

extern "C" __global__ void multifrequency_dft_3d(
    const R* acc, const R* sample, const R* phase, R* out,
    long long nx, long long ny, long long nz, long long K) {
    const long long N = nx * ny * nz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const R s = sample[n];
    for (long long k = 0; k < K; ++k) {
        const R phi = phase[k];
        const R c = cos(phi);
        const R sn = sin(phi);
        const long long re = k * N + n;
        const long long im = (K + k) * N + n;
        out[re] = fma(s, c, acc[re]);
        out[im] = fma(-s, sn, acc[im]);
    }
}
