#include "fdtd/magnetic_dipole_source_3d.cuh"

extern "C" __global__ void magnetic_dipole_source_3d(
    const R* h, const R* m, const R* mu, R* out,
    long long nx, long long ny, long long nz, R dt) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long qy = count + q;
    const long long qz = 2 * count + q;
    out[q] = (mu[q] * h[q] - dt * m[q]) / mu[q];
    out[qy] = (mu[qy] * h[qy] - dt * m[qy]) / mu[qy];
    out[qz] = (mu[qz] * h[qz] - dt * m[qz]) / mu[qz];
}
