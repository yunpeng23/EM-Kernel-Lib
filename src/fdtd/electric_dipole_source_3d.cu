#include "fdtd/electric_dipole_source_3d.cuh"

extern "C" __global__ void electric_dipole_source_3d(
    const R* e, const R* j, const R* epsilon, R* out,
    long long nx, long long ny, long long nz, R dt) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long qy = count + q;
    const long long qz = 2 * count + q;
    out[q] = (epsilon[q] * e[q] - dt * j[q]) / epsilon[q];
    out[qy] = (epsilon[qy] * e[qy] - dt * j[qy]) / epsilon[qy];
    out[qz] = (epsilon[qz] * e[qz] - dt * j[qz]) / epsilon[qz];
}
