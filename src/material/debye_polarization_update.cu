#include "material/debye_polarization_update.cuh"

extern "C" __global__ void debye_polarization_update(
    const R* state, const R* e, const R* tau, const R* delta_eps, R* out,
    long long nx, long long ny, long long nz, R dt, R eps0) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const R h = dt / tau[q];
    const R inv = static_cast<R>(1) / (static_cast<R>(1) + h);
    const R coef = (h * eps0) * delta_eps[q] * inv;

    out[q] = state[q] * inv + coef * e[q];
    out[count + q] = state[count + q] * inv + coef * e[count + q];
    out[2 * count + q] = state[2 * count + q] * inv +
                         coef * e[2 * count + q];
}
