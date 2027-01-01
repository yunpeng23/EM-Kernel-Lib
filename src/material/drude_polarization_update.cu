#include "material/drude_polarization_update.cuh"

extern "C" __global__ void drude_polarization_update(
    const R* state, const R* e, const R* gamma, const R* omega_p, R* out,
    long long nx, long long ny, long long nz, R dt, R eps0) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const R den = static_cast<R>(1) + dt * gamma[q];
    const R wp = omega_p[q];
    const R drive = (dt * eps0) * (wp * wp);

    const R qx = (state[3 * count + q] + drive * e[q]) / den;
    const R qy = (state[4 * count + q] + drive * e[count + q]) / den;
    const R qz = (state[5 * count + q] + drive * e[2 * count + q]) / den;

    out[q] = state[q] + dt * qx;
    out[count + q] = state[count + q] + dt * qy;
    out[2 * count + q] = state[2 * count + q] + dt * qz;
    out[3 * count + q] = qx;
    out[4 * count + q] = qy;
    out[5 * count + q] = qz;
}
