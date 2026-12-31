#include "fdtd/yee_material_coefficient_3d.cuh"

extern "C" __global__ void yee_material_coefficient_3d(
    const R* epsilon, const R* sigma, R* out,
    long long nx, long long ny, long long nz, R dt) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long c0 = q;
    const long long c1 = count + q;
    const long long c2 = 2 * count + q;

    const R lossx = sigma[c0] * dt * static_cast<R>(0.5);
    const R lossy = sigma[c1] * dt * static_cast<R>(0.5);
    const R lossz = sigma[c2] * dt * static_cast<R>(0.5);

    const R denx = epsilon[c0] + lossx;
    const R deny = epsilon[c1] + lossy;
    const R denz = epsilon[c2] + lossz;

    out[c0] = (epsilon[c0] - lossx) / denx;
    out[c1] = (epsilon[c1] - lossy) / deny;
    out[c2] = (epsilon[c2] - lossz) / denz;

    out[3 * count + q] = dt / denx;
    out[4 * count + q] = dt / deny;
    out[5 * count + q] = dt / denz;
}
