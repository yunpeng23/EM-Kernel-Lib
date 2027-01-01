#include "material/nonlinear_kerr_update.cuh"

extern "C" __global__ void nonlinear_kerr_update(
    const R* e, const R* chi3, R* p_nl,
    long long nx, long long ny, long long nz, R eps0) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const R ex = e[q];
    const R ey = e[count + q];
    const R ez = e[2 * count + q];
    const R intensity = ex * ex + ey * ey + ez * ez;
    const R factor = eps0 * chi3[q] * intensity;

    p_nl[q] = factor * ex;
    p_nl[count + q] = factor * ey;
    p_nl[2 * count + q] = factor * ez;
}
