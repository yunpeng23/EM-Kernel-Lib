#include "material/conductive_medium_update.cuh"

extern "C" __global__ void conductive_medium_update(
    const R* e, const R* sigma, R* j,
    long long nx, long long ny, long long nz) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const R ex = e[q];
    const R ey = e[count + q];
    const R ez = e[2 * count + q];
    const R s = sigma[q];

    j[q] = s * ex;
    j[count + q] = s * ey;
    j[2 * count + q] = s * ez;
}
