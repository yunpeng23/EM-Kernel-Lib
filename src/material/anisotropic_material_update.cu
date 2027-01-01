#include "material/anisotropic_material_update.cuh"

extern "C" __global__ void anisotropic_material_update(
    const R* e, const R* eps_tensor, R* d,
    long long nx, long long ny, long long nz, R eps0) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const R ex = e[q];
    const R ey = e[count + q];
    const R ez = e[2 * count + q];
    const R xx = eps_tensor[q];
    const R yy = eps_tensor[count + q];
    const R zz = eps_tensor[2 * count + q];
    const R xy = eps_tensor[3 * count + q];
    const R xz = eps_tensor[4 * count + q];
    const R yz = eps_tensor[5 * count + q];

    d[q] = eps0 * (xx * ex + xy * ey + xz * ez);
    d[count + q] = eps0 * (xy * ex + yy * ey + yz * ez);
    d[2 * count + q] = eps0 * (xz * ex + yz * ey + zz * ez);
}
