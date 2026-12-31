#include "fdtd/yee_material_interpolation_3d.cuh"

extern "C" __global__ void yee_material_interpolation_3d(
    const R* material, R* out, long long nx, long long ny, long long nz) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long plane = ny * nz;
    const long long i = q / plane;
    const long long rem = q - i * plane;
    const long long j = rem / nz;
    const long long k = rem - j * nz;

    const long long si = (i == 0 ? (nx - 1) : -1) * plane;
    const long long sj = (j == 0 ? (ny - 1) : -1) * nz;
    const long long sk = (k == 0 ? (nz - 1) : -1);

    const long long qi = q + si;
    const long long qj = q + sj;
    const long long qk = q + sk;

    const R ox = (material[q] + material[qj] + material[qk] +
                  material[qj + sk]) * static_cast<R>(0.25);
    const R oy = (material[q] + material[qi] + material[qk] +
                  material[qi + sk]) * static_cast<R>(0.25);
    const R oz = (material[q] + material[qi] + material[qj] +
                  material[qi + sj]) * static_cast<R>(0.25);

    out[q] = ox;
    out[count + q] = oy;
    out[2 * count + q] = oz;
}
