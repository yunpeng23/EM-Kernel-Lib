#include "fdtd/yee_nonuniform_curl_3d.cuh"

extern "C" __global__ void yee_nonuniform_curl_3d(
    const R* field, const R* hx, const R* hy, const R* hz, R* out,
    long long nx, long long ny, long long nz) {
    const long long count = nx * ny * nz;
    const long long plane = ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long i = q / plane;
    const long long rem = q - i * plane;
    const long long j = rem / nz;
    const long long k = rem - j * nz;
    const long long ip = (i + 1 == nx) ? 0 : i + 1;
    const long long jp = (j + 1 == ny) ? 0 : j + 1;
    const long long kp = (k + 1 == nz) ? 0 : k + 1;
    const long long qx = ip * plane + j * nz + k;
    const long long qy = i * plane + jp * nz + k;
    const long long qz = i * plane + j * nz + kp;

    const R* fx = field;
    const R* fy = field + count;
    const R* fz = field + 2 * count;

    const R fx0 = fx[q];
    const R fy0 = fy[q];
    const R fz0 = fz[q];

    // D_y^+ F_z - D_z^+ F_y
    const R dy_fz = (ny > 1) ? (fz[qy] - fz0) / hy[j] : static_cast<R>(0);
    const R dz_fy = (nz > 1) ? (fy[qz] - fy0) / hz[k] : static_cast<R>(0);
    out[q] = dy_fz - dz_fy;

    // D_z^+ F_x - D_x^+ F_z
    const R dz_fx = (nz > 1) ? (fx[qz] - fx0) / hz[k] : static_cast<R>(0);
    const R dx_fz = (nx > 1) ? (fz[qx] - fz0) / hx[i] : static_cast<R>(0);
    out[count + q] = dz_fx - dx_fz;

    // D_x^+ F_y - D_y^+ F_x
    const R dx_fy = (nx > 1) ? (fy[qx] - fy0) / hx[i] : static_cast<R>(0);
    const R dy_fx = (ny > 1) ? (fx[qy] - fx0) / hy[j] : static_cast<R>(0);
    out[2 * count + q] = dx_fy - dy_fx;
}
