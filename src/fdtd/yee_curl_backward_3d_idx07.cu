#include "fdtd/yee_curl_backward_3d.cuh"

extern "C" __global__ void yee_curl_backward_3d(
    const R* field, R* out,
    long long arg_nx, long long arg_ny, long long arg_nz, R dx, R dy, R dz) {
    const int nx = arg_nx, ny = arg_ny, nz = arg_nz;
    const int N = nx * ny * nz;
    const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int j = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int i = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const int syz = ny * nz;
    const int n = i * syz + j * nz + k;

    const int im = (i == 0) ? (nx - 1) : (i - 1);
    const int jm = (j == 0) ? (ny - 1) : (j - 1);
    const int km = (k == 0) ? (nz - 1) : (k - 1);

    const int xm = im * syz + j * nz + k;
    const int ym = i * syz + jm * nz + k;
    const int zm = i * syz + j * nz + km;

    const R* f0 = field;
    const R* f1 = field + N;
    const R* f2 = field + 2 * N;

    out[n] = (f2[n] - f2[ym]) / dy - (f1[n] - f1[zm]) / dz;
    out[N + n] = (f0[n] - f0[zm]) / dz - (f2[n] - f2[xm]) / dx;
    out[2 * N + n] = (f1[n] - f1[xm]) / dx - (f0[n] - f0[ym]) / dy;
}
