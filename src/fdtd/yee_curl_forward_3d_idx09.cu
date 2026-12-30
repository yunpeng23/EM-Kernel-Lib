#include "fdtd/yee_curl_forward_3d.cuh"

extern "C" __global__ void yee_curl_forward_3d(
    const R* field, R* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz) {
    const long long N = nx * ny * nz;
    const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long j = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y;
    const long long i = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const long long syz = ny * nz;
    const long long n = i * syz + j * nz + k;

    const long long ip = (i + 1 < nx) ? (i + 1) : 0;
    const long long jp = (j + 1 < ny) ? (j + 1) : 0;
    const long long kp = (k + 1 < nz) ? (k + 1) : 0;

    const long long xp = ip * syz + j * nz + k;
    const long long yp = i * syz + jp * nz + k;
    const long long zp = i * syz + j * nz + kp;

    const R* f0 = field;
    const R* f1 = field + N;
    const R* f2 = field + 2 * N;

    out[n] = (f2[yp] - f2[n]) / dy - (f1[zp] - f1[n]) / dz;
    out[N + n] = (f0[zp] - f0[n]) / dz - (f2[xp] - f2[n]) / dx;
    out[2 * N + n] = (f1[xp] - f1[n]) / dx - (f0[yp] - f0[n]) / dy;
}
