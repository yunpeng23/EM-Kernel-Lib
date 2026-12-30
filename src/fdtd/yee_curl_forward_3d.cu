#include "fdtd/yee_curl_forward_3d.cuh"

extern "C" __global__ void yee_curl_forward_3d(
    const R* field, R* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz) {
    const long long N = nx * ny * nz;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= 3 * N) return;

    const long long c = tid / N;
    const long long n = tid % N;

    const long long syz = ny * nz;
    const long long i = n / syz;
    const long long r = n % syz;
    const long long j = r / nz;
    const long long k = r % nz;

    const long long ip = (i + 1) % nx;
    const long long jp = (j + 1) % ny;
    const long long kp = (k + 1) % nz;

    const long long xp = ip * syz + j * nz + k;
    const long long yp = i * syz + jp * nz + k;
    const long long zp = i * syz + j * nz + kp;

    const R* f0 = field;
    const R* f1 = field + N;
    const R* f2 = field + 2 * N;

    R val;
    if (c == 0) {
        val = (f2[yp] - f2[n]) / dy - (f1[zp] - f1[n]) / dz;
    } else if (c == 1) {
        val = (f0[zp] - f0[n]) / dz - (f2[xp] - f2[n]) / dx;
    } else {
        val = (f1[xp] - f1[n]) / dx - (f0[yp] - f0[n]) / dy;
    }

    out[tid] = val;
}
