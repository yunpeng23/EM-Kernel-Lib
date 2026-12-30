#include "fdtd/yee_curl_backward_3d.cuh"

extern "C" __global__ void yee_curl_backward_3d(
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

    const long long im = (i + nx - 1) % nx;
    const long long jm = (j + ny - 1) % ny;
    const long long km = (k + nz - 1) % nz;

    const long long xm = im * syz + j * nz + k;
    const long long ym = i * syz + jm * nz + k;
    const long long zm = i * syz + j * nz + km;

    const R* f0 = field;
    const R* f1 = field + N;
    const R* f2 = field + 2 * N;

    R val;
    if (c == 0) {
        val = (f2[n] - f2[ym]) / dy - (f1[n] - f1[zm]) / dz;
    } else if (c == 1) {
        val = (f0[n] - f0[zm]) / dz - (f2[n] - f2[xm]) / dx;
    } else {
        val = (f1[n] - f1[xm]) / dx - (f0[n] - f0[ym]) / dy;
    }

    out[tid] = val;
}
