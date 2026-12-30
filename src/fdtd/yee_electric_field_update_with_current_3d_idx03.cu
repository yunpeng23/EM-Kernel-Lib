#include "fdtd/yee_electric_field_update_with_current_3d.cuh"

extern "C" __global__ void yee_electric_field_update_with_current_3d(
    const R* e, const R* h, const R* epsilon, const R* sigma, const R* j, R* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz, R dt) {
    const long long N = nx * ny * nz;

    const long long kk = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long jj = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y;
    const long long gz = static_cast<long long>(blockIdx.z);
    const long long i = gz / 3;
    const long long c = gz % 3;
    if (i >= nx || jj >= ny || kk >= nz) return;

    const long long n = i * ny * nz + jj * nz + kk;
    const long long tid = c * N + n;
    if (tid >= 3 * N) return;

    const long long syz = ny * nz;

    const long long im = (i + nx - 1) % nx;
    const long long jm = (jj + ny - 1) % ny;
    const long long km = (kk + nz - 1) % nz;

    const long long xm = im * syz + jj * nz + kk;
    const long long ym = i * syz + jm * nz + kk;
    const long long zm = i * syz + jj * nz + km;

    const R* hx = h;
    const R* hy = h + N;
    const R* hz = h + 2 * N;

    R curl;
    if (c == 0) {
        curl = (hz[n] - hz[ym]) / dy - (hy[n] - hy[zm]) / dz;
    } else if (c == 1) {
        curl = (hx[n] - hx[zm]) / dz - (hz[n] - hz[xm]) / dx;
    } else {
        curl = (hy[n] - hy[xm]) / dx - (hx[n] - hx[ym]) / dy;
    }

    R eps = epsilon[tid];
    R sig = sigma[tid];
    R half_dt = dt * (R)0.5;
    R a = eps - sig * half_dt;
    R b = eps + sig * half_dt;

    out[tid] = (a * e[tid] + dt * (curl - j[tid])) / b;
}
