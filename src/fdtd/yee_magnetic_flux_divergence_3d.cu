#include "fdtd/yee_magnetic_flux_divergence_3d.cuh"

extern "C" __global__ void yee_magnetic_flux_divergence_3d(
    const R* h, const R* mu, R* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz) {
    const long long N = nx * ny * nz;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const long long syz = ny * nz;
    const long long i = tid / syz;
    const long long r = tid % syz;
    const long long j = r / nz;
    const long long k = r % nz;

    const long long ip = (i + 1) % nx;
    const long long jp = (j + 1) % ny;
    const long long kp = (k + 1) % nz;

    const long long nx_idx = ip * syz + j * nz + k;
    const long long ny_idx = i * syz + jp * nz + k;
    const long long nz_idx = i * syz + j * nz + kp;

    const R* hx = h;
    const R* hy = h + N;
    const R* hz = h + 2 * N;
    const R* mx = mu;
    const R* my = mu + N;
    const R* mz = mu + 2 * N;

    R divx = (mx[nx_idx] * hx[nx_idx] - mx[tid] * hx[tid]) / dx;
    R divy = (my[ny_idx] * hy[ny_idx] - my[tid] * hy[tid]) / dy;
    R divz = (mz[nz_idx] * hz[nz_idx] - mz[tid] * hz[tid]) / dz;

    out[tid] = divx + divy + divz;
}
