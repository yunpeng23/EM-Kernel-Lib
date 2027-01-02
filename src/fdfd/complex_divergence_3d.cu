#include "fdfd/complex_divergence_3d.cuh"

static __device__ __forceinline__ C ccsub_scale(C a, C b, R s) {
    C r;
    r.x = (a.x - b.x) * s;
    r.y = (a.y - b.y) * s;
    return r;
}

extern "C" __global__ void complex_divergence_3d(
    const C* flux, C* out,
    long long nx, long long ny, long long nz,
    R inv_dx, R inv_dy, R inv_dz) {
    const long long N = nx * ny * nz;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const long long syz = ny * nz;
    const long long i = tid / syz;
    const long long r = tid % syz;
    const long long j = r / nz;
    const long long k = r % nz;

    const long long xp = ((i + 1) % nx) * syz + j * nz + k;
    const long long yp = i * syz + ((j + 1) % ny) * nz + k;
    const long long zp = i * syz + j * nz + ((k + 1) % nz);

    const C* f0 = flux;
    const C* f1 = flux + N;
    const C* f2 = flux + 2 * N;

    const C dxv = ccsub_scale(f0[xp], f0[tid], inv_dx);
    const C dyv = ccsub_scale(f1[yp], f1[tid], inv_dy);
    const C dzv = ccsub_scale(f2[zp], f2[tid], inv_dz);
    C val;
    val.x = (dxv.x + dyv.x) + dzv.x;
    val.y = (dxv.y + dyv.y) + dzv.y;
    out[tid] = val;
}
