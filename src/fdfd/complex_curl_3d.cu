#include "fdfd/complex_curl_3d.cuh"

static __device__ __forceinline__ C ccsub(C a, C b) {
    C r;
    r.x = a.x - b.x;
    r.y = a.y - b.y;
    return r;
}

static __device__ __forceinline__ C ccsub_scale(C a, C b, R s) {
    C r;
    r.x = (a.x - b.x) * s;
    r.y = (a.y - b.y) * s;
    return r;
}

extern "C" __global__ void complex_curl_3d(
    const C* field, C* out,
    long long nx, long long ny, long long nz,
    R inv_dx, R inv_dy, R inv_dz) {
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

    const long long xp = ((i + 1) % nx) * syz + j * nz + k;
    const long long yp = i * syz + ((j + 1) % ny) * nz + k;
    const long long zp = i * syz + j * nz + ((k + 1) % nz);

    const C* f0 = field;
    const C* f1 = field + N;
    const C* f2 = field + 2 * N;

    C val;
    if (c == 0) {
        val = ccsub(ccsub_scale(f2[yp], f2[n], inv_dy), ccsub_scale(f1[zp], f1[n], inv_dz));
    } else if (c == 1) {
        val = ccsub(ccsub_scale(f0[zp], f0[n], inv_dz), ccsub_scale(f2[xp], f2[n], inv_dx));
    } else {
        val = ccsub(ccsub_scale(f1[xp], f1[n], inv_dx), ccsub_scale(f0[yp], f0[n], inv_dy));
    }
    out[tid] = val;
}
