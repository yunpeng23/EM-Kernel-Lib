#include "fdfd/frequency_field_recovery_3d.cuh"

namespace frr_ns {

template <typename T> struct cxmath;
template <> struct cxmath<float> {
    using V = float2;
    static __device__ __forceinline__ V pair(float re, float im) {
        V r;
        r.x = re;
        r.y = im;
        return r;
    }
    static __device__ __forceinline__ V add(V a, V b) { return pair(a.x + b.x, a.y + b.y); }
    static __device__ __forceinline__ V sub(V a, V b) { return pair(a.x - b.x, a.y - b.y); }
    static __device__ __forceinline__ V scale(V a, float s) { return pair(a.x * s, a.y * s); }
};
template <> struct cxmath<double> {
    using V = double2;
    static __device__ __forceinline__ V pair(double re, double im) {
        V r;
        r.x = re;
        r.y = im;
        return r;
    }
    static __device__ __forceinline__ V add(V a, V b) { return pair(a.x + b.x, a.y + b.y); }
    static __device__ __forceinline__ V sub(V a, V b) { return pair(a.x - b.x, a.y - b.y); }
    static __device__ __forceinline__ V scale(V a, double s) { return pair(a.x * s, a.y * s); }
};
using V = typename cxmath<R>::V;

__device__ __forceinline__ V curl_forward(long long d, long long ix, long long iy, long long iz,
    const V* field, long long nx, long long ny, long long nz, R ihx, R ihy, R ihz) {
    const long long syz = ny * nz;
    const long long p = ix * syz + iy * nz + iz;
    const long long xp = (ix + 1 == nx ? 0 : ix + 1) * syz + iy * nz + iz;
    const long long yp = ix * syz + (iy + 1 == ny ? 0 : iy + 1) * nz + iz;
    const long long zp = ix * syz + iy * nz + (iz + 1 == nz ? 0 : iz + 1);
    const V* e0 = field;
    const V* e1 = field + nx * syz;
    const V* e2 = field + 2 * nx * syz;
    if (d == 0) {
        return cxmath<R>::sub(cxmath<R>::scale(cxmath<R>::sub(e2[yp], e2[p]), ihy),
                              cxmath<R>::scale(cxmath<R>::sub(e1[zp], e1[p]), ihz));
    }
    if (d == 1) {
        return cxmath<R>::sub(cxmath<R>::scale(cxmath<R>::sub(e0[zp], e0[p]), ihz),
                              cxmath<R>::scale(cxmath<R>::sub(e2[xp], e2[p]), ihx));
    }
    return cxmath<R>::sub(cxmath<R>::scale(cxmath<R>::sub(e1[xp], e1[p]), ihx),
                          cxmath<R>::scale(cxmath<R>::sub(e0[yp], e0[p]), ihy));
}

}  // namespace frr_ns


extern "C" __global__ void frequency_field_recovery_3d(
    const frr_ns::V* field, const R* mu_inv, frr_ns::V* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz, R omega) {
    const long long syz = ny * nz;
    const long long N = nx * syz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const long long i = n / syz;
    const long long r = n % syz;
    const long long j = r / nz;
    const long long k = r % nz;
    const R ihx = (R)1 / dx;
    const R ihy = (R)1 / dy;
    const R ihz = (R)1 / dz;
    const R s = mu_inv[n] / omega;
    using Cx = frr_ns::cxmath<R>;
    const auto c0 = frr_ns::curl_forward(0, i, j, k, field, nx, ny, nz, ihx, ihy, ihz);
    const auto c1 = frr_ns::curl_forward(1, i, j, k, field, nx, ny, nz, ihx, ihy, ihz);
    const auto c2 = frr_ns::curl_forward(2, i, j, k, field, nx, ny, nz, ihx, ihy, ihz);
    out[n] = Cx::pair(-s * c0.y, s * c0.x);
    out[N + n] = Cx::pair(-s * c1.y, s * c1.x);
    out[2 * N + n] = Cx::pair(-s * c2.y, s * c2.x);
}
