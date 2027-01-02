#include "fdfd/maxwell_operator_3d.cuh"

namespace mop_ns {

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

__device__ __forceinline__ V weighted_curl(long long d, long long ix, long long iy, long long iz,
    const V* field, const R* mu_inv, long long nx, long long ny, long long nz,
    R ihx, R ihy, R ihz) {
    const long long p = ix * (ny * nz) + iy * nz + iz;
    return cxmath<R>::scale(curl_forward(d, ix, iy, iz, field, nx, ny, nz, ihx, ihy, ihz), mu_inv[p]);
}

}  // namespace mop_ns


extern "C" __global__ void maxwell_operator_3d(
    const mop_ns::V* field, const R* epsilon, const R* sigma, const R* mu_inv, mop_ns::V* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz, R omega) {

    const long long syz = ny * nz;
    const long long N = nx * syz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const long long i = n / syz;
    const long long r = n % syz;
    const long long j = r / nz;
    const long long k = r % nz;
    const long long im = (i == 0 ? nx - 1 : i - 1);
    const long long jm = (j == 0 ? ny - 1 : j - 1);
    const long long km = (k == 0 ? nz - 1 : k - 1);
    const R ihx = (R)1 / dx;
    const R ihy = (R)1 / dy;
    const R ihz = (R)1 / dz;

    using Cx = mop_ns::cxmath<R>;
    const auto g0 = mop_ns::weighted_curl(0, i, j, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g1 = mop_ns::weighted_curl(1, i, j, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g2 = mop_ns::weighted_curl(2, i, j, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g0_ym = mop_ns::weighted_curl(0, i, jm, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g0_zm = mop_ns::weighted_curl(0, i, j, km, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g1_xm = mop_ns::weighted_curl(1, im, j, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g1_zm = mop_ns::weighted_curl(1, i, j, km, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g2_xm = mop_ns::weighted_curl(2, im, j, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto g2_ym = mop_ns::weighted_curl(2, i, jm, k, field, mu_inv, nx, ny, nz, ihx, ihy, ihz);
    const auto k0 = Cx::sub(Cx::scale(Cx::sub(g2, g2_ym), ihy), Cx::scale(Cx::sub(g1, g1_zm), ihz));
    const auto k1 = Cx::sub(Cx::scale(Cx::sub(g0, g0_zm), ihz), Cx::scale(Cx::sub(g2, g2_xm), ihx));
    const auto k2 = Cx::sub(Cx::scale(Cx::sub(g1, g1_xm), ihx), Cx::scale(Cx::sub(g0, g0_ym), ihy));
    const R mr = -omega * omega * epsilon[n];
    const R mi = omega * sigma[n];
    const auto e0 = field[n];
    const auto e1 = field[N + n];
    const auto e2 = field[2 * N + n];
    out[n] = Cx::add(k0, Cx::pair(mr * e0.x - mi * e0.y, mr * e0.y + mi * e0.x));
    out[N + n] = Cx::add(k1, Cx::pair(mr * e1.x - mi * e1.y, mr * e1.y + mi * e1.x));
    out[2 * N + n] = Cx::add(k2, Cx::pair(mr * e2.x - mi * e2.y, mr * e2.y + mi * e2.x));
}
