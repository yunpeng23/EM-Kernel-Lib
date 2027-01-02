#include "fdfd/fdfd_pml_stretching_3d.cuh"

template <typename T> struct cx_vec;
template <> struct cx_vec<float> { typedef float2 type; };
template <> struct cx_vec<double> { typedef double2 type; };
using C = typename cx_vec<R>::type;

__device__ __forceinline__ C stretch_div(C a, C b) {
    const R br = b.x;
    const R bi = b.y;
    const R abr = br < R(0) ? -br : br;
    const R abi = bi < R(0) ? -bi : bi;
    C r;
    if (abr >= abi) {
        const R t = bi / br;
        const R den = br + bi * t;
        r.x = (a.x + a.y * t) / den;
        r.y = (a.y - a.x * t) / den;
    } else {
        const R t = br / bi;
        const R den = br * t + bi;
        r.x = (a.x * t + a.y) / den;
        r.y = (a.y * t - a.x) / den;
    }
    return r;
}

extern "C" __global__ void fdfd_pml_stretching_3d(
    const C* field, const R* sigma_pml, const R* kappa, C* out,
    long long count, R omega, R eps0) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x
                        + static_cast<long long>(threadIdx.x);
    if (n >= count) return;
    const R we = omega * eps0;
    for (int a = 0; a < 3; ++a) {
        const long long idx = static_cast<long long>(a) * count + n;
        C s;
        s.x = kappa[idx];
        s.y = -(sigma_pml[idx] / we);
        out[idx] = stretch_div(field[idx], s);
    }
}
