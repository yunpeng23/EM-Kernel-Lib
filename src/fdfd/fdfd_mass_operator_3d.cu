#include "fdfd/fdfd_mass_operator_3d.cuh"

template <typename T> struct cx_vec;
template <> struct cx_vec<float> { typedef float2 type; };
template <> struct cx_vec<double> { typedef double2 type; };
using C = typename cx_vec<R>::type;

extern "C" __global__ void fdfd_mass_operator_3d(
    const C* field, const R* epsilon, const R* sigma, C* out,
    long long count, R omega) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x
                        + static_cast<long long>(threadIdx.x);
    if (n >= count) return;
    const R w2 = omega * omega;
    const R mr = -w2 * epsilon[n];
    const R mi = omega * sigma[n];
    for (int a = 0; a < 3; ++a) {
        const long long idx = static_cast<long long>(a) * count + n;
        const C e = field[idx];
        C r;
        r.x = mr * e.x - mi * e.y;
        r.y = mr * e.y + mi * e.x;
        out[idx] = r;
    }
}
