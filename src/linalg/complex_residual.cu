#include "linalg/complex_residual.cuh"
#include <cuda_runtime.h>

template <typename T> struct linalg_complex_type;
template <> struct linalg_complex_type<float> { typedef float2 type; };
template <> struct linalg_complex_type<double> { typedef double2 type; };
typedef typename linalg_complex_type<R>::type C;

extern "C" __global__ void complex_residual(
    const C* data, const long long* indices, const long long* indptr,
    const C* x, const C* b, C* r, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long start = indptr[i];
    long long end = indptr[i + 1];
    R re = R(0);
    R im = R(0);
    for (long long k = start; k < end; ++k) {
        C a = data[k];
        C v = x[indices[k]];
        re += a.x * v.x - a.y * v.y;
        im += a.x * v.y + a.y * v.x;
    }
    C bi = b[i];
    C value;
    value.x = bi.x - re;
    value.y = bi.y - im;
    r[i] = value;
}
