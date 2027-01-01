#include "linalg/complex_csr_spmv.cuh"
#include <cuda_runtime.h>

template <typename T> struct linalg_complex_type;
template <> struct linalg_complex_type<float> { typedef float2 type; };
template <> struct linalg_complex_type<double> { typedef double2 type; };
typedef typename linalg_complex_type<R>::type C;

extern "C" __global__ void complex_csr_spmv(
    const C* data, const long long* indices, const long long* indptr,
    const C* x, C* y, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long start = indptr[i];
    long long end = indptr[i + 1];
    R re = R(0);
    R im = R(0);
    for (long long k = start; k < end; ++k) {
        C a = data[k];
        C b = x[indices[k]];
        re += a.x * b.x - a.y * b.y;
        im += a.x * b.y + a.y * b.x;
    }
    C value;
    value.x = re;
    value.y = im;
    y[i] = value;
}
