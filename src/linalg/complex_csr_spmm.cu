#include "linalg/complex_csr_spmm.cuh"
#include <cuda_runtime.h>

template <typename T> struct linalg_complex_type;
template <> struct linalg_complex_type<float> { typedef float2 type; };
template <> struct linalg_complex_type<double> { typedef double2 type; };
typedef typename linalg_complex_type<R>::type C;

extern "C" __global__ void complex_csr_spmm(
    const C* data, const long long* indices, const long long* indptr,
    const C* B, C* out, long long n, long long nrhs) {
    long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n * nrhs) return;
    long long i = q / nrhs;
    long long j = q - i * nrhs;
    long long start = indptr[i];
    long long end = indptr[i + 1];
    R re = R(0);
    R im = R(0);
    for (long long k = start; k < end; ++k) {
        C a = data[k];
        C b = B[indices[k] * nrhs + j];
        re += a.x * b.x - a.y * b.y;
        im += a.x * b.y + a.y * b.x;
    }
    C value;
    value.x = re;
    value.y = im;
    out[q] = value;
}
