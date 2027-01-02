#include "linalg/complex_csr_spmv.cuh"
#include <cuda_runtime.h>

template <typename T> struct linalg_complex_type;
template <> struct linalg_complex_type<float> { typedef float2 type; };
template <> struct linalg_complex_type<double> { typedef double2 type; };
typedef typename linalg_complex_type<R>::type C;

__device__ __forceinline__ void linalg_madd(C a, C b, R& re, R& im) {
    re += a.x * b.x - a.y * b.y;
    im += a.x * b.y + a.y * b.x;
}

__device__ __forceinline__ C linalg_make_c(R x, R y) {
    C v;
    v.x = x;
    v.y = y;
    return v;
}

__device__ __forceinline__ bool linalg_al16(const void* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}

struct alignas(16) LinalgCPair {
    C v0;
    C v1;
};

__device__ __forceinline__ LinalgCPair linalg_ld_pair(const C* p) {
    return *reinterpret_cast<const LinalgCPair*>(p);
}

__device__ __forceinline__ void linalg_st_pair(C* p, LinalgCPair v) {
    *reinterpret_cast<LinalgCPair*>(p) = v;
}

extern "C" __global__ void complex_csr_spmv(
    const C* data, const long long* indices, const long long* indptr,
    const C* x, C* y, long long n) {
    const C* __restrict__ ld_data = data;
    const long long* __restrict__ ld_idx = indices;
    const long long* __restrict__ ld_ptr = indptr;
    const C* __restrict__ ld_x = x;
    C* __restrict__ st_out = y;
    const int sublane = threadIdx.x & 3;
    const long long gstride = ((long long)gridDim.x * blockDim.x) >> 2;
    const long long gid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    const long long nsteps = (n - 1) / gstride + 1;
    for (long long s = 0; s < nsteps; ++s) {
        long long i = gid + s * gstride;
        bool active = (i < n);
        long long start = 0;
        long long end = 0;
        if (active) {
            start = ld_ptr[i];
            end = ld_ptr[i + 1];
        }
        R re = R(0);
        R im = R(0);
        for (long long k = start + sublane; k < end; k += 4) {
            linalg_madd(__ldg(ld_data + (k)), __ldg(ld_x + (ld_idx[k])), re, im);
        }
        for (int d = 2; d > 0; d >>= 1) {
            re += __shfl_down_sync(0xffffffffu, re, d, 4);
            im += __shfl_down_sync(0xffffffffu, im, d, 4);
        }
        if (active && sublane == 0) {
            st_out[i] = linalg_make_c(re, im);
        }
    }
}
