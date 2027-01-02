#include "linalg/complex_vector_norm.cuh"

template <typename T> struct LinComplex2;
template <> struct LinComplex2<float> { using type = float2; };
template <> struct LinComplex2<double> { using type = double2; };
using Cplx = typename LinComplex2<R>::type;

__device__ __forceinline__ void lin_red_sh1(R& a, R* sm_a) {
    const int tid = threadIdx.x;
    sm_a[tid] = a;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) sm_a[tid] += sm_a[tid + off];
        __syncthreads();
    }
    a = sm_a[0];
}

__device__ __forceinline__ void lin_red_warp1(R& a, R* sm_a) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
    }
    if (lane == 0) sm_a[wid] = a;
    __syncthreads();
    if (tid < 32) {
        const int nw = blockDim.x >> 5;
        a = (tid < nw) ? sm_a[tid] : R(0);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (tid == 0) sm_a[0] = a;
    }
    __syncthreads();
    a = sm_a[0];
}

extern "C" __global__ void complex_vector_norm(
    const Cplx* x, R* scratch, int* counter, R* out, long long n) {
    const int tid = threadIdx.x;
    __shared__ R sm_a[32];
    __shared__ int s_last;
    R a = R(0);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        const Cplx v = x[i];
        a += v.x * v.x + v.y * v.y;
    }
    lin_red_warp1(a, sm_a);
    if (tid == 0) {
        scratch[blockIdx.x] = a;
        __threadfence();
        s_last = (atomicAdd(counter, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last != 0) {
        R fa = R(0);
        const volatile R* sc = scratch;
        for (int k = tid; k < static_cast<int>(gridDim.x); k += blockDim.x) {
            fa += sc[k];
        }
        lin_red_warp1(fa, sm_a);
        if (tid == 0) out[0] = static_cast<R>(sqrt(static_cast<double>(fa)));
    }
}
