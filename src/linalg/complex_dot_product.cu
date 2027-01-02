#include "linalg/complex_dot_product.cuh"

template <typename T> struct LinComplex2;
template <> struct LinComplex2<float> { using type = float2; };
template <> struct LinComplex2<double> { using type = double2; };
using Cplx = typename LinComplex2<R>::type;

__device__ __forceinline__ void lin_red_sh(R& a, R& b, R* sm_a, R* sm_b) {
    const int tid = threadIdx.x;
    sm_a[tid] = a;
    sm_b[tid] = b;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            sm_a[tid] += sm_a[tid + off];
            sm_b[tid] += sm_b[tid + off];
        }
        __syncthreads();
    }
    a = sm_a[0];
    b = sm_b[0];
}

__device__ __forceinline__ void lin_red_warp(R& a, R& b, R* sm_a, R* sm_b) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
        b += __shfl_down_sync(0xffffffffu, b, off);
    }
    if (lane == 0) {
        sm_a[wid] = a;
        sm_b[wid] = b;
    }
    __syncthreads();
    if (tid < 32) {
        const int nw = blockDim.x >> 5;
        a = (tid < nw) ? sm_a[tid] : R(0);
        b = (tid < nw) ? sm_b[tid] : R(0);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
            b += __shfl_down_sync(0xffffffffu, b, off);
        }
        if (tid == 0) {
            sm_a[0] = a;
            sm_b[0] = b;
        }
    }
    __syncthreads();
    a = sm_a[0];
    b = sm_b[0];
}

extern "C" __global__ void complex_dot_product(
    const Cplx* x, const Cplx* y, R* scratch, int* counter, Cplx* out, long long n) {
    const int tid = threadIdx.x;
    __shared__ R sm_a[32];
    __shared__ R sm_b[32];
    __shared__ int s_last;
    R a = R(0);
    R b = R(0);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        const Cplx u = x[i];
        const Cplx w = y[i];
        a += u.x * w.x + u.y * w.y;
        b += u.x * w.y - u.y * w.x;
    }
    lin_red_warp(a, b, sm_a, sm_b);
    if (tid == 0) {
        scratch[2 * blockIdx.x] = a;
        scratch[2 * blockIdx.x + 1] = b;
        __threadfence();
        s_last = (atomicAdd(counter, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last != 0) {
        R fa = R(0);
        R fb = R(0);
        const volatile R* sc = scratch;
        for (int k = tid; k < static_cast<int>(gridDim.x); k += blockDim.x) {
            fa += sc[2 * k];
            fb += sc[2 * k + 1];
        }
        lin_red_warp(fa, fb, sm_a, sm_b);
        if (tid == 0) {
            Cplx res;
            res.x = fa;
            res.y = fb;
            out[0] = res;
        }
    }
}
