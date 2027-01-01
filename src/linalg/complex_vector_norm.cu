#include "linalg/complex_vector_norm.cuh"

template <typename T> struct LinComplex2;
template <> struct LinComplex2<float> { using type = float2; };
template <> struct LinComplex2<double> { using type = double2; };
using Cplx = typename LinComplex2<R>::type;

extern "C" __global__ void complex_vector_norm(
    const Cplx* x, R* scratch, int* counter, R* out, long long n) {
    __shared__ R buf[1024];
    const int tid = threadIdx.x;
    R sum = R(0);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
         i < n; i += stride) {
        const Cplx v = x[i];
        sum += v.x * v.x + v.y * v.y;
    }
    buf[tid] = sum;
    __syncthreads();
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) buf[tid] += buf[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        scratch[blockIdx.x] = buf[0];
        __threadfence();
        const int ticket = atomicAdd(counter, 1);
        if (ticket == static_cast<int>(gridDim.x) - 1) {
            R total = R(0);
            const volatile R* sc = scratch;
            for (unsigned int b = 0; b < gridDim.x; ++b) total += sc[b];
            out[0] = static_cast<R>(sqrt(static_cast<double>(total)));
        }
    }
}
