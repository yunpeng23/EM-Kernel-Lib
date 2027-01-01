#include "linalg/complex_dot_product.cuh"

template <typename T> struct LinComplex2;
template <> struct LinComplex2<float> { using type = float2; };
template <> struct LinComplex2<double> { using type = double2; };
using Cplx = typename LinComplex2<R>::type;

extern "C" __global__ void complex_dot_product(
    const Cplx* x, const Cplx* y, R* scratch, int* counter, Cplx* out, long long n) {
    __shared__ R buf_re[1024];
    __shared__ R buf_im[1024];
    const int tid = threadIdx.x;
    R sre = R(0);
    R sim = R(0);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
         i < n; i += stride) {
        const Cplx a = x[i];
        const Cplx b = y[i];
        sre += a.x * b.x + a.y * b.y;
        sim += a.x * b.y - a.y * b.x;
    }
    buf_re[tid] = sre;
    buf_im[tid] = sim;
    __syncthreads();
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            buf_re[tid] += buf_re[tid + offset];
            buf_im[tid] += buf_im[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        scratch[2 * blockIdx.x] = buf_re[0];
        scratch[2 * blockIdx.x + 1] = buf_im[0];
        __threadfence();
        const int ticket = atomicAdd(counter, 1);
        if (ticket == static_cast<int>(gridDim.x) - 1) {
            R tre = R(0);
            R tim = R(0);
            const volatile R* sc = scratch;
            for (unsigned int b = 0; b < gridDim.x; ++b) {
                tre += sc[2 * b];
                tim += sc[2 * b + 1];
            }
            Cplx res;
            res.x = tre;
            res.y = tim;
            out[0] = res;
        }
    }
}
