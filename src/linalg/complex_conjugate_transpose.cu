#include "linalg/complex_conjugate_transpose.cuh"
template <typename T> struct cx_pair;

template <> struct cx_pair<float> {
    using V = float2;
    static __device__ __forceinline__ V pair(float re, float im) {
        V value;
        value.x = re;
        value.y = im;
        return value;
    }
    static __device__ __forceinline__ V conj(V a) { return pair(a.x, -a.y); }
    static __device__ __forceinline__ V add(V a, V b) {
        return pair(a.x + b.x, a.y + b.y);
    }
    static __device__ __forceinline__ V mul(V a, V b) {
        return pair(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    static __device__ __forceinline__ V div(V a, V b) {
        float br = b.x;
        float bi = b.y;
        float abr = br < 0.0f ? -br : br;
        float abi = bi < 0.0f ? -bi : bi;
        if (abr >= abi) {
            float r = bi / br;
            float den = br + bi * r;
            return pair((a.x + a.y * r) / den, (a.y - a.x * r) / den);
        }
        float r = br / bi;
        float den = br * r + bi;
        return pair((a.x * r + a.y) / den, (a.y * r - a.x) / den);
    }
};

template <> struct cx_pair<double> {
    using V = double2;
    static __device__ __forceinline__ V pair(double re, double im) {
        V value;
        value.x = re;
        value.y = im;
        return value;
    }
    static __device__ __forceinline__ V conj(V a) { return pair(a.x, -a.y); }
    static __device__ __forceinline__ V add(V a, V b) {
        return pair(a.x + b.x, a.y + b.y);
    }
    static __device__ __forceinline__ V mul(V a, V b) {
        return pair(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    static __device__ __forceinline__ V div(V a, V b) {
        double br = b.x;
        double bi = b.y;
        double abr = br < 0.0 ? -br : br;
        double abi = bi < 0.0 ? -bi : bi;
        if (abr >= abi) {
            double r = bi / br;
            double den = br + bi * r;
            return pair((a.x + a.y * r) / den, (a.y - a.x * r) / den);
        }
        double r = br / bi;
        double den = br * r + bi;
        return pair((a.x * r + a.y) / den, (a.y * r - a.x) / den);
    }
};

using K = cx_pair<R>;
using C = typename K::V;

extern "C" __global__ void complex_conjugate_transpose(
    const C* A, C* out, long long m, long long n) {
    __shared__ C tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const long long j0 = static_cast<long long>(blockIdx.x) * 32;
    const long long i0 = static_cast<long long>(blockIdx.y) * 32;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = ty + r * 8;
        const long long i = i0 + row;
        const long long j = j0 + tx;
        if (i < m && j < n) tile[row][tx] = A[i * n + j];
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = ty + r * 8;
        const long long j = j0 + col;
        const long long i = i0 + tx;
        if (j < n && i < m) out[j * m + i] = K::conj(tile[tx][col]);
    }
}
