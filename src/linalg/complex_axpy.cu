#include "linalg/complex_axpy.cuh"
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

extern "C" __global__ void complex_axpy(
    const C* x, const C* y, C* out, long long n, R alpha_re, R alpha_im) {
    const long long q = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= n) return;
    const C alpha = K::pair(alpha_re, alpha_im);
    out[q] = K::add(K::mul(alpha, x[q]), y[q]);
}
// candidate cuda_opt08 host fast path only
