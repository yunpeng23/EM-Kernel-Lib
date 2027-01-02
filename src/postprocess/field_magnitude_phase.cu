#include "postprocess/field_magnitude_phase.cuh"


template <typename T> struct polar_math;

template <> struct polar_math<float> {
    static __device__ __forceinline__ float mag(float re, float im) { return hypotf(re, im); }
    static __device__ __forceinline__ float phase(float im, float re) { return atan2f(im, re); }
};

template <> struct polar_math<double> {
    static __device__ __forceinline__ double mag(double re, double im) { return hypot(re, im); }
    static __device__ __forceinline__ double phase(double im, double re) { return atan2(im, re); }
};

extern "C" __global__ void field_magnitude_phase(
    const R* u, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx * ny * nz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const R ur = u[n];
    const R ui = u[N + n];
    const R magnitude = polar_math<R>::mag(ur, ui);
    R phase = polar_math<R>::phase(ui, ur);
    if (ur == R(0) && ui == R(0)) phase = R(0);
    out[n] = magnitude;
    out[N + n] = phase;
}
