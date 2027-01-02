#include "geophysics/apparent_resistivity.cuh"

__device__ __forceinline__ float _atan2_r(float y, float x) { return atan2f(y, x); }
__device__ __forceinline__ double _atan2_r(double y, double x) { return atan2(y, x); }
__device__ __forceinline__ float _sqrt_r(float x) { return sqrtf(x); }
__device__ __forceinline__ double _sqrt_r(double x) { return sqrt(x); }
__device__ __forceinline__ float _abs_r(float x) { return fabsf(x); }
__device__ __forceinline__ double _abs_r(double x) { return fabs(x); }
__device__ __forceinline__ float _max_r(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double _max_r(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ float _rho_r(float xr, float xi, float sqrt_omega, float sqrt_mu) {
    const float m = _max_r(_abs_r(xr), _abs_r(xi));
    if (m == 0.0f) return 0.0f;
    const float ar = xr / m;
    const float ai = xi / m;
    const float t = (m / sqrt_omega) / sqrt_mu;
    return (ar * ar + ai * ai) * (t * t);
}
__device__ __forceinline__ double _rho_r(double xr, double xi, double sqrt_omega, double sqrt_mu) {
    const double m = _max_r(_abs_r(xr), _abs_r(xi));
    if (m == 0.0) return 0.0;
    const double ar = xr / m;
    const double ai = xi / m;
    const double t = (m / sqrt_omega) / sqrt_mu;
    return (ar * ar + ai * ai) * (t * t);
}

extern "C" __global__ void apparent_resistivity(
    const R* z, R* out, long long nx, R omega, R mu) {
    const long long i = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (i >= nx) return;

    const R sqrt_omega = _sqrt_r(omega);
    const R sqrt_mu = _sqrt_r(mu);
    // z: (2,2,2,nx) [re/im][row E x,y][col H x,y][site].
    // Z_xy is row 0, col 1 (flat prefix 1, imag prefix 5);
    // Z_yx is row 1, col 0 (flat prefix 2, imag prefix 6).
    const R xy_r = z[nx + i];
    const R xy_i = z[5 * nx + i];
    const R yx_r = z[2 * nx + i];
    const R yx_i = z[6 * nx + i];

    const R rho_xy = _rho_r(xy_r, xy_i, sqrt_omega, sqrt_mu);
    const R rho_yx = _rho_r(yx_r, yx_i, sqrt_omega, sqrt_mu);
    const R phi_xy = (xy_r == R(0) && xy_i == R(0)) ? R(0) : _atan2_r(xy_i, xy_r);
    const R phi_yx = (yx_r == R(0) && yx_i == R(0)) ? R(0) : _atan2_r(yx_i, yx_r);

    // out: (2,2,nx) [quantity 0=rho_a, 1=phi][mode 0=xy, 1=yx][site].
    out[i] = rho_xy;
    out[nx + i] = rho_yx;
    out[2 * nx + i] = phi_xy;
    out[3 * nx + i] = phi_yx;
}
