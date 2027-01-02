#include "geophysics/tipper_vector.cuh"

__device__ __forceinline__ R tipper_abs_value(R v) {
    return v < static_cast<R>(0) ? -v : v;
}

__device__ __forceinline__ R tipper_max_abs_value(R current, R v) {
    const R a = tipper_abs_value(v);
    return a > current ? a : current;
}

__device__ __forceinline__ void tipper_cdiv(
    R ar, R ai, R br, R bi, R& rr, R& ri) {
    // Smith complex division (R is float or double via REAL_TYPE).
    const R abr = br < static_cast<R>(0) ? -br : br;
    const R abi = bi < static_cast<R>(0) ? -bi : bi;
    if (abr >= abi) {
        const R r = bi / br;
        const R den = br + bi * r;
        rr = (ar + ai * r) / den;
        ri = (ai - ar * r) / den;
    } else {
        const R r = br / bi;
        const R den = br * r + bi;
        rr = (ar * r + ai) / den;
        ri = (ai * r - ar) / den;
    }
}

// Preserve subnormal FP32 operands even when hardware conversion flushes them.
__device__ __forceinline__ double widen(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7f800000u) == 0)
        return (bits & 0x007fffffu) * ((bits >> 31) ? -0x1p-149 : 0x1p-149);
    return static_cast<double>(x);
}
__device__ __forceinline__ double widen(double x) { return x; }

extern "C" __global__ void tipper_vector(
    const R* hh, const R* hv, R* out, long long n_sites) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_sites) return;
    const long long s = n_sites;
    // hh layout: (2, 2, 2, N) = [Re/Im][polarization 0,1][component x,y][site].
    const R hx0r_in = hh[i];
    const R hy0r_in = hh[s + i];
    const R hx1r_in = hh[2 * s + i];
    const R hy1r_in = hh[3 * s + i];
    const R hx0i_in = hh[4 * s + i];
    const R hy0i_in = hh[5 * s + i];
    const R hx1i_in = hh[6 * s + i];
    const R hy1i_in = hh[7 * s + i];
    // hv layout: (2, 2, N) = [Re/Im][polarization 0,1][site].
    const R hz0r_in = hv[i];
    const R hz1r_in = hv[s + i];
    const R hz0i_in = hv[2 * s + i];
    const R hz1i_in = hv[3 * s + i];
    // Common per-site scale keeps all products in range; T is scale invariant.
    R scale = static_cast<R>(0);
    scale = tipper_max_abs_value(scale, hx0r_in);
    scale = tipper_max_abs_value(scale, hy0r_in);
    scale = tipper_max_abs_value(scale, hx1r_in);
    scale = tipper_max_abs_value(scale, hy1r_in);
    scale = tipper_max_abs_value(scale, hx0i_in);
    scale = tipper_max_abs_value(scale, hy0i_in);
    scale = tipper_max_abs_value(scale, hx1i_in);
    scale = tipper_max_abs_value(scale, hy1i_in);
    scale = tipper_max_abs_value(scale, hz0r_in);
    scale = tipper_max_abs_value(scale, hz1r_in);
    scale = tipper_max_abs_value(scale, hz0i_in);
    scale = tipper_max_abs_value(scale, hz1i_in);
    const R divisor = scale > static_cast<R>(0) ? scale : static_cast<R>(1);
    const R hx0r = static_cast<R>(widen(hx0r_in) / widen(divisor));
    const R hy0r = static_cast<R>(widen(hy0r_in) / widen(divisor));
    const R hx1r = static_cast<R>(widen(hx1r_in) / widen(divisor));
    const R hy1r = static_cast<R>(widen(hy1r_in) / widen(divisor));
    const R hx0i = static_cast<R>(widen(hx0i_in) / widen(divisor));
    const R hy0i = static_cast<R>(widen(hy0i_in) / widen(divisor));
    const R hx1i = static_cast<R>(widen(hx1i_in) / widen(divisor));
    const R hy1i = static_cast<R>(widen(hy1i_in) / widen(divisor));
    const R hz0r = static_cast<R>(widen(hz0r_in) / widen(divisor));
    const R hz1r = static_cast<R>(widen(hz1r_in) / widen(divisor));
    const R hz0i = static_cast<R>(widen(hz0i_in) / widen(divisor));
    const R hz1i = static_cast<R>(widen(hz1i_in) / widen(divisor));
    // D = Hx0*Hy1 - Hy0*Hx1 (complex 2x2 determinant, no conjugation).
    const R dr = (hx0r * hy1r - hx0i * hy1i) - (hy0r * hx1r - hy0i * hx1i);
    const R di = (hx0r * hy1i + hx0i * hy1r) - (hy0r * hx1i + hy0i * hx1r);
    // Numerators for Tzx and Tzy.
    const R nxr = (hz0r * hy1r - hz0i * hy1i) - (hy0r * hz1r - hy0i * hz1i);
    const R nxi = (hz0r * hy1i + hz0i * hy1r) - (hy0r * hz1i + hy0i * hz1r);
    const R nyr = (hx0r * hz1r - hx0i * hz1i) - (hz0r * hx1r - hz0i * hx1i);
    const R nyi = (hx0r * hz1i + hx0i * hz1r) - (hz0r * hx1i + hz0i * hx1r);
    R txr, txi, tyr, tyi;
    tipper_cdiv(nxr, nxi, dr, di, txr, txi);
    tipper_cdiv(nyr, nyi, dr, di, tyr, tyi);
    // out layout: (2, 2, N) = [Re/Im][Tzx,Tzy][site].
    out[i] = txr;
    out[s + i] = tyr;
    out[2 * s + i] = txi;
    out[3 * s + i] = tyi;
}
