#include "geophysics/impedance_tensor.cuh"

namespace {
struct geophysics_cx {
    R re;
    R im;
};

__device__ __forceinline__ geophysics_cx cmul(geophysics_cx a, geophysics_cx b) {
    geophysics_cx r = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return r;
}

__device__ __forceinline__ geophysics_cx csub(geophysics_cx a, geophysics_cx b) {
    geophysics_cx r = {a.re - b.re, a.im - b.im};
    return r;
}

__device__ __forceinline__ geophysics_cx cdiv(geophysics_cx n, geophysics_cx d, R den) {
    geophysics_cx r = {(n.re * d.re + n.im * d.im) / den,
                       (n.im * d.re - n.re * d.im) / den};
    return r;
}

__device__ __forceinline__ R impedance_absmax(R s, geophysics_cx x) {
    const R ar = x.re < static_cast<R>(0) ? -x.re : x.re;
    const R ai = x.im < static_cast<R>(0) ? -x.im : x.im;
    if (ar > s) s = ar;
    if (ai > s) s = ai;
    return s;
}

__device__ __forceinline__ geophysics_cx impedance_scale(geophysics_cx x, R s) {
    geophysics_cx r = {x.re / s, x.im / s};
    return r;
}
}  // namespace

extern "C" __global__ void impedance_tensor(
    const R* e, const R* h, R* out, long long nx) {
    const long long i = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (i >= nx) return;

    // e, h: (2,2,2,nx) [re/im][polarization 0,1][component x,y][site].
    // H matrix rows = component x,y, columns = polarization 0,1:
    // H = [[Hx^(0), Hx^(1)], [Hy^(0), Hy^(1)]] = [[a, b], [c, d]].
    // Complex slot s = pol*2 + comp is stored at real plane s, imag plane 4+s.
    const R* hr = h + i;
    const R* hi = h + 4 * nx + i;
    const R* er = e + i;
    const R* ei = e + 4 * nx + i;

    geophysics_cx a = {hr[0], hi[0]};
    geophysics_cx b = {hr[2 * nx], hi[2 * nx]};
    geophysics_cx c = {hr[nx], hi[nx]};
    geophysics_cx d = {hr[3 * nx], hi[3 * nx]};

    geophysics_cx e00 = {er[0], ei[0]};           // Ex^(0)
    geophysics_cx e10 = {er[nx], ei[nx]};         // Ey^(0)
    geophysics_cx e01 = {er[2 * nx], ei[2 * nx]}; // Ex^(1)
    geophysics_cx e11 = {er[3 * nx], ei[3 * nx]}; // Ey^(1)

    // Normalize E and H by one common scale based on H so intermediate
    // products and |det|^2 stay finite for uniformly scaled extreme inputs.
    R scale = static_cast<R>(0);
    scale = impedance_absmax(scale, a);
    scale = impedance_absmax(scale, b);
    scale = impedance_absmax(scale, c);
    scale = impedance_absmax(scale, d);
    if (!(scale > static_cast<R>(0))) scale = static_cast<R>(1);
    a = impedance_scale(a, scale);
    b = impedance_scale(b, scale);
    c = impedance_scale(c, scale);
    d = impedance_scale(d, scale);
    e00 = impedance_scale(e00, scale);
    e10 = impedance_scale(e10, scale);
    e01 = impedance_scale(e01, scale);
    e11 = impedance_scale(e11, scale);

    // Z = E H^{-1}; adj(H) = [[d, -b], [-c, a]], det D = a*d - b*c.
    const geophysics_cx det = csub(cmul(a, d), cmul(b, c));
    const R den = det.re * det.re + det.im * det.im;
    const geophysics_cx zxx = cdiv(csub(cmul(e00, d), cmul(e01, c)), det, den);
    const geophysics_cx zxy = cdiv(csub(cmul(e01, a), cmul(e00, b)), det, den);
    const geophysics_cx zyx = cdiv(csub(cmul(e10, d), cmul(e11, c)), det, den);
    const geophysics_cx zyy = cdiv(csub(cmul(e11, a), cmul(e10, b)), det, den);

    // out: (2,2,2,nx) [re/im][row E x,y][col H x,y][site].
    out[i] = zxx.re;
    out[nx + i] = zxy.re;
    out[2 * nx + i] = zyx.re;
    out[3 * nx + i] = zyy.re;
    out[4 * nx + i] = zxx.im;
    out[5 * nx + i] = zxy.im;
    out[6 * nx + i] = zyx.im;
    out[7 * nx + i] = zyy.im;
}
