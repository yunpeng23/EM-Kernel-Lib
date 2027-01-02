#include "geophysics/phase_tensor.cuh"

extern "C" __global__ void phase_tensor(
    const R* z, R* out, long long n_sites) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_sites) return;
    const long long s = n_sites;
    // z layout: (2, 2, 2, N) = [Re/Im][row][col][site].
    const R rx00 = z[i];
    const R rx01 = z[s + i];
    const R rx10 = z[2 * s + i];
    const R rx11 = z[3 * s + i];
    const R ry00 = z[4 * s + i];
    const R ry01 = z[5 * s + i];
    const R ry10 = z[6 * s + i];
    const R ry11 = z[7 * s + i];
    // Common scale normalization keeps det and products away from overflow/underflow.
    R scale = static_cast<R>(0);
    const R ax00 = rx00 < static_cast<R>(0) ? -rx00 : rx00;
    const R ax01 = rx01 < static_cast<R>(0) ? -rx01 : rx01;
    const R ax10 = rx10 < static_cast<R>(0) ? -rx10 : rx10;
    const R ax11 = rx11 < static_cast<R>(0) ? -rx11 : rx11;
    const R ay00 = ry00 < static_cast<R>(0) ? -ry00 : ry00;
    const R ay01 = ry01 < static_cast<R>(0) ? -ry01 : ry01;
    const R ay10 = ry10 < static_cast<R>(0) ? -ry10 : ry10;
    const R ay11 = ry11 < static_cast<R>(0) ? -ry11 : ry11;
    if (ax00 > scale) scale = ax00;
    if (ax01 > scale) scale = ax01;
    if (ax10 > scale) scale = ax10;
    if (ax11 > scale) scale = ax11;
    if (ay00 > scale) scale = ay00;
    if (ay01 > scale) scale = ay01;
    if (ay10 > scale) scale = ay10;
    if (ay11 > scale) scale = ay11;
    const R norm = scale > static_cast<R>(0) ? scale : static_cast<R>(1);
    const R x00 = rx00 / norm;
    const R x01 = rx01 / norm;
    const R x10 = rx10 / norm;
    const R x11 = rx11 / norm;
    const R y00 = ry00 / norm;
    const R y01 = ry01 / norm;
    const R y10 = ry10 / norm;
    const R y11 = ry11 / norm;
    // Phi = X^{-1} Y, det X guaranteed nonzero and well-conditioned by caller.
    const R inv_det = static_cast<R>(1) / (x00 * x11 - x01 * x10);
    out[i] = (x11 * y00 - x01 * y10) * inv_det;
    out[s + i] = (x11 * y01 - x01 * y11) * inv_det;
    out[2 * s + i] = (x00 * y10 - x10 * y00) * inv_det;
    out[3 * s + i] = (x00 * y11 - x10 * y01) * inv_det;
}
