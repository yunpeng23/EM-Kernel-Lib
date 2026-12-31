#include "fdtd/yee_cpml_magnetic_update_3d.cuh"

extern "C" __global__ void yee_cpml_magnetic_update_3d(
    const R* h, const R* e, const R* psi, const R* mu,
    const R* a, const R* b, const R* kappa, R* out,
    long long nx, long long ny, long long nz, R dx, R dy, R dz, R dt) {
    const long long count = nx * ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long plane = ny * nz;
    const long long i = q / plane;
    const long long rem = q - i * plane;
    const long long j = rem / nz;
    const long long k = rem - j * nz;

    const long long qx = q + (i == nx - 1 ? -(nx - 1LL) : 1LL) * plane;
    const long long qy = q + (j == ny - 1 ? -(ny - 1LL) : 1LL) * nz;
    const long long qz = q + (k == nz - 1 ? -(nz - 1LL) : 1LL);

    const R* ex = e;
    const R* ey = e + count;
    const R* ez = e + 2 * count;

    const R g0 = (ez[qy] - ez[q]) / dy;
    const R g1 = -(ey[qz] - ey[q]) / dz;
    const R g2 = (ex[qz] - ex[q]) / dz;
    const R g3 = -(ez[qx] - ez[q]) / dx;
    const R g4 = (ey[qx] - ey[q]) / dx;
    const R g5 = -(ex[qy] - ex[q]) / dy;

    const long long c0 = q;
    const long long c1 = count + q;
    const long long c2 = 2 * count + q;
    const long long c3 = 3 * count + q;
    const long long c4 = 4 * count + q;
    const long long c5 = 5 * count + q;

    const R p0 = b[c0] * psi[c0] + a[c0] * g0;
    const R p1 = b[c1] * psi[c1] + a[c1] * g1;
    const R p2 = b[c2] * psi[c2] + a[c2] * g2;
    const R p3 = b[c3] * psi[c3] + a[c3] * g3;
    const R p4 = b[c4] * psi[c4] + a[c4] * g4;
    const R p5 = b[c5] * psi[c5] + a[c5] * g5;

    out[3 * count + c0] = p0;
    out[3 * count + c1] = p1;
    out[3 * count + c2] = p2;
    out[3 * count + c3] = p3;
    out[3 * count + c4] = p4;
    out[3 * count + c5] = p5;

    const R d0 = g0 / kappa[c0] + p0;
    const R d1 = g1 / kappa[c1] + p1;
    const R d2 = g2 / kappa[c2] + p2;
    const R d3 = g3 / kappa[c3] + p3;
    const R d4 = g4 / kappa[c4] + p4;
    const R d5 = g5 / kappa[c5] + p5;

    const R curlx = d0 + d1;
    const R curly = d2 + d3;
    const R curlz = d4 + d5;

    out[c0] = h[c0] - dt * curlx / mu[c0];
    out[c1] = h[c1] - dt * curly / mu[c1];
    out[c2] = h[c2] - dt * curlz / mu[c2];
}
