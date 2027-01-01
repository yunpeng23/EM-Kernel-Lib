#include "fdtd/plane_wave_tfsf_3d.cuh"

// Single-kernel v1 axis-aligned +z slab TFSF single step.
// One thread handles one (component, cell) pair and writes both
// out[c] = E_c^{n+1} and out[3+c] = H_c^{n+1/2}.  Electric updates
// recompute every needed H^{n+1/2} neighbour locally from the old
// fields, so there is no cross-block dependency and no intermediate
// global buffer.

__device__ __forceinline__ R tfsf_hx_new(
    const R* ey, const R* ez, const R* hx, const R* mux,
    long long q, long long qyp, long long qzp,
    R dy, R dz, R dt) {
    const R curl = (ez[qyp] - ez[q]) / dy - (ey[qzp] - ey[q]) / dz;
    return hx[q] - dt * curl / mux[q];
}

__device__ __forceinline__ R tfsf_hy_new(
    const R* ex, const R* ez, const R* hy, const R* muy, const R* inc_e,
    long long q, long long qxp, long long qzp,
    long long k, long long kp1, long long k_lo, long long k_hi,
    R dx, R dz, R dt) {
    const R t_here = (k >= k_lo && k <= k_hi) ? static_cast<R>(1) : static_cast<R>(0);
    const R t_next = (kp1 >= k_lo && kp1 <= k_hi) ? static_cast<R>(1) : static_cast<R>(0);
    const R ex_zp = ex[qzp] + (t_here - t_next) * inc_e[kp1];
    const R curl = (ex_zp - ex[q]) / dz - (ez[qxp] - ez[q]) / dx;
    return hy[q] - dt * curl / muy[q];
}

__device__ __forceinline__ R tfsf_hz_new(
    const R* ex, const R* ey, const R* hz, const R* muz,
    long long q, long long qxp, long long qyp,
    R dx, R dy, R dt) {
    const R curl = (ey[qxp] - ey[q]) / dx - (ex[qyp] - ex[q]) / dy;
    return hz[q] - dt * curl / muz[q];
}

extern "C" __global__ void plane_wave_tfsf_3d(
    const R* e, const R* h, const R* epsilon, const R* sigma, const R* mu,
    const R* inc_e, const R* inc_h, R* out,
    long long nx, long long ny, long long nz,
    R dx, R dy, R dz, R dt, long long k_lo, long long k_hi) {
    const long long N = nx * ny * nz;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x +
                          static_cast<long long>(threadIdx.x);
    if (tid >= 3 * N) return;

    const long long c = tid / N;
    const long long q = tid % N;

    const long long syz = ny * nz;
    const long long i = q / syz;
    const long long rem = q % syz;
    const long long j = rem / nz;
    const long long k = rem % nz;

    const long long ip1 = (i + 1 == nx) ? 0 : i + 1;
    const long long im1 = (i == 0) ? nx - 1 : i - 1;
    const long long jp1 = (j + 1 == ny) ? 0 : j + 1;
    const long long jm1 = (j == 0) ? ny - 1 : j - 1;
    const long long kp1 = (k + 1 == nz) ? 0 : k + 1;
    const long long km1 = (k == 0) ? nz - 1 : k - 1;

    const long long q_xp = ip1 * syz + j * nz + k;
    const long long q_xm = im1 * syz + j * nz + k;
    const long long q_yp = i * syz + jp1 * nz + k;
    const long long q_ym = i * syz + jm1 * nz + k;
    const long long q_zp = i * syz + j * nz + kp1;
    const long long q_zm = i * syz + j * nz + km1;

    const long long q_zm_xp = ip1 * syz + j * nz + km1;
    const long long q_zm_yp = i * syz + jp1 * nz + km1;
    const long long q_xm_yp = im1 * syz + jp1 * nz + k;
    const long long q_xm_zp = im1 * syz + j * nz + kp1;
    const long long q_ym_xp = ip1 * syz + jm1 * nz + k;
    const long long q_ym_zp = i * syz + jm1 * nz + kp1;

    const R* ex = e;
    const R* ey = e + N;
    const R* ez = e + 2 * N;
    const R* hx = h;
    const R* hy = h + N;
    const R* hz = h + 2 * N;
    const R* mux = mu;
    const R* muy = mu + N;
    const R* muz = mu + 2 * N;

    if (c == 0) {
        const R hxq = tfsf_hx_new(ey, ez, hx, mux, q, q_yp, q_zp, dy, dz, dt);
        const R hyq = tfsf_hy_new(ex, ez, hy, muy, inc_e, q, q_xp, q_zp,
                                  k, kp1, k_lo, k_hi, dx, dz, dt);
        const R hy_zm = tfsf_hy_new(ex, ez, hy, muy, inc_e, q_zm, q_zm_xp, q,
                                    km1, k, k_lo, k_hi, dx, dz, dt);
        const R hzq = tfsf_hz_new(ex, ey, hz, muz, q, q_xp, q_yp, dx, dy, dt);
        const R hz_ym = tfsf_hz_new(ex, ey, hz, muz, q_ym, q_ym_xp, q, dx, dy, dt);

        const R t_here = (k >= k_lo && k <= k_hi) ? static_cast<R>(1) : static_cast<R>(0);
        const R t_prev = (km1 >= k_lo && km1 <= k_hi) ? static_cast<R>(1) : static_cast<R>(0);
        const R hat_prev = hy_zm + (t_here - t_prev) * inc_h[km1];

        const R curl = (hat_prev - hyq) / dz + (hzq - hz_ym) / dy;
        const R eps = epsilon[q];
        const R loss = sigma[q] * dt * static_cast<R>(0.5);
        const R den = eps + loss;
        out[q] = ((eps - loss) * ex[q] + dt * curl) / den;
        out[3 * N + q] = hxq;
    } else if (c == 1) {
        const R hyq = tfsf_hy_new(ex, ez, hy, muy, inc_e, q, q_xp, q_zp,
                                  k, kp1, k_lo, k_hi, dx, dz, dt);
        const R hxq = tfsf_hx_new(ey, ez, hx, mux, q, q_yp, q_zp, dy, dz, dt);
        const R hx_zm = tfsf_hx_new(ey, ez, hx, mux, q_zm, q_zm_yp, q, dy, dz, dt);
        const R hzq = tfsf_hz_new(ex, ey, hz, muz, q, q_xp, q_yp, dx, dy, dt);
        const R hz_xm = tfsf_hz_new(ex, ey, hz, muz, q_xm, q, q_xm_yp, dx, dy, dt);

        const R curl = (hxq - hx_zm) / dz - (hzq - hz_xm) / dx;
        const R eps = epsilon[N + q];
        const R loss = sigma[N + q] * dt * static_cast<R>(0.5);
        const R den = eps + loss;
        out[N + q] = ((eps - loss) * ey[q] + dt * curl) / den;
        out[4 * N + q] = hyq;
    } else {
        const R hzq = tfsf_hz_new(ex, ey, hz, muz, q, q_xp, q_yp, dx, dy, dt);
        const R hyq = tfsf_hy_new(ex, ez, hy, muy, inc_e, q, q_xp, q_zp,
                                  k, kp1, k_lo, k_hi, dx, dz, dt);
        const R hy_xm = tfsf_hy_new(ex, ez, hy, muy, inc_e, q_xm, q, q_xm_zp,
                                    k, kp1, k_lo, k_hi, dx, dz, dt);
        const R hxq = tfsf_hx_new(ey, ez, hx, mux, q, q_yp, q_zp, dy, dz, dt);
        const R hx_ym = tfsf_hx_new(ey, ez, hx, mux, q_ym, q, q_ym_zp, dy, dz, dt);

        const R curl = (hyq - hy_xm) / dx - (hxq - hx_ym) / dy;
        const R eps = epsilon[2 * N + q];
        const R loss = sigma[2 * N + q] * dt * static_cast<R>(0.5);
        const R den = eps + loss;
        out[2 * N + q] = ((eps - loss) * ez[q] + dt * curl) / den;
        out[5 * N + q] = hzq;
    }
}
