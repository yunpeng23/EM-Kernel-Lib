#include "fdtd/yee_fused_step_3d.cuh"

namespace {

__device__ __forceinline__ long long next_index(long long index, long long length) {
    return (index + 1 == length) ? 0 : index + 1;
}

// H(n+1/2) faces recomputed from the old e, h and mu.  Each helper is a pure
// function of the input arrays, so recomputing a neighbour never depends on
// another thread's output.

__device__ __forceinline__ R new_hx(
    const R* e, const R* h, const R* mu,
    long long i, long long j, long long k,
    long long nx, long long ny, long long nz,
    long long count, long long plane,
    R dx, R dy, R dz, R dt) {
    (void)nx;
    const long long q = i * plane + j * nz + k;
    const long long qy = i * plane + next_index(j, ny) * nz + k;
    const long long qz = i * plane + j * nz + next_index(k, nz);
    const R* ey = e + count;
    const R* ez = e + 2 * count;
    const R curl = (ez[qy] - ez[q]) / dy - (ey[qz] - ey[q]) / dz;
    return h[q] - dt * curl / mu[q];
}

__device__ __forceinline__ R new_hy(
    const R* e, const R* h, const R* mu,
    long long i, long long j, long long k,
    long long nx, long long ny, long long nz,
    long long count, long long plane,
    R dx, R dy, R dz, R dt) {
    (void)ny;
    const long long q = i * plane + j * nz + k;
    const long long qx = next_index(i, nx) * plane + j * nz + k;
    const long long qz = i * plane + j * nz + next_index(k, nz);
    const R* ex = e;
    const R* ez = e + 2 * count;
    const R curl = (ex[qz] - ex[q]) / dz - (ez[qx] - ez[q]) / dx;
    return h[count + q] - dt * curl / mu[count + q];
}

__device__ __forceinline__ R new_hz(
    const R* e, const R* h, const R* mu,
    long long i, long long j, long long k,
    long long nx, long long ny, long long nz,
    long long count, long long plane,
    R dx, R dy, R dz, R dt) {
    (void)nz;
    const long long q = i * plane + j * nz + k;
    const long long qx = next_index(i, nx) * plane + j * nz + k;
    const long long qy = i * plane + next_index(j, ny) * nz + k;
    const R* ex = e;
    const R* ey = e + count;
    const R curl = (ey[qx] - ey[q]) / dx - (ex[qy] - ex[q]) / dy;
    return h[2 * count + q] - dt * curl / mu[2 * count + q];
}

}  // namespace

extern "C" __global__ void yee_fused_step_3d(
    const R* e, const R* h, const R* epsilon, const R* sigma, const R* mu,
    R* out, long long nx, long long ny, long long nz,
    R dx, R dy, R dz, R dt) {
    const long long count = nx * ny * nz;
    const long long plane = ny * nz;
    const long long q = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
    if (q >= count) return;

    const long long i = q / plane;
    const long long rem = q - i * plane;
    const long long j = rem / nz;
    const long long k = rem - j * nz;
    const long long im = (i == 0) ? nx - 1 : i - 1;
    const long long jm = (j == 0) ? ny - 1 : j - 1;
    const long long km = (k == 0) ? nz - 1 : k - 1;

    // Own H faces and the six additional neighbour faces needed by the
    // backward curl in the electric update.  Every value comes from old inputs.
    const R hx_c = new_hx(e, h, mu, i, j, k, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hy_c = new_hy(e, h, mu, i, j, k, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hz_c = new_hz(e, h, mu, i, j, k, nx, ny, nz, count, plane, dx, dy, dz, dt);

    const R hz_jm = new_hz(e, h, mu, i, jm, k, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hy_km = new_hy(e, h, mu, i, j, km, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hx_km = new_hx(e, h, mu, i, j, km, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hz_im = new_hz(e, h, mu, im, j, k, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hy_im = new_hy(e, h, mu, im, j, k, nx, ny, nz, count, plane, dx, dy, dz, dt);
    const R hx_jm = new_hx(e, h, mu, i, jm, k, nx, ny, nz, count, plane, dx, dy, dz, dt);

    const R eps_x = epsilon[q];
    const R loss_x = sigma[q] * dt * static_cast<R>(0.5);
    const R curl_x = (hz_c - hz_jm) / dy - (hy_c - hy_km) / dz;
    out[q] = ((eps_x - loss_x) * e[q] + dt * curl_x) / (eps_x + loss_x);

    const R eps_y = epsilon[count + q];
    const R loss_y = sigma[count + q] * dt * static_cast<R>(0.5);
    const R curl_y = (hx_c - hx_km) / dz - (hz_c - hz_im) / dx;
    out[count + q] = ((eps_y - loss_y) * e[count + q] + dt * curl_y) /
                     (eps_y + loss_y);

    const R eps_z = epsilon[2 * count + q];
    const R loss_z = sigma[2 * count + q] * dt * static_cast<R>(0.5);
    const R curl_z = (hy_c - hy_im) / dx - (hx_c - hx_jm) / dy;
    out[2 * count + q] = ((eps_z - loss_z) * e[2 * count + q] + dt * curl_z) /
                         (eps_z + loss_z);

    out[3 * count + q] = hx_c;
    out[4 * count + q] = hy_c;
    out[5 * count + q] = hz_c;
}
