#include "fdfd/fdfd_adjoint_operator_3d.cuh"

struct FdAdjVec3 {
    C x, y, z;
};

static __device__ __forceinline__ C ccsub(C a, C b) {
    C r;
    r.x = a.x - b.x;
    r.y = a.y - b.y;
    return r;
}

static __device__ __forceinline__ C ccsub_scale(C a, C b, R s) {
    C r;
    r.x = (a.x - b.x) * s;
    r.y = (a.y - b.y) * s;
    return r;
}

static __device__ __forceinline__ C cscale(C a, R s) {
    C r;
    r.x = a.x * s;
    r.y = a.y * s;
    return r;
}

static __device__ __forceinline__ FdAdjVec3 weighted_curl_at(
    const C* f0, const C* f1, const C* f2, const R* mu_inv,
    long long ii, long long jj, long long kk,
    long long nx, long long ny, long long nz,
    R ix, R iy, R iz) {
    const long long syz = ny * nz;
    const long long m = ii * syz + jj * nz + kk;
    const long long xp = ((ii + 1) % nx) * syz + jj * nz + kk;
    const long long yp = ii * syz + ((jj + 1) % ny) * nz + kk;
    const long long zp = ii * syz + jj * nz + ((kk + 1) % nz);
    const R w = mu_inv[m];
    FdAdjVec3 v;
    v.x = cscale(ccsub(ccsub_scale(f2[yp], f2[m], iy), ccsub_scale(f1[zp], f1[m], iz)), w);
    v.y = cscale(ccsub(ccsub_scale(f0[zp], f0[m], iz), ccsub_scale(f2[xp], f2[m], ix)), w);
    v.z = cscale(ccsub(ccsub_scale(f1[xp], f1[m], ix), ccsub_scale(f0[yp], f0[m], iy)), w);
    return v;
}

static __device__ __forceinline__ C mass_add(C kpart, R eps_v, R sigma_v, C e, R w2, R omega) {
    const R mr = -(w2 * eps_v);
    const R mi = -(omega * sigma_v);
    C r;
    r.x = kpart.x + (mr * e.x - mi * e.y);
    r.y = kpart.y + (mr * e.y + mi * e.x);
    return r;
}

extern "C" __global__ void fdfd_adjoint_operator_3d(
    const C* field, const R* epsilon, const R* sigma, const R* mu_inv, C* out,
    long long nx, long long ny, long long nz,
    R inv_dx, R inv_dy, R inv_dz, R omega) {
    const long long N = nx * ny * nz;
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const long long syz = ny * nz;
    const long long i = n / syz;
    const long long r = n % syz;
    const long long j = r / nz;
    const long long k = r % nz;
    const long long im = (i + nx - 1) % nx;
    const long long jm = (j + ny - 1) % ny;
    const long long km = (k + nz - 1) % nz;

    const C* f0 = field;
    const C* f1 = field + N;
    const C* f2 = field + 2 * N;

    const FdAdjVec3 w0 = weighted_curl_at(f0, f1, f2, mu_inv, i, j, k, nx, ny, nz, inv_dx, inv_dy, inv_dz);
    const FdAdjVec3 wx = weighted_curl_at(f0, f1, f2, mu_inv, im, j, k, nx, ny, nz, inv_dx, inv_dy, inv_dz);
    const FdAdjVec3 wy = weighted_curl_at(f0, f1, f2, mu_inv, i, jm, k, nx, ny, nz, inv_dx, inv_dy, inv_dz);
    const FdAdjVec3 wz = weighted_curl_at(f0, f1, f2, mu_inv, i, j, km, nx, ny, nz, inv_dx, inv_dy, inv_dz);

    const C kx = ccsub(ccsub_scale(w0.z, wy.z, inv_dy), ccsub_scale(w0.y, wz.y, inv_dz));
    const C ky = ccsub(ccsub_scale(w0.x, wz.x, inv_dz), ccsub_scale(w0.z, wx.z, inv_dx));
    const C kz = ccsub(ccsub_scale(w0.y, wx.y, inv_dx), ccsub_scale(w0.x, wy.x, inv_dy));

    const R w2 = omega * omega;
    out[n] = mass_add(kx, epsilon[n], sigma[n], f0[n], w2, omega);
    out[N + n] = mass_add(ky, epsilon[n], sigma[n], f1[n], w2, omega);
    out[2 * N + n] = mass_add(kz, epsilon[n], sigma[n], f2[n], w2, omega);
}
