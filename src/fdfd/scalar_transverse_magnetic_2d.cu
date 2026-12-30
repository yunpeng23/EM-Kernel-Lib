#include "fdfd/scalar_transverse_magnetic_2d.cuh"

extern "C" __global__ void scalar_transverse_magnetic_2d(
    const C* u, const R* sigma, const R* epsilon, C* out,
    long long nx, long long nz, R dx, R dz, R omega, R mu) {
    const long long N = nx * nz;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const long long i = tid / nz;
    const long long k = tid % nz;

    const long long ip = (i + 1) % nx;
    const long long im = (i + nx - 1) % nx;
    const long long kp = (k + 1) % nz;
    const long long km = (k + nz - 1) % nz;

    const long long ne = ip * nz + k;
    const long long nw = im * nz + k;
    const long long nn = i * nz + kp;
    const long long ns = i * nz + km;

    C two = C((R)2, (R)0);
    C gc = C(sigma[tid], omega * epsilon[tid]);

    C ae = two / (gc + C(sigma[ne], omega * epsilon[ne]));
    C aw = two / (gc + C(sigma[nw], omega * epsilon[nw]));
    C an = two / (gc + C(sigma[nn], omega * epsilon[nn]));
    C as = two / (gc + C(sigma[ns], omega * epsilon[ns]));

    C inv_dx2 = C((R)1 / (dx * dx), (R)0);
    C inv_dz2 = C((R)1 / (dz * dz), (R)0);

    C ux = ae * (u[tid] - u[ne]) + aw * (u[tid] - u[nw]);
    C uz = an * (u[tid] - u[nn]) + as * (u[tid] - u[ns]);

    C mass = C((R)0, omega * mu) * u[tid];
    out[tid] = ux * inv_dx2 + uz * inv_dz2 + mass;
}
