#include "fdtd/yee_electric_flux_divergence_3d.cuh"

extern "C" __global__ void yee_electric_flux_divergence_3d(const R* e, const R* epsilon, R* out, long long nx, long long ny, long long nz, R dx, R dy, R dz) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long x = n/(ny*nz), y = (n/nz)%ny, z = n%nz;
    const long long xm = n + ((x+nx-1)%nx-x)*(ny*nz);
    const long long ym = n + ((y+ny-1)%ny-y)*(nz);
    const long long zm = n + ((z+nz-1)%nz-z)*(1);
    out[n] = (epsilon[n]*e[n]-epsilon[xm]*e[xm])/dx
           + (epsilon[N+n]*e[N+n]-epsilon[N+ym]*e[N+ym])/dy
           + (epsilon[2*N+n]*e[2*N+n]-epsilon[2*N+zm]*e[2*N+zm])/dz;
}
