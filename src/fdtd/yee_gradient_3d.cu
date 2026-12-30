#include "fdtd/yee_gradient_3d.cuh"

extern "C" __global__ void yee_gradient_3d(const R* phi, R* out, long long nx, long long ny, long long nz, R dx, R dy, R dz) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long x = n/(ny*nz), y = (n/nz)%ny, z = n%nz;
    const long long xp = n + ((x+1)%nx-x)*(ny*nz);
    const long long yp = n + ((y+1)%ny-y)*(nz);
    const long long zp = n + ((z+1)%nz-z)*(1);
    out[n] = (phi[xp]-phi[n])/dx;
    out[N+n] = (phi[yp]-phi[n])/dy;
    out[2*N+n] = (phi[zp]-phi[n])/dz;
}
