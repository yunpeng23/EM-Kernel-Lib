#include "fdfd/fdfd_helmholtz_3d.cuh"

extern "C" __global__ void fdfd_helmholtz_3d(const R* u, const R* epsilon, const R* sigma, R* out, long long nx, long long ny, long long nz, R dx, R dy, R dz, R omega, R mu) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long x = n/(ny*nz), y = (n/nz)%ny, z = n%nz;
    const long long xp = n + ((x+1)%nx-x)*(ny*nz);
    const long long xm = n + ((x+nx-1)%nx-x)*(ny*nz);
    const long long yp = n + ((y+1)%ny-y)*(nz);
    const long long ym = n + ((y+ny-1)%ny-y)*(nz);
    const long long zp = n + ((z+1)%nz-z)*(1);
    const long long zm = n + ((z+nz-1)%nz-z)*(1);
    const R mass = omega*omega*mu*epsilon[n];
    const R loss = omega*mu*sigma[n];
    for (int c=0; c<2; ++c) {
        const R* v = u+c*N;
        const R center = v[n];
        const R lap = (2*center-v[xp]-v[xm])/(dx*dx)
                    + (2*center-v[yp]-v[ym])/(dy*dy)
                    + (2*center-v[zp]-v[zm])/(dz*dz);
        out[c*N+n] = lap-mass*center+(c ? loss*u[n] : -loss*u[N+n]);
    }
}
