#include "fdtd/yee_poynting_vector_3d.cuh"

extern "C" __global__ void yee_poynting_vector_3d(const R* e, const R* h, R* out, long long nx, long long ny, long long nz) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long x = n/(ny*nz), y = (n/nz)%ny, z = n%nz;
    const long long xp = n + ((x+1)%nx-x)*(ny*nz);
    const long long yp = n + ((y+1)%ny-y)*(nz);
    const long long zp = n + ((z+1)%nz-z)*(1);
    const R ex = (e[n]+e[yp]+e[zp]+e[yp+zp-n])*R(0.25);
    const R ey = (e[N+n]+e[N+xp]+e[N+zp]+e[N+xp+zp-n])*R(0.25);
    const R ez = (e[2*N+n]+e[2*N+xp]+e[2*N+yp]+e[2*N+xp+yp-n])*R(0.25);
    const R hx = (h[n]+h[xp])*R(0.5);
    const R hy = (h[N+n]+h[N+yp])*R(0.5);
    const R hz = (h[2*N+n]+h[2*N+zp])*R(0.5);
    out[n] = ey*hz-ez*hy;
    out[N+n] = ez*hx-ex*hz;
    out[2*N+n] = ex*hy-ey*hx;
}
