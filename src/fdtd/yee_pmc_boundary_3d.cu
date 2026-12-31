#include "fdtd/yee_pmc_boundary_3d.cuh"

extern "C" __global__ void yee_pmc_boundary_3d(const R* field, R* out, long long nx, long long ny, long long nz, R faces) {
    const long long N = nx*ny*nz;
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const long long i = n/(ny*nz), j = (n/nz)%ny, k = n%nz;
    const unsigned int mask = static_cast<unsigned int>(static_cast<long long>(faces));
    const bool xmin = (mask & 1u) && (i == 0);
    const bool xmax = (mask & 2u) && (i == nx-1);
    const bool ymin = (mask & 4u) && (j == 0);
    const bool ymax = (mask & 8u) && (j == ny-1);
    const bool zmin = (mask & 16u) && (k == 0);
    const bool zmax = (mask & 32u) && (k == nz-1);
    const R zero = static_cast<R>(0);
    const R hx = field[n], hy = field[N+n], hz = field[2*N+n];
    // Tangential to x: (y,z); tangential to y: (x,z); tangential to z: (x,y).
    const bool zero_x = ymin || ymax || zmin || zmax;
    const bool zero_y = xmin || xmax || zmin || zmax;
    const bool zero_z = xmin || xmax || ymin || ymax;
    out[n] = zero_x ? zero : hx;
    out[N+n] = zero_y ? zero : hy;
    out[2*N+n] = zero_z ? zero : hz;
}
