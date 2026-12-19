#include "fdtd/yee_electric_field_update_3d.cuh"

using Real = REAL_TYPE;
using Index = long long;

extern "C" __global__ void yee_electric_field_update_3d(
    const Real* e, const Real* h, const Real* epsilon, const Real* sigma,
    Real* next, Index nx, Index ny, Index nz, Real dx, Real dy, Real dz, Real dt) {
    const Index k = Index(blockIdx.x)*blockDim.x + threadIdx.x;
    const Index j = Index(blockIdx.y)*blockDim.y + threadIdx.y;
    const Index i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    const Index plane = ny*nz, count = nx*plane;
    const Real *hx=h, *hy=h+count, *hz=h+2*count;
    const Index q=(i*ny+j)*nz+k;
    const Index xm=(i ? q-plane : q+(nx-1)*plane);
    const Real py=hy[xm], pz=hz[xm];
    const Index ym=(j ? q-nz : q+(ny-1)*nz), zm=(k ? q-1 : q+nz-1);
    const Real x=hx[q], y=hy[q], z=hz[q];
    const Real curls[3] = {(z-hz[ym])/dy-(y-hy[zm])/dz,
                           (x-hx[zm])/dz-(z-pz)/dx,
                           (y-py)/dx-(x-hx[ym])/dy};
    #pragma unroll
    for (int c=0; c<3; ++c) {
        const Index edge=q+c*count;
        const Real eps=epsilon[edge], loss=sigma[edge]*dt*Real(0.5);
        next[edge]=((eps-loss)*e[edge]+dt*curls[c])/(eps+loss);
    }
}
