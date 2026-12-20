
using Real = REAL_TYPE;
using Index = long long;
__device__ Index forward(Index q, Index stride, Index length) {
    return ((q / stride) % length == length - 1) ? q - (length - 1) * stride : q + stride;
}
extern "C" __global__ void yee_magnetic_field_update_3d(
    const Real* e,const Real* h,const Real* mu,Real* out,
    Index nx,Index ny,Index nz,Real dx,Real dy,Real dz,Real dt) {
    Index q=Index(blockIdx.x)*blockDim.x+threadIdx.x, n=nx*ny*nz;
    if(q>=n) return;
    Index x=forward(q,ny*nz,nx),y=forward(q,nz,ny),z=forward(q,1,nz);
    const Real *ex=e,*ey=e+n,*ez=e+2*n;
    Real ex0=ex[q],ey0=ey[q],ez0=ez[q];
    out[q]=h[q]-dt*((ez[y]-ez0)/dy-(ey[z]-ey0)/dz)/mu[q];
    out[q+n]=h[q+n]-dt*((ex[z]-ex0)/dz-(ez[x]-ez0)/dx)/mu[q+n];
    out[q+2*n]=h[q+2*n]-dt*((ey[x]-ey0)/dx-(ex[y]-ex0)/dy)/mu[q+2*n];
}
