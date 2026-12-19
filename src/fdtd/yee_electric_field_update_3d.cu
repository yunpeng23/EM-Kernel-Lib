#include "fdtd/yee_electric_field_update_3d.cuh"

using Real = REAL_TYPE;
using Index = long long;

extern "C" __global__ void yee_electric_field_update_3d(
    const Real* e, const Real* h, const Real* epsilon, const Real* sigma,
    Real* next, Index nx, Index ny, Index nz, Real dx, Real dy, Real dz, Real dt) {
    const Index edge = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index count = nx * ny * nz;
    if (edge >= 3 * count) return;

    const Index q = edge % count;
    const Real *hx = h, *hy = h + count, *hz = h + 2 * count;
    Real curl;
    if (edge < count) {
        curl = (hz[q] - hz[previous_edge(q, nz, ny)]) / dy
             - (hy[q] - hy[previous_edge(q, 1, nz)]) / dz;
    } else if (edge < 2 * count) {
        curl = (hx[q] - hx[previous_edge(q, 1, nz)]) / dz
             - (hz[q] - hz[previous_edge(q, ny * nz, nx)]) / dx;
    } else {
        curl = (hy[q] - hy[previous_edge(q, ny * nz, nx)]) / dx
             - (hx[q] - hx[previous_edge(q, nz, ny)]) / dy;
    }
    const Real loss = sigma[edge] * dt * Real(0.5);
    const Real eps = epsilon[edge];
    next[edge] = ((eps - loss) * e[edge] + dt * curl) / (eps + loss);
}
