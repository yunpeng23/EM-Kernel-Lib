#include "linalg/block_jacobi.cuh"

extern "C" __global__ void block_jacobi(
    const C* inv_blocks, const C* x, C* out,
    long long nb, long long B) {
    const long long n = nb * B;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const long long b = idx / B;
    const long long r = idx - b * B;
    const C* g = inv_blocks + (b * B + r) * B;
    const C* xb = x + b * B;
    R sr = R(0);
    R si = R(0);
    for (long long c = 0; c < B; ++c) {
        const R gr = g[c].x;
        const R gi = g[c].y;
        const R xr = xb[c].x;
        const R xi = xb[c].y;
        sr += gr * xr - gi * xi;
        si += gr * xi + gi * xr;
    }
    C value;
    value.x = sr;
    value.y = si;
    out[idx] = value;
}
