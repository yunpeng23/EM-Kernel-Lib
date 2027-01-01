#include "fem/tetrahedral_jacobian.cuh"

extern "C" __global__ void tetrahedral_jacobian(const R* vertices, R* out, long long N) {
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    for (int i = 0; i < 3; ++i) {
        const R p0 = vertices[(0*3+i)*N+n];
        for (int a = 0; a < 3; ++a)
            out[(i*3+a)*N+n] = vertices[((a+1)*3+i)*N+n] - p0;
    }
}
