#include "fem/element_quadrature.cuh"

extern "C" __global__ void element_quadrature(const R* vertices, R* out, long long N) {
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    R p[4][3];
    for (int v = 0; v < 4; ++v)
        for (int i = 0; i < 3; ++i)
            p[v][i] = vertices[(v*3+i)*N+n];
    R j[3][3];
    for (int i = 0; i < 3; ++i)
        for (int a = 0; a < 3; ++a)
            j[i][a] = p[a+1][i] - p[0][i];
    const R det = j[0][0]*(j[1][1]*j[2][2]-j[1][2]*j[2][1])
                - j[0][1]*(j[1][0]*j[2][2]-j[1][2]*j[2][0])
                + j[0][2]*(j[1][0]*j[2][1]-j[1][1]*j[2][0]);
    const R a = static_cast<R>(0.58541019662496845446);
    const R b = static_cast<R>(0.13819660112501051518);
    const R d = a - b;
    for (int i = 0; i < 3; ++i) {
        const R s = p[0][i] + p[1][i] + p[2][i] + p[3][i];
        for (int q = 0; q < 4; ++q)
            out[(i*4+q)*N+n] = b*s + d*p[q][i];
    }
    const R w = det * static_cast<R>(1.0/24.0);
    for (int r = 3; r < 7; ++r)
        for (int q = 0; q < 4; ++q)
            out[(r*4+q)*N+n] = w;
}
