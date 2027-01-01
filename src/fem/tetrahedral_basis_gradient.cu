#include "fem/tetrahedral_basis_gradient.cuh"

extern "C" __global__ void tetrahedral_basis_gradient(const R* jacobian, R* out, long long N) {
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    R m[3][3];
    for (int i = 0; i < 3; ++i)
        for (int a = 0; a < 3; ++a)
            m[i][a] = jacobian[(i*3+a)*N+n];
    const R det = m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
                - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
                + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
    const R invdet = static_cast<R>(1)/det;
    R inv[3][3];
    inv[0][0] = (m[1][1]*m[2][2]-m[1][2]*m[2][1])*invdet;
    inv[0][1] = (m[0][2]*m[2][1]-m[0][1]*m[2][2])*invdet;
    inv[0][2] = (m[0][1]*m[1][2]-m[0][2]*m[1][1])*invdet;
    inv[1][0] = (m[1][2]*m[2][0]-m[1][0]*m[2][2])*invdet;
    inv[1][1] = (m[0][0]*m[2][2]-m[0][2]*m[2][0])*invdet;
    inv[1][2] = (m[0][2]*m[1][0]-m[0][0]*m[1][2])*invdet;
    inv[2][0] = (m[1][0]*m[2][1]-m[1][1]*m[2][0])*invdet;
    inv[2][1] = (m[0][1]*m[2][0]-m[0][0]*m[2][1])*invdet;
    inv[2][2] = (m[0][0]*m[1][1]-m[0][1]*m[1][0])*invdet;
    for (int k = 0; k < 3; ++k) {
        out[(0*3+k)*N+n] = -(inv[0][k]+inv[1][k]+inv[2][k]);
        for (int a = 0; a < 3; ++a)
            out[((a+1)*3+k)*N+n] = inv[a][k];
    }
}
