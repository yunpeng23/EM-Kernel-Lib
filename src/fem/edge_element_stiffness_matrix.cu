#include "fem/edge_element_stiffness_matrix.cuh"

extern "C" __global__ void edge_element_stiffness_matrix(
        const R* jacobian, const R* beta, R* out, long long N) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const R m00 = jacobian[0 * N + n];
    const R m01 = jacobian[1 * N + n];
    const R m02 = jacobian[2 * N + n];
    const R m10 = jacobian[3 * N + n];
    const R m11 = jacobian[4 * N + n];
    const R m12 = jacobian[5 * N + n];
    const R m20 = jacobian[6 * N + n];
    const R m21 = jacobian[7 * N + n];
    const R m22 = jacobian[8 * N + n];

    const R det = m00 * (m11 * m22 - m12 * m21)
                - m01 * (m10 * m22 - m12 * m20)
                + m02 * (m10 * m21 - m11 * m20);
    const R s = (R)2 / det;

    R C[6][3];
    C[0][0] = s * (m02 - m01); C[0][1] = s * (m12 - m11); C[0][2] = s * (m22 - m21);
    C[1][0] = s * (m00 - m02); C[1][1] = s * (m10 - m12); C[1][2] = s * (m20 - m22);
    C[2][0] = s * (m01 - m00); C[2][1] = s * (m11 - m10); C[2][2] = s * (m21 - m20);
    C[3][0] = s * m02;         C[3][1] = s * m12;         C[3][2] = s * m22;
    C[4][0] = -s * m01;        C[4][1] = -s * m11;        C[4][2] = -s * m21;
    C[5][0] = s * m00;         C[5][1] = s * m10;         C[5][2] = s * m20;

    const R scale = beta[n] * det / (R)6;
#pragma unroll
    for (int e = 0; e < 6; ++e) {
#pragma unroll
        for (int f = e; f < 6; ++f) {
            const R dot = C[e][0] * C[f][0]
                        + C[e][1] * C[f][1]
                        + C[e][2] * C[f][2];
            const R value = scale * dot;
            out[(6 * e + f) * N + n] = value;
            if (e != f) out[(6 * f + e) * N + n] = value;
        }
    }
}
