#include "fem/edge_element_mass_matrix.cuh"

__device__ __forceinline__ void edge_element_mass_matrix_ref_basis(
        int q, R a, R b, R w[6][3]) {
    R lam[4];
    lam[0] = (q == 0) ? a : b;
    lam[1] = (q == 1) ? a : b;
    lam[2] = (q == 2) ? a : b;
    lam[3] = (q == 3) ? a : b;
    const R l0 = lam[0], l1 = lam[1], l2 = lam[2], l3 = lam[3];
    w[0][0] = l0 + l1; w[0][1] = l1;      w[0][2] = l1;
    w[1][0] = l2;      w[1][1] = l0 + l2; w[1][2] = l2;
    w[2][0] = l3;      w[2][1] = l3;      w[2][2] = l0 + l3;
    w[3][0] = -l2;     w[3][1] = l1;      w[3][2] = (R)0;
    w[4][0] = -l3;     w[4][1] = (R)0;    w[4][2] = l1;
    w[5][0] = (R)0;    w[5][1] = -l3;     w[5][2] = l2;
}

extern "C" __global__ void edge_element_mass_matrix(
        const R* jacobian, const R* alpha, R* out, long long N) {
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
    const R invdet = (R)1 / det;

    const R i00 = (m11 * m22 - m12 * m21) * invdet;
    const R i01 = (m02 * m21 - m01 * m22) * invdet;
    const R i02 = (m01 * m12 - m02 * m11) * invdet;
    const R i10 = (m12 * m20 - m10 * m22) * invdet;
    const R i11 = (m00 * m22 - m02 * m20) * invdet;
    const R i12 = (m02 * m10 - m00 * m12) * invdet;
    const R i20 = (m10 * m21 - m11 * m20) * invdet;
    const R i21 = (m01 * m20 - m00 * m21) * invdet;
    const R i22 = (m00 * m11 - m01 * m10) * invdet;

    R acc[6][6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
#pragma unroll
        for (int j = 0; j < 6; ++j) acc[i][j] = (R)0;
    }

    const R qa = (R)0.58541019662496845;
    const R qb = (R)0.13819660112501052;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        R w[6][3];
        edge_element_mass_matrix_ref_basis(q, qa, qb, w);
        R W[6][3];
#pragma unroll
        for (int e = 0; e < 6; ++e) {
            const R w0 = w[e][0], w1 = w[e][1], w2 = w[e][2];
            W[e][0] = i00 * w0 + i10 * w1 + i20 * w2;
            W[e][1] = i01 * w0 + i11 * w1 + i21 * w2;
            W[e][2] = i02 * w0 + i12 * w1 + i22 * w2;
        }
#pragma unroll
        for (int e = 0; e < 6; ++e) {
#pragma unroll
            for (int f = e; f < 6; ++f) {
                acc[e][f] += W[e][0] * W[f][0]
                           + W[e][1] * W[f][1]
                           + W[e][2] * W[f][2];
            }
        }
    }

    const R scale = alpha[n] * det * ((R)1 / (R)24);
#pragma unroll
    for (int e = 0; e < 6; ++e) {
#pragma unroll
        for (int f = e; f < 6; ++f) {
            const R value = scale * acc[e][f];
            out[(6 * e + f) * N + n] = value;
            if (e != f) out[(6 * f + e) * N + n] = value;
        }
    }
}
