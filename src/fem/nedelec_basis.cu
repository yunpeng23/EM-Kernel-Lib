#include "fem/nedelec_basis.cuh"

extern "C" __global__ void nedelec_basis(const R* jac, R* out, long long M) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= M) return;
    const R j00 = jac[0 * M + n], j01 = jac[1 * M + n], j02 = jac[2 * M + n];
    const R j10 = jac[3 * M + n], j11 = jac[4 * M + n], j12 = jac[5 * M + n];
    const R j20 = jac[6 * M + n], j21 = jac[7 * M + n], j22 = jac[8 * M + n];
    const R det = j00 * (j11 * j22 - j12 * j21)
                - j01 * (j10 * j22 - j12 * j20)
                + j02 * (j10 * j21 - j11 * j20);
    const R invdet = (R)1 / det;
    const R b00 = (j11 * j22 - j12 * j21) * invdet;
    const R b01 = (j02 * j21 - j01 * j22) * invdet;
    const R b02 = (j01 * j12 - j02 * j11) * invdet;
    const R b10 = (j12 * j20 - j10 * j22) * invdet;
    const R b11 = (j00 * j22 - j02 * j20) * invdet;
    const R b12 = (j02 * j10 - j00 * j12) * invdet;
    const R b20 = (j10 * j21 - j11 * j20) * invdet;
    const R b21 = (j01 * j20 - j00 * j21) * invdet;
    const R b22 = (j00 * j11 - j01 * j10) * invdet;
    const R qa = (R)0.585410196624968454461376050309691435316;
    const R qb = (R)0.138196601125010515179541316563436188228;
    for (int q = 0; q < 4; ++q) {
        const R l0 = (q == 0) ? qa : qb;
        const R l1 = (q == 1) ? qa : qb;
        const R l2 = (q == 2) ? qa : qb;
        const R l3 = (q == 3) ? qa : qb;
        const R s01 = l0 + l1;
        const R s02 = l0 + l2;
        const R s03 = l0 + l3;
        R w[6][3];
        w[0][0] = s01;  w[0][1] = l1;   w[0][2] = l1;
        w[1][0] = l2;   w[1][1] = s02;  w[1][2] = l2;
        w[2][0] = l3;   w[2][1] = l3;   w[2][2] = s03;
        w[3][0] = -l2;  w[3][1] = l1;   w[3][2] = (R)0;
        w[4][0] = -l3;  w[4][1] = (R)0; w[4][2] = l1;
        w[5][0] = (R)0; w[5][1] = -l3;  w[5][2] = l2;
        for (int e = 0; e < 6; ++e) {
            const R x = w[e][0], y = w[e][1], z = w[e][2];
            out[(((long long)e * 3 + 0) * 4 + q) * M + n] = b00 * x + b10 * y + b20 * z;
            out[(((long long)e * 3 + 1) * 4 + q) * M + n] = b01 * x + b11 * y + b21 * z;
            out[(((long long)e * 3 + 2) * 4 + q) * M + n] = b02 * x + b12 * y + b22 * z;
        }
    }
}
