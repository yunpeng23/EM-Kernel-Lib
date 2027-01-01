#include "fem/nedelec_basis_curl.cuh"

extern "C" __global__ void nedelec_basis_curl(const R* jac, R* out, long long M) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= M) return;
    const R j00 = jac[0 * M + n], j01 = jac[1 * M + n], j02 = jac[2 * M + n];
    const R j10 = jac[3 * M + n], j11 = jac[4 * M + n], j12 = jac[5 * M + n];
    const R j20 = jac[6 * M + n], j21 = jac[7 * M + n], j22 = jac[8 * M + n];
    const R det = j00 * (j11 * j22 - j12 * j21)
                - j01 * (j10 * j22 - j12 * j20)
                + j02 * (j10 * j21 - j11 * j20);
    const R invdet = (R)1 / det;
    const R c[6][3] = {
        {(R)0, (R)-2, (R)2}, {(R)2, (R)0, (R)-2}, {(R)-2, (R)2, (R)0},
        {(R)0, (R)0, (R)2}, {(R)0, (R)-2, (R)0}, {(R)2, (R)0, (R)0}
    };
    for (int e = 0; e < 6; ++e) {
        const R x = c[e][0], y = c[e][1], z = c[e][2];
        out[(3 * e + 0) * M + n] = (j00 * x + j01 * y + j02 * z) * invdet;
        out[(3 * e + 1) * M + n] = (j10 * x + j11 * y + j12 * z) * invdet;
        out[(3 * e + 2) * M + n] = (j20 * x + j21 * y + j22 * z) * invdet;
    }
}
