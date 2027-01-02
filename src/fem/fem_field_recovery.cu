#include "fem/fem_field_recovery.cuh"

// Centroid evaluation of lowest-order first-kind Nedelec basis: E = J^{-T} s,
// s = sum_e a_e (lambda_a grad lambda_b - lambda_b grad lambda_a) at lambda = 1/4.
// Edge order: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
extern "C" __global__ void fem_field_recovery(
    const R* a, const long long* dofs, const R* jac, R* out, long long m) {
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= m) return;
    R av[6];
    for (int e = 0; e < 6; ++e) {
        av[e] = a[dofs[static_cast<long long>(e) * m + n]];
    }
    const R s0 = (av[0] + av[0] + av[1] + av[2] - av[3] - av[4]) * (R)0.25;
    const R s1 = (av[0] + av[1] + av[1] + av[2] + av[3] - av[5]) * (R)0.25;
    const R s2 = (av[0] + av[1] + av[2] + av[2] + av[4] + av[5]) * (R)0.25;

    const R j00 = jac[0 * m + n], j01 = jac[1 * m + n], j02 = jac[2 * m + n];
    const R j10 = jac[3 * m + n], j11 = jac[4 * m + n], j12 = jac[5 * m + n];
    const R j20 = jac[6 * m + n], j21 = jac[7 * m + n], j22 = jac[8 * m + n];
    const R det = j00 * (j11 * j22 - j12 * j21)
                - j01 * (j10 * j22 - j12 * j20)
                + j02 * (j10 * j21 - j11 * j20);
    const R invdet = (R)1 / det;

    // Entries of J^{-1}: invIJ_rc with r row, c column; E = J^{-T} s uses columns of J^{-1}.
    const R inv00 = (j11 * j22 - j12 * j21) * invdet;
    const R inv10 = (j12 * j20 - j10 * j22) * invdet;
    const R inv20 = (j10 * j21 - j11 * j20) * invdet;
    const R inv01 = (j02 * j21 - j01 * j22) * invdet;
    const R inv11 = (j00 * j22 - j02 * j20) * invdet;
    const R inv21 = (j01 * j20 - j00 * j21) * invdet;
    const R inv02 = (j01 * j12 - j02 * j11) * invdet;
    const R inv12 = (j02 * j10 - j00 * j12) * invdet;
    const R inv22 = (j00 * j11 - j01 * j10) * invdet;

    out[0 * m + n] = inv00 * s0 + inv10 * s1 + inv20 * s2;
    out[1 * m + n] = inv01 * s0 + inv11 * s1 + inv21 * s2;
    out[2 * m + n] = inv02 * s0 + inv12 * s1 + inv22 * s2;
}
