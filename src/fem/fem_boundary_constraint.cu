#include "fem/fem_boundary_constraint.cuh"

// Two ordered stages on the same stream: stage 0 copies x into y, stage 1 scatters values.
// Single global vector constraint replacement; no matrix/RHS elimination is performed here.
extern "C" __global__ void fem_boundary_constraint(
    const R* x, const long long* constrained_dofs, const R* values, R* y,
    long long n, long long k, long long stage) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (stage == 0) {
        if (i < n) {
            y[i] = x[i];
        }
    } else {
        if (i < k) {
            y[constrained_dofs[i]] = values[i];
        }
    }
}
