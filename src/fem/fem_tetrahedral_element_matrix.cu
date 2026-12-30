#include "fem/fem_tetrahedral_element_matrix.cuh"

extern "C" __global__ void fem_tetrahedral_element_matrix(const R* grad, const R* volume, const R* coefficient, R* out, long long N) {
    const long long n = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (n >= N) return;
    const R w = coefficient[n]*volume[n];
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j) {
            R dot = 0;
            for (int k=0; k<3; ++k)
                dot += grad[(3*i+k)*N+n]*grad[(3*j+k)*N+n];
            out[(4*i+j)*N+n] = w*dot;
        }
}
