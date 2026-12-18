// Fused CUDA candidates. REAL_TYPE is substituted with float or double by RawKernel.
#include <cupy/complex.cuh>
typedef REAL_TYPE R;
typedef complex<R> C;

extern "C" __global__ void csr_spmv(
    const C* data, const long long* indices, const long long* indptr,
    const C* x, C* out, long long rows) {
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    C sum(0, 0);
    for (long long k = indptr[row]; k < indptr[row + 1]; ++k)
        sum += data[k] * x[indices[k]];
    out[row] = sum;
}
