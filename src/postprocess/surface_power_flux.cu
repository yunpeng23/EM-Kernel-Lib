#include "postprocess/surface_power_flux.cuh"

// Time-averaged active power over M surface samples.
// e, h: (2,3,M) [Re/Im][xyz][sample]; normal: (3,M); weight: (M,).
// Deterministic two-level reduction inside one kernel launch via a ticket counter:
// each block reduces its strided subset into scratch[blockIdx.x], and the last
// arriving block sums scratch in fixed block-index order and multiplies by 1/2.
extern "C" __global__ void surface_power_flux(
    const R* e, const R* h, const R* normal, const R* weight,
    R* scratch, int* counter, R* out, long long m_total) {
    __shared__ R buf[1024];
    const int tid = threadIdx.x;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    R local = R(0);
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
         i < m_total; i += stride) {
        const long long s1 = m_total;
        const long long s2 = 2 * m_total;
        const long long s3 = 3 * m_total;
        const long long s4 = 4 * m_total;
        const long long s5 = 5 * m_total;
        const R erx = e[i];
        const R ery = e[s1 + i];
        const R erz = e[s2 + i];
        const R eix = e[s3 + i];
        const R eiy = e[s4 + i];
        const R eiz = e[s5 + i];
        const R hrx = h[i];
        const R hry = h[s1 + i];
        const R hrz = h[s2 + i];
        const R hix = h[s3 + i];
        const R hiy = h[s4 + i];
        const R hiz = h[s5 + i];
        const R nx = normal[i];
        const R ny = normal[s1 + i];
        const R nz = normal[s2 + i];
        // Real part of (E x H*): Re((a+ib)(c-id)) = ac + bd.
        const R sx = (ery * hrz + eiy * hiz) - (erz * hry + eiz * hiy);
        const R sy = (erz * hrx + eiz * hix) - (erx * hrz + eix * hiz);
        const R sz = (erx * hry + eix * hiy) - (ery * hrx + eiy * hix);
        local += weight[i] * (nx * sx + ny * sy + nz * sz);
    }
    buf[tid] = local;
    __syncthreads();
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            buf[tid] += buf[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        scratch[blockIdx.x] = buf[0];
        __threadfence();
        const int ticket = atomicAdd(counter, 1);
        if (ticket == static_cast<int>(gridDim.x) - 1) {
            R total = R(0);
            const volatile R* sc = scratch;
            for (long long b = 0; b < static_cast<long long>(gridDim.x); ++b) {
                total += sc[b];
            }
            out[0] = total * R(0.5);
        }
    }
}
