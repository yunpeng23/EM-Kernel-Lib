#include "linalg/sparse_matrix_assembly.cuh"

__device__ __forceinline__ bool entry_less(
    const long long* indices, const long long* order,
    long long a, long long b) {
    const long long ca = indices[a];
    const long long cb = indices[b];
    return (ca < cb) || (ca == cb && order[a] < order[b]);
}

__device__ __forceinline__ void entry_swap(
    C* data, long long* indices, long long* order,
    long long a, long long b) {
    const C d = data[a];
    data[a] = data[b];
    data[b] = d;
    const long long i = indices[a];
    indices[a] = indices[b];
    indices[b] = i;
    const long long o = order[a];
    order[a] = order[b];
    order[b] = o;
}

__device__ __forceinline__ void sift_down(
    C* data, long long* indices, long long* order,
    long long base, long long root, long long count) {
    while (true) {
        const long long left = 2 * root + 1;
        if (left >= count) break;
        long long child = left;
        if (left + 1 < count &&
            entry_less(indices, order, base + left, base + left + 1)) {
            child = left + 1;
        }
        if (entry_less(indices, order, base + root, base + child)) {
            entry_swap(data, indices, order, base + root, base + child);
            root = child;
        } else {
            break;
        }
    }
}

extern "C" __global__ void sparse_matrix_assembly(
    const long long* rows, const long long* cols, const C* values,
    C* data, long long* indices, long long* indptr,
    long long* cursor, long long* order,
    long long n_rows, long long nnz) {
    const int tid = threadIdx.x;
    const int T = blockDim.x;
    const long long tid64 = (long long)tid;
    const long long T64 = (long long)T;

    for (long long i = tid64; i <= n_rows; i += T64) indptr[i] = 0;
    __syncthreads();

    unsigned long long* counts = reinterpret_cast<unsigned long long*>(indptr);
    for (long long k = tid64; k < nnz; k += T64) {
        const long long r = rows[k];
        atomicAdd(counts + r, (unsigned long long)1);
    }
    __syncthreads();

    __shared__ long long vals[256];
    __shared__ long long temp[256];
    long long running = 0;
    for (long long base = 0; base < n_rows; base += T64) {
        const long long idx = base + tid64;
        const long long v = (idx < n_rows) ? indptr[idx] : 0;
        vals[tid] = v;
        __syncthreads();
        for (int offset = 1; offset < T; offset <<= 1) {
            temp[tid] = vals[tid];
            if (tid >= offset) temp[tid] += vals[tid - offset];
            __syncthreads();
            vals[tid] = temp[tid];
            __syncthreads();
        }
        const long long exclusive = vals[tid] - v;
        if (idx < n_rows) indptr[idx] = running + exclusive;
        running += vals[T - 1];
        __syncthreads();
    }
    if (tid == 0) indptr[n_rows] = running;
    __syncthreads();

    for (long long r = tid64; r < n_rows; r += T64) cursor[r] = indptr[r];
    __syncthreads();

    unsigned long long* curs = reinterpret_cast<unsigned long long*>(cursor);
    for (long long k = tid64; k < nnz; k += T64) {
        const long long r = rows[k];
        const long long p = (long long)atomicAdd(curs + r, (unsigned long long)1);
        data[p] = values[k];
        indices[p] = cols[k];
        order[p] = k;
    }
    __syncthreads();

    for (long long r = tid64; r < n_rows; r += T64) {
        const long long lo = indptr[r];
        const long long hi = indptr[r + 1];
        const long long count = hi - lo;
        if (count <= 1) continue;
        if (count <= 32) {
            for (long long i = lo + 1; i < hi; ++i) {
                long long j = i;
                while (j > lo && entry_less(indices, order, j, j - 1)) {
                    entry_swap(data, indices, order, j, j - 1);
                    --j;
                }
            }
        } else {
            for (long long root = count / 2 - 1; root >= 0; --root)
                sift_down(data, indices, order, lo, root, count);
            for (long long end = count - 1; end > 0; --end) {
                entry_swap(data, indices, order, lo, lo + end);
                sift_down(data, indices, order, lo, 0, end);
            }
        }
    }
}
