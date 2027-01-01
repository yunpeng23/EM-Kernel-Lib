"""Deterministic CSR workload generator for linalg.complex_csr_spmm."""
import numpy as np


OP = 'linalg.complex_csr_spmm'
CASES = [(4096, 4), (65536, 8), (1048576, 16)]
SMALL = [(1, 1), (17, 5), (257, 3)]
DTYPES = ('complex64', 'complex128')
PARAMS = {}

def _csr_pattern(n, rng):
    k = min(n, 8)
    rows = np.arange(n, dtype=np.int64)
    if n >= 8:
        offsets = [0]
        while len(offsets) < k:
            value = int(rng.integers(1, n))
            if value not in offsets:
                offsets.append(value)
        offsets = np.asarray(offsets, dtype=np.int64)
    else:
        offsets = np.arange(n, dtype=np.int64)
    cols = (rows[:, None] + offsets[None, :]) % n
    cols.sort(axis=1)
    indices = np.ascontiguousarray(cols.reshape(-1), dtype=np.int64)
    indptr = np.arange(0, n * k + 1, k, dtype=np.int64)
    return indices, indptr


def _complex_values(rng, shape, dtype):
    values = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(values, dtype=np.dtype(dtype))


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    shape = tuple(int(value) for value in shape)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise ValueError('expected shape (n, nrhs) with n >= 1 and nrhs >= 1')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    n, nrhs = shape
    rng = np.random.default_rng(seed)
    indices, indptr = _csr_pattern(n, rng)
    nnz = indices.shape[0]
    arrays = {
        'data': _complex_values(rng, (nnz,), dtype),
        'indices': indices,
        'indptr': indptr,
        'B': _complex_values(rng, (n, nrhs), dtype),
    }
    return Case(f'{shape}/{dtype.name}/seed={seed}', arrays, {})
