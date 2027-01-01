"""Deterministic CSR workload generator for linalg.complex_residual."""
import numpy as np


OP = 'linalg.complex_residual'
CASES = [(4096,), (65536,), (1048576,)]
SMALL = [(1,), (17,), (257,)]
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
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected shape (n,) with n >= 1')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    n = shape[0]
    rng = np.random.default_rng(seed)
    indices, indptr = _csr_pattern(n, rng)
    nnz = indices.shape[0]
    arrays = {
        'data': _complex_values(rng, (nnz,), dtype),
        'indices': indices,
        'indptr': indptr,
        'x': _complex_values(rng, (n,), dtype),
        'b': _complex_values(rng, (n,), dtype),
    }
    return Case(f'{shape}/{dtype.name}/seed={seed}', arrays, {})
