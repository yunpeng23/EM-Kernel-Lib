"""Workload generator for linalg.sparse_matrix_assembly."""
import numpy as np


CASES = [(4096,), (65536,), (1048576,)]
DTYPES = ('complex64', 'complex128')
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise ValueError('expected complex64 or complex128')
    params = dict(params or {})
    shape = tuple(int(v) for v in shape)
    if len(shape) == 1:
        n_rows = shape[0]
        n_cols = int(params.get('n_cols', n_rows))
        nnz = int(params.get('nnz', 8 * n_rows))
    elif len(shape) == 2:
        n_rows, n_cols = shape
        nnz = int(params.get('nnz', 8 * n_rows))
    elif len(shape) == 3:
        n_rows, n_cols, nnz = shape
    else:
        raise ValueError('expected (n,), (n_rows,n_cols) or (n_rows,n_cols,nnz)')
    if n_rows < 1 or n_cols < 1 or nnz < 0:
        raise ValueError('invalid sparse_matrix_assembly shape')
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n_rows, size=nnz, dtype=np.int64)
    cols = rng.integers(0, n_cols, size=nnz, dtype=np.int64)
    values = (rng.standard_normal(nnz) +
              1j * rng.standard_normal(nnz)).astype(dtype)
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, {
        'rows': np.ascontiguousarray(rows),
        'cols': np.ascontiguousarray(cols),
        'values': np.ascontiguousarray(values),
    }, {'n_rows': int(n_rows), 'n_cols': int(n_cols)})
