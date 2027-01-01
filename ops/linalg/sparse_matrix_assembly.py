"""COO to CSR assembly preserving duplicates and stable column order."""
import numpy as np

from .._basic import _kernel, _registration

OP = 'linalg.sparse_matrix_assembly'
NAME = 'sparse_matrix_assembly'
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': 256}
_FALLBACK = {
    'cuda': {'cuda_b256': 'single-block stable row/column scatter-sort, 256 threads'},
    'numpy': {'numpy_roll': 'vectorized two-pass stable NumPy argsort'},
}


def _resolve(backend, implementation):
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        defaults = _DEFAULTS
        options = _FALLBACK[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = reg.blocks
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    block = blocks.get(key, 256)
    threads = int(block[0]) if isinstance(block, (tuple, list)) else int(block)
    return key, threads


def _numpy(rows, cols, values, n_rows):
    nnz = rows.size
    if nnz == 0:
        return (
            np.empty(0, dtype=values.dtype),
            np.empty(0, dtype=np.int64),
            np.zeros(n_rows + 1, dtype=np.int64),
        )
    order = np.argsort(cols, kind='stable')
    order = order[np.argsort(rows[order], kind='stable')]
    data = values[order].copy()
    indices = cols[order].astype(np.int64, copy=True)
    counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    indptr[1:] = np.cumsum(counts, dtype=np.int64)
    return data, indices, indptr


def sparse_matrix_assembly(rows, cols, values, n_rows, n_cols, *,
                           backend=None, implementation='default'):
    """Return independent (data, indices, indptr) in stable row/column order."""
    if backend is None:
        backend = 'numpy' if isinstance(rows, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')

    for value, label in ((n_rows, 'n_rows'), (n_cols, 'n_cols')):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(label + ' must be a positive Python int')
        if value < 1 or value > 2**63 - 1:
            raise ValueError('invalid ' + label)

    arrays = (rows, cols, values)
    for a in arrays:
        if not isinstance(a, xp.ndarray):
            raise TypeError('expected arrays on the selected backend')
        if a.ndim != 1:
            raise ValueError('rows, cols and values must be one-dimensional')
        if not a.flags.c_contiguous:
            raise ValueError('expected C-contiguous arrays')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if ptr % a.itemsize:
            raise ValueError('unaligned array')
        if backend == 'cuda' and a.device.id != xp.cuda.Device().id:
            raise ValueError('input must reside on current device')

    if rows.dtype != np.int64 or cols.dtype != np.int64:
        raise TypeError('rows and cols must be int64')
    if values.dtype not in (np.complex64, np.complex128):
        raise TypeError('values must be complex64 or complex128')
    if not (rows.shape == cols.shape == values.shape):
        raise ValueError('rows, cols and values must have the same length')

    _key, threads = _resolve(backend, implementation)
    nnz = rows.shape[0]
    if backend == 'numpy':
        return _numpy(rows, cols, values, n_rows)
    if nnz == 0:
        return (
            xp.empty(0, dtype=values.dtype),
            xp.empty(0, dtype=np.int64),
            xp.zeros(n_rows + 1, dtype=np.int64),
        )

    data = xp.empty(nnz, dtype=values.dtype)
    indices = xp.empty(nnz, dtype=np.int64)
    indptr = xp.empty(n_rows + 1, dtype=np.int64)
    cursor = xp.empty(n_rows, dtype=np.int64)
    order = xp.empty(nnz, dtype=np.int64)
    precision = 'float' if values.dtype == np.complex64 else 'double'
    kernel = _kernel('linalg', NAME, precision, '')
    kernel((1,), (threads,), (
        rows, cols, values, data, indices, indptr, cursor, order,
        np.int64(n_rows), np.int64(nnz)))
    return data, indices, indptr
