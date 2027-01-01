"""Complex CSR SpMM C=A B with row-major B and C."""
import numpy as np

from .._basic import _kernel, _registration

NAME = 'complex_csr_spmm'
OP = 'linalg.' + NAME


def _threads(reg, implementation):
    block = reg.blocks[implementation]
    if isinstance(block, dict):
        block = block.get('threads', block.get('block', 0))
    elif isinstance(block, (tuple, list)):
        block = block[0]
    threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    return threads


def _resolve(first, backend, implementation):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    reg = _registration(OP)
    options = reg.implementations(backend)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in options:
        raise ValueError('unsupported implementation')
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    else:
        xp = np
        device = None
    return backend, implementation, xp, reg, device


def _arrays_valid(items, xp, device):
    for a in items:
        if not isinstance(a, xp.ndarray):
            raise TypeError('all arrays must use the selected backend')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if not a.flags.c_contiguous or ptr % a.itemsize:
            raise ValueError('expected aligned C-contiguous arrays')
        if xp is not np and a.device.id != device:
            raise ValueError('expected arrays on the current device')


def _csr_valid(data, indices, indptr, others, xp, device, shape_check):
    _arrays_valid((data, indices, indptr, *others), xp, device)
    if data.dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise TypeError('expected complex64 or complex128 data')
    if indices.dtype != np.int64 or indptr.dtype != np.int64:
        raise TypeError('indices and indptr must be int64')
    for a in others:
        if a.dtype != data.dtype:
            raise TypeError('complex arrays must have the same dtype')
    if data.ndim != 1 or indices.ndim != 1 or data.shape[0] != indices.shape[0]:
        raise ValueError('data and indices must be matching 1D arrays')
    if indptr.ndim != 1 or indptr.shape[0] < 2:
        raise ValueError('indptr must have shape (n+1,) with n >= 1')
    n = indptr.shape[0] - 1
    shape_check(n)
    return n


def _precision(dtype):
    return 'float' if dtype == np.dtype('complex64') else 'double'


def _numpy(data, indices, indptr, B):
    n, nrhs = B.shape
    lengths = np.diff(indptr)
    row = np.repeat(np.arange(n, dtype=np.int64), lengths)
    out = np.zeros((n, nrhs), dtype=data.dtype)
    if data.size:
        for j in range(nrhs):
            col = np.zeros(n, dtype=data.dtype)
            np.add.at(col, row, data * B[indices, j])
            out[:, j] = col
    return out


def complex_csr_spmm(data, indices, indptr, B, *, backend=None, implementation='default'):
    """Complex CSR SpMM C=A B with row-major B and C."""
    backend, implementation, xp, reg, device = _resolve(data, backend, implementation)

    def shape_check(n):
        if B.ndim != 2 or B.shape[0] != n or B.shape[1] < 1:
            raise ValueError('B must have shape (n, nrhs) with nrhs >= 1')

    n = _csr_valid(data, indices, indptr, (B,), xp, device, shape_check)
    nrhs = int(B.shape[1])
    if backend == 'numpy':
        return _numpy(data, indices, indptr, B)
    out = xp.empty((n, nrhs), dtype=data.dtype)
    threads = _threads(reg, implementation)
    total = n * nrhs
    grid = (total + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    kernel = _kernel('linalg', NAME, _precision(data.dtype), '')
    kernel((grid,), (threads,), (data, indices, indptr, B, out,
                                 np.int64(n), np.int64(nrhs)))
    return out
