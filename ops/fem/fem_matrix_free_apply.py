import numpy as np

from .._basic import _kernel, _registration

NAME = 'fem_matrix_free_apply'
OP = 'fem.' + NAME
_FLOAT_DTYPES = (np.dtype('float32'), np.dtype('float64'))
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': (256, 1, '')}
_FALLBACK = {
    'cuda': {'cuda_b256': '256 threads per block'},
    'numpy': {'numpy_roll': 'vectorized NumPy'},
}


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
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        reg = None
    if reg is None:
        defaults = _DEFAULTS
        options = _FALLBACK[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = getattr(reg, 'blocks', _BLOCKS)
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    block = blocks.get(key, (256, 1, '')) if isinstance(blocks, dict) else (256, 1, '')
    variant = ''
    if isinstance(block, dict):
        threads = int(block.get('threads', block.get('block', 256)))
        variant = str(block.get('variant', ''))
    elif isinstance(block, (tuple, list)):
        threads = int(block[0])
        if len(block) > 2:
            variant = str(block[2])
    else:
        threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    else:
        xp = np
        device = None
    return backend, key, xp, device, threads, variant


def _check_array(a, name, dtype, ndim, xp, device):
    if not isinstance(a, xp.ndarray):
        raise TypeError(name + ' must be an array on the selected backend')
    if a.dtype != np.dtype(dtype):
        raise TypeError(name + ' has an unsupported dtype')
    if a.ndim != ndim:
        raise ValueError(name + ' has an invalid rank')
    if not a.flags.c_contiguous:
        raise ValueError(name + ' must be C-contiguous')
    ptr = a.ctypes.data if xp is np else a.data.ptr
    if ptr % a.itemsize:
        raise ValueError(name + ' must be aligned')
    if device is not None and a.device.id != device:
        raise ValueError(name + ' is on a different CUDA device')


def _precision(dtype):
    return 'float' if dtype == np.dtype('float32') else 'double'


def _check_dofs_host(dofs, n):
    if dofs.size == 0:
        raise ValueError('dofs must not be empty')
    if int(dofs.min()) < 0 or int(dofs.max()) >= n:
        raise ValueError('dofs entries must lie in [0, N)')
    ordered = np.sort(dofs, axis=0)
    if not np.all(ordered[1:] != ordered[:-1]):
        raise ValueError('dofs within each element must be distinct')


def _numpy(local, dofs, x):
    n = x.shape[0]
    y = np.zeros(n, dtype=local.dtype)
    xg = x[dofs]
    local_rows = np.einsum('ijm,jm->im', local, xg)
    for i in range(6):
        np.add.at(y, dofs[i], local_rows[i])
    return np.ascontiguousarray(y, dtype=local.dtype)


def _validate_values(local, dofs, x, n):
    if not bool(np.isfinite(local).all()):
        raise ValueError('local must contain only finite values')
    if not bool(np.isfinite(x).all()):
        raise ValueError('x must contain only finite values')
    _check_dofs_host(dofs, n)


def _validate_values_cuda(local, dofs, x, n, xp):
    if not bool(xp.all(xp.isfinite(local))):
        raise ValueError('local must contain only finite values')
    if not bool(xp.all(xp.isfinite(x))):
        raise ValueError('x must contain only finite values')
    if int(xp.min(dofs)) < 0 or int(xp.max(dofs)) >= n:
        raise ValueError('dofs entries must lie in [0, N)')
    for i in range(6):
        for j in range(i + 1, 6):
            if bool(xp.any(dofs[i] == dofs[j])):
                raise ValueError('dofs within each element must be distinct')


def fem_matrix_free_apply(local, dofs, x, *,
                          backend=None, implementation='default'):
    """Compute y = A x element-by-element from local (6,6,M) and dofs (6,M)."""
    backend, implementation, xp, device, threads, variant = _resolve(
        local, backend, implementation)
    dtype = getattr(local, 'dtype', None)
    if dtype not in _FLOAT_DTYPES:
        raise TypeError('local must have dtype float32 or float64')
    _check_array(local, 'local', dtype, 3, xp, device)
    _check_array(dofs, 'dofs', np.int64, 2, xp, device)
    _check_array(x, 'x', dtype, 1, xp, device)

    m = local.shape[2]
    if m < 1 or local.shape[:2] != (6, 6):
        raise ValueError('local must have shape (6, 6, M) with M >= 1')
    if dofs.shape != (6, m):
        raise ValueError('dofs must have shape (6, M)')
    n = x.shape[0]
    if n < 1:
        raise ValueError('x must have shape (N,) with N >= 1')
    if backend == 'numpy':
        _validate_values(local, dofs, x, n)
        return _numpy(local, dofs, x)

    _validate_values_cuda(local, dofs, x, n, xp)
    y = xp.zeros((n,), dtype=local.dtype)
    grid = (m + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    kernel = _kernel('fem', NAME, _precision(dtype), variant)
    kernel((grid,), (threads,), (
        local, dofs, x, y, np.int64(m), np.int64(n)))
    return y
