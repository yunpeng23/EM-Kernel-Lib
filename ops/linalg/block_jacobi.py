"""Block Jacobi application with precomputed inverse blocks."""
import numpy as np

from .._basic import _kernel, _registration

OP = 'linalg.block_jacobi'
NAME = 'block_jacobi'
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': 256}
_FALLBACK = {
    'cuda': {'cuda_b256': 'one thread per output row, 256 threads'},
    'numpy': {'numpy_roll': 'vectorized NumPy block matvec'},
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


def _numpy(inv_blocks, x):
    nb, B, _ = inv_blocks.shape
    out = np.sum(inv_blocks * x.reshape(nb, 1, B), axis=2)
    return np.ascontiguousarray(out.reshape(-1), dtype=x.dtype)


def block_jacobi(inv_blocks, x, *, backend=None, implementation='default'):
    """Return y_b = G_b x_b for stored inverse blocks G_b and block vectors x_b."""
    if backend is None:
        backend = 'numpy' if isinstance(inv_blocks, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')

    if not isinstance(inv_blocks, xp.ndarray) or not isinstance(x, xp.ndarray):
        raise TypeError('expected arrays on the selected backend')
    if inv_blocks.dtype not in (np.complex64, np.complex128):
        raise TypeError('expected complex64 or complex128 inverse blocks')
    if x.dtype != inv_blocks.dtype:
        raise TypeError('x and inv_blocks must share precision')
    if inv_blocks.ndim != 3:
        raise ValueError('inv_blocks must have shape (nb,B,B)')
    nb, B, B2 = inv_blocks.shape
    if nb < 1 or B < 1 or B > 32 or B != B2:
        raise ValueError('expected nb>=1 and 1<=B<=32 square blocks')
    if x.ndim != 1 or x.shape[0] != nb * B:
        raise ValueError('x must have shape (nb*B,)')
    for a in (inv_blocks, x):
        if not a.flags.c_contiguous:
            raise ValueError('expected C-contiguous arrays')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if ptr % a.itemsize:
            raise ValueError('unaligned array')
        if backend == 'cuda' and a.device.id != xp.cuda.Device().id:
            raise ValueError('input must reside on current device')

    _key, threads = _resolve(backend, implementation)
    if backend == 'numpy':
        return _numpy(inv_blocks, x)

    out = xp.empty(x.shape, dtype=x.dtype)
    n = nb * B
    grid = (n + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    precision = 'float' if x.dtype == np.complex64 else 'double'
    kernel = _kernel('linalg', NAME, precision, '')
    kernel((grid,), (threads,), (
        inv_blocks, x, out, np.int64(nb), np.int64(B)))
    return out
