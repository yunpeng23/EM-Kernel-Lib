import numpy as np

from .._basic import _kernel, _registration


OP = 'linalg.complex_dot_product'


def _numpy(x, y):
    total = np.sum(np.conj(x) * y, dtype=x.dtype)
    return np.array([total], dtype=x.dtype)


def complex_dot_product(x, y, *, backend=None, implementation='default'):
    if backend is None:
        backend = 'numpy' if isinstance(x, np.ndarray) else 'cuda'
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    if backend == 'numpy':
        xp = np
    else:
        import cupy as xp
    if not isinstance(x, xp.ndarray) or not isinstance(y, xp.ndarray):
        raise TypeError('expected arrays on selected backend')
    if x.dtype not in (np.complex64, np.complex128):
        raise TypeError('expected complex64 or complex128 vectors')
    if y.dtype != x.dtype:
        raise TypeError('mixed array type or precision')
    if x.ndim != 1 or y.ndim != 1 or not x.size:
        raise ValueError('expected nonempty 1D vectors')
    if x.shape != y.shape:
        raise ValueError('input vectors must have matching shape')
    if not x.flags.c_contiguous or not y.flags.c_contiguous:
        raise ValueError('expected C-contiguous vectors')
    if (x.ctypes.data if xp is np else x.data.ptr) % x.itemsize:
        raise ValueError('unaligned vector')
    if (y.ctypes.data if xp is np else y.data.ptr) % y.itemsize:
        raise ValueError('unaligned vector')
    if backend == 'cuda':
        device = xp.cuda.Device().id
        if x.device.id != device or y.device.id != device:
            raise ValueError('input must reside on current device')
    reg = _registration(OP)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in (reg.blocks if backend == 'cuda' else reg.implementations(backend)):
        raise ValueError('unknown implementation')
    if xp is np:
        return _numpy(x, y)
    real = np.float32 if x.dtype == np.complex64 else np.float64
    entry = reg.blocks[implementation]
    if isinstance(entry, int):
        threads, items, variant = entry, 1, ''
    else:
        threads, items, variant = entry
    threads = int(threads)
    items = max(1, int(items))
    variant = '' if variant is None else str(variant)
    if not 1 <= threads <= 1024:
        raise ValueError('invalid block size')
    n = int(x.size)
    groups = (n + threads * items - 1) // (threads * items)
    groups = max(1, min(512, groups))
    if groups > 2**31 - 1:
        raise ValueError('launch too large')
    prec = 'float' if real is np.float32 else 'double'
    kernel = _kernel('linalg', 'complex_dot_product', prec, variant)
    out = xp.empty(1, dtype=x.dtype)
    scratch = xp.empty(2 * groups, dtype=real)
    counter = xp.zeros(1, dtype=np.int32)
    kernel((groups,), (threads,), (x, y, scratch, counter, out, np.int64(n)))
    return out
