import numpy as np

from .._basic import _kernel, _registration


OP = 'linalg.complex_vector_norm'


def _numpy(x):
    real = np.float32 if x.dtype == np.complex64 else np.float64
    re = x.real.astype(real, copy=False)
    im = x.imag.astype(real, copy=False)
    total = np.sum(re * re + im * im, dtype=real)
    return np.array([np.sqrt(total)], dtype=real)


def complex_vector_norm(x, *, backend=None, implementation='default'):
    if backend is None:
        backend = 'numpy' if isinstance(x, np.ndarray) else 'cuda'
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    if backend == 'numpy':
        xp = np
    else:
        import cupy as xp
    if not isinstance(x, xp.ndarray):
        raise TypeError('expected array on selected backend')
    if x.dtype not in (np.complex64, np.complex128):
        raise TypeError('expected complex64 or complex128 vector')
    if x.ndim != 1 or not x.size:
        raise ValueError('expected nonempty 1D vector')
    if not x.flags.c_contiguous:
        raise ValueError('expected C-contiguous vector')
    if (x.ctypes.data if xp is np else x.data.ptr) % x.itemsize:
        raise ValueError('unaligned vector')
    if backend == 'cuda' and x.device.id != xp.cuda.Device().id:
        raise ValueError('input must reside on current device')
    reg = _registration(OP)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in (reg.blocks if backend == 'cuda' else reg.implementations(backend)):
        raise ValueError('unknown implementation')
    if xp is np:
        return _numpy(x)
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
    kernel = _kernel('linalg', 'complex_vector_norm', prec, variant)
    out = xp.empty(1, dtype=real)
    scratch = xp.empty(groups, dtype=real)
    counter = xp.zeros(1, dtype=np.int32)
    kernel((groups,), (threads,), (x, scratch, counter, out, np.int64(n)))
    return out
