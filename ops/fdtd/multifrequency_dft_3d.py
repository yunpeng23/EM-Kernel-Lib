"""Multi-frequency 3D DFT accumulation: A'_k = A_k + sample * exp(-i*phase_k)."""
import sys

import numpy as np

from .._basic import _kernel, _registration

OP = 'fdtd.multifrequency_dft_3d'

# Local fallback metadata mirrors registry/fdtd/multifrequency_dft_3d.py; the
# canonical registry module remains the source used inside the framework.
defaults = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
blocks = {'cuda_b256': (256, 1, '')}


def implementations(backend):
    if backend == 'cuda':
        return {key: f'{value[0]} threads, {value[1]} items per thread'
                for key, value in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'vectorized NumPy'}
    raise ValueError('unsupported backend')


def _registry():
    try:
        return _registration(OP)
    except (ValueError, ModuleNotFoundError):
        return sys.modules[__name__]


def _inputs(acc, sample, phase, backend):
    first = acc
    if backend is None:
        backend = 'numpy' if isinstance(first, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')
    if not isinstance(first, xp.ndarray) or first.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 on the requested backend')
    if first.ndim != 5 or first.shape[0] != 2:
        raise ValueError('acc must have shape (2, K, nx, ny, nz)')
    K = first.shape[1]
    dims = first.shape[2:]
    if K < 1 or not all(dims):
        raise ValueError('empty or missing dimensions')
    for value in (sample, phase):
        if not isinstance(value, xp.ndarray) or value.dtype != first.dtype:
            raise TypeError('mixed array type or precision')
    if sample.shape != dims:
        raise ValueError('invalid sample shape')
    if phase.shape != (K,):
        raise ValueError('invalid phase shape')
    for value in (first, sample, phase):
        if not value.flags.c_contiguous:
            raise ValueError('invalid field layout')
        if backend == 'cuda' and value.device.id != xp.cuda.Device().id:
            raise ValueError('wrong CUDA device')
        ptr = value.ctypes.data if xp is np else value.data.ptr
        if ptr % value.itemsize:
            raise ValueError('unaligned field')
    return xp, backend, dims, K


def _numpy(acc, sample, phase):
    c = np.cos(phase).reshape((-1, 1, 1, 1))
    s = np.sin(phase).reshape((-1, 1, 1, 1))
    out = np.empty(acc.shape, dtype=acc.dtype)
    out[0] = acc[0] + sample[None, ...] * c
    out[1] = acc[1] - sample[None, ...] * s
    return out


def multifrequency_dft_3d(acc, sample, phase, *, backend=None, implementation='default'):
    xp, backend, dims, K = _inputs(acc, sample, phase, backend)
    reg = _registry()
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in reg.implementations(backend):
        raise ValueError('unknown implementation')
    if backend == 'numpy':
        return np.array(_numpy(acc, sample, phase), dtype=acc.dtype, order='C', copy=True)
    threads, items, variant = reg.blocks[implementation]
    out = xp.empty(acc.shape, dtype=acc.dtype)
    count = int(np.prod(dims, dtype=np.int64))
    grid = (count + threads * items - 1) // (threads * items)
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    precision = 'float' if acc.dtype == np.float32 else 'double'
    kernel = _kernel('fdtd', 'multifrequency_dft_3d', precision, variant)
    kernel((grid,), (threads,),
           (acc, sample, phase, out, *map(np.int64, dims), np.int64(K)))
    return out


call = multifrequency_dft_3d
