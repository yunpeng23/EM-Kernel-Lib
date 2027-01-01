"""Sampled Yee field values at sparse integer grid indices with periodic floor-mod indices.

This operator cannot use ops._basic.apply directly because indices are int64 while
field is float32/float64 and the output shape is (C, N).  The dedicated launcher
keeps the shared array contract and reuses _basic._kernel and _basic._registration.
Add a registry module registry/fdtd/yee_point_sampling_3d.py with defaults
{'cuda': 'cuda_b256', 'numpy': 'numpy_roll'} and blocks {'cuda_b256': 256}.
"""
import numpy as np

from .._basic import _kernel, _registration

OP = 'fdtd.yee_point_sampling_3d'
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': 256}
_FALLBACK_IMPLEMENTATIONS = {
    'cuda': {'cuda_b256': 'one sample point per thread, 256 threads'},
    'numpy': {'numpy_roll': 'vectorized NumPy periodic integer gather'},
}


def _resolve(backend, implementation):
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        defaults = _DEFAULTS
        options = _FALLBACK_IMPLEMENTATIONS[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = reg.blocks
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    return key, blocks.get(key, 256)


def _threads(block):
    if isinstance(block, (tuple, list)):
        return int(block[0])
    return int(block)


def _validate(field, indices, backend):
    if backend is None:
        backend = 'numpy' if isinstance(field, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')

    if not isinstance(field, xp.ndarray):
        raise TypeError('expected a field array on the selected backend')
    if field.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 field')
    if field.ndim != 4 or field.shape[0] < 1 or any(size < 1 for size in field.shape[1:]):
        raise ValueError('expected field shape (C,nx,ny,nz) with positive sizes')
    if not field.flags.c_contiguous:
        raise ValueError('field must be C contiguous')
    pointer = field.ctypes.data if xp is np else field.data.ptr
    if pointer % field.itemsize:
        raise ValueError('unaligned field array')

    if not isinstance(indices, xp.ndarray):
        raise TypeError('expected an int64 indices array on the selected backend')
    if indices.dtype != np.int64:
        raise TypeError('indices must be int64')
    if indices.ndim != 2 or indices.shape[1] != 3 or indices.shape[0] < 1:
        raise ValueError('expected indices shape (N,3) with N>=1')
    if not indices.flags.c_contiguous:
        raise ValueError('indices must be C contiguous')
    pointer = indices.ctypes.data if xp is np else indices.data.ptr
    if pointer % indices.itemsize:
        raise ValueError('unaligned indices array')

    if backend == 'cuda':
        device = xp.cuda.Device().id
        if field.device.id != device or indices.device.id != device:
            raise ValueError('wrong CUDA device')
    return xp, backend


def _numpy_gather(field, indices):
    _, nx, ny, nz = field.shape
    reduced = np.mod(indices, np.asarray((nx, ny, nz), dtype=np.int64))
    return np.ascontiguousarray(field[:, reduced[:, 0], reduced[:, 1], reduced[:, 2]])


def yee_point_sampling_3d(field, indices, *, backend=None, implementation='default'):
    xp, backend = _validate(field, indices, backend)
    key, block = _resolve(backend, implementation)
    if backend == 'numpy':
        return _numpy_gather(field, indices)

    C, nx, ny, nz = field.shape
    N = indices.shape[0]
    threads = _threads(block)
    blocks = (N + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    out = xp.empty((C, N), dtype=field.dtype)
    precision = 'float' if field.dtype == np.float32 else 'double'
    kernel = _kernel('fdtd', OP.split('.')[1], precision, '')
    kernel((blocks,), (threads,), (
        field, indices, out,
        np.int64(C), np.int64(nx), np.int64(ny), np.int64(nz), np.int64(N)))
    return out
