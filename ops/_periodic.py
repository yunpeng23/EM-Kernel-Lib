"""Shared metadata checks and JIT launcher for periodic differential operators."""
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def inputs(arrays, spacing, scalars, backend, rank):
    first = arrays[0]
    if backend is None:
        backend = 'numpy' if isinstance(first, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')
    if not isinstance(first, xp.ndarray):
        raise TypeError('expected an array on the selected backend')
    if not first.size or first.ndim != rank or (rank == 4 and first.shape[0] != 3):
        raise ValueError('invalid field shape')
    types = (np.complex64, np.complex128) if rank == 2 else (np.float32, np.float64)
    if first.dtype not in types:
        raise TypeError('unsupported field precision')
    scalar = np.float32 if first.dtype == types[0] else np.float64
    for i, a in enumerate(arrays):
        if not isinstance(a, xp.ndarray) or a.dtype != (scalar if i else first.dtype):
            raise TypeError('mixed backend or precision')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if a.shape != first.shape or not a.flags.c_contiguous or ptr % a.itemsize:
            raise ValueError('expected matching shapes, aligned C layout')
        if xp is not np and a.device.id != xp.cuda.Device().id:
            raise ValueError('wrong device')
    if not isinstance(spacing, (tuple, list, np.ndarray)) or np.ndim(spacing) != 1 or len(spacing) != min(rank, 3):
        raise ValueError('one spacing per axis required')
    values = (*spacing, *scalars)
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in values):
        raise TypeError('expected real host parameters')
    with np.errstate(over='ignore', under='ignore'):
        values = tuple(map(scalar, values))
    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError('positive finite parameters required at field precision')
    return xp, values


@lru_cache(maxsize=32)
def kernel(op, precision):
    import cupy as cp
    category, name = op.split('.')
    path = ROOT / 'src' / category / (name + '.cu')
    return cp.RawKernel(path.read_text(), name, options=(
        '--std=c++17', '-I' + str(ROOT / 'include'), '-DREAL_TYPE=' + precision))


def launch(xp, op, arrays, shape, params, threads):
    grid = (int(np.prod(shape)) + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('grid exceeds CUDA x limit')
    out = xp.empty(shape, dtype=arrays[0].dtype)
    dims = tuple(map(np.int64, shape[-3:]))
    precision = 'float' if params[0].dtype == np.float32 else 'double'
    kernel(op, precision)((grid,), (threads,), (*arrays, out, *dims, *params))
    return out
