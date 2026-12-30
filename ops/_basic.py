"""Array contract and NVRTC launcher shared by the local field operators."""
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=128)
def _kernel(category, name, precision, variant):
    import cupy as cp
    path = ROOT / 'src' / category / (name + variant + '.cu')
    return cp.RawKernel(path.read_text(), name, options=(
        '--std=c++17', '-I' + str(ROOT / 'include'), '-DREAL_TYPE=' + precision))


@lru_cache(maxsize=32)
def _registration(op):
    # Registration is static within a loaded package. Never cache input arrays.
    from ..registry import registration
    return registration(op)


def apply(op, arrays, prefixes, rank, output, params, cpu, backend, implementation):
    first = arrays[0]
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
    dims = first.shape[-rank:]
    if len(dims) != rank or not all(dims):
        raise ValueError('empty or missing spatial dimensions')
    for v, prefix in zip(arrays, prefixes):
        if not isinstance(v, xp.ndarray) or v.dtype != first.dtype:
            raise TypeError('mixed array type or precision')
        if v.shape != prefix + dims or not v.flags.c_contiguous:
            raise ValueError('invalid field shape or layout')
        if backend == 'cuda' and v.device.id != xp.cuda.Device().id:
            raise ValueError('wrong CUDA device')
        if (v.ctypes.data if xp is np else v.data.ptr) % v.itemsize:
            raise ValueError('unaligned field')
    scalars = []
    for key, value in params.items():
        if key == 'spacing':
            if not isinstance(value, (tuple, list, np.ndarray)) or np.ndim(value) != 1 or len(value) != 3:
                raise ValueError('three steps required')
            values = value
        else:
            values = (value,)
        for item in values:
            if isinstance(item, bool) or not isinstance(item, Real):
                raise TypeError('real host scalar required')
            number = first.dtype.type(item)
            if not np.isfinite(number) or (key in ('spacing', 'omega', 'mu') and number <= 0):
                raise ValueError('invalid physical parameter')
            scalars.append(number)
    reg = _registration(op)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in reg.implementations(backend):
        raise ValueError('unknown implementation')
    if xp is np:
        return np.array(cpu(*arrays, *scalars), dtype=first.dtype, order='C', copy=True)
    dest = dims if output != 'even' else (*dims[:-1], (dims[-1] + 1) // 2)
    shape = dest if output == 'even' else output + dims
    out = xp.empty(shape, dtype=first.dtype)
    threads, items, variant = reg.blocks[implementation]
    count = int(np.prod(dest))
    blocks = (count + threads * items - 1) // (threads * items)
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    category, name = op.split('.')
    kernel = _kernel(category, name, 'float' if first.itemsize == 4 else 'double', variant)
    kernel((blocks,), (threads,), (*arrays, out, *map(np.int64, dims), *scalars))
    return out
