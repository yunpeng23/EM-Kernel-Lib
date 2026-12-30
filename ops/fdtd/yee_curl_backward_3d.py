"""磁场面到电场边，不含电流和材料更新。"""
from functools import lru_cache

import numpy as np

from .._periodic import ROOT, inputs, launch

OP = 'fdtd.yee_curl_backward_3d'


def yee_curl_backward_3d(field, spacing, *, backend=None, implementation='default'):
    from ...registry.fdtd.yee_curl_backward_3d import blocks, defaults, implementations
    arrays = (field,)
    xp, values = inputs(arrays, spacing, (), backend, 4)
    backend = 'numpy' if xp is np else 'cuda'
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in implementations(backend):
        raise ValueError('unknown implementation')
    if backend == 'cuda':
        shape = field.shape
        if implementation == 'cuda_idx07' and field.size < 2**30 and shape[-2] <= 4 * 65535 and shape[1] <= 65535 and shape[-1] <= 32 * (2**31 - 1):
            out = xp.empty(shape, dtype=arrays[0].dtype)
            dims = tuple(map(np.int64, shape[-3:]))
            precision = 'float' if values[0].dtype == np.float32 else 'double'
            _indexed(precision)(((shape[-1] + 31) // 32, (shape[-2] + 3) // 4, shape[1]), (32, 4, 1),
                                (*arrays, out, *dims, *values))
            return out
        return launch(xp, OP, arrays, field.shape, values, blocks[implementation])
    def derivative(v, axis):
        neighbor = np.roll(v, -1 if 'forward' in OP else 1, axis)
        return (neighbor - v if 'forward' in OP else v - neighbor) / values[axis]

    out = np.empty_like(field)
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        out[axis] = derivative(field[c], b) - derivative(field[b], c)
    return out


@lru_cache(maxsize=2)
def _indexed(precision):
    import cupy as cp
    source = ROOT / 'src/fdtd/yee_curl_backward_3d_idx07.cu'
    return cp.RawKernel(source.read_text(), 'yee_curl_backward_3d', options=(
        '--std=c++17', '-I' + str(ROOT / 'include'), '-DREAL_TYPE=' + precision))
