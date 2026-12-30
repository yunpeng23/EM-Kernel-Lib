"""有源激励的单时间步，J 是电场边上已采样的外加体电流密度，正号约定为流出，σE 只在居中损耗项出现。"""
from functools import lru_cache

import numpy as np

from .._periodic import ROOT, inputs, launch

OP = 'fdtd.yee_electric_field_update_with_current_3d'


def yee_electric_field_update_with_current_3d(e, h, epsilon, sigma, j, spacing, dt, *, backend=None, implementation='default'):
    from ...registry.fdtd.yee_electric_field_update_with_current_3d import blocks, defaults, implementations
    arrays = (e, h, epsilon, sigma, j)
    xp, values = inputs(arrays, spacing, (dt,), backend, 4)
    backend = 'numpy' if xp is np else 'cuda'
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in implementations(backend):
        raise ValueError('unknown implementation')
    if backend == 'cuda':
        shape = e.shape
        if implementation == 'cuda_idx03' and shape[-2] <= 4 * 65535 and 3 * shape[1] <= 65535 and shape[-1] <= 32 * (2**31 - 1):
            out = xp.empty(shape, dtype=arrays[0].dtype)
            dims = tuple(map(np.int64, shape[-3:]))
            precision = 'float' if values[0].dtype == np.float32 else 'double'
            _indexed(precision)(((shape[-1] + 31) // 32, (shape[-2] + 3) // 4, 3 * shape[1]), (32, 4, 1),
                                (*arrays, out, *dims, *values))
            return out
        return launch(xp, OP, arrays, e.shape, values, blocks[implementation])
    steps, dt = values[:3], values[3]
    out = np.empty_like(e)
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        curl = (h[b] - np.roll(h[b], 1, a)) / steps[a] - (h[a] - np.roll(h[a], 1, b)) / steps[b]
        loss = sigma[c] * dt * 0.5
        out[c] = ((epsilon[c] - loss) * e[c] + dt * (curl - j[c])) / (epsilon[c] + loss)
    return out


@lru_cache(maxsize=2)
def _indexed(precision):
    import cupy as cp
    source = ROOT / 'src/fdtd/yee_electric_field_update_with_current_3d_idx03.cu'
    return cp.RawKernel(source.read_text(), 'yee_electric_field_update_with_current_3d', options=(
        '--std=c++17', '-I' + str(ROOT / 'include'), '-DREAL_TYPE=' + precision))
