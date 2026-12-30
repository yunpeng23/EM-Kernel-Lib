"""有源激励的单时间步，J 是电场边上已采样的外加体电流密度，正号约定为流出，σE 只在居中损耗项出现。"""
import numpy as np

from .._periodic import inputs, launch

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
        return launch(xp, OP, arrays, e.shape, values, blocks[implementation])
    steps, dt = values[:3], values[3]
    out = np.empty_like(e)
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        curl = (h[b] - np.roll(h[b], 1, a)) / steps[a] - (h[a] - np.roll(h[a], 1, b)) / steps[b]
        loss = sigma[c] * dt * 0.5
        out[c] = ((epsilon[c] - loss) * e[c] + dt * (curl - j[c])) / (epsilon[c] + loss)
    return out
