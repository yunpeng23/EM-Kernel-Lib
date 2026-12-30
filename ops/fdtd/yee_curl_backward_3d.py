"""磁场面到电场边，不含电流和材料更新。"""
import numpy as np

from .._periodic import inputs, launch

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
        return launch(xp, OP, arrays, field.shape, values, blocks[implementation])
    def derivative(v, axis):
        neighbor = np.roll(v, -1 if 'forward' in OP else 1, axis)
        return (neighbor - v if 'forward' in OP else v - neighbor) / values[axis]

    out = np.empty_like(field)
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        out[axis] = derivative(field[c], b) - derivative(field[b], c)
    return out
