"""H 位于 Yee 面，μ 是同面绝对磁导率。检查周期区域磁通守恒，输出有符号局部残差，不做全局归约。"""
import numpy as np

from .._periodic import inputs, launch

OP = 'fdtd.yee_magnetic_flux_divergence_3d'


def yee_magnetic_flux_divergence_3d(h, mu, spacing, *, backend=None, implementation='default'):
    from ...registry.fdtd.yee_magnetic_flux_divergence_3d import blocks, defaults, implementations
    arrays = (h, mu)
    xp, values = inputs(arrays, spacing, (), backend, 4)
    backend = 'numpy' if xp is np else 'cuda'
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in implementations(backend):
        raise ValueError('unknown implementation')
    if backend == 'cuda':
        return launch(xp, OP, arrays, h.shape[1:], values, blocks[implementation])
    dx, dy, dz = values
    b = mu * h
    out = np.zeros_like(h[0])
    for axis, step in enumerate((dx, dy, dz)):
        out += (np.roll(b[axis], -1, axis) - b[axis]) / step
    return out
