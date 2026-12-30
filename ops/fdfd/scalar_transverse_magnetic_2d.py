"""y 方向不变，时间约定为正指数。由安培定律消去电场，法向通量系数为两侧逆复导纳的调和平均。仅计算左端作用，不进行频域求解。"""
import numpy as np

from .._periodic import inputs, launch

OP = 'fdfd.scalar_transverse_magnetic_2d'


def scalar_transverse_magnetic_2d(u, sigma, epsilon, spacing, omega, mu, *, backend=None, implementation='default'):
    from ...registry.fdfd.scalar_transverse_magnetic_2d import blocks, defaults, implementations
    arrays = (u, sigma, epsilon)
    xp, values = inputs(arrays, spacing, (omega, mu), backend, 2)
    backend = 'numpy' if xp is np else 'cuda'
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in implementations(backend):
        raise ValueError('unknown implementation')
    if backend == 'cuda':
        return launch(xp, OP, arrays, u.shape, values, blocks[implementation])
    dx, dz, omega, mu = values
    gamma = sigma + 1j * omega * epsilon
    out = 1j * (omega * mu) * u
    for axis, step in enumerate((dx, dz)):
        for offset in (-1, 1):
            out += (u - np.roll(u, offset, axis)) * 2 / (gamma + np.roll(gamma, offset, axis)) / (step * step)
    return out
