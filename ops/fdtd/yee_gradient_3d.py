"""Gₐ=(φ(q+eₐ)−φ(q))/Δa，周期。 节点到边，可与前向旋度级联。"""
import numpy as np

from .._basic import apply


def _numpy(phi, dx, dy, dz):
    return np.stack([(np.roll(phi, -1, i)-phi)/h for i, h in enumerate((dx, dy, dz))])


def yee_gradient_3d(phi, spacing, *, backend=None, implementation='default'):
    return apply('fdtd.yee_gradient_3d', (phi,),
                 ((),), 3, (3,),
                 dict(spacing=spacing), _numpy, backend, implementation)
