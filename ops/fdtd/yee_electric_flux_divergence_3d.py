"""ρ=Σ D⁻ₐ(εₐEₐ)，当前边减前边，周期。 边到节点，ε 与 E 同位置。"""
import numpy as np

from .._basic import apply


def _numpy(e, epsilon, dx, dy, dz):
    d = e * epsilon
    return sum((d[i]-np.roll(d[i], 1, i))/h for i, h in enumerate((dx, dy, dz)))


def yee_electric_flux_divergence_3d(e, epsilon, spacing, *, backend=None, implementation='default'):
    return apply('fdtd.yee_electric_flux_divergence_3d', (e, epsilon,),
                 ((3,), (3,)), 3, (),
                 dict(spacing=spacing), _numpy, backend, implementation)
