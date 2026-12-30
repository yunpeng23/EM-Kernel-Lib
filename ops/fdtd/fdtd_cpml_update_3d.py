"""ψ′=bψ+ag，修正导数 g′=g/κ+ψ′。输入 g 为单轴离散导数，返回两个平面 ψ′、g′。 调用方提供预计算系数，κ≥1，0≤b≤1。不构造边界层。"""
import numpy as np

from .._basic import apply


def _numpy(g, psi, a, b, kappa):
    new = b*psi + a*g
    return np.stack([new, g/kappa + new])


def fdtd_cpml_update_3d(g, psi, a, b, kappa, *, backend=None, implementation='default'):
    return apply('fdtd.fdtd_cpml_update_3d', (g, psi, a, b, kappa,),
                 ((), (), (), (), ()), 3, (2,),
                 dict(), _numpy, backend, implementation)
