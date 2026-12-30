"""w=Σ[εₐ Eₐ²+μₐ Hₐ²]/2，各分量已采样，按单元索引汇总，不再插值。 同一时刻的非色散材料，求和乘体积可得周期总能量。"""
import numpy as np

from .._basic import apply


def _numpy(e, h, epsilon, mu):
    return .5 * np.sum(epsilon*e*e + mu*h*h, axis=0)


def yee_energy_density_3d(e, h, epsilon, mu, *, backend=None, implementation='default'):
    return apply('fdtd.yee_energy_density_3d', (e, h, epsilon, mu,),
                 ((3,), (3,), (3,), (3,)), 3, (),
                 dict(), _numpy, backend, implementation)
