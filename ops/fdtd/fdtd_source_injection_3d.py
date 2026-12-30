"""out=field+scale·source，同位置软源叠加。 注入到单个场分量，不提供硬源覆盖。"""
import numpy as np

from .._basic import apply


def _numpy(field, source, scale):
    return field + scale*source


def fdtd_source_injection_3d(field, source, scale, *, backend=None, implementation='default'):
    return apply('fdtd.fdtd_source_injection_3d', (field, source,),
                 ((), ()), 3, (),
                 dict(scale=scale), _numpy, backend, implementation)
