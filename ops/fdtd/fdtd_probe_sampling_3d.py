"""out(i,j,k)=field(i,j,2k)，固定 z 偶数点规则接收阵列，奇数长度保留末点。 单分量规则采样，不做散点插值。"""
import numpy as np

from .._basic import apply


def _numpy(field):
    return field[..., ::2]


def fdtd_probe_sampling_3d(field, *, backend=None, implementation='default'):
    return apply('fdtd.fdtd_probe_sampling_3d', (field,),
                 ((),), 3, 'even',
                 dict(), _numpy, backend, implementation)
