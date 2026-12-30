"""A′=A+sample·exp(−i phase)，单频无归一化，实虚两平面。 调用方逐步给出角频率乘时间，累积结果可再次输入。"""
import numpy as np

from .._basic import apply


def _numpy(acc, sample, phase):
    return acc + np.array([np.cos(phase), -np.sin(phase)])[:, None, None, None]*sample


def fdtd_dft_accumulation_3d(acc, sample, phase, *, backend=None, implementation='default'):
    return apply('fdtd.fdtd_dft_accumulation_3d', (acc, sample,),
                 ((2,), ()), 3, (2,),
                 dict(phase=phase), _numpy, backend, implementation)
