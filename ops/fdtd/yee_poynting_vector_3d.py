"""S=E×H，E 边沿两个横向正邻平均四点，H 面沿法向正邻平均两点，周期。 输入须时间同步，输出在体心。"""
import numpy as np

from .._basic import apply


def _numpy(e, h):
    def average(v, i):
        return (v + np.roll(v, -1, i)) * .5
    ec = np.stack([average(average(e[i], (i+1)%3), (i+2)%3) for i in range(3)])
    hc = np.stack([average(h[i], i) for i in range(3)])
    return np.cross(ec, hc, axis=0)


def yee_poynting_vector_3d(e, h, *, backend=None, implementation='default'):
    return apply('fdtd.yee_poynting_vector_3d', (e, h,),
                 ((3,), (3,)), 3, (3,),
                 dict(), _numpy, backend, implementation)
