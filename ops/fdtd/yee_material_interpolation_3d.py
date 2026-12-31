"""Cell-center scalar material interpolated to three Yee E-edge channels.

Input is a C-contiguous scalar array material (nx,ny,nz) on the selected
backend.  Periodically wraps negative neighbors and returns a new
(3,nx,ny,nz) array ordered (Ex, Ey, Ez), each plane being the four-cell
arithmetic average of the two transverse axes:

    Ox = (M(i,j,k) + M(i,j-1,k) + M(i,j,k-1) + M(i,j-1,k-1)) / 4
    Oy = (M(i,j,k) + M(i-1,j,k) + M(i,j,k-1) + M(i-1,j,k-1)) / 4
    Oz = (M(i,j,k) + M(i-1,j,k) + M(i,j-1,k) + M(i-1,j-1,k)) / 4.
"""
import numpy as np

from .._basic import apply

OP = 'fdtd.yee_material_interpolation_3d'


def _numpy(material):
    half = material.dtype.type(0.5)

    def average(v, axis):
        return (v + np.roll(v, 1, axis=axis)) * half

    ox = average(average(material, 2), 1)
    oy = average(average(material, 2), 0)
    oz = average(average(material, 1), 0)
    return np.stack((ox, oy, oz), axis=0)


def yee_material_interpolation_3d(material, *,
                                  backend=None, implementation='default'):
    """Return (Ex,Ey,Ez) edge material without modifying the input array.

    The mapping is the periodic equal-weight four-cell arithmetic average.
    Callers provide finite real samples; negative finite values are valid.
    CUDA runs on the current device and stream without scanning values.
    """
    return apply(
        OP,
        (material,),
        ((),),
        3,
        (3,),
        {},
        _numpy,
        backend,
        implementation,
    )
