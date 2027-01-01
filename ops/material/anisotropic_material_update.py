"""Pointwise real anisotropic constitutive update D = eps0 * eps_r @ E."""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'material.anisotropic_material_update'

def _check_eps0(eps0, first):
    dtype = getattr(first, 'dtype', None)
    if dtype is None or dtype not in (np.dtype('float32'), np.dtype('float64')):
        return
    if isinstance(eps0, (bool, np.bool_)) or not isinstance(eps0, Real):
        raise TypeError('eps0 must be a positive real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore'):
            value = dtype.type(eps0)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError('eps0 outside field precision') from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError('eps0 must be positive and finite in field precision')

def _numpy(e, eps_tensor, eps0):
    ex, ey, ez = e[0], e[1], e[2]
    xx, yy, zz, xy, xz, yz = eps_tensor
    dx = eps0 * (xx * ex + xy * ey + xz * ez)
    dy = eps0 * (xy * ex + yy * ey + yz * ez)
    dz = eps0 * (xz * ex + yz * ey + zz * ez)
    return np.stack((dx, dy, dz), axis=0)


def anisotropic_material_update(e, eps_tensor, eps0, *, backend=None, implementation='default'):
    """Return D = eps0 * eps_tensor @ e without modifying any input array.

    e is (3,nx,ny,nz); eps_tensor is (6,nx,ny,nz) ordered [xx,yy,zz,xy,xz,yz]
    for a pointwise real symmetric tensor; eps0 is a positive finite host
    scalar. Output is a new C-contiguous (3,nx,ny,nz) array of the input dtype.
    CUDA launches asynchronously on the current device and stream."""
    _check_eps0(eps0, e)
    return apply(
        OP,
        (e, eps_tensor),
        ((3,), (6,)),
        3,
        (3,),
        {'eps0': eps0},
        _numpy,
        backend,
        implementation,
    )
