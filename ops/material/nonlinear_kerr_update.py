"""Pointwise instantaneous scalar Kerr polarization P_NL = eps0*chi3*(E.E)*E."""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'material.nonlinear_kerr_update'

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

def _numpy(e, chi3, eps0):
    ex, ey, ez = e[0], e[1], e[2]
    intensity = ex * ex + ey * ey + ez * ez
    factor = eps0 * chi3 * intensity
    return np.stack((factor * ex, factor * ey, factor * ez), axis=0)


def nonlinear_kerr_update(e, chi3, eps0, *, backend=None, implementation='default'):
    """Return P_NL = eps0 * chi3 * (e.e) * e without modifying any input array.

    e is (3,nx,ny,nz) in V/m; chi3 is (nx,ny,nz) in m^2/V^2 (may be positive,
    negative, or zero); eps0 is a positive finite host scalar in F/m. Output
    is a new C-contiguous (3,nx,ny,nz) array in C/m^2 of the input dtype.
    No 3/4 monochromatic factor is applied. CUDA launches asynchronously on
    the current device and stream."""
    _check_eps0(eps0, e)
    return apply(
        OP,
        (e, chi3),
        ((3,), ()),
        3,
        (3,),
        {'eps0': eps0},
        _numpy,
        backend,
        implementation,
    )
