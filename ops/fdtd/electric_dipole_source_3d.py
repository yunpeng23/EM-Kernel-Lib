"""Electric-dipole soft current source on Yee E edges: out = E - dt*J/epsilon.

e, j, epsilon are C-contiguous SoA arrays of shape (3, nx, ny, nz) on the same
backend and share one float32/float64 dtype.  J is the presampled impressed
current density (A/m^2) stored at E-edge positions; positive J follows the
outflow convention and subtracts from E.  dt is a finite positive real host
scalar in seconds.  Returns a new independent array without modifying inputs.
CUDA failures are raised, never silently replaced by the NumPy path.
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.electric_dipole_source_3d'


def _check_dt(dt, first):
    # Check the first array before validating dt: non-arrays and non-float
    # arrays must reach apply so they report the array TypeError themselves.
    dtype = getattr(first, 'dtype', None)
    if dtype is None:
        return
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        return
    if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, Real):
        raise TypeError('dt must be a positive real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore'):
            value = dtype.type(dt)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError('dt outside field precision') from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError('dt must be positive and finite in field precision')


def _numpy(e, j, epsilon, dt):
    return (epsilon * e - dt * j) / epsilon


def electric_dipole_source_3d(e, j, epsilon, dt, *,
                              backend=None, implementation='default'):
    """Return E - dt*J/epsilon on E edges without modifying any input array."""
    _check_dt(dt, e)
    return apply(
        OP,
        (e, j, epsilon),
        ((3,), (3,), (3,)),
        3,
        (3,),
        {'dt': dt},
        _numpy,
        backend,
        implementation,
    )
