"""Magnetic-dipole soft magnetic-current source on Yee H faces:
out = H - dt*M/mu.

h, m, mu are C-contiguous SoA arrays of shape (3, nx, ny, nz) on the same
backend and share one float32/float64 dtype.  M is the presampled impressed
magnetic current density (V/m^2) stored at H-face positions and enters with
the negative Faraday sign.  dt is a finite positive real host scalar in
seconds.  Returns a new independent array without modifying inputs.  CUDA
failures are raised, never silently replaced by the NumPy path.
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.magnetic_dipole_source_3d'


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


def _numpy(h, m, mu, dt):
    return (mu * h - dt * m) / mu


def magnetic_dipole_source_3d(h, m, mu, dt, *,
                              backend=None, implementation='default'):
    """Return H - dt*M/mu on H faces without modifying any input array."""
    _check_dt(dt, h)
    return apply(
        OP,
        (h, m, mu),
        ((3,), (3,), (3,)),
        3,
        (3,),
        {'dt': dt},
        _numpy,
        backend,
        implementation,
    )
