"""Electric Yee update coefficients from edge-sampled epsilon and sigma.

Inputs are C-contiguous SoA arrays on the selected backend:
epsilon, sigma: (3,nx,ny,nz).  dt is a positive finite real host scalar.
Returns a new (6,nx,ny,nz) array: planes 0..2 are Ca (Ex,Ey,Ez) and planes
3..5 are Cb (Ex,Ey,Ez), where for each component c

    loss = sigma_c * dt / 2
    Ca = (epsilon_c - loss) / (epsilon_c + loss)
    Cb = dt / (epsilon_c + loss).
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.yee_material_coefficient_3d'


def _check_dt(dt, first):
    dtype = getattr(first, 'dtype', None)
    if dtype is None or dtype not in (np.dtype('float32'), np.dtype('float64')):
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


def _numpy(epsilon, sigma, dt):
    dtype = epsilon.dtype
    half = dtype.type(0.5)
    loss = sigma * dt * half
    den = epsilon + loss
    ca = (epsilon - loss) / den
    cb = dt / den
    return np.concatenate((ca, cb), axis=0)


def yee_material_coefficient_3d(epsilon, sigma, dt, *,
                                backend=None, implementation='default'):
    """Return packed (Ca, Cb) coefficients without modifying any input array.

    Channel order is fixed as (Ca_x, Ca_y, Ca_z, Cb_x, Cb_y, Cb_z), matching
    the existing trapezoidal Yee electric update.  Callers provide finite
    arrays, epsilon > 0 and sigma >= 0 sampled at E edges.  CUDA runs on the
    current device and stream without scanning array values.
    """
    _check_dt(dt, epsilon)
    return apply(
        OP,
        (epsilon, sigma),
        ((3,), (3,)),
        3,
        (6,),
        {'dt': dt},
        _numpy,
        backend,
        implementation,
    )
