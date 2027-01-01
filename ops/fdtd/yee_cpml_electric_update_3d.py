"""Electric Yee update with six convolutional-PML derivative memory channels.

Inputs are C-contiguous SoA arrays on the selected backend:
e, h, epsilon, sigma: (3,nx,ny,nz); psi_e, a_e, b_e, kappa_e: (6,nx,ny,nz).
Returns a new (9,nx,ny,nz) array: planes 0..2 are E_next, planes 3..8 are psi_next.
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.yee_cpml_electric_update_3d'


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


def _numpy(e, h, psi, epsilon, sigma, a, b, kappa, dx, dy, dz, dt):
    dtype = e.dtype
    half = dtype.type(0.5)
    hx, hy, hz = h
    g = np.stack((
        (hz - np.roll(hz, 1, axis=1)) / dy,
        -(hy - np.roll(hy, 1, axis=2)) / dz,
        (hx - np.roll(hx, 1, axis=2)) / dz,
        -(hz - np.roll(hz, 1, axis=0)) / dx,
        (hy - np.roll(hy, 1, axis=0)) / dx,
        -(hx - np.roll(hx, 1, axis=1)) / dy,
    ), axis=0)
    next_psi = b * psi + a * g
    corrected = g / kappa + next_psi
    curl = np.stack((
        corrected[0] + corrected[1],
        corrected[2] + corrected[3],
        corrected[4] + corrected[5],
    ), axis=0)
    loss = sigma * dt * half
    next_e = ((epsilon - loss) * e + dt * curl) / (epsilon + loss)
    return np.concatenate((next_e, next_psi), axis=0)


def yee_cpml_electric_update_3d(e, h, psi_e, epsilon, sigma,
                                a_e, b_e, kappa_e, spacing, dt, *,
                                backend=None, implementation='default'):
    """Return packed (E_next, psi_e_next) without modifying any input array.

    Channel order is fixed as (Ex:y, Ex:z, Ey:z, Ey:x, Ez:x, Ez:y), matching
    the signed backward Yee curl terms.  Callers provide finite arrays,
    epsilon > 0, sigma >= 0, kappa >= 1 and coefficients sampled at E edges.
    CUDA runs on the current device and stream without scanning array values.
    """
    _check_dt(dt, e)
    return apply(
        OP,
        (e, h, psi_e, epsilon, sigma, a_e, b_e, kappa_e),
        ((3,), (3,), (6,), (3,), (3,), (6,), (6,), (6,)),
        3,
        (9,),
        {'spacing': spacing, 'dt': dt},
        _numpy,
        backend,
        implementation,
    )
