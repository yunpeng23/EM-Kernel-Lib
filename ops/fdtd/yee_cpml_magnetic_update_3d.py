"""Magnetic Yee update with six convolutional-PML derivative memory channels.

Inputs are C-contiguous SoA arrays on the selected backend:
h, e, mu: (3,nx,ny,nz); psi_h, a_h, b_h, kappa_h: (6,nx,ny,nz).
Returns a new (9,nx,ny,nz) array: planes 0..2 are H_next, planes 3..8 are psi_next.
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.yee_cpml_magnetic_update_3d'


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


def _numpy(h, e, psi, mu, a, b, kappa, dx, dy, dz, dt):
    ex, ey, ez = e
    g = np.stack((
        (np.roll(ez, -1, axis=1) - ez) / dy,
        -(np.roll(ey, -1, axis=2) - ey) / dz,
        (np.roll(ex, -1, axis=2) - ex) / dz,
        -(np.roll(ez, -1, axis=0) - ez) / dx,
        (np.roll(ey, -1, axis=0) - ey) / dx,
        -(np.roll(ex, -1, axis=1) - ex) / dy,
    ), axis=0)
    next_psi = b * psi + a * g
    corrected = g / kappa + next_psi
    curl = np.stack((
        corrected[0] + corrected[1],
        corrected[2] + corrected[3],
        corrected[4] + corrected[5],
    ), axis=0)
    next_h = h - dt * curl / mu
    return np.concatenate((next_h, next_psi), axis=0)


def yee_cpml_magnetic_update_3d(h, e, psi_h, mu, a_h, b_h, kappa_h,
                                spacing, dt, *, backend=None,
                                implementation='default'):
    """Return packed (H_next, psi_h_next) without modifying any input array.

    Channel order is fixed as (Hx:y, Hx:z, Hy:z, Hy:x, Hz:x, Hz:y), matching
    the signed forward Yee curl terms.  Callers provide finite arrays,
    mu > 0, kappa >= 1 and coefficients sampled at H edges.
    CUDA runs on the current device and stream without scanning array values.
    """
    _check_dt(dt, h)
    return apply(
        OP,
        (h, e, psi_h, mu, a_h, b_h, kappa_h),
        ((3,), (3,), (6,), (3,), (6,), (6,), (6,)),
        3,
        (9,),
        {'spacing': spacing, 'dt': dt},
        _numpy,
        backend,
        implementation,
    )
