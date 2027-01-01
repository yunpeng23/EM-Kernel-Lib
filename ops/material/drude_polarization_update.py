"""Single-pole Drude polarization state update.

state: (2,3,nx,ny,nz) packing [P, Q] with Q = dP/dt; e: (3,nx,ny,nz);
gamma, omega_p: (nx,ny,nz).  All arrays are C-contiguous and share one
float32/float64 dtype.  dt and eps0 are positive finite host scalars.
Returns a new (2,3,nx,ny,nz) array:

    D = 1 + dt * gamma
    Q_new = (Q + dt * eps0 * omega_p**2 * E) / D
    P_new = P + dt * Q_new.

CUDA uses cuda_b256 on the current stream; NumPy uses numpy_roll."""

from numbers import Real

import numpy as np

from .._basic import apply


def _check_positive(name, value, first):
    dtype = getattr(first, 'dtype', None)
    if dtype is None or dtype not in (np.dtype('float32'), np.dtype('float64')):
        return
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(name + ' must be a positive real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore'):
            number = dtype.type(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(name + ' outside field precision') from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(name + ' must be positive and finite in field precision')


OP = 'material.drude_polarization_update'


def _numpy(state, e, gamma, omega_p, dt, eps0):
    dtype = state.dtype
    one = dtype.type(1)
    den = one + dt * gamma
    drive = (dt * eps0) * (omega_p * omega_p)
    q_new = (state[1] + drive * e) / den
    p_new = state[0] + dt * q_new
    out = np.empty_like(state)
    out[0] = p_new
    out[1] = q_new
    return out


def drude_polarization_update(state, e, gamma, omega_p, dt, eps0, *,
                   backend=None, implementation='default'):
    """Return updated Drude state [P, Q] without modifying any input."""
    _check_positive('dt', dt, state)
    _check_positive('eps0', eps0, state)
    return apply(
        OP,
        (state, e, gamma, omega_p),
        ((2, 3), (3,), (), ()),
        3,
        (2, 3),
        {'dt': dt, 'eps0': eps0},
        _numpy,
        backend,
        implementation,
    )
