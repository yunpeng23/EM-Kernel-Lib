"""Single-pole Debye polarization state update.

state, e: (3,nx,ny,nz); tau, delta_eps: (nx,ny,nz).  All arrays
are C-contiguous and share one float32/float64 dtype.  dt and eps0 are
positive finite host scalars.  Returns a new (3,nx,ny,nz) array:

    h = dt / tau
    P_new = (P + h * eps0 * delta_eps * E) / (1 + h).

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


OP = 'material.debye_polarization_update'


def _numpy(state, e, tau, delta_eps, dt, eps0):
    dtype = state.dtype
    one = dtype.type(1)
    h = dt / tau
    inv = one / (one + h)
    coef = (h * eps0) * delta_eps * inv
    return state * inv + coef * e


def debye_polarization_update(state, e, tau, delta_eps, dt, eps0, *,
                   backend=None, implementation='default'):
    """Return updated Debye polarization without modifying any input."""
    _check_positive('dt', dt, state)
    _check_positive('eps0', eps0, state)
    return apply(
        OP,
        (state, e, tau, delta_eps),
        ((3,), (3,), (), ()),
        3,
        (3,),
        {'dt': dt, 'eps0': eps0},
        _numpy,
        backend,
        implementation,
    )
