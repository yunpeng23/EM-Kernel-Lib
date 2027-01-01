"""One periodic Yee step fusing the magnetic half step and electric update.

Inputs e, h, epsilon, sigma and mu are C-contiguous SoA arrays of shape
(3, nx, ny, nz) on one backend and share a float32/float64 dtype.  The return
value is a new independent (6, nx, ny, nz) array: planes 0..2 are E(n+1) and
planes 3..5 are H(n+1/2).  H(n+1/2) is recomputed locally from the old e, h and
mu for every electric update, so the single kernel launch has no inter-block
dependency.  CUDA failures are raised, never replaced by the NumPy path.
"""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'fdtd.yee_fused_step_3d'


def _check_dt(dt, first):
    # Let apply report non-array or unsupported-dtype first arguments itself.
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


def _numpy(e, h, epsilon, sigma, mu, dx, dy, dz, dt):
    dtype = e.dtype
    steps = (dx, dy, dz)
    half = dtype.type(0.5)
    h_new = np.empty_like(h)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        curl = (np.roll(e[d], -1, axis=b) - e[d]) / steps[b]
        curl -= (np.roll(e[b], -1, axis=d) - e[b]) / steps[d]
        h_new[c] = h[c] - dt * curl / mu[c]
    out = np.empty((6,) + e.shape[1:], dtype=dtype)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        curl = (h_new[d] - np.roll(h_new[d], 1, axis=b)) / steps[b]
        curl -= (h_new[b] - np.roll(h_new[b], 1, axis=d)) / steps[d]
        loss = sigma[c] * dt * half
        out[c] = ((epsilon[c] - loss) * e[c] + dt * curl) / (epsilon[c] + loss)
        out[3 + c] = h_new[c]
    return out


def yee_fused_step_3d(e, h, epsilon, sigma, mu, spacing, dt, *,
                      backend=None, implementation='default'):
    """Return packed [E(n+1), H(n+1/2)] without modifying any input array."""
    _check_dt(dt, e)
    return apply(
        OP,
        (e, h, epsilon, sigma, mu),
        ((3,), (3,), (3,), (3,), (3,)),
        3,
        (6,),
        {'spacing': spacing, 'dt': dt},
        _numpy,
        backend,
        implementation,
    )
